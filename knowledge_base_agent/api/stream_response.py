"""已校验 POST 请求的 ASGI 响应。一个断线读者，一个串行发送者，一次业务执行。"""

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from typing import Any, TypeVar

from starlette.responses import JSONResponse, Response
from starlette.types import Message, Receive, Scope, Send

from knowledge_base_agent.agent.progress import SearchStep
from knowledge_base_agent.api.errors import project_error
from knowledge_base_agent.api.schemas import ChatIn, ErrorOut, WebChatIn
from knowledge_base_agent.api.sse import HEARTBEAT, MEDIA_TYPE, StreamFrames
from knowledge_base_agent.bootstrap.chat_runtime import ChatRuntime
from knowledge_base_agent.conversations.progress import TurnExecution
from knowledge_base_agent.conversations.service import ChatResult, ChatService, _protected

HEARTBEAT_SECONDS = 15.0
SEND_SECONDS = 10.0
DELIVERY_SECONDS = 30.0
_T = TypeVar("_T")


class _Disconnected(Exception):
    """连接已不可写，禁止再次尝试发送，包括错误帧。"""


async def _watch(receive: Receive) -> None:
    # 路由已读完请求体。不要再并行调用 Request.is_disconnected。
    try:
        while (await receive())["type"] != "http.disconnect":
            await asyncio.sleep(0)
    except Exception:
        return


async def _join(*tasks: asyncio.Task[Any]) -> None:
    await asyncio.gather(*tasks, return_exceptions=True)


class _Sender:
    def __init__(self, send: Send, listener: asyncio.Task[None]) -> None:
        self._send = send
        self._listener = listener
        self.started = False
        self._idle_since = asyncio.get_running_loop().time()

    async def write(self, message: Message) -> None:
        # 即使 ASGI send 同步完成，也让断线读者和截止时间获得调度机会。
        await asyncio.sleep(0)
        if self._listener.done():
            raise _Disconnected
        if message["type"] == "http.response.start":
            self.started = True
        try:
            async with asyncio.timeout(SEND_SECONDS) as budget:
                await self._send(message)
        except Exception:
            raise _Disconnected from None
        if budget.expired() or self._listener.done():
            raise _Disconnected
        self._idle_since = asyncio.get_running_loop().time()

    async def body(self, data: bytes, *, last: bool = False) -> None:
        await self.write({"type": "http.response.body", "body": data, "more_body": not last})

    async def waiting(self, read: Callable[[], Awaitable[_T]]) -> _T:
        """仅在空闲期间发注释。进度与结果的底层信号均由 shield 保护。"""
        while True:
            idle = asyncio.timeout_at(self._idle_since + HEARTBEAT_SECONDS)
            try:
                async with idle:
                    return await read()
            except TimeoutError:
                if not idle.expired():
                    raise
            await self.body(HEARTBEAT)

    async def deliver(
        self, turn: TurnExecution, frames: StreamFrames, headers: list[tuple[bytes, bytes]]
    ) -> None:
        # 回放已完成，预算包含响应头和 start。新轮从观察到提交成功时开始计时。
        replayed = turn.admission.replayed
        async with asyncio.timeout(DELIVERY_SECONDS if replayed else None) as delivery:
            first = frames.start()
            await self.write({"type": "http.response.start", "status": 200, "headers": headers})
            await self.body(first)
            if replayed:
                await self._complete(frames, await turn.result())
                return
            turn.acknowledge_start()

            async def committed() -> ChatResult:
                result = await turn.result()
                delivery.reschedule(asyncio.get_running_loop().time() + DELIVERY_SECONDS)
                return result

            outcome = asyncio.create_task(committed())
            try:
                while (step := await self.waiting(turn.next_progress)) is not None:
                    if step is SearchStep.START:
                        await self.body(frames.tool_start())
                    else:
                        await self.body(frames.tool_end(step.value))
                try:
                    result = await self.waiting(lambda: asyncio.shield(outcome))
                except _Disconnected:
                    raise
                except Exception as exc:
                    await self.body(frames.error(exc), last=True)
                    return

                await self._complete(frames, result)
            finally:
                if not outcome.done():
                    outcome.cancel()
                await _protected(_join(outcome))

    async def _complete(self, frames: StreamFrames, result: ChatResult) -> None:
        # 先完成整份快照的校验与终帧编码。发送中断不再改变业务终态。
        for frame in frames.complete(result):
            await self.body(frame)
        await self.body(b"", last=True)


class StreamResponse(Response):
    """在 ASGI 调用期间借用运行时。require_search 仅由服务端策略决定。"""

    def __init__(
        self,
        runtime: ChatRuntime,
        session_id: str,
        body: ChatIn,
        *,
        require_search: bool = True,
        web: bool = False,
    ) -> None:
        super().__init__(media_type=MEDIA_TYPE, headers={"Cache-Control": "no-store"})
        del self.headers["content-length"]
        self._runtime = runtime
        self._session_id = session_id
        self._input = body
        self._web = web
        self._required = require_search

    async def _respond(self, chat: ChatService, sender: _Sender) -> None:
        body = self._input
        if self._web:
            chat = chat.web_view()
        async with chat.open_turn(
            self._session_id,
            request_id=body.request_id,
            query=body.query,
            allow_remote_context=body.allow_remote_context,
            allow_web_search=body.allow_web_search if isinstance(body, WebChatIn) else False,
        ) as turn:
            info = turn.admission
            frames = StreamFrames(
                info.session_id,
                info.request_id,
                info.turn_no,
                replayed=info.replayed,
                require_search=self._required,
                web=self._web,
            )
            headers = list(self.raw_headers)
            if info.replayed:
                headers.append((b"idempotent-replayed", b"true"))
            await sender.deliver(turn, frames, headers)

    async def _serve(
        self, scope: Scope, receive: Receive, sender: _Sender, lifetime: AsyncExitStack
    ) -> None:
        try:
            chat = await lifetime.enter_async_context(self._runtime.operation())
            await self._respond(chat, sender)
        except _Disconnected:
            return
        except Exception as exc:
            if sender.started:
                # 编码失败或交付总超时。不得补发第二个头或把已成功的轮次改判为失败。
                return
            status, detail = project_error(exc, self._input.request_id)
            response = JSONResponse(
                ErrorOut(error=detail).model_dump(mode="json"),
                status_code=status,
                headers={"Cache-Control": "no-store"},
            )
            try:
                await response(scope, receive, sender.write)
            except _Disconnected:
                return

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # 运行时借用一直覆盖发送和断线监听的回收，包括异常响应。
        async with AsyncExitStack() as lifetime:
            listener = asyncio.create_task(_watch(receive))
            sender = _Sender(send, listener)
            writer = asyncio.create_task(self._serve(scope, receive, sender, lifetime))
            try:
                await asyncio.wait((listener, writer), return_when=asyncio.FIRST_COMPLETED)
                if writer.done():
                    writer.result()
            finally:
                for task in (listener, writer):
                    if not task.done():
                        task.cancel()
                # 外层重复取消也要等 open_turn 回收业务任务和已开始的仓储操作。
                await _protected(_join(listener, writer))
