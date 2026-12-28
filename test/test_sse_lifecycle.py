"""7.2d 直接驱动 ASGI。断开与终态 7，背压与发送 5，关闭、回收及脱敏 4。"""

import asyncio
import json
import threading
from collections.abc import Callable, Coroutine
from typing import Any
from unittest.mock import patch

import pytest
from pymongo.errors import ConnectionFailure
from starlette.types import Message
from test_stage6_models import _source
from test_stage6_service import QUESTION, _id, _Lab

from knowledge_base_agent.agent.progress import SearchStep, report_search
from knowledge_base_agent.agent.protocol import AgentContext, AgentResult
from knowledge_base_agent.api import stream_response as stream
from knowledge_base_agent.api.schemas import ChatIn, ChatOut
from knowledge_base_agent.api.sse import HEARTBEAT, MEDIA_TYPE, StreamFrames
from knowledge_base_agent.bootstrap import chat_runtime as rt
from knowledge_base_agent.config.settings import Settings
from knowledge_base_agent.conversations.models import CompletedTurn, ProcessingTurn
from knowledge_base_agent.core.exceptions import AgentError

_SECRET = "DO_NOT_SEND_THE_RAW_EXCEPTION"


class _Driver(_Lab):
    def __init__(self) -> None:
        super().__init__()
        self.runtime = rt.ChatRuntime(self.chat, self.db.client, None, None)
        self.input = ChatIn(request_id=self.rid, query=QUESTION, allow_remote_context=True)
        self.disconnect = asyncio.Event()
        self.observed = asyncio.Event()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.block = ""
        self.block_on = 1
        self.fail = ""
        self.sent: list[Message] = []
        self.attempts: list[str] = []
        self.readers: set[asyncio.Task[Any] | None] = set()
        self.writers: set[asyncio.Task[Any] | None] = set()
        self.writing = False

    async def receive(self) -> Message:
        self.readers.add(asyncio.current_task())
        await self.disconnect.wait()
        self.observed.set()
        return {"type": "http.disconnect"}

    async def send(self, message: Message) -> None:
        self.writers.add(asyncio.current_task())
        assert not self.writing
        self.writing = True
        try:
            name = self.name(message)
            self.attempts.append(name)
            if name == self.fail:
                raise OSError(_SECRET)
            if name == self.block and self.attempts.count(name) == self.block_on:
                self.entered.set()
                await self.release.wait()
            self.sent.append(message)
        finally:
            self.writing = False

    @staticmethod
    def name(message: Message) -> str:
        if message["type"] == "http.response.start":
            return "head"
        data: bytes = message["body"]
        if data == HEARTBEAT:
            return "ping"
        if data.startswith(b"event: "):
            return data.split(b"\n", 1)[0][7:].decode()
        return "json" if data else "eof"

    @property
    def events(self) -> list[str]:
        return [self.name(m) for m in self.sent]

    @property
    def raw(self) -> bytes:
        return b"".join(m.get("body", b"") for m in self.sent)

    def payload(self, name: str) -> dict[str, Any]:
        raw = next(m["body"] for m in self.sent if self.name(m) == name)
        value: dict[str, Any] = json.loads(raw.split(b"\ndata: ")[-1])
        return value

    async def run(self, *, required: bool = False) -> None:
        response = stream.StreamResponse(
            self.runtime, self.sid, self.input, require_search=required
        )
        await response({"type": "http", "method": "POST"}, self.receive, self.send)

    async def completed(self) -> CompletedTurn:
        row = await self.chat.get_request(self.sid, self.rid)
        assert isinstance(row, CompletedTurn)
        assert await self.chat.page_completed(self.sid) == [row]
        return row


def _case(fn: Callable[[_Driver], Coroutine[Any, Any, None]]) -> Callable[[], None]:
    def check() -> None:
        async def run() -> None:
            driver = _Driver()
            async with asyncio.timeout(15):
                await fn(driver)
            assert not driver.chat._active and driver.runtime._count == 0
            assert not driver.writing and _SECRET.encode() not in driver.raw
            assert not (asyncio.all_tasks() - {asyncio.current_task()})

        asyncio.run(run())

    check.__name__ = fn.__name__
    return check


class _Gate:
    """将同步 Mongo 写入停在精确位置，主线程通过 Event 决定何时放行。"""

    def __init__(self) -> None:
        self.inside = threading.Event()
        self.release = threading.Event()

    def block(self) -> None:
        self.inside.set()
        assert self.release.wait(8)

    async def interrupt(self, d: _Driver) -> None:
        request = asyncio.create_task(d.run())
        try:
            assert await asyncio.to_thread(self.inside.wait, 5)
            d.disconnect.set()
            await d.observed.wait()
            await asyncio.sleep(0)
            assert not request.done() and d.runtime._count == 1
        finally:
            self.release.set()
        await request


# A. 断线与仓储竞态
@_case
async def test_disconnect_before_claim_leaves_no_request(d: _Driver) -> None:
    async def hold() -> None:
        d.entered.set()
        await d.release.wait()

    d.check.side_effect = hold
    request = asyncio.create_task(d.run())
    await d.entered.wait()
    d.disconnect.set()
    await request
    assert not d.sent and not d.db.turns.rows and not d.agent.calls


@_case
async def test_disconnect_during_claim_joins_worker_and_never_starts(d: _Driver) -> None:
    gate = _Gate()
    d.db.turns.before_insert = gate.block
    await gate.interrupt(d)
    d.failed("INTERRUPTED")
    assert not d.sent and not d.agent.calls


@_case
async def test_disconnect_during_search_has_no_tool_end_or_half_turn(d: _Driver) -> None:
    original = d.agent.run

    async def searching(ctx: AgentContext) -> AgentResult:
        report_search(SearchStep.START)
        return await original(ctx)

    d.agent.release.clear()
    d.block = "tool_start"
    with patch.object(d.agent, "run", searching):
        request = asyncio.create_task(d.run(required=True))
        await d.entered.wait()
        d.release.set()
        await asyncio.sleep(0)
        d.disconnect.set()
        await request
    assert d.events == ["head", "start", "tool_start"]
    d.failed("INTERRUPTED")
    assert not await d.chat.page_completed(d.sid)


@_case
async def test_disconnect_during_success_with_lost_ack_keeps_pair(d: _Driver) -> None:
    gate = _Gate()

    def lost() -> None:
        gate.block()
        raise ConnectionFailure(_SECRET)

    def prepare() -> None:
        d.db.turns.after_write = lost

    d.db.turns.before_replace = prepare
    await gate.interrupt(d)
    row = await d.completed()
    assert (await d.ask()).turn == row and len(d.agent.calls) == 1
    assert d.events == ["head", "start"]


@_case
async def test_disconnect_during_failure_keeps_original_cause(d: _Driver) -> None:
    gate = _Gate()
    d.agent.failure = AgentError(_SECRET, code="AGENT_INVALID_CITATION")
    d.db.turns.before_replace = gate.block
    await gate.interrupt(d)
    d.failed("AGENT_INVALID_CITATION")
    assert d.events == ["head", "start"]


@_case
async def test_disconnect_mid_body_preserves_exact_committed_answer(d: _Driver) -> None:
    d.agent.answer = "长" * 400
    d.block = "delta"
    d.block_on = 2
    request = asyncio.create_task(d.run())
    await d.entered.wait()
    assert d.events.count("delta") == 1 and not d.chat._active
    assert d.payload("delta")["text"] == d.agent.answer[:128]
    d.disconnect.set()
    await request
    assert "completed" not in d.events and "error" not in d.events
    assert (await d.completed()).assistant_message.content == d.agent.answer


@_case
async def test_replay_disconnect_never_reopens_inference(d: _Driver) -> None:
    original = await d.ask()
    d.block = "completed"
    request = asyncio.create_task(d.run(required=True))
    await d.entered.wait()
    d.disconnect.set()
    await request
    assert d.events == ["head", "start"] and d.payload("start")["replayed"] is True
    assert dict(d.sent[0]["headers"])[b"idempotent-replayed"] == b"true"
    assert await d.completed() == original.turn and len(d.agent.calls) == 1


# B. 心跳、背压与发送故障
@_case
async def test_heartbeat_is_serial_and_does_not_consume_progress(d: _Driver) -> None:
    assert stream.HEARTBEAT_SECONDS == 15
    original = d.agent.run
    d.block = "ping"
    d.agent.sources = [_source(1)]
    d.agent.answer = "资料 [S1]"

    async def evidence(ctx: AgentContext) -> AgentResult:
        await d.entered.wait()
        report_search(SearchStep.START)
        report_search(SearchStep.HITS)
        return await original(ctx)

    with patch.object(d.agent, "run", evidence), patch.object(stream, "HEARTBEAT_SECONDS", 0.01):
        request = asyncio.create_task(d.run(required=True))
        await d.agent.started.wait()
        assert d.attempts == ["head", "start", "ping"]
        d.release.set()
        await request
    assert len(d.readers) == len(d.writers) == 1
    assert d.readers.isdisjoint(d.writers)
    names = ["start", "tool_start", "tool_end", "delta", "completed"]
    assert [e for e in d.events if e != "ping"] == ["head", *names, "eof"]
    assert [d.payload(name)["seq"] for name in names] == [1, 2, 3, 4, 5]
    assert d.payload("completed")["result"] == ChatOut.from_turn(await d.completed()).model_dump(
        mode="json"
    )
    assert d.sent[0]["status"] == 200
    assert dict(d.sent[0]["headers"]) == {
        b"content-type": MEDIA_TYPE.encode(),
        b"cache-control": b"no-store",
    }
    assert all(m["more_body"] for m in d.sent[1:-1]) and not d.sent[-1]["more_body"]


@_case
async def test_header_or_start_write_error_does_not_acknowledge(d: _Driver) -> None:
    for failure in ("head", "start"):
        d.fail = failure
        await d.run()
        d.failed("INTERRUPTED")
        assert not d.agent.calls and d.attempts[-1] == failure
        assert d.attempts.count("head") == 1
        d.rid = _id()
        d.input = d.input.model_copy(update={"request_id": d.rid})
        d.attempts.clear()


@_case
async def test_per_send_timeout_releases_before_inference(d: _Driver) -> None:
    assert stream.SEND_SECONDS == 10
    d.block = "start"
    with patch.object(stream, "SEND_SECONDS", 0.05):
        await d.run()
    assert d.entered.is_set() and not d.agent.calls and d.events == ["head"]
    d.failed("INTERRUPTED")
    assert (await d.ask(_id())).turn.turn_no == 2


@_case
async def test_delivery_deadline_also_covers_backlogged_progress(d: _Driver) -> None:
    assert stream.DELIVERY_SECONDS == 30
    d.block = "tool_end"
    original = d.agent.run

    async def evidence(ctx: AgentContext) -> AgentResult:
        report_search(SearchStep.START)
        report_search(SearchStep.HITS)
        return await original(ctx)

    d.agent.sources = [_source(1)]
    d.agent.answer = "引用 [S1]"
    with patch.object(d.agent, "run", evidence), patch.object(stream, "DELIVERY_SECONDS", 0.1):
        await d.run(required=True)
    assert d.entered.is_set() and d.events == ["head", "start", "tool_start"]
    assert d.attempts[-1] == "tool_end"
    await d.completed()


@_case
async def test_post_commit_send_error_never_sends_business_error(d: _Driver) -> None:
    d.fail = "delta"
    await d.run()
    assert d.attempts == ["head", "start", "delta"]
    assert (await d.completed()).assistant_message.content == d.agent.answer


# C. 生命周期、任务收尾与异常边界
@_case
async def test_shutdown_drains_open_response_before_resources(d: _Driver) -> None:
    closed = asyncio.Event()

    async def start(stack: Any, cfg: Settings, allowed: bool) -> rt.ChatRuntime:
        stack.callback(closed.set)
        return d.runtime

    with patch.object(rt, "_start", start):
        cm = rt.open_chat_runtime(Settings())
        await cm.__aenter__()
        d.block = "completed"
        request = asyncio.create_task(d.run())
        await d.entered.wait()
        shutdown = asyncio.create_task(cm.__aexit__(None, None, None))
        try:
            await asyncio.sleep(0)
            assert d.runtime._stopping and not closed.is_set() and not shutdown.done()
            assert d.runtime._count == 1 and not d.chat._active
            another = _Driver()
            another.runtime = d.runtime
            await another.run()
            assert another.sent[0]["status"] == 503
            assert another.payload("json")["error"]["code"] == "CHAT_NOT_READY"
        finally:
            d.release.set()
            await request
            await shutdown
        assert closed.is_set() and d.events[-2:] == ["completed", "eof"]


@_case
async def test_external_cancellation_twice_joins_commit_and_listener(d: _Driver) -> None:
    gate = _Gate()
    d.db.turns.before_replace = gate.block
    request = asyncio.create_task(d.run())
    try:
        assert await asyncio.to_thread(gate.inside.wait, 5)
        request.cancel()
        await asyncio.sleep(0)
        request.cancel()
        await asyncio.sleep(0)
        assert not request.done() and d.runtime._count == 1
    finally:
        gate.release.set()
    with pytest.raises(asyncio.CancelledError):
        await request
    await d.completed()
    assert d.events == ["head", "start"]


@_case
async def test_before_and_after_header_share_safe_errors(d: _Driver) -> None:
    d.input = d.input.model_copy(update={"allow_remote_context": False})
    await d.run()
    assert d.events == ["head", "json"] and d.sent[0]["status"] == 403
    assert d.payload("json")["error"]["code"] == "REMOTE_CONTEXT_DENIED"
    assert not d.db.turns.rows
    d.sent.clear()
    d.input = d.input.model_copy(update={"allow_remote_context": True})
    d.agent.failure = RuntimeError(_SECRET)
    with patch("knowledge_base_agent.api.errors.logger.warning") as log:
        await d.run()
        assert _SECRET not in str(log.call_args_list)
    assert d.events == ["head", "start", "error"]
    assert d.sent[0]["status"] == 200 and not d.sent[-1]["more_body"]
    error = d.payload("error")
    assert error["http_status"] == 500 and error["error"]["code"] == "INTERNAL_ERROR"
    assert error["error"]["request_id"] == d.rid
    d.failed("INTERNAL_ERROR")
    d.sent.clear()
    await d.run()
    assert d.events == ["head", "json"] and d.sent[0]["status"] == 409
    assert d.payload("json")["error"]["cause_code"] == "INTERNAL_ERROR"


@_case
async def test_uncertain_commit_and_encoder_failure_cannot_leak(d: _Driver) -> None:
    def lost() -> None:
        raise ConnectionFailure(_SECRET)

    d.db.turns.before_replace = lost
    d.agent.answer = _SECRET
    await d.run()
    assert d.events == ["head", "start", "error"]
    error = d.payload("error")
    assert error["http_status"] == 503 and error["error"]["next_action"] == "check_request"
    assert isinstance(await d.chat.get_request(d.sid, d.rid), ProcessingTurn)
    clean = _Driver()
    with patch.object(StreamFrames, "complete", side_effect=RuntimeError(_SECRET)):
        await clean.run()
    assert clean.events == ["head", "start"] and _SECRET.encode() not in clean.raw
    await clean.completed()
