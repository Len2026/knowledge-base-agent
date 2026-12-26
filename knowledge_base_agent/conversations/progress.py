"""单次问答的受理握手。仅在所属事件循环内使用，不依赖 HTTP 或存储驱动。"""

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from knowledge_base_agent.agent.progress import SearchProgress, SearchStep

if TYPE_CHECKING:
    from knowledge_base_agent.conversations.service import ChatResult


@dataclass(frozen=True, slots=True)
class Admission:
    """允许发送方在 start 中公开的受理信息，不含问题或内部占位 ID。"""

    session_id: str
    request_id: str
    turn_no: int
    replayed: bool


class TurnHandshake:
    """一次性双向信号。业务任务负责发布轮号，响应端负责确认 start 写出。"""

    def __init__(self) -> None:
        loop = asyncio.get_running_loop()
        self._ready: asyncio.Future[Admission] = loop.create_future()
        self._sent: asyncio.Future[None] = loop.create_future()
        self.progress = SearchProgress()

    async def claimed(self, session_id: str, request_id: str, turn_no: int) -> None:
        self._ready.set_result(Admission(session_id, request_id, turn_no, False))
        # 超时或取消时连同等待中的确认一起取消，迟到的确认不能重启业务。
        await self._sent

    async def wait(self, task: "asyncio.Task[ChatResult]") -> Admission:
        """占位、直接回放和受理前异常竞争；不为回放或失败另建等待任务。"""
        await asyncio.wait((self._ready, task), return_when=asyncio.FIRST_COMPLETED)
        if task.done() or self._sent.cancelled():
            result = await asyncio.shield(task)
            turn = result.turn
            return Admission(turn.session_id, turn.request_id, turn.turn_no, result.replayed)
        return self._ready.result()

    def acknowledge(self) -> bool:
        if not self._ready.done() or self._sent.done():
            return False
        self._sent.set_result(None)
        return True


@dataclass(frozen=True, slots=True)
class TurnExecution:
    """响应端的执行句柄。离开 open_turn 时未完成的业务任务会被取消并回收。"""

    admission: Admission
    _handshake: TurnHandshake = field(repr=False)
    _task: "asyncio.Task[ChatResult]" = field(repr=False)

    def acknowledge_start(self) -> bool:
        """仅首次有效的新轮确认返回 True。回放、超时、重复确认均无需放行。"""
        return self._handshake.acknowledge()

    async def next_progress(self) -> SearchStep | None:
        """单发送者按序读取，None 表示进度已排空。业务成败仍以 result 为准。"""
        return await self._handshake.progress.receive()

    async def result(self) -> "ChatResult":
        """读同一业务任务的终态。调用方被取消时由外层上下文统一收尾。"""
        return await asyncio.shield(self._task)
