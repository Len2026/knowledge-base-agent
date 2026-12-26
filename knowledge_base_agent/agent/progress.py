"""每轮最多两条检索进度。只传固定枚举，不接触证据、正文或传输协议。"""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum


class SearchStep(Enum):
    START = "tool_start"
    HITS = "hits"
    NO_EVIDENCE = "no_evidence"


class SearchProgress:
    """在所属事件循环内按序读写。两个独立信号允许发送方晚于检索完成。"""

    def __init__(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._start: asyncio.Future[SearchStep | None] = self._loop.create_future()
        self._end: asyncio.Future[SearchStep | None] = self._loop.create_future()
        self._read = 0

    def _publish(self, step: SearchStep) -> None:
        if step is SearchStep.START:
            if not self._start.done():
                self._start.set_result(step)
        elif step is SearchStep.HITS or step is SearchStep.NO_EVIDENCE:
            if self._start.done() and not self._end.done():
                self._end.set_result(step)

    def notify(self, step: SearchStep) -> None:
        # 同步工具也可能由继承请求上下文的工作线程调用。
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is self._loop:
            self._publish(step)
        else:
            try:
                self._loop.call_soon_threadsafe(self._publish, step)
            except RuntimeError:
                # 工作线程晚于事件循环退出，不能让过期通知改写工具的执行结果。
                if not self._loop.is_closed():
                    raise

    def close(self) -> None:
        """没有发生的步骤以 None 结束。已产生的进度仍可读取，迟到通知无效。"""
        for slot in (self._start, self._end):
            if not slot.done():
                slot.set_result(None)

    async def receive(self) -> SearchStep | None:
        """由唯一发送者串行读取。等待被取消时保留尚未消费的信号。"""
        if self._read == 2:
            return None
        slot = self._start if self._read == 0 else self._end
        step = await asyncio.shield(slot)
        self._read = self._read + 1 if step is not None else 2
        return step


_current: ContextVar[SearchProgress | None] = ContextVar("search_progress", default=None)


@contextmanager
def observe_search(progress: SearchProgress | None) -> Iterator[None]:
    """只绑定本轮 Agent 执行。退出时同时封闭已复制到子任务中的观察器。"""
    token = _current.set(progress)
    try:
        yield
    finally:
        _current.reset(token)
        if progress is not None:
            progress.close()


def report_search(step: SearchStep) -> None:
    progress = _current.get()
    if progress is not None:
        progress.notify(step)
