"""同步和 asyncio 共用单个检索线程，容量由底层任务的实际完成时间决定。"""

import asyncio
import math
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from threading import BoundedSemaphore, Event, Lock
from time import monotonic
from typing import Self, TypeVar

from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.retrieval.models import SearchDiagnostic, SearchResult
from knowledge_base_agent.retrieval.search_service import SearchService

_T = TypeVar("_T")


def _timeout() -> RetrievalError:
    return RetrievalError("检索已取消或超时", code="SEARCH_TIMEOUT")


class SearchRuntime:
    """模型预热后创建。默认最多一个执行、一个排队，预算含队列等待。"""

    def __init__(
        self,
        service: SearchService,
        *,
        timeout: float = 60.0,
        queue_size: int = 1,
        cleanup: Callable[[], None] | None = None,
    ):
        if (
            not math.isfinite(timeout)
            or timeout <= 0
            or type(queue_size) is not int
            or queue_size < 0
        ):
            raise ValueError("检索预算或队列容量无效")
        self._service = service
        self._timeout = timeout
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-search")
        self._slots = BoundedSemaphore(1 + queue_size)
        self._cleanup = cleanup
        self._lock = Lock()
        self._closed = False
        self._stopped = Event()

    def _submit(self, call: Callable[[Callable[[], None]], _T]) -> tuple[Future[_T], Event, float]:
        deadline = monotonic() + self._timeout
        cancelled = Event()

        def check() -> None:
            if cancelled.is_set() or monotonic() >= deadline:
                raise _timeout()

        def work() -> _T:
            check()
            result = call(check)
            check()
            return result

        with self._lock:
            if self._closed:
                raise RetrievalError("检索已关闭", code="SEARCH_CLOSED")
            if not self._slots.acquire(blocking=False):
                raise RetrievalError("检索队列已满", code="SEARCH_BUSY")
            try:
                future = self._pool.submit(work)
            except BaseException:
                self._slots.release()
                raise
            future.add_done_callback(lambda _: self._slots.release())
        return future, cancelled, deadline

    def _wait(self, call: Callable[[Callable[[], None]], _T]) -> _T:
        future, cancelled, deadline = self._submit(call)
        try:
            return future.result(max(0.0, deadline - monotonic()))
        except TimeoutError:
            cancelled.set()
            raise _timeout() from None
        except KeyboardInterrupt:
            cancelled.set()
            raise

    def search(self, query: str, top_k: int | None = None) -> SearchResult:
        return self._wait(lambda check: self._service.search(query, top_k, checkpoint=check))

    def diagnose(self, query: str, top_k: int | None = None) -> SearchDiagnostic:
        return self._wait(lambda check: self._service.diagnose(query, top_k, checkpoint=check))

    async def asearch(self, query: str, top_k: int | None = None) -> SearchResult:
        future, cancelled, deadline = self._submit(
            lambda check: self._service.search(query, top_k, checkpoint=check)
        )
        # 不取消 concurrent Future。即使排队期间取消，也要等工作线程取出它才释放槽位。
        loop = asyncio.get_running_loop()
        done = asyncio.Event()

        def signal(_: Future[SearchResult]) -> None:
            try:
                loop.call_soon_threadsafe(done.set)
            except RuntimeError:
                pass  # 调用方已经关闭事件循环。

        future.add_done_callback(signal)
        try:
            await asyncio.wait_for(done.wait(), max(0.0, deadline - monotonic()))
            return future.result()
        except TimeoutError:
            cancelled.set()
            raise _timeout() from None
        except asyncio.CancelledError:
            cancelled.set()
            raise

    def close(self) -> None:
        with self._lock:
            first = not self._closed
            self._closed = True
        if not first:
            self._stopped.wait()
            return
        try:
            self._pool.shutdown(wait=True)
            if self._cleanup is not None:
                self._cleanup()
        finally:
            self._stopped.set()

    async def aclose(self) -> None:
        await asyncio.to_thread(self.close)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
