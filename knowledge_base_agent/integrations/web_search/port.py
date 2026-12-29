"""单轮一次性外发许可。上层在退出图时关闭，副本共享同一消费状态。"""

import asyncio
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from langchain_core.tracers.context import _tracing_v2_is_enabled

from knowledge_base_agent.core.exceptions import ToolError
from knowledge_base_agent.integrations.web_search.policy import Candidate, check_query
from knowledge_base_agent.tools.evidence import sha

WEB_TOOL: Final = "web_search"
SEARCH_SECONDS: Final = 10.0


def denied() -> ToolError:
    return ToolError("本轮网页搜索许可无效", code="WEB_SEARCH_DENIED")


@dataclass(frozen=True, slots=True, repr=False)
class WebGrant:
    user_id: str
    session_id: str
    request_id: str
    query_sha256: str

    @classmethod
    def issue(
        cls,
        *,
        user_id: str,
        session_id: str,
        request_id: str,
        query: str,
        allow_remote_context: bool = False,
        allow_web_search: bool = False,
    ) -> "WebGrant":
        if allow_remote_context is not True:
            raise ToolError("未授权远程上下文", code="REMOTE_CONTEXT_DENIED")
        if allow_web_search is not True or not all(
            type(s) is str and s.strip() for s in (user_id, session_id, request_id)
        ):
            raise denied()
        check_query(query)
        return cls(user_id, session_id, request_id, sha(query))


class WebPermit:
    """只在所属事件循环使用，不跨线程共享。"""

    def __init__(self, grant: WebGrant, *, run_id: str, query: str, deadline: float) -> None:
        check_query(query)
        if (
            type(grant) is not WebGrant
            or grant.query_sha256 != sha(query)
            or type(run_id) is not str
            or not run_id.strip()
            or not math.isfinite(deadline)
        ):
            raise denied()
        self._loop = asyncio.get_running_loop()
        self._grant = grant
        self._run = run_id
        self._query = query
        self._deadline = deadline
        self._closed = False
        self._spent = False

    @property
    def grant(self) -> WebGrant:
        return self._grant

    def check(self, run_id: str) -> None:
        if self._closed or self._loop is not asyncio.get_running_loop() or self._run != run_id:
            raise denied()

    def close(self) -> None:
        self._closed = True
        self._query = ""

    def consume(self, run_id: str) -> tuple[str, float]:
        self.check(run_id)
        if self._spent or sha(self._query) != self.grant.query_sha256:
            raise denied()
        if _tracing_v2_is_enabled():
            raise ToolError("不允许外部跟踪", code="AGENT_TRACING_ENABLED")
        now = self._loop.time()
        if self._deadline <= now:
            raise ToolError("问答预算已用尽", code="CHAT_TIMEOUT")
        self._spent = True
        return self._query, min(now + SEARCH_SECONDS, self._deadline)


class WebSearchPort(ABC):
    """替身和真实供应商共用消费、超时与取消语义。"""

    async def search(
        self, permit: WebPermit, run_id: str, *, on_start: Callable[[], None] | None = None
    ) -> tuple[Candidate, ...]:
        query, deadline = permit.consume(run_id)
        try:
            async with asyncio.timeout_at(deadline):
                if on_start is not None:
                    on_start()
                permit.check(run_id)
                candidates = await self._fetch(query)
                permit.check(run_id)
                if asyncio.get_running_loop().time() >= deadline:
                    raise TimeoutError
                return candidates
        except TimeoutError:
            raise ToolError("网页搜索超时", code="WEB_SEARCH_TIMEOUT") from None

    @abstractmethod
    async def _fetch(self, query: str) -> tuple[Candidate, ...]: ...
