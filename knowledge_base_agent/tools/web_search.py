"""可撤销的本轮网页授权和异步工具适配。"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, StructuredTool

from knowledge_base_agent.agent.progress import SearchStep, report_search
from knowledge_base_agent.core.exceptions import ToolError
from knowledge_base_agent.integrations.web_search.port import (
    WEB_TOOL,
    WebPermit,
    WebSearchPort,
    denied,
)
from knowledge_base_agent.tools.web_evidence import WebEvidenceArtifact, WebSearchEvidence
from knowledge_base_agent.tools.web_schema import web_definition


@dataclass(slots=True, repr=False)
class _Invocation:
    permit: WebPermit
    run_id: str
    call_id: str
    result: WebSearchEvidence | None = None
    active: bool = True


_turn: ContextVar[WebPermit | None] = ContextVar("web_turn", default=None)
_call: ContextVar[_Invocation | None] = ContextVar("web_call", default=None)


@contextmanager
def web_turn(permit: WebPermit) -> Iterator[None]:
    """由 run 在身份核验后绑定。提前关闭会使子任务中复制的许可一并失效。"""
    if type(permit) is not WebPermit or _turn.get() is not None:
        raise denied()
    token = _turn.set(permit)
    try:
        yield
    finally:
        permit.close()
        _turn.reset(token)


def check_tool_scope(name: str, run_id: str | None) -> None:
    permit = _turn.get()
    if permit is None and name != WEB_TOOL:
        return
    if permit is None or name != WEB_TOOL or not run_id:
        raise denied()
    permit.check(run_id)


def create_web_search(port: WebSearchPort) -> StructuredTool:
    async def invoke() -> WebSearchEvidence:
        scope = _call.get()
        if (
            scope is None
            or not scope.active
            or scope.permit is not _turn.get()
            or scope.result is not None
        ):
            raise denied()
        rows = await port.search(
            scope.permit, scope.run_id, on_start=lambda: report_search(SearchStep.START)
        )
        try:
            batch = WebSearchEvidence.from_candidates(scope.permit.grant, rows)
        except (ValueError, TypeError, AttributeError):
            raise ToolError("网页结果无效", code="INVALID_TOOL_RESULT") from None
        scope.result = batch
        return batch

    return web_definition(invoke)


_SAFE_CODES = frozenset(
    {
        "WEB_SEARCH_DENIED",
        "WEB_SEARCH_TIMEOUT",
        "WEB_SEARCH_UNAVAILABLE",
        "WEB_SEARCH_RATE_LIMIT",
        "WEB_SEARCH_INVALID_RESPONSE",
        "AGENT_TRACING_ENABLED",
        "CHAT_TIMEOUT",
        "INVALID_TOOL_RESULT",
    }
)


async def execute_web(tool: BaseTool, run_id: str | None, call_id: str) -> ToolMessage:
    """只接受本次工具执行生成的对象，拒绝直接返回消息或复用其他调用的结果。"""
    permit = _turn.get()
    if (
        not run_id
        or permit is None
        or _call.get() is not None
        or tool.name != WEB_TOOL
        or type(call_id) is not str
        or not call_id.strip()
    ):
        raise denied()
    permit.check(run_id)
    scope = _Invocation(permit, run_id, call_id)
    token = _call.set(scope)
    try:
        try:
            result = await tool.ainvoke({})
        except ToolError as exc:
            code = (
                exc.code
                if type(exc.code) is str and exc.code in _SAFE_CODES
                else "TOOL_EXECUTION_ERROR"
            )
            raise ToolError("网页工具执行失败", code=code) from None
        except Exception:
            raise ToolError("网页工具执行失败", code="TOOL_EXECUTION_ERROR") from None
        permit.check(run_id)
        if (
            type(result) is not WebSearchEvidence
            or result is not scope.result
            or not result.valid()
        ):
            raise ToolError("网页证据与调用不匹配", code="INVALID_TOOL_RESULT")
        artifact = WebEvidenceArtifact(run_id, call_id, result)
        content = result.public_json()
        if not artifact.matches(
            run_id=run_id, call_id=call_id, grant=permit.grant, content=content
        ):
            raise ToolError("网页证据与许可不匹配", code="INVALID_TOOL_RESULT")
        message = ToolMessage(
            name=WEB_TOOL, tool_call_id=call_id, content=content, artifact=artifact
        )
        report_search(SearchStep.HITS if result.hits else SearchStep.NO_EVIDENCE)
        return message
    finally:
        scope.active = False
        scope.result = None
        _call.reset(token)
