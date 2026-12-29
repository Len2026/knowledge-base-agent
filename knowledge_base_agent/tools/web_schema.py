"""网页工具公开定义。绑定探针与实际执行共用空对象 schema。"""

from collections.abc import Awaitable, Callable

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict

from knowledge_base_agent.integrations.web_search.port import WEB_TOOL


class WebInput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


class _WebTool(StructuredTool):
    @property
    def tool_call_schema(self) -> type[WebInput]:
        return WebInput


def web_definition(invoke: Callable[[], Awaitable[object]]) -> StructuredTool:
    return _WebTool.from_function(
        coroutine=invoke,
        name=WEB_TOOL,
        description="搜索本轮用户确认的公开网页问题。只传空对象，不改写问题。",
        args_schema=WebInput,
    )
