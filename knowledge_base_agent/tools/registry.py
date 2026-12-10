"""工具注册与查找模块。"""

import logging

from langchain_core.tools import BaseTool

from knowledge_base_agent.core.exceptions import ToolError

logger = logging.getLogger(__name__)


class ToolRegistry:
    """统一管理应用程序中显式注册的工具。"""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """注册工具，禁止重复名称。"""

        name = tool.name

        if self.contains(name):
            raise ToolError(
                message=f"工具已注册：{name}",
                code="TOOL_ALREADY_REGISTERED",
            )

        self._tools[name] = tool

        logger.info("Tool registered: %s", name)

    def get(self, name: str) -> BaseTool:
        """根据工具名称获取已注册的工具。"""

        if not self.contains(name):
            raise ToolError(
                message=f"指定工具未注册：{name}",
                code="TOOL_NOT_FOUND",
            )

        return self._tools[name]

    def list_tools(self) -> list[BaseTool]:
        """返回当前已注册的工具列表。"""

        return list(self._tools.values())

    def contains(self, name: str) -> bool:
        """判断指定名称的工具是否已注册。"""

        return name in self._tools
