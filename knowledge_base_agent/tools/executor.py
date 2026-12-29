"""工具执行、异常转换与结果消息封装模块。"""

import json
import logging
from contextvars import ContextVar
from time import perf_counter

from langchain_core.messages import ToolCall, ToolMessage
from langchain_core.tools import BaseTool, ToolException
from pydantic import ValidationError

from knowledge_base_agent.core.exceptions import ToolError
from knowledge_base_agent.integrations.web_search.port import WEB_TOOL
from knowledge_base_agent.tools.evidence import SEARCH_TOOL, EvidenceArtifact, SearchEvidence
from knowledge_base_agent.tools.registry import ToolRegistry
from knowledge_base_agent.tools.web_evidence import WebEvidenceArtifact, WebSearchEvidence
from knowledge_base_agent.tools.web_search import check_tool_scope, execute_web

logger = logging.getLogger(__name__)


# 仅保存当前异步任务的随机标识。证据只在本次图消息内流动。
evidence_run: ContextVar[str | None] = ContextVar("evidence_run", default=None)


class ToolExecutor:
    """执行已注册工具并生成标准工具结果消息。"""

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    @staticmethod
    def _validate_tool_call(
        tool_call: ToolCall,
    ) -> tuple[str, dict[str, object], str]:
        """校验工具调用的基础结构。"""

        if not isinstance(tool_call, dict):
            raise ToolError(
                message="工具调用必须为字典",
                code="INVALID_TOOL_CALL",
            )

        name = tool_call.get("name")
        args = tool_call.get("args")
        call_id = tool_call.get("id")

        if not isinstance(name, str) or not name.strip():
            raise ToolError(
                message="工具名称不合法",
                code="INVALID_TOOL_CALL",
            )

        if not isinstance(args, dict):
            raise ToolError(
                message="工具参数必须为字典",
                code="INVALID_TOOL_CALL",
            )

        if not all(isinstance(key, str) for key in args):
            raise ToolError(
                message="工具参数名称必须为字符串",
                code="INVALID_TOOL_CALL",
            )

        if not isinstance(call_id, str) or not call_id.strip():
            raise ToolError(
                message="工具调用 ID 不合法",
                code="INVALID_TOOL_CALL",
            )

        if "type" in tool_call and tool_call["type"] != "tool_call":
            raise ToolError(
                message="工具调用类型不合法",
                code="INVALID_TOOL_CALL",
            )

        return name, args, call_id

    def _prepare_tool(
        self,
        tool_call: ToolCall,
    ) -> tuple[BaseTool, dict[str, object], str]:
        """校验工具调用并获取已注册工具。"""

        name, args, call_id = self._validate_tool_call(tool_call)

        if name == WEB_TOOL and (
            type(tool_call) is not dict
            or type(args) is not dict
            or args
            or type(name) is not str
            or type(call_id) is not str
            or set(tool_call) - {"name", "id", "args", "type"}
        ):
            raise ToolError("网页工具只接受空对象", code="INVALID_TOOL_ARGUMENTS")
        check_tool_scope(name, evidence_run.get())
        tool = self._registry.get(name)
        if tool.name != name:
            raise ToolError("工具与注册名不符", code="INVALID_TOOL_CALL")

        # 拦截伪造的嵌套 ToolCall，避免框架先拆包再进行参数校验。
        if name == SEARCH_TOOL and set(args) - {"query", "top_k"}:
            raise ToolError("工具参数校验失败", code="INVALID_TOOL_ARGUMENTS")
        return tool, args, call_id

    @staticmethod
    def _build_tool_message(
        name: str,
        call_id: str,
        result: object,
    ) -> ToolMessage:
        """序列化工具返回值并构建结果消息。"""

        if isinstance(result, ToolMessage):
            raise TypeError("工具不得直接返回 ToolMessage")

        if name == WEB_TOOL or isinstance(result, (WebSearchEvidence, WebEvidenceArtifact)):
            raise ToolError("网页证据只能由本轮异步工具封装", code="INVALID_TOOL_RESULT")

        if name == SEARCH_TOOL or isinstance(result, (SearchEvidence, EvidenceArtifact)):
            if name != SEARCH_TOOL or type(result) is not SearchEvidence or not result.valid():
                raise ToolError("工具与证据类型不匹配", code="INVALID_TOOL_RESULT")
            return ToolMessage(
                name=name,
                tool_call_id=call_id,
                content=result.public_json(),
                artifact=EvidenceArtifact(evidence_run.get(), call_id, result),
            )

        if isinstance(result, (dict, list)):
            content = json.dumps(
                result,
                ensure_ascii=False,
            )
        else:
            content = str(result)

        return ToolMessage(
            content=content,
            name=name,
            tool_call_id=call_id,
        )

    def execute(self, tool_call: ToolCall) -> ToolMessage:
        """同步执行工具。"""

        mode = "sync"

        try:
            tool, args, call_id = self._prepare_tool(tool_call)
        except ToolError as exc:
            logger.warning(
                "Tool preparation failed: mode=%s, code=%s",
                mode,
                exc.code,
            )
            raise

        logger.debug(
            "Executing tool: name=%s, mode=%s",
            tool.name,
            mode,
        )

        start = perf_counter()

        try:
            if tool.name == WEB_TOOL:
                raise ToolError("网页工具仅支持异步", code="INVALID_TOOL_CALL")
            result = tool.invoke(args)

        except ValidationError as exc:
            logger.warning(
                "Tool execution failed: name=%s, mode=%s, code=%s, elapsed=%.3fs",
                tool.name,
                mode,
                "INVALID_TOOL_ARGUMENTS",
                perf_counter() - start,
            )

            raise ToolError(
                message="工具参数校验失败",
                code="INVALID_TOOL_ARGUMENTS",
            ) from exc

        except ToolException as exc:
            logger.error(
                "Tool execution failed: name=%s, mode=%s, code=%s, elapsed=%.3fs",
                tool.name,
                mode,
                "TOOL_EXECUTION_ERROR",
                perf_counter() - start,
            )

            raise ToolError(
                message="工具执行失败",
                code="TOOL_EXECUTION_ERROR",
            ) from exc

        except ToolError as exc:
            logger.error(
                "Tool execution failed: name=%s, mode=%s, code=%s, elapsed=%.3fs",
                tool.name,
                mode,
                exc.code,
                perf_counter() - start,
            )
            raise

        message = self._build_tool_message(
            name=tool.name,
            call_id=call_id,
            result=result,
        )

        logger.info(
            "Tool execution completed: name=%s, mode=%s, elapsed=%.3fs",
            tool.name,
            mode,
            perf_counter() - start,
        )

        return message

    async def aexecute(
        self,
        tool_call: ToolCall,
    ) -> ToolMessage:
        """异步执行工具。"""

        mode = "async"

        try:
            tool, args, call_id = self._prepare_tool(tool_call)
        except ToolError as exc:
            logger.warning(
                "Tool preparation failed: mode=%s, code=%s",
                mode,
                exc.code,
            )
            raise

        logger.debug(
            "Executing tool: name=%s, mode=%s",
            tool.name,
            mode,
        )

        start = perf_counter()

        try:
            if tool.name == WEB_TOOL:
                return await execute_web(tool, evidence_run.get(), call_id)
            result = await tool.ainvoke(args)

        except ValidationError as exc:
            logger.warning(
                "Tool execution failed: name=%s, mode=%s, code=%s, elapsed=%.3fs",
                tool.name,
                mode,
                "INVALID_TOOL_ARGUMENTS",
                perf_counter() - start,
            )

            raise ToolError(
                message="工具参数校验失败",
                code="INVALID_TOOL_ARGUMENTS",
            ) from exc

        except ToolException as exc:
            logger.error(
                "Tool execution failed: name=%s, mode=%s, code=%s, elapsed=%.3fs",
                tool.name,
                mode,
                "TOOL_EXECUTION_ERROR",
                perf_counter() - start,
            )

            raise ToolError(
                message="工具执行失败",
                code="TOOL_EXECUTION_ERROR",
            ) from exc

        except ToolError as exc:
            logger.error(
                "Tool execution failed: name=%s, mode=%s, code=%s, elapsed=%.3fs",
                tool.name,
                mode,
                exc.code,
                perf_counter() - start,
            )
            raise

        message = self._build_tool_message(
            name=tool.name,
            call_id=call_id,
            result=result,
        )

        logger.info(
            "Tool execution completed: name=%s, mode=%s, elapsed=%.3fs",
            tool.name,
            mode,
            perf_counter() - start,
        )

        return message
