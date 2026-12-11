"""Agent 模型节点与工具节点"""

import logging

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ToolCall,
)

from knowledge_base_agent.agent.state import (
    MAX_LLM_CALLS,
    MAX_TOOL_CALLS,
    AgentState,
    AgentStateUpdate,
)
from knowledge_base_agent.core.exceptions import (
    AgentError,
    ToolError,
)
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.tools.executor import ToolExecutor

logger = logging.getLogger(__name__)


# 消息列表校验
def _validate_message(
    message: object,
) -> None:
    """确认消息列表非空且元素均为BaseMessage。"""

    if (
        not isinstance(message, list)  # None、字符串、字典、元组
        or not message  # 空列表
        or not all(
            isinstance(message, BaseMessage) for message in message
        )  # 列表中包含非 BaseMessage 元素
    ):
        raise AgentError(
            message="Agent 消息状态不合法",
            code="INVALID_AGENT_STATE",
        )


# 计数器校验
def _validate_counter(
    value: object,
    field_name: str,
) -> None:
    """确认计数器为严格的非负整数。"""

    if type(value) is not int or value < 0:
        raise AgentError(
            message=f"Agent 计数器不合法：{field_name}",
            code="INVALID_AGENT_STATE",
        )


# 工具请求选择与防御性检查
def _select_tool_call(
    response: AIMessage,
    tool_calls: int,
) -> ToolCall:
    """根据工具节点入口规则选择唯一合法的工具请求。"""

    if response.invalid_tool_calls:
        raise ToolError(
            message="模型返回了非法的工具请求",
            code="INVALID_TOOL_CALL",
        )
    if tool_calls >= MAX_TOOL_CALLS:
        raise ToolError(
            message="已达工具执行次数上限",
            code="TOOL_CALL_LIMIT_EXCEEDED",
        )
    valid_call_count = len(response.tool_calls)

    if valid_call_count == 0:
        raise AgentError(
            message="工具节点未收到工具请求",
            code="INVALID_AGENT_STATE",
        )
    if valid_call_count > 1:
        raise ToolError(
            message="当前不支持一次执行多个工具请求",
            code="MULTIPLE_TOOL_CALLS_NOT_SUPPORTED",
        )

    return response.tool_calls[0]


class AgentNodes:
    """持有 Agent 节点运行所需的模型与工具依赖。"""

    def __init__(
        self,
        client: LLMClient,
        executor: ToolExecutor,
    ) -> None:
        self._client = client
        self._executor = executor

    async def agent(
        self,
        state: AgentState,
    ) -> AgentStateUpdate:
        """调用一次模型并返回新增消息及调用计数。"""

        try:
            _validate_message(state.get("messages"))
            _validate_counter(
                state.get("llm_calls"),
                "llm_calls",
            )

            if state["llm_calls"] >= MAX_LLM_CALLS:
                raise AgentError(
                    message="已达到模型调用次数上限",
                    code="AGENT_LLM_CALL_LIMIT_EXCEEDED",
                )

        except AgentError as exc:
            logger.warning(
                "Node rejected state: node=agent, code=%s",
                exc.code,
            )
            raise

        messages = list(state["messages"])
        llm_calls = state["llm_calls"]

        logger.debug(
            "Agent node started: messages=%d, llm_calls=%d",
            len(messages),
            llm_calls,
        )

        response = await self._client.ainvoke(messages)

        updated_calls = llm_calls + 1

        logger.debug(
            "Agent node completed: llm_calls=%d",
            updated_calls,
        )

        return {
            "messages": [response],
            "llm_calls": updated_calls,
        }

    async def tools(
        self,
        state: AgentState,
    ) -> AgentStateUpdate:
        """执行一次工具并返回工具消息及执行计数。"""

        try:
            _validate_message(state.get("messages"))
            _validate_counter(
                state.get("tool_calls"),
                "tool_calls",
            )
            response = state["messages"][-1]

            if not isinstance(response, AIMessage):
                raise AgentError(
                    message="工具节点最后一条消息必须为 AImessage",
                    code="INVALID_AGENT_STATE",
                )
            tool_calls = state["tool_calls"]

            tool_call = _select_tool_call(
                response,
                tool_calls,
            )
        except AgentError as exc:
            logger.warning(
                "Node rejected state: node=tools, code=%s",
                exc.code,
            )
            raise

        except ToolError as exc:
            logger.warning(
                "Node rejected tool request: node=tools, code=%s",
                exc.code,
            )
            raise

        logger.debug(
            "Tools node started: messages=%d, tool_calls=%d",
            len(state["messages"]),
            tool_calls,
        )

        tool_message = await self._executor.aexecute(tool_call)

        update_calls = tool_calls + 1

        logger.debug(
            "Tools node completed: tool_calls=%d",
            update_calls,
        )

        return {
            "messages": [tool_message],
            "tool_calls": update_calls,
        }
