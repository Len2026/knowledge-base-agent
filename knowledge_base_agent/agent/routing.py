"""Agent 条件路由与工具调用策略控制。"""

import logging
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage

from knowledge_base_agent.agent.state import (
    MAX_LLM_CALLS,
    MAX_TOOL_CALLS,
    AgentState,
)
from knowledge_base_agent.core.exceptions import (
    AgentError,
    ToolError,
)

logger = logging.getLogger(__name__)


def _validate_routing_state(
    state: AgentState,
) -> AIMessage:
    """校验路由所需状态，并返回最新的模型响应。"""

    messages: object = state.get("messages")

    if (
        not isinstance(messages, list)
        or not messages
        or not all(isinstance(message, BaseMessage) for message in messages)
    ):
        raise AgentError(
            message="Agent 路由消息状态不合法",
            code="INVALID_AGENT_STATE",
        )

    response = state["messages"][-1]

    if not isinstance(response, AIMessage):
        raise AgentError(
            message="Agent 路由最后一条消息必须为 AIMessage",
            code="INVALID_AGENT_STATE",
        )

    tool_calls: object = state.get("tool_calls")

    if type(tool_calls) is not int or tool_calls < 0:
        raise AgentError(
            message="Agent 路由工具计数器不合法",
            code="INVALID_AGENT_STATE",
        )

    llm_calls: object = state.get("llm_calls")

    if type(llm_calls) is not int or not 1 <= llm_calls <= MAX_LLM_CALLS:
        raise AgentError(
            message="Agent 路由模型计数器不合法",
            code="INVALID_AGENT_STATE",
        )

    return response


def route_after_agent(
    state: AgentState,
) -> Literal["tools", "end"]:
    """根据最新模型响应 决定执行工具或结束图执行"""

    try:
        response = _validate_routing_state(state)

    except AgentError as exc:
        logger.warning(
            "Agent routing rejected state: code=%s",
            exc.code,
        )
        raise

    valid_call_count = len(response.tool_calls)
    invalid_call_count = len(response.invalid_tool_calls)

    tool_calls = state["tool_calls"]
    llm_calls = state["llm_calls"]

    logger.debug(
        "Agent routing started: llm_calls=%d, tool_calls=%d, valid_calls=%d, invalid_calls=%d",
        llm_calls,
        tool_calls,
        valid_call_count,
        invalid_call_count,
    )

    try:
        if invalid_call_count > 0:
            raise ToolError(
                message="模型返回了非法工具请求",
                code="INVALID_TOOL_CALL",
            )

        if valid_call_count > 0 and tool_calls >= MAX_TOOL_CALLS:
            raise ToolError(
                message="已达到工具执行次数上限",
                code="TOOL_CALL_LIMIT_EXCEEDED",
            )

        if valid_call_count > 1:
            raise ToolError(
                message="当前不支持一次执行多个工具请求",
                code="MULTIPLE_TOOL_CALLS_NOT_SUPPORTED",
            )

    except ToolError as exc:
        logger.warning("Agent routing rejected tool request: code=%s", exc.code)
        raise

    route: Literal["tools", "end"]

    if valid_call_count == 1:
        route = "tools"
    else:
        route = "end"

    logger.debug(
        "Agent routing completed: route=%s",
        route,
    )
    return route
