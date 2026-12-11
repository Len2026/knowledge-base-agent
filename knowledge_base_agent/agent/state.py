"""Agent 状态定义与初始状态构建。"""

from typing import Annotated, Final, TypedDict

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langgraph.graph.message import add_messages

from knowledge_base_agent.agent.prompts import DEFAULT_SYSTEM_PROMPT
from knowledge_base_agent.agent.protocol import AgentContext
from knowledge_base_agent.core.exceptions import AgentError

MAX_LLM_CALLS: Final[int] = 2
MAX_TOOL_CALLS: Final[int] = 1
GRAPH_RECURSION_LIMIT: Final[int] = 8


class AgentState(TypedDict):
    """一次 Agent 图运行的完整内部状态。"""

    session_id: str
    request_id: str
    user_id: str

    messages: Annotated[
        list[BaseMessage],
        add_messages,
    ]

    llm_calls: int
    tool_calls: int


class AgentStateUpdate(TypedDict, total=False):
    """Agent 节点返回的部分状态更新。"""

    messages: list[BaseMessage]
    llm_calls: int
    tool_calls: int


def _validate_non_blank_string(
    value: object,
    field_name: str,
) -> None:
    """验证字段是非空白字符串。"""

    if not isinstance(value, str) or not value.strip():
        raise AgentError(
            message=f"Agent 输入字段不合法：{field_name}",
            code="INVALID_AGENT_CONTEXT",
        )


def build_initial_state(
    context: AgentContext,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> AgentState:
    """根据请求上下文构建独立的初始 Agent 状态。"""

    if not isinstance(context, AgentContext):
        raise AgentError(
            message="Agent 输入必须是 AgentContext 实例",
            code="INVALID_AGENT_CONTEXT",
        )

    for field_name in (
        "session_id",
        "request_id",
        "user_id",
        "query",
    ):
        _validate_non_blank_string(
            getattr(context, field_name, None),
            field_name,
        )

    _validate_non_blank_string(
        system_prompt,
        "system_prompt",
    )

    messages: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=context.query),
    ]

    return {
        "session_id": context.session_id,
        "request_id": context.request_id,
        "user_id": context.user_id,
        "messages": messages,
        "llm_calls": 0,
        "tool_calls": 0,
    }
