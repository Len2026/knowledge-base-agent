"""knowledgeAgent 统一执行入口。"""

import logging

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError

from knowledge_base_agent.agent.graph import build_agent_graph
from knowledge_base_agent.agent.protocol import (
    AgentContext,
    AgentResult,
)
from knowledge_base_agent.agent.state import (
    GRAPH_RECURSION_LIMIT,
    MAX_LLM_CALLS,
    MAX_TOOL_CALLS,
    AgentState,
    build_initial_state,
)
from knowledge_base_agent.core.exceptions import AgentError
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.tools.executor import ToolExecutor

logger = logging.getLogger(__name__)


def _invalid_final_state_error() -> AgentError:
    """构建统一的最终形态校验异常。"""
    error_code = "INVALID_AGENT_STATE"

    logger.warning(
        "KnowledgeAgent run rejected: code=%s",
        error_code,
    )

    return AgentError(
        message="Agent 最终状态不合法",
        code=error_code,
    )


def _validate_final_state(
    raw_result: object,
    context: AgentContext,
) -> AgentState:
    """校验框架返回的最终状态，并重建明确类型的AgentState。"""

    # 一、校验原始返回对象及字段集合。
    if not isinstance(raw_result, dict):
        raise _invalid_final_state_error()

    if set(raw_result) != {
        "session_id",
        "request_id",
        "user_id",
        "messages",
        "llm_calls",
        "tool_calls",
    }:
        raise _invalid_final_state_error()

    # 二、读取并收窄业务标识。
    session_id: object = raw_result["session_id"]
    request_id: object = raw_result["request_id"]
    user_id: object = raw_result["user_id"]

    if (
        not isinstance(session_id, str)
        or not isinstance(request_id, str)
        or not isinstance(user_id, str)
    ):
        raise _invalid_final_state_error()

    if not session_id.strip() or not request_id.strip() or not user_id.strip():
        raise _invalid_final_state_error()

    if (
        session_id != context.session_id
        or request_id != context.request_id
        or user_id != context.user_id
    ):
        raise _invalid_final_state_error()

    # 三、读取并收窄调用计数。
    llm_calls: object = raw_result["llm_calls"]
    tool_calls: object = raw_result["tool_calls"]

    if type(llm_calls) is not int or type(tool_calls) is not int:
        raise _invalid_final_state_error()

    if not 1 <= llm_calls <= MAX_LLM_CALLS or not 0 <= tool_calls <= MAX_TOOL_CALLS:
        raise _invalid_final_state_error()

    # P0 仅支持直接回答或单次工具调用闭环。
    # P1 支持多工具循环时，需要同步调整该约束。
    if (llm_calls, tool_calls) not in {
        (1, 0),
        (2, 1),
    }:
        raise _invalid_final_state_error()

    # 四、读取并校验消息列表。
    raw_messages: object = raw_result["messages"]

    if not isinstance(raw_messages, list):
        raise _invalid_final_state_error()

    messages: list[BaseMessage] = [
        message for message in raw_messages if isinstance(message, BaseMessage)
    ]

    if not messages or len(messages) != len(raw_messages):
        raise _invalid_final_state_error()

    # 五、重建经过运行时验证的类型化状态。
    return {
        "session_id": (session_id),
        "request_id": request_id,
        "user_id": user_id,
        "messages": messages,
        "llm_calls": llm_calls,
        "tool_calls": tool_calls,
    }


def _build_agent_result(
    state: AgentState,
) -> AgentResult:
    """校验最终模型回答， 并转化为对外业务结果。"""

    final_message = state["messages"][-1]

    if (
        isinstance(final_message, AIMessage)
        and not final_message.tool_calls
        and not final_message.invalid_tool_calls
    ):
        content = final_message.content

        if isinstance(content, str) and content.strip():
            return AgentResult(
                session_id=state["session_id"],
                request_id=state["request_id"],
                answer=content,
                sources=[],
            )
    error_code = "AGENT_INVALID_FINAL_RESPONSE"

    logger.warning(
        "KnowledgeAgent run rejected: code=%s",
        error_code,
    )

    raise AgentError(
        message="Agent 最终回答不合法",
        code=error_code,
    )


class KnowledgeAgent:
    """基于 LangGraph 的知识库 Agent 统一执行入口。"""

    def __init__(
        self,
        client: LLMClient,
        executor: ToolExecutor,
    ) -> None:
        """构建并持有可复用的 Agent 编译图。"""

        self._graph = build_agent_graph(
            client,
            executor,
        )

    async def run(
        self,
        context: AgentContext,
    ) -> AgentResult:
        """异步执行一次 Agent 请求并返回业务结果。"""

        initial_state = build_initial_state(context)

        config: RunnableConfig = {
            "recursion_limit": GRAPH_RECURSION_LIMIT,
        }

        logger.debug("KnowledgeAgent run started")

        try:
            raw_result: object = await self._graph.ainvoke(
                initial_state,
                config=config,
            )

        except GraphRecursionError as exc:
            error_code = "AGENT_RECURSION_LIMIT_EXCEEDED"

            logger.warning(
                "KnowledgeAgent run rejected: code=%s",
                error_code,
            )

            raise AgentError(
                message="Agent 工作流超过递归限制",
                code=error_code,
            ) from exc

        final_state = _validate_final_state(
            raw_result,
            context,
        )

        result = _build_agent_result(final_state)

        logger.debug("KnowledgeAgent run completed")

        return result
