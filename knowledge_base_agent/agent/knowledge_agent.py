"""knowledgeAgent 统一执行入口。"""

import logging
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tracers.context import _tracing_v2_is_enabled
from langgraph.errors import GraphRecursionError

from knowledge_base_agent.agent.citations import RetrievalPolicy, resolve_citations
from knowledge_base_agent.agent.graph import build_agent_graph
from knowledge_base_agent.agent.prompts import REQUIRED_SEARCH_PROMPT, RETRIEVAL_SYSTEM_PROMPT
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
from knowledge_base_agent.agent.web import WEB_PROMPT, resolve_web, strategy
from knowledge_base_agent.checkpoints.saver import BoundarySaver
from knowledge_base_agent.checkpoints.scope import require
from knowledge_base_agent.core.exceptions import AgentError
from knowledge_base_agent.integrations.web_search.port import WebGrant
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.tools.executor import ToolExecutor, evidence_run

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


def _current_turn_view(state: AgentState, prefix: tuple[BaseMessage, ...]) -> AgentState:
    """验证完整输入前缀后移除历史，仅供原有当轮结果与引用校验使用。"""
    messages = state["messages"]
    if len(messages) != len(prefix) + state["llm_calls"] + state["tool_calls"]:
        raise _invalid_final_state_error()

    for expected, actual in zip(prefix, messages, strict=False):
        # add_messages 为输入消息分配 id。其余字段（含工具调用和元数据）必须保持原样。
        if (
            type(actual) is not type(expected)
            or actual.model_copy(update={"id": expected.id}) != expected
        ):
            raise _invalid_final_state_error()

    if state["tool_calls"] and (
        not isinstance(messages[-3], AIMessage) or not isinstance(messages[-2], ToolMessage)
    ):
        raise _invalid_final_state_error()
    # prefix = system + h 对问答 + 本轮问题。保留原始工具消息及其证据对象。
    return {**state, "messages": [messages[0], *messages[len(prefix) - 1 :]]}


def _build_agent_result(
    state: AgentState,
    policy: RetrievalPolicy | None,
    run_id: str,
    grant: WebGrant | None = None,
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
            sources: list[dict[str, str]] = []
            if grant is not None:
                content, sources = resolve_web(state, content, grant, run_id)
            elif policy is not None:
                content, sources = resolve_citations(state, content, policy, run_id)
            return AgentResult(
                session_id=state["session_id"],
                request_id=state["request_id"],
                answer=content,
                sources=sources,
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
        *,
        retrieval: RetrievalPolicy | None = None,
        web_enabled: bool = False,
        checkpoint: BoundarySaver | None = None,
    ) -> None:
        """构建并持有可复用的 Agent 编译图。"""

        self._retrieval = retrieval
        self.web_enabled = (
            web_enabled is True and retrieval is not None and retrieval.require_search
        )
        self.checkpoint = checkpoint
        if checkpoint is None:
            self._graph = build_agent_graph(client, executor)
        else:
            require(retrieval is not None)
            self._graph = build_agent_graph(client, executor, checkpoint=checkpoint)

    @property
    def require_search(self) -> bool:
        """只读公开装配时的检索策略，供响应编码器核对本轮事件。"""
        return self._retrieval is not None and self._retrieval.require_search

    async def run(
        self,
        context: AgentContext,
    ) -> AgentResult:
        """异步执行一次 Agent 请求并返回业务结果。"""

        policy = self._retrieval
        if policy is None:
            initial_state = build_initial_state(context)
        else:
            # 模型上下文授权不包含将本地 artifact 上传给追踪服务。
            if _tracing_v2_is_enabled():
                raise AgentError("检索模式不允许外部跟踪", code="AGENT_TRACING_ENABLED")
            prompt = REQUIRED_SEARCH_PROMPT if policy.require_search else RETRIEVAL_SYSTEM_PROMPT
            if context.scope == "web":
                prompt = WEB_PROMPT
            initial_state = build_initial_state(context, system_prompt=prompt)
            if initial_state["user_id"] != policy.user_id:
                raise AgentError("请求用户与知识库不符", code="AGENT_USER_MISMATCH")

        # 图可能原地修改输入消息。先保留独立副本，空历史沿用原校验路径。
        inputs = initial_state["messages"]
        prefix = (
            tuple(m.model_copy(deep=True) for m in inputs)
            if len(inputs) > 2 or context.scope == "web"
            else ()
        )
        config: RunnableConfig = {
            "recursion_limit": GRAPH_RECURSION_LIMIT,
        }

        logger.debug("KnowledgeAgent run started")

        run_id = uuid4().hex if policy else ""
        token = evidence_run.set(run_id or None)
        try:
            with strategy(context, run_id, self.web_enabled):
                saver = self.checkpoint
                if saver is None:
                    raw_result: object = await self._graph.ainvoke(initial_state, config=config)
                else:
                    async with saver.turn(context.session_id, context.request_id) as thread:
                        config["configurable"] = thread["configurable"]
                        raw_result = await self._graph.ainvoke(
                            initial_state, config=config, durability="sync"
                        )
                        # 在释放轮内引用前核对最终边界，答案仍取原图并走原有引用校验。
                        last = await saver.aget_tuple(config)
                        require(
                            last is not None and last.checkpoint["channel_values"] == raw_result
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

        finally:
            evidence_run.reset(token)

        final_state = _validate_final_state(
            raw_result,
            context,
        )

        if prefix:
            final_state = _current_turn_view(final_state, prefix)
        result = _build_agent_result(final_state, policy, run_id, context.web_grant)

        logger.debug("KnowledgeAgent run completed")

        return result
