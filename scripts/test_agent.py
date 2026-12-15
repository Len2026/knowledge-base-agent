"""真实 LangGraph Agent 验证脚本。"""

import argparse
import asyncio
import logging
import os
from dataclasses import dataclass, field
from types import TracebackType
from typing import Literal

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.runnables import (
    Runnable,
    RunnableConfig,
    RunnableLambda,
)

from knowledge_base_agent.agent.knowledge_agent import KnowledgeAgent
from knowledge_base_agent.agent.prompts import DEFAULT_SYSTEM_PROMPT
from knowledge_base_agent.agent.protocol import AgentContext, AgentResult
from knowledge_base_agent.config.settings import Settings, load_settings
from knowledge_base_agent.core.exceptions import (
    AgentError,
    ConfigurationError,
    LLMError,
    ToolError,
)
from knowledge_base_agent.core.logging import setup_logging
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.llm.factory import create_chat_model
from knowledge_base_agent.tools.executor import ToolExecutor
from knowledge_base_agent.tools.registry import ToolRegistry
from knowledge_base_agent.tools.test_tools import add_numbers

# ============================================================
# 类型定义
# ============================================================

NodeName = Literal["agent", "tools"]

NodePhase = Literal["started", "completed"]

VerificationMode = Literal["check", "direct", "tool"]

ProviderName = Literal["deepseek", "qwen"]

EvidenceStatus = Literal["PASS", "FAIL", "NOT_RUN"]

UsageStatus = Literal["COMPLETE", "PARTIAL", "UNAVAILABLE"]


# ============================================================
# 固定验证场景
# ============================================================

EXPECTED_DIRECT_RESPONSE = "READY"

EXPECTED_TOOL_NAME = "add_numbers"

EXPECTED_A = 123

EXPECTED_B = 456

EXPECTED_RESULT = "579"

DIRECT_QUERY = "本次是系统连通性验证。\n请不要调用任何工具，只回复 READY。"

TOOL_QUERY = (
    "请必须调用 add_numbers 工具完成计算。\n"
    "参数 a = 123，参数 b = 456。\n"
    "不要自行计算或跳过工具调用。\n"
    "收到工具执行结果后，只回复最终数字，不要添加其他内容。"
)


# ============================================================
# 模型调用记录
# ============================================================


@dataclass(slots=True)
class ModelCallRecord:
    """记录一次模型请求及响应。"""

    messages: list[BaseMessage]

    response: AIMessage | None = None


# ============================================================
# 工具执行记录
# ============================================================


@dataclass(slots=True)
class ToolExecutionRecord:
    """记录一次工具调用及执行结果。"""

    tool_call: ToolCall

    result: ToolMessage | None = None


# ============================================================
# Agent 节点事件记录
# ============================================================


@dataclass(frozen=True, slots=True)
class NodeEventRecord:
    """记录一次 Agent 或 Tools 节点事件。"""

    node: NodeName

    phase: NodePhase

    message: str

    messages_count: int | None = None

    llm_calls: int | None = None

    tool_calls: int | None = None


# ============================================================
# 完整执行轨迹
# ============================================================


@dataclass(slots=True)
class VerificationTrace:
    """保存一次真实 Agent 验证的完整执行轨迹。"""

    model_calls: list[ModelCallRecord] = field(default_factory=list)

    tool_executions: list[ToolExecutionRecord] = field(default_factory=list)

    node_events: list[NodeEventRecord] = field(default_factory=list)


# ============================================================
# 验收结果
# ============================================================


@dataclass(slots=True)
class VerificationResult:
    """保存 Agent 验证结果及工具调用证据状态。"""

    passed: bool

    code: str | None = None

    ae1: EvidenceStatus = "NOT_RUN"
    ae2: EvidenceStatus = "NOT_RUN"
    ae3: EvidenceStatus = "NOT_RUN"
    ae4: EvidenceStatus = "NOT_RUN"
    ae5: EvidenceStatus = "NOT_RUN"
    ae6: EvidenceStatus = "NOT_RUN"
    ae7: EvidenceStatus = "NOT_RUN"


# ============================================================
# Token 用量数据结构
# ============================================================


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """一次模型调用或累计 Token 用量。"""

    input_tokens: int

    output_tokens: int

    total_tokens: int


@dataclass(slots=True)
class UsageSummary:
    """完整模型调用过程的 Token 用量统计。"""

    rounds: list[TokenUsage | None]

    final: TokenUsage | None

    accumulated: TokenUsage | None

    known: TokenUsage | None

    status: UsageStatus


# ============================================================
# CLI 参数
# ============================================================


@dataclass(frozen=True, slots=True)
class ScriptArgs:
    """真实模型验证脚本的命令行参数。"""

    mode: VerificationMode

    provider: ProviderName | None


# ============================================================
# 模型调用观察器
# ============================================================


class ObservedModel:
    """观察真实模型调用并记录完整请求与响应。"""

    def __init__(
        self,
        model: Runnable[LanguageModelInput, BaseMessage],
        trace: VerificationTrace,
    ) -> None:
        self._model = model
        self._trace = trace

    def _record_request(
        self,
        value: LanguageModelInput,
    ) -> ModelCallRecord:
        """记录一次模型请求，并保留原始消息对象身份。"""

        if not isinstance(value, list):
            raise TypeError("ObservedModel 只接受消息列表")

        messages: list[BaseMessage] = []

        for message in value:
            if not isinstance(message, BaseMessage):
                raise TypeError("模型请求包含非法消息对象")

            messages.append(message)

        record = ModelCallRecord(
            messages=messages,
        )

        # 必须在真正调用模型之前记录。
        # 即使模型调用失败，也能保留请求证据。
        self._trace.model_calls.append(record)

        return record

    def _invoke(
        self,
        value: LanguageModelInput,
        config: RunnableConfig,
    ) -> BaseMessage:
        """观察同步模型调用。"""

        record = self._record_request(value)

        response = self._model.invoke(
            value,
            config=config,
        )

        if isinstance(response, AIMessage):
            record.response = response

        return response

    async def _ainvoke(
        self,
        value: LanguageModelInput,
        config: RunnableConfig,
    ) -> BaseMessage:
        """观察异步模型调用。"""

        record = self._record_request(value)

        response = await self._model.ainvoke(
            value,
            config=config,
        )

        if isinstance(response, AIMessage):
            record.response = response

        return response

    def as_runnable(
        self,
    ) -> Runnable[LanguageModelInput, BaseMessage]:
        """将观察器转换为 LangChain Runnable。"""

        return RunnableLambda(
            self._invoke,
            afunc=self._ainvoke,
        )


# ============================================================
# 工具执行观察器
# ============================================================


class ObservedToolExecutor(ToolExecutor):
    """观察真实工具执行，并记录请求及执行结果。"""

    def __init__(
        self,
        registry: ToolRegistry,
        trace: VerificationTrace,
    ) -> None:
        super().__init__(registry)

        self._trace = trace

    def execute(
        self,
        tool_call: ToolCall,
    ) -> ToolMessage:
        """观察同步工具执行。"""

        record = ToolExecutionRecord(
            tool_call=tool_call,
        )

        # 必须在执行工具之前记录。
        # 即使工具执行失败，也保留本次执行尝试。
        self._trace.tool_executions.append(record)

        result = super().execute(tool_call)

        # 只有执行成功后才记录结果。
        record.result = result

        return result

    async def aexecute(
        self,
        tool_call: ToolCall,
    ) -> ToolMessage:
        """观察异步工具执行。"""

        record = ToolExecutionRecord(
            tool_call=tool_call,
        )

        # 必须在执行工具之前记录。
        self._trace.tool_executions.append(record)

        result = await super().aexecute(tool_call)

        # 只有执行成功后才记录结果。
        record.result = result

        return result


# ============================================================
# Agent 节点事件观察器
# ============================================================


class NodeEventRecorder(logging.Handler):
    """捕获 Agent 节点日志并记录执行事件。"""

    _EVENT_PREFIXES: tuple[tuple[str, NodeName, NodePhase], ...] = (
        ("Agent node started:", "agent", "started"),
        ("Agent node completed:", "agent", "completed"),
        ("Tools node started:", "tools", "started"),
        ("Tools node completed:", "tools", "completed"),
    )

    def __init__(
        self,
        trace: VerificationTrace,
    ) -> None:
        super().__init__(level=logging.DEBUG)

        self._trace = trace

        self._logger = logging.getLogger(
            "knowledge_base_agent.agent.nodes",
        )

        self._previous_level: int | None = None

        self._attached = False

    def __enter__(self) -> "NodeEventRecorder":
        """开始捕获节点日志。"""

        if self._attached:
            raise RuntimeError(
                "NodeEventRecorder 已经启动",
            )

        # 保存原始日志级别。
        self._previous_level = self._logger.level

        # 确保 DEBUG 日志可以被捕获。
        self._logger.setLevel(logging.DEBUG)

        # 注册日志处理器。
        self._logger.addHandler(self)

        self._attached = True

        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        """停止捕获并恢复原始日志配置。"""

        if self._attached:
            self._logger.removeHandler(self)

            if self._previous_level is not None:
                self._logger.setLevel(
                    self._previous_level,
                )

            self._previous_level = None

            self._attached = False

        # 不吞掉 Agent 执行期间产生的异常。
        return False

    @staticmethod
    def _extract_counts(
        message: str,
    ) -> dict[str, int]:
        """从节点日志中提取计数参数。"""

        counts: dict[str, int] = {}

        for item in message.split():
            key, separator, value = item.rstrip(",").partition("=")

            if separator and value.isdecimal():
                counts[key] = int(value)

        return counts

    def emit(
        self,
        record: logging.LogRecord,
    ) -> None:
        """识别节点日志并写入 VerificationTrace。"""

        message = record.getMessage()

        for prefix, node, phase in self._EVENT_PREFIXES:
            # 必须使用 startswith 前缀匹配。
            if not message.startswith(prefix):
                continue

            counts = self._extract_counts(message)

            event = NodeEventRecord(
                node=node,
                phase=phase,
                message=message,
                messages_count=counts.get("messages"),
                llm_calls=counts.get("llm_calls"),
                tool_calls=counts.get("tool_calls"),
            )

            self._trace.node_events.append(event)

            return


# ============================================================
# 公共证据校验
# ============================================================


def matches_initial_messages(
    messages: list[BaseMessage],
    context: AgentContext,
) -> bool:
    """验证模型初始消息的数量、类型、顺序和正文。"""

    if len(messages) != 2:
        return False

    system_message = messages[0]
    human_message = messages[1]

    return (
        isinstance(system_message, SystemMessage)
        and system_message.content == DEFAULT_SYSTEM_PROMPT
        and isinstance(human_message, HumanMessage)
        and human_message.content == context.query
    )


def matches_agent_result(
    result: object,
    context: AgentContext,
    expected_answer: str,
) -> bool:
    """验证 AgentResult 的业务标识、答案及来源列表。"""

    return (
        isinstance(result, AgentResult)
        and result.session_id == context.session_id
        and result.request_id == context.request_id
        and result.answer == expected_answer
        and result.sources == []
    )


def matches_final_response(
    response: AIMessage | None,
    expected_answer: str,
) -> bool:
    """验证最终模型响应不包含工具请求且正文完全匹配。"""

    return (
        isinstance(response, AIMessage)
        and not response.tool_calls
        and not response.invalid_tool_calls
        and isinstance(response.content, str)
        and response.content == expected_answer
    )


def node_event_signature(
    event: NodeEventRecord,
) -> tuple[
    NodeName,
    NodePhase,
    int | None,
    int | None,
    int | None,
]:
    """提取节点事件中需要参与验收的结构化字段。"""

    return (
        event.node,
        event.phase,
        event.messages_count,
        event.llm_calls,
        event.tool_calls,
    )


# ============================================================
# Direct 直接回答验收
# ============================================================


def validate_direct(
    trace: VerificationTrace,
    context: AgentContext,
    result: object,
) -> VerificationResult:
    """验证真实 Agent 的直接回答路径及完整执行证据。"""

    # 一、直接回答路径不允许发生工具执行。
    if trace.tool_executions:
        return VerificationResult(
            passed=False,
            code="DIRECT_UNEXPECTED_TOOL_CALL",
        )

    # 二、模型不得产生合法或非法工具请求。
    for record in trace.model_calls:
        response = record.response

        if response is not None and (response.tool_calls or response.invalid_tool_calls):
            return VerificationResult(
                passed=False,
                code="DIRECT_UNEXPECTED_TOOL_CALL",
            )

    # 三、工作流不得进入 Tools 节点。
    if any(event.node == "tools" for event in trace.node_events):
        return VerificationResult(
            passed=False,
            code="DIRECT_UNEXPECTED_TOOL_CALL",
        )

    # 四、必须恰好调用一次模型。
    if len(trace.model_calls) != 1:
        return VerificationResult(
            passed=False,
            code="DIRECT_RESPONSE_MISMATCH",
        )

    model_call = trace.model_calls[0]

    # 五、初始模型请求必须正确。
    if not matches_initial_messages(
        model_call.messages,
        context,
    ):
        return VerificationResult(
            passed=False,
            code="DIRECT_RESPONSE_MISMATCH",
        )

    # 六、最终模型响应必须严格为 READY。
    if not matches_final_response(
        model_call.response,
        EXPECTED_DIRECT_RESPONSE,
    ):
        return VerificationResult(
            passed=False,
            code="DIRECT_RESPONSE_MISMATCH",
        )

    # 七、验证节点事件及调用计数。
    actual_events = [node_event_signature(event) for event in trace.node_events]

    expected_events = [
        ("agent", "started", 2, 0, None),
        ("agent", "completed", None, 1, None),
    ]

    if actual_events != expected_events:
        return VerificationResult(
            passed=False,
            code="DIRECT_RESPONSE_MISMATCH",
        )

    # 八、最终 AgentResult 必须符合业务契约。
    if not matches_agent_result(
        result,
        context,
        EXPECTED_DIRECT_RESPONSE,
    ):
        return VerificationResult(
            passed=False,
            code="DIRECT_RESPONSE_MISMATCH",
        )

    return VerificationResult(passed=True)


# ============================================================
# Tool Calling 工具请求校验
# ============================================================


def matches_expected_tool_call(
    tool_call: ToolCall,
) -> bool:
    """验证测试工具名称、严格整数参数及调用 ID。"""

    if tool_call.get("name") != EXPECTED_TOOL_NAME:
        return False

    call_id = tool_call.get("id")

    if not isinstance(call_id, str) or not call_id.strip():
        return False

    if tool_call.get("type") != "tool_call":
        return False

    args: object = tool_call.get("args")

    if not isinstance(args, dict):
        return False

    if set(args) != {"a", "b"}:
        return False

    a: object = args["a"]
    b: object = args["b"]

    return type(a) is int and type(b) is int and a == EXPECTED_A and b == EXPECTED_B


# ============================================================
# Tool Calling AE1-AE7 完整验收
# ============================================================


def validate_tool(
    trace: VerificationTrace,
    context: AgentContext,
    result: object,
) -> VerificationResult:
    """验证真实 Agent 的单次工具调用闭环。"""

    verification = VerificationResult(passed=False)

    # ========================================================
    # AE1：第一轮模型工具请求
    # ========================================================

    verification.ae1 = "FAIL"
    verification.code = "AGENT_AE1_FAILED"

    if not trace.model_calls:
        return verification

    first_call = trace.model_calls[0]
    first_response = first_call.response

    if not isinstance(first_response, AIMessage):
        return verification

    if first_response.invalid_tool_calls:
        return verification

    if len(first_response.tool_calls) != 1:
        return verification

    expected_call = first_response.tool_calls[0]

    if not matches_expected_tool_call(expected_call):
        return verification

    verification.ae1 = "PASS"

    # ========================================================
    # AE2：Tools 节点开始与完成
    # ========================================================

    verification.ae2 = "FAIL"
    verification.code = "AGENT_AE2_FAILED"

    tool_events = [
        node_event_signature(event) for event in trace.node_events if event.node == "tools"
    ]

    expected_tool_events = [
        ("tools", "started", 3, None, 0),
        ("tools", "completed", None, None, 1),
    ]

    if tool_events != expected_tool_events:
        return verification

    verification.ae2 = "PASS"

    # ========================================================
    # AE3：真实工具执行一次并成功
    # ========================================================

    verification.ae3 = "FAIL"
    verification.code = "AGENT_AE3_FAILED"

    if len(trace.tool_executions) != 1:
        return verification

    execution = trace.tool_executions[0]

    if not matches_expected_tool_call(execution.tool_call):
        return verification

    if execution.tool_call != expected_call:
        return verification

    tool_message = execution.result

    if not isinstance(tool_message, ToolMessage):
        return verification

    verification.ae3 = "PASS"

    # ========================================================
    # AE4：ToolMessage 内容与调用 ID 匹配
    # ========================================================

    verification.ae4 = "FAIL"
    verification.code = "AGENT_AE4_FAILED"

    if (
        tool_message.name != EXPECTED_TOOL_NAME
        or tool_message.tool_call_id != expected_call.get("id")
        or tool_message.content != EXPECTED_RESULT
        or tool_message.status != "success"
    ):
        return verification

    verification.ae4 = "PASS"

    # ========================================================
    # AE5：完整工作流回环及节点事件
    # ========================================================

    verification.ae5 = "FAIL"
    verification.code = "AGENT_AE5_FAILED"

    actual_events = [node_event_signature(event) for event in trace.node_events]

    expected_events = [
        ("agent", "started", 2, 0, None),
        ("agent", "completed", None, 1, None),
        ("tools", "started", 3, None, 0),
        ("tools", "completed", None, None, 1),
        ("agent", "started", 4, 1, None),
        ("agent", "completed", None, 2, None),
    ]

    if actual_events != expected_events:
        return verification

    if len(trace.model_calls) != 2:
        return verification

    verification.ae5 = "PASS"

    # ========================================================
    # AE6：第二轮模型消息历史
    # ========================================================

    verification.ae6 = "FAIL"
    verification.code = "AGENT_AE6_FAILED"

    if not matches_initial_messages(
        first_call.messages,
        context,
    ):
        return verification

    second_call = trace.model_calls[1]
    second_messages = second_call.messages

    if len(second_messages) != 4:
        return verification

    # 初始系统消息对象必须保留。
    if second_messages[0] is not first_call.messages[0]:
        return verification

    # 初始用户消息对象必须保留。
    if second_messages[1] is not first_call.messages[1]:
        return verification

    # 第一轮模型响应必须原样进入第二轮历史。
    if second_messages[2] is not first_response:
        return verification

    # 真实工具结果必须原样进入第二轮历史。
    if second_messages[3] is not tool_message:
        return verification

    verification.ae6 = "PASS"

    # ========================================================
    # AE7：最终模型回答及业务结果
    # ========================================================

    verification.ae7 = "FAIL"
    verification.code = "AGENT_AE7_FAILED"

    if not matches_final_response(
        second_call.response,
        EXPECTED_RESULT,
    ):
        return verification

    if not matches_agent_result(
        result,
        context,
        EXPECTED_RESULT,
    ):
        return verification

    verification.ae7 = "PASS"

    # ========================================================
    # 所有证据通过
    # ========================================================

    verification.passed = True
    verification.code = None

    return verification


# ============================================================
# Token 用量统计
# ============================================================


def extract_token_usage(
    response: AIMessage | None,
) -> TokenUsage | None:
    """从模型响应中提取标准 Token 用量。"""

    if response is None:
        return None

    metadata = response.usage_metadata

    if metadata is None:
        return None

    input_tokens: object = metadata.get("input_tokens")
    output_tokens: object = metadata.get("output_tokens")
    total_tokens: object = metadata.get("total_tokens")

    if (
        type(input_tokens) is not int
        or type(output_tokens) is not int
        or type(total_tokens) is not int
    ):
        return None

    if input_tokens < 0 or output_tokens < 0 or total_tokens < 0:
        return None

    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def sum_token_usage(
    usages: list[TokenUsage],
) -> TokenUsage:
    """累加已经取得的 Token 用量。"""

    return TokenUsage(
        input_tokens=sum(usage.input_tokens for usage in usages),
        output_tokens=sum(usage.output_tokens for usage in usages),
        total_tokens=sum(usage.total_tokens for usage in usages),
    )


def summarize_usage(
    trace: VerificationTrace,
) -> UsageSummary:
    """统计每轮、最后一轮以及累计 Token 用量。"""

    rounds = [extract_token_usage(record.response) for record in trace.model_calls]

    known_usages = [usage for usage in rounds if usage is not None]

    final = rounds[-1] if rounds else None

    # 没有任何已知用量。
    if not known_usages:
        return UsageSummary(
            rounds=rounds,
            final=final,
            accumulated=None,
            known=None,
            status="UNAVAILABLE",
        )

    known = sum_token_usage(known_usages)

    # 所有模型调用的用量均完整。
    if len(known_usages) == len(rounds):
        return UsageSummary(
            rounds=rounds,
            final=final,
            accumulated=known,
            known=known,
            status="COMPLETE",
        )

    # 仅能提供部分已知用量。
    return UsageSummary(
        rounds=rounds,
        final=final,
        accumulated=None,
        known=known,
        status="PARTIAL",
    )


def print_token_usage(
    label: str,
    usage: TokenUsage | None,
) -> None:
    """输出单次或累计 Token 用量。"""

    if usage is None:
        print(f"{label}: UNAVAILABLE")
        return

    print(
        f"{label}: "
        f"input={usage.input_tokens}, "
        f"output={usage.output_tokens}, "
        f"total={usage.total_tokens}"
    )


def print_usage(
    summary: UsageSummary,
) -> None:
    """输出完整 Token 用量报告。"""

    print("\n========== Token Usage ==========")

    for index, usage in enumerate(
        summary.rounds,
        start=1,
    ):
        print_token_usage(
            f"Round {index}",
            usage,
        )

    print_token_usage(
        "Final round",
        summary.final,
    )

    print_token_usage(
        "Accumulated",
        summary.accumulated,
    )

    if summary.status == "PARTIAL":
        print_token_usage(
            "Known subtotal",
            summary.known,
        )

    print(f"Usage status: {summary.status}")


# ============================================================
# CLI 参数解析
# ============================================================


def parse_args(
    argv: list[str] | None = None,
) -> ScriptArgs:
    """解析真实 Agent 验证脚本命令行参数。"""

    parser = argparse.ArgumentParser(
        description="KnowledgeAgent 真实 LangGraph Agent 验证",
    )

    parser.add_argument(
        "--mode",
        choices=["check", "direct", "tool"],
        default="check",
        help="验证模式，默认 check，不发送模型请求",
    )

    parser.add_argument(
        "--provider",
        choices=["deepseek", "qwen"],
        default=None,
        help="覆盖当前模型提供商配置",
    )

    namespace = parser.parse_args(argv)

    raw_mode: object = namespace.mode
    raw_provider: object = namespace.provider

    mode: VerificationMode

    if raw_mode == "check":
        mode = "check"
    elif raw_mode == "direct":
        mode = "direct"
    elif raw_mode == "tool":
        mode = "tool"
    else:
        raise ValueError("不支持的验证模式")

    provider: ProviderName | None

    if raw_provider is None:
        provider = None
    elif raw_provider == "deepseek":
        provider = "deepseek"
    elif raw_provider == "qwen":
        provider = "qwen"
    else:
        raise ValueError("不支持的模型提供商")

    return ScriptArgs(
        mode=mode,
        provider=provider,
    )


def load_verification_settings(
    provider: ProviderName | None,
) -> Settings:
    """加载当前配置，必要时临时覆盖模型提供商。"""

    if provider is None:
        return load_settings()

    env_key = "LLM_PROVIDER"

    previous_provider = os.environ.get(env_key)

    try:
        os.environ[env_key] = provider

        return load_settings()

    finally:
        if previous_provider is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = previous_provider


def build_context(
    mode: VerificationMode,
) -> AgentContext:
    """根据验证模式构造固定的 Agent 请求。"""

    if mode == "direct":
        query = DIRECT_QUERY

    elif mode == "tool":
        query = TOOL_QUERY

    else:
        raise ValueError(
            "check 模式不需要构造 Agent 请求",
        )

    return AgentContext(
        session_id=f"verification-{mode}-session",
        request_id=f"verification-{mode}-request",
        user_id="verification-user",
        query=query,
    )


def validate(
    mode: VerificationMode,
    trace: VerificationTrace,
    context: AgentContext,
    result: object,
) -> VerificationResult:
    """根据验证模式执行对应的证据验收。"""

    if mode == "direct":
        return validate_direct(
            trace,
            context,
            result,
        )

    if mode == "tool":
        return validate_tool(
            trace,
            context,
            result,
        )

    raise ValueError(
        "check 模式不需要进行响应验收",
    )


# ============================================================
# 验收报告
# ============================================================


def print_verification(
    mode: VerificationMode,
    trace: VerificationTrace,
    verification: VerificationResult,
) -> None:
    """输出经过筛选的 Agent 验收报告。"""

    print("\n========== Agent Verification ==========")

    print(f"Mode: {mode}")

    print(f"LLM calls: {len(trace.model_calls)}")

    print(f"Tool attempts: {len(trace.tool_executions)}")

    successful_tools = sum(record.result is not None for record in trace.tool_executions)

    print(f"Tool successes: {successful_tools}")

    print(f"Node events: {len(trace.node_events)}")

    if mode == "tool":
        print("\n========== Tool Evidence ==========")

        print(f"AE1: {verification.ae1}")
        print(f"AE2: {verification.ae2}")
        print(f"AE3: {verification.ae3}")
        print(f"AE4: {verification.ae4}")
        print(f"AE5: {verification.ae5}")
        print(f"AE6: {verification.ae6}")
        print(f"AE7: {verification.ae7}")

    if verification.passed:
        expected_answer = EXPECTED_DIRECT_RESPONSE if mode == "direct" else EXPECTED_RESULT

        print("AgentResult: PASS")
        print(f"Final answer: {expected_answer}")

    else:
        print("Final answer: [omitted]")

    if verification.code is not None:
        print(f"Error code: {verification.code}")

    status = "PASS" if verification.passed else "FAIL"

    print(f"Verification: {status}")


# ============================================================
# CLI 执行入口
# ============================================================


def main(
    argv: list[str] | None = None,
) -> int:
    """初始化真实 Agent 并执行指定验证场景。"""

    args = parse_args(argv)

    mode = args.mode

    trace = VerificationTrace()

    context: AgentContext | None = None

    result: AgentResult | None = None

    try:
        # 一、加载配置并初始化应用日志。
        settings = load_verification_settings(
            args.provider,
        )

        setup_logging(settings.app.log_level)

        # 二、创建真实模型。
        model = create_chat_model(settings)

        # 三、注册真实测试工具。
        registry = ToolRegistry()

        registry.register(add_numbers)

        # 四、先绑定工具，再添加模型观察器。
        bound_model = model.bind_tools(
            registry.list_tools(),
            tool_choice="auto",
        )

        observed_model = ObservedModel(
            bound_model,
            trace,
        ).as_runnable()

        # 五、创建真实 LLMClient 和工具执行器。
        client = LLMClient(observed_model)

        executor = ObservedToolExecutor(
            registry,
            trace,
        )

        # 六、构建真实 KnowledgeAgent。
        agent = KnowledgeAgent(
            client,
            executor,
        )

        # 七、输出安全的初始化信息。
        print("========== Agent Initialization ==========")

        print(f"Provider: {settings.llm.provider}")
        print(f"Configured model: {model.model_name}")
        print(f"Mode: {mode}")
        print(f"Registered tools: {EXPECTED_TOOL_NAME}")
        print(f"Temperature: {settings.llm.temperature}")
        print(f"Max retries: {settings.llm.max_retries}")

        # 八、check 模式不得执行 Agent.run()。
        if mode == "check":
            if trace.model_calls or trace.tool_executions or trace.node_events:
                print("Error code: CHECK_UNEXPECTED_EXECUTION")
                print("Verification: FAIL")

                return 1

            print("Agent initialization: PASS")
            print("LLM calls: 0")
            print("Tool attempts: 0")
            print("Node events: 0")
            print("No API request was sent.")
            print("Verification: PASS")

            return 0

        # 九、真实验证必须关闭自动重试并使用固定温度。
        if settings.llm.temperature != 0 or settings.llm.max_retries != 0:
            print("Error code: INVALID_VERIFICATION_SETTINGS")
            print("Set LLM_TEMPERATURE=0 and LLM_MAX_RETRIES=0.")
            print("Verification: FAIL")

            return 1

        # 十、构造固定验证请求。
        context = build_context(mode)

        # 十一、执行真实 LangGraph Agent。
        with NodeEventRecorder(trace):
            result = asyncio.run(agent.run(context))

        # 十二、完成证据验收。
        verification = validate(
            mode,
            trace,
            context,
            result,
        )

        print_verification(
            mode,
            trace,
            verification,
        )

        print_usage(
            summarize_usage(trace),
        )

        return 0 if verification.passed else 1

    except (
        ConfigurationError,
        LLMError,
        ToolError,
        AgentError,
    ) as exc:
        # 已知业务异常只输出统一错误码。
        # 不输出原始异常、cause 或 SDK 响应。

        if mode == "check":
            print(f"Error code: {exc.code}")
            print("Verification: FAIL")

            return 1

        if context is not None:
            verification = validate(
                mode,
                trace,
                context,
                result,
            )

            # 已知业务异常优先于脚本证据错误码。
            verification.passed = False
            verification.code = exc.code

        else:
            verification = VerificationResult(
                passed=False,
                code=exc.code,
            )

        print_verification(
            mode,
            trace,
            verification,
        )

        print_usage(
            summarize_usage(trace),
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
