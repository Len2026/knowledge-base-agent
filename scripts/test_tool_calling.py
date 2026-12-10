"""DeepSeek 与 Qwen 真实 Tool Calling 验证脚本。"""

import argparse
import asyncio
import json
import logging
from dataclasses import dataclass, field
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
from langchain_core.runnables import Runnable, RunnableLambda

from knowledge_base_agent.config.settings import get_settings
from knowledge_base_agent.core.exceptions import (
    ConfigurationError,
    LLMError,
    ToolError,
)
from knowledge_base_agent.core.logging import setup_logging
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.llm.factory import create_chat_model
from knowledge_base_agent.tools.executor import ToolExecutor
from knowledge_base_agent.tools.registry import ToolRegistry
from knowledge_base_agent.tools.runner import SingleToolRunner
from knowledge_base_agent.tools.test_tools import add_numbers

logger = logging.getLogger("knowledge_base_agent.scripts.test_tool_calling")

VerificationMode = Literal["check", "direct", "tool"]
ExecutionMode = Literal["sync", "async"]
EvidenceStatus = Literal["PASS", "FAIL", "NOT_RUN"]

EXPECTED_TOOL_NAME = "add_numbers"
EXPECTED_A = 123
EXPECTED_B = 456
EXPECTED_RESULT = "579"
EXPECTED_DIRECT_RESPONSE = "READY"


@dataclass
class ModelCallRecord:
    """单次模型请求及响应记录。"""

    messages: list[BaseMessage]
    response: AIMessage | None = None


@dataclass
class ToolExecutionRecord:
    """单次工具执行尝试及结果记录。"""

    tool_call: ToolCall
    result: ToolMessage | None = None


@dataclass
class VerificationTrace:
    """单次验证场景的完整观察记录。"""

    model_calls: list[ModelCallRecord] = field(default_factory=list)
    tool_executions: list[ToolExecutionRecord] = field(default_factory=list)


@dataclass
class VerificationResult:
    """脚本验收结果，不属于正式业务模型。"""

    passed: bool
    code: str | None = None

    e1: EvidenceStatus = "NOT_RUN"
    e2: EvidenceStatus = "NOT_RUN"
    e3: EvidenceStatus = "NOT_RUN"
    e4: EvidenceStatus = "NOT_RUN"


@dataclass
class TokenUsage:
    """单次响应或累计 Token 用量。"""

    input_tokens: int
    output_tokens: int
    total_tokens: int


@dataclass
class UsageSummary:
    """完整验证过程的 Token 统计。"""

    rounds: list[TokenUsage | None]
    final: TokenUsage | None
    accumulated: TokenUsage | None
    known: TokenUsage | None
    complete: bool


def parse_args() -> argparse.Namespace:
    """解析验证脚本命令行参数。"""

    parser = argparse.ArgumentParser(description="Knowledge Agent 真实 Tool Calling 验证")

    parser.add_argument(
        "--mode",
        choices=["check", "direct", "tool"],
        default="check",
        help="验证模式，默认 check，不发送真实请求",
    )

    parser.add_argument(
        "--execution",
        choices=["sync", "async"],
        default="sync",
        help="执行方式，默认同步",
    )

    return parser.parse_args()


def build_messages(
    mode: VerificationMode,
) -> list[BaseMessage]:
    """构造固定的验证消息，不接受任意用户输入。"""

    if mode == "direct":
        return [
            SystemMessage(
                content=(
                    "你是一个知识库助手。\n"
                    "请根据用户任务判断是否需要使用已绑定的工具。\n"
                    "如果任务不需要工具，直接回答。"
                )
            ),
            HumanMessage(content="请直接回复 READY，不需要调用任何工具。"),
        ]

    if mode == "tool":
        return [
            SystemMessage(
                content=(
                    "你是一个能够调用工具的知识库助手。\n"
                    "当用户明确要求调用工具时，必须使用对应工具，"
                    "不得自行计算后跳过工具调用。\n"
                    "每次只允许调用一个工具。\n"
                    "收到工具执行结果后，直接依据结果回答，"
                    "不再调用工具。"
                )
            ),
            HumanMessage(
                content=(
                    "请实际调用 add_numbers 工具计算 123 + 456。\n"
                    "参数 a 为 123，参数 b 为 456。\n"
                    "收到工具结果后，只回复最终数字。"
                )
            ),
        ]

    raise ValueError("check 模式不需要构建模型消息")


def create_observed_model(
    model: Runnable[LanguageModelInput, AIMessage],
    trace: VerificationTrace,
) -> Runnable[LanguageModelInput, BaseMessage]:
    """包装绑定后的模型，记录真实请求与响应。"""

    def record_request(
        value: LanguageModelInput,
    ) -> ModelCallRecord:
        """记录模型请求的独立消息列表快照。"""

        if not isinstance(value, list):
            raise TypeError("验证脚本只接受消息列表")

        messages: list[BaseMessage] = []

        for message in value:
            if not isinstance(message, BaseMessage):
                raise TypeError("验证脚本收到非法消息对象")

            messages.append(message)

        record = ModelCallRecord(messages=messages)
        trace.model_calls.append(record)

        logger.debug(
            "Observed model request: round=%d, messages=%d",
            len(trace.model_calls),
            len(messages),
        )

        return record

    def invoke(
        value: LanguageModelInput,
    ) -> BaseMessage:
        """观察同步模型调用。"""

        record = record_request(value)

        response = model.invoke(value)

        record.response = response

        return response

    async def ainvoke(
        value: LanguageModelInput,
    ) -> BaseMessage:
        """观察异步模型调用。"""

        record = record_request(value)

        response = await model.ainvoke(value)

        record.response = response

        return response

    return RunnableLambda(
        invoke,
        afunc=ainvoke,
    )


class ObservedToolExecutor(ToolExecutor):
    """仅用于验证脚本的工具执行观察器。"""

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
        """记录真实同步工具执行。"""

        record = ToolExecutionRecord(
            tool_call=tool_call,
        )

        self._trace.tool_executions.append(record)

        result = super().execute(tool_call)

        record.result = result

        return result

    async def aexecute(
        self,
        tool_call: ToolCall,
    ) -> ToolMessage:
        """记录真实异步工具执行。"""

        record = ToolExecutionRecord(
            tool_call=tool_call,
        )

        self._trace.tool_executions.append(record)

        result = await super().aexecute(tool_call)

        record.result = result

        return result


def matches_text(
    response: AIMessage,
    expected: str,
) -> bool:
    """严格检查文本内容及最终工具请求状态。"""

    return (
        isinstance(response.content, str)
        and response.content.strip() == expected
        and not response.tool_calls
        and not response.invalid_tool_calls
    )


def matches_tool_request(
    tool_call: ToolCall,
) -> bool:
    """验证模型生成的工具名称、参数和调用 ID。"""

    name = tool_call.get("name")
    args = tool_call.get("args")
    call_id = tool_call.get("id")

    if name != EXPECTED_TOOL_NAME:
        return False

    if not isinstance(call_id, str) or not call_id.strip():
        return False

    if not isinstance(args, dict):
        return False

    if set(args) != {"a", "b"}:
        return False

    a = args["a"]
    b = args["b"]

    return type(a) is int and type(b) is int and a == EXPECTED_A and b == EXPECTED_B


def matches_messages(
    actual: list[BaseMessage],
    expected: list[BaseMessage],
) -> bool:
    """比较完整消息数据及顺序。"""

    if len(actual) != len(expected):
        return False

    return all(
        type(left) is type(right) and left.model_dump() == right.model_dump()
        for left, right in zip(actual, expected)
    )


def validate_direct(
    trace: VerificationTrace,
    initial_messages: list[BaseMessage],
    final_response: AIMessage | None,
) -> VerificationResult:
    """验证绑定工具后的普通回答路径。"""

    if trace.tool_executions:
        return VerificationResult(
            passed=False,
            code="DIRECT_UNEXPECTED_TOOL_CALL",
        )

    for record in trace.model_calls:
        response = record.response

        if response is not None and (response.tool_calls or response.invalid_tool_calls):
            return VerificationResult(
                passed=False,
                code="DIRECT_UNEXPECTED_TOOL_CALL",
            )

    if len(trace.model_calls) != 1 or final_response is None:
        return VerificationResult(
            passed=False,
            code="DIRECT_RESPONSE_MISMATCH",
        )

    record = trace.model_calls[0]

    if (
        not matches_messages(
            record.messages,
            initial_messages,
        )
        or record.response is not final_response
        or not matches_text(
            final_response,
            EXPECTED_DIRECT_RESPONSE,
        )
    ):
        return VerificationResult(
            passed=False,
            code="DIRECT_RESPONSE_MISMATCH",
        )

    return VerificationResult(passed=True)


def validate_tool(
    trace: VerificationTrace,
    initial_messages: list[BaseMessage],
    final_response: AIMessage | None,
) -> VerificationResult:
    """按照 E1-E4 检查完整工具执行证据链。"""

    result = VerificationResult(passed=False)

    def fail(code: str) -> None:
        """保留首次发现的验证失败标识。"""

        if result.code is None:
            result.code = code

    first_response: AIMessage | None = None
    expected_call: ToolCall | None = None
    tool_message: ToolMessage | None = None

    # E1：真实模型工具请求
    if trace.model_calls:
        first_response = trace.model_calls[0].response

    if first_response is not None:
        if not first_response.tool_calls and not first_response.invalid_tool_calls:
            result.e1 = "FAIL"
            fail("EXPECTED_TOOL_CALL_MISSING")

        elif first_response.invalid_tool_calls or len(first_response.tool_calls) != 1:
            result.e1 = "FAIL"
            fail("TOOL_REQUEST_MISMATCH")

        else:
            expected_call = first_response.tool_calls[0]

            if matches_tool_request(expected_call):
                result.e1 = "PASS"
            else:
                result.e1 = "FAIL"
                fail("TOOL_REQUEST_MISMATCH")

    # E2：真实工具执行结果
    if trace.tool_executions:
        if len(trace.tool_executions) != 1:
            result.e2 = "FAIL"
            fail("TOOL_EXECUTION_MISMATCH")

        else:
            execution = trace.tool_executions[0]
            tool_message = execution.result

            if tool_message is not None:
                if (
                    expected_call is not None
                    and execution.tool_call == expected_call
                    and matches_tool_request(execution.tool_call)
                    and isinstance(
                        tool_message,
                        ToolMessage,
                    )
                    and tool_message.content == EXPECTED_RESULT
                    and tool_message.name == EXPECTED_TOOL_NAME
                    and tool_message.tool_call_id == expected_call.get("id")
                ):
                    result.e2 = "PASS"
                else:
                    result.e2 = "FAIL"
                    fail("TOOL_EXECUTION_MISMATCH")

    # E3：第二轮模型请求
    if len(trace.model_calls) >= 2:
        first_record = trace.model_calls[0]
        second_record = trace.model_calls[1]

        if (
            first_response is not None
            and tool_message is not None
            and expected_call is not None
            and len(initial_messages) == 2
            and first_record.messages is not second_record.messages
            and matches_messages(
                first_record.messages,
                initial_messages,
            )
            and matches_messages(
                second_record.messages,
                [
                    *initial_messages,
                    first_response,
                    tool_message,
                ],
            )
            and tool_message.content == EXPECTED_RESULT
            and tool_message.tool_call_id == expected_call.get("id")
        ):
            result.e3 = "PASS"

        else:
            result.e3 = "FAIL"
            fail("TOOL_MESSAGE_MISMATCH")

    # E4：最终模型响应
    if len(trace.model_calls) >= 2:
        second_response = trace.model_calls[1].response

        if second_response is not None:
            if (
                final_response is second_response
                and len(trace.model_calls) == 2
                and len(trace.tool_executions) == 1
                and matches_text(
                    second_response,
                    EXPECTED_RESULT,
                )
            ):
                result.e4 = "PASS"

            else:
                result.e4 = "FAIL"
                fail("TOOL_FINAL_RESPONSE_MISMATCH")

    # 全部证据成立才通过验收
    result.passed = (
        result.e1 == "PASS" and result.e2 == "PASS" and result.e3 == "PASS" and result.e4 == "PASS"
    )

    if not result.passed and result.code is None:
        if result.e1 != "PASS":
            fail("TOOL_REQUEST_MISMATCH")
        elif result.e2 != "PASS":
            fail("TOOL_EXECUTION_MISMATCH")
        elif result.e3 != "PASS":
            fail("TOOL_MESSAGE_MISMATCH")
        else:
            fail("TOOL_FINAL_RESPONSE_MISMATCH")

    return result


def read_usage(
    response: AIMessage | None,
) -> TokenUsage | None:
    """读取实际模型响应提供的 Token 用量。"""

    if response is None:
        return None

    usage = response.usage_metadata

    if usage is None:
        return None

    return TokenUsage(
        input_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
        total_tokens=usage["total_tokens"],
    )


def sum_usage(
    usages: list[TokenUsage],
) -> TokenUsage:
    """汇总已知 Token 用量。"""

    return TokenUsage(
        input_tokens=sum(usage.input_tokens for usage in usages),
        output_tokens=sum(usage.output_tokens for usage in usages),
        total_tokens=sum(usage.total_tokens for usage in usages),
    )


def summarize_usage(
    trace: VerificationTrace,
    final_response: AIMessage | None,
) -> UsageSummary:
    """分别统计逐轮、最终响应和累计 Token。"""

    rounds = [read_usage(record.response) for record in trace.model_calls]

    known_rounds = [usage for usage in rounds if usage is not None]

    complete = bool(rounds) and len(known_rounds) == len(rounds)

    known = sum_usage(known_rounds) if known_rounds else None

    return UsageSummary(
        rounds=rounds,
        final=read_usage(final_response),
        accumulated=known if complete else None,
        known=known,
        complete=complete,
    )


def print_token_usage(
    title: str,
    usage: TokenUsage | None,
) -> None:
    """输出一组 Token 信息。"""

    print(f"{title}:")

    if usage is None:
        print("  Input tokens: N/A")
        print("  Output tokens: N/A")
        print("  Total tokens: N/A")
        return

    print(f"  Input tokens: {usage.input_tokens}")
    print(f"  Output tokens: {usage.output_tokens}")
    print(f"  Total tokens: {usage.total_tokens}")


def print_usage(summary: UsageSummary) -> None:
    """展示逐轮及累计用量。"""

    print("\n========== Token Usage ==========")

    if not summary.rounds:
        print("Token usage: Not applicable")
        return

    for index, usage in enumerate(
        summary.rounds,
        start=1,
    ):
        print_token_usage(
            f"Round {index}",
            usage,
        )

    print_token_usage(
        "Final response usage",
        summary.final,
    )

    print_token_usage(
        "Accumulated usage",
        summary.accumulated,
    )

    print(f"Usage complete: {summary.complete}")

    if not summary.complete:
        print_token_usage(
            "Known usage subtotal",
            summary.known,
        )

        status = "PARTIAL" if summary.known is not None else "UNAVAILABLE"

        print(f"Usage status: {status}")

        logger.warning(
            "Token usage incomplete: status=%s",
            status,
        )

    else:
        print("Usage status: COMPLETE")


def print_verification(
    mode: VerificationMode,
    trace: VerificationTrace,
    result: VerificationResult,
    final_response: AIMessage | None,
) -> None:
    """展示安全的验证结果及证据链。"""

    print("\n========== Verification ==========")

    print(f"LLM calls: {len(trace.model_calls)}")
    print(f"Tool executions: {len(trace.tool_executions)}")

    if mode == "tool":
        print("\n========== E1: Tool request ==========")

        if result.e1 == "PASS":
            response = trace.model_calls[0].response

            if response is not None:
                call = response.tool_calls[0]

                print(f"Tool name: {EXPECTED_TOOL_NAME}")

                print(
                    "Arguments:",
                    json.dumps(
                        {
                            "a": EXPECTED_A,
                            "b": EXPECTED_B,
                        },
                        ensure_ascii=False,
                    ),
                )

                print(f"Tool call ID: {call.get('id')}")

        print(f"Result: {result.e1}")

        print("\n========== E2: Tool execution ==========")

        if result.e2 == "PASS":
            message = trace.tool_executions[0].result

            if message is not None:
                print(f"Tool result: {message.content}")
                print("Result type: ToolMessage")
                print(f"Tool call ID: {message.tool_call_id}")

        print(f"Result: {result.e2}")

        print("\n========== E3: Message replay ==========")

        if len(trace.model_calls) >= 2:
            print(f"First request: {len(trace.model_calls[0].messages)} messages")

            print(f"Second request: {len(trace.model_calls[1].messages)} messages")

        if result.e3 == "PASS":
            print("AIMessage preserved: True")
            print(f"ToolMessage content: {EXPECTED_RESULT}")
            print("Tool call ID matched: True")

        print(f"Result: {result.e3}")

        print("\n========== E4: Final response ==========")

        if final_response is not None:
            print(
                "Remaining tool calls:",
                len(final_response.tool_calls),
            )

        print(f"Result: {result.e4}")

    expected = EXPECTED_DIRECT_RESPONSE if mode == "direct" else EXPECTED_RESULT

    if final_response is not None and matches_text(final_response, expected):
        print(f"Final answer: {expected}")

    elif final_response is not None:
        print("Final answer: [unexpected content omitted]")

    status = "PASS" if result.passed else "FAIL"

    if result.code is not None:
        print(f"Error code: {result.code}")

    print(f"Tool Calling verification: {status}")


def validate(
    mode: VerificationMode,
    trace: VerificationTrace,
    initial_messages: list[BaseMessage],
    final_response: AIMessage | None,
) -> VerificationResult:
    """根据验证模式检查已经取得的证据。"""

    if mode == "direct":
        return validate_direct(
            trace,
            initial_messages,
            final_response,
        )

    if mode == "tool":
        return validate_tool(
            trace,
            initial_messages,
            final_response,
        )

    raise ValueError("check 模式不需要响应验收")


def main() -> int:
    """初始化组件并执行指定验证场景。"""

    args = parse_args()

    mode: VerificationMode = args.mode
    execution: ExecutionMode = args.execution

    trace = VerificationTrace()

    initial_messages: list[BaseMessage] = []
    final_response: AIMessage | None = None

    try:
        settings = get_settings()

        setup_logging(settings.app.log_level)

        provider = settings.llm.provider

        model = create_chat_model(settings)

        registry = ToolRegistry()
        registry.register(add_numbers)

        bound_model = model.bind_tools(
            registry.list_tools(),
            tool_choice="auto",
        )

        observed_model = create_observed_model(
            bound_model,
            trace,
        )

        client = LLMClient(observed_model)

        executor = ObservedToolExecutor(
            registry,
            trace,
        )

        runner = SingleToolRunner(
            client,
            executor,
        )

        print(f"Provider: {provider}")
        print(f"Configured model: {model.model_name}")
        print(f"Mode: {mode}")
        print(f"Execution: {execution}")
        print(f"Registered tools: {EXPECTED_TOOL_NAME}")

        logger.info(
            "Tool Calling verification initialized: provider=%s, model=%s, mode=%s, execution=%s",
            provider,
            model.model_name,
            mode,
            execution,
        )

        # 默认 check 不允许执行模型或工具
        if mode == "check":
            print("Tool Calling components initialized successfully.")

            print("No API request was sent.")

            logger.info("Tool Calling initialization check passed")

            return 0

        if not logging.getLogger("knowledge_base_agent.tools.executor").isEnabledFor(logging.INFO):
            logger.warning(
                "Executor INFO logs may be hidden; use INFO or DEBUG for real verification"
            )

            print("Warning: Executor INFO logs may be hidden.")

        initial_messages = build_messages(mode)

        if execution == "sync":
            final_response = runner.run(list(initial_messages))

        else:
            final_response = asyncio.run(runner.arun(list(initial_messages)))

        result = validate(
            mode,
            trace,
            initial_messages,
            final_response,
        )

        print_verification(
            mode,
            trace,
            result,
            final_response,
        )

        print_usage(
            summarize_usage(
                trace,
                final_response,
            )
        )

        if not result.passed:
            logger.warning(
                "Tool Calling verification failed: code=%s",
                result.code,
            )

            return 1

        logger.info(
            "Tool Calling verification passed: mode=%s, execution=%s",
            mode,
            execution,
        )

        return 0

    except (
        ConfigurationError,
        LLMError,
        ToolError,
    ) as exc:
        logger.error(
            "Tool Calling verification failed: code=%s",
            exc.code,
        )

        if mode != "check":
            result = validate(
                mode,
                trace,
                initial_messages,
                final_response,
            )

            # 已知业务异常优先，不覆盖原有错误 code。
            result.passed = False
            result.code = exc.code

            print_verification(
                mode,
                trace,
                result,
                final_response,
            )

            print_usage(
                summarize_usage(
                    trace,
                    final_response,
                )
            )

        else:
            print(f"Error code: {exc.code}")

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
