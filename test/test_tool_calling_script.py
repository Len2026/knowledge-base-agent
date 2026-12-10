"""真实 Tool Calling 验证脚本的离线测试。"""

import asyncio
import socket
from collections.abc import Iterator
from typing import Literal, cast
from unittest.mock import Mock, patch

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.runnables import RunnableLambda

from knowledge_base_agent.core.exceptions import (
    ConfigurationError,
    LLMError,
    ToolError,
)
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.tools.registry import ToolRegistry
from knowledge_base_agent.tools.runner import SingleToolRunner
from knowledge_base_agent.tools.test_tools import add_numbers
from scripts import test_tool_calling as script

pytestmark = pytest.mark.usefixtures("restore_logger")

Mode = Literal["sync", "async"]


@pytest.fixture(autouse=True)
def block_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """禁止本测试模块建立对外网络连接。

    Windows 的 asyncio 事件循环初始化需要回环地址建自管道，
    因此只放行回环地址，其余连接一律拒绝。
    """

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def is_loopback(address: object) -> bool:
        if isinstance(address, tuple) and address:
            host = address[0]
            return isinstance(host, str) and (
                host == "localhost" or host.startswith("127.") or host == "::1"
            )
        return False

    def guarded_connect(
        sock: socket.socket,
        address: tuple[str, int] | str,
    ) -> None:
        if is_loopback(address):
            real_connect(sock, address)
            return
        raise AssertionError("Offline test attempted a network connection")

    def guarded_connect_ex(
        sock: socket.socket,
        address: tuple[str, int] | str,
    ) -> int:
        if is_loopback(address):
            return real_connect_ex(sock, address)
        raise AssertionError("Offline test attempted a network connection")

    monkeypatch.setattr(
        socket.socket,
        "connect",
        guarded_connect,
    )

    monkeypatch.setattr(
        socket.socket,
        "connect_ex",
        guarded_connect_ex,
    )


def make_call(
    call_id: str = "call_001",
    args: dict[str, object] | None = None,
    name: str = "add_numbers",
) -> ToolCall:
    """构造工具请求。"""

    return {
        "name": name,
        "args": ({"a": 123, "b": 456} if args is None else args),
        "id": call_id,
        "type": "tool_call",
    }


def make_first_response() -> AIMessage:
    """构造首次工具调用响应。"""

    return AIMessage(
        content="",
        tool_calls=[make_call()],
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
        },
    )


def make_final_response(
    text: str = "579",
) -> AIMessage:
    """构造最终模型响应。"""

    return AIMessage(
        content=text,
        usage_metadata={
            "input_tokens": 150,
            "output_tokens": 10,
            "total_tokens": 160,
        },
    )


def make_invalid_response() -> AIMessage:
    """构造非法工具请求响应。"""

    return AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "name": "add_numbers",
                "args": "PRIVATE_INVALID_JSON",
                "id": "invalid_call_001",
                "error": "Invalid JSON",
                "type": "invalid_tool_call",
            }
        ],
    )


def make_model(
    responses: list[AIMessage | BaseException],
) -> RunnableLambda[LanguageModelInput, AIMessage]:
    """构建完全离线的连续响应模型。"""

    index = 0

    def respond(
        value: LanguageModelInput,
    ) -> AIMessage:
        nonlocal index

        if index >= len(responses):
            raise AssertionError("Unexpected extra model request")

        response = responses[index]
        index += 1

        if isinstance(response, BaseException):
            raise response

        return response

    async def arespond(
        value: LanguageModelInput,
    ) -> AIMessage:
        return respond(value)

    return RunnableLambda(
        respond,
        afunc=arespond,
    )


def make_registry() -> ToolRegistry:
    """创建真实工具注册中心。"""

    registry = ToolRegistry()
    registry.register(add_numbers)

    return registry


def execute_runner(
    runner: SingleToolRunner,
    messages: list[BaseMessage],
    mode: Mode,
) -> AIMessage:
    """执行指定同步或异步路径。"""

    if mode == "sync":
        return runner.run(messages)

    return asyncio.run(runner.arun(messages))


def run_offline(
    responses: list[AIMessage | BaseException],
    mode: Mode = "sync",
    verification_mode: script.VerificationMode = "tool",
) -> tuple[
    script.VerificationTrace,
    list[BaseMessage],
    AIMessage,
]:
    """使用真实内部组件运行离线验证。"""

    trace = script.VerificationTrace()

    model = script.create_observed_model(
        make_model(responses),
        trace,
    )

    executor = script.ObservedToolExecutor(
        make_registry(),
        trace,
    )

    runner = SingleToolRunner(
        LLMClient(model),
        executor,
    )

    messages = script.build_messages(verification_mode)

    result = execute_runner(
        runner,
        list(messages),
        mode,
    )

    return trace, messages, result


def valid_tool_trace() -> tuple[
    script.VerificationTrace,
    list[BaseMessage],
    AIMessage,
]:
    """生成真实内部组件运行成功的 Trace。"""

    return run_offline(
        [
            make_first_response(),
            make_final_response(),
        ]
    )


def invoke_cli(
    monkeypatch: pytest.MonkeyPatch,
    arguments: list[str],
) -> int:
    """设置 CLI 参数并执行入口。"""

    monkeypatch.setattr(
        "sys.argv",
        ["test_tool_calling.py", *arguments],
    )

    return script.main()


@pytest.fixture
def fake_cli() -> Iterator[tuple[Mock, Mock]]:
    """提供配置与 Factory 的离线测试替身。"""

    settings = Mock()
    settings.app.log_level = "DEBUG"
    settings.llm.provider = "deepseek"

    model = Mock()
    model.model_name = "deepseek-flash"

    model.bind_tools.return_value = make_model([make_final_response("READY")])

    with (
        patch.object(
            script,
            "get_settings",
            return_value=settings,
        ),
        patch.object(
            script,
            "create_chat_model",
            return_value=model,
        ),
    ):
        yield settings, model


def test_default_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TC01：默认 check + sync。"""

    monkeypatch.setattr(
        "sys.argv",
        ["test_tool_calling.py"],
    )

    args = script.parse_args()

    assert args.mode == "check"
    assert args.execution == "sync"


@pytest.mark.parametrize(
    "mode",
    ["check", "direct", "tool"],
)
def test_valid_modes(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """TC02：合法验证模式。"""

    monkeypatch.setattr(
        "sys.argv",
        ["test_tool_calling.py", "--mode", mode],
    )

    assert script.parse_args().mode == mode


@pytest.mark.parametrize(
    "execution",
    ["sync", "async"],
)
def test_valid_execution(
    monkeypatch: pytest.MonkeyPatch,
    execution: str,
) -> None:
    """TC03：合法执行方式。"""

    monkeypatch.setattr(
        "sys.argv",
        [
            "test_tool_calling.py",
            "--execution",
            execution,
        ],
    )

    assert script.parse_args().execution == execution


@pytest.mark.parametrize(
    "argument",
    ["--mode", "--execution"],
)
def test_invalid_arguments(
    monkeypatch: pytest.MonkeyPatch,
    argument: str,
) -> None:
    """TC04-TC05：非法 CLI 参数返回 2。"""

    with pytest.raises(SystemExit) as exc_info:
        invoke_cli(
            monkeypatch,
            [argument, "invalid"],
        )

    assert exc_info.value.code == 2


def test_help_does_not_initialize(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TC06：帮助模式不初始化任何组件。"""

    with patch.object(script, "get_settings") as settings:
        with pytest.raises(SystemExit) as exc_info:
            invoke_cli(monkeypatch, ["--help"])

    assert exc_info.value.code == 0
    settings.assert_not_called()

    output = capsys.readouterr().out

    assert "--mode" in output
    assert "--execution" in output


@pytest.mark.parametrize(
    ("provider", "model_name"),
    [
        ("deepseek", "deepseek-flash"),
        ("qwen", "qwen4-max"),
    ],
)
def test_provider_configuration(
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: tuple[Mock, Mock],
    provider: str,
    model_name: str,
) -> None:
    """TB01：原有配置传给 Factory。"""

    settings, model = fake_cli

    settings.llm.provider = provider
    model.model_name = model_name

    assert invoke_cli(monkeypatch, []) == 0

    factory = cast(Mock, script.create_chat_model)

    factory.assert_called_once_with(settings)


def test_registered_tools(
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: tuple[Mock, Mock],
) -> None:
    """TB02：只绑定 add_numbers。"""

    _, model = fake_cli

    assert invoke_cli(monkeypatch, []) == 0

    tools = model.bind_tools.call_args.args[0]

    assert len(tools) == 1
    assert tools[0] is add_numbers


def test_bind_tools_auto(
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: tuple[Mock, Mock],
) -> None:
    """TB03：绑定一次并采用 auto 策略。"""

    _, model = fake_cli

    assert invoke_cli(monkeypatch, []) == 0

    model.bind_tools.assert_called_once()

    assert model.bind_tools.call_args.kwargs["tool_choice"] == "auto"


def test_no_extra_binding_parameters(
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: tuple[Mock, Mock],
) -> None:
    """TB04：不附加提供商专属绑定参数。"""

    _, model = fake_cli

    assert invoke_cli(monkeypatch, []) == 0

    assert model.bind_tools.call_args.kwargs == {
        "tool_choice": "auto",
    }


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--mode", "check", "--execution", "async"],
    ],
    ids=["default", "async-check"],
)
def test_check_does_not_execute(
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: tuple[Mock, Mock],
    arguments: list[str],
) -> None:
    """TB05-TB06：check 不执行模型、工具或事件循环。"""

    _, model = fake_cli

    bound = Mock(spec=["invoke", "ainvoke"])

    model.bind_tools.return_value = bound

    with (
        patch.object(
            script.SingleToolRunner,
            "run",
        ) as run,
        patch.object(
            script.SingleToolRunner,
            "arun",
        ) as arun,
        patch.object(
            script.ObservedToolExecutor,
            "execute",
        ) as execute,
        patch.object(
            script.ObservedToolExecutor,
            "aexecute",
        ) as aexecute,
        patch.object(
            script.LLMClient,
            "invoke",
        ) as invoke,
        patch.object(
            script.LLMClient,
            "ainvoke",
        ) as ainvoke,
        patch.object(
            script.asyncio,
            "run",
        ) as event_loop,
    ):
        assert (
            invoke_cli(
                monkeypatch,
                arguments,
            )
            == 0
        )

    for method in [
        run,
        arun,
        execute,
        aexecute,
        invoke,
        ainvoke,
        event_loop,
        bound.invoke,
        bound.ainvoke,
    ]:
        method.assert_not_called()


def test_shared_registry(
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: tuple[Mock, Mock],
) -> None:
    """TB07：模型绑定与工具执行使用同一个注册中心。"""

    _, model = fake_cli

    registry = ToolRegistry()

    with (
        patch.object(
            script,
            "ToolRegistry",
            return_value=registry,
        ),
        patch.object(
            script,
            "ObservedToolExecutor",
            wraps=script.ObservedToolExecutor,
        ) as executor,
    ):
        assert invoke_cli(monkeypatch, []) == 0

    assert executor.call_args.args[0] is registry

    assert model.bind_tools.call_args.args[0] == (registry.list_tools())


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_observed_model_delegation(mode: Mode) -> None:
    """TO01：只委托一次底层模型调用。"""

    trace = script.VerificationTrace()

    response = make_final_response()

    source = make_model([response])

    observed = script.create_observed_model(
        source,
        trace,
    )

    messages = script.build_messages("tool")

    if mode == "sync":
        result = observed.invoke(messages)
    else:
        result = asyncio.run(observed.ainvoke(messages))

    assert result is response
    assert len(trace.model_calls) == 1

    assert trace.model_calls[0].messages == messages
    assert trace.model_calls[0].response is response


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_observed_model_snapshots(mode: Mode) -> None:
    """TO02：连续请求保存独立列表快照。"""

    trace, messages, _ = run_offline(
        [
            make_first_response(),
            make_final_response(),
        ],
        mode,
    )

    first = trace.model_calls[0].messages
    second = trace.model_calls[1].messages

    assert first is not second
    assert first is not messages
    assert second is not messages

    assert len(first) == 2
    assert len(second) == 4
    assert len(messages) == 2


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_observed_response_preserved(mode: Mode) -> None:
    """TO03：保存完整原始 AIMessage。"""

    first = make_first_response()
    first.additional_kwargs["provider_data"] = "original"

    original = first.model_dump()

    trace, _, _ = run_offline(
        [first, make_final_response()],
        mode,
    )

    assert trace.model_calls[0].response is first
    assert first.model_dump() == original

    replayed = trace.model_calls[1].messages[-2]

    assert replayed.model_dump() == original


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_observed_model_error(mode: Mode) -> None:
    """TO04：模型异常原样传播。"""

    trace = script.VerificationTrace()

    original = LLMError(
        message="Simulated timeout",
        code="LLM_TIMEOUT",
    )

    observed = script.create_observed_model(
        make_model([original]),
        trace,
    )

    messages = script.build_messages("tool")

    with pytest.raises(LLMError) as exc_info:
        if mode == "sync":
            observed.invoke(messages)
        else:
            asyncio.run(observed.ainvoke(messages))

    assert exc_info.value is original
    assert len(trace.model_calls) == 1

    assert trace.model_calls[0].response is None


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_observed_real_executor(mode: Mode) -> None:
    """TO05：委托真实工具执行。"""

    trace = script.VerificationTrace()

    executor = script.ObservedToolExecutor(
        make_registry(),
        trace,
    )

    call = make_call()

    if mode == "sync":
        result = executor.execute(call)
    else:
        result = asyncio.run(executor.aexecute(call))

    assert isinstance(result, ToolMessage)
    assert result.content == "579"
    assert result.tool_call_id == call["id"]

    assert len(trace.tool_executions) == 1

    record = trace.tool_executions[0]

    assert record.tool_call is call
    assert record.result is result


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_observed_executor_error(mode: Mode) -> None:
    """TO06：工具异常传播并保留未完成记录。"""

    trace = script.VerificationTrace()

    executor = script.ObservedToolExecutor(
        make_registry(),
        trace,
    )

    original = ToolError(
        message="Simulated tool failure",
        code="TOOL_EXECUTION_ERROR",
    )

    method_name = "execute" if mode == "sync" else "aexecute"

    with patch.object(
        script.ToolExecutor,
        method_name,
        side_effect=original,
    ):
        with pytest.raises(ToolError) as exc_info:
            if mode == "sync":
                executor.execute(make_call())
            else:
                asyncio.run(executor.aexecute(make_call()))

    assert exc_info.value is original

    assert len(trace.tool_executions) == 1
    assert trace.tool_executions[0].result is None


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_direct_verification(mode: Mode) -> None:
    """TE01：普通回答通过验收。"""

    trace, messages, final = run_offline(
        [make_final_response("READY")],
        mode,
        "direct",
    )

    result = script.validate_direct(
        trace,
        messages,
        final,
    )

    assert result.passed
    assert result.code is None
    assert len(trace.model_calls) == 1
    assert trace.tool_executions == []


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_complete_tool_evidence(mode: Mode) -> None:
    """TE02：完整 E1-E4 证据链通过。"""

    trace, messages, final = run_offline(
        [
            make_first_response(),
            make_final_response(),
        ],
        mode,
    )

    result = script.validate_tool(
        trace,
        messages,
        final,
    )

    assert result.passed
    assert result.code is None

    assert [
        result.e1,
        result.e2,
        result.e3,
        result.e4,
    ] == ["PASS"] * 4


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_tool_direct_answer_rejected(mode: Mode) -> None:
    """TE03：直接回答正确数字不能通过工具验收。"""

    trace, messages, final = run_offline(
        [make_final_response()],
        mode,
    )

    result = script.validate_tool(
        trace,
        messages,
        final,
    )

    assert not result.passed
    assert result.code == "EXPECTED_TOOL_CALL_MISSING"

    assert result.e1 == "FAIL"
    assert result.e2 == "NOT_RUN"
    assert result.e3 == "NOT_RUN"
    assert result.e4 == "NOT_RUN"

    assert trace.tool_executions == []


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_direct_unexpected_tool(mode: Mode) -> None:
    """TE04：direct 意外执行工具时验收失败。"""

    trace, messages, final = run_offline(
        [
            make_first_response(),
            make_final_response("READY"),
        ],
        mode,
        "direct",
    )

    result = script.validate_direct(
        trace,
        messages,
        final,
    )

    assert not result.passed
    assert result.code == "DIRECT_UNEXPECTED_TOOL_CALL"

    assert len(trace.tool_executions) == 1


def test_direct_response_mismatch() -> None:
    """TE05：带标点的 READY 不通过严格验收。"""

    trace, messages, final = run_offline(
        [make_final_response("READY。")],
        verification_mode="direct",
    )

    result = script.validate_direct(
        trace,
        messages,
        final,
    )

    assert not result.passed
    assert result.code == "DIRECT_RESPONSE_MISMATCH"


def test_tool_name_mismatch() -> None:
    """TE06：工具名称不符合预期。"""

    trace, messages, final = valid_tool_trace()

    first = trace.model_calls[0].response

    assert first is not None

    first.tool_calls[0]["name"] = "unknown_tool"

    result = script.validate_tool(
        trace,
        messages,
        final,
    )

    assert not result.passed
    assert result.e1 == "FAIL"
    assert result.code == "TOOL_REQUEST_MISMATCH"


def test_tool_argument_value_mismatch() -> None:
    """TE07：结构合法但参数数值错误。"""

    first = make_first_response()

    first.tool_calls[0]["args"] = {
        "a": 100,
        "b": 200,
    }

    trace, messages, final = run_offline(
        [
            first,
            make_final_response("300"),
        ]
    )

    result = script.validate_tool(
        trace,
        messages,
        final,
    )

    assert not result.passed
    assert result.e1 == "FAIL"
    assert result.code == "TOOL_REQUEST_MISMATCH"

    assert trace.tool_executions[0].result is not None
    assert trace.tool_executions[0].result.content == "300"


def test_tool_argument_type_mismatch() -> None:
    """TE08：数值相等不代表类型正确。"""

    trace, messages, final = valid_tool_trace()

    first = trace.model_calls[0].response

    assert first is not None

    first.tool_calls[0]["args"]["a"] = 123.0

    result = script.validate_tool(
        trace,
        messages,
        final,
    )

    assert not result.passed
    assert result.e1 == "FAIL"
    assert result.code == "TOOL_REQUEST_MISMATCH"


def test_tool_execution_mismatch() -> None:
    """TE09：实际工具结果不符合验收要求。"""

    trace, messages, final = valid_tool_trace()

    original = trace.tool_executions[0].result

    assert original is not None

    trace.tool_executions[0].result = original.model_copy(update={"content": "580"})

    result = script.validate_tool(
        trace,
        messages,
        final,
    )

    assert not result.passed
    assert result.e1 == "PASS"
    assert result.e2 == "FAIL"
    assert result.code == "TOOL_EXECUTION_MISMATCH"


def test_tool_message_id_mismatch() -> None:
    """TE10：第二轮 ToolMessage 调用 ID 不匹配。"""

    trace, messages, final = valid_tool_trace()

    original = trace.model_calls[1].messages[-1]

    assert isinstance(original, ToolMessage)

    trace.model_calls[1].messages[-1] = original.model_copy(update={"tool_call_id": "wrong_id"})

    result = script.validate_tool(
        trace,
        messages,
        final,
    )

    assert not result.passed
    assert result.e1 == "PASS"
    assert result.e2 == "PASS"
    assert result.e3 == "FAIL"
    assert result.code == "TOOL_MESSAGE_MISMATCH"


def test_tool_message_order_mismatch() -> None:
    """TE11：第二轮消息顺序不正确。"""

    trace, messages, final = valid_tool_trace()

    second_request = trace.model_calls[1].messages

    second_request[-2], second_request[-1] = (
        second_request[-1],
        second_request[-2],
    )

    result = script.validate_tool(
        trace,
        messages,
        final,
    )

    assert not result.passed
    assert result.e3 == "FAIL"
    assert result.code == "TOOL_MESSAGE_MISMATCH"


def test_tool_final_response_mismatch() -> None:
    """TE12：真实工具执行成功但最终格式不正确。"""

    trace, messages, final = run_offline(
        [
            make_first_response(),
            make_final_response("579。"),
        ]
    )

    result = script.validate_tool(
        trace,
        messages,
        final,
    )

    assert not result.passed

    assert result.e1 == "PASS"
    assert result.e2 == "PASS"
    assert result.e3 == "PASS"
    assert result.e4 == "FAIL"

    assert result.code == "TOOL_FINAL_RESPONSE_MISMATCH"


def test_check_usage() -> None:
    """TU01：check 无请求，统计不适用。"""

    summary = script.summarize_usage(
        script.VerificationTrace(),
        None,
    )

    assert summary.rounds == []
    assert summary.final is None
    assert summary.accumulated is None
    assert summary.known is None
    assert not summary.complete


def test_direct_usage() -> None:
    """TU02：direct 最终用量等于累计用量。"""

    trace, _, final = run_offline(
        [make_final_response("READY")],
        verification_mode="direct",
    )

    summary = script.summarize_usage(
        trace,
        final,
    )

    assert summary.complete
    assert summary.final == summary.accumulated
    assert summary.final == script.TokenUsage(150, 10, 160)


def test_accumulated_usage() -> None:
    """TU03：两轮用量分别累加。"""

    trace, _, final = valid_tool_trace()

    summary = script.summarize_usage(
        trace,
        final,
    )

    assert summary.complete

    assert summary.rounds == [
        script.TokenUsage(100, 20, 120),
        script.TokenUsage(150, 10, 160),
    ]

    assert summary.accumulated == script.TokenUsage(250, 30, 280)


def test_final_usage_not_accumulated() -> None:
    """TU04：最终响应不是完整累计用量。"""

    trace, _, final = valid_tool_trace()

    summary = script.summarize_usage(
        trace,
        final,
    )

    assert summary.final == script.TokenUsage(150, 10, 160)

    assert summary.final != summary.accumulated


def test_first_round_usage_missing() -> None:
    """TU05：第一轮用量缺失。"""

    trace, _, final = run_offline(
        [
            AIMessage(
                content="",
                tool_calls=[make_call()],
            ),
            make_final_response(),
        ]
    )

    summary = script.summarize_usage(
        trace,
        final,
    )

    assert not summary.complete
    assert summary.rounds[0] is None
    assert summary.accumulated is None
    assert summary.known == script.TokenUsage(150, 10, 160)


def test_second_round_usage_missing() -> None:
    """TU06：第二轮及最终响应用量缺失。"""

    trace, _, final = run_offline(
        [
            make_first_response(),
            AIMessage(content="579"),
        ]
    )

    summary = script.summarize_usage(
        trace,
        final,
    )

    assert not summary.complete
    assert summary.rounds[1] is None
    assert summary.final is None
    assert summary.accumulated is None

    assert summary.known == script.TokenUsage(100, 20, 120)


def test_all_usage_missing() -> None:
    """TU07：两轮用量均缺失。"""

    trace, _, final = run_offline(
        [
            AIMessage(
                content="",
                tool_calls=[make_call()],
            ),
            AIMessage(content="579"),
        ]
    )

    summary = script.summarize_usage(
        trace,
        final,
    )

    assert summary.rounds == [None, None]
    assert summary.final is None
    assert summary.accumulated is None
    assert summary.known is None
    assert not summary.complete


def test_failed_request_usage() -> None:
    """TU08：未完成请求不能视为零 Token。"""

    messages = script.build_messages("tool")

    trace = script.VerificationTrace(
        model_calls=[
            script.ModelCallRecord(
                messages=list(messages),
                response=make_first_response(),
            ),
            script.ModelCallRecord(
                messages=list(messages),
                response=None,
            ),
        ],
    )

    summary = script.summarize_usage(
        trace,
        None,
    )

    assert not summary.complete
    assert summary.rounds[1] is None
    assert summary.final is None
    assert summary.accumulated is None

    assert summary.known == script.TokenUsage(100, 20, 120)


def test_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TX01：保留配置错误 code，返回 1。"""

    with patch.object(
        script,
        "get_settings",
        side_effect=ConfigurationError(
            message="PRIVATE_CONFIGURATION_ERROR",
            code="INVALID_LLM_CONFIG",
        ),
    ):
        assert invoke_cli(monkeypatch, []) == 1

    output = capsys.readouterr().out

    assert "INVALID_LLM_CONFIG" in output

    assert "PRIVATE_CONFIGURATION_ERROR" not in output


def test_second_round_llm_error(
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: tuple[Mock, Mock],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TX02：第二轮超时保留已有证据。"""

    _, model = fake_cli

    model.bind_tools.return_value = make_model(
        [
            make_first_response(),
            LLMError(
                message="PRIVATE_TIMEOUT_MESSAGE",
                code="LLM_TIMEOUT",
            ),
        ]
    )

    assert (
        invoke_cli(
            monkeypatch,
            ["--mode", "tool"],
        )
        == 1
    )

    output = capsys.readouterr().out

    assert "LLM_TIMEOUT" in output
    assert "LLM calls: 2" in output
    assert "Tool executions: 1" in output

    assert output.count("Result: PASS") == 3
    assert "Result: NOT_RUN" in output

    assert "Usage complete: False" in output
    assert "PRIVATE_TIMEOUT_MESSAGE" not in output


@pytest.mark.parametrize(
    ("scenario", "expected_code"),
    [
        (
            "multiple",
            "MULTIPLE_TOOL_CALLS_NOT_SUPPORTED",
        ),
        (
            "invalid",
            "INVALID_TOOL_CALL",
        ),
        (
            "limit",
            "TOOL_CALL_LIMIT_EXCEEDED",
        ),
        (
            "arguments",
            "INVALID_TOOL_ARGUMENTS",
        ),
    ],
)
def test_runner_error_codes(
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: tuple[Mock, Mock],
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    expected_code: str,
) -> None:
    """TX03-TX06：保留原有 Runner 和 Executor 错误。"""

    _, model = fake_cli

    first = make_first_response()

    responses: list[AIMessage | BaseException] = [first]

    if scenario == "multiple":
        first.tool_calls.append(make_call("call_002"))

    elif scenario == "invalid":
        responses = [make_invalid_response()]

    elif scenario == "limit":
        responses.append(make_first_response())

    elif scenario == "arguments":
        first.tool_calls[0]["args"]["a"] = "123"

    model.bind_tools.return_value = make_model(responses)

    assert (
        invoke_cli(
            monkeypatch,
            ["--mode", "tool"],
        )
        == 1
    )

    output = capsys.readouterr().out

    assert expected_code in output
    assert "Tool Calling verification: FAIL" in output


def test_unexpected_error_propagates(
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: tuple[Mock, Mock],
) -> None:
    """TX07：未知程序异常不被吞掉。"""

    _, model = fake_cli

    original = RuntimeError("Unexpected program error")

    model.bind_tools.return_value = make_model([original])

    with pytest.raises(RuntimeError) as exc_info:
        invoke_cli(
            monkeypatch,
            ["--mode", "tool"],
        )

    assert exc_info.value is original


def test_verification_failure_exit_code(
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: tuple[Mock, Mock],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TX08：正确数字但未调用工具，退出码为 1。"""

    _, model = fake_cli

    model.bind_tools.return_value = make_model([make_final_response()])

    assert (
        invoke_cli(
            monkeypatch,
            ["--mode", "tool"],
        )
        == 1
    )

    output = capsys.readouterr().out

    assert "EXPECTED_TOOL_CALL_MISSING" in output
    assert "Tool Calling verification: FAIL" in output


def test_logger_name() -> None:
    """TL01：使用固定项目日志命名空间。"""

    assert script.logger.name == ("knowledge_base_agent.scripts.test_tool_calling")


def test_check_output(
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: tuple[Mock, Mock],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL02：check 输出初始化结果与无请求提示。"""

    assert invoke_cli(monkeypatch, []) == 0

    output = capsys.readouterr().out

    assert "No API request was sent." in output
    assert "Mode: check" in output


def test_direct_output(
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: tuple[Mock, Mock],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL03：direct 输出模型及调用次数。"""

    assert (
        invoke_cli(
            monkeypatch,
            ["--mode", "direct"],
        )
        == 0
    )

    output = capsys.readouterr().out

    assert "Provider: deepseek" in output
    assert "Configured model: deepseek-flash" in output
    assert "Mode: direct" in output
    assert "LLM calls: 1" in output
    assert "Tool executions: 0" in output
    assert "Final answer: READY" in output


def test_tool_evidence_and_executor_logs(
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: tuple[Mock, Mock],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL04：输出证据链与真实 Executor 日志。"""

    _, model = fake_cli

    model.bind_tools.return_value = make_model(
        [
            make_first_response(),
            make_final_response(),
        ]
    )

    assert (
        invoke_cli(
            monkeypatch,
            ["--mode", "tool"],
        )
        == 0
    )

    captured = capsys.readouterr()

    assert captured.out.count("Result: PASS") == 4

    assert "Tool call ID matched: True" in captured.out
    assert "Final answer: 579" in captured.out

    assert "knowledge_base_agent.tools.executor" in captured.err

    assert "Tool execution completed: name=add_numbers" in captured.err


def test_missing_usage_warning(
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: tuple[Mock, Mock],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL05：Token 缺失提示，不阻塞功能验收。"""

    _, model = fake_cli

    model.bind_tools.return_value = make_model([AIMessage(content="READY")])

    assert (
        invoke_cli(
            monkeypatch,
            ["--mode", "direct"],
        )
        == 0
    )

    captured = capsys.readouterr()

    assert "N/A" in captured.out
    assert "Usage complete: False" in captured.out
    assert "Usage status: UNAVAILABLE" in captured.out
    assert "WARNING" in captured.err
    assert "Token usage incomplete" in captured.err


def test_sensitive_data_not_printed(
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: tuple[Mock, Mock],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL06：不输出 Key、原始异常及非法工具参数。"""

    settings, model = fake_cli

    secret_key = "PRIVATE_API_KEY_001"
    secret_error = "PRIVATE_ERROR_002"

    monkeypatch.setenv(
        "DEEPSEEK_API_KEY",
        secret_key,
    )

    settings.deepseek.api_key = secret_key

    model.bind_tools.return_value = make_model([make_invalid_response()])

    assert (
        invoke_cli(
            monkeypatch,
            ["--mode", "tool"],
        )
        == 1
    )

    model.bind_tools.return_value = make_model(
        [
            LLMError(
                message=secret_error,
                code="LLM_REQUEST_ERROR",
            )
        ]
    )

    assert (
        invoke_cli(
            monkeypatch,
            ["--mode", "tool"],
        )
        == 1
    )

    captured = capsys.readouterr()
    output = captured.out + captured.err

    assert secret_key not in output
    assert secret_error not in output
    assert "PRIVATE_INVALID_JSON" not in output

    assert "INVALID_TOOL_CALL" in output
    assert "LLM_REQUEST_ERROR" in output
