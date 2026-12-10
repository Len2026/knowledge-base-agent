"""单工具调用闭环及消息流程控制测试。"""

import asyncio
from typing import cast
from unittest.mock import Mock

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from knowledge_base_agent.core.exceptions import LLMError, ToolError
from knowledge_base_agent.core.logging import setup_logging
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.tools.executor import ToolExecutor
from knowledge_base_agent.tools.registry import ToolRegistry
from knowledge_base_agent.tools.runner import SingleToolRunner
from knowledge_base_agent.tools.test_tools import add_numbers

pytestmark = pytest.mark.usefixtures("restore_logger")


# ============================================================
# 测试辅助函数与 Fixture
# ============================================================


def make_messages() -> list[BaseMessage]:
    """创建一组合法的初始消息。"""

    return [
        SystemMessage(content="你是一个知识库助手。"),
        HumanMessage(content="请计算 123 + 456。"),
    ]


def make_tool_call(
    call_id: str = "call_001",
    args: dict[str, object] | None = None,
) -> ToolCall:
    """创建加法工具请求。"""

    return {
        "name": "add_numbers",
        "args": ({"a": 123, "b": 456} if args is None else args),
        "id": call_id,
        "type": "tool_call",
    }


def make_tool_response() -> AIMessage:
    """创建包含一个工具请求的模型响应。"""

    return AIMessage(
        content="",
        tool_calls=[make_tool_call()],
        id="ai_first",
    )


def make_tool_message() -> ToolMessage:
    """创建与默认工具请求对应的结果消息。"""

    return ToolMessage(
        content="579",
        name="add_numbers",
        tool_call_id="call_001",
    )


def make_final_response() -> AIMessage:
    """创建最终模型回答。"""

    return AIMessage(
        content="123 + 456 = 579",
        id="ai_final",
    )


def make_response(
    valid_count: int,
    has_invalid: bool,
) -> AIMessage:
    """构造具有不同工具请求数量的模型响应。"""

    response = AIMessage(
        content="",
        tool_calls=[make_tool_call(call_id=f"call_{index}") for index in range(valid_count)],
    )

    if has_invalid:
        response.invalid_tool_calls = [
            {
                "name": "add_numbers",
                "args": '{"a":',
                "id": "invalid_call_001",
                "error": "非法 JSON",
                "type": "invalid_tool_call",
            }
        ]

    return response


def run_runner(
    runner: SingleToolRunner,
    messages: list[BaseMessage],
    mode: str,
) -> AIMessage:
    """根据测试模式执行同步或异步闭环。"""

    if mode == "sync":
        return runner.run(messages)

    if mode == "async":
        return asyncio.run(runner.arun(messages))

    raise ValueError("不支持的测试模式")


def get_model_method(
    client: Mock,
    mode: str,
) -> Mock:
    """获取当前模式对应的模型 Mock 方法。"""

    if mode == "sync":
        return cast(Mock, client.invoke)

    if mode == "async":
        return cast(Mock, client.ainvoke)

    raise ValueError("不支持的测试模式")


def get_executor_method(
    executor: Mock,
    mode: str,
) -> Mock:
    """获取当前模式对应的工具 Mock 方法。"""

    if mode == "sync":
        return cast(Mock, executor.execute)

    if mode == "async":
        return cast(Mock, executor.aexecute)

    raise ValueError("不支持的测试模式")


def assert_call_counts(
    client: Mock,
    executor: Mock,
    mode: str,
    llm_calls: int,
    tool_calls: int,
) -> None:
    """检查调用次数，并确保没有调用另一种模式。"""

    if mode == "sync":
        assert client.invoke.call_count == llm_calls
        assert executor.execute.call_count == tool_calls

        client.ainvoke.assert_not_called()
        executor.aexecute.assert_not_called()

    elif mode == "async":
        assert client.ainvoke.await_count == llm_calls
        assert executor.aexecute.await_count == tool_calls

        assert client.ainvoke.call_count == llm_calls
        assert executor.aexecute.call_count == tool_calls

        client.invoke.assert_not_called()
        executor.execute.assert_not_called()

    else:
        raise ValueError("不支持的测试模式")


@pytest.fixture
def components() -> tuple[
    SingleToolRunner,
    Mock,
    Mock,
]:
    """创建 Runner 及其模型、工具执行器测试替身。"""

    client = Mock(spec=LLMClient)
    executor = Mock(spec=ToolExecutor)

    runner = SingleToolRunner(
        client=cast(LLMClient, client),
        executor=cast(ToolExecutor, executor),
    )

    return runner, client, executor


# ============================================================
# TR：正常闭环测试，共 12 项
# ============================================================


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_direct_response(
    components: tuple[SingleToolRunner, Mock, Mock],
    mode: str,
) -> None:
    """TR01：普通回答直接返回原始 AIMessage。"""

    runner, client, executor = components

    original_response = AIMessage(
        content="你好，我是知识库助手。",
        id="direct_response",
    )

    get_model_method(
        client,
        mode,
    ).return_value = original_response

    result = run_runner(
        runner,
        make_messages(),
        mode,
    )

    assert result is original_response

    assert_call_counts(
        client,
        executor,
        mode,
        llm_calls=1,
        tool_calls=0,
    )


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_real_tool_loop(mode: str) -> None:
    """TR02：使用真实组件验证单工具调用闭环。"""

    messages = make_messages()
    first_response = make_tool_response()
    final_response = make_final_response()

    requests: list[list[BaseMessage]] = []

    def respond(
        value: LanguageModelInput,
    ) -> BaseMessage:
        """模拟模型并检查收到的真实工具结果。"""

        assert isinstance(value, list)
        assert all(isinstance(message, BaseMessage) for message in value)

        received = [message for message in value if isinstance(message, BaseMessage)]

        requests.append(received)

        if len(requests) == 1:
            assert received == messages
            return first_response

        if len(requests) == 2:
            assert len(received) == len(messages) + 2

            assert received[-2] is first_response

            tool_result = received[-1]

            assert isinstance(tool_result, ToolMessage)
            assert tool_result.content == "579"
            assert tool_result.name == "add_numbers"
            assert tool_result.tool_call_id == "call_001"

            return final_response

        raise AssertionError("模型调用次数超过限制")

    async def arespond(
        value: LanguageModelInput,
    ) -> BaseMessage:
        """提供模型替身的异步执行接口。"""

        return respond(value)

    model = RunnableLambda(
        respond,
        afunc=arespond,
    )

    client = LLMClient(model)

    registry = ToolRegistry()
    registry.register(add_numbers)

    executor = ToolExecutor(registry)

    runner = SingleToolRunner(
        client=client,
        executor=executor,
    )

    result = run_runner(
        runner,
        messages,
        mode,
    )

    assert result is final_response
    assert result.content == "123 + 456 = 579"
    assert len(requests) == 2
    assert len(messages) == 2


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_message_order(
    components: tuple[SingleToolRunner, Mock, Mock],
    mode: str,
) -> None:
    """TR03：验证模型请求的完整消息顺序与独立快照。"""

    runner, client, executor = components

    messages = make_messages()
    first_response = make_tool_response()
    tool_message = make_tool_message()
    final_response = make_final_response()

    model_method = get_model_method(
        client,
        mode,
    )

    model_method.side_effect = [
        first_response,
        final_response,
    ]

    get_executor_method(
        executor,
        mode,
    ).return_value = tool_message

    result = run_runner(
        runner,
        messages,
        mode,
    )

    assert result is final_response

    first_request = model_method.call_args_list[0].args[0]

    second_request = model_method.call_args_list[1].args[0]

    assert first_request == messages

    assert second_request == [
        *messages,
        first_response,
        tool_message,
    ]

    assert first_request is not messages
    assert second_request is not messages
    assert first_request is not second_request

    assert len(first_request) == 2
    assert len(second_request) == 4

    assert_call_counts(
        client,
        executor,
        mode,
        llm_calls=2,
        tool_calls=1,
    )


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_tool_call_id_matching(
    components: tuple[SingleToolRunner, Mock, Mock],
    mode: str,
) -> None:
    """TR04：保留原始工具调用 ID 及工具请求。"""

    runner, client, executor = components

    call_id = " call_original_001 "

    first_response = AIMessage(
        content="",
        tool_calls=[make_tool_call(call_id=call_id)],
    )

    tool_message = ToolMessage(
        content="579",
        name="add_numbers",
        tool_call_id=call_id,
    )

    model_method = get_model_method(
        client,
        mode,
    )

    model_method.side_effect = [
        first_response,
        make_final_response(),
    ]

    executor_method = get_executor_method(
        executor,
        mode,
    )

    executor_method.return_value = tool_message

    run_runner(
        runner,
        make_messages(),
        mode,
    )

    executor_method.assert_called_once_with(first_response.tool_calls[0])

    received_call = executor_method.call_args.args[0]

    assert received_call is first_response.tool_calls[0]

    second_request = model_method.call_args_list[1].args[0]

    assert second_request[-1] is tool_message
    assert received_call["id"] == call_id

    assert second_request[-1].tool_call_id == received_call["id"]

    assert_call_counts(
        client,
        executor,
        mode,
        llm_calls=2,
        tool_calls=1,
    )


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_preserve_ai_message(
    components: tuple[SingleToolRunner, Mock, Mock],
    mode: str,
) -> None:
    """TR05：首次模型响应对象及元数据原样传递。"""

    runner, client, executor = components

    first_response = AIMessage(
        content="",
        id="original_ai_message",
        tool_calls=[make_tool_call()],
        additional_kwargs={
            "provider_metadata": "original_value",
        },
        response_metadata={
            "model_name": "mock-model",
            "finish_reason": "tool_calls",
        },
        usage_metadata={
            "input_tokens": 20,
            "output_tokens": 10,
            "total_tokens": 30,
        },
    )

    final_response = make_final_response()

    original_data = first_response.model_dump()

    model_method = get_model_method(
        client,
        mode,
    )

    model_method.side_effect = [
        first_response,
        final_response,
    ]

    get_executor_method(
        executor,
        mode,
    ).return_value = make_tool_message()

    result = run_runner(
        runner,
        make_messages(),
        mode,
    )

    second_request = model_method.call_args_list[1].args[0]

    received_response = second_request[-2]

    assert received_response is first_response

    assert received_response.model_dump() == original_data

    assert result is final_response

    assert_call_counts(
        client,
        executor,
        mode,
        llm_calls=2,
        tool_calls=1,
    )


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_preserve_multi_turn_history(
    components: tuple[SingleToolRunner, Mock, Mock],
    mode: str,
) -> None:
    """TR06：保留合法多轮历史及原始消息对象。"""

    runner, client, executor = components

    messages: list[BaseMessage] = [
        SystemMessage(content="你是知识库助手。"),
        HumanMessage(content="你好。"),
        AIMessage(content="你好，有什么可以帮助你？"),
        HumanMessage(content="请计算 123 + 456。"),
    ]

    original_messages = list(messages)

    original_data = [message.model_dump() for message in messages]

    first_response = make_tool_response()
    final_response = make_final_response()
    tool_message = make_tool_message()

    model_method = get_model_method(
        client,
        mode,
    )

    model_method.side_effect = [
        first_response,
        final_response,
    ]

    get_executor_method(
        executor,
        mode,
    ).return_value = tool_message

    result = run_runner(
        runner,
        messages,
        mode,
    )

    assert result is final_response
    assert len(messages) == 4
    assert messages == original_messages

    assert [message.model_dump() for message in messages] == original_data

    first_request = model_method.call_args_list[0].args[0]

    second_request = model_method.call_args_list[1].args[0]

    assert first_request == original_messages

    assert second_request == [
        *original_messages,
        first_response,
        tool_message,
    ]

    for index, original in enumerate(original_messages):
        assert messages[index] is original
        assert first_request[index] is original
        assert second_request[index] is original

    assert_call_counts(
        client,
        executor,
        mode,
        llm_calls=2,
        tool_calls=1,
    )


# ============================================================
# TI：输入消息校验，共 8 项
# ============================================================


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "invalid_messages",
    [
        "not-a-list",
        [],
        [
            "invalid-message",
            HumanMessage(content="你好"),
        ],
        [
            HumanMessage(content="你好"),
            AIMessage(content="你好"),
        ],
    ],
    ids=[
        "not-list",
        "empty-list",
        "invalid-element",
        "last-not-human",
    ],
)
def test_invalid_messages(
    components: tuple[SingleToolRunner, Mock, Mock],
    mode: str,
    invalid_messages: object,
) -> None:
    """TI01-TI04：非法输入不得进入模型调用流程。"""

    runner, client, executor = components

    messages = cast(
        list[BaseMessage],
        invalid_messages,
    )

    with pytest.raises(ToolError) as exc_info:
        run_runner(
            runner,
            messages,
            mode,
        )

    assert exc_info.value.code == "INVALID_TOOL_MESSAGES"

    assert_call_counts(
        client,
        executor,
        mode,
        llm_calls=0,
        tool_calls=0,
    )


# ============================================================
# TF：首次模型响应边界，共 8 项
# ============================================================


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    ("valid_count", "has_invalid", "expected_code"),
    [
        (0, True, "INVALID_TOOL_CALL"),
        (1, True, "INVALID_TOOL_CALL"),
        (2, False, "MULTIPLE_TOOL_CALLS_NOT_SUPPORTED"),
        (2, True, "INVALID_TOOL_CALL"),
    ],
    ids=[
        "invalid-only",
        "valid-and-invalid",
        "multiple-valid",
        "multiple-and-invalid",
    ],
)
def test_first_response_rejected(
    components: tuple[SingleToolRunner, Mock, Mock],
    mode: str,
    valid_count: int,
    has_invalid: bool,
    expected_code: str,
) -> None:
    """TF01-TF04：首次响应非法时拒绝执行工具。"""

    runner, client, executor = components

    get_model_method(
        client,
        mode,
    ).return_value = make_response(
        valid_count,
        has_invalid,
    )

    with pytest.raises(ToolError) as exc_info:
        run_runner(
            runner,
            make_messages(),
            mode,
        )

    assert exc_info.value.code == expected_code

    assert_call_counts(
        client,
        executor,
        mode,
        llm_calls=1,
        tool_calls=0,
    )


# ============================================================
# TS：第二次模型响应边界，共 8 项
# ============================================================


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    ("valid_count", "has_invalid", "expected_code"),
    [
        (1, False, "TOOL_CALL_LIMIT_EXCEEDED"),
        (2, False, "TOOL_CALL_LIMIT_EXCEEDED"),
        (0, True, "INVALID_TOOL_CALL"),
        (1, True, "INVALID_TOOL_CALL"),
    ],
    ids=[
        "one-more-tool",
        "multiple-more-tools",
        "invalid-only",
        "valid-and-invalid",
    ],
)
def test_final_response_rejected(
    components: tuple[SingleToolRunner, Mock, Mock],
    mode: str,
    valid_count: int,
    has_invalid: bool,
    expected_code: str,
) -> None:
    """TS01-TS04：第二次响应不得再次执行工具。"""

    runner, client, executor = components

    get_model_method(
        client,
        mode,
    ).side_effect = [
        make_tool_response(),
        make_response(
            valid_count,
            has_invalid,
        ),
    ]

    get_executor_method(
        executor,
        mode,
    ).return_value = make_tool_message()

    with pytest.raises(ToolError) as exc_info:
        run_runner(
            runner,
            make_messages(),
            mode,
        )

    assert exc_info.value.code == expected_code

    assert_call_counts(
        client,
        executor,
        mode,
        llm_calls=2,
        tool_calls=1,
    )


# ============================================================
# TX：异常传播，共 14 项
# ============================================================


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_first_llm_error(
    components: tuple[SingleToolRunner, Mock, Mock],
    mode: str,
) -> None:
    """TX01：首次模型调用异常原样传播。"""

    runner, client, executor = components

    original_error = LLMError(
        message="模拟模型认证失败",
        code="LLM_AUTH_ERROR",
    )

    get_model_method(
        client,
        mode,
    ).side_effect = original_error

    with pytest.raises(LLMError) as exc_info:
        run_runner(
            runner,
            make_messages(),
            mode,
        )

    assert exc_info.value is original_error

    assert_call_counts(
        client,
        executor,
        mode,
        llm_calls=1,
        tool_calls=0,
    )


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_second_llm_error(
    components: tuple[SingleToolRunner, Mock, Mock],
    mode: str,
) -> None:
    """TX02：第二次模型调用异常原样传播。"""

    runner, client, executor = components

    original_error = LLMError(
        message="模拟模型请求超时",
        code="LLM_TIMEOUT",
    )

    get_model_method(
        client,
        mode,
    ).side_effect = [
        make_tool_response(),
        original_error,
    ]

    get_executor_method(
        executor,
        mode,
    ).return_value = make_tool_message()

    with pytest.raises(LLMError) as exc_info:
        run_runner(
            runner,
            make_messages(),
            mode,
        )

    assert exc_info.value is original_error

    assert_call_counts(
        client,
        executor,
        mode,
        llm_calls=2,
        tool_calls=1,
    )


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_executor_error(
    components: tuple[SingleToolRunner, Mock, Mock],
    mode: str,
) -> None:
    """TX03：工具异常及原始异常链完整保留。"""

    runner, client, executor = components

    original_error = ToolError(
        message="模拟工具参数错误",
        code="INVALID_TOOL_ARGUMENTS",
    )

    original_cause = ValueError("模拟底层异常")

    original_error.__cause__ = original_cause

    get_model_method(
        client,
        mode,
    ).return_value = make_tool_response()

    get_executor_method(
        executor,
        mode,
    ).side_effect = original_error

    with pytest.raises(ToolError) as exc_info:
        run_runner(
            runner,
            make_messages(),
            mode,
        )

    assert exc_info.value is original_error

    assert exc_info.value.__cause__ is original_cause

    assert_call_counts(
        client,
        executor,
        mode,
        llm_calls=1,
        tool_calls=1,
    )


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_unexpected_model_error(
    components: tuple[SingleToolRunner, Mock, Mock],
    mode: str,
) -> None:
    """TX04：未知模型程序异常原样传播。"""

    runner, client, executor = components

    original_error = RuntimeError("模拟未知模型错误")

    get_model_method(
        client,
        mode,
    ).side_effect = original_error

    with pytest.raises(RuntimeError) as exc_info:
        run_runner(
            runner,
            make_messages(),
            mode,
        )

    assert exc_info.value is original_error

    assert_call_counts(
        client,
        executor,
        mode,
        llm_calls=1,
        tool_calls=0,
    )


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_unexpected_tool_error(
    components: tuple[SingleToolRunner, Mock, Mock],
    mode: str,
) -> None:
    """TX05：未知工具程序异常原样传播。"""

    runner, client, executor = components

    original_error = TypeError("模拟工具结果序列化错误")

    get_model_method(
        client,
        mode,
    ).return_value = make_tool_response()

    get_executor_method(
        executor,
        mode,
    ).side_effect = original_error

    with pytest.raises(TypeError) as exc_info:
        run_runner(
            runner,
            make_messages(),
            mode,
        )

    assert exc_info.value is original_error

    assert_call_counts(
        client,
        executor,
        mode,
        llm_calls=1,
        tool_calls=1,
    )


def test_first_model_cancellation(
    components: tuple[SingleToolRunner, Mock, Mock],
) -> None:
    """TX06：首次异步模型调用取消正常传播。"""

    runner, client, executor = components

    original_error = asyncio.CancelledError()

    client.ainvoke.side_effect = original_error

    with pytest.raises(asyncio.CancelledError) as exc_info:
        asyncio.run(runner.arun(make_messages()))

    assert exc_info.value is original_error

    assert_call_counts(
        client,
        executor,
        "async",
        llm_calls=1,
        tool_calls=0,
    )


def test_tool_cancellation(
    components: tuple[SingleToolRunner, Mock, Mock],
) -> None:
    """TX07：异步工具执行取消正常传播。"""

    runner, client, executor = components

    original_error = asyncio.CancelledError()

    client.ainvoke.return_value = make_tool_response()

    executor.aexecute.side_effect = original_error

    with pytest.raises(asyncio.CancelledError) as exc_info:
        asyncio.run(runner.arun(make_messages()))

    assert exc_info.value is original_error

    assert_call_counts(
        client,
        executor,
        "async",
        llm_calls=1,
        tool_calls=1,
    )


def test_second_model_cancellation(
    components: tuple[SingleToolRunner, Mock, Mock],
) -> None:
    """TX08：第二次异步模型调用取消正常传播。"""

    runner, client, executor = components

    original_error = asyncio.CancelledError()

    client.ainvoke.side_effect = [
        make_tool_response(),
        original_error,
    ]

    executor.aexecute.return_value = make_tool_message()

    with pytest.raises(asyncio.CancelledError) as exc_info:
        asyncio.run(runner.arun(make_messages()))

    assert exc_info.value is original_error

    assert_call_counts(
        client,
        executor,
        "async",
        llm_calls=2,
        tool_calls=1,
    )


def test_real_invalid_arguments() -> None:
    """TX09：真实参数校验失败后停止整个闭环。"""

    client = Mock(spec=LLMClient)

    client.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            make_tool_call(
                args={
                    "a": "123",
                    "b": 456,
                },
            )
        ],
    )

    registry = ToolRegistry()
    registry.register(add_numbers)

    executor = ToolExecutor(registry)

    runner = SingleToolRunner(
        client=cast(LLMClient, client),
        executor=executor,
    )

    with pytest.raises(ToolError) as exc_info:
        runner.run(make_messages())

    assert exc_info.value.code == "INVALID_TOOL_ARGUMENTS"

    assert isinstance(
        exc_info.value.__cause__,
        ValidationError,
    )

    assert client.invoke.call_count == 1
    client.ainvoke.assert_not_called()


# ============================================================
# TL：日志及敏感信息保护，共 8 项
# ============================================================


def test_debug_logging(
    components: tuple[SingleToolRunner, Mock, Mock],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL01：DEBUG 记录闭环开始及首次响应数量。"""

    runner, client, _ = components

    setup_logging("DEBUG")

    client.invoke.return_value = AIMessage(
        content="你好",
    )

    runner.run(make_messages())

    output = capsys.readouterr().err

    assert "DEBUG" in output
    assert "Tool runner started:" in output
    assert "mode=sync" in output
    assert "round=1" in output
    assert "tool_calls=0" in output
    assert "invalid_tool_calls=0" in output


def test_direct_response_logging(
    components: tuple[SingleToolRunner, Mock, Mock],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL02：普通回答记录准确的调用次数。"""

    runner, client, _ = components

    setup_logging("INFO")

    client.invoke.return_value = AIMessage(
        content="你好",
    )

    runner.run(make_messages())

    output = capsys.readouterr().err

    assert "INFO" in output
    assert "Tool runner completed:" in output
    assert "mode=sync" in output
    assert "llm_calls=1" in output
    assert "tool_calls=0" in output
    assert "Tool runner started:" not in output


def test_sync_loop_logging(
    components: tuple[SingleToolRunner, Mock, Mock],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL03：同步工具闭环成功日志。"""

    runner, client, executor = components

    setup_logging("INFO")

    client.invoke.side_effect = [
        make_tool_response(),
        make_final_response(),
    ]

    executor.execute.return_value = make_tool_message()

    runner.run(make_messages())

    output = capsys.readouterr().err

    assert "INFO" in output
    assert "Tool runner completed:" in output
    assert "mode=sync" in output
    assert "llm_calls=2" in output
    assert "tool_calls=1" in output


def test_async_loop_logging(
    components: tuple[SingleToolRunner, Mock, Mock],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL04：异步工具闭环成功日志。"""

    runner, client, executor = components

    setup_logging("INFO")

    client.ainvoke.side_effect = [
        make_tool_response(),
        make_final_response(),
    ]

    executor.aexecute.return_value = make_tool_message()

    asyncio.run(runner.arun(make_messages()))

    output = capsys.readouterr().err

    assert "INFO" in output
    assert "Tool runner completed:" in output
    assert "mode=async" in output
    assert "llm_calls=2" in output
    assert "tool_calls=1" in output


def test_invalid_input_logging(
    components: tuple[SingleToolRunner, Mock, Mock],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL05：非法输入记录 WARNING。"""

    runner, _, _ = components

    setup_logging("DEBUG")

    with pytest.raises(ToolError):
        runner.run([])

    output = capsys.readouterr().err

    assert "WARNING" in output
    assert "Tool runner rejected input:" in output
    assert "INVALID_TOOL_MESSAGES" in output
    assert "mode=sync" in output
    assert "Tool runner completed:" not in output


def test_first_response_rejection_logging(
    components: tuple[SingleToolRunner, Mock, Mock],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL06：首次响应被拒绝时记录 WARNING。"""

    runner, client, _ = components

    setup_logging("DEBUG")

    client.invoke.return_value = make_response(
        valid_count=2,
        has_invalid=False,
    )

    with pytest.raises(ToolError):
        runner.run(make_messages())

    output = capsys.readouterr().err

    assert "WARNING" in output
    assert "Tool runner rejected response:" in output
    assert "round=1" in output

    assert "MULTIPLE_TOOL_CALLS_NOT_SUPPORTED" in output

    assert "tool_calls=2" in output
    assert "Tool runner completed:" not in output


def test_final_response_rejection_logging(
    components: tuple[SingleToolRunner, Mock, Mock],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL07：第二次工具请求超限时记录 WARNING。"""

    runner, client, executor = components

    setup_logging("DEBUG")

    client.invoke.side_effect = [
        make_tool_response(),
        make_tool_response(),
    ]

    executor.execute.return_value = make_tool_message()

    with pytest.raises(ToolError):
        runner.run(make_messages())

    output = capsys.readouterr().err

    assert "WARNING" in output
    assert "Tool runner rejected response:" in output
    assert "round=2" in output
    assert "TOOL_CALL_LIMIT_EXCEEDED" in output
    assert "Tool runner completed:" not in output


def test_sensitive_data_not_logged(
    components: tuple[SingleToolRunner, Mock, Mock],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL08：消息、参数、结果及原始异常不得泄漏。"""

    runner, client, executor = components

    setup_logging("DEBUG")

    secret_system = "PRIVATE_SYSTEM_001"
    secret_user = "PRIVATE_USER_002"
    secret_model = "PRIVATE_MODEL_003"
    secret_argument = "PRIVATE_ARGUMENT_004"
    secret_result = "PRIVATE_RESULT_005"
    secret_call_id = "PRIVATE_CALL_ID_006"
    secret_invalid_json = "PRIVATE_INVALID_JSON_007"
    secret_error = "PRIVATE_ERROR_008"

    messages: list[BaseMessage] = [
        SystemMessage(content=secret_system),
        HumanMessage(content=secret_user),
    ]

    first_response = AIMessage(
        content=secret_model,
        tool_calls=[
            make_tool_call(
                call_id=secret_call_id,
                args={
                    "a": secret_argument,
                    "b": 456,
                },
            )
        ],
    )

    final_response = AIMessage(
        content=secret_model,
    )

    executor.execute.return_value = ToolMessage(
        content=secret_result,
        name="add_numbers",
        tool_call_id=secret_call_id,
    )

    # 成功闭环：不得记录消息、工具参数及结果。
    client.invoke.side_effect = [
        first_response,
        final_response,
    ]

    result = runner.run(messages)

    assert result is final_response

    # 非法响应：不得记录原始非法 JSON。
    invalid_response = AIMessage(
        content=secret_model,
        invalid_tool_calls=[
            {
                "name": "add_numbers",
                "args": secret_invalid_json,
                "id": secret_call_id,
                "error": secret_error,
                "type": "invalid_tool_call",
            }
        ],
    )

    client.invoke.side_effect = None
    client.invoke.return_value = invalid_response

    with pytest.raises(ToolError):
        runner.run(messages)

    # 下层异常：不得重复记录原始异常。
    client.invoke.side_effect = LLMError(
        message=secret_error,
        code="LLM_REQUEST_ERROR",
    )

    with pytest.raises(LLMError):
        runner.run(messages)

    output = capsys.readouterr().err

    for secret in [
        secret_system,
        secret_user,
        secret_model,
        secret_argument,
        secret_result,
        secret_call_id,
        secret_invalid_json,
        secret_error,
    ]:
        assert secret not in output

    assert "Tool runner completed:" in output
    assert "INVALID_TOOL_CALL" in output
    assert "LLM_REQUEST_ERROR" not in output
    assert "Traceback" not in output
