"""阶段 3 完整 Tool Calling 链路集成测试。

使用真实应用组件，仅在 httpx2 HTTP 请求边界替换外部响应。
所有测试均不访问真实 LLM API。
"""

import asyncio
import json
import socket
from dataclasses import dataclass, field
from ipaddress import ip_address
from typing import Literal, cast

import httpx2
import pytest
from langchain_core.messages import AIMessage, BaseMessage
from openai import APITimeoutError, AuthenticationError
from pydantic import SecretStr, ValidationError

from knowledge_base_agent.config.settings import (
    AppSettings,
    DeepSeekSettings,
    LLMSettings,
    QwenSettings,
    Settings,
)
from knowledge_base_agent.core.exceptions import (
    LLMError,
    ToolError,
)
from knowledge_base_agent.core.logging import setup_logging
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.llm.factory import create_chat_model
from knowledge_base_agent.tools.registry import ToolRegistry
from knowledge_base_agent.tools.runner import SingleToolRunner
from knowledge_base_agent.tools.test_tools import add_numbers
from scripts import test_tool_calling as script

pytestmark = pytest.mark.usefixtures("restore_logger")

Provider = Literal["deepseek", "qwen"]
ExecutionMode = Literal["sync", "async"]

ErrorScenario = Literal[
    "auth",
    "timeout",
    "invalid_arguments",
    "multiple_tools",
]

JsonObject = dict[str, object]

TEST_API_KEY = "stage3-test-key"

DEEPSEEK_TEST_URL = "https://deepseek.example.invalid/v1"
QWEN_TEST_URL = "https://qwen.example.invalid/v1"

TOOL_CALL_ID = "integration_call_001"


@pytest.fixture(autouse=True)
def block_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """禁止对外 Socket 连接，保留本地回环通信。"""

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def is_loopback(address: object) -> bool:
        if not isinstance(address, tuple) or not address:
            return False

        host = address[0]

        if not isinstance(host, str):
            return False

        if host == "localhost":
            return True

        try:
            return ip_address(host).is_loopback

        except ValueError:
            return False

    def guarded_connect(
        sock: socket.socket,
        address: tuple[str, int] | str,
    ) -> None:
        if is_loopback(address):
            real_connect(sock, address)
            return

        raise AssertionError("Stage 3 integration test attempted an external connection")

    def guarded_connect_ex(
        sock: socket.socket,
        address: tuple[str, int] | str,
    ) -> int:
        if is_loopback(address):
            return real_connect_ex(sock, address)

        raise AssertionError("Stage 3 integration test attempted an external connection")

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


def make_test_settings(
    provider: Provider,
) -> Settings:
    """创建不依赖本地 .env 的独立测试配置。"""

    return Settings(
        app=AppSettings(
            env="test",
            log_level="DEBUG",
        ),
        llm=LLMSettings(
            provider=provider,
            temperature=0.0,
            timeout=5,
            max_retries=0,
        ),
        deepseek=DeepSeekSettings(
            api_key=SecretStr(TEST_API_KEY),
            model="deepseek-flash",
            base_url=DEEPSEEK_TEST_URL,
        ),
        qwen=QwenSettings(
            api_key=SecretStr(TEST_API_KEY),
            model="qwen4-max",
            base_url=QWEN_TEST_URL,
        ),
    )


def expected_model(
    provider: Provider,
) -> str:
    """返回当前测试提供商对应的模型名称。"""

    if provider == "deepseek":
        return "deepseek-flash"

    return "qwen4-max"


def expected_url(
    provider: Provider,
) -> str:
    """返回当前测试提供商对应的请求地址。"""

    base_url = DEEPSEEK_TEST_URL if provider == "deepseek" else QWEN_TEST_URL

    return f"{base_url}/chat/completions"


def make_sdk_tool_call(
    arguments: JsonObject | None = None,
    call_id: str = TOOL_CALL_ID,
) -> JsonObject:
    """构造 OpenAI Chat Completion 工具调用数据。"""

    if arguments is None:
        arguments = {
            "a": 123,
            "b": 456,
        }

    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "add_numbers",
            "arguments": json.dumps(
                arguments,
                ensure_ascii=False,
            ),
        },
    }


def make_sdk_response(
    provider: Provider,
    content: str | None,
    *,
    tool_calls: list[JsonObject] | None = None,
    input_tokens: int = 100,
    output_tokens: int = 20,
) -> JsonObject:
    """构造符合 Chat Completion 结构的模拟响应。"""

    message: JsonObject = {
        "role": "assistant",
        "content": content,
    }

    if tool_calls is not None:
        message["tool_calls"] = tool_calls

    finish_reason = "tool_calls" if tool_calls else "stop"

    return {
        "id": "chatcmpl-stage3-integration",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": expected_model(provider),
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
                "logprobs": None,
            }
        ],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    }


def make_sdk_tool_response(
    provider: Provider,
    tool_calls: list[JsonObject] | None = None,
) -> JsonObject:
    """构造第一轮工具调用响应。"""

    if tool_calls is None:
        tool_calls = [make_sdk_tool_call()]

    return make_sdk_response(
        provider,
        content=None,
        tool_calls=tool_calls,
        input_tokens=100,
        output_tokens=20,
    )


def make_sdk_final_response(
    provider: Provider,
    content: str = "579",
) -> JsonObject:
    """构造最终普通回答响应。"""

    return make_sdk_response(
        provider,
        content=content,
        input_tokens=150,
        output_tokens=10,
    )


@dataclass
class MockReply:
    """一次预设 HTTP 响应或超时行为。"""

    body: JsonObject = field(default_factory=dict)
    status_code: int = 200
    timeout: bool = False


@dataclass
class HttpRequestRecord:
    """一次实际进入 HTTP send 的请求记录。"""

    execution: ExecutionMode
    method: str
    url: str
    payload: JsonObject


@dataclass
class HttpMockState:
    """当前测试用例的 HTTP Mock 状态。"""

    replies: list[MockReply]
    requests: list[HttpRequestRecord] = field(default_factory=list)


def require_object(value: object) -> JsonObject:
    """确认动态 JSON 数据为字符串键字典。"""

    assert isinstance(value, dict)

    assert all(isinstance(key, str) for key in value)

    return cast(JsonObject, value)


def require_array(value: object) -> list[object]:
    """确认动态 JSON 数据为列表。"""

    assert isinstance(value, list)

    return cast(list[object], value)


def install_http_mock(
    monkeypatch: pytest.MonkeyPatch,
    replies: list[MockReply],
    execution: ExecutionMode,
) -> HttpMockState:
    """仅替换 httpx2 的同步和异步 send 方法。"""

    state = HttpMockState(
        replies=list(replies),
    )

    def handle_request(
        request: httpx2.Request,
        actual_execution: ExecutionMode,
    ) -> httpx2.Response:
        """记录真实 SDK 请求并返回计划中的响应。"""

        assert actual_execution == execution
        assert request.method == "POST"

        decoded: object = json.loads(request.content)

        payload = require_object(decoded)

        state.requests.append(
            HttpRequestRecord(
                execution=actual_execution,
                method=request.method,
                url=str(request.url),
                payload=payload,
            )
        )

        index = len(state.requests) - 1

        if index >= len(state.replies):
            raise AssertionError("Unexpected extra HTTP request")

        reply = state.replies[index]

        if reply.timeout:
            raise httpx2.ReadTimeout(
                "Simulated integration timeout",
                request=request,
            )

        return httpx2.Response(
            reply.status_code,
            json=reply.body,
            request=request,
        )

    def mock_send(
        client: httpx2.Client,
        request: httpx2.Request,
        *args: object,
        **kwargs: object,
    ) -> httpx2.Response:
        """替换同步 HTTP 请求入口。"""

        return handle_request(
            request,
            "sync",
        )

    async def mock_async_send(
        client: httpx2.AsyncClient,
        request: httpx2.Request,
        *args: object,
        **kwargs: object,
    ) -> httpx2.Response:
        """替换异步 HTTP 请求入口。"""

        return handle_request(
            request,
            "async",
        )

    monkeypatch.setattr(
        httpx2.Client,
        "send",
        mock_send,
    )

    monkeypatch.setattr(
        httpx2.AsyncClient,
        "send",
        mock_async_send,
    )

    return state


@dataclass
class IntegrationComponents:
    """一次集成测试所使用的真实应用组件。"""

    runner: SingleToolRunner
    trace: script.VerificationTrace
    registry: ToolRegistry


def build_components(
    provider: Provider,
) -> IntegrationComponents:
    """使用真实 Factory、绑定模型和工具组件。"""

    settings = make_test_settings(provider)

    model = create_chat_model(settings)

    registry = ToolRegistry()
    registry.register(add_numbers)

    bound_model = model.bind_tools(
        registry.list_tools(),
        tool_choice="auto",
    )

    trace = script.VerificationTrace()

    observed_model = script.create_observed_model(
        bound_model,
        trace,
    )

    client = LLMClient(observed_model)

    executor = script.ObservedToolExecutor(
        registry,
        trace,
    )

    runner = SingleToolRunner(
        client,
        executor,
    )

    return IntegrationComponents(
        runner=runner,
        trace=trace,
        registry=registry,
    )


def invoke_runner(
    runner: SingleToolRunner,
    messages: list[BaseMessage],
    execution: ExecutionMode,
) -> AIMessage:
    """执行真实 Runner 的同步或异步路径。"""

    if execution == "sync":
        return runner.run(list(messages))

    return asyncio.run(runner.arun(list(messages)))


def assert_common_request(
    record: HttpRequestRecord,
    provider: Provider,
    execution: ExecutionMode,
) -> None:
    """检查真实 SDK 请求的公共协议。"""

    assert record.method == "POST"
    assert record.execution == execution
    assert record.url == expected_url(provider)

    payload = record.payload

    assert payload["model"] == expected_model(provider)

    assert payload["tool_choice"] == "auto"

    tools = require_array(payload["tools"])

    assert len(tools) == 1

    tool = require_object(tools[0])

    assert tool["type"] == "function"

    function = require_object(tool["function"])

    assert function["name"] == "add_numbers"

    parameters = require_object(function["parameters"])

    assert parameters["type"] == "object"

    required = require_array(parameters["required"])

    assert len(required) == 2
    assert "a" in required
    assert "b" in required

    properties = require_object(parameters["properties"])

    assert set(properties) == {"a", "b"}

    a = require_object(properties["a"])
    b = require_object(properties["b"])

    assert a["type"] == "integer"
    assert b["type"] == "integer"

    if provider == "deepseek":
        assert payload["thinking"] == {
            "type": "disabled",
        }

    else:
        assert "thinking" not in payload


def assert_initial_request(
    record: HttpRequestRecord,
    messages: list[BaseMessage],
) -> None:
    """验证第一轮消息的角色、顺序及内容。"""

    sdk_messages = require_array(record.payload["messages"])

    assert len(sdk_messages) == 2
    assert len(messages) == 2

    system_message = require_object(sdk_messages[0])

    user_message = require_object(sdk_messages[1])

    assert system_message["role"] == "system"
    assert user_message["role"] == "user"

    assert system_message["content"] == (messages[0].content)

    assert user_message["content"] == (messages[1].content)


def assert_tool_replay_request(
    record: HttpRequestRecord,
    messages: list[BaseMessage],
) -> None:
    """验证第二轮 SDK 请求完整回传工具调用。"""

    sdk_messages = require_array(record.payload["messages"])

    assert len(sdk_messages) == 4

    system_message = require_object(sdk_messages[0])

    user_message = require_object(sdk_messages[1])

    assistant_message = require_object(sdk_messages[2])

    tool_message = require_object(sdk_messages[3])

    assert system_message["role"] == "system"
    assert user_message["role"] == "user"
    assert assistant_message["role"] == "assistant"
    assert tool_message["role"] == "tool"

    assert system_message["content"] == (messages[0].content)

    assert user_message["content"] == (messages[1].content)

    calls = require_array(assistant_message["tool_calls"])

    assert len(calls) == 1

    call = require_object(calls[0])

    assert call["id"] == TOOL_CALL_ID
    assert call["type"] == "function"

    function = require_object(call["function"])

    assert function["name"] == "add_numbers"

    arguments = function["arguments"]

    assert isinstance(arguments, str)

    decoded: object = json.loads(arguments)

    args = require_object(decoded)

    assert set(args) == {"a", "b"}
    assert type(args["a"]) is int
    assert type(args["b"]) is int

    assert args["a"] == 123
    assert args["b"] == 456

    assert tool_message["content"] == "579"

    assert tool_message["tool_call_id"] == TOOL_CALL_ID

    assert tool_message["tool_call_id"] == call["id"]


@pytest.mark.parametrize(
    "provider",
    ["deepseek", "qwen"],
)
@pytest.mark.parametrize(
    "execution",
    ["sync", "async"],
)
def test_direct_integration(
    monkeypatch: pytest.MonkeyPatch,
    provider: Provider,
    execution: ExecutionMode,
) -> None:
    """GI01-GI04：绑定工具后的普通回答完整链路。"""

    http = install_http_mock(
        monkeypatch,
        replies=[
            MockReply(
                body=make_sdk_final_response(
                    provider,
                    content="READY",
                )
            )
        ],
        execution=execution,
    )

    components = build_components(provider)

    messages = script.build_messages("direct")

    original = [message.model_dump() for message in messages]

    response = invoke_runner(
        components.runner,
        messages,
        execution,
    )

    assert len(http.requests) == 1

    request = http.requests[0]

    assert_common_request(
        request,
        provider,
        execution,
    )

    assert_initial_request(
        request,
        messages,
    )

    assert response.content == "READY"
    assert not response.tool_calls
    assert not response.invalid_tool_calls

    trace = components.trace

    assert len(trace.model_calls) == 1
    assert trace.tool_executions == []

    result = script.validate_direct(
        trace,
        messages,
        response,
    )

    assert result.passed
    assert result.code is None

    usage = script.summarize_usage(
        trace,
        response,
    )

    assert usage.complete

    assert usage.final == script.TokenUsage(
        150,
        10,
        160,
    )

    assert usage.final == usage.accumulated

    assert [message.model_dump() for message in messages] == original


@pytest.mark.parametrize(
    "provider",
    ["deepseek", "qwen"],
)
@pytest.mark.parametrize(
    "execution",
    ["sync", "async"],
)
def test_tool_integration(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    provider: Provider,
    execution: ExecutionMode,
) -> None:
    """GT01-GT04：完整工具调用及 SDK 消息回传。"""

    setup_logging("DEBUG")

    http = install_http_mock(
        monkeypatch,
        replies=[
            MockReply(body=make_sdk_tool_response(provider)),
            MockReply(body=make_sdk_final_response(provider)),
        ],
        execution=execution,
    )

    components = build_components(provider)

    messages = script.build_messages("tool")

    original = [message.model_dump() for message in messages]

    response = invoke_runner(
        components.runner,
        messages,
        execution,
    )

    assert len(http.requests) == 2

    first_request = http.requests[0]
    second_request = http.requests[1]

    for request in http.requests:
        assert_common_request(
            request,
            provider,
            execution,
        )

    assert_initial_request(
        first_request,
        messages,
    )

    assert_tool_replay_request(
        second_request,
        messages,
    )

    trace = components.trace

    assert len(trace.model_calls) == 2

    first_response = trace.model_calls[0].response

    assert first_response is not None
    assert len(first_response.tool_calls) == 1

    call = first_response.tool_calls[0]

    assert call["name"] == "add_numbers"

    assert call["args"] == {
        "a": 123,
        "b": 456,
    }

    assert call["id"] == TOOL_CALL_ID

    assert len(trace.tool_executions) == 1

    execution_record = trace.tool_executions[0]

    tool_message = execution_record.result

    assert tool_message is not None

    assert tool_message.content == "579"
    assert tool_message.name == "add_numbers"

    assert tool_message.tool_call_id == TOOL_CALL_ID

    assert components.registry.get("add_numbers") is add_numbers

    result = script.validate_tool(
        trace,
        messages,
        response,
    )

    assert result.passed
    assert result.code is None

    assert [
        result.e1,
        result.e2,
        result.e3,
        result.e4,
    ] == ["PASS"] * 4

    assert response.content == "579"

    usage = script.summarize_usage(
        trace,
        response,
    )

    assert usage.complete

    assert usage.rounds == [
        script.TokenUsage(100, 20, 120),
        script.TokenUsage(150, 10, 160),
    ]

    assert usage.final == script.TokenUsage(
        150,
        10,
        160,
    )

    assert usage.accumulated == script.TokenUsage(
        250,
        30,
        280,
    )

    assert [message.model_dump() for message in messages] == original

    captured = capsys.readouterr()

    assert "knowledge_base_agent.tools.executor" in captured.err

    assert captured.err.count("Tool execution completed: name=add_numbers") == 1


def make_error_replies(
    provider: Provider,
    scenario: ErrorScenario,
) -> list[MockReply]:
    """构造不同的 HTTP 或模型协议异常场景。"""

    if scenario == "auth":
        return [
            MockReply(
                status_code=401,
                body={
                    "error": {
                        "message": "Simulated invalid API key",
                        "type": "invalid_request_error",
                        "code": "invalid_api_key",
                        "param": None,
                    }
                },
            )
        ]

    if scenario == "timeout":
        return [
            MockReply(body=make_sdk_tool_response(provider)),
            MockReply(timeout=True),
        ]

    if scenario == "invalid_arguments":
        return [
            MockReply(
                body=make_sdk_tool_response(
                    provider,
                    tool_calls=[
                        make_sdk_tool_call(
                            arguments={
                                "a": "123",
                                "b": 456,
                            }
                        )
                    ],
                )
            )
        ]

    if scenario == "multiple_tools":
        return [
            MockReply(
                body=make_sdk_tool_response(
                    provider,
                    tool_calls=[
                        make_sdk_tool_call(),
                        make_sdk_tool_call(
                            call_id="integration_call_002",
                        ),
                    ],
                )
            )
        ]

    raise ValueError("不支持的集成测试异常场景")


@pytest.mark.parametrize(
    ("provider", "scenario", "expected_code"),
    [
        (
            "deepseek",
            "auth",
            "LLM_AUTH_ERROR",
        ),
        (
            "qwen",
            "timeout",
            "LLM_TIMEOUT",
        ),
        (
            "deepseek",
            "invalid_arguments",
            "INVALID_TOOL_ARGUMENTS",
        ),
        (
            "qwen",
            "multiple_tools",
            "MULTIPLE_TOOL_CALLS_NOT_SUPPORTED",
        ),
    ],
    ids=[
        "authentication",
        "second-round-timeout",
        "invalid-tool-arguments",
        "multiple-tool-calls",
    ],
)
@pytest.mark.parametrize(
    "execution",
    ["sync", "async"],
)
def test_error_integration(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    provider: Provider,
    scenario: ErrorScenario,
    expected_code: str,
    execution: ExecutionMode,
) -> None:
    """GX01-GX04：真实组件之间的异常传播。"""

    setup_logging("DEBUG")

    http = install_http_mock(
        monkeypatch,
        replies=make_error_replies(
            provider,
            scenario,
        ),
        execution=execution,
    )

    components = build_components(provider)

    messages = script.build_messages("tool")

    original = [message.model_dump() for message in messages]

    with pytest.raises((LLMError, ToolError)) as exc_info:
        invoke_runner(
            components.runner,
            messages,
            execution,
        )

    error = exc_info.value

    assert error.code == expected_code

    trace = components.trace

    for request in http.requests:
        assert_common_request(
            request,
            provider,
            execution,
        )

    assert_initial_request(
        http.requests[0],
        messages,
    )

    if scenario == "auth":
        assert isinstance(error, LLMError)

        assert isinstance(
            error.__cause__,
            AuthenticationError,
        )

        assert len(http.requests) == 1
        assert len(trace.model_calls) == 1

        assert trace.model_calls[0].response is None

        assert trace.tool_executions == []

    elif scenario == "timeout":
        assert isinstance(error, LLMError)

        assert isinstance(
            error.__cause__,
            APITimeoutError,
        )

        assert len(http.requests) == 2
        assert len(trace.model_calls) == 2
        assert len(trace.tool_executions) == 1

        assert trace.model_calls[0].response is not None

        assert trace.model_calls[1].response is None

        tool_message = trace.tool_executions[0].result

        assert tool_message is not None
        assert tool_message.content == "579"

        assert_tool_replay_request(
            http.requests[1],
            messages,
        )

        result = script.validate_tool(
            trace,
            messages,
            None,
        )

        assert not result.passed

        assert [
            result.e1,
            result.e2,
            result.e3,
            result.e4,
        ] == [
            "PASS",
            "PASS",
            "PASS",
            "NOT_RUN",
        ]

        usage = script.summarize_usage(
            trace,
            None,
        )

        assert not usage.complete

        assert usage.rounds == [
            script.TokenUsage(100, 20, 120),
            None,
        ]

        assert usage.known == script.TokenUsage(
            100,
            20,
            120,
        )

        assert usage.accumulated is None
        assert usage.final is None

    elif scenario == "invalid_arguments":
        assert isinstance(error, ToolError)

        assert isinstance(
            error.__cause__,
            ValidationError,
        )

        assert len(http.requests) == 1
        assert len(trace.model_calls) == 1
        assert len(trace.tool_executions) == 1

        first_response = trace.model_calls[0].response

        assert first_response is not None

        assert first_response.tool_calls[0]["args"] == {
            "a": "123",
            "b": 456,
        }

        assert trace.tool_executions[0].result is None

    elif scenario == "multiple_tools":
        assert isinstance(error, ToolError)

        assert len(http.requests) == 1
        assert len(trace.model_calls) == 1

        first_response = trace.model_calls[0].response

        assert first_response is not None

        assert len(first_response.tool_calls) == 2

        assert trace.tool_executions == []

    captured = capsys.readouterr()

    completed_tools = captured.err.count("Tool execution completed: name=add_numbers")

    expected_completed_tools = 1 if scenario == "timeout" else 0

    assert completed_tools == expected_completed_tools

    assert [message.model_dump() for message in messages] == original
