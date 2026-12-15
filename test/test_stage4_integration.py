"""阶段 4：真实 Agent 从 SDK HTTP 边界到业务结果的 16 项离线集成测试。"""

import asyncio
import ipaddress
import json
import os
import socket
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from unittest.mock import AsyncMock, Mock

import httpx
import httpx2
import pytest
from openai import APITimeoutError, AuthenticationError
from pydantic import ValidationError

from knowledge_base_agent.agent.knowledge_agent import KnowledgeAgent
from knowledge_base_agent.agent.prompts import DEFAULT_SYSTEM_PROMPT
from knowledge_base_agent.agent.protocol import AgentContext, AgentResult
from knowledge_base_agent.config import settings as settings_module
from knowledge_base_agent.config.settings import load_settings
from knowledge_base_agent.core.exceptions import AgentError, LLMError, ToolError
from knowledge_base_agent.core.logging import setup_logging
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.llm.factory import create_chat_model
from knowledge_base_agent.tools.registry import ToolRegistry
from knowledge_base_agent.tools.test_tools import add_numbers
from scripts import test_agent as script

pytestmark = pytest.mark.usefixtures("restore_logger")

Provider = Literal["deepseek", "qwen"]
RunMode = Literal["direct", "tool"]
JsonObject = dict[str, object]

FAKE_API_KEY = "sk-stage4-private-test-marker"
RAW_ERROR = "STAGE4_PRIVATE_SDK_ERROR"
TOOL_CALL_ID = "stage4-call-001"
TIMEOUT_SECONDS = 10


# ============================================================
# 测试配置和网络隔离
# ============================================================


@pytest.fixture(autouse=True)
def block_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """默认拒绝 HTTP 与外部 TCP；仅允许 Windows asyncio 所需回环连接。"""
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    blocked: list[str] = []

    def is_loopback(address: object) -> bool:
        if not isinstance(address, tuple) or not address:
            return False
        host = address[0]
        if not isinstance(host, str):
            return False
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    def guarded_connect(sock: socket.socket, address: tuple[str, int] | str) -> None:
        if not is_loopback(address):
            blocked.append("socket.connect")
            raise AssertionError("Unexpected external connection")
        real_connect(sock, address)

    def guarded_connect_ex(sock: socket.socket, address: tuple[str, int] | str) -> int:
        if not is_loopback(address):
            blocked.append("socket.connect_ex")
            raise AssertionError("Unexpected external connection")
        return real_connect_ex(sock, address)

    def reject_http(*args: object, **kwargs: object) -> None:
        blocked.append("HTTP send")
        raise AssertionError("Unexpected HTTP transport")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(httpx.Client, "send", Mock(side_effect=reject_http))
    monkeypatch.setattr(httpx.AsyncClient, "send", AsyncMock(side_effect=reject_http))
    monkeypatch.setattr(httpx2.Client, "send", Mock(side_effect=reject_http))
    monkeypatch.setattr(httpx2.AsyncClient, "send", AsyncMock(side_effect=reject_http))

    yield

    assert blocked == []


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """使用真实加载器，只改变配置文件根目录和进程环境。"""
    monkeypatch.setattr(settings_module, "PROJECT_ROOT", tmp_path)
    env = {
        "APP_NAME": "knowledge-base-agent",
        "APP_ENV": "test",
        "DEFAULT_USER_ID": "stage4-user",
        "LOG_LEVEL": "INFO",
        "API_HOST": "127.0.0.1",
        "API_PORT": "8000",
        "DATA_DIR": str(tmp_path / "data"),
        "LLM_PROVIDER": "deepseek",
        "LLM_TEMPERATURE": "0",
        "LLM_TIMEOUT": "5",
        "LLM_MAX_RETRIES": "0",
        "DEEPSEEK_API_KEY": FAKE_API_KEY,
        "DEEPSEEK_MODEL": "deepseek-flash",
        "DEEPSEEK_BASE_URL": "https://deepseek.example.invalid/v1",
        "DASHSCOPE_API_KEY": FAKE_API_KEY,
        "QWEN_MODEL": "qwen4-max",
        "DASHSCOPE_BASE_URL": "https://qwen.example.invalid/v1",
        "MONGODB_URI": "",
        "MONGODB_DATABASE": "stage4_test",
        "MILVUS_URI": "",
        "MILVUS_TOKEN": "",
        "MILVUS_COLLECTION": "stage4_test",
        "LANGSMITH_TRACING": "false",
        "LANGCHAIN_TRACING_V2": "false",
        "LANGCHAIN_TRACING": "false",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)


def expected_model(provider: Provider) -> str:
    return "deepseek-flash" if provider == "deepseek" else "qwen4-max"


def expected_url(provider: Provider) -> str:
    return f"https://{provider}.example.invalid/v1/chat/completions"


# ============================================================
# SDK 响应构造与动态 JSON 收窄
# ============================================================


def require_object(value: object) -> JsonObject:
    assert isinstance(value, dict)
    result: JsonObject = {}
    for key, item in value.items():
        assert isinstance(key, str)
        result[key] = item
    return result


def require_array(value: object) -> list[object]:
    assert isinstance(value, list)
    return [item for item in value]


def make_sdk_tool_call(
    *,
    name: str = "add_numbers",
    arguments: str = '{"a":123,"b":456}',
    call_id: str = TOOL_CALL_ID,
) -> JsonObject:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def make_sdk_response(
    provider: Provider,
    content: str | None,
    *,
    tool_calls: list[JsonObject] | None = None,
    input_tokens: int = 100,
    output_tokens: int = 20,
) -> JsonObject:
    message: JsonObject = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-stage4-integration",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": expected_model(provider),
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
                "logprobs": None,
            }
        ],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    }


@dataclass(frozen=True)
class MockReply:
    body: JsonObject = field(default_factory=dict)
    status_code: int = 200
    timeout: bool = False


def direct_reply(provider: Provider, content: str = "READY") -> MockReply:
    return MockReply(body=make_sdk_response(provider, content))


def tool_reply(provider: Provider, calls: list[JsonObject] | None = None) -> MockReply:
    return MockReply(
        body=make_sdk_response(
            provider,
            None,
            tool_calls=[make_sdk_tool_call()] if calls is None else calls,
        )
    )


def final_reply(provider: Provider) -> MockReply:
    return MockReply(body=make_sdk_response(provider, "579", input_tokens=150, output_tokens=10))


def auth_reply() -> MockReply:
    return MockReply(
        status_code=401,
        body={
            "error": {
                "message": RAW_ERROR,
                "type": "invalid_request_error",
                "code": "invalid_api_key",
                "param": None,
            }
        },
    )


# ============================================================
# HTTP 请求证据和协议断言
# ============================================================


@dataclass(frozen=True)
class HttpRequestRecord:
    method: str
    url: str
    payload: JsonObject


@dataclass
class HttpMockState:
    requests: list[HttpRequestRecord] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)

    def assert_count(self, expected: int) -> None:
        assert self.unexpected == []
        assert len(self.requests) == expected


def assert_common_request(record: HttpRequestRecord, provider: Provider) -> None:
    assert record.method == "POST"
    assert record.url == expected_url(provider)
    payload = record.payload
    assert payload["model"] == expected_model(provider)
    assert payload["temperature"] == 0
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
    assert "a" in required and "b" in required
    properties = require_object(parameters["properties"])
    assert set(properties) == {"a", "b"}
    assert require_object(properties["a"])["type"] == "integer"
    assert require_object(properties["b"])["type"] == "integer"
    if provider == "deepseek":
        assert payload["thinking"] == {"type": "disabled"}
    else:
        assert "thinking" not in payload


def sdk_messages(record: HttpRequestRecord) -> list[JsonObject]:
    return [require_object(item) for item in require_array(record.payload["messages"])]


def assert_initial_request(record: HttpRequestRecord, context: AgentContext) -> None:
    messages = sdk_messages(record)
    assert len(messages) == 2
    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[0]["content"] == DEFAULT_SYSTEM_PROMPT
    assert messages[1]["content"] == context.query


def assert_tool_replay_request(record: HttpRequestRecord, context: AgentContext) -> None:
    messages = sdk_messages(record)
    assert len(messages) == 4
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "tool"]
    assert messages[0]["content"] == DEFAULT_SYSTEM_PROMPT
    assert messages[1]["content"] == context.query
    calls = require_array(messages[2]["tool_calls"])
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
    assert type(args["a"]) is int and args["a"] == 123
    assert type(args["b"]) is int and args["b"] == 456
    assert messages[3]["content"] == "579"
    assert messages[3]["tool_call_id"] == TOOL_CALL_ID == call["id"]


ReplySelector = Callable[[HttpRequestRecord], Awaitable[MockReply]]


def install_transport(
    monkeypatch: pytest.MonkeyPatch,
    provider: Provider,
    select_reply: ReplySelector,
) -> HttpMockState:
    """仅开放指定的 SDK 异步 send；真实 SDK 负责解析及异常转换。"""
    state = HttpMockState()

    async def mock_send(
        client: httpx2.AsyncClient,
        request: httpx2.Request,
        *args: object,
        **kwargs: object,
    ) -> httpx2.Response:
        try:
            decoded: object = json.loads(request.content)
            record = HttpRequestRecord(request.method, str(request.url), require_object(decoded))
            state.requests.append(record)
            assert_common_request(record, provider)
            reply = await select_reply(record)
        except Exception:
            # 记录断言/协议错误，即使 SDK 将它包装也不能静默通过。
            state.unexpected.append("HTTP mock protocol or sequence error")
            raise
        if reply.timeout:
            raise httpx2.ReadTimeout(RAW_ERROR, request=request)
        return httpx2.Response(reply.status_code, json=reply.body, request=request)

    monkeypatch.setattr(httpx2.AsyncClient, "send", mock_send)
    return state


def install_http_mock(
    monkeypatch: pytest.MonkeyPatch,
    provider: Provider,
    replies: list[MockReply],
) -> HttpMockState:
    index = 0

    async def select_reply(record: HttpRequestRecord) -> MockReply:
        nonlocal index
        assert index < len(replies), "Unexpected extra HTTP request"
        reply = replies[index]
        index += 1
        return reply

    return install_transport(monkeypatch, provider, select_reply)


@dataclass
class ConcurrentHttpState:
    http: HttpMockState
    by_query: dict[str, list[HttpRequestRecord]]
    both_started: asyncio.Event
    first_arrivals: set[str]


def install_concurrent_http_mock(
    monkeypatch: pytest.MonkeyPatch,
    provider: Provider,
    direct_context: AgentContext,
    tool_context: AgentContext,
) -> ConcurrentHttpState:
    """根据请求正文选响应，用 Event 证明两次首轮请求确实重叠。"""
    assert direct_context.query != tool_context.query
    by_query: dict[str, list[HttpRequestRecord]] = {
        direct_context.query: [],
        tool_context.query: [],
    }
    both_started = asyncio.Event()
    first_arrivals: set[str] = set()

    async def select_reply(record: HttpRequestRecord) -> MockReply:
        messages = sdk_messages(record)
        assert len(messages) >= 2
        query = messages[1]["content"]
        assert isinstance(query, str) and query in by_query
        records = by_query[query]
        records.append(record)
        if len(records) == 1:
            context = direct_context if query == direct_context.query else tool_context
            assert_initial_request(record, context)
            first_arrivals.add(query)
            if len(first_arrivals) == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=TIMEOUT_SECONDS)
            if query == direct_context.query:
                return direct_reply(provider)
            return tool_reply(provider)
        assert query == tool_context.query and len(records) == 2
        assert_tool_replay_request(record, tool_context)
        return final_reply(provider)

    http = install_transport(monkeypatch, provider, select_reply)
    return ConcurrentHttpState(http, by_query, both_started, first_arrivals)


# ============================================================
# 真实 Agent 组件组装及公共验收
# ============================================================


@dataclass
class IntegrationComponents:
    agent: KnowledgeAgent
    trace: script.VerificationTrace
    registry: ToolRegistry


def build_components(monkeypatch: pytest.MonkeyPatch, provider: Provider) -> IntegrationComponents:
    monkeypatch.setenv("LLM_PROVIDER", provider)
    settings = load_settings()
    assert settings.llm.provider == provider
    assert settings.llm.temperature == 0
    assert settings.llm.max_retries == 0
    setup_logging(settings.app.log_level)
    model = create_chat_model(settings)
    registry = ToolRegistry()
    registry.register(add_numbers)
    bound_model = model.bind_tools(registry.list_tools(), tool_choice="auto")
    trace = script.VerificationTrace()
    client = LLMClient(script.ObservedModel(bound_model, trace).as_runnable())
    executor = script.ObservedToolExecutor(registry, trace)
    agent = KnowledgeAgent(client, executor)
    return IntegrationComponents(agent, trace, registry)


def run_agent(components: IntegrationComponents, context: AgentContext) -> AgentResult:
    with script.NodeEventRecorder(components.trace):
        return asyncio.run(components.agent.run(context))


def assert_result(result: AgentResult, context: AgentContext, answer: str) -> None:
    assert isinstance(result, AgentResult)
    assert result.answer == answer
    assert result.session_id == context.session_id
    assert result.request_id == context.request_id
    assert result.sources == []


def assert_trace_counts(
    trace: script.VerificationTrace,
    *,
    models: int,
    attempts: int,
    successes: int,
    events: int,
) -> None:
    assert len(trace.model_calls) == models
    assert len(trace.tool_executions) == attempts
    assert sum(record.result is not None for record in trace.tool_executions) == successes
    assert len(trace.node_events) == events


def assert_successful_tool(trace: script.VerificationTrace) -> None:
    assert len(trace.tool_executions) == 1
    execution = trace.tool_executions[0]
    assert execution.tool_call["id"] == TOOL_CALL_ID
    assert execution.tool_call["name"] == "add_numbers"
    assert execution.tool_call["args"] == {"a": 123, "b": 456}
    result = execution.result
    assert result is not None
    assert result.content == "579"
    assert result.name == "add_numbers"
    assert result.tool_call_id == TOOL_CALL_ID
    assert result.status == "success"


def assert_direct_success(
    trace: script.VerificationTrace, context: AgentContext, result: AgentResult
) -> None:
    assert_result(result, context, "READY")
    assert_trace_counts(trace, models=1, attempts=0, successes=0, events=2)
    verification = script.validate_direct(trace, context, result)
    assert verification.passed and verification.code is None
    usage = script.summarize_usage(trace)
    assert usage.status == "COMPLETE"
    assert usage.rounds == [script.TokenUsage(100, 20, 120)]
    assert usage.final == usage.accumulated == usage.known == script.TokenUsage(100, 20, 120)


def assert_tool_success(
    trace: script.VerificationTrace, context: AgentContext, result: AgentResult
) -> None:
    assert_result(result, context, "579")
    assert_trace_counts(trace, models=2, attempts=1, successes=1, events=6)
    assert_successful_tool(trace)
    verification = script.validate_tool(trace, context, result)
    assert verification.passed and verification.code is None
    assert [
        verification.ae1,
        verification.ae2,
        verification.ae3,
        verification.ae4,
        verification.ae5,
        verification.ae6,
        verification.ae7,
    ] == ["PASS"] * 7
    usage = script.summarize_usage(trace)
    assert usage.status == "COMPLETE"
    assert usage.rounds == [script.TokenUsage(100, 20, 120), script.TokenUsage(150, 10, 160)]
    assert usage.final == script.TokenUsage(150, 10, 160)
    assert usage.accumulated == usage.known == script.TokenUsage(250, 30, 280)


def run_success_case(monkeypatch: pytest.MonkeyPatch, provider: Provider, mode: RunMode) -> None:
    replies = (
        [direct_reply(provider)]
        if mode == "direct"
        else [tool_reply(provider), final_reply(provider)]
    )
    http = install_http_mock(monkeypatch, provider, replies)
    components = build_components(monkeypatch, provider)
    context = script.build_context(mode)
    snapshot = context.model_dump()
    result = run_agent(components, context)
    http.assert_count(len(replies))
    assert_initial_request(http.requests[0], context)
    assert components.registry.get("add_numbers") is add_numbers
    if mode == "direct":
        assert_direct_success(components.trace, context, result)
    else:
        assert_tool_replay_request(http.requests[1], context)
        assert_tool_success(components.trace, context, result)
    assert context.model_dump() == snapshot


# ============================================================
# SI01-SI04：正常路径
# ============================================================


def test_stage4_deepseek_direct_response(monkeypatch: pytest.MonkeyPatch) -> None:
    run_success_case(monkeypatch, "deepseek", "direct")


def test_stage4_deepseek_tool_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    run_success_case(monkeypatch, "deepseek", "tool")


def test_stage4_qwen_direct_response(monkeypatch: pytest.MonkeyPatch) -> None:
    run_success_case(monkeypatch, "qwen", "direct")


def test_stage4_qwen_tool_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    run_success_case(monkeypatch, "qwen", "tool")


# ============================================================
# II01-II02：同一 Agent 实例的运行隔离
# ============================================================


def make_isolation_context(label: str, mode: RunMode) -> AgentContext:
    query = script.DIRECT_QUERY if mode == "direct" else script.TOOL_QUERY
    return AgentContext(
        session_id=f"session-{label}",
        request_id=f"request-{label}",
        user_id=f"user-{label}",
        query=f"request-{label}\n{query}",
    )


def snapshot_trace(trace: script.VerificationTrace) -> script.VerificationTrace:
    return script.VerificationTrace(
        model_calls=list(trace.model_calls),
        tool_executions=list(trace.tool_executions),
        node_events=list(trace.node_events),
    )


def test_stage4_isolates_sequential_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    provider: Provider = "deepseek"
    http = install_http_mock(
        monkeypatch, provider, [tool_reply(provider), final_reply(provider), direct_reply(provider)]
    )
    components = build_components(monkeypatch, provider)
    a = make_isolation_context("a", "tool")
    b = make_isolation_context("b", "direct")
    originals = (a.model_dump(), b.model_dump())

    async def run_both() -> tuple[AgentResult, AgentResult, script.VerificationTrace]:
        with script.NodeEventRecorder(components.trace):
            result_a = await components.agent.run(a)
            trace_a = snapshot_trace(components.trace)
            # 只重置观察数据，不重建 Agent、编译图或执行器。
            components.trace.model_calls.clear()
            components.trace.tool_executions.clear()
            components.trace.node_events.clear()
            result_b = await components.agent.run(b)
        return result_a, result_b, trace_a

    result_a, result_b, trace_a = asyncio.run(run_both())
    http.assert_count(3)
    assert_initial_request(http.requests[0], a)
    assert_tool_replay_request(http.requests[1], a)
    assert_initial_request(http.requests[2], b)
    assert_tool_success(trace_a, a, result_a)
    assert_direct_success(components.trace, b, result_b)
    assert trace_a.model_calls[0].messages[0] is not components.trace.model_calls[0].messages[0]
    assert trace_a.model_calls[0].messages[1] is not components.trace.model_calls[0].messages[1]
    assert (a.model_dump(), b.model_dump()) == originals


def test_stage4_isolates_concurrent_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    provider: Provider = "qwen"
    components = build_components(monkeypatch, provider)
    a = make_isolation_context("a", "direct")
    b = make_isolation_context("b", "tool")
    originals = (a.model_dump(), b.model_dump())

    async def run_both() -> tuple[AgentResult, AgentResult, ConcurrentHttpState]:
        mock = install_concurrent_http_mock(monkeypatch, provider, a, b)
        with script.NodeEventRecorder(components.trace):
            task_a = asyncio.create_task(components.agent.run(a))
            task_b = asyncio.create_task(components.agent.run(b))
            tasks = (task_a, task_b)
            try:
                result_a, result_b = await asyncio.wait_for(
                    asyncio.gather(task_a, task_b), timeout=TIMEOUT_SECONDS
                )
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        assert mock.both_started.is_set()
        return result_a, result_b, mock

    result_a, result_b, mock = asyncio.run(run_both())
    mock.http.assert_count(3)
    assert mock.first_arrivals == {a.query, b.query}
    a_requests = mock.by_query[a.query]
    b_requests = mock.by_query[b.query]
    assert len(a_requests) == 1 and len(b_requests) == 2
    assert_initial_request(a_requests[0], a)
    assert_initial_request(b_requests[0], b)
    assert_tool_replay_request(b_requests[1], b)
    assert_result(result_a, a, "READY")
    assert_result(result_b, b, "579")
    assert_trace_counts(components.trace, models=3, attempts=1, successes=1, events=8)
    assert_successful_tool(components.trace)
    # 共享 Logger 的事件允许交错：只校验总数，不假设全局顺序。
    assert sum(event.node == "agent" for event in components.trace.node_events) == 6
    assert sum(event.node == "tools" for event in components.trace.node_events) == 2
    a_calls = [call for call in components.trace.model_calls if call.messages[1].content == a.query]
    b_calls = [call for call in components.trace.model_calls if call.messages[1].content == b.query]
    assert len(a_calls) == 1 and len(b_calls) == 2
    assert len(a_calls[0].messages) == len(b_calls[0].messages) == 2
    assert len(b_calls[1].messages) == 4
    assert b_calls[1].messages[2] is b_calls[0].response
    assert b_calls[1].messages[3] is components.trace.tool_executions[0].result
    assert a_calls[0].messages[0] is not b_calls[0].messages[0]
    assert a_calls[0].messages[1] is not b_calls[0].messages[1]
    assert (a.model_dump(), b.model_dump()) == originals


# ============================================================
# XI01-XI08：异常与策略
# ============================================================


def test_stage4_propagates_authentication_error(monkeypatch: pytest.MonkeyPatch) -> None:
    provider: Provider = "deepseek"
    http = install_http_mock(monkeypatch, provider, [auth_reply()])
    components = build_components(monkeypatch, provider)
    context = script.build_context("direct")
    with pytest.raises(LLMError) as exc_info:
        run_agent(components, context)
    assert exc_info.value.code == "LLM_AUTH_ERROR"
    assert isinstance(exc_info.value.__cause__, AuthenticationError)
    http.assert_count(1)
    assert_initial_request(http.requests[0], context)
    assert_trace_counts(components.trace, models=1, attempts=0, successes=0, events=1)
    assert components.trace.model_calls[0].response is None
    assert script.summarize_usage(components.trace).status == "UNAVAILABLE"


def test_stage4_propagates_second_round_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    provider: Provider = "qwen"
    http = install_http_mock(monkeypatch, provider, [tool_reply(provider), MockReply(timeout=True)])
    components = build_components(monkeypatch, provider)
    context = script.build_context("tool")
    with pytest.raises(LLMError) as exc_info:
        run_agent(components, context)
    assert exc_info.value.code == "LLM_TIMEOUT"
    assert isinstance(exc_info.value.__cause__, APITimeoutError)
    http.assert_count(2)
    assert_initial_request(http.requests[0], context)
    assert_tool_replay_request(http.requests[1], context)
    trace = components.trace
    assert_trace_counts(trace, models=2, attempts=1, successes=1, events=5)
    assert trace.model_calls[0].response is not None
    assert trace.model_calls[1].response is None
    assert_successful_tool(trace)
    usage = script.summarize_usage(trace)
    assert usage.status == "PARTIAL"
    assert usage.rounds == [script.TokenUsage(100, 20, 120), None]
    assert usage.known == script.TokenUsage(100, 20, 120)
    assert usage.final is None and usage.accumulated is None


def test_stage4_rejects_malformed_tool_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    provider: Provider = "deepseek"
    http = install_http_mock(
        monkeypatch, provider, [tool_reply(provider, [make_sdk_tool_call(arguments='{"a":')])]
    )
    components = build_components(monkeypatch, provider)
    context = script.build_context("tool")
    with pytest.raises(ToolError) as exc_info:
        run_agent(components, context)
    assert exc_info.value.code == "INVALID_TOOL_CALL"
    http.assert_count(1)
    assert_initial_request(http.requests[0], context)
    trace = components.trace
    assert_trace_counts(trace, models=1, attempts=0, successes=0, events=2)
    response = trace.model_calls[0].response
    assert response is not None
    assert response.tool_calls == []
    assert len(response.invalid_tool_calls) == 1
    assert response.invalid_tool_calls[0]["id"] == TOOL_CALL_ID


def test_stage4_rejects_invalid_tool_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    provider: Provider = "qwen"
    http = install_http_mock(
        monkeypatch,
        provider,
        [tool_reply(provider, [make_sdk_tool_call(arguments='{"a":"123","b":456}')])],
    )
    components = build_components(monkeypatch, provider)
    context = script.build_context("tool")
    with pytest.raises(ToolError) as exc_info:
        run_agent(components, context)
    assert exc_info.value.code == "INVALID_TOOL_ARGUMENTS"
    assert isinstance(exc_info.value.__cause__, ValidationError)
    http.assert_count(1)
    assert_initial_request(http.requests[0], context)
    trace = components.trace
    assert_trace_counts(trace, models=1, attempts=1, successes=0, events=3)
    response = trace.model_calls[0].response
    assert response is not None and not response.invalid_tool_calls
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0]["args"] == {"a": "123", "b": 456}
    assert trace.tool_executions[0].tool_call == response.tool_calls[0]
    assert trace.tool_executions[0].result is None


def test_stage4_rejects_unknown_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    provider: Provider = "deepseek"
    http = install_http_mock(
        monkeypatch, provider, [tool_reply(provider, [make_sdk_tool_call(name="missing_tool")])]
    )
    components = build_components(monkeypatch, provider)
    context = script.build_context("tool")
    with pytest.raises(ToolError) as exc_info:
        run_agent(components, context)
    assert exc_info.value.code == "TOOL_NOT_FOUND"
    http.assert_count(1)
    assert_initial_request(http.requests[0], context)
    trace = components.trace
    assert_trace_counts(trace, models=1, attempts=1, successes=0, events=3)
    assert trace.node_events[-1].node == "tools" and trace.node_events[-1].phase == "started"
    assert trace.tool_executions[0].tool_call["name"] == "missing_tool"
    assert trace.tool_executions[0].result is None


def test_stage4_rejects_multiple_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    provider: Provider = "qwen"
    http = install_http_mock(
        monkeypatch,
        provider,
        [
            tool_reply(
                provider, [make_sdk_tool_call(), make_sdk_tool_call(call_id="stage4-call-002")]
            )
        ],
    )
    components = build_components(monkeypatch, provider)
    context = script.build_context("tool")
    with pytest.raises(ToolError) as exc_info:
        run_agent(components, context)
    assert exc_info.value.code == "MULTIPLE_TOOL_CALLS_NOT_SUPPORTED"
    http.assert_count(1)
    assert_initial_request(http.requests[0], context)
    trace = components.trace
    assert_trace_counts(trace, models=1, attempts=0, successes=0, events=2)
    response = trace.model_calls[0].response
    assert response is not None and not response.invalid_tool_calls
    assert len(response.tool_calls) == 2


def test_stage4_rejects_repeated_tool_request(monkeypatch: pytest.MonkeyPatch) -> None:
    provider: Provider = "deepseek"
    http = install_http_mock(
        monkeypatch,
        provider,
        [
            tool_reply(provider),
            tool_reply(provider, [make_sdk_tool_call(call_id="stage4-call-002")]),
        ],
    )
    components = build_components(monkeypatch, provider)
    context = script.build_context("tool")
    with pytest.raises(ToolError) as exc_info:
        run_agent(components, context)
    assert exc_info.value.code == "TOOL_CALL_LIMIT_EXCEEDED"
    http.assert_count(2)
    assert_initial_request(http.requests[0], context)
    assert_tool_replay_request(http.requests[1], context)
    trace = components.trace
    assert_trace_counts(trace, models=2, attempts=1, successes=1, events=6)
    assert_successful_tool(trace)
    response = trace.model_calls[1].response
    assert response is not None and not response.invalid_tool_calls
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0]["id"] == "stage4-call-002"


def test_stage4_rejects_invalid_final_response(monkeypatch: pytest.MonkeyPatch) -> None:
    provider: Provider = "qwen"
    http = install_http_mock(monkeypatch, provider, [direct_reply(provider, " \n\t ")])
    components = build_components(monkeypatch, provider)
    context = script.build_context("direct")
    with pytest.raises(AgentError) as exc_info:
        run_agent(components, context)
    assert exc_info.value.code == "AGENT_INVALID_FINAL_RESPONSE"
    http.assert_count(1)
    assert_initial_request(http.requests[0], context)
    trace = components.trace
    assert_trace_counts(trace, models=1, attempts=0, successes=0, events=2)
    response = trace.model_calls[0].response
    assert response is not None
    assert isinstance(response.content, str) and not response.content.strip()
    assert not response.tool_calls and not response.invalid_tool_calls


# ============================================================
# CI01-CI02：真实 CLI 组装与安全输出
# ============================================================


def assert_safe_output(output: str, query: str) -> None:
    markers = (FAKE_API_KEY, RAW_ERROR, TOOL_CALL_ID, query, json.dumps(query, ensure_ascii=False))
    for marker in markers:
        assert marker not in output
    for line in query.splitlines():
        if line.strip():
            assert line not in output
    assert "tool_call_id" not in output
    assert "prompt_tokens" not in output
    assert "chatcmpl-stage4-integration" not in output
    assert DEFAULT_SYSTEM_PROMPT not in output


def test_stage4_cli_successful_verification(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    provider: Provider = "qwen"
    # 真实 --provider 覆盖并恢复：初始环境与显式参数不同。
    assert os.environ["LLM_PROVIDER"] == "deepseek"
    for mode in ("check", "direct", "tool"):
        replies: list[MockReply] = []
        if mode == "direct":
            replies = [direct_reply(provider)]
        elif mode == "tool":
            replies = [tool_reply(provider), final_reply(provider)]
        http = install_http_mock(monkeypatch, provider, replies)
        assert script.main(["--provider", provider, "--mode", mode]) == 0
        http.assert_count(len(replies))
        assert os.environ["LLM_PROVIDER"] == "deepseek"
        captured = capsys.readouterr()
        output = captured.out
        assert "Provider: qwen" in output
        assert f"Configured model: {expected_model(provider)}" in output
        assert f"Mode: {mode}" in output
        assert f"LLM calls: {len(replies)}" in output
        assert "Verification: PASS" in output
        assert "Error code:" not in output
        if mode == "check":
            assert "Tool attempts: 0" in output
            assert "Node events: 0" in output
            assert "No API request was sent." in output
            assert_safe_output(output + captured.err, script.DIRECT_QUERY)
        elif mode == "direct":
            context = script.build_context("direct")
            assert_initial_request(http.requests[0], context)
            assert "Final answer: READY" in output
            assert "Tool attempts: 0" in output
            assert "Node events: 2" in output
            assert "AgentResult: PASS" in output
            assert "Accumulated: input=100, output=20, total=120" in output
            assert "Usage status: COMPLETE" in output
            assert_safe_output(output + captured.err, context.query)
        else:
            context = script.build_context("tool")
            assert_initial_request(http.requests[0], context)
            assert_tool_replay_request(http.requests[1], context)
            assert "Final answer: 579" in output
            assert "Tool attempts: 1" in output
            assert "Tool successes: 1" in output
            assert "Node events: 6" in output
            assert "AgentResult: PASS" in output
            for index in range(1, 8):
                assert f"AE{index}: PASS" in output
            assert "Accumulated: input=250, output=30, total=280" in output
            assert "Usage status: COMPLETE" in output
            assert_safe_output(output + captured.err, context.query)


def test_stage4_cli_reports_dependency_failure_safely(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    provider: Provider = "deepseek"
    http = install_http_mock(monkeypatch, provider, [tool_reply(provider), MockReply(timeout=True)])
    assert script.main(["--provider", provider, "--mode", "tool"]) == 1
    http.assert_count(2)
    context = script.build_context("tool")
    assert_initial_request(http.requests[0], context)
    assert_tool_replay_request(http.requests[1], context)
    captured = capsys.readouterr()
    output = captured.out
    assert "LLM calls: 2" in output
    assert "Tool attempts: 1" in output
    assert "Tool successes: 1" in output
    assert "Node events: 5" in output
    for index in range(1, 5):
        assert f"AE{index}: PASS" in output
    assert "AE5: FAIL" in output
    assert "AE6: NOT_RUN" in output
    assert "AE7: NOT_RUN" in output
    assert "Error code: LLM_TIMEOUT" in output
    assert "Error code: AGENT_AE5_FAILED" not in output
    assert "Final answer: [omitted]" in output
    assert "Verification: FAIL" in output
    assert "AgentResult: PASS" not in output
    assert "Usage status: PARTIAL" in output
    assert "Accumulated: UNAVAILABLE" in output
    assert "Known subtotal: input=100, output=20, total=120" in output
    assert_safe_output(output + captured.err, context.query)
