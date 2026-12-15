"""真实 LangGraph Agent 验证脚本的 32 项离线测试。"""

import asyncio
import ipaddress
import logging
import os
import socket
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import httpx2
import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
)
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool

from knowledge_base_agent.agent.knowledge_agent import KnowledgeAgent
from knowledge_base_agent.agent.protocol import AgentContext, AgentResult
from knowledge_base_agent.config.settings import load_settings
from knowledge_base_agent.core.exceptions import ConfigurationError, LLMError
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.tools.registry import ToolRegistry
from knowledge_base_agent.tools.test_tools import add_numbers
from scripts import test_agent as script

pytestmark = pytest.mark.usefixtures("restore_logger")

FAKE_API_KEY = "sk-offline-private-test-marker"
RAW_ERROR = "PRIVATE_RAW_ERROR_MARKER"


# ============================================================
# 离线安全与配置隔离
# ============================================================


@pytest.fixture(autouse=True)
def block_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """阻止 HTTP 请求及非回环 socket 连接。"""

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    blocked_attempts: list[str] = []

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

    def guarded_connect(
        sock: socket.socket,
        address: tuple[str, int] | str,
    ) -> None:
        if not is_loopback(address):
            blocked_attempts.append("socket")
            raise AssertionError("Offline test attempted a network connection")
        real_connect(sock, address)

    def guarded_connect_ex(
        sock: socket.socket,
        address: tuple[str, int] | str,
    ) -> int:
        if not is_loopback(address):
            blocked_attempts.append("socket")
            raise AssertionError("Offline test attempted a network connection")
        return real_connect_ex(sock, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)

    # HTTP 层也禁止请求，包括回环地址上的 HTTP 请求。
    # Windows asyncio 自管道仍可使用回环 socket。
    def reject_http(*args: object, **kwargs: object) -> None:
        blocked_attempts.append("http")
        raise AssertionError("Offline test attempted an HTTP request")

    for client_type in (httpx.Client, httpx2.Client):
        monkeypatch.setattr(client_type, "send", Mock(side_effect=reject_http))
    for async_client_type in (httpx.AsyncClient, httpx2.AsyncClient):
        monkeypatch.setattr(async_client_type, "send", AsyncMock(side_effect=reject_http))

    yield

    # 即使某一依赖捕获了阻断异常，测试也不得静默通过。
    assert blocked_attempts == []


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """使用确定性假配置，不读取项目真实 .env，不修改磁盘配置。"""

    env = {
        "APP_NAME": "knowledge-base-agent",
        "APP_ENV": "test",
        "DEFAULT_USER_ID": "offline-user",
        "LOG_LEVEL": "INFO",
        "API_HOST": "127.0.0.1",
        "API_PORT": "8000",
        "DATA_DIR": str(tmp_path / "data"),
        "LLM_PROVIDER": "deepseek",
        "LLM_TEMPERATURE": "0",
        "LLM_TIMEOUT": "60",
        "LLM_MAX_RETRIES": "0",
        "DEEPSEEK_API_KEY": FAKE_API_KEY,
        "DEEPSEEK_MODEL": "deepseek-offline-model",
        "DEEPSEEK_BASE_URL": "https://deepseek.invalid/v1",
        "DASHSCOPE_API_KEY": FAKE_API_KEY,
        "QWEN_MODEL": "qwen-offline-model",
        "DASHSCOPE_BASE_URL": "https://qwen.invalid/v1",
        "MONGODB_URI": "",
        "MONGODB_DATABASE": "offline_test",
        "MILVUS_URI": "",
        "MILVUS_TOKEN": "",
        "MILVUS_COLLECTION": "offline_test",
        "LANGSMITH_TRACING": "false",
        "LANGCHAIN_TRACING_V2": "false",
        "LANGCHAIN_TRACING": "false",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)

    # 真实 load_settings 仍执行，包括环境变量优先级与 Pydantic 校验。
    # 仅替换其配置文件路径，避免读取真实凭据。
    monkeypatch.setattr(
        script,
        "load_settings",
        lambda: load_settings(env_file=tmp_path / "missing.env"),
    )


# ============================================================
# 公共测试基础设施
# ============================================================


def make_call(
    call_id: str = "offline-call-001",
    *,
    name: str = "add_numbers",
    args: dict[str, object] | None = None,
) -> ToolCall:
    return {
        "name": name,
        "args": {"a": 123, "b": 456} if args is None else args,
        "id": call_id,
        "type": "tool_call",
    }


def make_first_response(call: ToolCall | None = None) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[make_call() if call is None else call],
        usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
    )


def make_final_response(answer: str = "579") -> AIMessage:
    return AIMessage(
        content=answer,
        usage_metadata={"input_tokens": 150, "output_tokens": 10, "total_tokens": 160},
    )


def make_invalid_response() -> AIMessage:
    return AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "name": "add_numbers",
                "args": "INVALID_JSON",
                "id": "invalid-call",
                "error": "Invalid JSON",
                "type": "invalid_tool_call",
            }
        ],
    )


class OfflineModel:
    """外部模型替身；记录调用并按顺序返回消息或抛出异常。"""

    def __init__(self, responses: list[AIMessage | BaseException]) -> None:
        self.model_name = "offline-model"
        self.responses = list(responses)
        self.calls: list[list[BaseMessage]] = []
        self.bound_tools: list[BaseTool] = []
        self.tool_choice: str | None = None

    def respond(self, value: LanguageModelInput) -> BaseMessage:
        if not isinstance(value, list):
            raise AssertionError("Expected a message list")
        messages = [message for message in value if isinstance(message, BaseMessage)]
        if len(messages) != len(value):
            raise AssertionError("Unexpected model input")
        index = len(self.calls)
        self.calls.append(messages)
        if index >= len(self.responses):
            raise AssertionError("Unexpected extra model call")
        response = self.responses[index]
        if isinstance(response, BaseException):
            raise response
        return response

    async def arespond(self, value: LanguageModelInput) -> BaseMessage:
        return self.respond(value)

    def as_runnable(self) -> Runnable[LanguageModelInput, BaseMessage]:
        return RunnableLambda(self.respond, afunc=self.arespond)

    def bind_tools(
        self,
        tools: list[BaseTool],
        *,
        tool_choice: str,
    ) -> Runnable[LanguageModelInput, BaseMessage]:
        self.bound_tools = list(tools)
        self.tool_choice = tool_choice
        return self.as_runnable()


def install_model(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[AIMessage | BaseException],
) -> OfflineModel:
    model = OfflineModel(responses)
    monkeypatch.setattr(script, "create_chat_model", Mock(return_value=model))
    return model


def make_evidence(
    mode: script.VerificationMode,
) -> tuple[script.VerificationTrace, AgentContext, AgentResult]:
    """真实 Agent、图、节点、工具与观察器，仅替换外部模型。"""

    context = script.build_context(mode)
    trace = script.VerificationTrace()
    responses: list[AIMessage | BaseException]
    if mode == "direct":
        responses = [make_final_response("READY")]
    elif mode == "tool":
        responses = [make_first_response(), make_final_response()]
    else:
        raise AssertionError("Expected direct or tool mode")

    model = OfflineModel(responses)
    registry = ToolRegistry()
    registry.register(add_numbers)
    observed = script.ObservedModel(model.as_runnable(), trace).as_runnable()
    executor = script.ObservedToolExecutor(registry, trace)
    agent = KnowledgeAgent(LLMClient(observed), executor)
    with script.NodeEventRecorder(trace):
        result = asyncio.run(agent.run(context))

    # 先证明合法基线真实通过，再允许反向测试变异。
    verification = script.validate(mode, trace, context, result)
    assert verification.passed is True
    assert verification.code is None
    if mode == "tool":
        assert evidence_statuses(verification) == ("PASS",) * 7
    return trace, context, result


def evidence_statuses(
    verification: script.VerificationResult,
) -> tuple[script.EvidenceStatus, ...]:
    return (
        verification.ae1,
        verification.ae2,
        verification.ae3,
        verification.ae4,
        verification.ae5,
        verification.ae6,
        verification.ae7,
    )


def assert_direct_failure(
    trace: script.VerificationTrace,
    context: AgentContext,
    result: object,
    code: str = "DIRECT_RESPONSE_MISMATCH",
) -> None:
    verification = script.validate_direct(trace, context, result)
    assert verification.passed is False
    assert verification.code == code
    assert evidence_statuses(verification) == ("NOT_RUN",) * 7


def assert_ae_failure(
    trace: script.VerificationTrace,
    context: AgentContext,
    result: object,
    number: int,
) -> None:
    verification = script.validate_tool(trace, context, result)
    assert verification.passed is False
    assert verification.code == f"AGENT_AE{number}_FAILED"
    assert evidence_statuses(verification) == (
        ("PASS",) * (number - 1) + ("FAIL",) + ("NOT_RUN",) * (7 - number)
    )


def make_usage_trace() -> script.VerificationTrace:
    return script.VerificationTrace(
        model_calls=[
            script.ModelCallRecord([], make_first_response()),
            script.ModelCallRecord([], make_final_response()),
        ],
    )


def assert_cli_failure(
    capsys: pytest.CaptureFixture[str],
    code: str,
) -> str:
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert f"Error code: {code}" in captured.out
    assert "Verification: FAIL" in captured.out
    assert "Verification: PASS" not in captured.out
    assert FAKE_API_KEY not in output
    assert RAW_ERROR not in output
    return output


# ============================================================
# A：CLI 与初始化（6 项）
# ============================================================


def test_parse_args_defaults_to_check() -> None:
    args = script.parse_args([])
    assert args.mode == "check"
    assert args.provider is None


def test_parse_args_accepts_explicit_provider_and_mode() -> None:
    for provider in ("deepseek", "qwen"):
        for mode in ("check", "direct", "tool"):
            args = script.parse_args(["--provider", provider, "--mode", mode])
            assert args.provider == provider
            assert args.mode == mode
    assert script.build_context("direct").query == script.DIRECT_QUERY
    assert script.build_context("tool").query == script.TOOL_QUERY
    with pytest.raises(ValueError):
        script.build_context("check")


def test_parse_args_rejects_invalid_provider(capsys: pytest.CaptureFixture[str]) -> None:
    for argv in (["--provider", "unknown"], ["--mode", "unknown"]):
        with pytest.raises(SystemExit) as exc_info:
            script.parse_args(argv)
        assert exc_info.value.code == 2
        assert "invalid choice" in capsys.readouterr().err


def test_check_initializes_agent_without_model_call(monkeypatch: pytest.MonkeyPatch) -> None:
    # 真实 ChatOpenAI 工厂、bind_tools 和图构造；只监听初始化行为。
    factory = Mock(wraps=script.create_chat_model)
    constructor = Mock(wraps=KnowledgeAgent)
    run = AsyncMock(side_effect=AssertionError("check must not run Agent"))
    monkeypatch.setattr(script, "create_chat_model", factory)
    monkeypatch.setattr(script, "KnowledgeAgent", constructor)
    monkeypatch.setattr(KnowledgeAgent, "run", run)
    assert script.main([]) == 0
    factory.assert_called_once()
    constructor.assert_called_once()
    run.assert_not_called()

    # 非 check 模式的配置保护必须在 Agent.run 前拒绝。
    for key, value in (("LLM_TEMPERATURE", "0.3"), ("LLM_MAX_RETRIES", "2")):
        with monkeypatch.context() as scoped:
            scoped.setenv(key, value)
            assert script.main(["--mode", "direct"]) == 1
            run.assert_not_called()


def test_check_does_not_execute_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    model = install_model(monkeypatch, [])
    sync_execute = Mock(side_effect=AssertionError("Unexpected sync tool call"))
    async_execute = AsyncMock(side_effect=AssertionError("Unexpected async tool call"))
    monkeypatch.setattr(script.ObservedToolExecutor, "execute", sync_execute)
    monkeypatch.setattr(script.ObservedToolExecutor, "aexecute", async_execute)
    assert script.main(["--mode", "check"]) == 0
    assert model.calls == []
    assert [tool.name for tool in model.bound_tools] == ["add_numbers"]
    assert model.tool_choice == "auto"
    sync_execute.assert_not_called()
    async_execute.assert_not_called()


def test_check_reports_provider_model_and_zero_requests(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 使用真实工厂及隔离配置，验证 provider 覆盖后能够恢复。
    for provider, argv in (
        ("qwen", ["--provider", "qwen"]),
        ("deepseek", []),
    ):
        assert script.main(argv) == 0
        captured = capsys.readouterr()
        assert f"Provider: {provider}" in captured.out
        assert f"Configured model: {provider}-offline-model" in captured.out
        assert "Mode: check" in captured.out
        assert "LLM calls: 0" in captured.out
        assert "Tool attempts: 0" in captured.out
        assert "Node events: 0" in captured.out
        assert "No API request was sent." in captured.out
        assert "Verification: PASS" in captured.out
        assert FAKE_API_KEY not in captured.out + captured.err
        assert os.environ["LLM_PROVIDER"] == "deepseek"


# ============================================================
# B：模型观察器（4 项）
# ============================================================


def test_observed_model_records_request_and_response() -> None:
    first = AIMessage(content="SYNC")
    second = AIMessage(content="ASYNC")
    model = OfflineModel([first, second])
    trace = script.VerificationTrace()
    observed = script.ObservedModel(model.as_runnable(), trace).as_runnable()
    messages: list[BaseMessage] = [HumanMessage(content="probe")]
    assert observed.invoke(messages) is first
    assert asyncio.run(observed.ainvoke(messages)) is second
    assert len(trace.model_calls) == 2
    assert trace.model_calls[0].response is first
    assert trace.model_calls[1].response is second
    assert model.calls == [messages, messages]


def test_observed_model_preserves_message_order_and_identity() -> None:
    model = OfflineModel([AIMessage(content="OK")])
    trace = script.VerificationTrace()
    messages: list[BaseMessage] = [SystemMessage(content="system"), HumanMessage(content="query")]
    observed = script.ObservedModel(model.as_runnable(), trace).as_runnable()
    asyncio.run(observed.ainvoke(messages))
    recorded = trace.model_calls[0].messages
    assert recorded is not messages
    assert len(recorded) == 2
    assert recorded[0] is messages[0]
    assert recorded[1] is messages[1]
    messages.append(HumanMessage(content="later"))
    assert len(recorded) == 2


def test_observed_model_records_multiple_rounds() -> None:
    trace, _, _ = make_evidence("tool")
    assert len(trace.model_calls) == 2
    first, second = trace.model_calls
    assert len(first.messages) == 2
    assert len(second.messages) == 4
    assert first.response is second.messages[2]
    assert trace.tool_executions[0].result is second.messages[3]
    assert second.response is not None
    assert second.response.content == "579"
    assert first.response is not second.response
    assert script.summarize_usage(trace).accumulated == script.TokenUsage(250, 30, 280)


def test_observed_model_records_failed_request_without_response() -> None:
    for mode in ("sync", "async"):
        error = RuntimeError("offline model failure")
        model = OfflineModel([error])
        trace = script.VerificationTrace()
        observed = script.ObservedModel(model.as_runnable(), trace).as_runnable()
        messages: list[BaseMessage] = [HumanMessage(content="probe")]
        with pytest.raises(RuntimeError) as exc_info:
            if mode == "sync":
                observed.invoke(messages)
            else:
                asyncio.run(observed.ainvoke(messages))
        assert exc_info.value is error
        assert len(trace.model_calls) == 1
        assert trace.model_calls[0].messages[0] is messages[0]
        assert trace.model_calls[0].response is None
        assert len(model.calls) == 1


# ============================================================
# C：Direct 验收（5 项）
# ============================================================


def test_direct_validation_accepts_expected_answer() -> None:
    trace, context, result = make_evidence("direct")
    verification = script.validate_direct(trace, context, result)
    assert verification.passed is True
    assert verification.code is None
    assert evidence_statuses(verification) == ("NOT_RUN",) * 7
    assert len(trace.model_calls) == 1
    assert trace.tool_executions == []
    assert len(trace.node_events) == 2
    assert result.answer == "READY"
    assert result.sources == []


def test_direct_validation_rejects_tool_call() -> None:
    code = "DIRECT_UNEXPECTED_TOOL_CALL"
    for response in (make_first_response(), make_invalid_response()):
        trace, context, result = make_evidence("direct")
        trace.model_calls[0].response = response
        assert_direct_failure(trace, context, result, code)

    trace, context, result = make_evidence("direct")
    trace.tool_executions.append(script.ToolExecutionRecord(make_call()))
    assert_direct_failure(trace, context, result, code)

    trace, context, result = make_evidence("direct")
    trace.node_events.append(script.NodeEventRecord("tools", "started", "probe", 3, None, 0))
    assert_direct_failure(trace, context, result, code)


def test_direct_validation_rejects_multiple_model_calls() -> None:
    trace, context, result = make_evidence("direct")
    trace.model_calls.append(trace.model_calls[0])
    assert_direct_failure(trace, context, result)
    trace, context, result = make_evidence("direct")
    trace.model_calls.clear()
    assert_direct_failure(trace, context, result)


def test_direct_validation_rejects_unexpected_answer() -> None:
    responses = [
        None,
        AIMessage(content="ready"),
        AIMessage(content="READY\n"),
        AIMessage(content=[{"type": "text", "text": "READY"}]),
    ]
    for response in responses:
        trace, context, result = make_evidence("direct")
        trace.model_calls[0].response = response
        assert_direct_failure(trace, context, result)

    for update in (
        {"answer": "WRONG"},
        {"session_id": "wrong-session"},
        {"request_id": "wrong-request"},
        {"sources": [{"id": "unexpected-source"}]},
    ):
        trace, context, result = make_evidence("direct")
        assert_direct_failure(trace, context, result.model_copy(update=update))
    trace, context, _ = make_evidence("direct")
    assert_direct_failure(trace, context, None)


def test_direct_validation_rejects_modified_input_messages() -> None:
    trace, context, result = make_evidence("direct")
    trace.model_calls[0].messages[0] = SystemMessage(content="modified-system")
    assert_direct_failure(trace, context, result)

    trace, context, result = make_evidence("direct")
    trace.model_calls[0].messages[1] = HumanMessage(content="modified-query")
    assert_direct_failure(trace, context, result)

    trace, context, result = make_evidence("direct")
    trace.model_calls[0].messages.reverse()
    assert_direct_failure(trace, context, result)

    trace, context, result = make_evidence("direct")
    trace.node_events[0] = replace(trace.node_events[0], messages_count=99)
    assert_direct_failure(trace, context, result)


# ============================================================
# D：Tool Calling AE1-AE7（7 项）
# ============================================================


def test_tool_ae1_validates_model_tool_request() -> None:
    invalid_responses = [
        None,
        AIMessage(content="579"),
        make_invalid_response(),
        make_first_response(make_call(name="missing_tool")),
        make_first_response(make_call(" ")),
        make_first_response(make_call(args={"a": "123", "b": 456})),
        make_first_response(make_call(args={"a": 123.0, "b": 456})),
        make_first_response(make_call(args={"a": True, "b": 456})),
        make_first_response(make_call(args={"a": 123, "b": 456, "extra": 1})),
        AIMessage(content="", tool_calls=[make_call(), make_call("second-call")]),
    ]
    for response in invalid_responses:
        trace, context, result = make_evidence("tool")
        trace.model_calls[0].response = response
        assert_ae_failure(trace, context, result, 1)


def test_tool_ae2_validates_tools_node_execution() -> None:
    trace, context, result = make_evidence("tool")
    del trace.node_events[3]
    assert_ae_failure(trace, context, result, 2)

    trace, context, result = make_evidence("tool")
    trace.node_events[2] = replace(trace.node_events[2], messages_count=4)
    assert_ae_failure(trace, context, result, 2)

    trace, context, result = make_evidence("tool")
    trace.node_events[3] = replace(trace.node_events[3], tool_calls=0)
    assert_ae_failure(trace, context, result, 2)

    # 附带保护观察器的退出清理与异常传播，不增加正式测试数。
    logger = logging.getLogger("knowledge_base_agent.agent.nodes")
    original_level = logger.level
    original_handlers = list(logger.handlers)
    error = RuntimeError("recorder cleanup probe")
    with pytest.raises(RuntimeError) as exc_info:
        with script.NodeEventRecorder(script.VerificationTrace()):
            raise error
    assert exc_info.value is error
    assert logger.level == original_level
    assert logger.handlers == original_handlers


def test_tool_ae3_validates_real_executor_success() -> None:
    trace, context, result = make_evidence("tool")
    trace.tool_executions.clear()
    assert_ae_failure(trace, context, result, 3)

    trace, context, result = make_evidence("tool")
    trace.tool_executions.append(trace.tool_executions[0])
    assert_ae_failure(trace, context, result, 3)

    trace, context, result = make_evidence("tool")
    trace.tool_executions[0].result = None
    assert_ae_failure(trace, context, result, 3)

    trace, context, result = make_evidence("tool")
    trace.tool_executions[0].tool_call = make_call("other-call")
    assert_ae_failure(trace, context, result, 3)


def test_tool_ae4_validates_tool_message_call_id() -> None:
    for update in (
        {"tool_call_id": "wrong-id"},
        {"name": "wrong-name"},
        {"content": "580"},
        {"status": "error"},
    ):
        trace, context, result = make_evidence("tool")
        execution = trace.tool_executions[0]
        assert execution.result is not None
        execution.result = execution.result.model_copy(update=update)
        assert_ae_failure(trace, context, result, 4)


def test_tool_ae5_validates_graph_loop_back_to_agent() -> None:
    trace, context, result = make_evidence("tool")
    trace.node_events[4] = replace(trace.node_events[4], messages_count=99)
    assert_ae_failure(trace, context, result, 5)

    trace, context, result = make_evidence("tool")
    del trace.node_events[5]
    assert_ae_failure(trace, context, result, 5)

    trace, context, result = make_evidence("tool")
    trace.node_events[1], trace.node_events[4] = trace.node_events[4], trace.node_events[1]
    assert_ae_failure(trace, context, result, 5)

    trace, context, result = make_evidence("tool")
    trace.model_calls.pop()
    assert_ae_failure(trace, context, result, 5)


def test_tool_ae6_validates_second_round_history() -> None:
    # 四条消息分别复制；正文相同但身份不同，都应在 AE6 被拒绝。
    for index in range(4):
        trace, context, result = make_evidence("tool")
        original = trace.model_calls[1].messages[index]
        copied = original.model_copy()
        assert copied == original
        assert copied is not original
        trace.model_calls[1].messages[index] = copied
        assert_ae_failure(trace, context, result, 6)

    trace, context, result = make_evidence("tool")
    trace.model_calls[1].messages.pop()
    assert_ae_failure(trace, context, result, 6)

    trace, context, result = make_evidence("tool")
    trace.model_calls[0].messages[1] = HumanMessage(content="modified-query")
    assert_ae_failure(trace, context, result, 6)


def test_tool_ae7_validates_agent_result() -> None:
    for response in (None, AIMessage(content="580"), make_first_response()):
        trace, context, result = make_evidence("tool")
        trace.model_calls[1].response = response
        assert_ae_failure(trace, context, result, 7)

    for update in (
        {"answer": "580"},
        {"session_id": "wrong-session"},
        {"request_id": "wrong-request"},
        {"sources": [{"id": "unexpected-source"}]},
    ):
        trace, context, result = make_evidence("tool")
        assert_ae_failure(trace, context, result.model_copy(update=update), 7)
    trace, context, _ = make_evidence("tool")
    assert_ae_failure(trace, context, None, 7)


# ============================================================
# E：Token 用量统计（4 项）
# ============================================================


def test_usage_reports_each_model_round(capsys: pytest.CaptureFixture[str]) -> None:
    summary = script.summarize_usage(make_usage_trace())
    assert summary.status == "COMPLETE"
    assert summary.rounds == [script.TokenUsage(100, 20, 120), script.TokenUsage(150, 10, 160)]
    assert summary.final == script.TokenUsage(150, 10, 160)
    script.print_usage(summary)
    output = capsys.readouterr().out
    assert "Round 1: input=100, output=20, total=120" in output
    assert "Round 2: input=150, output=10, total=160" in output
    assert "Final round: input=150, output=10, total=160" in output


def test_usage_sums_round_token_usage(capsys: pytest.CaptureFixture[str]) -> None:
    summary = script.summarize_usage(make_usage_trace())
    assert summary.status == "COMPLETE"
    assert summary.accumulated == script.TokenUsage(250, 30, 280)
    assert summary.known == summary.accumulated
    assert summary.final != summary.accumulated
    script.print_usage(summary)
    output = capsys.readouterr().out
    assert "Accumulated: input=250, output=30, total=280" in output
    assert "Usage status: COMPLETE" in output


def test_usage_marks_partial_when_round_usage_missing(capsys: pytest.CaptureFixture[str]) -> None:
    trace = make_usage_trace()
    trace.model_calls[1].response = AIMessage(content="NO_USAGE")
    summary = script.summarize_usage(trace)
    assert summary.status == "PARTIAL"
    assert summary.rounds == [script.TokenUsage(100, 20, 120), None]
    assert summary.final is None
    assert summary.accumulated is None
    assert summary.known == script.TokenUsage(100, 20, 120)
    script.print_usage(summary)
    output = capsys.readouterr().out
    assert "Round 2: UNAVAILABLE" in output
    assert "Accumulated: UNAVAILABLE" in output
    assert "Known subtotal: input=100, output=20, total=120" in output
    assert "Usage status: PARTIAL" in output

    # 首轮缺失与末轮缺失是不同场景。
    trace = make_usage_trace()
    trace.model_calls[0].response = None
    summary = script.summarize_usage(trace)
    assert summary.status == "PARTIAL"
    assert summary.rounds == [None, script.TokenUsage(150, 10, 160)]
    assert summary.final == script.TokenUsage(150, 10, 160)
    assert summary.accumulated is None
    assert summary.known == summary.final


def test_usage_marks_unavailable_when_all_usage_missing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    trace = make_usage_trace()
    trace.model_calls[0].response = AIMessage(content="NO_USAGE")
    trace.model_calls[1].response = None
    summary = script.summarize_usage(trace)
    assert summary.status == "UNAVAILABLE"
    assert summary.rounds == [None, None]
    assert summary.final is None
    assert summary.accumulated is None
    assert summary.known is None
    script.print_usage(summary)
    assert "Usage status: UNAVAILABLE" in capsys.readouterr().out

    summary = script.summarize_usage(script.VerificationTrace())
    assert summary.status == "UNAVAILABLE"
    assert summary.rounds == []
    assert summary.final is None
    assert summary.accumulated is None
    assert summary.known is None


# ============================================================
# F：异常与输出安全（6 项）
# ============================================================


def test_main_returns_one_on_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 真实模型工厂拒绝缺失凭据，不让模型替身掩盖配置问题。
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    assert script.main([]) == 1
    assert_cli_failure(capsys, "INVALID_LLM_CONFIG")
    assert script.main(["--mode", "direct"]) == 1
    assert_cli_failure(capsys, "INVALID_LLM_CONFIG")

    # 临时 provider 覆盖在 load_settings 异常时也必须恢复。
    monkeypatch.setenv("LLM_TEMPERATURE", "invalid")
    assert script.main(["--provider", "qwen"]) == 1
    assert_cli_failure(capsys, "CONFIGURATION_ERROR")
    assert os.environ["LLM_PROVIDER"] == "deepseek"


def test_main_returns_one_on_llm_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    error = LLMError(message=RAW_ERROR, code="LLM_TIMEOUT")
    model = install_model(monkeypatch, [error])
    assert script.main(["--mode", "direct"]) == 1
    assert len(model.calls) == 1
    output = assert_cli_failure(capsys, "LLM_TIMEOUT")
    assert "LLM calls: 1" in output
    assert "Tool attempts: 0" in output

    error = LLMError(message=RAW_ERROR, code="LLM_REQUEST_ERROR")
    model = install_model(monkeypatch, [make_first_response(), error])
    assert script.main(["--mode", "tool"]) == 1
    assert len(model.calls) == 2
    output = assert_cli_failure(capsys, "LLM_REQUEST_ERROR")
    assert "LLM calls: 2" in output
    assert "Tool successes: 1" in output
    # 第二轮模型失败，第二轮 Agent completed 事件不存在；AE5 首先失败。
    assert "AE5: FAIL" in output
    assert "AE6: NOT_RUN" in output
    assert "AE7: NOT_RUN" in output
    assert "Usage status: PARTIAL" in output


def test_main_returns_one_on_tool_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cases = [
        (make_call(name="missing_tool"), "TOOL_NOT_FOUND"),
        (make_call(args={"a": RAW_ERROR, "b": 456}), "INVALID_TOOL_ARGUMENTS"),
    ]
    for call, code in cases:
        model = install_model(monkeypatch, [make_first_response(call)])
        assert script.main(["--mode", "tool"]) == 1
        assert len(model.calls) == 1
        output = assert_cli_failure(capsys, code)
        assert "Tool attempts: 1" in output
        assert "Tool successes: 0" in output
        assert "Final answer: [omitted]" in output


def test_main_returns_one_on_agent_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 真实 KnowledgeAgent 对空最终答案的拒绝。
    model = install_model(monkeypatch, [AIMessage(content="")])
    assert script.main(["--mode", "direct"]) == 1
    assert len(model.calls) == 1
    output = assert_cli_failure(capsys, "AGENT_INVALID_FINAL_RESPONSE")
    assert "LLM calls: 1" in output
    assert "Final answer: [omitted]" in output


def test_main_propagates_unexpected_error(monkeypatch: pytest.MonkeyPatch) -> None:
    error = RuntimeError("unexpected offline failure")
    model = install_model(monkeypatch, [error])
    logger = logging.getLogger("knowledge_base_agent.agent.nodes")
    original_level = logger.level
    original_handlers = list(logger.handlers)
    with pytest.raises(RuntimeError) as exc_info:
        script.main(["--mode", "direct"])
    assert exc_info.value is error
    assert len(model.calls) == 1
    assert logger.level == original_level
    assert logger.handlers == original_handlers


def test_output_redacts_api_key_and_raw_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    error = ConfigurationError(
        message=f"{FAKE_API_KEY}: {RAW_ERROR}",
        code="INVALID_LLM_CONFIG",
    )
    monkeypatch.setattr(script, "create_chat_model", Mock(side_effect=error))
    assert script.main([]) == 1
    assert_cli_failure(capsys, "INVALID_LLM_CONFIG")
    assert script.main(["--mode", "direct"]) == 1
    assert_cli_failure(capsys, "INVALID_LLM_CONFIG")

    # 真实 CLI 证据校验失败时，不能打印未通过验收的模型正文。
    model = install_model(monkeypatch, [AIMessage(content=f"{FAKE_API_KEY} {RAW_ERROR}")])
    assert script.main(["--mode", "direct"]) == 1
    assert len(model.calls) == 1
    output = assert_cli_failure(capsys, "DIRECT_RESPONSE_MISMATCH")
    assert "Final answer: [omitted]" in output

    # 成功模式也只输出固定答案，不输出完整查询、工具调用 ID 或历史。
    model = install_model(monkeypatch, [make_first_response(), make_final_response()])
    assert script.main(["--mode", "tool"]) == 0
    assert len(model.calls) == 2
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "Final answer: 579" in captured.out
    assert "Verification: PASS" in captured.out
    for marker in (FAKE_API_KEY, RAW_ERROR, "offline-call-001", script.TOOL_QUERY):
        assert marker not in output
