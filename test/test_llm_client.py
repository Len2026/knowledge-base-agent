"""统一 LLM 客户端测试。"""

import asyncio
from unittest.mock import AsyncMock, Mock

import httpx2
import pytest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_openai import ChatOpenAI
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    RateLimitError,
)

from knowledge_base_agent.core.exceptions import LLMError
from knowledge_base_agent.llm.client import LLMClient

pytestmark = pytest.mark.usefixtures("restore_logger")


@pytest.fixture
def model() -> Mock:
    """创建不发送真实请求的模型测试替身。"""

    return Mock(spec=ChatOpenAI)


@pytest.fixture
def client(model: Mock) -> LLMClient:
    """创建使用模拟模型的 LLM 客户端。"""

    return LLMClient(model)


@pytest.fixture
def messages() -> list[BaseMessage]:
    """构造测试消息列表。"""

    return [
        SystemMessage(content="你是一名知识库助手。"),
        HumanMessage(content="什么是 RAG？"),
    ]


def test_invoke(
    client: LLMClient,
    model: Mock,
    messages: list[BaseMessage],
) -> None:
    """验证同步模型调用。"""

    response = AIMessage(content="RAG 是检索增强生成。")

    model.invoke.return_value = response

    result = client.invoke(messages)

    model.invoke.assert_called_once_with(messages)

    assert result is response


def test_ainvoke(
    client: LLMClient,
    model: Mock,
    messages: list[BaseMessage],
) -> None:
    """验证异步模型调用。"""

    response = AIMessage(content="异步测试回答")

    model.ainvoke = AsyncMock(return_value=response)

    result = asyncio.run(client.ainvoke(messages))

    model.ainvoke.assert_awaited_once_with(messages)

    assert result is response


def test_preserve_full_ai_message(
    client: LLMClient,
    model: Mock,
    messages: list[BaseMessage],
) -> None:
    """验证完整模型响应不会丢失。"""

    response = AIMessage(
        content="测试回答",
        usage_metadata={
            "input_tokens": 20,
            "output_tokens": 10,
            "total_tokens": 30,
        },
        response_metadata={
            "model_name": "mock-model",
            "finish_reason": "stop",
        },
    )

    model.invoke.return_value = response

    result = client.invoke(messages)

    assert result is response
    assert result.usage_metadata == response.usage_metadata
    assert result.response_metadata == response.response_metadata


def test_response_without_usage(
    client: LLMClient,
    model: Mock,
    messages: list[BaseMessage],
) -> None:
    """验证 Token 使用信息缺失时仍然正常返回。"""

    response = AIMessage(content="测试回答")

    model.invoke.return_value = response

    result = client.invoke(messages)

    assert result is response
    assert result.usage_metadata is None


def test_empty_content_is_allowed(
    client: LLMClient,
    model: Mock,
    messages: list[BaseMessage],
) -> None:
    """验证客户端不擅自拒绝空正文消息。"""

    response = AIMessage(content="")

    model.invoke.return_value = response

    result = client.invoke(messages)

    assert result is response


@pytest.mark.parametrize("is_async", [False, True])
def test_invalid_response_type(
    client: LLMClient,
    model: Mock,
    messages: list[BaseMessage],
    is_async: bool,
) -> None:
    """验证同步和异步调用均拒绝错误的响应类型。"""

    response = HumanMessage(content="非预期消息")

    model.invoke.return_value = response
    model.ainvoke = AsyncMock(return_value=response)

    with pytest.raises(LLMError) as exc_info:
        if is_async:
            asyncio.run(client.ainvoke(messages))
        else:
            client.invoke(messages)

    assert exc_info.value.code == "LLM_REQUEST_ERROR"


def _build_api_error(error_type: str) -> APIError:
    """构造用于测试的真实 SDK 异常对象。"""

    request = httpx2.Request(
        method="POST",
        url="https://example.com/v1/chat/completions",
    )

    if error_type == "auth":
        return AuthenticationError(
            message="模拟认证失败",
            response=httpx2.Response(401, request=request),
            body=None,
        )

    if error_type == "rate_limit":
        return RateLimitError(
            message="模拟请求限流",
            response=httpx2.Response(429, request=request),
            body=None,
        )

    if error_type == "timeout":
        return APITimeoutError(request=request)

    if error_type == "connection":
        return APIConnectionError(request=request)

    return BadRequestError(
        message="模拟请求参数错误",
        response=httpx2.Response(400, request=request),
        body=None,
    )


@pytest.mark.parametrize(
    ("error_type", "expected_code"),
    [
        ("auth", "LLM_AUTH_ERROR"),
        ("rate_limit", "LLM_RATE_LIMIT"),
        ("timeout", "LLM_TIMEOUT"),
        ("connection", "LLM_CONNECTION_ERROR"),
        ("request", "LLM_REQUEST_ERROR"),
    ],
)
@pytest.mark.parametrize("is_async", [False, True])
def test_api_error_mapping(
    client: LLMClient,
    model: Mock,
    messages: list[BaseMessage],
    error_type: str,
    expected_code: str,
    is_async: bool,
) -> None:
    """验证同步与异步调用的全部 API 异常映射。"""

    original_error = _build_api_error(error_type)

    model.invoke.side_effect = original_error
    model.ainvoke = AsyncMock(side_effect=original_error)

    with pytest.raises(LLMError) as exc_info:
        if is_async:
            asyncio.run(client.ainvoke(messages))
        else:
            client.invoke(messages)

    assert exc_info.value.code == expected_code
    assert exc_info.value.__cause__ is original_error

    if is_async:
        model.ainvoke.assert_awaited_once_with(messages)
    else:
        model.invoke.assert_called_once_with(messages)


def test_unexpected_error_is_not_swallowed(
    client: LLMClient,
    model: Mock,
    messages: list[BaseMessage],
) -> None:
    """验证意料之外的程序错误不会被错误包装。"""

    model.invoke.side_effect = RuntimeError("模拟程序错误")

    with pytest.raises(RuntimeError):
        client.invoke(messages)


def test_success_logging(
    client: LLMClient,
    model: Mock,
    messages: list[BaseMessage],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证成功调用日志及 Token 统计。"""

    from knowledge_base_agent.core.logging import setup_logging

    setup_logging("DEBUG")

    model.invoke.return_value = AIMessage(
        content="private-answer-content",
        usage_metadata={
            "input_tokens": 20,
            "output_tokens": 10,
            "total_tokens": 30,
        },
    )

    client.invoke(messages)

    output = capsys.readouterr().err

    assert "Sending 2 messages" in output
    assert "Model request completed in" in output
    assert "input=20, output=10, total=30" in output

    assert "什么是 RAG？" not in output
    assert "private-answer-content" not in output


def test_failure_logging(
    client: LLMClient,
    model: Mock,
    messages: list[BaseMessage],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证失败日志不会直接泄露 SDK 原始异常内容。"""

    from knowledge_base_agent.core.logging import setup_logging

    setup_logging("INFO")

    request = httpx2.Request(
        method="POST",
        url="https://example.com/v1/chat/completions",
    )

    model.invoke.side_effect = AuthenticationError(
        message="private-test-api-key",
        response=httpx2.Response(401, request=request),
        body=None,
    )

    with pytest.raises(LLMError):
        client.invoke(messages)

    output = capsys.readouterr().err

    assert "Model request failed" in output
    assert "LLM_AUTH_ERROR" in output
    assert "private-test-api-key" not in output
