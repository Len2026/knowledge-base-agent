"""模型工具绑定及 LLMClient 类型兼容性测试。"""

import asyncio
from unittest.mock import patch

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolCall,
)
from langchain_core.runnables import (
    Runnable,
    RunnableBinding,
    RunnableLambda,
)
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.tools.registry import ToolRegistry
from knowledge_base_agent.tools.test_tools import add_numbers


@pytest.fixture
def model() -> ChatOpenAI:
    """创建不发送真实请求的聊天模型。"""

    return ChatOpenAI(
        model="mock-model",
        api_key=SecretStr("test-key"),
        base_url="https://example.invalid/v1",
        max_retries=0,
    )


@pytest.fixture
def registry() -> ToolRegistry:
    """创建仅注册测试工具的 Registry。"""

    registry = ToolRegistry()
    registry.register(add_numbers)

    return registry


@pytest.fixture
def messages() -> list[BaseMessage]:
    """构造测试消息。"""

    return [
        HumanMessage(content="请计算 123 加 456。"),
    ]


@pytest.fixture
def tool_response() -> AIMessage:
    """模拟模型生成的合法工具调用响应。"""

    tool_call: ToolCall = {
        "name": "add_numbers",
        "args": {
            "a": 123,
            "b": 456,
        },
        "id": "call_001",
        "type": "tool_call",
    }

    return AIMessage(
        content="",
        tool_calls=[tool_call],
    )


def test_convert_tool_schema() -> None:
    """验证工具可以转换为 OpenAI 工具定义。"""

    schema = convert_to_openai_tool(add_numbers)

    assert schema["type"] == "function"

    function = schema["function"]

    assert function["name"] == "add_numbers"
    assert "计算两个整数的和" in function["description"]

    parameters = function["parameters"]

    assert parameters["type"] == "object"
    assert set(parameters["required"]) == {"a", "b"}
    assert parameters["properties"]["a"]["type"] == "integer"
    assert parameters["properties"]["b"]["type"] == "integer"
    # LangChain 的 tool_call_schema 会重建子集模型，不带 extra="forbid"，
    # 所以转换后的 OpenAI schema 不含 additionalProperties；
    # 额外参数由本地 Pydantic 校验拦截，见 3.1 test_invalid_tool_arguments。


def test_bind_tools_returns_runnable(
    model: ChatOpenAI,
    registry: ToolRegistry,
) -> None:
    """验证模型工具绑定后的对象类型。"""

    bound_model = model.bind_tools(
        registry.list_tools(),
        tool_choice="auto",
    )

    assert isinstance(bound_model, Runnable)
    assert isinstance(bound_model, RunnableBinding)


def test_binding_preserves_original_model(
    model: ChatOpenAI,
    registry: ToolRegistry,
) -> None:
    """验证绑定对象持有原始模型。"""

    bound_model = model.bind_tools(
        registry.list_tools(),
        tool_choice="auto",
    )

    assert isinstance(bound_model, RunnableBinding)
    assert bound_model.bound is model


def test_binding_contains_tool_schema(
    model: ChatOpenAI,
    registry: ToolRegistry,
) -> None:
    """验证绑定对象保存了正确的工具定义。"""

    bound_model = model.bind_tools(
        registry.list_tools(),
        tool_choice="auto",
    )

    assert isinstance(bound_model, RunnableBinding)

    tools = bound_model.kwargs["tools"]

    assert len(tools) == 1
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "add_numbers"
    assert bound_model.kwargs["tool_choice"] == "auto"


def test_original_model_is_not_modified(
    model: ChatOpenAI,
    registry: ToolRegistry,
) -> None:
    """验证绑定操作不会直接修改原始模型的配置。"""

    original_kwargs = dict(model.model_kwargs)

    model.bind_tools(
        registry.list_tools(),
        tool_choice="auto",
    )

    assert model.model_kwargs == original_kwargs


def test_client_accepts_original_model(
    model: ChatOpenAI,
) -> None:
    """验证原始模型仍然符合 LLMClient 接口。"""

    client = LLMClient(model)

    assert isinstance(client, LLMClient)


def test_client_accepts_bound_model(
    model: ChatOpenAI,
    registry: ToolRegistry,
) -> None:
    """验证绑定工具后的模型能够注入 LLMClient。"""

    bound_model = model.bind_tools(
        registry.list_tools(),
        tool_choice="auto",
    )

    client = LLMClient(bound_model)

    assert isinstance(client, LLMClient)


def test_bound_model_forwards_tool_definitions(
    model: ChatOpenAI,
    registry: ToolRegistry,
    messages: list[BaseMessage],
    tool_response: AIMessage,
) -> None:
    """验证绑定模型执行时会传递工具定义。"""

    bound_model = model.bind_tools(
        registry.list_tools(),
        tool_choice="auto",
    )

    client = LLMClient(bound_model)

    with patch.object(
        ChatOpenAI,
        "invoke",
        return_value=tool_response,
    ) as mock_invoke:
        result = client.invoke(messages)

    assert result is tool_response

    mock_invoke.assert_called_once()

    kwargs = mock_invoke.call_args.kwargs

    assert kwargs["tool_choice"] == "auto"
    assert kwargs["tools"][0]["function"]["name"] == "add_numbers"


def test_runnable_sync_tool_response(
    messages: list[BaseMessage],
    tool_response: AIMessage,
) -> None:
    """验证同步 Runnable 响应保留完整工具调用信息。"""

    def respond(_: LanguageModelInput) -> BaseMessage:
        return tool_response

    runnable = RunnableLambda(respond)

    client = LLMClient(runnable)

    result = client.invoke(messages)

    assert result is tool_response
    assert result.content == ""
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["name"] == "add_numbers"
    assert result.tool_calls[0]["id"] == "call_001"
    assert result.tool_calls[0]["args"] == {
        "a": 123,
        "b": 456,
    }


def test_runnable_async_tool_response(
    messages: list[BaseMessage],
    tool_response: AIMessage,
) -> None:
    """验证异步 Runnable 响应保留完整工具调用信息。"""

    async def respond(_: LanguageModelInput) -> BaseMessage:
        return tool_response

    runnable = RunnableLambda(respond)

    client = LLMClient(runnable)

    result = asyncio.run(client.ainvoke(messages))

    assert result is tool_response
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["id"] == "call_001"


def test_runnable_direct_response(
    messages: list[BaseMessage],
) -> None:
    """验证 Runnable 可以返回不包含工具调用的普通回答。"""

    response = AIMessage(content="你好，我是知识库助手。")

    def respond(_: LanguageModelInput) -> BaseMessage:
        return response

    client = LLMClient(RunnableLambda(respond))

    result = client.invoke(messages)

    assert result is response
    assert result.tool_calls == []
    assert result.invalid_tool_calls == []


def test_runnable_invalid_tool_calls_are_preserved(
    messages: list[BaseMessage],
) -> None:
    """验证 LLMClient 不擅自丢弃非法工具调用信息。"""

    response = AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "name": "add_numbers",
                "args": "{invalid json",
                "id": "call_invalid",
                "error": "模拟 JSON 解析错误",
                "type": "invalid_tool_call",
            }
        ],
    )

    def respond(_: LanguageModelInput) -> BaseMessage:
        return response

    client = LLMClient(RunnableLambda(respond))

    result = client.invoke(messages)

    assert result is response
    assert result.tool_calls == []
    assert len(result.invalid_tool_calls) == 1
    assert result.invalid_tool_calls[0]["id"] == "call_invalid"
