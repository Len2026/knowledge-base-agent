"""LangChain 工具基础能力学习与验证。"""

import asyncio

import pytest
from langchain_core.messages import ToolCall, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import ValidationError

from knowledge_base_agent.tools.test_tools import (
    AddNumbersInput,
    add_numbers,
)


def test_tool_type() -> None:
    """验证装饰器将普通函数转换为结构化工具。"""

    assert isinstance(add_numbers, BaseTool)
    assert isinstance(add_numbers, StructuredTool)


def test_tool_metadata() -> None:
    """验证工具名称与用途描述。"""

    assert add_numbers.name == "add_numbers"
    assert "计算两个整数的和" in add_numbers.description


def test_tool_args_schema() -> None:
    """验证工具使用指定的 Pydantic 参数模型。"""

    assert add_numbers.args_schema is AddNumbersInput


def test_tool_json_schema() -> None:
    """验证参数模型生成正确的 JSON Schema。"""

    schema = AddNumbersInput.model_json_schema()

    assert schema["type"] == "object"
    assert set(schema["required"]) == {"a", "b"}
    assert schema["properties"]["a"]["type"] == "integer"
    assert schema["properties"]["b"]["type"] == "integer"
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (123, 456, 579),
        (0, 0, 0),
        (-10, 5, -5),
        (-10, -20, -30),
    ],
)
def test_tool_invoke(
    a: int,
    b: int,
    expected: int,
) -> None:
    """验证不同合法参数下的同步工具执行。"""

    result = add_numbers.invoke(
        {
            "a": a,
            "b": b,
        }
    )

    assert isinstance(result, int)
    assert result == expected


def test_tool_ainvoke() -> None:
    """验证工具支持异步调用。"""

    result = asyncio.run(
        add_numbers.ainvoke(
            {
                "a": 123,
                "b": 456,
            }
        )
    )

    assert isinstance(result, int)
    assert result == 579


@pytest.mark.parametrize(
    "arguments",
    [
        {"a": 123},
        {"b": 456},
        {"a": "123", "b": 456},
        {"a": 123, "b": "456"},
        {"a": 1.5, "b": 456},
        {"a": True, "b": 456},
        {"a": 123, "b": 456, "c": 10},
    ],
)
def test_invalid_tool_arguments(
    arguments: dict[str, object],
) -> None:
    """验证缺失、错误类型及额外参数被拒绝。"""

    with pytest.raises(ValidationError):
        add_numbers.invoke(arguments)


def test_tool_call_returns_tool_message() -> None:
    """验证完整 ToolCall 输入会生成 ToolMessage。"""

    tool_call: ToolCall = {
        "name": "add_numbers",
        "args": {
            "a": 123,
            "b": 456,
        },
        "id": "call_001",
        "type": "tool_call",
    }

    result = add_numbers.invoke(tool_call)

    assert isinstance(result, ToolMessage)
    assert result.content == "579"
    assert result.tool_call_id == "call_001"
    assert result.name == "add_numbers"


def test_manual_tool_message() -> None:
    """验证原始结果可以转换并封装为 ToolMessage。"""

    result = add_numbers.invoke(
        {
            "a": 123,
            "b": 456,
        }
    )

    message = ToolMessage(
        content=str(result),
        tool_call_id="call_002",
        name=add_numbers.name,
    )

    assert message.content == "579"
    assert message.tool_call_id == "call_002"
    assert message.name == "add_numbers"
    assert message.type == "tool"
