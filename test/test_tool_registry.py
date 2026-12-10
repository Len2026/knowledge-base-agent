"""工具注册中心测试。"""

import pytest
from langchain_core.tools import tool

from knowledge_base_agent.core.exceptions import ToolError
from knowledge_base_agent.tools.registry import ToolRegistry
from knowledge_base_agent.tools.test_tools import add_numbers


@tool
def multiply_numbers(a: int, b: int) -> int:
    """计算两个整数的乘积。"""

    return a * b


@tool("add_numbers")
def duplicate_add_numbers(a: int, b: int) -> int:
    """模拟具有重复名称的工具。"""

    return a - b


@pytest.fixture
def registry() -> ToolRegistry:
    """为每项测试创建独立的工具注册中心。"""

    return ToolRegistry()


def test_register_tool(registry: ToolRegistry) -> None:
    """验证工具能够成功注册。"""

    registry.register(add_numbers)

    assert registry.contains("add_numbers")


def test_duplicate_registration(
    registry: ToolRegistry,
) -> None:
    """验证重复注册被拒绝且原工具不会被覆盖。"""

    registry.register(add_numbers)

    with pytest.raises(ToolError) as exc_info:
        registry.register(duplicate_add_numbers)

    assert exc_info.value.code == "TOOL_ALREADY_REGISTERED"
    assert registry.get("add_numbers") is add_numbers
    assert len(registry.list_tools()) == 1


def test_get_tool(registry: ToolRegistry) -> None:
    """验证根据名称获取已注册的工具。"""

    registry.register(add_numbers)

    result = registry.get("add_numbers")

    assert result is add_numbers


def test_get_unknown_tool(
    registry: ToolRegistry,
) -> None:
    """验证查找未注册工具时抛出统一异常。"""

    with pytest.raises(ToolError) as exc_info:
        registry.get("unknown_tool")

    assert exc_info.value.code == "TOOL_NOT_FOUND"


def test_list_tools(registry: ToolRegistry) -> None:
    """验证工具列表包含全部已注册工具。"""

    registry.register(add_numbers)
    registry.register(multiply_numbers)

    tools = registry.list_tools()

    assert len(tools) == 2
    assert {tool.name for tool in tools} == {
        "add_numbers",
        "multiply_numbers",
    }


def test_empty_registry(
    registry: ToolRegistry,
) -> None:
    """验证新创建的注册中心默认为空。"""

    assert registry.list_tools() == []


def test_list_tools_is_independent(
    registry: ToolRegistry,
) -> None:
    """验证修改返回列表不会改变内部注册状态。"""

    registry.register(add_numbers)

    tools = registry.list_tools()

    tools.clear()

    assert tools == []
    assert registry.contains("add_numbers")
    assert len(registry.list_tools()) == 1


def test_contains_tool(
    registry: ToolRegistry,
) -> None:
    """验证工具存在与不存在的判断。"""

    assert not registry.contains("add_numbers")

    registry.register(add_numbers)

    assert registry.contains("add_numbers")
    assert not registry.contains("unknown_tool")


def test_registry_instances_are_independent() -> None:
    """验证不同注册中心实例之间相互独立。"""

    first = ToolRegistry()
    second = ToolRegistry()

    first.register(add_numbers)

    assert first.contains("add_numbers")
    assert not second.contains("add_numbers")
    assert second.list_tools() == []
