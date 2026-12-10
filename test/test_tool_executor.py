"""工具执行器测试。"""

import asyncio
from typing import cast
from unittest.mock import patch

import pytest
from langchain_core.messages import ToolCall, ToolMessage
from langchain_core.tools import BaseTool, ToolException, tool
from pydantic import ValidationError

from knowledge_base_agent.core.exceptions import ToolError
from knowledge_base_agent.core.logging import setup_logging
from knowledge_base_agent.tools.executor import ToolExecutor
from knowledge_base_agent.tools.registry import ToolRegistry
from knowledge_base_agent.tools.test_tools import add_numbers

pytestmark = pytest.mark.usefixtures("restore_logger")


# ============================================================
# 测试辅助工具与 Fixture
# ============================================================


@tool
def no_argument_tool() -> str:
    """返回固定字符串，不需要输入参数。"""

    return "无需参数"


def make_failing_tool(error: BaseException) -> BaseTool:
    """创建能够抛出指定异常的测试工具。"""

    @tool("failing_tool")
    def failing_tool() -> str:
        """模拟工具执行失败。"""

        raise error

    return failing_tool


def make_tool_call(
    name: str = "add_numbers",
    args: dict[str, object] | None = None,
    call_id: str = "call_001",
) -> ToolCall:
    """创建合法的工具调用请求。"""

    return {
        "name": name,
        "args": ({"a": 123, "b": 456} if args is None else args),
        "id": call_id,
        "type": "tool_call",
    }


def run_executor(
    executor: ToolExecutor,
    tool_call: ToolCall,
    mode: str,
) -> ToolMessage:
    """统一执行同步或异步测试路径。"""

    if mode == "sync":
        return executor.execute(tool_call)

    if mode == "async":
        return asyncio.run(executor.aexecute(tool_call))

    raise ValueError("不支持的测试模式")


@pytest.fixture
def registry() -> ToolRegistry:
    """创建独立的工具注册中心。"""

    registry = ToolRegistry()
    registry.register(add_numbers)

    return registry


@pytest.fixture
def executor(registry: ToolRegistry) -> ToolExecutor:
    """创建工具执行器。"""

    return ToolExecutor(registry)


# ============================================================
# TE：正常执行测试，共 9 项
# ============================================================


def test_execute(executor: ToolExecutor) -> None:
    """TE01：同步执行，允许省略 type。"""

    tool_call: ToolCall = {
        "name": "add_numbers",
        "args": {"a": 123, "b": 456},
        "id": "call_sync",
    }

    result = executor.execute(tool_call)

    assert isinstance(result, ToolMessage)
    assert result.content == "579"
    assert isinstance(result.content, str)


def test_aexecute(executor: ToolExecutor) -> None:
    """TE02：异步执行，显式提供 type。"""

    result = asyncio.run(executor.aexecute(make_tool_call()))

    assert isinstance(result, ToolMessage)
    assert result.content == "579"


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_message_metadata(
    executor: ToolExecutor,
    mode: str,
) -> None:
    """TE03、TE04：保留工具名称与调用 ID。"""

    tool_call = make_tool_call(
        call_id=" call_metadata ",
    )

    result = run_executor(
        executor,
        tool_call,
        mode,
    )

    assert result.name == "add_numbers"
    assert result.tool_call_id == " call_metadata "
    assert result.type == "tool"


def test_string_result(
    executor: ToolExecutor,
) -> None:
    """TE05：字符串结果不改变内容。"""

    with patch.object(
        type(add_numbers),
        "invoke",
        return_value="知识库检索成功",
    ):
        result = executor.execute(make_tool_call())

    assert result.content == "知识库检索成功"


def test_none_result(
    executor: ToolExecutor,
) -> None:
    """TE06：None 结果转换为字符串。"""

    with patch.object(
        type(add_numbers),
        "invoke",
        return_value=None,
    ):
        result = executor.execute(make_tool_call())

    assert result.content == "None"


@pytest.mark.parametrize(
    ("raw_result", "expected"),
    [
        (
            {"answer": "你好", "success": True},
            '{"answer": "你好", "success": true}',
        ),
        (
            ["知识库", True, None],
            '["知识库", true, null]',
        ),
    ],
    ids=["dict", "list"],
)
def test_json_result(
    executor: ToolExecutor,
    raw_result: object,
    expected: str,
) -> None:
    """TE07：字典及列表采用 JSON 序列化。"""

    with patch.object(
        type(add_numbers),
        "invoke",
        return_value=raw_result,
    ):
        result = executor.execute(make_tool_call())

    assert result.content == expected


def test_empty_arguments(
    registry: ToolRegistry,
    executor: ToolExecutor,
) -> None:
    """TE08：无参数工具允许空字典。"""

    registry.register(no_argument_tool)

    result = executor.execute(
        make_tool_call(
            name="no_argument_tool",
            args={},
        )
    )

    assert result.content == "无需参数"


# ============================================================
# TV：ToolCall 结构校验，共 26 项
# ============================================================


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "invalid_call",
    [
        "not-a-dict",
        {
            "args": {},
            "id": "call_001",
        },
        {
            "name": 123,
            "args": {},
            "id": "call_001",
        },
        {
            "name": "",
            "args": {},
            "id": "call_001",
        },
        {
            "name": "   ",
            "args": {},
            "id": "call_001",
        },
        {
            "name": "add_numbers",
            "id": "call_001",
        },
        {
            "name": "add_numbers",
            "args": "invalid",
            "id": "call_001",
        },
        {
            "name": "add_numbers",
            "args": {1: 123},
            "id": "call_001",
        },
        {
            "name": "add_numbers",
            "args": {},
        },
        {
            "name": "add_numbers",
            "args": {},
            "id": None,
        },
        {
            "name": "add_numbers",
            "args": {},
            "id": 123,
        },
        {
            "name": "add_numbers",
            "args": {},
            "id": "   ",
        },
        {
            "name": "add_numbers",
            "args": {},
            "id": "call_001",
            "type": None,
        },
    ],
    ids=[
        "not-dict",
        "missing-name",
        "invalid-name-type",
        "empty-name",
        "blank-name",
        "missing-args",
        "invalid-args-type",
        "non-string-arg-key",
        "missing-id",
        "none-id",
        "invalid-id-type",
        "blank-id",
        "invalid-call-type",
    ],
)
def test_invalid_tool_call(
    executor: ToolExecutor,
    mode: str,
    invalid_call: object,
) -> None:
    """TV01-TV13：非法结构统一转换为工具异常。"""

    tool_call = cast(ToolCall, invalid_call)

    method = "invoke" if mode == "sync" else "ainvoke"

    with patch.object(
        type(add_numbers),
        method,
    ) as mock_execute:
        with pytest.raises(ToolError) as exc_info:
            run_executor(
                executor,
                tool_call,
                mode,
            )

    assert exc_info.value.code == "INVALID_TOOL_CALL"
    mock_execute.assert_not_called()


# ============================================================
# TA：业务参数校验与异常链，共 14 项
# ============================================================


@pytest.mark.parametrize("mode", ["sync", "async"])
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
    ids=[
        "missing-b",
        "missing-a",
        "string-a",
        "string-b",
        "float-a",
        "bool-a",
        "extra-argument",
    ],
)
def test_invalid_tool_arguments(
    executor: ToolExecutor,
    mode: str,
    arguments: dict[str, object],
) -> None:
    """TA01-TA07：业务参数校验及原始异常保留。"""

    tool_call = make_tool_call(args=arguments)

    with pytest.raises(ToolError) as exc_info:
        run_executor(
            executor,
            tool_call,
            mode,
        )

    assert exc_info.value.code == "INVALID_TOOL_ARGUMENTS"

    assert isinstance(
        exc_info.value.__cause__,
        ValidationError,
    )


# ============================================================
# TX：异常边界，共 14 项
# ============================================================


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_unknown_tool(
    registry: ToolRegistry,
    executor: ToolExecutor,
    mode: str,
) -> None:
    """TX01：Registry 异常原样传播。"""

    original_error = ToolError(
        message="指定工具未注册",
        code="TOOL_NOT_FOUND",
    )

    with patch.object(
        registry,
        "get",
        side_effect=original_error,
    ):
        with pytest.raises(ToolError) as exc_info:
            run_executor(
                executor,
                make_tool_call(name="unknown_tool"),
                mode,
            )

    assert exc_info.value is original_error
    assert exc_info.value.code == "TOOL_NOT_FOUND"


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_tool_exception(
    registry: ToolRegistry,
    executor: ToolExecutor,
    mode: str,
) -> None:
    """TX02：ToolException 转换并保留异常链。"""

    original_error = ToolException("模拟已知工具执行失败")

    registry.register(make_failing_tool(original_error))

    with pytest.raises(ToolError) as exc_info:
        run_executor(
            executor,
            make_tool_call(
                name="failing_tool",
                args={},
            ),
            mode,
        )

    assert exc_info.value.code == "TOOL_EXECUTION_ERROR"
    assert exc_info.value.__cause__ is original_error


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_existing_tool_error(
    registry: ToolRegistry,
    executor: ToolExecutor,
    mode: str,
) -> None:
    """TX03：已有项目异常不重复包装。"""

    original_error = ToolError(
        message="模拟业务工具失败",
        code="CUSTOM_TOOL_ERROR",
    )

    registry.register(make_failing_tool(original_error))

    with pytest.raises(ToolError) as exc_info:
        run_executor(
            executor,
            make_tool_call(
                name="failing_tool",
                args={},
            ),
            mode,
        )

    assert exc_info.value is original_error
    assert exc_info.value.code == "CUSTOM_TOOL_ERROR"


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "error_type",
    [
        ValueError,
        RuntimeError,
        TypeError,
    ],
)
def test_unexpected_error(
    registry: ToolRegistry,
    executor: ToolExecutor,
    mode: str,
    error_type: type[Exception],
) -> None:
    """TX04-TX06：未知程序异常原样传播。"""

    original_error = error_type("模拟未知程序错误")

    registry.register(make_failing_tool(original_error))

    with pytest.raises(error_type) as exc_info:
        run_executor(
            executor,
            make_tool_call(
                name="failing_tool",
                args={},
            ),
            mode,
        )

    assert exc_info.value is original_error


def test_reject_tool_message_result(
    executor: ToolExecutor,
) -> None:
    """TX07：禁止重复封装已有 ToolMessage。"""

    original_message = ToolMessage(
        content="原始工具结果",
        tool_call_id="call_original",
        name="add_numbers",
    )

    with patch.object(
        type(add_numbers),
        "invoke",
        return_value=original_message,
    ):
        with pytest.raises(
            TypeError,
            match="工具不得直接返回 ToolMessage",
        ):
            executor.execute(make_tool_call())


def test_async_cancellation(
    executor: ToolExecutor,
) -> None:
    """TX08：异步取消异常原样传播。"""

    original_error = asyncio.CancelledError()

    with patch.object(
        type(add_numbers),
        "ainvoke",
        side_effect=original_error,
    ):
        with pytest.raises(asyncio.CancelledError) as exc_info:
            asyncio.run(executor.aexecute(make_tool_call()))

    assert exc_info.value is original_error


# ============================================================
# TL：日志及敏感信息保护，共 7 项
# ============================================================


def test_debug_logging(
    executor: ToolExecutor,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL01：DEBUG 日志包含工具名称及执行方式。"""

    setup_logging("DEBUG")

    executor.execute(make_tool_call())

    output = capsys.readouterr().err

    assert "DEBUG" in output
    assert "Executing tool:" in output
    assert "name=add_numbers" in output
    assert "mode=sync" in output


def test_sync_success_logging(
    executor: ToolExecutor,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL02：同步成功日志包含耗时。"""

    setup_logging("INFO")

    executor.execute(make_tool_call())

    output = capsys.readouterr().err

    assert "INFO" in output
    assert "Tool execution completed:" in output
    assert "name=add_numbers" in output
    assert "mode=sync" in output
    assert "elapsed=" in output
    assert "Executing tool:" not in output


def test_async_success_logging(
    executor: ToolExecutor,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL03：异步成功日志包含耗时。"""

    setup_logging("INFO")

    asyncio.run(executor.aexecute(make_tool_call()))

    output = capsys.readouterr().err

    assert "INFO" in output
    assert "Tool execution completed:" in output
    assert "mode=async" in output
    assert "elapsed=" in output


def test_invalid_call_logging(
    executor: ToolExecutor,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL04：非法调用记录 WARNING。"""

    setup_logging("DEBUG")

    invalid_call = cast(
        ToolCall,
        {"name": "add_numbers", "args": {}},
    )

    with pytest.raises(ToolError):
        executor.execute(invalid_call)

    output = capsys.readouterr().err

    assert "WARNING" in output
    assert "INVALID_TOOL_CALL" in output
    assert "mode=sync" in output
    assert "Tool execution completed:" not in output


def test_validation_error_logging(
    executor: ToolExecutor,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL05：参数校验失败记录 WARNING。"""

    setup_logging("DEBUG")

    with pytest.raises(ToolError):
        executor.execute(
            make_tool_call(
                args={"a": "123", "b": 456},
            )
        )

    output = capsys.readouterr().err

    assert "WARNING" in output
    assert "INVALID_TOOL_ARGUMENTS" in output
    assert "name=add_numbers" in output
    assert "elapsed=" in output


def test_execution_error_logging(
    registry: ToolRegistry,
    executor: ToolExecutor,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL06：已知工具执行失败记录 ERROR。"""

    setup_logging("DEBUG")

    registry.register(make_failing_tool(ToolException("模拟工具执行失败")))

    with pytest.raises(ToolError):
        executor.execute(
            make_tool_call(
                name="failing_tool",
                args={},
            )
        )

    output = capsys.readouterr().err

    assert "ERROR" in output
    assert "TOOL_EXECUTION_ERROR" in output
    assert "name=failing_tool" in output
    assert "elapsed=" in output


def test_sensitive_data_not_logged(
    registry: ToolRegistry,
    executor: ToolExecutor,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TL07：敏感参数、结果及异常信息不得进入日志。"""

    setup_logging("DEBUG")

    secret_argument = "PRIVATE_ARGUMENT_001"
    secret_result = "PRIVATE_RESULT_002"
    secret_error = "PRIVATE_ERROR_003"
    secret_call_id = "PRIVATE_CALL_ID_004"
    secret_unknown_name = "PRIVATE_UNKNOWN_NAME_005"

    # 参数校验失败：不得记录原始非法参数。
    with pytest.raises(ToolError):
        executor.execute(
            make_tool_call(
                args={
                    "a": secret_argument,
                    "b": 456,
                },
                call_id=secret_call_id,
            )
        )

    # 工具执行成功：不得记录原始结果。
    with patch.object(
        type(add_numbers),
        "invoke",
        return_value=secret_result,
    ):
        result = executor.execute(make_tool_call())

    assert result.content == secret_result

    # 工具执行失败：不得记录原始异常内容。
    registry.register(make_failing_tool(ToolException(secret_error)))

    with pytest.raises(ToolError):
        executor.execute(
            make_tool_call(
                name="failing_tool",
                args={},
            )
        )

    # 未注册工具：不得记录未经确认的工具名称。
    with pytest.raises(ToolError):
        executor.execute(
            make_tool_call(
                name=secret_unknown_name,
                args={},
            )
        )

    output = capsys.readouterr().err

    assert secret_argument not in output
    assert secret_result not in output
    assert secret_error not in output
    assert secret_call_id not in output
    assert secret_unknown_name not in output
    assert "INVALID_TOOL_ARGUMENTS" in output
    assert "TOOL_EXECUTION_ERROR" in output
    assert "TOOL_NOT_FOUND" in output
    assert "Tool execution completed:" in output
