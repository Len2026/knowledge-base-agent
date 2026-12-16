"""公共异常模块测试。"""

import pytest

from knowledge_base_agent.core.exceptions import (
    AgentError,
    AppError,
    ConfigurationError,
    DocumentError,
    LLMError,
    MinerUError,
    RepositoryError,
    StorageError,
    ToolError,
)


def test_app_error() -> None:
    """验证应用异常的默认属性。"""
    error = AppError("应用运行失败")

    assert error.message == "应用运行失败"
    assert error.code == "APP_ERROR"
    assert str(error) == "应用运行失败"


def test_app_error_custom_code() -> None:
    """验证自定义错误标识。"""
    error = AppError(
        message="操作失败",
        code="OPERATION_FAILED",
    )

    assert error.code == "OPERATION_FAILED"


def test_configuration_error() -> None:
    """验证配置异常的默认属性。"""
    error = ConfigurationError("配置不合法")

    assert error.message == "配置不合法"
    assert error.code == "CONFIGURATION_ERROR"
    assert str(error) == "配置不合法"


def test_configuration_error_inheritance() -> None:
    """验证配置异常的继承关系。"""
    error = ConfigurationError("缺少必要配置")

    assert isinstance(error, AppError)
    assert isinstance(error, Exception)


def test_configuration_error_can_be_caught() -> None:
    """验证父类能够捕获子类异常。"""
    with pytest.raises(AppError) as exc_info:
        raise ConfigurationError("缺少 API Key")

    assert exc_info.value.code == "CONFIGURATION_ERROR"
    assert exc_info.value.message == "缺少 API Key"


def test_exception_chaining() -> None:
    """验证异常链能够保留原始异常。"""
    with pytest.raises(ConfigurationError) as exc_info:
        try:
            int("invalid")
        except ValueError as exc:
            raise ConfigurationError("配置类型错误") from exc

    assert isinstance(exc_info.value.__cause__, ValueError)


def test_llm_error() -> None:
    """验证 LLM 异常的默认属性。"""

    error = LLMError("模型调用失败")

    assert error.message == "模型调用失败"
    assert error.code == "LLM_ERROR"
    assert str(error) == "模型调用失败"


def test_llm_error_custom_code() -> None:
    """验证 LLM 异常支持具体错误标识。"""

    error = LLMError(
        message="模型请求超时",
        code="LLM_TIMEOUT",
    )

    assert error.message == "模型请求超时"
    assert error.code == "LLM_TIMEOUT"


def test_llm_error_inheritance() -> None:
    """验证 LLM 异常的继承关系。"""

    error = LLMError("模型调用失败")

    assert isinstance(error, AppError)
    assert isinstance(error, Exception)
    assert not isinstance(error, ConfigurationError)


def test_llm_error_can_be_caught() -> None:
    """验证公共异常基类能够捕获 LLM 异常。"""

    with pytest.raises(AppError) as exc_info:
        raise LLMError(
            message="模型认证失败",
            code="LLM_AUTH_ERROR",
        )

    assert exc_info.value.code == "LLM_AUTH_ERROR"
    assert exc_info.value.message == "模型认证失败"


def test_llm_error_chaining() -> None:
    """验证 LLM 异常能够保留原始错误原因。"""

    with pytest.raises(LLMError) as exc_info:
        try:
            raise TimeoutError("模拟网络超时")
        except TimeoutError as exc:
            raise LLMError(
                message="模型请求超时",
                code="LLM_TIMEOUT",
            ) from exc

    assert exc_info.value.code == "LLM_TIMEOUT"
    assert isinstance(exc_info.value.__cause__, TimeoutError)


def test_tool_error() -> None:
    """验证工具异常的默认属性。"""

    error = ToolError("工具操作失败")

    assert error.message == "工具操作失败"
    assert error.code == "TOOL_ERROR"
    assert str(error) == "工具操作失败"


def test_tool_error_custom_code() -> None:
    """验证工具异常支持自定义错误标识。"""

    error = ToolError(
        message="工具不存在",
        code="TOOL_NOT_FOUND",
    )

    assert error.message == "工具不存在"
    assert error.code == "TOOL_NOT_FOUND"


def test_tool_error_inheritance() -> None:
    """验证工具异常的继承关系与职责边界。"""

    error = ToolError("工具执行失败")

    assert isinstance(error, AppError)
    assert isinstance(error, Exception)
    assert not isinstance(error, ConfigurationError)
    assert not isinstance(error, LLMError)


def test_tool_error_can_be_caught() -> None:
    """验证公共异常基类能够捕获工具异常。"""

    with pytest.raises(AppError) as exc_info:
        raise ToolError(
            message="工具名称重复",
            code="TOOL_ALREADY_REGISTERED",
        )

    assert exc_info.value.code == "TOOL_ALREADY_REGISTERED"


def test_tool_error_chaining() -> None:
    """验证工具异常能够保留底层异常原因。"""

    with pytest.raises(ToolError) as exc_info:
        try:
            raise ValueError("模拟工具参数错误")
        except ValueError as exc:
            raise ToolError(
                message="工具参数不合法",
                code="INVALID_TOOL_ARGUMENTS",
            ) from exc

    assert exc_info.value.code == "INVALID_TOOL_ARGUMENTS"
    assert isinstance(exc_info.value.__cause__, ValueError)


def test_agent_error() -> None:
    """AE01：验证 AgentError 的默认属性。"""

    error = AgentError("Agent 执行失败")

    assert error.message == "Agent 执行失败"
    assert error.code == "AGENT_ERROR"
    assert str(error) == "Agent 执行失败"


def test_agent_error_custom_code() -> None:
    """AE02：验证 AgentError 支持具体错误标识。"""

    error = AgentError(
        message="Agent 输入不合法",
        code="INVALID_AGENT_CONTEXT",
    )

    assert error.code == "INVALID_AGENT_CONTEXT"
    assert error.message == "Agent 输入不合法"


def test_agent_error_inheritance() -> None:
    """AE03：验证 AgentError 的继承关系与职责边界。"""

    error = AgentError("Agent 状态不合法")

    assert isinstance(error, AppError)
    assert isinstance(error, Exception)

    assert not isinstance(error, ConfigurationError)
    assert not isinstance(error, LLMError)
    assert not isinstance(error, ToolError)


def test_agent_error_can_be_caught() -> None:
    """AE04：验证公共异常基类能够捕获 AgentError。"""

    with pytest.raises(AppError) as exc_info:
        raise AgentError(
            message="Agent 输入不合法",
            code="INVALID_AGENT_CONTEXT",
        )

    assert exc_info.value.code == "INVALID_AGENT_CONTEXT"
    assert exc_info.value.message == "Agent 输入不合法"


def test_agent_error_chaining() -> None:
    """AE05：验证 AgentError 能够保留原始异常对象。"""

    original_error = ValueError("模拟 Agent 状态错误")

    with pytest.raises(AgentError) as exc_info:
        try:
            raise original_error
        except ValueError as exc:
            raise AgentError(
                message="Agent 状态不合法",
                code="INVALID_AGENT_STATE",
            ) from exc

    assert exc_info.value.code == "INVALID_AGENT_STATE"
    assert exc_info.value.__cause__ is original_error


def _assert_document_exception(
    error_type: type[AppError], default_code: str, custom_code: str
) -> None:
    error = error_type("默认错误")
    assert isinstance(error, AppError)
    assert not isinstance(error, (ConfigurationError, LLMError, ToolError, AgentError))
    assert error.code == default_code
    assert error.message == str(error) == "默认错误"
    original = RuntimeError("离线替身异常")
    with pytest.raises(AppError) as exc_info:
        try:
            raise original
        except RuntimeError as exc:
            raise error_type("业务错误", code=custom_code) from exc
    assert type(exc_info.value) is error_type
    assert exc_info.value.code == custom_code
    assert exc_info.value.message == "业务错误"
    assert exc_info.value.__cause__ is original


def test_document_error_contract() -> None:
    """AX01：DocumentError 公共异常契约。"""
    _assert_document_exception(DocumentError, "DOCUMENT_ERROR", "DOCUMENT_EMPTY")


def test_storage_error_contract() -> None:
    """AX02：StorageError 公共异常契约。"""
    _assert_document_exception(StorageError, "STORAGE_ERROR", "STORAGE_WRITE_ERROR")


def test_repository_error_contract() -> None:
    """AX03：RepositoryError 公共异常契约。"""
    _assert_document_exception(RepositoryError, "REPOSITORY_ERROR", "MONGO_WRITE_ERROR")


def test_mineru_error_contract() -> None:
    """AX04：MinerUError 公共异常契约。"""
    _assert_document_exception(MinerUError, "MINERU_ERROR", "MINERU_POLL_TIMEOUT")
