"""公共异常模块测试。"""

import pytest

from knowledge_base_agent.core.exceptions import (
    AppError,
    ConfigurationError,
    LLMError,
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
