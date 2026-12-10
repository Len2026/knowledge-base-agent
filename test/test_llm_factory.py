"""LLM 模型工厂测试。"""

from unittest.mock import patch

import pytest

from knowledge_base_agent.config.settings import Settings
from knowledge_base_agent.core.exceptions import ConfigurationError
from knowledge_base_agent.llm.factory import create_chat_model


@pytest.fixture
def deepseek_settings() -> Settings:
    """构造 DeepSeek 测试配置。"""

    return Settings.model_validate(
        {
            "llm": {
                "provider": "deepseek",
                "temperature": 0.5,
                "timeout": 30,
                "max_retries": 1,
            },
            "deepseek": {
                "api_key": "fake-deepseek-key",
                "model": "deepseek-flash",
                "base_url": "https://api.deepseek.com",
            },
        }
    )


@pytest.fixture
def qwen_settings() -> Settings:
    """构造 Qwen 测试配置。"""

    return Settings.model_validate(
        {
            "llm": {
                "provider": "qwen",
            },
            "qwen": {
                "api_key": "fake-qwen-key",
                "model": "qwen-flash",
                "base_url": "https://example.com/compatible-mode/v1",
            },
        }
    )


def test_create_deepseek_model(
    deepseek_settings: Settings,
) -> None:
    """验证 DeepSeek 模型构造参数。"""

    with patch("knowledge_base_agent.llm.factory.ChatOpenAI") as mock_model:
        result = create_chat_model(deepseek_settings)

        mock_model.assert_called_once_with(
            model="deepseek-flash",
            api_key=deepseek_settings.deepseek.api_key,
            base_url="https://api.deepseek.com",
            temperature=0.5,
            timeout=30,
            max_retries=1,
            extra_body={
                "thinking": {
                    "type": "disabled",
                }
            },
        )

        assert result is mock_model.return_value


def test_create_qwen_model(
    qwen_settings: Settings,
) -> None:
    """验证 Qwen 模型构造参数。"""

    with patch("knowledge_base_agent.llm.factory.ChatOpenAI") as mock_model:
        result = create_chat_model(qwen_settings)

        mock_model.assert_called_once_with(
            model="qwen-flash",
            api_key=qwen_settings.qwen.api_key,
            base_url="https://example.com/compatible-mode/v1",
            temperature=0.3,
            timeout=60,
            max_retries=2,
        )

        assert result is mock_model.return_value

        assert "extra_body" not in mock_model.call_args.kwargs


@pytest.mark.parametrize("api_key", ["", "   "])
def test_missing_api_key(api_key: str) -> None:
    """验证当前提供商密钥不能为空。"""

    settings = Settings.model_validate(
        {
            "deepseek": {
                "api_key": api_key,
            },
        }
    )

    with pytest.raises(ConfigurationError) as exc_info:
        create_chat_model(settings)

    assert exc_info.value.code == "INVALID_LLM_CONFIG"


@pytest.mark.parametrize("model", ["", "   "])
def test_missing_model(model: str) -> None:
    """验证模型名称不能为空。"""

    settings = Settings.model_validate(
        {
            "deepseek": {
                "api_key": "fake-key",
                "model": model,
            },
        }
    )

    with pytest.raises(ConfigurationError) as exc_info:
        create_chat_model(settings)

    assert exc_info.value.code == "INVALID_LLM_CONFIG"


@pytest.mark.parametrize(
    "base_url",
    [
        "",
        "invalid-url",
        "ftp://example.com",
        "https://",
        "https://example.com:99999",
    ],
)
def test_invalid_base_url(base_url: str) -> None:
    """验证非法 Base URL。"""

    settings = Settings.model_validate(
        {
            "deepseek": {
                "api_key": "fake-key",
                "base_url": base_url,
            },
        }
    )

    with pytest.raises(ConfigurationError) as exc_info:
        create_chat_model(settings)

    assert exc_info.value.code == "INVALID_LLM_CONFIG"


def test_inactive_provider_can_be_empty(
    deepseek_settings: Settings,
) -> None:
    """验证未启用的 Qwen 提供商允许缺少配置。"""

    assert not deepseek_settings.qwen.api_key.get_secret_value()
    assert deepseek_settings.qwen.model == ""

    with patch("knowledge_base_agent.llm.factory.ChatOpenAI") as mock_model:
        result = create_chat_model(deepseek_settings)

        mock_model.assert_called_once()
        assert result is mock_model.return_value


def test_missing_qwen_api_key() -> None:
    """验证启用 Qwen 时必须提供 Qwen 密钥。"""

    settings = Settings.model_validate(
        {
            "llm": {
                "provider": "qwen",
            },
            "qwen": {
                "model": "qwen-flash",
                "base_url": "https://example.com/v1",
            },
        }
    )

    with pytest.raises(ConfigurationError) as exc_info:
        create_chat_model(settings)

    assert exc_info.value.code == "INVALID_LLM_CONFIG"


def test_invalid_config_does_not_create_model() -> None:
    """验证非法配置不会进入客户端创建流程。"""

    settings = Settings()

    with patch("knowledge_base_agent.llm.factory.ChatOpenAI") as mock_model:
        with pytest.raises(ConfigurationError):
            create_chat_model(settings)

        mock_model.assert_not_called()
