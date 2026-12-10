"""根据应用配置创建大语言模型客户端。"""

import logging
from urllib.parse import urlparse

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from knowledge_base_agent.config.settings import (
    DeepSeekSettings,
    QwenSettings,
    Settings,
)
from knowledge_base_agent.core.exceptions import ConfigurationError

logger = logging.getLogger(__name__)


def _validate_model_config(
    provider: str,
    api_key: SecretStr,
    model: str,
    base_url: str,
) -> None:
    """校验当前模型提供商的必要配置。"""

    if not api_key.get_secret_value().strip():
        raise ConfigurationError(
            message=f"{provider} API Key 未配置",
            code="INVALID_LLM_CONFIG",
        )

    if not model.strip():
        raise ConfigurationError(
            message=f"{provider} 模型名称未配置",
            code="INVALID_LLM_CONFIG",
        )

    try:
        parsed_url = urlparse(base_url)
        valid_url = parsed_url.scheme in {"http", "https"} and bool(parsed_url.hostname)

        # 访问 port 属性，以检查端口是否合法。
        _ = parsed_url.port

    except ValueError as exc:
        raise ConfigurationError(
            message=f"{provider} Base URL 不合法",
            code="INVALID_LLM_CONFIG",
        ) from exc

    if not valid_url:
        raise ConfigurationError(
            message=f"{provider} Base URL 不合法",
            code="INVALID_LLM_CONFIG",
        )


def create_chat_model(settings: Settings) -> ChatOpenAI:
    """根据当前提供商配置创建 ChatOpenAI 客户端。"""

    provider = settings.llm.provider
    config: DeepSeekSettings | QwenSettings

    if provider == "deepseek":
        config = settings.deepseek
    elif provider == "qwen":
        config = settings.qwen
    else:
        raise ConfigurationError(
            message="不支持的模型提供商",
            code="INVALID_LLM_CONFIG",
        )

    _validate_model_config(
        provider=provider,
        api_key=config.api_key,
        model=config.model,
        base_url=config.base_url,
    )

    if provider == "deepseek":
        chat_model = ChatOpenAI(
            model=config.model,
            api_key=config.api_key,
            base_url=config.base_url,
            temperature=settings.llm.temperature,
            timeout=settings.llm.timeout,
            max_retries=settings.llm.max_retries,
            extra_body={
                "thinking": {
                    "type": "disabled",
                }
            },
        )
    else:
        chat_model = ChatOpenAI(
            model=config.model,
            api_key=config.api_key,
            base_url=config.base_url,
            temperature=settings.llm.temperature,
            timeout=settings.llm.timeout,
            max_retries=settings.llm.max_retries,
        )

    logger.info(
        "Model initialized: provider=%s, model=%s",
        provider,
        config.model,
    )

    return chat_model
