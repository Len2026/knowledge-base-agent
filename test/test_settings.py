"""全局配置模块测试。"""

from collections.abc import Iterator
from pathlib import Path

import pytest

from knowledge_base_agent.config.settings import (
    get_settings,
    load_settings,
)
from knowledge_base_agent.core.exceptions import ConfigurationError

CONFIG_KEYS = (
    "APP_NAME",
    "APP_ENV",
    "DEFAULT_USER_ID",
    "LOG_LEVEL",
    "API_HOST",
    "API_PORT",
    "DATA_DIR",
    "LLM_PROVIDER",
    "LLM_TEMPERATURE",
    "LLM_TIMEOUT",
    "LLM_MAX_RETRIES",
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_MODEL",
    "DEEPSEEK_BASE_URL",
    "DASHSCOPE_API_KEY",
    "QWEN_MODEL",
    "DASHSCOPE_BASE_URL",
    "MONGODB_URI",
    "MONGODB_DATABASE",
    "MILVUS_URI",
    "MILVUS_TOKEN",
    "MILVUS_COLLECTION",
)


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """隔离真实环境变量与配置缓存。"""

    for key in CONFIG_KEYS:
        monkeypatch.delenv(key, raising=False)

    get_settings.cache_clear()

    yield

    get_settings.cache_clear()


def test_default_settings(tmp_path: Path) -> None:
    """验证默认配置。"""

    settings = load_settings(tmp_path / ".env")

    assert settings.app.name == "knowledge-base-agent"
    assert settings.app.default_user_id == "default_user"
    assert settings.app.api_port == 8000
    assert settings.llm.provider == "deepseek"
    assert settings.deepseek.model == "deepseek-flash"
    assert settings.milvus.collection == "knowledge_chunks"


def test_load_env_file(tmp_path: Path) -> None:
    """验证读取配置文件与类型转换。"""

    env_file = tmp_path / ".env"

    env_file.write_text(
        "APP_NAME=test-agent\nAPI_PORT=9000\nLLM_TEMPERATURE=0.5\nLLM_TIMEOUT=30\n",
        encoding="utf-8",
    )

    settings = load_settings(env_file)

    assert settings.app.name == "test-agent"
    assert settings.app.api_port == 9000
    assert settings.llm.temperature == 0.5
    assert settings.llm.timeout == 30


def test_environment_priority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证系统环境变量优先级高于配置文件。"""

    env_file = tmp_path / ".env"
    env_file.write_text("API_PORT=8000\n", encoding="utf-8")

    monkeypatch.setenv("API_PORT", "9000")

    settings = load_settings(env_file)

    assert settings.app.api_port == 9000


def test_invalid_port(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证非法端口会触发配置异常。"""

    monkeypatch.setenv("API_PORT", "70000")

    with pytest.raises(ConfigurationError):
        load_settings(tmp_path / ".env")


def test_invalid_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证不支持的模型提供商。"""

    monkeypatch.setenv("LLM_PROVIDER", "unknown")

    with pytest.raises(ConfigurationError):
        load_settings(tmp_path / ".env")


def test_secret_protection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证敏感信息不会直接显示。"""

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-secret-key")

    settings = load_settings(tmp_path / ".env")

    assert settings.deepseek.api_key.get_secret_value() == "test-secret-key"
    assert "test-secret-key" not in repr(settings)
    assert "test-secret-key" not in settings.model_dump_json()


def test_provider_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证两套提供商配置可以独立保存。"""

    env_file = tmp_path / ".env"

    env_file.write_text(
        "LLM_PROVIDER=deepseek\n"
        "DEEPSEEK_API_KEY=test-deepseek-key\n"
        "DEEPSEEK_MODEL=deepseek-flash\n"
        "DASHSCOPE_API_KEY=test-qwen-key\n"
        "QWEN_MODEL=test-qwen-model\n",
        encoding="utf-8",
    )

    first = load_settings(env_file)

    monkeypatch.setenv("LLM_PROVIDER", "qwen")

    second = load_settings(env_file)

    assert first.llm.provider == "deepseek"
    assert second.llm.provider == "qwen"
    assert first.deepseek == second.deepseek
    assert first.qwen == second.qwen


def test_settings_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证缓存复用以及清理缓存。"""

    monkeypatch.setattr(
        "knowledge_base_agent.config.settings.PROJECT_ROOT",
        tmp_path,
    )

    monkeypatch.setenv("APP_NAME", "first-agent")

    first = get_settings()
    second = get_settings()

    assert first is second

    monkeypatch.setenv("APP_NAME", "second-agent")

    assert get_settings().app.name == "first-agent"

    get_settings.cache_clear()

    third = get_settings()

    assert third is not first
    assert third.app.name == "second-agent"
