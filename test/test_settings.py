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
    "MONGODB_TIMEOUT_MS",
    "DOCUMENT_MAX_FILE_BYTES",
    "TAVILY_API_KEY",
    "MINERU_API_TOKEN",
    "MINERU_BASE_URL",
    "MINERU_MODEL_VERSION",
    "MINERU_LANGUAGE",
    "MINERU_CONNECT_TIMEOUT",
    "MINERU_READ_TIMEOUT",
    "MINERU_WRITE_TIMEOUT",
    "MINERU_POOL_TIMEOUT",
    "MINERU_POLL_INTERVAL",
    "MINERU_POLL_TIMEOUT",
    "MINERU_MAX_RETRIES",
    "MINERU_MAX_ZIP_BYTES",
    "MINERU_MAX_EXTRACTED_BYTES",
    "MINERU_MAX_ZIP_ENTRIES",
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

    monkeypatch.setenv("APP_NAME", "second-agent")

    second = get_settings()

    assert first is second
    assert second.app.name == "first-agent"

    get_settings.cache_clear()

    third = get_settings()

    assert third is not first
    assert third.app.name == "second-agent"


def test_document_import_default_settings(tmp_path: Path) -> None:
    """AC01：文档限制、MongoDB 超时及 MinerU 默认参数。"""
    settings = load_settings(tmp_path / ".env")
    assert settings.document.max_file_bytes == 52_428_800
    assert settings.mongo.timeout_ms == 10000
    mineru = settings.mineru
    assert mineru.base_url == "https://mineru.net/api/v4"
    assert mineru.model_version == "vlm"
    assert mineru.language == "ch"
    assert (mineru.connect_timeout, mineru.read_timeout, mineru.write_timeout) == (10, 60, 60)
    assert mineru.pool_timeout == 10
    assert (mineru.poll_interval, mineru.poll_timeout, mineru.max_retries) == (3, 600, 2)
    assert mineru.max_zip_bytes == 209_715_200
    assert mineru.max_extracted_bytes == 536_870_912
    assert mineru.max_zip_entries == 5000


def test_document_import_environment_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC02：全部新增字段映射，环境变量覆盖文件。"""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DOCUMENT_MAX_FILE_BYTES=1024\nMONGODB_TIMEOUT_MS=3000\n"
        "MINERU_BASE_URL=https://example.invalid/api/v4\n"
        "MINERU_MODEL_VERSION=pipeline\nMINERU_LANGUAGE=en\n"
        "MINERU_CONNECT_TIMEOUT=5\nMINERU_READ_TIMEOUT=20\n"
        "MINERU_WRITE_TIMEOUT=21\nMINERU_POOL_TIMEOUT=6\n"
        "MINERU_POLL_INTERVAL=2\nMINERU_POLL_TIMEOUT=30\nMINERU_MAX_RETRIES=0\n"
        "MINERU_MAX_ZIP_BYTES=2048\nMINERU_MAX_EXTRACTED_BYTES=4096\n"
        "MINERU_MAX_ZIP_ENTRIES=10\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DOCUMENT_MAX_FILE_BYTES", "512")
    settings = load_settings(env_file)
    assert settings.document.max_file_bytes == 512
    assert settings.mongo.timeout_ms == 3000
    mineru = settings.mineru
    assert mineru.base_url == "https://example.invalid/api/v4"
    assert (mineru.model_version, mineru.language) == ("pipeline", "en")
    assert (mineru.connect_timeout, mineru.read_timeout, mineru.write_timeout) == (5, 20, 21)
    assert mineru.pool_timeout == 6
    assert (mineru.poll_interval, mineru.poll_timeout, mineru.max_retries) == (2, 30, 0)
    assert (mineru.max_zip_bytes, mineru.max_extracted_bytes, mineru.max_zip_entries) == (
        2048,
        4096,
        10,
    )


def test_document_import_secret_protection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AC03：MinerU Token 与 Mongo URI 不出现在常规模型输出。"""
    token = "fake-mineru-token-AC03"
    uri = "mongodb://fake:secret@localhost:27017"
    monkeypatch.setenv("MINERU_API_TOKEN", token)
    monkeypatch.setenv("MONGODB_URI", uri)
    settings = load_settings(tmp_path / ".env")
    assert settings.mineru.api_token.get_secret_value() == token
    assert settings.mongo.uri.get_secret_value() == uri
    for secret in (token, uri):
        assert secret not in repr(settings)
        assert secret not in settings.model_dump_json()
    monkeypatch.setenv("MINERU_POLL_INTERVAL", "1000")
    with pytest.raises(ConfigurationError) as exc_info:
        load_settings(tmp_path / ".env")
    assert token not in str(exc_info.value)
    assert uri not in str(exc_info.value)


def test_document_import_invalid_numeric_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC04：所有正值限制及非负重试次数。"""
    positive_keys = (
        "DOCUMENT_MAX_FILE_BYTES",
        "MONGODB_TIMEOUT_MS",
        "MINERU_CONNECT_TIMEOUT",
        "MINERU_READ_TIMEOUT",
        "MINERU_WRITE_TIMEOUT",
        "MINERU_POOL_TIMEOUT",
        "MINERU_POLL_INTERVAL",
        "MINERU_POLL_TIMEOUT",
        "MINERU_MAX_ZIP_BYTES",
        "MINERU_MAX_EXTRACTED_BYTES",
        "MINERU_MAX_ZIP_ENTRIES",
    )
    for key in positive_keys:
        with monkeypatch.context() as patch:
            patch.setenv(key, "0")
            with pytest.raises(ConfigurationError):
                load_settings(tmp_path / ".env")
    monkeypatch.setenv("MINERU_MAX_RETRIES", "-1")
    with pytest.raises(ConfigurationError):
        load_settings(tmp_path / ".env")


def test_mineru_poll_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AC05：轮询间隔不得大于总时限，允许边界相等。"""
    monkeypatch.setenv("MINERU_POLL_INTERVAL", "5")
    monkeypatch.setenv("MINERU_POLL_TIMEOUT", "4")
    with pytest.raises(ConfigurationError):
        load_settings(tmp_path / ".env")
    monkeypatch.setenv("MINERU_POLL_TIMEOUT", "5")
    assert load_settings(tmp_path / ".env").mineru.poll_timeout == 5


def test_document_import_credentials_are_optional_at_load(tmp_path: Path) -> None:
    """AC06：配置加载不能要求远程凭据或连接外部服务。"""
    settings = load_settings(tmp_path / ".env")
    assert settings.mineru.api_token.get_secret_value() == ""
    assert settings.mongo.uri.get_secret_value() == ""
    assert settings.deepseek.api_key.get_secret_value() == ""
    assert settings.qwen.api_key.get_secret_value() == ""
    assert settings.milvus.uri == ""
    assert settings.llm.provider == "deepseek"
    assert settings.deepseek.model == "deepseek-flash"
    assert settings.qwen.model == ""
