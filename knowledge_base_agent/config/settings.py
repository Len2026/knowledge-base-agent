"""应用配置模型与统一配置加载。"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from knowledge_base_agent.core.exceptions import ConfigurationError


class BaseConfig(BaseModel):
    """公共配置模型。"""

    model_config = ConfigDict(
        frozen=True,
        hide_input_in_errors=True,
    )


class AppSettings(BaseConfig):
    """应用基础配置。"""

    name: str = "knowledge-base-agent"
    env: Literal["development", "production", "test"] = "development"
    default_user_id: str = "default_user"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    data_dir: Path = Path("./data")


class LLMSettings(BaseConfig):
    """llm 通用配置。"""

    provider: Literal["deepseek", "qwen"] = "deepseek"
    temperature: float = Field(default=0.3, ge=0, le=2)
    timeout: int = Field(default=60, gt=0)
    max_retries: int = Field(default=2, ge=0)


class DeepSeekSettings(BaseConfig):
    """DeepSeek 专属配置。"""

    api_key: SecretStr = SecretStr("")
    model: str = "deepseek-flash"
    base_url: str = "https://api.deepseek.com"


class QwenSettings(BaseConfig):
    """Qwen 专属配置。"""

    api_key: SecretStr = SecretStr("")
    model: str = ""
    base_url: str = ""


class MongoSettings(BaseConfig):
    """MongoDB 业务数据库配置。"""

    uri: SecretStr = SecretStr("")
    database: str = "knowledge_base_agent"


class MilvusSettings(BaseConfig):
    """Milvus 向量数据库配置。"""

    uri: str = ""
    token: SecretStr = SecretStr("")
    collection: str = "knowledge_chunks"


class Settings(BaseConfig):
    """应用全局配置。"""

    app: AppSettings = Field(default_factory=AppSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    deepseek: DeepSeekSettings = Field(default_factory=DeepSeekSettings)
    qwen: QwenSettings = Field(default_factory=QwenSettings)
    mongo: MongoSettings = Field(default_factory=MongoSettings)
    milvus: MilvusSettings = Field(default_factory=MilvusSettings)


# 定位项目根目录，不依赖终端当前所在的目录。
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_settings(env_file: Path | None = None) -> Settings:
    """从环境变量与配置文件加载全局配置。"""

    if env_file is None:
        env_file = PROJECT_ROOT / ".env"

    # dotenv_values() 读取文件，但不修改系统环境变量。
    file_values = {
        key: value for key, value in dotenv_values(env_file).items() if value is not None
    }

    # 系统环境变量覆盖 .env 中的同名配置。
    values = {**file_values, **os.environ}

    try:
        settings = Settings.model_validate(
            {
                "app": {
                    "name": values.get("APP_NAME", "knowledge-base-agent"),
                    "env": values.get("APP_ENV", "development"),
                    "default_user_id": values.get("DEFAULT_USER_ID", "default_user"),
                    "log_level": values.get("LOG_LEVEL", "INFO"),
                    "api_host": values.get("API_HOST", "127.0.0.1"),
                    "api_port": values.get("API_PORT", "8000"),
                    "data_dir": values.get("DATA_DIR", "./data"),
                },
                "llm": {
                    "provider": values.get("LLM_PROVIDER", "deepseek"),
                    "temperature": values.get("LLM_TEMPERATURE", "0.3"),
                    "timeout": values.get("LLM_TIMEOUT", "60"),
                    "max_retries": values.get("LLM_MAX_RETRIES", "2"),
                },
                "deepseek": {
                    "api_key": values.get("DEEPSEEK_API_KEY", ""),
                    "model": values.get("DEEPSEEK_MODEL", "deepseek-flash"),
                    "base_url": values.get(
                        "DEEPSEEK_BASE_URL",
                        "https://api.deepseek.com",
                    ),
                },
                "qwen": {
                    "api_key": values.get("DASHSCOPE_API_KEY", ""),
                    "model": values.get("QWEN_MODEL", ""),
                    "base_url": values.get("DASHSCOPE_BASE_URL", ""),
                },
                "mongo": {
                    "uri": values.get("MONGODB_URI", ""),
                    "database": values.get(
                        "MONGODB_DATABASE",
                        "knowledge_base_agent",
                    ),
                },
                "milvus": {
                    "uri": values.get("MILVUS_URI", ""),
                    "token": values.get("MILVUS_TOKEN", ""),
                    "collection": values.get(
                        "MILVUS_COLLECTION",
                        "knowledge_chunks",
                    ),
                },
            }
        )
    except ValidationError as exc:
        raise ConfigurationError(f"应用配置校验失败：{exc}") from exc

    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """获取缓存的全局配置对象。"""

    return load_settings()
