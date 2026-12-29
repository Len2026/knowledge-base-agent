"""应用配置模型与统一配置加载。"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, model_validator

from knowledge_base_agent.core.exceptions import ConfigurationError
from knowledge_base_agent.retrieval.config import RetrievalSettings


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


class TavilySettings(BaseConfig):
    """密钥只在显式装配网页搜索时使用。"""

    api_key: SecretStr = Field(default=SecretStr(""), repr=False, exclude=True)


class MongoSettings(BaseConfig):
    """MongoDB 业务数据库配置。"""

    uri: SecretStr = SecretStr("")
    database: str = "knowledge_base_agent"
    timeout_ms: int = Field(default=10000, gt=0)


class MilvusSettings(BaseConfig):
    """Milvus 向量数据库配置。"""

    uri: str = ""
    token: SecretStr = SecretStr("")
    collection: str = "knowledge_chunks"


class DocumentSettings(BaseConfig):
    """文档导入限制。"""

    max_file_bytes: int = Field(default=52_428_800, gt=0)


class MinerUSettings(BaseConfig):
    """MinerU 精准解析配置；凭据由实际 PDF 调用边界校验。"""

    api_token: SecretStr = SecretStr("")
    base_url: str = "https://mineru.net/api/v4"
    model_version: str = "vlm"
    language: str = "ch"
    connect_timeout: int = Field(default=10, gt=0)
    read_timeout: int = Field(default=60, gt=0)
    write_timeout: int = Field(default=60, gt=0)
    pool_timeout: int = Field(default=10, gt=0)
    poll_interval: int = Field(default=3, gt=0)
    poll_timeout: int = Field(default=600, gt=0)
    max_retries: int = Field(default=2, ge=0)
    max_zip_bytes: int = Field(default=209_715_200, gt=0)
    max_extracted_bytes: int = Field(default=536_870_912, gt=0)
    max_zip_entries: int = Field(default=5000, gt=0)

    @model_validator(mode="after")
    def validate_poll_budget(self) -> Self:
        """确保至少容纳一个轮询间隔。"""
        if self.poll_interval > self.poll_timeout:
            raise ValueError("轮询间隔不能大于轮询总时限")
        return self


class Settings(BaseConfig):
    """应用全局配置。"""

    app: AppSettings = Field(default_factory=AppSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    deepseek: DeepSeekSettings = Field(default_factory=DeepSeekSettings)
    qwen: QwenSettings = Field(default_factory=QwenSettings)
    tavily: TavilySettings = Field(default_factory=TavilySettings)
    mongo: MongoSettings = Field(default_factory=MongoSettings)
    milvus: MilvusSettings = Field(default_factory=MilvusSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    document: DocumentSettings = Field(default_factory=DocumentSettings)
    mineru: MinerUSettings = Field(default_factory=MinerUSettings)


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
                "tavily": {"api_key": values.get("TAVILY_API_KEY", "")},
                "mongo": {
                    "uri": values.get("MONGODB_URI", ""),
                    "database": values.get(
                        "MONGODB_DATABASE",
                        "knowledge_base_agent",
                    ),
                    "timeout_ms": values.get("MONGODB_TIMEOUT_MS", "10000"),
                },
                "milvus": {
                    "uri": values.get("MILVUS_URI", ""),
                    "token": values.get("MILVUS_TOKEN", ""),
                    "collection": values.get(
                        "MILVUS_COLLECTION",
                        "knowledge_chunks",
                    ),
                },
                "retrieval": {
                    "bge_m3": values.get("BGE_M3"),
                    "bge_reranker": values.get("BGE_RERANKER"),
                    "collection_prefix": values.get("RETRIEVAL_COLLECTION_PREFIX", "kba_5b_v1"),
                    "device": values.get("RETRIEVAL_DEVICE", "auto"),
                    "embed_batch": values.get("RETRIEVAL_EMBED_BATCH", "8"),
                    "rerank_batch": values.get("RETRIEVAL_RERANK_BATCH", "4"),
                    "recall_k": values.get("RETRIEVAL_RECALL_K", "20"),
                    "top_k": values.get("RETRIEVAL_TOP_K", "5"),
                    "min_score": values.get("RETRIEVAL_MIN_SCORE"),
                },
                "document": {
                    "max_file_bytes": values.get("DOCUMENT_MAX_FILE_BYTES", "52428800"),
                },
                "mineru": {
                    "api_token": values.get("MINERU_API_TOKEN", ""),
                    "base_url": values.get("MINERU_BASE_URL", "https://mineru.net/api/v4"),
                    "model_version": values.get("MINERU_MODEL_VERSION", "vlm"),
                    "language": values.get("MINERU_LANGUAGE", "ch"),
                    "connect_timeout": values.get("MINERU_CONNECT_TIMEOUT", "10"),
                    "read_timeout": values.get("MINERU_READ_TIMEOUT", "60"),
                    "write_timeout": values.get("MINERU_WRITE_TIMEOUT", "60"),
                    "pool_timeout": values.get("MINERU_POOL_TIMEOUT", "10"),
                    "poll_interval": values.get("MINERU_POLL_INTERVAL", "3"),
                    "poll_timeout": values.get("MINERU_POLL_TIMEOUT", "600"),
                    "max_retries": values.get("MINERU_MAX_RETRIES", "2"),
                    "max_zip_bytes": values.get("MINERU_MAX_ZIP_BYTES", "209715200"),
                    "max_extracted_bytes": values.get("MINERU_MAX_EXTRACTED_BYTES", "536870912"),
                    "max_zip_entries": values.get("MINERU_MAX_ZIP_ENTRIES", "5000"),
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
