"""5B 检索配置与本地模型文件检查。不会反序列化模型权重。"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from knowledge_base_agent.core.exceptions import RetrievalError


class RetrievalSettings(BaseModel):
    """允许只使用 5A 或仅运行 Milvus 探针的环境不配置模型。"""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True, extra="forbid")

    bge_m3: Path | None = Field(default=None, repr=False)
    bge_reranker: Path | None = Field(default=None, repr=False)
    collection_prefix: str = Field(default="kba_5b_v1", pattern=r"^[A-Za-z][A-Za-z0-9_]{0,47}$")
    device: Literal["auto", "cpu", "cuda:0"] = "auto"
    embed_batch: int = Field(default=8, gt=0)
    rerank_batch: int = Field(default=4, gt=0)
    recall_k: int = Field(default=20, ge=5, le=100)
    top_k: int = Field(default=5, ge=1, le=5)
    min_score: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)

    @field_validator("bge_m3", "bge_reranker", "min_score", mode="before")
    @classmethod
    def blank_as_none(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip() or None
        return value


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model_id: str
    architecture: str
    weight: str
    sha256: str


# Hugging Face BAAI 发布的原始文件 SHA-256（不是 Xet hash）。
# https://huggingface.co/api/models/BAAI/bge-m3?blobs=true
# https://huggingface.co/BAAI/bge-reranker-v2-m3/blob/main/model.safetensors
EMBEDDER = ModelSpec(
    "BAAI/bge-m3",
    "XLMRobertaModel",
    "pytorch_model.bin",
    "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38",
)
RERANKER = ModelSpec(
    "BAAI/bge-reranker-v2-m3",
    "XLMRobertaForSequenceClassification",
    "model.safetensors",
    "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286",
)


def model_root(path: Path, project_root: Path) -> Path:
    """相对路径按项目根目录解析。拒绝 Windows 盘相对、ADS 和错误转义。"""
    raw = str(path)
    win = PureWindowsPath(raw)
    if (
        any(ord(c) < 32 for c in raw)
        or (win.drive and not win.root)
        or (win.root and not win.drive and not path.is_absolute())
        or ":" in raw[len(win.drive) :]
        or (win.is_absolute() and not path.is_absolute())
    ):
        raise RetrievalError("模型路径不合法", code="MODEL_PATH_INVALID")
    return (project_root / path).resolve()


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json_file(path: Path) -> dict[str, object]:
    if not path.is_file() or not 0 < path.stat().st_size <= 32 * 1024 * 1024:
        raise RetrievalError("配置或分词器缺失或异常", code="MODEL_FILES_INVALID")
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict) or not data:
        raise RetrievalError("配置或分词器格式不正确", code="MODEL_FILES_INVALID")
    return data


def inspect_model(path: Path | None, spec: ModelSpec, project_root: Path) -> dict[str, object]:
    """核对结构和实际权重，允许模型存放在自定义名称的目录中。"""
    if path is None:
        raise RetrievalError("未配置本地模型目录", code="MODEL_NOT_CONFIGURED")
    try:
        folder = model_root(path, project_root)
        if not folder.is_dir():
            raise RetrievalError("本地模型目录不存在", code="MODEL_MISSING")
        config = folder / "config.json"
        meta = _json_file(config)
        # v2-m3 的 _name_or_path 可能是基座 BAAI/bge-m3，不能据此判断。
        if (
            meta.get("architectures") != [spec.architecture]
            or meta.get("model_type") != "xlm-roberta"
            or meta.get("hidden_size") != 1024
            or meta.get("max_position_embeddings") != 8194
            or meta.get("vocab_size") != 250002
            or meta.get("num_hidden_layers") != 24
        ):
            raise RetrievalError("模型结构与所需型号不符", code="MODEL_ID_MISMATCH")
        tokenizer = folder / "tokenizer.json"
        tokenizer_config = folder / "tokenizer_config.json"
        if not isinstance(_json_file(tokenizer).get("model"), dict):
            raise RetrievalError("缺少 fast tokenizer", code="MODEL_FILES_INVALID")
        _json_file(tokenizer_config)
        weight = folder / spec.weight
        # 避免自动加载器优先选择目录中另一份未经核对的 safetensors。
        if spec.weight == "pytorch_model.bin" and (folder / "model.safetensors").exists():
            raise RetrievalError("检测到未核验的优先权重", code="MODEL_WEIGHT_UNVERIFIED")
        if not weight.is_file():
            raise RetrievalError("所需权重文件不存在", code="MODEL_WEIGHT_MISSING")
        digest = _digest(weight)
        if digest != spec.sha256:
            raise RetrievalError("权重不匹配或下载不完整", code="MODEL_WEIGHT_UNVERIFIED")
        return {
            "weight": spec.weight,
            "weight_sha256": digest,
            "config_sha256": _digest(config),
            "tokenizer_sha256": _digest(tokenizer),
            "tokenizer_config_sha256": _digest(tokenizer_config),
        }
    except (OSError, RuntimeError, ValueError, RecursionError):
        raise RetrievalError("模型文件不可读或格式异常", code="MODEL_FILES_INVALID") from None
