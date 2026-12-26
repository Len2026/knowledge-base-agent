"""本地模型生命周期、单设备前向与有界的显存重试。"""

from __future__ import annotations

import gc
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from threading import RLock
from types import TracebackType
from typing import Any, Literal, Self, TypeVar

from knowledge_base_agent.config.settings import PROJECT_ROOT
from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.retrieval.config import (
    EMBEDDER,
    RERANKER,
    ModelSpec,
    RetrievalSettings,
    inspect_model,
    model_root,
)
from knowledge_base_agent.retrieval.token_budget import LocalTokenizer, TokenBudget, digest

_T = TypeVar("_T")
_LOAD_LOCK = RLock()


class TokenMismatch(RetrievalError):
    """保留既有错误码，只附加不含文本、路径或 token ID 的阶段标识。"""

    def __init__(self, stage: Literal["fingerprint", "vocabulary", "length", "width"]) -> None:
        super().__init__("模型分词校验失败", code="MODEL_TOKEN_MISMATCH")
        self.stage = stage


@dataclass(frozen=True, slots=True)
class _Engine:
    # FlagEmbedding 包装器析构时会把网络移回 CPU，须持有到 runtime.close()。
    owner: Any
    tokenizer: LocalTokenizer
    pad_id: int

    @property
    def model(self) -> Any:
        return self.owner.model


@contextmanager
def _offline() -> Iterator[None]:
    # HF 会在首次导入时读取环境。仅在加载期间设置，退出时恢复调用者的值。
    with _LOAD_LOCK:
        keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY")
        before = {k: os.environ.get(k) for k in keys}
        try:
            for k in keys:
                os.environ[k] = "1"
            yield
        finally:
            for k, value in before.items():
                if value is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = value


def select_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    try:
        import torch

        available = torch.cuda.is_available()
    except Exception:
        raise RetrievalError("无法检测模型设备", code="DEVICE_CHECK_FAILED") from None
    if requested == "cuda:0" and not available:
        raise RetrievalError("指定的 CUDA 不可用", code="CUDA_UNAVAILABLE")
    return "cuda:0" if available else "cpu"


def _release(device: str | None) -> None:
    if device == "cuda:0":
        import torch

        gc.collect()
        torch.cuda.empty_cache()


def _oom(exc: Exception) -> bool:
    return isinstance(exc, RuntimeError) and (
        type(exc).__name__ == "OutOfMemoryError" or "cuda out of memory" in str(exc).lower()
    )


def _create(spec: ModelSpec, folder: Path, device: str, tokenizer: LocalTokenizer) -> _Engine:
    """1.4.2 从已存在的绝对目录加载，不传仓库名，不执行远程代码。"""
    with _offline():
        from FlagEmbedding import BGEM3FlagModel, FlagReranker

        if not folder.is_dir() or any(
            (folder / name).exists()
            for name in ("adapter_config.json", "model.safetensors.index.json")
        ):
            raise RetrievalError("本地权重来源不明确", code="MODEL_WEIGHT_UNVERIFIED")
        options: dict[str, Any] = {
            "devices": [device],
            "use_fp16": device == "cuda:0",
            "trust_remote_code": False,
        }
        if spec == EMBEDDER:
            engine = BGEM3FlagModel(
                str(folder),
                normalize_embeddings=True,
                query_instruction_for_retrieval=None,
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
                **options,
            )
        else:
            engine = FlagReranker(str(folder), normalize=True, **options)
        if engine.target_devices != [device]:
            raise RetrievalError("实际设备不一致", code="MODEL_DEVICE_MISMATCH")
        network = engine.model
        if device == "cuda:0":
            network.half()
        else:
            network.float()
        network.to(device).eval()
        param = next(network.parameters())
        if str(param.device) != device or str(param.dtype) != (
            "torch.float16" if device == "cuda:0" else "torch.float32"
        ):
            raise RetrievalError("模型设备或精度不一致", code="MODEL_DEVICE_MISMATCH")
        pad_id = engine.tokenizer.pad_token_id
        if not tokenizer.matches_vocabulary(engine.tokenizer.get_vocab(), pad_id):
            raise TokenMismatch("vocabulary")
        return _Engine(engine, tokenizer, pad_id)


def _inputs(
    engine: _Engine, texts: list[str], query: str | None, lengths: list[int]
) -> dict[str, Any]:
    """按预算后端的实际 ID 右填充。有效位按位置生成，不能按 ID 排除正文中的 <pad>。"""
    import torch

    tokenizer = engine.tokenizer
    rows = [
        tokenizer.input_ids(t) if query is None else tokenizer.input_ids(query, pair=t)
        for t in texts
    ]
    sizes = [len(row) for row in rows]
    if not rows or sizes != lengths or min(sizes) < 1:
        raise TokenMismatch("length")
    width = max(sizes)
    if width > 512:
        raise TokenMismatch("width")
    ids = torch.tensor(
        [row + [engine.pad_id] * (width - len(row)) for row in rows], dtype=torch.long
    )
    mask = (torch.arange(width) < torch.tensor(sizes)[:, None]).long()
    if mask.sum(dim=1).tolist() != lengths or ids.shape != mask.shape:
        raise TokenMismatch("length")
    return {"input_ids": ids, "attention_mask": mask}


def _forward(
    engine: _Engine, device: str, texts: list[str], query: str | None, lengths: list[int]
) -> object:
    """直接调用 FlagEmbedding 的单批网络，避免其预演循环吞掉 RuntimeError。"""
    import torch

    with torch.inference_mode():
        batch = _inputs(engine, texts, query, lengths)
        inputs = {key: value.to(device) for key, value in batch.items()}
        if query is None:
            output = engine.model(
                inputs, return_dense=True, return_sparse=False, return_colbert_vecs=False
            )
            return output["dense_vecs"].float().cpu().tolist()
        logits = engine.model(**inputs, return_dict=True).logits.float()
        if tuple(logits.shape) != (len(texts), 1) or not torch.isfinite(logits).all().item():
            raise RetrievalError("重排原始分数异常", code="RERANK_OUTPUT_INVALID")
        # 与 FlagReranker.compute_score(normalize=True) 相同，只做一次 sigmoid。
        return logits[:, 0].sigmoid().cpu().tolist()


class BGERuntime:
    """由应用持有一个实例，两个适配器共享。每个角色最多驻留一份实例。"""

    def __init__(self, settings: RetrievalSettings, *, root: Path = PROJECT_ROOT) -> None:
        self.settings = settings
        self.root = root
        self._lock = RLock()
        self._closed = False
        self._device: str | None = None
        self._budget: TokenBudget | None = None
        self._engines: dict[ModelSpec, _Engine] = {}
        self._identities: dict[ModelSpec, dict[str, object]] = {}

    def _check_open(self) -> None:
        if self._closed:
            raise RetrievalError("模型运行时已关闭", code="MODEL_CLOSED")

    @property
    def device(self) -> str:
        with self._lock:
            self._check_open()
            if self._device is None:
                self._device = select_device(self.settings.device)
            return self._device

    @property
    def budget(self) -> TokenBudget:
        with self._lock:
            self._check_open()
            if self._budget is None:
                self._budget = TokenBudget.from_local(self.settings, project_root=self.root)
            return self._budget

    def load(self, spec: ModelSpec) -> dict[str, object]:
        """按角色懒加载，返回可记录的身份，不返回本地路径。"""
        with self._lock:
            self._check_open()
            if spec not in (EMBEDDER, RERANKER):
                raise RetrievalError("未支持的模型", code="MODEL_ID_MISMATCH")
            if spec in self._engines:
                return self._identities[spec].copy()
            cfg = self.settings
            path = cfg.bge_m3 if spec == EMBEDDER else cfg.bge_reranker
            if path is None:
                raise RetrievalError("缺少模型目录", code="MODEL_NOT_CONFIGURED")
            details = inspect_model(path, spec, self.root)
            tokenizer = self.budget.embed if spec == EMBEDDER else self.budget.rerank
            expected = digest(
                [
                    spec.model_id,
                    version("tokenizers"),
                    details["tokenizer_sha256"],
                    details["tokenizer_config_sha256"],
                ]
            )
            if not isinstance(tokenizer, LocalTokenizer) or tokenizer.fingerprint != expected:
                raise TokenMismatch("fingerprint")
            info = {**details, "model_id": spec.model_id, "tokenizer_fingerprint": expected}
            device = self.device
            try:
                engine = _create(spec, model_root(path, self.root), device, tokenizer)
            except RetrievalError:
                raise
            except Exception as exc:
                code = "MODEL_OOM" if device == "cuda:0" and _oom(exc) else "MODEL_LOAD_FAILED"
                raise RetrievalError("模型加载失败，请核对文件及设备容量", code=code) from None
            self._engines[spec] = engine
            self._identities[spec] = info
            return info.copy()

    def infer(
        self,
        spec: ModelSpec,
        texts: Sequence[str],
        query: str | None,
        validate: Callable[[object, int], list[_T]],
    ) -> list[_T]:
        """输入校验先于权重加载。每批失败时不返回部分结果。"""
        with self._lock:
            self._check_open()
            if isinstance(texts, (str, bytes)) or not texts:
                raise RetrievalError("需要非空文本批次", code="MODEL_INPUT_INVALID")
            items = list(texts)
            if any(not isinstance(t, str) or not t.strip() for t in items):
                raise RetrievalError("模型输入为空", code="MODEL_INPUT_INVALID")
            budget = self.budget
            if spec == EMBEDDER and query is None:
                if any(not budget.fits_passage(t) for t in items):
                    raise RetrievalError("编码输入超限", code="PASSAGE_TOO_LONG")
                lengths = [budget.embed.count(t, special=True) for t in items]
                size = self.settings.embed_batch
            elif spec == RERANKER and isinstance(query, str):
                query = budget.check_query(query)
                lengths = [budget.check_pair(query, t) for t in items]
                size = self.settings.rerank_batch
            else:
                raise RetrievalError("输入与模型角色不符", code="MODEL_INPUT_INVALID")
            self.load(spec)
            results: list[_T] = []
            start = 0
            while start < len(items):
                batch = items[start : start + size]
                try:
                    raw = _forward(
                        self._engines[spec],
                        self.device,
                        batch,
                        query,
                        lengths[start : start + size],
                    )
                except RetrievalError:
                    raise
                except Exception as exc:
                    if self.device != "cuda:0" or not _oom(exc):
                        raise RetrievalError(
                            "模型推理失败", code="MODEL_INFERENCE_FAILED"
                        ) from None
                    if len(batch) == 1:
                        raise RetrievalError(
                            "单条显存仍不足，可显式选 CPU 后重试", code="MODEL_OOM"
                        ) from None
                    size = len(batch) // 2
                else:
                    results.extend(validate(raw, len(batch)))
                    start += len(batch)
                    continue
                # 已退出 except，释放失败调用的异常栈后再清理缓存。
                _release(self.device)
            return results

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._engines.clear()
            self._identities.clear()
            self._budget = None
            _release(self._device)

    def __enter__(self) -> Self:
        self._check_open()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()
