"""5B.3 双分词器。只读本地 fast tokenizer 文件，不构造模型或访问网络。"""

import hashlib
import json
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.retrieval.config import (
    EMBEDDER,
    RERANKER,
    ModelSpec,
    RetrievalSettings,
    model_root,
)
from knowledge_base_agent.retrieval.models import ChunkSettings, HeadingSpan
from knowledge_base_agent.retrieval.protocol import OffsetTokenizer

if TYPE_CHECKING:
    from tokenizers import Tokenizer

VERSION = "chunk-v1"


def digest(value: object) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _invalid() -> RetrievalError:
    return RetrievalError("无法读取或使用本地分词器", code="TOKENIZER_INVALID")


@dataclass(frozen=True, slots=True)
class LocalTokenizer:
    _backend: "Tokenizer" = field(repr=False)
    fingerprint: str

    @classmethod
    def load(cls, path: Path | None, spec: ModelSpec, root: Path) -> "LocalTokenizer":
        if path is None:
            raise RetrievalError("请配置本地模型目录", code="MODEL_NOT_CONFIGURED")
        try:
            from tokenizers import Tokenizer

            folder = model_root(path, root)
            config = json.loads((folder / "config.json").read_bytes())
            if (
                config.get("architectures") != [spec.architecture]
                or config.get("model_type") != "xlm-roberta"
                or config.get("max_position_embeddings") != 8194
                or config.get("hidden_size") != 1024
                or config.get("vocab_size") != 250002
                or config.get("num_hidden_layers") != 24
            ):
                raise RetrievalError("分词器所在模型目录与角色不符", code="MODEL_ID_MISMATCH")
            raw = (folder / "tokenizer.json").read_bytes()
            settings = (folder / "tokenizer_config.json").read_bytes()
            if not isinstance(json.loads(settings), dict):
                raise _invalid()
            backend = Tokenizer.from_str(raw.decode("utf-8"))
            backend.no_truncation()
            backend.no_padding()
            if (
                backend.num_special_tokens_to_add(False) < 1
                or backend.num_special_tokens_to_add(True) < 1
            ):
                raise _invalid()
            fingerprint = digest(
                [
                    spec.model_id,
                    version("tokenizers"),
                    hashlib.sha256(raw).hexdigest(),
                    hashlib.sha256(settings).hexdigest(),
                ]
            )
            return cls(backend, fingerprint)
        except RetrievalError:
            raise
        except Exception:
            # Rust 分词器的 JSON 解析异常可能携带内容和本地路径。
            raise _invalid() from None

    def offsets(self, text: str) -> list[tuple[int, int]]:
        try:
            return self._backend.encode(text, add_special_tokens=False).offsets
        except Exception:
            raise _invalid() from None

    def count(self, text: str, *, special: bool = False, pair: str | None = None) -> int:
        try:
            return len(self._backend.encode(text, pair=pair, add_special_tokens=special))
        except Exception:
            raise _invalid() from None

    def input_ids(self, text: str, *, pair: str | None = None) -> list[int]:
        """与 count(special=True) 共用同一后端、正规化和特殊符号模板。"""
        try:
            return self._backend.encode(text, pair=pair, add_special_tokens=True).ids
        except Exception:
            raise _invalid() from None

    def matches_vocabulary(self, vocabulary: dict[str, int], pad_id: int) -> bool:
        """允许包装器的空白规则不同，但模型必须使用同一词表和填充 ID。"""
        return (
            type(pad_id) is int
            and self._backend.token_to_id("<pad>") == pad_id
            and self._backend.get_vocab() == vocabulary
        )

    def pair_overhead(self) -> int:
        return self._backend.num_special_tokens_to_add(True)


@dataclass(frozen=True, slots=True)
class TokenBudget:
    embed: OffsetTokenizer
    rerank: OffsetTokenizer
    settings: ChunkSettings = field(default_factory=ChunkSettings)

    @classmethod
    def from_local(cls, config: RetrievalSettings, *, project_root: Path) -> "TokenBudget":
        return cls(
            LocalTokenizer.load(config.bge_m3, EMBEDDER, project_root),
            LocalTokenizer.load(config.bge_reranker, RERANKER, project_root),
        )

    @property
    def fingerprint(self) -> str:
        return digest(
            [
                VERSION,
                self.settings.model_dump(mode="json"),
                self.embed.fingerprint,
                self.rerank.fingerprint,
            ]
        )

    def width(self, text: str) -> int:
        return max(self.embed.count(text), self.rerank.count(text))

    def fits_passage(self, text: str) -> bool:
        cfg = self.settings
        return (
            self.embed.count(text) <= cfg.passage
            and self.rerank.count(text)
            <= min(cfg.passage, cfg.model_input - cfg.query - self.rerank.pair_overhead())
            and self.embed.count(text, special=True) <= cfg.model_input
        )

    def fits_body(self, text: str) -> bool:
        return self.width(text) <= self.settings.maximum and self.fits_passage(text)

    def passage(self, source: str, headings: tuple[HeadingSpan, ...], body: str) -> str:
        """从最近标题向上取。标题、分隔符和正文拼接后整体复算。"""
        if not self.fits_body(body):
            raise RetrievalError("正文超出模型预算", code="CHUNK_BUDGET_EXCEEDED")
        prefix = ""
        for title in reversed(headings):
            if not self.settings.heading:
                break
            # 只取有限的标题候选，完整定位范围仍然保留。
            label = source[title.start_char : min(title.end_char, title.start_char + 512)].strip()
            candidate = label + "\n" + prefix
            if self.width(candidate) <= self.settings.heading and self.fits_passage(
                candidate + body
            ):
                prefix = candidate
                continue
            if not prefix:
                offsets = self.embed.offsets(label)
                cut = (
                    offsets[self.settings.heading - 1][1]
                    if len(offsets) >= self.settings.heading
                    else len(label)
                )
                while cut > 0:
                    candidate = label[:cut] + "\n"
                    if self.width(candidate) <= self.settings.heading and self.fits_passage(
                        candidate + body
                    ):
                        prefix = candidate
                        break
                    cut //= 2
            break
        return prefix + body

    def check_query(self, query: str) -> str:
        query = query.strip()
        if not query or "\x00" in query:
            raise RetrievalError("查询为空或包含 NUL", code="QUERY_INVALID")
        if (
            len(query) > 256
            or self.width(query) > self.settings.query
            or self.embed.count(query, special=True) > self.settings.model_input
        ):
            raise RetrievalError("请缩短查询", code="QUERY_TOO_LONG")
        return query

    def check_pair(self, query: str, passage: str) -> int:
        """5B.4 调用重排器前再使用真实文本对复算。"""
        query = self.check_query(query)
        size = self.rerank.count(query, pair=passage, special=True)
        if size > self.settings.model_input or not self.fits_passage(passage):
            raise RetrievalError("重排输入超限，禁止截断", code="PAIR_TOO_LONG")
        return size
