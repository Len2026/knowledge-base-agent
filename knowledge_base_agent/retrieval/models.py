"""5B 只读源契约。可序列化的构建清单与仅在内存中使用的正文分离。"""

import hashlib
import json
from dataclasses import dataclass, field
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from knowledge_base_agent.documents.models import (
    SHA256,
    ContentFormat,
    DocumentType,
    NonNegativeInt,
    ParserType,
    PositiveInt,
    RelativePath,
    UUID4String,
    VersionOne,
    attempt_key,
)


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class SourceEntry(_FrozenModel):
    """一个受当前用户和执行身份约束的 5A 文档引用。"""

    user_key: SHA256
    document_id: UUID4String
    attempt_id: UUID4String
    attempt_count: PositiveInt
    file_sha256: SHA256
    content_sha256: SHA256
    manifest_path: RelativePath
    manifest_sha256: SHA256

    @model_validator(mode="after")
    def _check_path(self) -> Self:
        prefix = attempt_key(self.document_id, self.attempt_count)
        if self.manifest_path != f"{prefix}/manifest.json":
            raise ValueError("清单路径与文档执行身份不匹配")
        return self


class CorpusSnapshot(_FrozenModel):
    """按 document_id 排序。指纹按数据重算，不采信外部传入的摘要。"""

    schema_version: VersionOne = 1
    user_key: SHA256
    entries: tuple[SourceEntry, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_entries(self) -> Self:
        last = ""
        for item in self.entries:
            if item.user_key != self.user_key or item.document_id <= last:
                raise ValueError("文档用户不匹配、重复或排序错误")
            last = item.document_id
        return self

    @property
    def fingerprint(self) -> str:
        canonical = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SourceDocument:
    """单次回读的正文。按 Python Unicode 字符下标切片，保留所有空白。"""

    entry: SourceEntry
    file_name: str = field(repr=False)
    file_type: DocumentType
    parser: ParserType
    content_format: ContentFormat
    page_count: int | None
    text: str = field(repr=False)
    validation_ms: float = field(compare=False, repr=False)


class ChunkSettings(_FrozenModel):
    """V1 上限固定。允许显式收紧参数，变化会影响配置指纹。"""

    target: PositiveInt = Field(default=320, le=384)
    minimum: PositiveInt = Field(default=80, le=384)
    maximum: PositiveInt = Field(default=384, le=384)
    overlap: NonNegativeInt = Field(default=48, le=48)
    heading: NonNegativeInt = Field(default=32, le=32)
    passage: PositiveInt = Field(default=416, le=416)
    query: PositiveInt = Field(default=80, le=80)
    model_input: PositiveInt = Field(default=512, le=512)

    @model_validator(mode="after")
    def _limits(self) -> Self:
        if not self.minimum <= self.target <= self.maximum <= self.passage <= self.model_input:
            raise ValueError("正文、片段及模型预算不一致")
        if self.overlap >= self.target or self.query >= self.model_input:
            raise ValueError("重叠或查询预算过大")
        return self


class TextSpan(_FrozenModel):
    """规范正文的 Unicode 字符区间，左闭右开。"""

    start_char: NonNegativeInt
    end_char: PositiveInt

    @model_validator(mode="after")
    def _range(self) -> Self:
        if self.start_char >= self.end_char:
            raise ValueError("原文区间必须非空")
        return self


class HeadingSpan(TextSpan):
    level: PositiveInt = Field(le=6)


class ChunkMetadata(TextSpan):
    """可写入后续本地构建清单的定位元数据，不包含正文、标题文字和模型输入。"""

    chunk_id: SHA256
    chunk_no: NonNegativeInt
    document_id: UUID4String
    attempt_count: PositiveInt
    content_sha256: SHA256
    chunk_sha256: SHA256
    passage_sha256: SHA256
    settings_fingerprint: SHA256
    start_line: PositiveInt
    end_line: PositiveInt
    headings: tuple[HeadingSpan, ...]
    body_tokens: NonNegativeInt
    rerank_body_tokens: NonNegativeInt
    passage_tokens: NonNegativeInt
    rerank_tokens: NonNegativeInt
    input_tokens: PositiveInt

    @model_validator(mode="after")
    def _location(self) -> Self:
        if self.start_line > self.end_line:
            raise ValueError("行号顺序错误")
        level = end = 0
        for title in self.headings:
            if title.level <= level or title.start_char < end or title.start_char > self.start_char:
                raise ValueError("标题路径无效")
            level, end = title.level, title.end_char
        return self


@dataclass(frozen=True, slots=True)
class Chunk:
    """临时切片。text 是可引用的原文，passage 只供编码和重排。"""

    metadata: ChunkMetadata
    text: str = field(repr=False)
    passage: str = field(repr=False)


BuildId = Annotated[str, StringConstraints(strict=True, pattern=r"^[0-9a-f]{32}$")]
Prefix = Annotated[str, StringConstraints(strict=True, pattern=r"^[A-Za-z][A-Za-z0-9_]{0,47}$")]


class IndexScope(_FrozenModel):
    user_key: SHA256
    prefix: Prefix
    environment: SHA256


class PhysicalIndex(_FrozenModel):
    scope: IndexScope
    build_id: BuildId
    nonce: BuildId

    @property
    def collection(self) -> str:
        return f"{self.scope.prefix}_{self.scope.user_key[:12]}_{self.build_id}"

    @property
    def marker(self) -> str:
        return f"kba5b:{self.scope.environment}:{self.scope.user_key}:{self.build_id}:{self.nonce}"


class IndexReference(_FrozenModel):
    build_id: BuildId
    manifest_sha256: SHA256


class ActiveIndex(_FrozenModel):
    """V1 保持原始字节格式。V2 的两个索引引用各自绑定一个校准包。"""

    schema_version: int = Field(default=1, strict=True, ge=1, le=2)
    scope: IndexScope
    generation: BuildId
    current: IndexReference
    previous: IndexReference | None = None
    current_calibration_id: SHA256 | None = Field(default=None, exclude_if=lambda v: v is None)
    previous_calibration_id: SHA256 | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        if (self.current_calibration_id is not None) != (self.schema_version == 2):
            raise ValueError("校准包与指针版本不匹配")
        if (self.previous_calibration_id is not None) != (
            self.schema_version == 2 and self.previous is not None
        ):
            raise ValueError("前版索引与校准包必须成对")
        if (
            self.previous_calibration_id
            and self.previous_calibration_id == self.current_calibration_id
        ):
            raise ValueError("不同构建不能共用校准包")
        if self.previous and self.previous.build_id == self.current.build_id:
            raise ValueError("活动版本和前一版本重复")
        return self


class DocumentIndex(_FrozenModel):
    entry: SourceEntry
    chunks: tuple[ChunkMetadata, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        last = -1
        for i, m in enumerate(self.chunks):
            if (
                m.document_id != self.entry.document_id
                or m.content_sha256 != self.entry.content_sha256
                or m.attempt_count != self.entry.attempt_count
                or m.chunk_no != i
                or m.start_char <= last
            ):
                raise ValueError("索引片段与文档身份不符")
            last = m.start_char
        return self


class IndexRecipe(_FrozenModel):
    settings_fingerprint: SHA256
    schema_fingerprint: SHA256
    embedder: Literal["BAAI/bge-m3"] = "BAAI/bge-m3"
    weight_sha256: SHA256
    config_sha256: SHA256
    tokenizer_fingerprint: SHA256
    precision: Literal["fp32", "fp16"]
    encoder: Literal["dense-cls-l2-f32-v1"] = "dense-cls-l2-f32-v1"
    flagembedding: str
    torch: str


class IndexManifest(_FrozenModel):
    schema_version: VersionOne = 1
    state: Literal["READY"] = "READY"
    target: PhysicalIndex
    collection: str
    collection_id: PositiveInt
    base_generation: BuildId | None
    recipe: IndexRecipe
    snapshot: CorpusSnapshot
    documents: PositiveInt
    chunks: PositiveInt
    doc_hashes: tuple[SHA256, ...]
    vectors_sha256: SHA256

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (
            self.collection != self.target.collection
            or self.snapshot.user_key != self.target.scope.user_key
            or self.documents != len(self.snapshot.entries)
            or self.documents != len(self.doc_hashes)
            or self.chunks < self.documents
        ):
            raise ValueError("构建清单不一致")
        return self


@dataclass(frozen=True, slots=True)
class SearchCandidate:
    """只在进程内使用。摘录保留原文，标题前缀独立保存。"""

    metadata: ChunkMetadata
    file_name: str = field(repr=False)
    excerpt: str = field(repr=False)
    context: str = field(repr=False)
    dense_score: float
    rerank_score: float


@dataclass(frozen=True, slots=True)
class SearchResult:
    """仅供已校准调用方。命中顺序决定后续引用编号。"""

    build_id: str
    user_key: str = field(repr=False)
    hits: tuple[SearchCandidate, ...] = field(repr=False)

    @property
    def status(self) -> Literal["ok", "no_evidence"]:
        return "ok" if self.hits else "no_evidence"


@dataclass(frozen=True, slots=True)
class SearchDiagnostic:
    """不含正式 hits。候选仅供本地诊断和后续开发集回放。"""

    build_id: str
    fingerprint: str
    recalled: int
    ranked: tuple[SearchCandidate, ...] = field(repr=False)
    dense_ids: tuple[str, ...]
    reranked_ids: tuple[str, ...]
    timings_ms: tuple[tuple[str, float], ...]


class SearchCalibration(_FrozenModel):
    """由受信任的校准报告加载层提供，禁止从用户参数构造。"""

    fingerprint: SHA256
    min_score: float = Field(strict=True, ge=0, le=1, allow_inf_nan=False)
