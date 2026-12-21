"""5B 只读源契约。可序列化的构建清单与仅在内存中使用的正文分离。"""

import hashlib
import json
from dataclasses import dataclass, field
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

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
