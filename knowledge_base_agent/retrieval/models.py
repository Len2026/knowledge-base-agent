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
