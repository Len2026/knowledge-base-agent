"""只读端口。5A 导入服务及其写入协议不依赖检索。"""

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

from knowledge_base_agent.documents.models import (
    DocumentArtifact,
    DocumentManifest,
    DocumentRecord,
)
from knowledge_base_agent.retrieval.models import CorpusSnapshot, SourceDocument, SourceEntry


class CompletedReader(Protocol):
    """实现方绑定固定用户。"""

    def iter_completed(self) -> Iterator[DocumentRecord]: ...

    def get_by_id(self, document_id: str) -> DocumentRecord | None: ...


class ArtifactReader(Protocol):
    def validate_artifacts(
        self, original_path: str, artifact: DocumentArtifact
    ) -> DocumentManifest: ...

    def resolve_path(self, relative_path: str) -> Path: ...


class DocumentSource(Protocol):
    def snapshot(self) -> CorpusSnapshot:
        """验证全库并生成非空、只含元数据的清单。"""
        ...

    def read(self, entry: SourceEntry) -> SourceDocument:
        """回查当前业务记录，只允许读取快照固定的那一次执行。"""
        ...

    def verify_snapshot(self, snapshot: CorpusSnapshot) -> None:
        """重新枚举及校验全部文档，发现变化即阻止发布。"""
        ...


class OffsetTokenizer(Protocol):
    """无填充、无截断。偏移基于输入字符串，不包含额外的特殊 token。"""

    @property
    def fingerprint(self) -> str: ...

    def offsets(self, text: str) -> list[tuple[int, int]]: ...

    def count(self, text: str, *, special: bool = False, pair: str | None = None) -> int: ...

    def pair_overhead(self) -> int: ...
