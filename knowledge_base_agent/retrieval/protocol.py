"""文档只读与检索索引端口。5A 导入服务及其写入协议不依赖检索。"""

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol

from knowledge_base_agent.documents.models import (
    DocumentArtifact,
    DocumentManifest,
    DocumentRecord,
)
from knowledge_base_agent.retrieval.models import (
    ChunkMetadata,
    CorpusSnapshot,
    PhysicalIndex,
    SourceDocument,
    SourceEntry,
)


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


class IndexEncoder(Protocol):
    def embed_documents(self, passages: Sequence[str]) -> Sequence[Sequence[float]]: ...


class IndexStore(Protocol):
    """只允许新建版本。写入需由同一实例持有新集合的创建凭证。"""

    def create(self, target: PhysicalIndex) -> int: ...

    def insert(self, target: PhysicalIndex, rows: list[dict[str, Any]]) -> None: ...

    def abandon(self, target: PhysicalIndex) -> None: ...

    def finish(self, target: PhysicalIndex) -> None: ...

    def verify(
        self,
        target: PhysicalIndex,
        collection_id: int,
        expected: Iterable[ChunkMetadata],
        count: int,
        vectors_sha256: str | None,
        sample: Sequence[float] | None = None,
    ) -> str: ...


class QueryEncoder(Protocol):
    def embed_query(self, query: str) -> Sequence[float]: ...


class PassageReranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> Sequence[float]: ...


class SearchStore(Protocol):
    def ensure_loaded(self, target: PhysicalIndex, collection_id: int) -> None: ...

    def search(
        self, target: PhysicalIndex, vector: Sequence[float], limit: int
    ) -> list[dict[str, Any]]: ...
