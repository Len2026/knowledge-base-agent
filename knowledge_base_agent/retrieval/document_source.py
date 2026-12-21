"""5B 的只读文档源。以数据库当前指针选取产物，禁止扫描存储根或猜测 attempt。"""

import hashlib
from time import perf_counter

from pydantic import TypeAdapter, ValidationError

from knowledge_base_agent.core.exceptions import (
    DocumentError,
    RepositoryError,
    RetrievalError,
    StorageError,
)
from knowledge_base_agent.documents.models import (
    DocumentArtifact,
    DocumentManifest,
    DocumentRecord,
    DocumentStatus,
    SourceMetadata,
    UUID4String,
)
from knowledge_base_agent.documents.repository import InvalidCompletedRecord
from knowledge_base_agent.retrieval.models import CorpusSnapshot, SourceDocument, SourceEntry
from knowledge_base_agent.retrieval.protocol import ArtifactReader, CompletedReader

_UUID: TypeAdapter[str] = TypeAdapter(UUID4String)
_MESSAGES = {
    "SOURCE_USER_INVALID": "文档源用户未配置",
    "SOURCE_USER_MISMATCH": "文档源用户不匹配",
    "SOURCE_EMPTY": "当前用户没有已完成文档，禁止发布空库",
    "SOURCE_UNAVAILABLE": "读取文档仓储失败",
    "SOURCE_RECORD_INVALID": "文档记录不合法",
    "SOURCE_ARTIFACT_INVALID": "导入产物不完整或与记录不符",
    "SOURCE_CONTENT_INVALID": "正文回读校验失败",
    "SOURCE_STALE": "源快照已过期，请重新构建",
}


class SourceError(RetrievalError):
    """仅报告稳定错误码和已验证的文档标识。"""

    def __init__(self, code: str, document_id: str | None = None) -> None:
        try:
            self.document_id = _UUID.validate_python(document_id) if document_id else None
        except ValidationError:
            self.document_id = None
        suffix = f" [{self.document_id}]" if self.document_id else ""
        super().__init__(_MESSAGES[code] + suffix, code=code)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _check_record(record: DocumentRecord, user_id: str) -> DocumentRecord:
    if record.user_id != user_id:
        raise SourceError("SOURCE_USER_MISMATCH")
    # 重新检查协议实现交付的对象，防止未校验的 model_copy 绕过路径约束。
    try:
        current = DocumentRecord.model_validate(record.model_dump(mode="python"))
    except (ValueError, OverflowError):
        raise SourceError("SOURCE_RECORD_INVALID", record.document_id) from None
    if current.status != DocumentStatus.COMPLETED:
        raise SourceError("SOURCE_RECORD_INVALID", current.document_id)
    return current


class LocalDocumentSource:
    """逐文档验证，快照不持有正文。不创建目录、索引或数据库记录。"""

    def __init__(
        self, repository: CompletedReader, storage: ArtifactReader, *, user_id: str
    ) -> None:
        if not user_id.strip():
            raise SourceError("SOURCE_USER_INVALID")
        self._repository = repository
        self._storage = storage
        self._user_id = user_id
        self._user_key = _sha(user_id.encode("utf-8"))

    @property
    def user_key(self) -> str:
        return self._user_key

    def snapshot(self) -> CorpusSnapshot:
        entries: dict[str, SourceEntry] = {}
        try:
            for record in self._repository.iter_completed():
                if record.user_id != self._user_id:
                    raise SourceError("SOURCE_USER_MISMATCH")
                if record.document_id in entries:
                    raise SourceError("SOURCE_RECORD_INVALID", record.document_id)
                entries[record.document_id] = self._load(record).entry
        except InvalidCompletedRecord as exc:
            raise SourceError("SOURCE_RECORD_INVALID", exc.document_id) from None
        except RepositoryError:
            raise SourceError("SOURCE_UNAVAILABLE") from None
        if not entries:
            raise SourceError("SOURCE_EMPTY")
        return CorpusSnapshot(
            user_key=self.user_key, entries=tuple(entries[key] for key in sorted(entries))
        )

    def read(self, entry: SourceEntry) -> SourceDocument:
        if entry.user_key != self.user_key:
            raise SourceError("SOURCE_USER_MISMATCH")
        try:
            record = self._repository.get_by_id(entry.document_id)
        except (RepositoryError, DocumentError):
            raise SourceError("SOURCE_UNAVAILABLE", entry.document_id) from None
        if (
            record is None
            or record.document_id != entry.document_id
            or record.status != DocumentStatus.COMPLETED
            or record.attempt_id != entry.attempt_id
            or record.attempt_count != entry.attempt_count
            or record.file_sha256 != entry.file_sha256
            or record.artifact is None
            or record.artifact.content_sha256 != entry.content_sha256
            or record.artifact.manifest_path != entry.manifest_path
        ):
            raise SourceError("SOURCE_STALE", entry.document_id)
        document = self._load(record)
        if document.entry != entry:
            raise SourceError("SOURCE_STALE", entry.document_id)
        return document

    def verify_snapshot(self, snapshot: CorpusSnapshot) -> None:
        """发布前全量再验证。删除最后一份文档同样属于源变化。"""
        if snapshot.user_key != self.user_key:
            raise SourceError("SOURCE_USER_MISMATCH")
        try:
            current = self.snapshot()
        except SourceError as exc:
            if exc.code == "SOURCE_EMPTY":
                raise SourceError("SOURCE_STALE", snapshot.entries[0].document_id) from None
            raise
        if current.fingerprint != snapshot.fingerprint:
            before = {item.document_id: item for item in snapshot.entries}
            after = {item.document_id: item for item in current.entries}
            for key in sorted(before.keys() | after.keys()):
                if before.get(key) != after.get(key):
                    raise SourceError("SOURCE_STALE", key)
            raise SourceError("SOURCE_STALE")

    def _load(self, record: DocumentRecord) -> SourceDocument:
        start = perf_counter()
        record = _check_record(record, self._user_id)
        doc = record.document_id
        artifact = record.artifact
        original = record.original_path
        if artifact is None or original is None or record.attempt_id is None:
            raise SourceError("SOURCE_RECORD_INVALID", doc)
        try:
            manifest = self._storage.validate_artifacts(original, artifact)
            raw = self._storage.resolve_path(artifact.manifest_path).read_bytes()
            # 摘要固定原始清单字节，避免附件与清单同步替换后仍沿用旧快照。
            if (
                DocumentManifest.model_validate_json(raw) != manifest
                or manifest.schema_version != 1
                or manifest.document_id != doc
                or manifest.user_id != self._user_id
                or manifest.attempt_count != record.attempt_count
                or manifest.parser.name != record.parser
                or manifest.source
                != SourceMetadata(
                    file_name=record.file_name,
                    file_type=record.file_type,
                    file_size_bytes=record.file_size_bytes,
                    file_sha256=record.file_sha256,
                    original_path=original,
                )
                or manifest.content.sha256 != artifact.content_sha256
                or manifest.content.char_count != artifact.char_count
                or manifest.content.page_count != artifact.page_count
            ):
                raise SourceError("SOURCE_ARTIFACT_INVALID", doc)
        except (DocumentError, StorageError, OSError, ValueError, OverflowError):
            raise SourceError("SOURCE_ARTIFACT_INVALID", doc) from None
        entry = SourceEntry(
            user_key=self.user_key,
            document_id=doc,
            attempt_id=record.attempt_id,
            attempt_count=record.attempt_count,
            file_sha256=record.file_sha256,
            content_sha256=artifact.content_sha256,
            manifest_path=artifact.manifest_path,
            manifest_sha256=_sha(raw),
        )
        text = self._read_content(doc, artifact)
        return SourceDocument(
            entry=entry,
            file_name=record.file_name,
            file_type=record.file_type,
            parser=record.parser,
            content_format=manifest.content.format,
            page_count=artifact.page_count,
            text=text,
            validation_ms=(perf_counter() - start) * 1000,
        )

    def _read_content(self, doc: str, artifact: DocumentArtifact) -> str:
        """校验与返回使用同一批字节。禁止文本模式的换行转换。"""
        try:
            raw = self._storage.resolve_path(artifact.content_path).read_bytes()
            text = raw.decode("utf-8")
        except (StorageError, DocumentError, OSError, ValueError):
            raise SourceError("SOURCE_CONTENT_INVALID", doc) from None
        if (
            _sha(raw) != artifact.content_sha256
            or len(text) != artifact.char_count
            or not text.strip()
            or text.startswith("\ufeff")
            or "\r" in text
        ):
            raise SourceError("SOURCE_CONTENT_INVALID", doc)
        return text
