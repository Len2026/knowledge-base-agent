"""同步单文件导入。一次调用拥有一个临时目录，取得执行资格后才可写入产物。"""

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from knowledge_base_agent.core.exceptions import (
    AppError,
    ConfigurationError,
    DocumentError,
    RepositoryError,
)
from knowledge_base_agent.documents.models import (
    DocumentArtifact,
    DocumentErrorInfo,
    DocumentManifest,
    DocumentRecord,
    DocumentStatus,
    DocumentType,
    ImportOutcome,
    ImportResult,
    MinerUTaskMetadata,
    ParseContext,
    ParserType,
    SourceMetadata,
    SourceSnapshot,
    attempt_key,
    original_key,
)
from knowledge_base_agent.documents.protocol import (
    DocumentParser,
    DocumentRepository,
    DocumentStorage,
)

logger = logging.getLogger(__name__)

_PARSER = {
    DocumentType.MD: ParserType.MARKDOWN,
    DocumentType.TXT: ParserType.TEXT,
    DocumentType.PDF: ParserType.MINERU,
}
_CONFLICT = "DOCUMENT_STATE_CONFLICT"
_UNKNOWN = "MONGO_STATE_UNKNOWN"
_INVALID = "DOCUMENT_ARTIFACT_INVALID"
_INTERRUPTED = "DOCUMENT_INTERRUPTED"
_INTERNAL = "DOCUMENT_INTERNAL_ERROR"

# CLI 和 MongoDB 只接收本地安全文本，不复制异常原文、绝对路径或签名 URL。
_MESSAGES = {
    _CONFLICT: "文档状态或执行资格已变化，请核对当前记录",
    _UNKNOWN: "无法确认数据库写入结果，请按文档 ID 或文件指纹回查",
    _INVALID: "文档原件、解析产物或清单校验失败",
    _INTERRUPTED: "导入已中断，确认旧进程停止并核对状态后再重跑",
    _INTERNAL: "导入发生内部错误",
    "DOCUMENT_NOT_FOUND": "输入文件不存在",
    "DOCUMENT_NOT_REGULAR_FILE": "输入必须是普通文件",
    "DOCUMENT_UNSUPPORTED_TYPE": "不支持的文档类型",
    "DOCUMENT_EMPTY": "文件或正文为空",
    "DOCUMENT_TOO_LARGE": "文件超过大小限制",
    "DOCUMENT_INVALID_PDF": "PDF 文件头不合法",
    "DOCUMENT_ENCODING_ERROR": "文本必须为 UTF-8",
    "DOCUMENT_RETRY_REQUIRED": "文档上次导入失败，请显式指定 --retry-failed",
    "DOCUMENT_REMOTE_CONSENT_REQUIRED": "远程解析 PDF 需要显式指定 --allow-remote-pdf",
    "STORAGE_PATH_ERROR": "存储路径不合法或不安全",
    "STORAGE_READ_ERROR": "无法读取本地文件",
    "STORAGE_WRITE_ERROR": "本地文件写入失败",
    "INVALID_MONGO_CONFIG": "MongoDB 配置不合法",
    "MONGO_CONNECTION_ERROR": "无法连接 MongoDB",
    "MONGO_INDEX_ERROR": "文档索引初始化失败",
    "MONGO_READ_ERROR": "文档记录读取或校验失败",
    "MONGO_WRITE_ERROR": "文档记录写入失败",
    "INVALID_MINERU_CONFIG": "PDF 解析器未配置或配置不合法",
    "MINERU_AUTH_ERROR": "MinerU 认证失败",
    "MINERU_REQUEST_ERROR": "MinerU 接口请求失败",
    "MINERU_UPLOAD_ERROR": "PDF 上传失败",
    "MINERU_POLL_TIMEOUT": "MinerU 轮询超时",
    "MINERU_PARSE_FAILED": "MinerU 远程解析失败",
    "MINERU_RESPONSE_INVALID": "MinerU 响应或任务身份不合法",
    "MINERU_DOWNLOAD_ERROR": "下载 MinerU 结果失败",
    "MINERU_ARCHIVE_INVALID": "MinerU 压缩包或产物不合法",
}


def _now() -> datetime:
    return datetime.now(UTC)


def _error(code: str) -> DocumentErrorInfo:
    safe = code if code in _MESSAGES else _INTERNAL
    return DocumentErrorInfo(code=safe, message=_MESSAGES[safe])


def _failure(
    code: str,
    record: DocumentRecord | None = None,
    *,
    file_name: str | None = None,
    confirmed: bool = True,
) -> ImportResult:
    error = _error(code)
    return ImportResult(
        outcome=ImportOutcome.FAILED,
        document_id=record.document_id if record else None,
        file_name=record.file_name if record else file_name,
        status=record.status if record and confirmed else None,
        attempt_count=record.attempt_count if record and confirmed else None,
        parser=record.parser if record else None,
        error_code=error.code,
        message=error.message,
    )


def _success(record: DocumentRecord, *, duplicate: bool) -> ImportResult:
    if record.status != DocumentStatus.COMPLETED or record.artifact is None:
        raise DocumentError(_MESSAGES[_INVALID], code=_INVALID)
    return ImportResult(
        outcome=ImportOutcome.SKIPPED_DUPLICATE if duplicate else ImportOutcome.IMPORTED,
        document_id=record.document_id,
        file_name=record.file_name,
        status=record.status,
        attempt_count=record.attempt_count,
        parser=record.parser,
        artifact_path=record.artifact.manifest_path,
        message="已有导入产物通过校验，跳过重复导入" if duplicate else "文档导入产物已就绪",
    )


def _unknown() -> RepositoryError:
    return RepositoryError(_MESSAGES[_UNKNOWN], code=_UNKNOWN)


def _source(record: DocumentRecord) -> SourceMetadata:
    return SourceMetadata(
        file_name=record.file_name,
        file_type=record.file_type,
        file_sha256=record.file_sha256,
        file_size_bytes=record.file_size_bytes,
        original_path=original_key(record.document_id, record.file_type),
    )


class DocumentImportService:
    """入口负责装配、持有和关闭外部客户端。用户固定，执行身份只在单次调用内传递。"""

    def __init__(
        self,
        *,
        user_id: str,
        repository: DocumentRepository,
        storage: DocumentStorage,
        text_parser: DocumentParser,
        pdf_parser: DocumentParser | None = None,
    ) -> None:
        if not user_id.strip():
            raise ConfigurationError("默认用户不能为空", code="INVALID_DEFAULT_USER")
        self._user_id = user_id
        self._repo = repository
        self._storage = storage
        self._text = text_parser
        self._pdf = pdf_parser

    def import_file(
        self,
        input_file: Path,
        *,
        retry_failed: bool = False,
        recover_processing: bool = False,
        allow_remote_pdf: bool = False,
    ) -> ImportResult:
        """已知业务失败返回结果。KeyboardInterrupt 和意外编程错误向上层传播。"""
        if retry_failed and recover_processing:
            return _failure(_CONFLICT)
        operation = str(uuid4())
        try:
            snapshot = self._storage.snapshot(input_file, operation)
        except AppError as exc:
            # snapshot 失败由存储层清理，禁止误删未成功取得的目录。
            return _failure(exc.code)
        try:
            return self._dispatch(
                snapshot, operation, retry_failed, recover_processing, allow_remote_pdf
            )
        except AppError as exc:
            return _failure(exc.code, file_name=snapshot.file_name)
        finally:
            try:
                self._storage.cleanup(operation)
            except Exception:
                # 已完成的发布、主错误和中断都不能被清理失败覆盖。
                logger.warning("导入临时目录清理失败，operation_id=%s", operation)

    def _lookup(self, snapshot: SourceSnapshot) -> DocumentRecord | None:
        return self._repo.find_by_fingerprint(
            self._user_id, snapshot.file_type, snapshot.file_sha256
        )

    def _create(self, snapshot: SourceSnapshot) -> DocumentRecord:
        now = _now()
        pending = DocumentRecord(
            _id=str(uuid4()),
            user_id=self._user_id,
            file_name=snapshot.file_name,
            file_type=snapshot.file_type,
            file_size_bytes=snapshot.file_size_bytes,
            file_sha256=snapshot.file_sha256,
            parser=_PARSER[snapshot.file_type],
            created_at=now,
            updated_at=now,
        )
        try:
            return self._repo.create_pending(pending)
        except RepositoryError as exc:
            if exc.code != _UNKNOWN:
                raise
            # 插入响应丢失时，可能是本次插入成功，也可能已有同指纹的胜者。
            try:
                found = self._lookup(snapshot)
            except AppError:
                raise _unknown() from None
            if found is None:
                raise _unknown() from None
            return found

    def _parser(self, kind: DocumentType, consent: bool) -> DocumentParser:
        if kind != DocumentType.PDF:
            return self._text
        if consent is not True:
            code = "DOCUMENT_REMOTE_CONSENT_REQUIRED"
            raise DocumentError(_MESSAGES[code], code=code)
        if self._pdf is None:
            raise ConfigurationError("PDF 解析器未配置", code="INVALID_MINERU_CONFIG")
        return self._pdf

    def _dispatch(
        self, snapshot: SourceSnapshot, operation: str, retry: bool, recover: bool, consent: bool
    ) -> ImportResult:
        record = self._lookup(snapshot)
        parser: DocumentParser | None = None
        if record is None:
            if retry or recover:
                return _failure(_CONFLICT, file_name=snapshot.file_name)
            # 新 PDF 在建档前确认授权。已完成的重复件只需要本地校验。
            parser = self._parser(snapshot.file_type, consent)
            record = self._create(snapshot)

        # 唯一键竞争可能返回任意状态的已有记录。文件名沿用首次建档值。
        if (
            record.user_id != self._user_id
            or record.file_type != snapshot.file_type
            or record.file_sha256 != snapshot.file_sha256
            or record.file_size_bytes != snapshot.file_size_bytes
        ):
            return _failure(_INVALID, file_name=snapshot.file_name)

        if recover:
            return self._recover(record)
        if retry and record.status != DocumentStatus.FAILED:
            return _failure(_CONFLICT, record)
        if record.status == DocumentStatus.COMPLETED:
            if record.artifact is None:
                return _failure(_INVALID, record)
            try:
                self._verify(record, record.artifact)
            except AppError:
                return _failure(_INVALID, record)
            return _success(record, duplicate=True)
        if record.status == DocumentStatus.PROCESSING:
            return _failure(_CONFLICT, record)
        if record.status == DocumentStatus.FAILED and not retry:
            return _failure("DOCUMENT_RETRY_REQUIRED", record)

        if parser is None:
            try:
                parser = self._parser(snapshot.file_type, consent)
            except AppError as exc:
                return _failure(exc.code, record)
        attempt_id = str(uuid4())
        try:
            active = self._update(
                record,
                lambda: self._repo.claim_processing(
                    record.document_id, record.status, attempt_id, _now()
                ),
                status=DocumentStatus.PROCESSING,
                claim_id=attempt_id,
            )
        except AppError as exc:
            return _failure(exc.code, record, confirmed=False)
        return self._execute(active, snapshot, operation, parser, attempt_id)

    def _update(
        self,
        before: DocumentRecord,
        write: Callable[[], DocumentRecord | None],
        *,
        status: DocumentStatus,
        claim_id: str | None = None,
        check: Callable[[DocumentRecord], bool] | None = None,
    ) -> DocumentRecord:
        """每个条件写只发一次。结果未知时，按 ID 回查并证明本次预期变更已生效。"""
        try:
            after = write()
        except RepositoryError as exc:
            if exc.code != _UNKNOWN:
                raise
            try:
                after = self._repo.get_by_id(before.document_id)
            except AppError:
                raise _unknown() from None
            if after is None:
                raise _unknown() from None
        if after is None:
            raise DocumentError(_MESSAGES[_CONFLICT], code=_CONFLICT)
        if (
            after.document_id != before.document_id
            or after.user_id != self._user_id
            or _source(after) != _source(before)
            or after.status != status
            or after.attempt_id != (claim_id or before.attempt_id)
            or after.attempt_count != before.attempt_count + int(claim_id is not None)
            or (check is not None and not check(after))
        ):
            raise _unknown()
        return after

    def _recover(self, record: DocumentRecord) -> ImportResult:
        """仅由人工确认旧进程已停止后显式触发。恢复不领取新执行。"""
        attempt_id = record.attempt_id
        if record.status != DocumentStatus.PROCESSING or attempt_id is None:
            return _failure(_CONFLICT, record)
        try:
            failed = self._update(
                record,
                lambda: self._repo.recover_processing(record.document_id, attempt_id, _now()),
                status=DocumentStatus.FAILED,
                check=lambda row: row.error is not None and row.error.code == _INTERRUPTED,
            )
        except AppError as exc:
            return _failure(exc.code, record, confirmed=False)
        return _failure(_INTERRUPTED, failed)

    def _execute(
        self,
        record: DocumentRecord,
        snapshot: SourceSnapshot,
        operation: str,
        parser: DocumentParser,
        attempt_id: str,
    ) -> ImportResult:
        try:
            artifact = self._publish(record, snapshot, operation, parser, attempt_id)
            ready = self._update(
                record,
                lambda: self._repo.mark_completed(record.document_id, attempt_id, artifact, _now()),
                status=DocumentStatus.COMPLETED,
                check=lambda row: row.artifact == artifact,
            )
        except AppError as exc:
            if exc.code in (_UNKNOWN, _CONFLICT):
                # 未确认写入结果或已丢失资格，禁止无条件补写 FAILED。
                return _failure(exc.code, record, confirmed=False)
            return self._fail_attempt(record, attempt_id, exc.code)
        except (KeyboardInterrupt, Exception) as exc:
            code = _INTERRUPTED if isinstance(exc, KeyboardInterrupt) else _INTERNAL
            try:
                self._fail_attempt(record, attempt_id, code)
            except Exception:
                logger.warning("导入异常后未能记录失败，document_id=%s", record.document_id)
            raise
        return _success(ready, duplicate=False)

    def _fail_attempt(self, record: DocumentRecord, attempt_id: str, code: str) -> ImportResult:
        error = _error(code)
        try:
            failed = self._update(
                record,
                lambda: self._repo.mark_failed(record.document_id, attempt_id, error, _now()),
                status=DocumentStatus.FAILED,
                check=lambda row: row.error == error,
            )
        except AppError as exc:
            logger.warning(
                "导入失败状态未确认，document_id=%s，原错误码=%s", record.document_id, error.code
            )
            return _failure(exc.code, record, confirmed=False)
        return _failure(error.code, failed)

    def _publish(
        self,
        record: DocumentRecord,
        snapshot: SourceSnapshot,
        operation: str,
        parser: DocumentParser,
        attempt_id: str,
    ) -> DocumentArtifact:
        doc = record.document_id
        source = _source(record)
        key = self._storage.publish_original(snapshot, doc)
        if key != source.original_path:
            raise DocumentError(_MESSAGES[_INVALID], code=_INVALID)
        saved = self._update(
            record,
            lambda: self._repo.set_original_path(doc, attempt_id, key, _now()),
            status=DocumentStatus.PROCESSING,
            check=lambda row: row.original_path == key,
        )
        staging = self._storage.prepare_attempt(operation)
        context = ParseContext(
            document_id=doc,
            user_id=self._user_id,
            file_type=record.file_type,
            attempt_count=record.attempt_count,
            attempt_id=attempt_id,
        )
        is_pdf = context.file_type == DocumentType.PDF
        observed = False

        def observe(task: MinerUTaskMetadata) -> None:
            nonlocal observed
            if observed or task.data_id != f"{doc}-{context.attempt_count}":
                raise DocumentError("MinerU 任务身份不匹配", code="MINERU_RESPONSE_INVALID")
            self._update(
                saved,
                lambda: self._repo.set_mineru_metadata(doc, attempt_id, task, _now()),
                status=DocumentStatus.PROCESSING,
                check=lambda row: row.mineru == task and row.original_path == key,
            )
            observed = True

        parsed = parser.parse(
            self._storage.resolve_path(key),
            context,
            staging,
            on_mineru_task=observe if is_pdf else None,
        )
        if is_pdf and not observed:
            raise DocumentError("缺少 MinerU 任务身份", code="MINERU_RESPONSE_INVALID")
        try:
            manifest = DocumentManifest(
                schema_version=1,
                document_id=doc,
                user_id=self._user_id,
                attempt_count=context.attempt_count,
                source=source,
                created_at=_now(),
                parser=parsed.parser,
                content=parsed.content,
                optional_artifacts=parsed.optional_artifacts,
                assets=parsed.assets,
            )
        except ValidationError:
            raise DocumentError(_MESSAGES[_INVALID], code=_INVALID) from None
        self._storage.write_manifest(staging, manifest)
        published = self._storage.publish_attempt(operation, doc, context.attempt_count)
        prefix = attempt_key(doc, context.attempt_count)
        if published != f"{prefix}/manifest.json":
            raise DocumentError(_MESSAGES[_INVALID], code=_INVALID)
        artifact = DocumentArtifact(
            schema_version=manifest.schema_version,
            manifest_path=published,
            content_path=f"{prefix}/{manifest.content.path}",
            content_sha256=manifest.content.sha256,
            char_count=manifest.content.char_count,
            page_count=manifest.content.page_count,
        )
        if self._verify(saved, artifact) != manifest:
            raise DocumentError(_MESSAGES[_INVALID], code=_INVALID)
        return artifact

    def _verify(self, record: DocumentRecord, artifact: DocumentArtifact) -> DocumentManifest:
        """存储验证本地路径和所有声明文件，服务额外校验数据库身份和原件摘要。"""
        if record.original_path is None:
            raise DocumentError(_MESSAGES[_INVALID], code=_INVALID)
        manifest = self._storage.validate_artifacts(record.original_path, artifact)
        if (
            manifest.document_id != record.document_id
            or manifest.user_id != record.user_id
            or manifest.attempt_count != record.attempt_count
            or manifest.source != _source(record)
            or manifest.parser.name != record.parser
        ):
            raise DocumentError(_MESSAGES[_INVALID], code=_INVALID)
        return manifest
