"""MongoDB 文档业务仓储。入口持有客户端，仓储只操作 documents 集合。"""

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

from bson.errors import BSONError, InvalidBSON
from pydantic import TypeAdapter, ValidationError
from pymongo import ASCENDING, DESCENDING, IndexModel, MongoClient, ReadPreference, ReturnDocument
from pymongo.collection import Collection
from pymongo.errors import ConfigurationError as DriverConfigurationError
from pymongo.errors import (
    ConnectionFailure,
    DuplicateKeyError,
    InvalidName,
    PyMongoError,
    WriteConcernError,
)

from knowledge_base_agent.config.settings import MongoSettings
from knowledge_base_agent.core.exceptions import ConfigurationError, DocumentError, RepositoryError
from knowledge_base_agent.documents.models import (
    SHA256,
    DocumentArtifact,
    DocumentErrorInfo,
    DocumentRecord,
    DocumentStatus,
    DocumentType,
    MinerUTaskMetadata,
    UUID4String,
)

_Row = dict[str, Any]
_UUID: TypeAdapter[str] = TypeAdapter(UUID4String)
_SHA: TypeAdapter[str] = TypeAdapter(SHA256)
_DATES = ("created_at", "updated_at", "started_at", "completed_at", "failed_at")
_PAGE_SIZE = 100


class InvalidCompletedRecord(RepositoryError):
    """只携带通过 UUID 校验的同用户文档 ID，不转发数据库原始内容。"""

    def __init__(self, document_id: str | None) -> None:
        super().__init__("已完成文档记录不合法", code="MONGO_READ_ERROR")
        self.document_id = document_id


def _config_error() -> ConfigurationError:
    return ConfigurationError("MongoDB 文档仓储配置不合法", code="INVALID_MONGO_CONFIG")


def _state_error() -> DocumentError:
    return DocumentError("文档身份或状态更新不合法", code="DOCUMENT_STATE_CONFLICT")


def _connection_error() -> RepositoryError:
    return RepositoryError("无法连接 MongoDB", code="MONGO_CONNECTION_ERROR")


def _unknown() -> RepositoryError:
    return RepositoryError("无法确认文档写入结果，请回查记录", code="MONGO_STATE_UNKNOWN")


def _write_error(exc: Exception) -> RepositoryError:
    # 连接中断、写关注失败、超时或响应解码失败时，服务端可能已经提交。
    if isinstance(exc, (ConnectionFailure, WriteConcernError, InvalidBSON)) or (
        isinstance(exc, PyMongoError) and exc.timeout
    ):
        return _unknown()
    return RepositoryError("MongoDB 文档写入失败", code="MONGO_WRITE_ERROR")


def create_mongo_client(settings: MongoSettings) -> MongoClient[_Row]:
    """按需构造客户端。调用方用 with 或 finally 负责关闭。"""
    uri = settings.uri.get_secret_value().strip()
    if not uri or not settings.database.strip():
        raise _config_error()
    timeout = settings.timeout_ms
    try:
        client: MongoClient[_Row] = MongoClient(
            uri,
            connect=False,
            tz_aware=True,
            tzinfo=UTC,
            timeoutMS=timeout,
            serverSelectionTimeoutMS=timeout,
            connectTimeoutMS=timeout,
            socketTimeoutMS=timeout,
        )
    except (DriverConfigurationError, ValueError, TypeError) as exc:
        raise _config_error() from exc
    except PyMongoError as exc:
        raise _connection_error() from exc
    return client


def _decode(data: _Row) -> DocumentRecord:
    """禁止用 Pydantic 默认值掩盖缺失的持久化状态，或把日期字符串当作 BSON 时间。"""
    try:
        if not {"_id", "status", "attempt_count"} <= data.keys():
            raise ValueError("缺少持久化字段")
        if any(data.get(key) is not None and not isinstance(data[key], datetime) for key in _DATES):
            raise ValueError("日期字段必须为 BSON datetime")
        return DocumentRecord.model_validate(data)
    except (ValueError, OverflowError) as exc:
        raise RepositoryError("MongoDB 文档记录不合法", code="MONGO_READ_ERROR") from exc


def _candidate(data: _Row) -> DocumentRecord:
    """整条记录先验证，再统一为 BSON 的毫秒精度。"""
    try:
        record = DocumentRecord.model_validate(data)
        fields = record.model_dump(mode="python", by_alias=True)
        for key in _DATES:
            value = fields[key]
            if value is not None:
                fields[key] = value.replace(microsecond=value.microsecond // 1000 * 1000)
        return DocumentRecord.model_validate(fields)
    except (ValidationError, OverflowError) as exc:
        raise _state_error() from exc


class MongoDocumentRepository:
    """按固定用户隔离。构造与模块导入均不执行数据库命令。"""

    def __init__(self, client: MongoClient[_Row], database: str, *, user_id: str) -> None:
        if not database.strip() or not user_id.strip():
            raise _config_error()
        try:
            self._collection: Collection[_Row] = client.get_database(database).get_collection(
                "documents",
                read_preference=ReadPreference.PRIMARY,
            )
        except (InvalidName, DriverConfigurationError, ValueError) as exc:
            raise _config_error() from exc
        except PyMongoError as exc:
            raise _connection_error() from exc
        # 条件写必须获知结果。拒绝 w=0 和返回无时区时间的外部客户端。
        if (
            not self._collection.write_concern.acknowledged
            or not self._collection.codec_options.tz_aware
        ):
            raise _config_error()
        self._user_id = user_id
        self._indexes_ready = False

    def ensure_indexes(self) -> None:
        """入口可显式调用。索引建立失败时不得继续创建文档。"""
        indexes = [
            IndexModel(
                [("user_id", ASCENDING), ("file_type", ASCENDING), ("file_sha256", ASCENDING)],
                name="uq_documents_fingerprint",
                unique=True,
            ),
            IndexModel(
                [("user_id", ASCENDING), ("status", ASCENDING), ("created_at", DESCENDING)],
                name="ix_documents_status_created_at",
            ),
        ]
        self._indexes_ready = False
        try:
            self._collection.create_indexes(indexes)
        except ConnectionFailure as exc:
            raise _connection_error() from exc
        except PyMongoError as exc:
            raise RepositoryError("建立文档索引失败", code="MONGO_INDEX_ERROR") from exc
        self._indexes_ready = True

    def _find(self, query: _Row) -> DocumentRecord | None:
        try:
            data = self._collection.find_one({**query, "user_id": self._user_id})
        except ConnectionFailure as exc:
            raise _connection_error() from exc
        except (PyMongoError, BSONError) as exc:
            raise RepositoryError("MongoDB 文档查询失败", code="MONGO_READ_ERROR") from exc
        return None if data is None else _decode(data)

    def get_by_id(self, document_id: str) -> DocumentRecord | None:
        try:
            key = _UUID.validate_python(document_id)
        except ValidationError as exc:
            raise _state_error() from exc
        return self._find({"_id": key})

    def iter_completed(self) -> Iterator[DocumentRecord]:
        """固定用户、字符串主键升序。逐页关闭游标后再交给本地文件校验。"""
        last: str | None = None
        while True:
            query: _Row = {"user_id": self._user_id, "status": DocumentStatus.COMPLETED.value}
            if last is not None:
                query["_id"] = {"$gt": last}
            try:
                with self._collection.find(
                    query,
                    sort=[("_id", ASCENDING)],
                    limit=_PAGE_SIZE,
                    collation={"locale": "simple"},
                ) as cursor:
                    page = list(cursor)
                if last is None and len(page) == _PAGE_SIZE:
                    # 字符串 $gt 可能跳过排序靠后的其他 BSON 类型，首个满页时检查一次。
                    bad_id = self._collection.find_one(
                        {**query, "_id": {"$not": {"$type": "string"}}},
                        projection={"_id": 1},
                        collation={"locale": "simple"},
                    )
                    if bad_id is not None:
                        raise InvalidCompletedRecord(None)
            except ConnectionFailure as exc:
                raise _connection_error() from exc
            except (PyMongoError, BSONError, OverflowError) as exc:
                raise RepositoryError("MongoDB 文档查询失败", code="MONGO_READ_ERROR") from exc

            for row in page:
                if row.get("user_id") != self._user_id:
                    raise InvalidCompletedRecord(None)
                try:
                    key = _UUID.validate_python(row.get("_id"))
                except ValidationError:
                    raise InvalidCompletedRecord(None) from None
                try:
                    record = _decode(row)
                except RepositoryError:
                    raise InvalidCompletedRecord(key) from None
                if record.status != DocumentStatus.COMPLETED or (last is not None and key <= last):
                    raise InvalidCompletedRecord(key)
                last = key
                yield record
            if len(page) < _PAGE_SIZE:
                return

    def find_by_fingerprint(
        self, user_id: str, file_type: DocumentType, file_sha256: str
    ) -> DocumentRecord | None:
        if user_id != self._user_id:
            return None
        try:
            digest = _SHA.validate_python(file_sha256)
            extension = DocumentType(file_type).value
        except ValueError as exc:
            raise _state_error() from exc
        return self._find({"file_type": extension, "file_sha256": digest})

    def create_pending(self, record: DocumentRecord) -> DocumentRecord:
        pending = _candidate(record.model_dump(mode="python", by_alias=True))
        if pending.status != DocumentStatus.PENDING or pending.user_id != self._user_id:
            raise _state_error()
        if not self._indexes_ready:
            self.ensure_indexes()
        try:
            self._collection.insert_one(pending.model_dump(mode="python", by_alias=True))
        except DuplicateKeyError as exc:
            # 只有查到同一指纹，才能把唯一键竞争解释为重复导入。
            winner = self.find_by_fingerprint(
                pending.user_id, pending.file_type, pending.file_sha256
            )
            if winner is None:
                raise _write_error(exc) from exc
            return winner
        except (PyMongoError, BSONError, OverflowError) as exc:
            raise _write_error(exc) from exc
        return pending

    def _transition(
        self,
        document_id: str,
        attempt_id: str,
        at: datetime,
        *,
        expected: DocumentStatus = DocumentStatus.PROCESSING,
        **changes: Any,
    ) -> DocumentRecord | None:
        """预读用于领域校验。数据库在同一条条件更新中重新核对执行身份和状态。"""
        try:
            attempt_id = _UUID.validate_python(attempt_id)
        except ValidationError as exc:
            raise _state_error() from exc
        current = self.get_by_id(document_id)
        if current is None or current.status != expected:
            return None

        claiming = expected in (DocumentStatus.PENDING, DocumentStatus.FAILED)
        if claiming:
            if current.attempt_id == attempt_id:
                return None
            changes["attempt_id"] = attempt_id
        elif current.attempt_id != attempt_id:
            return None

        before = current.model_dump(mode="python", by_alias=True)
        changes["updated_at"] = at
        proposed = {**before, **changes}
        if claiming:
            proposed["attempt_count"] = current.attempt_count + 1
        candidate = _candidate(proposed)
        if candidate.updated_at < current.updated_at:
            raise _state_error()

        # 同一毫秒内也可能出现竞争，不能只比较 updated_at。
        guard = {
            "_id": current.document_id,
            "user_id": self._user_id,
            "status": current.status.value,
            "attempt_id": current.attempt_id,
            "attempt_count": current.attempt_count,
            "updated_at": current.updated_at,
            "original_path": current.original_path,
            "mineru": before["mineru"],
        }
        after = candidate.model_dump(mode="python", by_alias=True)
        update: _Row = {"$set": {key: after[key] for key in changes}}
        if claiming:
            update["$inc"] = {"attempt_count": 1}
        try:
            data = self._collection.find_one_and_update(
                guard, update, upsert=False, return_document=ReturnDocument.AFTER
            )
        except (PyMongoError, BSONError, OverflowError) as exc:
            raise _write_error(exc) from exc
        if data is None:
            return None
        try:
            saved = _decode(data)
        except RepositoryError as exc:
            raise _unknown() from exc
        if saved != candidate:
            raise _unknown()
        return saved

    def claim_processing(
        self,
        document_id: str,
        expected_status: DocumentStatus,
        attempt_id: str,
        started_at: datetime,
    ) -> DocumentRecord | None:
        if expected_status not in (DocumentStatus.PENDING, DocumentStatus.FAILED):
            raise _state_error()
        return self._transition(
            document_id,
            attempt_id,
            started_at,
            expected=expected_status,
            status=DocumentStatus.PROCESSING,
            started_at=started_at,
            completed_at=None,
            failed_at=None,
            error=None,
            artifact=None,
            mineru=None,
        )

    def set_original_path(
        self, document_id: str, attempt_id: str, original_path: str, updated_at: datetime
    ) -> DocumentRecord | None:
        if not original_path:
            raise _state_error()
        return self._transition(document_id, attempt_id, updated_at, original_path=original_path)

    def set_mineru_metadata(
        self,
        document_id: str,
        attempt_id: str,
        metadata: MinerUTaskMetadata,
        updated_at: datetime,
    ) -> DocumentRecord | None:
        return self._transition(
            document_id, attempt_id, updated_at, mineru=metadata.model_dump(mode="python")
        )

    def mark_completed(
        self,
        document_id: str,
        attempt_id: str,
        artifact: DocumentArtifact,
        completed_at: datetime,
    ) -> DocumentRecord | None:
        """由上层在发布及校验 5A 产物后调用。"""
        return self._transition(
            document_id,
            attempt_id,
            completed_at,
            status=DocumentStatus.COMPLETED,
            artifact=artifact.model_dump(mode="python"),
            completed_at=completed_at,
        )

    def mark_failed(
        self,
        document_id: str,
        attempt_id: str,
        error: DocumentErrorInfo,
        failed_at: datetime,
    ) -> DocumentRecord | None:
        return self._transition(
            document_id,
            attempt_id,
            failed_at,
            status=DocumentStatus.FAILED,
            error=error.model_dump(mode="python"),
            failed_at=failed_at,
        )

    def recover_processing(
        self, document_id: str, attempt_id: str, failed_at: datetime
    ) -> DocumentRecord | None:
        """仅在人工确认旧进程已停止后调用。恢复后仍须另行领取新的 attempt。"""
        return self.mark_failed(
            document_id,
            attempt_id,
            DocumentErrorInfo(code="DOCUMENT_INTERRUPTED", message="上次导入中断，已人工恢复"),
            failed_at,
        )
