"""AR01–AR16：真实仓储、领域模型和 BSON 编解码，数据库命令由离线替身接收。"""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone
from typing import Any
from unittest.mock import MagicMock

import pytest
from bson import BSON
from bson.codec_options import CodecOptions
from pydantic import SecretStr
from pymongo import MongoClient, ReadPreference, ReturnDocument
from pymongo.collection import Collection
from pymongo.errors import (
    ConnectionFailure,
    DuplicateKeyError,
    NetworkTimeout,
    OperationFailure,
    WriteConcernError,
)
from pymongo.write_concern import WriteConcern

from knowledge_base_agent.config.settings import MongoSettings
from knowledge_base_agent.core.exceptions import ConfigurationError, DocumentError, RepositoryError
from knowledge_base_agent.documents.models import (
    DocumentArtifact,
    DocumentErrorInfo,
    DocumentRecord,
    DocumentStatus,
    DocumentType,
    MinerUTaskMetadata,
    ParserType,
    attempt_key,
    original_key,
)
from knowledge_base_agent.documents.protocol import DocumentRepository
from knowledge_base_agent.documents.repository import MongoDocumentRepository, create_mongo_client

Row = dict[str, Any]
CODEC: CodecOptions[Row] = CodecOptions(tz_aware=True, tzinfo=UTC)
USER = "default_user"
DATABASE = "offline_documents"
DOC = "7a11e084-3c49-42ed-8ca8-af72d0328cf8"
OTHER = "32916970-b9d2-4341-855d-fc63061b8c73"
FIRST = "9ed92efd-145d-4d7d-8866-0b59c2fcd291"
SECOND = "35805822-7297-40bf-8bdb-31ce6eee114e"
DIGEST = "a" * 64
START = datetime(2026, 12, 19, 9, tzinfo=UTC)
LATER = START + timedelta(seconds=1)
TASK = MinerUTaskMetadata(batch_id="batch-1", data_id="data-1")
ERROR = DocumentErrorInfo(code="DOCUMENT_EMPTY", message="文档为空")


def _pending(**changes: Any) -> DocumentRecord:
    return DocumentRecord.model_validate(
        {
            "document_id": DOC,
            "user_id": USER,
            "file_name": "知识库.md",
            "file_type": DocumentType.MD,
            "file_sha256": DIGEST,
            "file_size_bytes": 100,
            "parser": ParserType.MARKDOWN,
            "created_at": START,
            "updated_at": START,
            **changes,
        }
    )


def _artifact(attempt: int = 1) -> DocumentArtifact:
    prefix = attempt_key(DOC, attempt)
    return DocumentArtifact(
        schema_version=1,
        manifest_path=f"{prefix}/manifest.json",
        content_path=f"{prefix}/content.md",
        content_sha256="b" * 64,
        char_count=20,
    )


def _bson(data: Row) -> Row:
    """走真实 BSON，防止普通字典替身漏掉日期精度、枚举及别名问题。"""
    return BSON.encode(data).decode(codec_options=CODEC)


class OfflineMongo:
    """只支持一行数据、等值匹配、$set 和 $inc。测试主动注入冲突和驱动故障。"""

    def __init__(self) -> None:
        self.client = MagicMock(spec=MongoClient)
        self.database = self.client.get_database.return_value
        self.collection = MagicMock(spec=Collection)
        self.database.get_collection.return_value = self.collection
        self.collection.codec_options = CODEC
        self.collection.write_concern = WriteConcern()
        self.collection.insert_one.side_effect = self.insert
        self.collection.find_one.side_effect = self.find
        self.collection.find_one_and_update.side_effect = self.modify
        self.row: Row | None = None
        self.before_update: Callable[[], None] | None = None

    def insert(self, row: Row) -> None:
        assert self.row is None
        self.row = _bson(row)

    def find(self, query: Row) -> Row | None:
        if self.row is None or any(self.row.get(k) != v for k, v in query.items()):
            return None
        return _bson(self.row)

    def modify(self, query: Row, update: Row, *, upsert: bool, return_document: bool) -> Row | None:
        assert upsert is False and return_document == ReturnDocument.AFTER
        assert set(update) <= {"$set", "$inc"}
        assert "attempt_count" not in update["$set"]
        if self.before_update is not None:
            hook, self.before_update = self.before_update, None
            hook()
        row = self.find(query)
        if row is None:
            return None
        row.update(update["$set"])
        for key, amount in update.get("$inc", {}).items():
            row[key] += amount
        self.row = _bson(row)
        return _bson(self.row)


@pytest.fixture
def db() -> OfflineMongo:
    return OfflineMongo()


@pytest.fixture
def repo(db: OfflineMongo) -> DocumentRepository:
    # 交给 mypy 逐项核对 5A.1 的同步协议。
    return MongoDocumentRepository(db.client, DATABASE, user_id=USER)


def _processing(repo: DocumentRepository, *, pdf: bool = False) -> DocumentRecord:
    pending = (
        _pending(file_name="知识库.pdf", file_type=DocumentType.PDF, parser=ParserType.MINERU)
        if pdf
        else _pending()
    )
    repo.create_pending(pending)
    row = repo.claim_processing(DOC, DocumentStatus.PENDING, FIRST, START)
    assert row is not None
    return row


class TestSetup:
    def test_client_settings(self) -> None:
        """AR01：真实 PyMongo 客户端只装配配置，无数据库命令。"""
        for config in (MongoSettings(), MongoSettings(uri=SecretStr("  "))):
            with pytest.raises(ConfigurationError) as exc:
                create_mongo_client(config)
            assert exc.value.code == "INVALID_MONGO_CONFIG"

        config = MongoSettings(uri=SecretStr("mongodb://127.0.0.1:27017"), timeout_ms=2500)
        with create_mongo_client(config) as client:
            assert client.options.connect is False
            assert client.options.timeout == 2.5
            assert client.options.server_selection_timeout == 2.5
            assert client.options.pool_options.connect_timeout == 2.5
            assert client.options.pool_options.socket_timeout == 2.5
            assert client.codec_options.tz_aware and client.codec_options.tzinfo is UTC
            MongoDocumentRepository(client, config.database, user_id=USER)

    def test_collection_and_user(self, db: OfflineMongo, repo: DocumentRepository) -> None:
        """AR02：入口注入、集合名、主节点读取，禁止无确认写入。"""
        db.client.get_database.assert_called_once_with(DATABASE)
        db.database.get_collection.assert_called_once_with(
            "documents", read_preference=ReadPreference.PRIMARY
        )
        assert db.collection.method_calls == []
        assert repo.get_by_id(DOC) is None
        db.collection.find_one.assert_called_once_with({"_id": DOC, "user_id": USER})
        db.client.close.assert_not_called()
        with pytest.raises(ConfigurationError):
            MongoDocumentRepository(db.client, DATABASE, user_id=" ")
        db.collection.write_concern = WriteConcern(w=0)
        with pytest.raises(ConfigurationError):
            MongoDocumentRepository(db.client, DATABASE, user_id=USER)

    def test_indexes(self, db: OfflineMongo, repo: DocumentRepository) -> None:
        """AR03：指纹唯一索引、普通状态索引，均明确字段顺序和方向。"""
        repo.ensure_indexes()
        db.collection.create_indexes.assert_called_once()
        first, second = db.collection.create_indexes.call_args.args[0]
        assert list(first.document["key"].items()) == [
            ("user_id", 1),
            ("file_type", 1),
            ("file_sha256", 1),
        ]
        assert first.document["unique"] is True
        assert first.document["name"] == "uq_documents_fingerprint"
        assert list(second.document["key"].items()) == [
            ("user_id", 1),
            ("status", 1),
            ("created_at", -1),
        ]
        assert second.document["name"] == "ix_documents_status_created_at"
        assert not second.document.get("unique", False)
        repo.create_pending(_pending())
        db.collection.create_indexes.assert_called_once()


class TestIdentity:
    def test_create_pending(self, db: OfflineMongo, repo: DocumentRepository) -> None:
        """AR04：只创建本用户 PENDING，BSON 往返保留 UTC、毫秒及字符串 _id。"""
        local = START.astimezone(timezone(timedelta(hours=8))).replace(microsecond=123456)
        created = repo.create_pending(_pending(created_at=local, updated_at=local))
        db.collection.create_indexes.assert_called_once()
        assert db.row is not None
        assert db.row["_id"] == DOC and "document_id" not in db.row
        assert db.row["status"] == "PENDING" and db.row["attempt_count"] == 0
        assert type(db.row["file_type"]) is str and db.row["parser"] == "markdown"
        assert db.row["created_at"] == START.replace(microsecond=123000)
        assert created.created_at.tzinfo is UTC and created == repo.get_by_id(DOC)
        assert set(db.row) == set(created.model_dump(by_alias=True))
        with pytest.raises(DocumentError):
            repo.create_pending(_pending(user_id="other"))
        active = repo.claim_processing(DOC, DocumentStatus.PENDING, FIRST, LATER)
        assert active is not None
        with pytest.raises(DocumentError):
            repo.create_pending(active)
        db.collection.insert_one.assert_called_once()

    def test_get_by_id(self, db: OfflineMongo, repo: DocumentRepository) -> None:
        """AR05：按 ID 查询、未命中及固定用户隔离。"""
        assert repo.get_by_id(DOC) is None
        record = repo.create_pending(_pending())
        assert repo.get_by_id(DOC) == record
        assert repo.get_by_id(OTHER) is None
        other = MongoDocumentRepository(db.client, DATABASE, user_id="other")
        assert other.get_by_id(DOC) is None
        assert other.claim_processing(DOC, DocumentStatus.PENDING, FIRST, START) is None
        with pytest.raises(DocumentError):
            repo.get_by_id("bad-id")

    def test_fingerprint(self, db: OfflineMongo, repo: DocumentRepository) -> None:
        """AR06：指纹只取用户、文件类型和原文件哈希。"""
        record = repo.create_pending(_pending())
        assert repo.find_by_fingerprint(USER, DocumentType.MD, DIGEST) == record
        db.collection.find_one.assert_called_once_with(
            {"user_id": USER, "file_type": "md", "file_sha256": DIGEST}
        )
        assert repo.find_by_fingerprint(USER, DocumentType.TXT, DIGEST) is None
        assert repo.find_by_fingerprint(USER, DocumentType.MD, "f" * 64) is None
        assert repo.find_by_fingerprint("other", DocumentType.MD, DIGEST) is None
        with pytest.raises(DocumentError):
            repo.find_by_fingerprint(USER, DocumentType.MD, "not-a-hash")

    def test_duplicate_key_race(self, db: OfflineMongo, repo: DocumentRepository) -> None:
        """AR07：竞争失败时返回胜者的实际状态，独立的 _id 冲突不能冒充重复。"""
        existing = _processing(repo)
        db.collection.insert_one.side_effect = DuplicateKeyError("duplicate")
        same_bytes = _pending(document_id=OTHER, file_name="新文件名.md")
        assert repo.create_pending(same_bytes) == existing
        with pytest.raises(RepositoryError) as exc:
            repo.create_pending(_pending(file_sha256="c" * 64))
        assert exc.value.code == "MONGO_WRITE_ERROR"
        assert repo.get_by_id(DOC) == existing


class TestProcessing:
    def test_claim_processing(self, db: OfflineMongo, repo: DocumentRepository) -> None:
        """AR08：仅 PENDING 或 FAILED 可领取，通过 $inc 分配执行序号。"""
        repo.create_pending(_pending())
        for state in (DocumentStatus.PROCESSING, DocumentStatus.COMPLETED):
            with pytest.raises(DocumentError) as exc:
                repo.claim_processing(DOC, state, FIRST, START)
            assert exc.value.code == "DOCUMENT_STATE_CONFLICT"
        assert repo.claim_processing(DOC, DocumentStatus.FAILED, FIRST, START) is None
        with pytest.raises(DocumentError):
            repo.claim_processing(DOC, DocumentStatus.PENDING, FIRST, START.replace(tzinfo=None))
        db.collection.find_one_and_update.assert_not_called()

        active = repo.claim_processing(DOC, DocumentStatus.PENDING, FIRST, START)
        assert active is not None and active.status == DocumentStatus.PROCESSING
        assert active.attempt_id == FIRST and active.attempt_count == 1
        assert active.started_at == active.updated_at == START
        guard, change = db.collection.find_one_and_update.call_args.args
        assert guard["_id"] == DOC and guard["user_id"] == USER
        assert guard["status"] == "PENDING" and guard["attempt_count"] == 0
        assert change["$inc"] == {"attempt_count": 1}
        assert change["$set"]["status"] == "PROCESSING"

    def test_only_one_claim_wins(self, db: OfflineMongo, repo: DocumentRepository) -> None:
        """AR09：两次预读均命中 PENDING，先提交者胜，后提交者返回 None。"""
        repo.create_pending(_pending())

        def competitor() -> None:
            winner = repo.claim_processing(DOC, DocumentStatus.PENDING, SECOND, START)
            assert winner is not None and winner.attempt_id == SECOND

        db.before_update = competitor
        assert repo.claim_processing(DOC, DocumentStatus.PENDING, FIRST, START) is None
        assert db.collection.find_one_and_update.call_count == 2
        assert repo.claim_processing(DOC, DocumentStatus.PENDING, FIRST, LATER) is None
        actual = repo.get_by_id(DOC)
        assert actual is not None and actual.attempt_count == 1 and actual.attempt_id == SECOND

    def test_update_source_and_mineru(self, db: OfflineMongo, repo: DocumentRepository) -> None:
        """AR10：原件键、PDF 任务摘要和更新时间在写入前校验。"""
        _processing(repo, pdf=True)
        with pytest.raises(DocumentError):
            repo.set_original_path(DOC, FIRST, original_key(OTHER, DocumentType.PDF), START)
        key = original_key(DOC, DocumentType.PDF)
        source = repo.set_original_path(DOC, FIRST, key, START)
        assert source is not None and source.original_path == key
        saved = repo.set_mineru_metadata(DOC, FIRST, TASK, LATER)
        assert saved is not None and saved.mineru == TASK and saved.updated_at == LATER
        assert db.row is not None
        assert db.row["mineru"] == {"batch_id": "batch-1", "data_id": "data-1"}
        with pytest.raises(DocumentError):
            repo.set_original_path(DOC, FIRST, key, START)
        assert db.collection.find_one_and_update.call_count == 3
        for call in db.collection.find_one_and_update.call_args_list[1:]:
            guard, change = call.args
            assert guard["status"] == "PROCESSING" and guard["attempt_id"] == FIRST
            assert "$inc" not in change

    def test_wrong_attempt(self, db: OfflineMongo, repo: DocumentRepository) -> None:
        """AR11：错误 attempt 一律无权更新。状态在预读后变化也必须挡住旧写入。"""
        active = _processing(repo)
        key = original_key(DOC, DocumentType.MD)
        assert repo.set_original_path(DOC, SECOND, key, START) is None
        assert repo.set_mineru_metadata(DOC, SECOND, TASK, START) is None
        assert repo.mark_completed(DOC, SECOND, _artifact(), START) is None
        assert repo.mark_failed(DOC, SECOND, ERROR, START) is None
        assert repo.recover_processing(DOC, SECOND, START) is None
        assert repo.get_by_id(DOC) == active
        db.collection.find_one_and_update.assert_called_once()

        def recover_and_retry() -> None:
            assert repo.recover_processing(DOC, FIRST, START) is not None
            assert repo.claim_processing(DOC, DocumentStatus.FAILED, SECOND, START) is not None

        db.before_update = recover_and_retry
        assert repo.mark_failed(DOC, FIRST, ERROR, START) is None
        latest = repo.get_by_id(DOC)
        assert latest is not None and latest.status == DocumentStatus.PROCESSING
        assert latest.attempt_id == SECOND and latest.attempt_count == 2
        assert latest.error is None


class TestOutcome:
    def test_complete_current_artifact(self, db: OfflineMongo, repo: DocumentRepository) -> None:
        """AR12：COMPLETED 要求当前原件及本次产物，不能覆盖已完成记录。"""
        _processing(repo)
        with pytest.raises(DocumentError):
            repo.mark_completed(DOC, FIRST, _artifact(), START)
        with pytest.raises(DocumentError):
            repo.set_mineru_metadata(DOC, FIRST, TASK, START)
        key = original_key(DOC, DocumentType.MD)
        assert repo.set_original_path(DOC, FIRST, key, START) is not None
        with pytest.raises(DocumentError):
            repo.mark_completed(DOC, FIRST, _artifact(2), START)
        assert db.collection.find_one_and_update.call_count == 2

        ready = repo.mark_completed(DOC, FIRST, _artifact(), LATER)
        assert ready is not None and ready.status == DocumentStatus.COMPLETED
        assert ready.artifact == _artifact() and ready.original_path == key
        assert ready.completed_at == ready.updated_at == LATER
        assert ready.error is None and ready.failed_at is None
        assert repo.mark_failed(DOC, FIRST, ERROR, LATER) is None
        assert repo.mark_completed(DOC, FIRST, _artifact(), LATER) is None
        assert repo.claim_processing(DOC, DocumentStatus.FAILED, SECOND, LATER) is None
        assert repo.get_by_id(DOC) == ready

    def test_fail_current_attempt(self, db: OfflineMongo, repo: DocumentRepository) -> None:
        """AR13：允许发布原件前失败，保留本次错误，禁止晚到的成功写入。"""
        _processing(repo)
        failed = repo.mark_failed(DOC, FIRST, ERROR, LATER)
        assert failed is not None and failed.status == DocumentStatus.FAILED
        assert failed.error == ERROR and failed.failed_at == failed.updated_at == LATER
        assert failed.completed_at is None and failed.artifact is None
        assert failed.original_path is None
        guard, _ = db.collection.find_one_and_update.call_args.args
        assert guard["status"] == "PROCESSING" and guard["attempt_id"] == FIRST
        assert repo.mark_completed(DOC, FIRST, _artifact(), LATER) is None
        assert repo.recover_processing(DOC, FIRST, LATER) is None
        assert repo.get_by_id(DOC) == failed

    def test_recover_and_retry(self, db: OfflineMongo, repo: DocumentRepository) -> None:
        """AR14：人工恢复绑定旧身份，重跑换新 ID，保留原件并清空上轮状态。"""
        _processing(repo, pdf=True)
        key = original_key(DOC, DocumentType.PDF)
        repo.set_original_path(DOC, FIRST, key, START)
        repo.set_mineru_metadata(DOC, FIRST, TASK, START)
        failed = repo.recover_processing(DOC, FIRST, LATER)
        assert failed is not None and failed.status == DocumentStatus.FAILED
        assert failed.error is not None and failed.error.code == "DOCUMENT_INTERRUPTED"
        assert failed.mineru == TASK and failed.attempt_id == FIRST
        assert repo.claim_processing(DOC, DocumentStatus.FAILED, FIRST, LATER) is None

        retry = repo.claim_processing(DOC, DocumentStatus.FAILED, SECOND, LATER)
        assert retry is not None and retry.status == DocumentStatus.PROCESSING
        assert retry.attempt_count == 2 and retry.attempt_id == SECOND
        assert retry.original_path == key and retry.started_at == LATER
        assert retry.error is None and retry.failed_at is None and retry.mineru is None
        assert retry.artifact is None and retry.completed_at is None
        guard, change = db.collection.find_one_and_update.call_args.args
        assert guard["status"] == "FAILED" and guard["attempt_id"] == FIRST
        assert guard["attempt_count"] == 1 and change["$inc"] == {"attempt_count": 1}
        assert repo.recover_processing(DOC, FIRST, LATER) is None
        assert repo.mark_completed(DOC, FIRST, _artifact(), LATER) is None
        ready = repo.mark_completed(DOC, SECOND, _artifact(2), LATER)
        assert ready is not None and ready.artifact == _artifact(2)


class TestErrors:
    def test_driver_failures(self, db: OfflineMongo, repo: DocumentRepository) -> None:
        """AR15：区分连接、索引、读、写、提交未知。异常消息不透传驱动原文。"""
        secret = "private-driver-details"

        def check(operation: Callable[[], object], code: str) -> None:
            with pytest.raises(RepositoryError) as exc:
                operation()
            assert exc.value.code == code
            assert secret not in str(exc.value)
            assert exc.value.__cause__ is not None

        db.collection.create_indexes.side_effect = ConnectionFailure(secret)
        check(repo.ensure_indexes, "MONGO_CONNECTION_ERROR")
        db.collection.create_indexes.side_effect = OperationFailure(secret)
        check(lambda: repo.create_pending(_pending()), "MONGO_INDEX_ERROR")
        db.collection.insert_one.assert_not_called()
        db.collection.create_indexes.side_effect = None
        db.collection.find_one.side_effect = OperationFailure(secret)
        check(lambda: repo.get_by_id(DOC), "MONGO_READ_ERROR")
        db.collection.find_one.side_effect = db.find
        db.collection.insert_one.side_effect = OperationFailure(secret)
        check(lambda: repo.create_pending(_pending()), "MONGO_WRITE_ERROR")
        db.collection.insert_one.side_effect = NetworkTimeout(secret)
        check(lambda: repo.create_pending(_pending()), "MONGO_STATE_UNKNOWN")
        db.collection.insert_one.side_effect = db.insert
        _processing(repo)
        repo.set_original_path(DOC, FIRST, original_key(DOC, DocumentType.MD), START)
        db.collection.find_one_and_update.side_effect = WriteConcernError(secret)
        check(lambda: repo.mark_failed(DOC, FIRST, ERROR, LATER), "MONGO_STATE_UNKNOWN")

        def commit_then_disconnect(*args: Any, **kwargs: Any) -> None:
            assert db.modify(*args, **kwargs) is not None
            raise NetworkTimeout(secret)

        db.collection.find_one_and_update.side_effect = commit_then_disconnect
        check(lambda: repo.mark_completed(DOC, FIRST, _artifact(), LATER), "MONGO_STATE_UNKNOWN")
        actual = repo.get_by_id(DOC)
        assert actual is not None and actual.status == DocumentStatus.COMPLETED
        assert actual.error is None and actual.artifact == _artifact()

    def test_invalid_database_record(self, db: OfflineMongo, repo: DocumentRepository) -> None:
        """AR16：损坏的持久化记录不可视作未命中，写后响应损坏则状态未知。"""
        pending = repo.create_pending(_pending())
        valid = _bson(pending.model_dump(mode="python", by_alias=True))
        for patch in (
            {"_id": "invalid"},
            {"created_at": START.isoformat()},
            {"status": "COMPLETED"},
            {"attempt_count": -1},
            {"raw_text": "private-content"},
        ):
            db.collection.find_one.side_effect = None
            db.collection.find_one.return_value = {**valid, **patch}
            with pytest.raises(RepositoryError) as exc:
                repo.get_by_id(DOC)
            assert exc.value.code == "MONGO_READ_ERROR"
            assert "private-content" not in str(exc.value)
        for field in ("_id", "status", "attempt_count"):
            db.collection.find_one.return_value = {k: v for k, v in valid.items() if k != field}
            with pytest.raises(RepositoryError, match="记录不合法"):
                repo.claim_processing(DOC, DocumentStatus.PENDING, FIRST, START)
        db.collection.find_one_and_update.assert_not_called()

        db.collection.find_one.side_effect = db.find
        db.collection.find_one_and_update.side_effect = None
        db.collection.find_one_and_update.return_value = {"_id": DOC, "status": "PROCESSING"}
        with pytest.raises(RepositoryError) as exc:
            repo.claim_processing(DOC, DocumentStatus.PENDING, FIRST, START)
        assert exc.value.code == "MONGO_STATE_UNKNOWN"
