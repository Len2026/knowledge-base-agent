"""AI01–AI20：真实导入服务、存储、解析器与 MongoDocumentRepository，替换数据库和 HTTP。"""

import hashlib
import json
import logging
import socket
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path, PureWindowsPath
from typing import Any
from unittest.mock import MagicMock, Mock
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import httpx
import pytest
from bson import BSON
from bson.codec_options import CodecOptions
from pydantic import SecretStr
from pymongo import MongoClient, ReturnDocument
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError, NetworkTimeout
from pymongo.write_concern import WriteConcern

from knowledge_base_agent.config.settings import MinerUSettings
from knowledge_base_agent.core.exceptions import RepositoryError, StorageError
from knowledge_base_agent.documents.import_service import DocumentImportService
from knowledge_base_agent.documents.models import (
    ContentFormat,
    DocumentManifest,
    DocumentRecord,
    DocumentStatus,
    DocumentType,
    ImportOutcome,
    ImportResult,
    ParserType,
    attempt_key,
    original_key,
)
from knowledge_base_agent.documents.parsers.mineru_parser import MinerUParser
from knowledge_base_agent.documents.parsers.text_parser import TextParser
from knowledge_base_agent.documents.protocol import DocumentParser
from knowledge_base_agent.documents.repository import MongoDocumentRepository
from knowledge_base_agent.documents.storage import LocalStorage
from knowledge_base_agent.integrations.mineru.client import MinerUClient

USER = "default_user"
PDF = b"%PDF-1.7\nsynthetic data\n%%EOF"
SECRET = "secret-not-for-business-records"
UPLOAD = f"https://mineru.oss-cn-shanghai.aliyuncs.com/api-upload/a?sig={SECRET}"
DOWNLOAD = f"https://cdn-mineru.openxlab.org.cn/pdf/a.zip?sig={SECRET}"
Row = dict[str, Any]
CODEC: CodecOptions[Row] = CodecOptions(tz_aware=True, tzinfo=UTC)


def _bson(row: Row) -> Row:
    return BSON.encode(row).decode(codec_options=CODEC)


class _Database:
    """按实际仓储使用的等值条件和更新操作模拟多条记录，支持确定性插入竞争。"""

    def __init__(self) -> None:
        self.rows: dict[str, Row] = {}
        self.client = MagicMock(spec=MongoClient)
        self.collection = MagicMock(spec=Collection)
        self.client.get_database.return_value.get_collection.return_value = self.collection
        self.collection.codec_options = CODEC
        self.collection.write_concern = WriteConcern()
        self.collection.insert_one.side_effect = self.insert
        self.collection.find_one.side_effect = self.find
        self.collection.find_one_and_update.side_effect = self.update
        self.before_insert: Callable[[], None] | None = None
        self.before_update: Callable[[], None] | None = None

    def find(self, query: Row) -> Row | None:
        for row in self.rows.values():
            if all(row.get(k) == v for k, v in query.items()):
                return _bson(row)
        return None

    def insert(self, row: Row) -> None:
        if self.before_insert is not None:
            hook, self.before_insert = self.before_insert, None
            hook()
        key = {k: row[k] for k in ("user_id", "file_type", "file_sha256")}
        if row["_id"] in self.rows or self.find(key) is not None:
            raise DuplicateKeyError("duplicate")
        self.rows[row["_id"]] = _bson(row)

    def update(self, query: Row, update: Row, *, upsert: bool, return_document: bool) -> Row | None:
        assert not upsert and return_document == ReturnDocument.AFTER
        if self.before_update is not None:
            hook, self.before_update = self.before_update, None
            hook()
        row = self.find(query)
        if row is None:
            return None
        row.update(update["$set"])
        for key, value in update.get("$inc", {}).items():
            row[key] += value
        self.rows[row["_id"]] = _bson(row)
        return _bson(row)


class _Project:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.db = _Database()
        self.repo = MongoDocumentRepository(self.db.client, "offline", user_id=USER)
        self.storage = LocalStorage(root / "本地 数据")
        self.text = TextParser()
        self.service = self.build()

    def build(self, pdf: DocumentParser | None = None) -> DocumentImportService:
        return DocumentImportService(
            user_id=USER,
            repository=self.repo,
            storage=self.storage,
            text_parser=self.text,
            pdf_parser=pdf,
        )

    def file(self, name: str = "知识 笔记.md", data: bytes = b"# Hello\n") -> Path:
        path = self.root / name
        path.write_bytes(data)
        return path

    def one(self) -> DocumentRecord:
        (row,) = self.db.rows.values()
        return DocumentRecord.model_validate(row)

    def seed(self, path: Path, *, active: bool = False) -> DocumentRecord:
        """预置已建档的 MD，或模拟导入进程已经取得执行资格。"""
        now = datetime.now(UTC)
        row = self.repo.create_pending(
            DocumentRecord(
                _id=str(uuid4()),
                user_id=USER,
                file_name=path.name,
                file_type=DocumentType.MD,
                file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                file_size_bytes=path.stat().st_size,
                parser=ParserType.MARKDOWN,
                created_at=now,
                updated_at=now,
            )
        )
        if not active:
            return row
        claimed = self.repo.claim_processing(row.document_id, row.status, str(uuid4()), now)
        assert claimed is not None
        return claimed

    def manifest(self, result: ImportResult) -> DocumentManifest:
        assert result.artifact_path is not None
        path = self.storage.resolve_path(result.artifact_path)
        return DocumentManifest.model_validate_json(path.read_bytes())


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Project]:
    monkeypatch.setattr(socket.socket, "connect", Mock(side_effect=AssertionError("禁止外部请求")))
    instance = _Project(tmp_path)
    yield instance
    operations = instance.storage.root / "tmp"
    assert not operations.exists() or not any(operations.iterdir())


def _failed(result: ImportResult, code: str, status: DocumentStatus | None = None) -> None:
    assert result.outcome == ImportOutcome.FAILED and result.error_code == code
    assert result.status == status and result.artifact_path is None
    assert SECRET not in result.model_dump_json()


def _pdf_zip(*, unsafe: bool = False) -> bytes:
    data = BytesIO()
    with ZipFile(data, "w", compression=ZIP_DEFLATED) as archive:
        body = b"# PDF\r\n" if unsafe else b"# PDF\r\n![img](images/test.png)\r\n"
        archive.writestr("full.md", body)
        archive.writestr("layout.json", b'{"pdf_info":[{"page_idx":0}]}')
        archive.writestr("images/test.png", b"mock-image")
    raw = data.getvalue()
    if unsafe:
        # 写入阶段在 Windows 会归一化分隔符。在已写好的两个 ZIP 文件名位置等长替换。
        assert raw.count(b"images/test.png") == 2
        raw = raw.replace(b"images/test.png", b"images\\test.png")
        assert raw.count(b"images\\test.png") == 2
    return raw


class _MinerU:
    """仅在传输边界替换远程 API，检查 PUT 之前已保存任务身份。"""

    def __init__(self, project: _Project) -> None:
        self.project = project
        self.methods: list[str] = []
        self.unsafe = False
        self.data_id = ""

    def client(self, token: str = SECRET) -> MinerUClient:
        return MinerUClient(
            MinerUSettings(api_token=SecretStr(token)),
            transport=httpx.MockTransport(self.respond),
        )

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.methods.append(request.method)
        if request.method == "POST":
            self.data_id = json.loads(request.content)["files"][0]["data_id"]
            return httpx.Response(
                200, json={"code": 0, "data": {"batch_id": "batch-1", "file_urls": [UPLOAD]}}
            )
        if request.method == "PUT":
            record = self.project.one()
            assert record.status == DocumentStatus.PROCESSING
            assert record.mineru is not None and record.mineru.batch_id == "batch-1"
            assert (
                record.mineru.data_id
                == self.data_id
                == f"{record.document_id}-{record.attempt_count}"
            )
            assert request.content == PDF and "authorization" not in request.headers
            return httpx.Response(200)
        if request.url.host == "mineru.net":
            task = {"state": "done", "data_id": self.data_id, "full_zip_url": DOWNLOAD}
            return httpx.Response(
                200, json={"code": 0, "data": {"batch_id": "batch-1", "extract_result": [task]}}
            )
        assert str(request.url) == DOWNLOAD and "authorization" not in request.headers
        return httpx.Response(200, content=_pdf_zip(unsafe=self.unsafe))


class TestSuccess:
    def test_markdown(self, project: _Project) -> None:
        """AI01：中文、空格、大小写后缀、原件字节、UTC 和正斜杠路径。"""
        raw = "\ufeff# 文档\r\n正文\r".encode()
        source = project.file("笔记 01.MD", raw)
        result = project.service.import_file(source)
        row = project.one()
        assert result.outcome == ImportOutcome.IMPORTED
        assert row.status == result.status == DocumentStatus.COMPLETED
        assert result.document_id == row.document_id
        assert row.attempt_count == 1 and row.attempt_id is not None
        assert row.file_sha256 == hashlib.sha256(raw).hexdigest()
        assert row.file_size_bytes == len(raw)
        assert row.original_path == original_key(row.document_id, DocumentType.MD)
        assert project.storage.resolve_path(row.original_path).read_bytes() == raw
        assert row.artifact is not None and result.artifact_path == row.artifact.manifest_path
        assert result.artifact_path == f"{attempt_key(row.document_id, 1)}/manifest.json"
        for key in (row.original_path, row.artifact.content_path, result.artifact_path):
            assert "\\" not in key and not PureWindowsPath(key).drive
            assert PureWindowsPath(key).as_posix() == key
        manifest = project.manifest(result)
        assert manifest.user_id == USER and manifest.created_at.tzinfo is UTC
        assert manifest.source.file_name == source.name
        assert manifest.parser.name == ParserType.MARKDOWN and manifest.schema_version == 1
        assert (
            project.storage.resolve_path(row.artifact.content_path).read_bytes()
            == "# 文档\n正文\n".encode()
        )
        assert project.storage.validate_artifacts(row.original_path, row.artifact) == manifest
        assert source.read_bytes() == raw

    def test_plain_text(self, project: _Project) -> None:
        """AI02：TXT 保留 plain_text 语义，不解析 Markdown 标题。"""
        result = project.service.import_file(project.file("plain.TXT", b"  # raw\r\n"))
        assert result.outcome == ImportOutcome.IMPORTED and result.parser == ParserType.TEXT
        manifest = project.manifest(result)
        assert manifest.content.format == ContentFormat.PLAIN_TEXT
        assert manifest.content.char_count == len("  # raw\n")
        assert manifest.content.page_count is None and project.one().mineru is None

    def test_pdf(self, project: _Project) -> None:
        """AI03：实际客户端和解析器使用 MockTransport，观察者先持久化，后上传。"""
        remote = _MinerU(project)
        with remote.client() as client:
            service = project.build(MinerUParser(client))
            result = service.import_file(project.file("说明.PDF", PDF), allow_remote_pdf=True)
        assert result.outcome == ImportOutcome.IMPORTED and result.parser == ParserType.MINERU
        assert remote.methods == ["POST", "PUT", "GET", "GET"]
        row = project.one()
        assert row.mineru is not None and row.mineru.data_id == remote.data_id
        assert row.artifact is not None and row.artifact.page_count == 1
        manifest = project.manifest(result)
        assert manifest.assets[0].path == "images/test.png"
        assert manifest.optional_artifacts.layout_path == "layout.json"
        assert manifest.parser.model_version == "vlm"
        for value in (row, manifest, result):
            assert SECRET not in value.model_dump_json()


class TestDuplicates:
    def test_identical_file(self, project: _Project) -> None:
        """AI04：有效重复只校验既有产物，不创建新执行目录。"""
        source = project.file()
        first = project.service.import_file(source)
        before = project.one()
        result = project.service.import_file(source)
        assert result.outcome == ImportOutcome.SKIPPED_DUPLICATE
        assert result.artifact_path == first.artifact_path and project.one() == before
        assert result.attempt_count == 1
        assert not project.storage.resolve_path(attempt_key(before.document_id, 2)).exists()

    def test_renamed_file(self, project: _Project) -> None:
        """AI05：不同文件名但字节与类型相同，保留首次建档元数据。"""
        first = project.service.import_file(project.file("a.md"))
        other = project.service.import_file(project.file("b.MD"))
        assert other.outcome == ImportOutcome.SKIPPED_DUPLICATE
        assert other.document_id == first.document_id
        assert other.file_name == project.one().file_name == "a.md"
        assert project.manifest(other).source.file_name == "a.md"

    def test_same_name_different_bytes(self, project: _Project) -> None:
        """AI06：原始字节不同即使规范化后相同，也建立不同文档。"""
        one = project.service.import_file(project.file(data=b"abc\n"))
        two = project.service.import_file(project.file(data=b"abc\r\n"))
        assert one.outcome == two.outcome == ImportOutcome.IMPORTED
        assert one.document_id != two.document_id and len(project.db.rows) == 2
        assert project.manifest(one).content.sha256 == project.manifest(two).content.sha256
        assert project.manifest(one).source.file_sha256 != project.manifest(two).source.file_sha256

    def test_same_bytes_different_type(self, project: _Project) -> None:
        """AI07：相同字节的 MD 和 TXT 由文件类型隔离。"""
        one = project.service.import_file(project.file("same.md"))
        two = project.service.import_file(project.file("same.txt"))
        assert one.document_id != two.document_id and len(project.db.rows) == 2
        assert one.parser == ParserType.MARKDOWN and two.parser == ParserType.TEXT
        assert project.manifest(one).source.file_sha256 == project.manifest(two).source.file_sha256


class TestStates:
    def test_resume_pending(self, project: _Project) -> None:
        """AI08：接手 PENDING，沿用原 ID 和首次文件名。"""
        pending = project.seed(project.file("first.md"))
        source = project.file("renamed.md")
        _failed(
            project.service.import_file(source, retry_failed=True),
            "DOCUMENT_STATE_CONFLICT",
            DocumentStatus.PENDING,
        )
        assert project.one() == pending
        result = project.service.import_file(source)
        assert result.outcome == ImportOutcome.IMPORTED
        assert result.document_id == pending.document_id and result.attempt_count == 1
        assert project.manifest(result).source.file_name == pending.file_name

    def test_processing_conflict(self, project: _Project) -> None:
        """AI09：普通导入和失败重跑都不能抢占 PROCESSING。"""
        path = project.file()
        before = project.seed(path, active=True)
        for retry in (False, True):
            result = project.service.import_file(path, retry_failed=retry)
            _failed(result, "DOCUMENT_STATE_CONFLICT", DocumentStatus.PROCESSING)
            assert result.document_id == before.document_id and project.one() == before
        assert not (project.storage.root / "documents").exists()

    def test_retry_required(self, project: _Project) -> None:
        """AI10：默认拒绝重跑，保留第一次失败的原因。"""
        source = project.file(data=b"\xff")
        _failed(
            project.service.import_file(source), "DOCUMENT_ENCODING_ERROR", DocumentStatus.FAILED
        )
        first = project.one()
        result = project.service.import_file(source)
        _failed(result, "DOCUMENT_RETRY_REQUIRED", DocumentStatus.FAILED)
        assert result.attempt_count == 1 and first == project.one()
        assert first.error is not None and first.error.code == "DOCUMENT_ENCODING_ERROR"
        # 即使路径不变，若已修改原始字节，重跑选项也不能隐式创建另一份记录。
        other = project.file(data=b"new")
        _failed(project.service.import_file(other, retry_failed=True), "DOCUMENT_STATE_CONFLICT")
        assert project.one() == first

    def test_retry_pdf(self, project: _Project) -> None:
        """AI11：损坏的 ZIP 触发失败，显式重跑要求重新授权，复用原件，更新任务身份。"""
        remote = _MinerU(project)
        remote.unsafe = True
        source = project.file("first.pdf", PDF)
        with remote.client() as client:
            service = project.build(MinerUParser(client))
            _failed(
                service.import_file(source, allow_remote_pdf=True),
                "MINERU_ARCHIVE_INVALID",
                DocumentStatus.FAILED,
            )
            before = project.one()
            assert before.mineru is not None and before.original_path is not None
            _failed(
                service.import_file(source, retry_failed=True),
                "DOCUMENT_REMOTE_CONSENT_REQUIRED",
                DocumentStatus.FAILED,
            )
            assert project.one() == before
            remote.unsafe = False
            result = service.import_file(
                project.file("retry.pdf", PDF), retry_failed=True, allow_remote_pdf=True
            )
        after = project.one()
        assert result.outcome == ImportOutcome.IMPORTED and result.attempt_count == 2
        assert after.document_id == before.document_id and before.attempt_id != after.attempt_id
        assert after.original_path == before.original_path and after.error is None
        assert after.mineru is not None and after.mineru.data_id != before.mineru.data_id
        assert project.manifest(result).source.file_name == "first.pdf"
        assert not project.storage.resolve_path(attempt_key(after.document_id, 1)).exists()
        assert remote.methods == ["POST", "PUT", "GET", "GET"] * 2


class TestFailures:
    def test_original_failure(self, project: _Project, monkeypatch: pytest.MonkeyPatch) -> None:
        """AI12：区分快照前失败与已取得执行资格后的原件发布失败。"""
        _failed(project.service.import_file(project.root / "missing.md"), "DOCUMENT_NOT_FOUND")
        _failed(project.service.import_file(project.file("empty.txt", b"")), "DOCUMENT_EMPTY")
        _failed(project.service.import_file(project.file("bad.pdf")), "DOCUMENT_INVALID_PDF")
        assert not project.db.rows
        fail = Mock(side_effect=StorageError(SECRET, code="STORAGE_WRITE_ERROR"))
        monkeypatch.setattr(project.storage, "publish_original", fail)
        result = project.service.import_file(project.file())
        _failed(result, "STORAGE_WRITE_ERROR", DocumentStatus.FAILED)
        row = project.one()
        assert row.original_path is None and row.artifact is None and row.error is not None
        assert row.error.code == result.error_code and SECRET not in row.model_dump_json()
        fail.assert_called_once()

    def test_parser_failure(self, project: _Project, monkeypatch: pytest.MonkeyPatch) -> None:
        """AI13：保留完整原件，清除解析器已写入的暂存文件，不泄露异常详情。"""

        def fail(original: Path, context: object, output: Path, **kwargs: Any) -> None:
            (output / "content.md").write_bytes(b"partial")
            raise StorageError(SECRET, code="STORAGE_READ_ERROR")

        monkeypatch.setattr(project.text, "parse", fail)
        source = project.file()
        result = project.service.import_file(source)
        _failed(result, "STORAGE_READ_ERROR", DocumentStatus.FAILED)
        row = project.one()
        assert row.original_path is not None and row.artifact is None
        assert project.storage.resolve_path(row.original_path).read_bytes() == source.read_bytes()
        assert not project.storage.resolve_path(attempt_key(row.document_id, 1)).exists()
        assert SECRET not in row.model_dump_json()

    def test_bad_publication(self, project: _Project, monkeypatch: pytest.MonkeyPatch) -> None:
        """AI14：发布后正文损坏不能提交。第二次成功时旧目录仍保持原样。"""
        publish = project.storage.publish_attempt

        def corrupt(operation: str, doc: str, number: int) -> str:
            key = publish(operation, doc, number)
            project.storage.resolve_path(key).with_name("content.md").write_bytes(b"broken")
            return key

        source = project.file()
        with monkeypatch.context() as patch:
            patch.setattr(project.storage, "publish_attempt", corrupt)
            result = project.service.import_file(source)
        _failed(result, "DOCUMENT_ARTIFACT_INVALID", DocumentStatus.FAILED)
        first = project.one()
        assert first.artifact is None and first.completed_at is None
        second = project.service.import_file(source, retry_failed=True)
        assert second.outcome == ImportOutcome.IMPORTED and second.attempt_count == 2
        assert second.artifact_path == f"{attempt_key(first.document_id, 2)}/manifest.json"
        previous = project.storage.resolve_path(attempt_key(first.document_id, 1))
        assert (previous / "content.md").read_bytes() == b"broken"

    def test_unknown_commit(self, project: _Project, monkeypatch: pytest.MonkeyPatch) -> None:
        """AI15：响应丢失只回查一次，覆盖已提交、尚未提交以及回查本身失败。"""
        db = project.db
        mode = "saved"
        reads = Mock(wraps=project.repo.get_by_id)

        def lose_response(query: Row, update: Row, **options: Any) -> Row | None:
            if update["$set"].get("status") != DocumentStatus.COMPLETED:
                return db.update(query, update, **options)
            if mode != "unconfirmed":
                assert db.update(query, update, **options) is not None
            reads.reset_mock()
            if mode == "unreadable":
                reads.side_effect = RepositoryError(SECRET, code="MONGO_READ_ERROR")
            raise NetworkTimeout(SECRET)

        db.collection.find_one_and_update.side_effect = lose_response
        monkeypatch.setattr(project.repo, "get_by_id", reads)
        fail = Mock(wraps=project.repo.mark_failed)
        monkeypatch.setattr(project.repo, "mark_failed", fail)
        for mode in ("saved", "unconfirmed", "unreadable"):
            source = project.file(data=mode.encode())
            result = project.service.import_file(source)
            assert result.document_id is not None
            reads.assert_called_once_with(result.document_id)
            reads.side_effect = None
            row = db.rows[result.document_id]
            if mode == "saved":
                assert result.outcome == ImportOutcome.IMPORTED
            else:
                _failed(result, "MONGO_STATE_UNKNOWN")
                assert result.attempt_count is None
            if mode == "unconfirmed":
                assert row["status"] == DocumentStatus.PROCESSING
                assert row["artifact"] is None
            else:
                assert row["status"] == DocumentStatus.COMPLETED
                assert (
                    project.service.import_file(source).outcome == ImportOutcome.SKIPPED_DUPLICATE
                )
            assert project.storage.resolve_path(attempt_key(result.document_id, 1)).is_dir()
        fail.assert_not_called()


class TestIntegrity:
    def test_corrupt_completed(self, project: _Project) -> None:
        """AI16：记录仍为 COMPLETED 时，原件、正文、清单身份任一不符均拒绝跳过。"""
        source = project.file()
        result = project.service.import_file(source)
        assert result.outcome == ImportOutcome.IMPORTED
        before = project.one()
        assert before.artifact is not None and before.original_path is not None
        path = project.storage.resolve_path(before.artifact.manifest_path)
        raw = path.read_bytes()
        content = path.with_name("content.md")
        original = project.storage.resolve_path(before.original_path)
        changed = json.loads(raw)
        changed["user_id"] = "another-user"
        renamed = json.loads(raw)
        renamed["source"]["file_name"] = "other.md"
        for target, payload in (
            (path, json.dumps(changed).encode()),
            (path, json.dumps(renamed).encode()),
            (original, b"changed"),
            (content, b"tampered"),
            (path, None),
        ):
            old = target.read_bytes()
            if payload is None:
                target.unlink()
            else:
                target.write_bytes(payload)
            invalid = project.service.import_file(source)
            _failed(invalid, "DOCUMENT_ARTIFACT_INVALID", DocumentStatus.COMPLETED)
            assert project.one() == before
            target.write_bytes(old)
        assert project.service.import_file(source).outcome == ImportOutcome.SKIPPED_DUPLICATE

    def test_pdf_consent(self, project: _Project) -> None:
        """AI17：新 PDF 先授权，缺 Token 不发请求，有效重复件无需解析器和授权。"""
        source = project.file("new.pdf", PDF)
        remote = _MinerU(project)
        with remote.client() as client:
            service = project.build(MinerUParser(client))
            _failed(service.import_file(source), "DOCUMENT_REMOTE_CONSENT_REQUIRED")
            _failed(
                project.service.import_file(source, allow_remote_pdf=True), "INVALID_MINERU_CONFIG"
            )
            assert not project.db.rows and not remote.methods
            ready = service.import_file(source, allow_remote_pdf=True)
        repeat = project.service.import_file(source)
        assert repeat.outcome == ImportOutcome.SKIPPED_DUPLICATE
        assert (
            repeat.document_id == ready.document_id and repeat.artifact_path == ready.artifact_path
        )
        with remote.client(token="") as client:
            missing = project.build(MinerUParser(client))
            result = missing.import_file(
                project.file("other.pdf", PDF + b"\n"), allow_remote_pdf=True
            )
        _failed(result, "MINERU_AUTH_ERROR", DocumentStatus.FAILED)
        assert remote.methods == ["POST", "PUT", "GET", "GET"]


class TestRecovery:
    def test_recover_then_retry(self, project: _Project) -> None:
        """AI18：人工恢复只结束旧执行，另行重跑才产生新身份。"""
        source = project.file()
        service = project.service
        _failed(service.import_file(source, recover_processing=True), "DOCUMENT_STATE_CONFLICT")
        assert not project.db.rows
        active = project.seed(source, active=True)
        _failed(
            service.import_file(source, retry_failed=True, recover_processing=True),
            "DOCUMENT_STATE_CONFLICT",
        )
        assert project.one() == active
        recovered = service.import_file(source, recover_processing=True)
        _failed(recovered, "DOCUMENT_INTERRUPTED", DocumentStatus.FAILED)
        stopped = project.one()
        assert stopped.attempt_id == active.attempt_id and stopped.attempt_count == 1
        assert stopped.error is not None and stopped.error.code == "DOCUMENT_INTERRUPTED"
        assert stopped.original_path is None and stopped.artifact is None
        _failed(
            service.import_file(source, recover_processing=True),
            "DOCUMENT_STATE_CONFLICT",
            DocumentStatus.FAILED,
        )
        _failed(service.import_file(source), "DOCUMENT_RETRY_REQUIRED", DocumentStatus.FAILED)
        done = service.import_file(source, retry_failed=True)
        assert done.outcome == ImportOutcome.IMPORTED and done.attempt_count == 2
        assert project.one().attempt_id != active.attempt_id
        assert project.one().document_id == active.document_id

    def test_concurrent_ownership(self, project: _Project, monkeypatch: pytest.MonkeyPatch) -> None:
        """AI19：分别在建档、领取、PDF 任务登记三个位置插入竞争者。"""
        service = project.service
        winners: list[ImportResult] = []
        first = project.file("first.md")
        project.db.before_insert = lambda: winners.append(service.import_file(first))
        duplicate = service.import_file(first)
        assert duplicate.outcome == ImportOutcome.SKIPPED_DUPLICATE
        assert winners[0].outcome == ImportOutcome.IMPORTED
        assert duplicate.document_id == winners[0].document_id and len(project.db.rows) == 1

        second = project.file("next.md", b"second")
        project.db.before_update = lambda: winners.append(service.import_file(second))
        loser = service.import_file(second)
        _failed(loser, "DOCUMENT_STATE_CONFLICT")
        assert winners[1].outcome == ImportOutcome.IMPORTED
        assert winners[1].document_id == loser.document_id and len(project.db.rows) == 2
        assert all(row["attempt_count"] == 1 for row in project.db.rows.values())

        # POST 后旧执行已被人工终止。观察者必须阻止 PUT 和任何旧身份的补写。
        pdf = project.file("race.pdf", PDF)
        remote = _MinerU(project)
        save = project.repo.set_mineru_metadata

        def preempt(*args: Any, **kwargs: Any) -> DocumentRecord | None:
            stopped = service.import_file(pdf, recover_processing=True)
            _failed(stopped, "DOCUMENT_INTERRUPTED", DocumentStatus.FAILED)
            return save(*args, **kwargs)

        monkeypatch.setattr(project.repo, "set_mineru_metadata", preempt)
        fail = Mock(wraps=project.repo.mark_failed)
        monkeypatch.setattr(project.repo, "mark_failed", fail)
        with remote.client() as client:
            result = project.build(MinerUParser(client)).import_file(pdf, allow_remote_pdf=True)
        _failed(result, "DOCUMENT_STATE_CONFLICT")
        assert result.document_id is not None and remote.methods == ["POST"]
        row = project.repo.get_by_id(result.document_id)
        assert row is not None and row.mineru is None and row.error is not None
        assert row.error.code == "DOCUMENT_INTERRUPTED"
        fail.assert_called_once()  # 仅人工恢复。

    def test_interrupt_and_cleanup(
        self, project: _Project, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """AI20：中断与程序错误向外传播；清理失败不可掩盖主异常或改写成功结果。"""
        cleanup = project.storage.cleanup

        def noisy_cleanup(operation: str) -> None:
            cleanup(operation)
            raise StorageError(SECRET, code="STORAGE_WRITE_ERROR")

        monkeypatch.setattr(logging.getLogger("knowledge_base_agent"), "propagate", True)
        caplog.set_level(logging.WARNING, logger="knowledge_base_agent.documents.import_service")
        monkeypatch.setattr(project.storage, "cleanup", noisy_cleanup)
        source = project.file()
        with monkeypatch.context() as patch:
            patch.setattr(project.text, "parse", Mock(side_effect=KeyboardInterrupt()))
            with pytest.raises(KeyboardInterrupt):
                project.service.import_file(source)
            first = project.one()
            assert first.status == DocumentStatus.FAILED and first.error is not None
            assert first.error.code == "DOCUMENT_INTERRUPTED"
            patch.setattr(project.text, "parse", Mock(side_effect=RuntimeError(SECRET)))
            with pytest.raises(RuntimeError, match=SECRET):
                project.service.import_file(source, retry_failed=True)
        second = project.one()
        assert second.status == DocumentStatus.FAILED and second.error is not None
        assert second.error.code == "DOCUMENT_INTERNAL_ERROR" and second.attempt_count == 2
        assert SECRET not in second.model_dump_json()
        result = project.service.import_file(source, retry_failed=True)
        assert result.outcome == ImportOutcome.IMPORTED and result.attempt_count == 3
        assert caplog.text.count("导入临时目录清理失败") == 3 and SECRET not in caplog.text
