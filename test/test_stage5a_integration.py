"""阶段 5A 集成验收。保留 CLI、配置、仓储和文件系统，只替换集合操作与 HTTP 传输。"""

import hashlib
import json
import socket
import subprocess
import sys
from collections.abc import Callable, Iterator
from datetime import UTC
from io import BytesIO
from pathlib import Path, PureWindowsPath
from typing import Any
from unittest.mock import Mock
from zipfile import ZIP_DEFLATED, ZipFile

import httpx
import pytest
from bson import BSON
from bson.codec_options import CodecOptions
from pymongo import ReturnDocument
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from knowledge_base_agent.config import settings
from knowledge_base_agent.documents.models import (
    ContentFormat,
    DocumentArtifact,
    DocumentManifest,
    DocumentRecord,
    DocumentStatus,
    ImportOutcome,
    ImportResult,
    ParserType,
    attempt_key,
    original_key,
)
from knowledge_base_agent.documents.storage import LocalStorage
from scripts import import_document as cli

_ROOT = Path(__file__).resolve().parents[1]
_USER = "stage5a-user"
_DB = "stage5a_offline"
_TOKEN = "stage5a-private-marker"
_PDF = b"%PDF-1.7\nfixture\n%%EOF"
_IMAGE = b"offline-image"
_PUT = f"https://mineru.oss-cn-shanghai.aliyuncs.com/api-upload/si?sig={_TOKEN}"
_GET = f"https://cdn-mineru.openxlab.org.cn/pdf/si.zip?sig={_TOKEN}"
_ALLOW = "--allow-remote-pdf"
_RETRY = "--retry-failed"
Row = dict[str, Any]
_CODEC: CodecOptions[Row] = CodecOptions(tz_aware=True, tzinfo=UTC)


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _copy(row: Row) -> Row:
    return BSON.encode(row).decode(codec_options=_CODEC)


class _Documents:
    """只实现当前仓储用到的操作。每次 CLI 调用创建新客户端，共享同一组业务数据。"""

    def __init__(self, storage: LocalStorage) -> None:
        self.storage = storage
        self.rows: dict[str, Row] = {}
        self.indexes: set[str] = set()
        self.writes: list[str] = []
        self.ready: list[str] = []
        self.after_claim: Callable[[], None] | None = None

    def create_indexes(self, indexes: list[Any]) -> list[str]:
        definitions = [index.document for index in indexes]
        unique = next(item for item in definitions if item.get("unique"))
        assert list(unique["key"]) == ["user_id", "file_type", "file_sha256"]
        self.indexes.update(item["name"] for item in definitions)
        return sorted(self.indexes)

    def find(self, query: Row) -> Row | None:
        assert query["user_id"] == _USER
        for row in self.rows.values():
            if all(row.get(key) == value for key, value in query.items()):
                return _copy(row)
        return None

    def insert(self, row: Row) -> None:
        assert "uq_documents_fingerprint" in self.indexes
        assert row["status"] == "PENDING" and row["attempt_count"] == 0
        identity = {key: row[key] for key in ("user_id", "file_type", "file_sha256")}
        if row["_id"] in self.rows or self.find(identity):
            raise DuplicateKeyError("duplicate")
        self.rows[row["_id"]] = _copy(row)
        self.writes.append("PENDING")

    def update(self, query: Row, update: Row, *, upsert: bool, return_document: bool) -> Row | None:
        assert not upsert and return_document == ReturnDocument.AFTER
        assert {"_id", "user_id", "status", "attempt_count", "attempt_id"} <= query.keys()
        row = self.find(query)
        if row is None:
            return None
        changes = update["$set"]
        row.update(changes)
        for key, value in update.get("$inc", {}).items():
            row[key] += value
        if changes.get("status") == "COMPLETED":
            # 在模拟数据库提交之前，直接检查正式目录已经完整可读。
            artifact = DocumentArtifact.model_validate(row["artifact"])
            manifest = self.storage.validate_artifacts(row["original_path"], artifact)
            assert manifest.document_id == row["_id"] and manifest.user_id == row["user_id"]
            assert manifest.attempt_count == row["attempt_count"]
            self.ready.append(artifact.manifest_path)
        saved = _copy(row)
        self.rows[row["_id"]] = saved
        self.writes.append(saved["status"])
        if "attempt_id" in changes and self.after_claim is not None:
            hook, self.after_claim = self.after_claim, None
            hook()
        return _copy(saved)

    def one(self) -> DocumentRecord:
        (row,) = self.rows.values()
        return DocumentRecord.model_validate(row)


def _zip(unsafe: bool) -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("result/full.md", "# 报告\r\n![图](images/page.png)\r\n".encode())
        archive.writestr("result/doc_content_list.json", b'[{"type":"text","page_idx":0}]')
        archive.writestr("result/layout.json", b'{"pdf_info":[{"page_idx":0},{"page_idx":1}]}')
        archive.writestr("result/images/page.png", _IMAGE)
        if unsafe:
            archive.writestr("images/evil", b"x")
    raw = buffer.getvalue()
    if unsafe:
        # Windows 的 writestr 会规范化分隔符，在本地文件头和中央目录里等长替换。
        assert raw.count(b"images/evil") == 2
        raw = raw.replace(b"images/evil", b"images\\evil")
        with ZipFile(BytesIO(raw)) as check:
            assert check.infolist()[-1].orig_filename == r"images\evil"
    return raw


class _MinerU:
    def __init__(self, db: _Documents) -> None:
        self.db = db
        self.calls: list[str] = []
        self.ids: list[str] = []
        self.fail = False
        self.unsafe = False

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request.method)
        api = request.url.host == "mineru.net"
        if api:
            assert request.headers["Authorization"] == f"Bearer {_TOKEN}"
        else:
            assert "Authorization" not in request.headers
        record = self.db.one()
        assert record.status == DocumentStatus.PROCESSING
        if request.method == "POST":
            assert api and request.url.path.endswith("/file-urls/batch")
            file = json.loads(request.read())["files"][0]
            assert file["name"] == "source.pdf" and record.mineru is None
            assert file["data_id"] == f"{record.document_id}-{record.attempt_count}"
            self.ids.append(file["data_id"])
            data = {"batch_id": f"batch-{len(self.ids)}", "file_urls": [_PUT]}
            return httpx.Response(200, json={"code": 0, "data": data})
        task = record.mineru
        assert task is not None and task.data_id == self.ids[-1]
        if request.method == "PUT":
            assert str(request.url) == _PUT and request.read() == _PDF
            return httpx.Response(200)
        assert request.method == "GET"
        if api:
            assert request.url.path.endswith(f"/extract-results/batch/{task.batch_id}")
            item = {"data_id": task.data_id, "state": "done", "full_zip_url": _GET}
            if self.fail:
                item = {"data_id": task.data_id, "state": "failed", "err_msg": _TOKEN}
            return httpx.Response(
                200, json={"code": 0, "data": {"batch_id": task.batch_id, "extract_result": [item]}}
            )
        assert str(request.url) == _GET
        return httpx.Response(200, content=_zip(self.unsafe))


class _Scenario:
    def __init__(self, folder: Path, capture: pytest.CaptureFixture[str]) -> None:
        self.folder = folder
        self.capture = capture
        self.storage = LocalStorage(folder / "本地 数据")
        self.db = _Documents(self.storage)
        self.http = _MinerU(self.db)

    def file(self, name: str, raw: bytes) -> Path:
        source = self.folder / name
        source.write_bytes(raw)
        return source

    def run(self, source: Path, *flags: str, expected: int = 0) -> ImportResult:
        rc = cli.main(["--file", str(source), *flags])
        out, err = self.capture.readouterr()
        assert rc == expected, (rc, out, err)
        assert len(out.splitlines()) == 1 and _TOKEN not in out + err
        result = ImportResult.model_validate_json(out)
        assert result.document_id is not None
        if expected == 0:
            assert result.status == DocumentStatus.COMPLETED and result.error_code is None
            assert result.artifact_path in self.db.ready
        else:
            assert result.outcome == ImportOutcome.FAILED and result.artifact_path is None
            assert result.error_code is not None and result.error_code in err
        return result

    def verify(self, result: ImportResult, source: Path) -> DocumentManifest:
        assert result.document_id is not None
        row = DocumentRecord.model_validate(self.db.rows[result.document_id])
        assert row.status == DocumentStatus.COMPLETED and row.user_id == _USER
        assert row.artifact is not None and row.original_path is not None
        assert row.original_path == original_key(row.document_id, row.file_type)
        raw = source.read_bytes()
        assert self.storage.resolve_path(row.original_path).read_bytes() == raw
        assert row.file_size_bytes == len(raw) and row.file_sha256 == _digest(raw)
        assert result.artifact_path == row.artifact.manifest_path
        assert (
            result.artifact_path
            == f"{attempt_key(row.document_id, row.attempt_count)}/manifest.json"
        )
        manifest = self.storage.validate_artifacts(row.original_path, row.artifact)
        assert manifest.source.file_name == row.file_name == result.file_name
        assert manifest.source.file_sha256 == row.file_sha256
        assert manifest.parser.name == row.parser == result.parser
        assert manifest.attempt_count == row.attempt_count == result.attempt_count
        assert _TOKEN not in row.model_dump_json() + manifest.model_dump_json()
        return manifest


@pytest.fixture
def flow(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    restore_logger: None,
) -> Iterator[_Scenario]:
    """使用真实配置加载器，仅读取临时 .env。禁用意外连接，保留真实 PyMongo 客户端。"""
    case = _Scenario(tmp_path, capsys)
    for line in (_ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.startswith("#"):
            monkeypatch.delenv(line.split("=", 1)[0], raising=False)
    monkeypatch.setattr(settings, "PROJECT_ROOT", tmp_path)
    (tmp_path / ".env").write_text(
        f"DEFAULT_USER_ID={_USER}\nMONGODB_DATABASE={_DB}\n"
        "MONGODB_URI=mongodb://127.0.0.1:27017\nDATA_DIR=unused\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DATA_DIR", str(case.storage.root))
    monkeypatch.setenv("MINERU_API_TOKEN", _TOKEN)
    blocked = Mock(side_effect=AssertionError("禁止真实网络连接"))
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    get_collection = Database.get_collection

    def collection(database: Database[Row], name: str, **kwargs: Any) -> Collection[Row]:
        assert database.name == _DB and name == "documents"
        target = get_collection(database, name, **kwargs)
        monkeypatch.setattr(target, "create_indexes", case.db.create_indexes)
        monkeypatch.setattr(target, "find_one", case.db.find)
        monkeypatch.setattr(target, "insert_one", case.db.insert)
        monkeypatch.setattr(target, "find_one_and_update", case.db.update)
        return target

    monkeypatch.setattr(Database, "get_collection", collection)
    monkeypatch.setattr(
        httpx, "HTTPTransport", lambda **kwargs: httpx.MockTransport(case.http.respond)
    )
    yield case
    blocked.assert_not_called()
    assert not (tmp_path / "unused").exists()
    temp = case.storage.root / "tmp"
    assert not temp.exists() or not any(temp.iterdir())


class TestImport:
    def test_import_markdown_end_to_end(self, flow: _Scenario) -> None:
        """SI01：临时配置、中文路径、原件、规范化正文及当前业务记录。"""
        source = flow.file("知识 笔记.MD", "\ufeff# 标题\r\n原文\r".encode())
        result = flow.run(source)
        assert result.outcome == ImportOutcome.IMPORTED and result.parser == ParserType.MARKDOWN
        manifest = flow.verify(result, source)
        assert manifest.content.format == ContentFormat.MARKDOWN
        assert manifest.content.sha256 == _digest("# 标题\n原文\n".encode())
        assert flow.db.indexes == {"uq_documents_fingerprint", "ix_documents_status_created_at"}
        assert flow.db.writes == ["PENDING", "PROCESSING", "PROCESSING", "COMPLETED"]
        assert not flow.http.calls

    def test_import_text_end_to_end(self, flow: _Scenario) -> None:
        """SI02：TXT 保留前后空白及标题字符，使用纯文本语义。"""
        source = flow.file("说明.TXT", "  # 正文  \r\n".encode())
        result = flow.run(source)
        assert result.outcome == ImportOutcome.IMPORTED and result.parser == ParserType.TEXT
        manifest = flow.verify(result, source)
        assert manifest.content.format == ContentFormat.PLAIN_TEXT
        assert manifest.content.page_count is None and not manifest.assets
        assert manifest.content.sha256 == _digest("  # 正文  \n".encode())
        assert not flow.http.calls

    def test_import_pdf_end_to_end(self, flow: _Scenario, monkeypatch: pytest.MonkeyPatch) -> None:
        """SI03：上传、轮询、解压、附件及重复 PDF 的本地校验。"""
        source = flow.file("报告.PDF", _PDF)
        result = flow.run(source, _ALLOW)
        assert result.outcome == ImportOutcome.IMPORTED and result.parser == ParserType.MINERU
        manifest = flow.verify(result, source)
        assert manifest.content.page_count == 2 and manifest.assets[0].sha256 == _digest(_IMAGE)
        assert manifest.optional_artifacts.layout_path == "layout.json"
        assert manifest.optional_artifacts.content_list_path == "content_list.json"
        monkeypatch.delenv("MINERU_API_TOKEN")
        again = flow.run(source)
        assert again.outcome == ImportOutcome.SKIPPED_DUPLICATE
        assert again.artifact_path == result.artifact_path and again.attempt_count == 1
        assert flow.http.calls == ["POST", "PUT", "GET", "GET"]


class TestIdentity:
    def test_duplicate_import_is_idempotent(self, flow: _Scenario) -> None:
        """SI04：同路径或改名重复均只读，不再写库，不新增目录。"""
        source = flow.file("原名.md", b"# Same")
        first = flow.run(source)
        before = flow.db.one()
        writes = list(flow.db.writes)
        for path in (source, flow.file("改名.MD", source.read_bytes())):
            duplicate = flow.run(path)
            assert duplicate.outcome == ImportOutcome.SKIPPED_DUPLICATE
            assert first.document_id == duplicate.document_id and duplicate.attempt_count == 1
            assert first.artifact_path == duplicate.artifact_path
            flow.verify(duplicate, path)
        assert flow.db.one() == before and flow.db.writes == writes
        attempts = flow.storage.resolve_path(attempt_key(before.document_id, 1)).parent
        assert [p.name for p in attempts.iterdir()] == ["1"]

    def test_same_filename_different_content(self, flow: _Scenario) -> None:
        """SI05：源路径相同但原始字节不同，两个不可变原件和清单同时可读。"""
        source = flow.file("same.md", b"# v1\r\n")
        first = flow.run(source)
        old = flow.verify(first, source)
        source.write_bytes(b"# v2\n")
        second = flow.run(source)
        new = flow.verify(second, source)
        assert first.document_id != second.document_id and len(flow.db.rows) == 2
        assert first.attempt_count == second.attempt_count == 1
        assert old.source.file_sha256 != new.source.file_sha256
        assert flow.storage.resolve_path(old.source.original_path).read_bytes() == b"# v1\r\n"
        assert first.artifact_path is not None
        assert (
            DocumentManifest.model_validate_json(
                flow.storage.resolve_path(first.artifact_path).read_bytes()
            )
            == old
        )

    def test_failed_import_can_be_retried(self, flow: _Scenario) -> None:
        """SI06：远端解析失败后普通重入被拒，显式重跑使用新任务和新目录。"""
        source = flow.file("retry.pdf", _PDF)
        flow.http.fail = True
        failed = flow.run(source, _ALLOW, expected=1)
        before = flow.db.one()
        assert failed.status == DocumentStatus.FAILED and failed.error_code == "MINERU_PARSE_FAILED"
        assert before.attempt_count == 1 and before.artifact is None and before.mineru is not None
        assert flow.run(source, expected=3).error_code == "DOCUMENT_RETRY_REQUIRED"
        assert flow.run(source, _RETRY, expected=1).error_code == "DOCUMENT_REMOTE_CONSENT_REQUIRED"
        assert flow.db.one() == before and flow.http.calls == ["POST", "PUT", "GET"]
        flow.http.fail = False
        done = flow.run(source, _RETRY, _ALLOW)
        after = flow.db.one()
        assert done.document_id == before.document_id and done.attempt_count == 2
        assert after.attempt_id != before.attempt_id and after.original_path == before.original_path
        assert after.error is None and after.mineru is not None
        assert flow.http.ids == [f"{after.document_id}-1", f"{after.document_id}-2"]
        assert after.mineru.batch_id != before.mineru.batch_id
        assert not flow.storage.resolve_path(attempt_key(after.document_id, 1)).exists()
        assert flow.verify(done, source).attempt_count == 2


class TestConsistency:
    def test_processing_document_rejects_duplicate_execution(self, flow: _Scenario) -> None:
        """SI07：第一条命令刚领取时运行第二条，验证执行身份及临时目录隔离。"""
        source = flow.file("竞争.md", b"one owner")
        conflicts: list[ImportResult] = []

        def second() -> None:
            active = flow.db.one()
            assert active.status == DocumentStatus.PROCESSING
            attempts = list((flow.storage.root / "tmp").iterdir())
            assert len(attempts) == 1
            conflicts.append(flow.run(source, expected=3))
            assert flow.db.one() == active and attempts[0].is_dir()

        flow.db.after_claim = second
        winner = flow.run(source)
        (loser,) = conflicts
        assert loser.error_code == "DOCUMENT_STATE_CONFLICT"
        assert loser.status == DocumentStatus.PROCESSING
        assert winner.document_id == loser.document_id and winner.attempt_count == 1
        assert flow.db.ready == [winner.artifact_path] and "FAILED" not in flow.db.writes
        flow.verify(winner, source)

    def test_failed_import_never_marks_completed(self, flow: _Scenario) -> None:
        """SI08：远端 done 但 ZIP 含非法成员，不能出现任何 COMPLETED 写入。"""
        flow.http.unsafe = True
        failed = flow.run(flow.file("bad.pdf", _PDF), _ALLOW, expected=1)
        assert failed.error_code == "MINERU_ARCHIVE_INVALID"
        assert flow.http.calls == ["POST", "PUT", "GET", "GET"]
        row = flow.db.one()
        assert row.status == DocumentStatus.FAILED and row.completed_at is None
        assert row.artifact is None and row.original_path is not None and row.error is not None
        assert _TOKEN not in row.model_dump_json()
        assert "COMPLETED" not in flow.db.writes and not flow.db.ready
        assert not flow.storage.resolve_path(attempt_key(row.document_id, 1)).exists()

    def test_completed_requires_verified_artifacts(self, flow: _Scenario) -> None:
        """SI09：提交瞬间回读可用，之后损坏正文不得误报重复成功。"""
        source = flow.file("integrity.md", b"# intact")
        first = flow.run(source)
        row = flow.db.one()
        assert row.artifact is not None and flow.db.ready == [first.artifact_path]
        target = flow.storage.resolve_path(row.artifact.content_path)
        target.write_bytes(b"# broken")
        failed = flow.run(source, expected=1)
        assert failed.status == DocumentStatus.COMPLETED
        assert failed.error_code == "DOCUMENT_ARTIFACT_INVALID"
        assert flow.db.one() == row and flow.db.writes.count("COMPLETED") == 1
        assert target.read_bytes() == b"# broken"


class TestBoundary:
    def test_manifest_contract_is_ready_for_stage5b(self, flow: _Scenario) -> None:
        """SI10：按 5B 消费视角，从记录定位清单，独立核算正文与所有附件。"""
        source = flow.file("交付.pdf", _PDF)
        result = flow.run(source, _ALLOW)
        row = flow.db.one()
        assert row.artifact is not None and row.original_path is not None
        key = row.artifact.manifest_path
        path = flow.storage.resolve_path(key)
        data = json.loads(path.read_bytes())
        assert data["schema_version"] == 1 and data["user_id"] == _USER
        assert data["document_id"] == row.document_id and data["attempt_count"] == 1
        assert data["source"]["file_sha256"] == _digest(_PDF)
        assert data["parser"]["name"] == "mineru" and data["parser"]["contract_version"] == 1
        assert data["parser"]["model_version"] == "vlm" and data["parser"]["language"] == "ch"
        content = data["content"]
        assert (content["format"], content["encoding"], content["path"]) == (
            "markdown",
            "utf-8",
            "content.md",
        )
        body = (path.parent / content["path"]).read_bytes()
        text = body.decode("utf-8")
        assert text == "# 报告\n![图](images/page.png)\n"
        assert _digest(body) == content["sha256"] == row.artifact.content_sha256
        assert len(text) == content["char_count"] and content["page_count"] == 2
        files = [key, row.original_path, row.artifact.content_path]
        optional = data["optional_artifacts"]
        for name in ("content_list", "layout"):
            relative = optional[f"{name}_path"]
            files.append(relative)
            raw = (path.parent / relative).read_bytes()
            assert len(raw) == optional[f"{name}_size_bytes"]
            assert _digest(raw) == optional[f"{name}_sha256"]
        (asset,) = data["assets"]
        files.append(asset["path"])
        image = (path.parent / asset["path"]).read_bytes()
        assert image == _IMAGE and len(image) == asset["size_bytes"]
        assert _digest(image) == asset["sha256"]
        for relative in files:
            win = PureWindowsPath(relative)
            assert not win.drive and not win.root and win.as_posix() == relative
        assert flow.verify(result, source).created_at.tzinfo is UTC

    def test_text_import_does_not_require_remote_services(
        self, flow: _Scenario, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """SI11：只需要业务仓储和磁盘。文本不依赖 MinerU、LLM、向量库或 BGE。"""
        for name in (
            "MINERU_API_TOKEN",
            "DEEPSEEK_API_KEY",
            "DASHSCOPE_API_KEY",
            "MILVUS_URI",
            "MILVUS_TOKEN",
            "BGE_M3",
            "BGE_RERANKER",
        ):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("MINERU_BASE_URL", "unused")
        for suffix in ("md", "txt"):
            source = flow.file(f"offline.{suffix}", b"same bytes")
            result = flow.run(source)
            assert result.outcome == ImportOutcome.IMPORTED
            flow.verify(result, source)
        assert len(flow.db.rows) == 2 and not flow.http.calls

    def test_import_preserves_agent_module_boundary(self, flow: _Scenario) -> None:
        """SI12：新解释器双向检查模块边界，避免被 pytest 已导入的模块误导。"""
        probe = """
import importlib
import sys
sys.path.insert(0, sys.argv[1])
importlib.import_module(sys.argv[2])
for name in sys.modules:
    if any(name == p or name.startswith(p + ".") for p in sys.argv[3:]):
        raise SystemExit("unexpected import: " + name)
"""
        for module, blocked in (
            (
                "scripts.import_document",
                (
                    "knowledge_base_agent.agent",
                    "knowledge_base_agent.llm",
                    "knowledge_base_agent.tools",
                    "pymilvus",
                    "FlagEmbedding",
                ),
            ),
            (
                "knowledge_base_agent.agent.knowledge_agent",
                (
                    "knowledge_base_agent.documents",
                    "knowledge_base_agent.integrations.mineru",
                    "scripts.import_document",
                ),
            ),
        ):
            completed = subprocess.run(
                [sys.executable, "-I", "-c", probe, str(_ROOT), module, *blocked],
                cwd=flow.folder,
                capture_output=True,
                timeout=60,
                check=False,
            )
            assert completed.returncode == 0, completed.stderr.decode("utf-8", errors="replace")
            assert not completed.stdout
