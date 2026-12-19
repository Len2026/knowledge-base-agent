"""CLI01–CLI12：真实命令行入口、导入服务、仓储和解析器，离线替换数据库和网络。"""

import hashlib
import json
import socket
from collections.abc import Iterator
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock
from uuid import uuid4
from zipfile import ZipFile

import httpx
import pytest
from bson import BSON
from bson.codec_options import CodecOptions
from pydantic import SecretStr
from pymongo import MongoClient, ReturnDocument
from pymongo.collection import Collection
from pymongo.errors import ConnectionFailure, NetworkTimeout
from pymongo.write_concern import WriteConcern

from knowledge_base_agent.config.settings import (
    AppSettings,
    DocumentSettings,
    MinerUSettings,
    MongoSettings,
    Settings,
)
from knowledge_base_agent.core.exceptions import ConfigurationError
from knowledge_base_agent.documents.models import (
    DocumentRecord,
    DocumentStatus,
    DocumentType,
    ImportOutcome,
    ImportResult,
    ParserType,
    attempt_key,
)
from knowledge_base_agent.integrations.mineru.client import MinerUClient
from scripts import import_document as cli

_SECRET = "cli-private-value"
_URI = f"mongodb://tester:{_SECRET}@localhost:27017"
_UPLOAD = f"https://mineru.oss-cn-shanghai.aliyuncs.com/api-upload/a?sig={_SECRET}"
_DOWNLOAD = f"https://cdn-mineru.openxlab.org.cn/pdf/a.zip?sig={_SECRET}"
_PDF = b"%PDF-1.7\nsynthetic data\n%%EOF"
_FIELDS = {
    "outcome",
    "document_id",
    "file_name",
    "status",
    "attempt_count",
    "parser",
    "artifact_path",
    "error_code",
    "message",
}
Row = dict[str, Any]
_CODEC: CodecOptions[Row] = CodecOptions(tz_aware=True, tzinfo=UTC)


def _copy(row: Row) -> Row:
    return BSON.encode(row).decode(codec_options=_CODEC)


class _Database:
    """单条记录的 PyMongo 替身，所有状态变更仍经过实际 MongoDocumentRepository。"""

    def __init__(self) -> None:
        self.row: Row | None = None
        self.lose_commit = False
        self.client = MagicMock(spec=MongoClient)
        self.collection = MagicMock(spec=Collection)
        self.client.get_database.return_value.get_collection.return_value = self.collection
        self.collection.codec_options = _CODEC
        self.collection.write_concern = WriteConcern()
        self.collection.find_one.side_effect = self.find
        self.collection.insert_one.side_effect = self.insert
        self.collection.find_one_and_update.side_effect = self.update

    def find(self, query: Row) -> Row | None:
        row = self.row
        if row is None or any(row.get(key) != value for key, value in query.items()):
            return None
        return _copy(row)

    def insert(self, row: Row) -> None:
        assert self.row is None
        self.row = _copy(row)

    def update(self, query: Row, update: Row, *, upsert: bool, return_document: bool) -> Row | None:
        assert not upsert and return_document == ReturnDocument.AFTER
        row = self.find(query)
        if row is None:
            return None
        if self.lose_commit and update["$set"].get("status") == DocumentStatus.COMPLETED:
            raise NetworkTimeout(_SECRET)
        row.update(update["$set"])
        for key, delta in update.get("$inc", {}).items():
            row[key] += delta
        self.row = _copy(row)
        return _copy(row)

    def current(self) -> DocumentRecord:
        assert self.row is not None
        return DocumentRecord.model_validate(self.row)


class _Offline:
    def __init__(self, root: Path, patch: pytest.MonkeyPatch) -> None:
        self.root = root
        self.db = _Database()
        self.settings = Settings(
            app=AppSettings(default_user_id="cli-user", data_dir=root / "本地 数据"),
            mongo=MongoSettings(uri=SecretStr(_URI), database="cli_test"),
            mineru=MinerUSettings(api_token=SecretStr(_SECRET)),
            document=DocumentSettings(max_file_bytes=1024),
        )
        self.load = Mock(return_value=self.settings)
        self.connect = Mock(return_value=self.db.client)
        self.remote = Mock(side_effect=AssertionError("不应创建 MinerU 客户端"))
        patch.setattr(cli, "load_settings", self.load)
        patch.setattr(cli, "create_mongo_client", self.connect)
        patch.setattr(cli, "MinerUClient", self.remote)

    def file(self, name: str = "demo.md", data: bytes = b"# Demo\r\n") -> Path:
        path = self.root / name
        path.write_bytes(data)
        return path


@pytest.fixture(autouse=True)
def offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_logger: None
) -> Iterator[_Offline]:
    reject = Mock(side_effect=AssertionError("测试禁止联网"))
    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket.socket, "connect_ex", reject)
    env = _Offline(tmp_path, monkeypatch)
    yield env
    reject.assert_not_called()
    temp = env.settings.app.data_dir / "tmp"
    assert not temp.exists() or not any(temp.iterdir())


def _run(
    capture: pytest.CaptureFixture[str], expected: int, path: Path, *flags: str
) -> ImportResult:
    code = cli.main(["--file", str(path), *flags])
    out, err = capture.readouterr()
    assert code == expected
    assert out.isascii() and len(out.splitlines()) == 1
    assert set(json.loads(out)) == _FIELDS
    result = ImportResult.model_validate_json(out)
    for fragment in (_SECRET, "mongodb://", "?sig=", "Bearer ", "Traceback"):
        assert fragment not in out + err
    if expected != 0:
        assert result.outcome == ImportOutcome.FAILED and result.artifact_path is None
        assert result.error_code is not None and result.error_code in err
    return result


class TestArguments:
    def test_arguments_and_help(
        self, offline: _Offline, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """CLI01：保留 Windows 路径，验证开关与帮助。帮助不加载配置。"""
        name = r"E:\AI\文档 资料\讲义.PDF"
        assert cli.parse_args(["--file", name]) == cli.ScriptArgs(Path(name), False, False, False)
        args = cli.parse_args(["--allow-remote-pdf", f"--file={name}", "--retry-failed"])
        assert args == cli.ScriptArgs(Path(name), True, False, True)
        assert cli.parse_args(["--file", name, "--recover-processing"]).recover_processing
        with pytest.raises(SystemExit) as exc:
            cli.main(["--help"])
        assert exc.value.code == 0
        out, err = capsys.readouterr()
        assert not err and "scripts.import_document" in out
        for flag in ("--file", "--allow-remote-pdf", "--retry-failed", "--recover-processing"):
            assert flag in out
        offline.load.assert_not_called()

    def test_file_required(self, offline: _Offline, capsys: pytest.CaptureFixture[str]) -> None:
        """CLI02：文件参数必填且只能给一次，拒绝空值、选项缩写和额外参数。"""
        for argv in (
            [],
            ["--file"],
            ["--file", "  "],
            ["--file", "1.md", "--file", "2.md"],
            ["--file", "1.md", "--allow-remote"],
            ["--file", "1.md", "--force"],
            ["--file", "1.md", "--user-id", _SECRET],
            ["--directory", "data"],
        ):
            with pytest.raises(SystemExit) as exc:
                cli.main(argv)
            assert exc.value.code == 2
            out, err = capsys.readouterr()
            assert not out and "--file" in err and _SECRET not in err
        offline.load.assert_not_called()

    def test_exclusive_modes(self, offline: _Offline, capsys: pytest.CaptureFixture[str]) -> None:
        """CLI03：人工恢复与重跑互斥，参数错误时没有资源初始化。"""
        with pytest.raises(SystemExit) as exc:
            cli.main(["--file", "a.pdf", "--retry-failed", "--recover-processing"])
        assert exc.value.code == 2
        out, err = capsys.readouterr()
        assert not out and "--recover-processing" in err and "--retry-failed" in err
        offline.load.assert_not_called()
        offline.connect.assert_not_called()
        offline.remote.assert_not_called()


class TestOutput:
    def test_imported(
        self, offline: _Offline, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """CLI04：中文空格和非 BMP 文件名跨 JSON 往返，固定用户、目录与原始数据正确。"""
        source = offline.file("学习 笔记\U0001f4da.MD")
        monkeypatch.chdir(offline.root)
        result = _run(capsys, 0, Path(source.name))
        row = offline.db.current()
        assert result.outcome == ImportOutcome.IMPORTED and result.error_code is None
        assert result.file_name == source.name and result.parser == ParserType.MARKDOWN
        assert result.status == DocumentStatus.COMPLETED and result.attempt_count == 1
        assert row.document_id == result.document_id and row.user_id == "cli-user"
        assert result.artifact_path == f"{attempt_key(row.document_id, 1)}/manifest.json"
        assert "\\" not in result.artifact_path
        manifest = offline.settings.app.data_dir / result.artifact_path
        assert json.loads(manifest.read_bytes())["source"]["file_name"] == source.name
        assert manifest.with_name("content.md").read_bytes() == b"# Demo\n"
        offline.connect.assert_called_once_with(offline.settings.mongo)
        offline.db.client.get_database.assert_called_once_with("cli_test")
        offline.db.client.close.assert_called_once()
        offline.remote.assert_not_called()

    def test_duplicate(self, offline: _Offline, capsys: pytest.CaptureFixture[str]) -> None:
        """CLI05：同类型改名后跳过，仍返回同一份清单，不访问 MinerU。"""
        first = _run(capsys, 0, offline.file("first.TXT"))
        second = _run(capsys, 0, offline.file("second.txt"), "--allow-remote-pdf")
        assert first.outcome == ImportOutcome.IMPORTED and first.parser == ParserType.TEXT
        assert second.outcome == ImportOutcome.SKIPPED_DUPLICATE and second.error_code is None
        assert (
            first.document_id == second.document_id and first.artifact_path == second.artifact_path
        )
        assert second.attempt_count == 1 and second.file_name == "first.TXT"
        assert offline.db.client.close.call_count == 2
        offline.remote.assert_not_called()

    def test_business_failure(self, offline: _Offline, capsys: pytest.CaptureFixture[str]) -> None:
        """CLI06：缺失文件、超限和未授权 PDF 都应返回业务 JSON，解析失败保留已知状态。"""
        missing = _run(capsys, 1, offline.root / "missing.md")
        assert missing.error_code == "DOCUMENT_NOT_FOUND" and missing.status is None
        large = _run(capsys, 1, offline.file("big.txt", b"x" * 1025))
        assert large.error_code == "DOCUMENT_TOO_LARGE"
        denied = _run(capsys, 1, offline.file("private.pdf", _PDF))
        assert denied.error_code == "DOCUMENT_REMOTE_CONSENT_REQUIRED"
        assert denied.document_id is None and offline.db.row is None
        offline.remote.assert_not_called()
        failed = _run(capsys, 1, offline.file(data=b"\xff"))
        assert failed.error_code == "DOCUMENT_ENCODING_ERROR"
        assert failed.status == DocumentStatus.FAILED and failed.attempt_count == 1
        assert offline.db.client.close.call_count == 4


class TestErrors:
    def test_configuration_error(
        self, offline: _Offline, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """CLI07：配置异常只能输出安全文本，配置不合法时不创建客户端。"""
        source = offline.file()
        offline.load.side_effect = ConfigurationError(f"invalid settings: {_URI}")
        failed = _run(capsys, 1, source)
        assert failed.error_code == "CONFIGURATION_ERROR" and failed.status is None
        for error in (PermissionError(_SECRET), UnicodeError(_SECRET)):
            offline.load.side_effect = error
            assert _run(capsys, 1, source).error_code == "CONFIGURATION_ERROR"
        offline.load.side_effect = None
        offline.load.return_value = Settings(app=AppSettings(default_user_id="  "))
        assert _run(capsys, 1, source).error_code == "INVALID_DEFAULT_USER"
        offline.connect.assert_not_called()
        offline.load.return_value = offline.settings
        offline.connect.side_effect = ConfigurationError(_URI, code="INVALID_MONGO_CONFIG")
        assert _run(capsys, 1, source).error_code == "INVALID_MONGO_CONFIG"
        offline.db.client.close.assert_not_called()

    def test_conflict_recovery_retry(
        self, offline: _Offline, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """CLI08：冲突、人工恢复、仍需重跑都返回 3。单独重跑成功才返回 0。"""
        source = offline.file()
        now = datetime.now(UTC)
        active = DocumentRecord(
            _id=str(uuid4()),
            user_id=offline.settings.app.default_user_id,
            file_type=DocumentType.MD,
            file_name=source.name,
            file_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            file_size_bytes=source.stat().st_size,
            parser=ParserType.MARKDOWN,
            status=DocumentStatus.PROCESSING,
            attempt_id=str(uuid4()),
            attempt_count=1,
            created_at=now,
            updated_at=now,
            started_at=now,
        )
        offline.db.insert(active.model_dump(mode="python", by_alias=True))
        conflict = _run(capsys, 3, source)
        assert conflict.error_code == "DOCUMENT_STATE_CONFLICT"
        assert conflict.status == DocumentStatus.PROCESSING
        recovered = _run(capsys, 3, source, "--recover-processing")
        assert recovered.error_code == "DOCUMENT_INTERRUPTED"
        assert recovered.status == DocumentStatus.FAILED and recovered.attempt_count == 1
        assert offline.db.current().attempt_id == active.attempt_id
        assert _run(capsys, 3, source).error_code == "DOCUMENT_RETRY_REQUIRED"
        retried = _run(capsys, 0, source, "--retry-failed")
        assert retried.outcome == ImportOutcome.IMPORTED
        assert retried.document_id == active.document_id and retried.attempt_count == 2
        assert offline.db.current().attempt_id != active.attempt_id

    def test_unknown_commit(self, offline: _Offline, capsys: pytest.CaptureFixture[str]) -> None:
        """CLI09：区分连接失败和无法确认提交。未知时不输出路径或猜测数据库状态。"""
        source = offline.file()
        db = offline.db
        db.collection.find_one.side_effect = ConnectionFailure(_URI)
        assert _run(capsys, 1, source).error_code == "MONGO_CONNECTION_ERROR"
        assert db.row is None
        db.collection.find_one.side_effect = db.find
        db.lose_commit = True
        result = _run(capsys, 4, source)
        assert result.error_code == "MONGO_STATE_UNKNOWN"
        assert result.status is None and result.attempt_count is None
        assert result.document_id == db.current().document_id
        assert db.current().status == DocumentStatus.PROCESSING
        assert db.client.close.call_count == 2


class TestRuntime:
    def test_keyboard_interrupt(
        self, offline: _Offline, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """CLI10：解析中断，服务尽力写入失败，入口返回 130 且不推断持久化状态。"""
        monkeypatch.setattr(cli.TextParser, "parse", Mock(side_effect=KeyboardInterrupt()))
        offline.db.client.close.side_effect = RuntimeError(_SECRET)
        interrupted = _run(capsys, 130, offline.file())
        assert interrupted.error_code == "DOCUMENT_INTERRUPTED" and interrupted.status is None
        row = offline.db.current()
        assert row.status == DocumentStatus.FAILED and row.error is not None
        assert row.error.code == interrupted.error_code
        offline.db.client.close.assert_called_once()

    def test_clients_closed(
        self, offline: _Offline, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """CLI11：真实 PDF 解析链走离线 HTTP，异常、重跑与重复跳过都释放已创建的资源。"""
        source = offline.file("报告.PDF", _PDF)
        events: list[str] = []
        methods: list[str] = []
        data_id = ""

        def respond(request: httpx.Request) -> httpx.Response:
            nonlocal data_id
            methods.append(request.method)
            if request.method == "POST":
                data_id = json.loads(request.content)["files"][0]["data_id"]
                data = {"batch_id": "cli-batch", "file_urls": [_UPLOAD]}
                return httpx.Response(200, json={"code": 0, "data": data})
            if request.method == "PUT":
                saved = offline.db.current().mineru
                assert saved is not None and saved.data_id == data_id and request.content == _PDF
                return httpx.Response(200)
            if request.url.host == "mineru.net":
                task = {"state": "done", "data_id": data_id, "full_zip_url": _DOWNLOAD}
                return httpx.Response(
                    200,
                    json={"code": 0, "data": {"batch_id": "cli-batch", "extract_result": [task]}},
                )
            assert str(request.url) == _DOWNLOAD
            data_file = BytesIO()
            with ZipFile(data_file, "w") as archive:
                archive.writestr("full.md", b"# Offline PDF\n")
            return httpx.Response(200, content=data_file.getvalue())

        def make_client(settings: MinerUSettings) -> MinerUClient:
            transport = httpx.MockTransport(respond)
            monkeypatch.setattr(transport, "close", lambda: events.append("mineru"))
            return MinerUClient(settings, transport=transport)

        offline.remote.side_effect = make_client
        offline.db.client.close.side_effect = lambda: events.append("mongo")
        with monkeypatch.context() as patch:
            patch.setattr(cli.MinerUParser, "parse", Mock(side_effect=KeyboardInterrupt()))
            _run(capsys, 130, source, "--allow-remote-pdf")
        assert events == ["mineru", "mongo"] and not methods
        done = _run(capsys, 0, source, "--allow-remote-pdf", "--retry-failed")
        assert done.parser == ParserType.MINERU and done.attempt_count == 2
        assert events == ["mineru", "mongo"] * 2
        assert _run(capsys, 0, source).outcome == ImportOutcome.SKIPPED_DUPLICATE
        assert (
            _run(capsys, 0, source, "--allow-remote-pdf").outcome == ImportOutcome.SKIPPED_DUPLICATE
        )
        assert events == ["mineru", "mongo"] * 2 + ["mongo", "mongo"]
        assert methods == ["POST", "PUT", "GET", "GET"] and offline.remote.call_count == 2

    def test_output_isolation(
        self, offline: _Offline, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """CLI12：日志仅在 stderr。关闭异常不覆盖成功，底层异常内容不进入任一输出流。"""
        source = offline.file()
        sensitive = f"Bearer {_SECRET} {_URI} {_UPLOAD} {_DOWNLOAD} {source}"
        offline.db.client.close.side_effect = RuntimeError(sensitive)
        assert cli.main(["--file", str(source)]) == 0
        out, err = capsys.readouterr()
        assert len(out.splitlines()) == 1 and "WARNING" in err
        assert ImportResult.model_validate_json(out).outcome == ImportOutcome.IMPORTED
        assert _SECRET not in out + err and str(offline.root) not in out + err

        monkeypatch.setattr(
            cli, "MongoDocumentRepository", Mock(side_effect=RuntimeError(sensitive))
        )
        failed = _run(capsys, 1, source)
        assert failed.error_code == "DOCUMENT_INTERNAL_ERROR"
        assert failed.document_id is None and failed.status is None
        assert offline.db.client.close.call_count == 2
