"""5B.2。真实仓储解码、Manifest V1 和磁盘校验，仅替换 MongoDB 集合操作。"""

import hashlib
import json
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from bson import BSON
from bson.codec_options import CodecOptions
from pydantic import ValidationError
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.errors import ConnectionFailure, OperationFailure
from pymongo.write_concern import WriteConcern

from knowledge_base_agent.core.exceptions import RepositoryError
from knowledge_base_agent.documents.models import (
    ContentFormat,
    DocumentArtifact,
    DocumentManifest,
    DocumentStatus,
    DocumentType,
    ParserType,
    attempt_key,
    original_key,
)
from knowledge_base_agent.documents.repository import MongoDocumentRepository
from knowledge_base_agent.documents.storage import LocalStorage
from knowledge_base_agent.retrieval.document_source import LocalDocumentSource, SourceError
from knowledge_base_agent.retrieval.models import CorpusSnapshot
from knowledge_base_agent.retrieval.protocol import DocumentSource

Row = dict[str, Any]
_USER = "同一用户 A"
_AT = datetime(2026, 12, 20, tzinfo=UTC)
_TEXT = "  # 知识库 📚\n\n相同段落\n相同段落\n尾部  \n"
_CODEC: CodecOptions[Row] = CodecOptions(tz_aware=True, tzinfo=UTC)
_IMAGE = b"image-bytes"
_LAYOUT = b'{"pdf_info":[]}'


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _id(n: int) -> str:
    return f"12345678-1234-4abc-8123-{n:012x}"


def _original(n: int, kind: DocumentType) -> bytes:
    if kind == DocumentType.PDF:
        return f"%PDF-1.7\n{n}\n%%EOF".encode()
    return _TEXT.replace("\n", "\r\n").encode()


def _row(n: int, kind: DocumentType = DocumentType.MD, *, attempt: int = 1) -> Row:
    doc = _id(n)
    prefix = attempt_key(doc, attempt)
    parser = {DocumentType.MD: "markdown", DocumentType.TXT: "text", DocumentType.PDF: "mineru"}
    raw = _original(n, kind)
    return {
        "_id": doc,
        "user_id": _USER,
        "file_name": f"资料 {n}.{kind.value}",
        "file_type": kind.value,
        "file_size_bytes": len(raw),
        "file_sha256": _sha(raw),
        "original_path": original_key(doc, kind),
        "parser": parser[kind],
        "status": "COMPLETED",
        "attempt_count": attempt,
        "attempt_id": str(uuid4()),
        "artifact": {
            "schema_version": 1,
            "manifest_path": f"{prefix}/manifest.json",
            "content_path": f"{prefix}/content.md",
            "char_count": len(_TEXT),
            "content_sha256": _sha(_TEXT.encode()),
            "page_count": 3 if kind == DocumentType.PDF else None,
        },
        "created_at": _AT,
        "updated_at": _AT,
        "started_at": _AT,
        "completed_at": _AT,
    }


def _dump(path: Path, data: Row) -> None:
    path.write_bytes(json.dumps(data, ensure_ascii=False).encode("utf-8"))


class _Library:
    """模拟分页和游标关闭。BSON 往返，文件均在 pytest 临时目录。"""

    def __init__(self, root: Path) -> None:
        self.storage = LocalStorage(root / "中文 数据")
        self.rows: list[Row] = []
        self.queries: list[Row] = []
        self.closed = 0
        client = MagicMock(spec=MongoClient)
        self.collection = MagicMock(spec=Collection)
        client.get_database.return_value.get_collection.return_value = self.collection
        self.collection.codec_options = _CODEC
        self.collection.write_concern = WriteConcern()
        self.collection.find.side_effect = self.find
        self.collection.find_one.side_effect = self.by_id
        self.repo = MongoDocumentRepository(client, "offline", user_id=_USER)
        self.source = LocalDocumentSource(self.repo, self.storage, user_id=_USER)

    def find(
        self, query: Row, *, sort: list[tuple[str, int]], limit: int, collation: Row
    ) -> AbstractContextManager[Iterator[Row]]:
        assert sort == [("_id", 1)] and limit == 100 and collation == {"locale": "simple"}
        self.queries.append(query)
        lower = query.get("_id", {}).get("$gt", "")
        data = [
            row
            for row in self.rows
            if row["user_id"] == query["user_id"]
            and row["status"] == query["status"]
            and row["_id"] > lower
        ]
        return self.page(sorted(data, key=lambda row: row["_id"])[:limit])

    @contextmanager
    def page(self, rows: list[Row]) -> Iterator[Iterator[Row]]:
        try:
            yield (BSON.encode(row).decode(codec_options=_CODEC) for row in rows)
        finally:
            self.closed += 1

    def by_id(self, query: Row, **options: Any) -> Row | None:
        if options:
            assert query == {
                "user_id": _USER,
                "status": "COMPLETED",
                "_id": {"$not": {"$type": "string"}},
            }
            assert options == {"projection": {"_id": 1}, "collation": {"locale": "simple"}}
            return None
        assert set(query) == {"_id", "user_id"} and query["user_id"] == _USER
        for row in self.rows:
            if row["_id"] == query["_id"] and row["user_id"] == _USER:
                return BSON.encode(row).decode(codec_options=_CODEC)
        return None

    def add(
        self, n: int = 1, kind: DocumentType = DocumentType.MD, *, attempt: int = 1
    ) -> tuple[Row, Path]:
        row = _row(n, kind, attempt=attempt)
        original = self.storage.resolve_path(row["original_path"])
        original.parent.mkdir(parents=True, exist_ok=True)
        original.write_bytes(_original(n, kind))
        art = row["artifact"]
        path = self.storage.resolve_path(art["manifest_path"])
        path.parent.mkdir(parents=True)
        (path.parent / "content.md").write_bytes(_TEXT.encode())
        manifest: Row = {
            "schema_version": 1,
            "document_id": row["_id"],
            "user_id": _USER,
            "attempt_count": attempt,
            "created_at": _AT.isoformat(),
            "parser": {"name": row["parser"]},
            "source": {
                key: row[key]
                for key in (
                    "file_name",
                    "file_type",
                    "file_size_bytes",
                    "file_sha256",
                    "original_path",
                )
            },
            "content": {
                "format": "plain_text" if kind == DocumentType.TXT else "markdown",
                "sha256": art["content_sha256"],
                "char_count": art["char_count"],
                "page_count": art["page_count"],
            },
        }
        if kind == DocumentType.PDF:
            manifest["parser"].update(model_version="vlm", language="ch")
            (path.parent / "images").mkdir()
            (path.parent / "images" / "图.png").write_bytes(_IMAGE)
            (path.parent / "layout.json").write_bytes(_LAYOUT)
            manifest["assets"] = [
                {"path": "images/图.png", "size_bytes": len(_IMAGE), "sha256": _sha(_IMAGE)}
            ]
            manifest["optional_artifacts"] = {
                "layout_path": "layout.json",
                "layout_size_bytes": len(_LAYOUT),
                "layout_sha256": _sha(_LAYOUT),
            }
        _dump(path, manifest)
        self.rows.append(row)
        return row, path


@pytest.fixture
def lib(tmp_path: Path) -> _Library:
    return _Library(tmp_path)


class TestA:
    def test_fixed_user(self, lib: _Library) -> None:
        lib.rows = [_row(1), dict(_row(2), user_id="other")]
        assert [r.document_id for r in lib.repo.iter_completed()] == [_id(1)]
        assert lib.queries == [{"user_id": _USER, "status": "COMPLETED"}]
        assert lib.repo.get_by_id(_id(2)) is None
        with pytest.raises(SourceError, match="用户未配置"):
            LocalDocumentSource(lib.repo, lib.storage, user_id=" ")

    def test_seek_pages_and_close(self, lib: _Library) -> None:
        lib.rows = [_row(i) for i in range(201, 0, -1)]
        stream = lib.repo.iter_completed()
        first = next(stream)
        assert first.document_id == _id(1) and first.created_at.tzinfo == UTC
        assert len(lib.queries) == lib.closed == 1
        assert [r.document_id for r in stream] == [_id(i) for i in range(2, 202)]
        assert lib.closed == 3
        assert [q.get("_id") for q in lib.queries] == [None, {"$gt": _id(100)}, {"$gt": _id(200)}]
        assert all(q["user_id"] == _USER and q["status"] == "COMPLETED" for q in lib.queries)
        lib.rows = lib.rows[1:]
        assert len(list(lib.repo.iter_completed())) == 200
        assert lib.closed == 6
        assert lib.collection.find_one.call_count == 2
        # 模拟满页后还存在不属于字符串比较范围的 BSON 主键。
        lib.collection.find_one.side_effect = None
        lib.collection.find_one.return_value = {"_id": b"invalid"}
        with pytest.raises(RepositoryError):
            next(lib.repo.iter_completed())

    def test_status_and_guard(self, lib: _Library) -> None:
        lib.rows = [dict(_row(i), status=s.value) for i, s in enumerate(DocumentStatus)]
        assert [r.status for r in lib.repo.iter_completed()] == [DocumentStatus.COMPLETED]
        lib.collection.find.side_effect = lambda *a, **k: lib.page([_row(2), _row(1)])
        with pytest.raises(RepositoryError) as exc:
            list(lib.repo.iter_completed())
        assert exc.value.code == "MONGO_READ_ERROR"
        lib.collection.find.side_effect = lambda *a, **k: lib.page([dict(_row(1), user_id="other")])
        with pytest.raises(SourceError) as wrong:
            lib.source.snapshot()
        assert wrong.value.document_id is None

    def test_bad_record_and_cursor_failure(self, lib: _Library) -> None:
        for change in ({"created_at": "secret"}, {"attempt_id": None}, {"_id": "secret"}):
            lib.rows = [dict(_row(1), **change)]
            with pytest.raises(SourceError) as error:
                lib.source.snapshot()
            assert error.value.code == "SOURCE_RECORD_INVALID"
            assert error.value.document_id == (None if "_id" in change else _id(1))
            assert "secret" not in str(error.value)
        for failure in (OperationFailure("secret"), ConnectionFailure("secret")):
            lib.collection.find.side_effect = failure
            with pytest.raises(SourceError) as error:
                lib.source.snapshot()
            assert error.value.code == "SOURCE_UNAVAILABLE" and "secret" not in str(error.value)
        cursor = MagicMock()
        cursor.__enter__.return_value.__iter__.side_effect = ConnectionFailure("lost")
        lib.collection.find.side_effect = None
        lib.collection.find.return_value = cursor
        with pytest.raises(RepositoryError) as lost:
            list(lib.repo.iter_completed())
        assert lost.value.code == "MONGO_CONNECTION_ERROR"
        cursor.__exit__.assert_called_once()


class TestB:
    def test_v1_and_exact_unicode(self, lib: _Library) -> None:
        for i, kind in enumerate(DocumentType):
            lib.add(i, kind)
        source: DocumentSource = lib.source
        snap = source.snapshot()
        docs = [source.read(item) for item in snap.entries]
        assert [d.file_type for d in docs] == list(DocumentType)
        assert [d.parser for d in docs] == list(ParserType)
        assert [d.content_format for d in docs] == [
            ContentFormat.MARKDOWN,
            ContentFormat.PLAIN_TEXT,
            ContentFormat.MARKDOWN,
        ]
        assert all(d.text == _TEXT and d.validation_ms >= 0 for d in docs)
        assert docs[-1].page_count == 3 and docs[0].page_count is None
        assert docs[0].file_name == "资料 0.md" and "资料" not in repr(docs[0])
        assert "知识库" not in repr(docs[0])
        path = lib.storage.resolve_path(snap.entries[0].manifest_path)
        data = json.loads(path.read_bytes())
        assert "attempt_id" not in data
        _dump(path, dict(data, schema_version=2))
        with pytest.raises(SourceError) as error:
            source.snapshot()
        assert error.value.code == "SOURCE_ARTIFACT_INVALID"

    def test_unsafe_paths(self, lib: _Library) -> None:
        row, path = lib.add(1, DocumentType.PDF)
        saved = row["artifact"].copy()
        for bad in (
            "../a",
            r"C:\doc\manifest.json",
            "//host/share/a",
            "x:ads",
            "NUL",
            "a\\b",
            "a. ",
        ):
            row["artifact"]["manifest_path"] = bad
            with pytest.raises(SourceError) as error:
                lib.source.snapshot()
            assert error.value.code == "SOURCE_RECORD_INVALID"
            assert str(lib.storage.root) not in str(error.value)
        row["artifact"] = saved
        data = json.loads(path.read_bytes())
        data["assets"][0]["path"] = "images/../secret"
        _dump(path, data)
        with pytest.raises(SourceError) as error:
            lib.source.snapshot()
        assert error.value.code == "SOURCE_ARTIFACT_INVALID"

    def test_document_user_and_attempt(self, lib: _Library) -> None:
        row, path = lib.add(attempt=2)
        data = json.loads(path.read_bytes())
        for change in ({"user_id": "other"}, {"document_id": _id(2)}, {"attempt_count": 1}):
            _dump(path, dict(data, **change))
            with pytest.raises(SourceError) as error:
                lib.source.snapshot()
            assert error.value.document_id == row["_id"]
        _dump(path, data)
        other = LocalDocumentSource(lib.repo, lib.storage, user_id="other")
        with pytest.raises(SourceError) as mismatch:
            other.snapshot()
        assert mismatch.value.code == "SOURCE_USER_MISMATCH"
        row["artifact"]["content_path"] = f"{attempt_key(row['_id'], 1)}/content.md"
        with pytest.raises(SourceError) as error:
            lib.source.snapshot()
        assert error.value.code == "SOURCE_RECORD_INVALID"

    def test_source_metadata_and_original(self, lib: _Library) -> None:
        row, _ = lib.add()
        for key, wrong in (
            ("file_name", "secret.md"),
            ("file_size_bytes", 1),
            ("file_sha256", "0" * 64),
            ("parser", "text"),
            ("file_type", "txt"),
        ):
            old = row[key]
            row[key] = wrong
            with pytest.raises(SourceError) as error:
                lib.source.snapshot()
            assert error.value.document_id == row["_id"] and "secret" not in str(error.value)
            row[key] = old
        original = lib.storage.resolve_path(row["original_path"])
        original.write_bytes(b"x" * row["file_size_bytes"])
        with pytest.raises(SourceError) as error:
            lib.source.snapshot()
        assert error.value.code == "SOURCE_ARTIFACT_INVALID"
        original.unlink()
        with pytest.raises(SourceError):
            lib.source.snapshot()

    def test_content_changed_after_validation(
        self, lib: _Library, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, path = lib.add()
        (entry,) = lib.source.snapshot().entries
        validate = lib.storage.validate_artifacts
        content = path.parent / "content.md"

        def change(original_path: str, artifact: DocumentArtifact) -> DocumentManifest:
            result = validate(original_path, artifact)
            content.write_bytes(_TEXT.replace("尾", "首").encode())
            return result

        monkeypatch.setattr(lib.storage, "validate_artifacts", change)
        with pytest.raises(SourceError) as error:
            lib.source.read(entry)
        assert error.value.code == "SOURCE_CONTENT_INVALID"
        assert error.value.document_id == entry.document_id

    def test_declared_and_extra_files(self, lib: _Library) -> None:
        _, path = lib.add(1, DocumentType.PDF)
        for relative in ("layout.json", "images/图.png"):
            part = path.parent / relative
            saved = part.read_bytes()
            part.write_bytes(b"x" * len(saved))
            with pytest.raises(SourceError):
                lib.source.snapshot()
            part.unlink()
            with pytest.raises(SourceError):
                lib.source.snapshot()
            part.write_bytes(saved)
        (path.parent / "unexpected.txt").write_bytes(b"x")
        with pytest.raises(SourceError) as error:
            lib.source.snapshot()
        assert error.value.code == "SOURCE_ARTIFACT_INVALID"

    def test_encoding_lf_length_and_format(self, lib: _Library) -> None:
        row, path = lib.add()
        data = json.loads(path.read_bytes())
        for raw, count in (
            (b"\xff", 1),
            (b"x\r\n", 3),
            (b"   ", 3),
            ("\ufeffx".encode(), 2),
            (_TEXT.encode(), 1),
        ):
            (path.parent / "content.md").write_bytes(raw)
            row["artifact"].update(content_sha256=_sha(raw), char_count=count)
            data["content"].update(sha256=_sha(raw), char_count=count)
            _dump(path, data)
            with pytest.raises(SourceError) as error:
                lib.source.snapshot()
            assert error.value.code == "SOURCE_ARTIFACT_INVALID"
        row["artifact"]["char_count"] = len(_TEXT)
        data["content"].update(char_count=len(_TEXT), format="plain_text")
        _dump(path, data)
        with pytest.raises(SourceError):
            lib.source.snapshot()


class TestC:
    def test_stable_frozen_snapshot(self, lib: _Library) -> None:
        lib.add(2, DocumentType.TXT)
        lib.add(1)
        snap = lib.source.snapshot()
        assert snap.user_key == _sha(_USER.encode())
        assert [e.document_id for e in snap.entries] == [_id(1), _id(2)]
        lib.rows.reverse()
        assert lib.source.snapshot().fingerprint == snap.fingerprint
        dumped = snap.model_dump_json()
        assert _USER not in dumped and "知识库" not in dumped and "资料" not in dumped
        assert CorpusSnapshot.model_validate_json(dumped) == snap
        assert len(snap.fingerprint) == 64
        with pytest.raises(ValidationError):
            setattr(snap.entries[0], "attempt_count", 2)
        for entries in (tuple(reversed(snap.entries)), snap.entries * 2, ()):
            with pytest.raises(ValidationError):
                CorpusSnapshot(user_key=snap.user_key, entries=entries)
        with pytest.raises(ValidationError):
            CorpusSnapshot(user_key="0" * 64, entries=snap.entries)
        lib.source.verify_snapshot(snap)

    def test_empty_and_no_fallback(self, lib: _Library) -> None:
        with pytest.raises(SourceError) as error:
            lib.source.snapshot()
        assert error.value.code == "SOURCE_EMPTY"
        assert not lib.storage.root.exists()
        row, path = lib.add()
        (path.parent.parent / "99").mkdir()
        row["status"] = "PROCESSING"
        with pytest.raises(SourceError) as error:
            lib.source.snapshot()
        assert error.value.code == "SOURCE_EMPTY"
        row["status"] = "COMPLETED"
        assert lib.source.snapshot().entries[0].attempt_count == 1
        _, broken = lib.add(2, DocumentType.TXT)
        broken.unlink()
        with pytest.raises(SourceError) as error:
            lib.source.snapshot()
        assert error.value.document_id == _id(2)

    def test_membership_and_attempt_drift(self, lib: _Library) -> None:
        row, _ = lib.add()
        snap = lib.source.snapshot()
        (entry,) = snap.entries
        lib.add(2, DocumentType.TXT)
        with pytest.raises(SourceError) as added:
            lib.source.verify_snapshot(snap)
        assert added.value.code == "SOURCE_STALE" and added.value.document_id == _id(2)
        assert lib.source.read(entry).text == _TEXT
        lib.rows.pop()
        row["attempt_id"] = str(uuid4())
        assert lib.source.snapshot().fingerprint != snap.fingerprint
        with pytest.raises(SourceError) as changed:
            lib.source.verify_snapshot(snap)
        assert changed.value.code == "SOURCE_STALE"
        with pytest.raises(SourceError):
            lib.source.read(entry)
        row["attempt_id"] = entry.attempt_id
        row["status"] = "FAILED"
        with pytest.raises(SourceError):
            lib.source.verify_snapshot(snap)
        lib.rows.clear()
        with pytest.raises(SourceError) as removed:
            lib.source.verify_snapshot(snap)
        assert removed.value.code == "SOURCE_STALE"
        with pytest.raises(SourceError):
            lib.source.read(entry)

    def test_recheck_files_and_ownership(self, lib: _Library) -> None:
        row, path = lib.add(1, DocumentType.PDF)
        snap = lib.source.snapshot()
        (entry,) = snap.entries
        other = LocalDocumentSource(lib.repo, lib.storage, user_id="other")
        with pytest.raises(SourceError):
            other.read(entry)
        with pytest.raises(SourceError):
            other.verify_snapshot(snap)
        lib.collection.find_one.assert_not_called()
        row["user_id"] = "other"
        with pytest.raises(SourceError):
            lib.source.read(entry)
        row["user_id"] = _USER
        (path.parent / "images" / "图.png").write_bytes(b"x" * len(_IMAGE))
        with pytest.raises(SourceError) as corrupt:
            lib.source.verify_snapshot(snap)
        assert corrupt.value.code == "SOURCE_ARTIFACT_INVALID"
        data = json.loads(path.read_bytes())
        data["assets"][0]["sha256"] = _sha(b"x" * len(_IMAGE))
        _dump(path, data)
        with pytest.raises(SourceError) as changed:
            lib.source.verify_snapshot(snap)
        assert changed.value.code == "SOURCE_STALE"
        with pytest.raises(SourceError):
            lib.source.read(entry)

    def test_read_only(self, lib: _Library) -> None:
        _, path = lib.add()

        def inventory() -> dict[Path, tuple[int, bytes]]:
            return {
                p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else b"")
                for p in lib.storage.root.rglob("*")
            }

        before = inventory()
        snap = lib.source.snapshot()
        (entry,) = snap.entries
        assert lib.source.read(entry).text == _TEXT
        lib.source.verify_snapshot(snap)
        assert before == inventory()
        assert entry.manifest_sha256 == _sha(path.read_bytes())
        assert [c[0] for c in lib.collection.method_calls] == ["find", "find_one", "find"]
        assert lib.closed == 2
