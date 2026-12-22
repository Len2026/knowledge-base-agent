"""5B.5 使用真实 Schema、切片器和临时目录，替换数据库传输与模型。"""

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from pymilvus.client.types import LoadState

from knowledge_base_agent.config.settings import AppSettings, MongoSettings, Settings
from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.documents.models import ContentFormat, DocumentType, ParserType
from knowledge_base_agent.documents.storage import LocalStorage
from knowledge_base_agent.integrations.milvus.schema import INDEX_NAME, SCALARS, VECTOR
from knowledge_base_agent.integrations.milvus.store import SCHEMA_HASH, MilvusIndexStore
from knowledge_base_agent.retrieval.chunking import DocumentChunker
from knowledge_base_agent.retrieval.config import RetrievalSettings
from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
from knowledge_base_agent.retrieval.index_service import IndexService
from knowledge_base_agent.retrieval.models import (
    CorpusSnapshot,
    IndexRecipe,
    IndexScope,
    PhysicalIndex,
    SourceDocument,
    SourceEntry,
)
from knowledge_base_agent.retrieval.token_budget import TokenBudget
from scripts import index_documents as cli

_USER = "a" * 64
_PRIVATE = "仅供测试的私人正文"
Row = dict[str, Any]


class _Tokens:
    fingerprint = "b" * 64

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [(i, i + 1) for i in range(len(text))]

    def count(self, text: str, *, special: bool = False, pair: str | None = None) -> int:
        return len(text) + len(pair or "") + (2 if special else 0)

    def pair_overhead(self) -> int:
        return 4


class _Source:
    def __init__(self) -> None:
        self.docs: dict[str, SourceDocument] = {}
        self.add(_PRIVATE)

    def add(self, text: str) -> str:
        key = str(uuid4())
        entry = SourceEntry(
            user_key=_USER,
            document_id=key,
            attempt_id=str(uuid4()),
            attempt_count=1,
            file_sha256="1" * 64,
            content_sha256=hashlib.sha256(text.encode()).hexdigest(),
            manifest_path=f"documents/{key}/attempts/1/manifest.json",
            manifest_sha256="2" * 64,
        )
        self.docs[key] = SourceDocument(
            entry=entry,
            file_name="秘密 文件.md",
            file_type=DocumentType.MD,
            parser=ParserType.MARKDOWN,
            content_format=ContentFormat.MARKDOWN,
            page_count=None,
            text=text,
            validation_ms=0,
        )
        return key

    def snapshot(self) -> CorpusSnapshot:
        if not self.docs:
            raise RetrievalError("empty", code="SOURCE_EMPTY")
        return CorpusSnapshot(
            user_key=_USER, entries=tuple(self.docs[i].entry for i in sorted(self.docs))
        )

    def read(self, entry: SourceEntry) -> SourceDocument:
        return self.docs[entry.document_id]

    def verify_snapshot(self, snapshot: CorpusSnapshot) -> None:
        if self.snapshot() != snapshot:
            raise RetrievalError("changed", code="SOURCE_STALE")


class _Encoder:
    def __init__(self) -> None:
        self.calls = 0

    def embed_documents(self, passages: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return [[1.0] + [0.0] * 1023 for _ in passages]


class _Remote:
    """所有向量相同，抽检故意返回最后一条，验证同分容忍。"""

    def __init__(self) -> None:
        self.rows: dict[str, list[Row]] = {"knowledge_chunks": [{"old": "untouched"}]}
        self.details: dict[str, Row] = {}
        self.indexes: dict[str, Row] = {}
        self.loaded: set[str] = set()
        self.batches: list[int] = []
        self.flushes = 0
        self.last_filter = ""
        self.fault = ""

    def has_collection(self, collection_name: str, **kw: Any) -> bool:
        return collection_name in self.rows

    def create_collection(
        self, collection_name: str, schema: Any, consistency_level: str, **kw: Any
    ) -> None:
        assert collection_name not in self.rows and consistency_level == "Strong"
        self.rows[collection_name] = []
        self.details[collection_name] = dict(
            schema.to_dict(),
            collection_id=len(self.rows),
            collection_name=collection_name,
            consistency_level_name=consistency_level,
        )

    def describe_collection(self, collection_name: str, **kw: Any) -> Row:
        return self.details[collection_name]

    def create_index(self, collection_name: str, index_params: Any, sync: bool, **kw: Any) -> None:
        assert not sync
        (index,) = list(index_params)
        self.indexes[collection_name] = dict(index.to_dict(), state="Finished")

    def describe_index(self, collection_name: str, index_name: str, **kw: Any) -> Row:
        assert index_name == INDEX_NAME
        return self.indexes[collection_name]

    def insert(self, collection_name: str, data: list[Row], **kw: Any) -> Row:
        assert kw["timeout"] is None and kw["retry_times"] == 0 and not kw["retry_on_rate_limit"]
        assert collection_name != "knowledge_chunks"
        self.batches.append(len(data))
        self.rows[collection_name].extend(data)
        if self.fault == "unknown":
            raise TimeoutError(_PRIVATE)
        return {
            "insert_count": len(data),
            "ids": [] if self.fault == "receipt" else [r["chunk_id"] for r in reversed(data)],
        }

    def flush(self, collection_name: str, **kw: Any) -> None:
        assert self.rows[collection_name]
        self.flushes += 1

    def get_load_state(self, collection_name: str, **kw: Any) -> Row:
        return {"state": LoadState.Loaded if collection_name in self.loaded else LoadState.NotLoad}

    def load_collection(self, collection_name: str, **kw: Any) -> None:
        self.loaded.add(collection_name)

    def query(self, collection_name: str, **kw: Any) -> list[Row]:
        assert kw["consistency_level"] == "Strong" and kw["filter"] == ""
        return [{"count(*)": len(self.rows[collection_name]) + int(self.fault == "count")}]

    def get(self, collection_name: str, ids: list[str], **kw: Any) -> list[Row]:
        assert kw["consistency_level"] == "Strong" and len(ids) <= 256
        return [dict(r) for r in reversed(self.rows[collection_name]) if r["chunk_id"] in ids]

    def search(self, collection_name: str, **kw: Any) -> list[list[Row]]:
        assert (
            kw["consistency_level"] == "Strong" and kw["search_params"]["metric_type"] == "COSINE"
        )
        self.last_filter = kw["filter"]
        row = self.rows[collection_name][-1]
        return [
            [
                {
                    "id": row["chunk_id"],
                    "entity": {k: row[k] for k in SCALARS},
                    "distance": 0.8 if self.fault == "search" else 1.0,
                }
            ]
        ]


class _Case:
    def __init__(self, root: Path):
        self.source = _Source()
        self.encoder = _Encoder()
        self.remote = _Remote()
        self.scope = IndexScope(user_key=_USER, prefix="kba_test", environment="e" * 64)
        self.catalog = IndexCatalog(LocalStorage(root), self.scope)
        self.store = MilvusIndexStore(self.remote, self.scope)
        self.worker = DocumentChunker(TokenBudget(_Tokens(), _Tokens()))
        self.recipe = IndexRecipe(
            settings_fingerprint=self.worker.fingerprint,
            schema_fingerprint=SCHEMA_HASH,
            weight_sha256="f" * 64,
            config_sha256="d" * 64,
            tokenizer_fingerprint="b" * 64,
            precision="fp32",
            flagembedding="1.4.2",
            torch="2.15.0",
        )
        self.service = IndexService(
            self.source, self.worker, self.encoder, self.store, self.catalog, lambda: self.recipe
        )
        self.base = root / "retrieval" / _USER[:12]

    def publish(self) -> Row:
        report = self.service.build(force=True)
        return self.service.activate(report["build_id"])

    def pointer(self) -> bytes:
        return (self.base / "active.json").read_bytes()


@pytest.fixture
def case(tmp_path: Path) -> _Case:
    return _Case(tmp_path / "中文 数据")


def _error(exc: pytest.ExceptionInfo[RetrievalError], code: str) -> None:
    assert exc.value.code == code and _PRIVATE not in str(exc.value)


class TestA:
    def test_schema_and_private_payload(self, case: _Case) -> None:
        out = case.service.build()
        name = out["collection"]
        assert name == f"kba_test_{_USER[:12]}_{out['build_id']}"
        schema = case.remote.details[name]
        assert not schema["enable_dynamic_field"] and not schema["auto_id"]
        fields = {f["name"]: f for f in schema["fields"]}
        assert fields["chunk_id"]["is_primary"] and fields[VECTOR]["params"]["dim"] == 1024
        (row,) = case.remote.rows[name]
        assert set(row) == set(fields) == {*SCALARS, VECTOR}
        for path in case.base.rglob("*.json"):
            raw = path.read_text(encoding="utf-8")
            assert _PRIVATE not in raw and "秘密" not in raw and str(case.base) not in raw
        assert case.remote.rows["knowledge_chunks"] == [{"old": "untouched"}]

    def test_collision_and_no_reopen(self, case: _Case) -> None:
        out = case.service.build()
        _, m = case.catalog.read(out["build_id"])
        for store in (case.store, MilvusIndexStore(case.remote, case.scope, out["collection"])):
            with pytest.raises(RetrievalError):
                store.create(m.target)
            with pytest.raises(RetrievalError):
                store.insert(m.target, case.remote.rows[out["collection"]])
        assert case.remote.batches == [1]

    def test_flat_cosine_loaded_and_identity(self, case: _Case) -> None:
        out = case.service.build()
        name = out["collection"]
        assert case.remote.indexes[name] == dict(
            field_name=VECTOR,
            index_type="FLAT",
            index_name=INDEX_NAME,
            metric_type="COSINE",
            state="Finished",
        )
        assert name in case.remote.loaded
        case.remote.details[name]["collection_id"] += 1
        with pytest.raises(RetrievalError) as exc:
            case.service.activate(out["build_id"])
        _error(exc, "INDEX_OWNER_MISMATCH")
        assert case.catalog.active() is None

    def test_strong_filters_and_tie(self, case: _Case) -> None:
        case.source.add("同分候选")
        out = case.publish()
        assert (
            case.remote.last_filter == f'user_key == "{_USER}" and build_id == "{out["build_id"]}"'
        )
        assert out["chunks"] == 2 and case.remote.flushes == 1
        case.remote.fault = "search"
        with pytest.raises(RetrievalError) as exc:
            case.service.build()
        _error(exc, "INDEX_SELF_SEARCH_FAILED")

    def test_full_readback_and_schema_drift(self, case: _Case) -> None:
        out = case.service.build()
        row = case.remote.rows[out["collection"]][0]
        row["attempt_count"] = 2
        with pytest.raises(RetrievalError) as exc:
            case.service.activate(out["build_id"])
        _error(exc, "INDEX_READBACK_MISMATCH")
        row["attempt_count"] = 1
        case.remote.details[out["collection"]]["enable_dynamic_field"] = True
        with pytest.raises(RetrievalError) as exc:
            case.service.activate(out["build_id"])
        _error(exc, "INDEX_SCHEMA_MISMATCH")


class TestB:
    def test_business_guard_and_plan(
        self, case: _Case, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        settings = Settings()
        monkeypatch.setattr(cli, "load_settings", lambda: settings)
        forbidden = MagicMock(side_effect=AssertionError("unexpected I/O"))
        monkeypatch.setattr(cli, "connect", forbidden)
        monkeypatch.setattr(cli, "create_mongo_client", forbidden)
        for args in (
            ["--build"],
            ["--activate", "a" * 32],
            ["--rollback"],
            ["--build", "--profile", "acceptance"],
        ):
            assert cli.main(args) == 3
            assert not json.loads(capsys.readouterr().out)["ok"]
        forbidden.assert_not_called()
        for args in (
            ["--plan", "--build"],
            ["--plan", "--force-rebuild"],
            ["--activate", "../bad"],
        ):
            with pytest.raises(SystemExit) as error:
                cli.main(args)
            assert error.value.code == 2
        user = settings.app.default_user_id
        client = MagicMock()
        cursor = client.__getitem__.return_value.__getitem__.return_value.find.return_value
        cursor.__enter__.return_value = [
            dict(_id="1", user_id=user, status=s) for s in ("PENDING", "FAILED", "PROCESSING")
        ]
        monkeypatch.setattr(cli.TokenBudget, "from_local", lambda *a, **kw: case.worker.budget)
        report = cli._plan(settings, client, MagicMock(), case.catalog.storage, MagicMock())
        assert report["excluded"] == {"PENDING": 1, "PROCESSING": 1, "FAILED": 1}
        assert report["error_code"] == "SOURCE_EMPTY" and not case.base.exists()

    def test_isolated_profile_and_scope(
        self, case: _Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
        cfg = Settings(
            app=AppSettings(default_user_id=cli.ACCEPT_USER, data_dir=Path(cli.ACCEPT_DIR)),
            mongo=MongoSettings(database=cli.ACCEPT_DB),
            retrieval=RetrievalSettings(collection_prefix=cli.ACCEPT_PREFIX),
        )
        cli.check_acceptance(cfg)
        import pymilvus

        constructor = MagicMock()
        with monkeypatch.context() as patch:
            patch.setattr(pymilvus, "MilvusClient", constructor)
            local = cfg.milvus.model_copy(update={"uri": "http://localhost:19530"})
            with pytest.raises(RetrievalError):
                cli.connect(local, database="")
            constructor.assert_not_called()
            cli.connect(local, database=cli.ACCEPT_MILVUS_DB)
            assert constructor.call_args.kwargs["db_name"] == "kba_stage5b_accept"
        for key, value in (
            ("app", AppSettings()),
            ("mongo", MongoSettings()),
            ("retrieval", RetrievalSettings()),
        ):
            with pytest.raises(RetrievalError):
                cli.check_acceptance(cfg.model_copy(update={key: value}))
        case.publish()
        other = case.scope.model_copy(update={"user_key": _USER[:12] + "f" * 52})
        with pytest.raises(RetrievalError):
            IndexCatalog(case.catalog.storage, other).active()
        with pytest.raises(RetrievalError):
            case.catalog.read("../" + uuid4().hex)

    def test_batches_and_readback_order(self, case: _Case) -> None:
        case.source.docs.clear()
        case.source.add("\n".join(f"# section {i}" for i in range(257)))
        report = case.service.build()
        assert report["chunks"] == 257 and case.remote.batches == [256, 1]
        assert case.remote.flushes == 1 and case.catalog.active() is None
        assert case.service.activate(report["build_id"])["outcome"] == "ACTIVE"

    def test_ready_then_unchanged(self, case: _Case) -> None:
        old = case.publish()
        before = case.pointer()
        calls = case.encoder.calls
        current = case.service.build()
        assert current["outcome"] == "UNCHANGED" and current["build_id"] == old["build_id"]
        assert (
            case.pointer() == before and case.encoder.calls == calls and case.remote.batches == [1]
        )

    def test_force_and_changed_snapshot(self, case: _Case) -> None:
        first = case.publish()
        second = case.service.build(force=True)
        case.source.add("新增文档")
        third = case.service.build()
        assert len({x["collection"] for x in (first, second, third)}) == 3
        assert third["documents"] == 2 and case.catalog.status()["build_id"] == first["build_id"]
        assert case.remote.rows["knowledge_chunks"] == [{"old": "untouched"}]


class TestC:
    def test_count_mismatch(self, case: _Case) -> None:
        case.publish()
        before = case.pointer()
        case.remote.fault = "count"
        with pytest.raises(RetrievalError) as exc:
            case.service.build(force=True)
        _error(exc, "INDEX_COUNT_MISMATCH")
        assert case.pointer() == before
        assert any(v["state"] == "FAILED" for v in case.catalog.status()["versions"])

    def test_no_insert_replay(self, case: _Case) -> None:
        case.publish()
        before = case.pointer()
        for fault, code in (
            ("unknown", "INDEX_INSERT_UNKNOWN"),
            ("receipt", "INDEX_INSERT_MISMATCH"),
        ):
            case.remote.fault = fault
            with pytest.raises(RetrievalError) as exc:
                case.service.build(force=True)
            _error(exc, code)
            target = case.service.attempt
            assert target and len(case.remote.rows[target.collection]) == 1
            with pytest.raises(RetrievalError):
                case.service.activate(target.build_id)
            assert case.pointer() == before
        assert case.remote.batches == [1, 1, 1] and case.remote.flushes == 1

    def test_drift_before_ready_and_activate(
        self, case: _Case, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ready = case.service.build()
        case.source.add("新增")
        with pytest.raises(RetrievalError) as exc:
            case.service.activate(ready["build_id"])
        _error(exc, "SOURCE_STALE")
        verify = case.source.verify_snapshot

        def changed(snapshot: CorpusSnapshot) -> None:
            case.source.add("构建中新增")
            verify(snapshot)

        monkeypatch.setattr(case.source, "verify_snapshot", changed)
        with pytest.raises(RetrievalError) as exc:
            case.service.build()
        _error(exc, "SOURCE_STALE")
        assert case.catalog.active() is None
        assert sorted(v["state"] for v in case.catalog.status()["versions"]) == ["FAILED", "READY"]

    def test_tampered_ready(self, case: _Case) -> None:
        case.publish()
        before = case.pointer()
        out = case.service.build(force=True)
        folder = case.base / "builds" / out["build_id"]
        row = case.remote.rows[out["collection"]][0]
        row[VECTOR] = [0.0, 1.0] + [0.0] * 1022
        with pytest.raises(RetrievalError) as exc:
            case.service.activate(out["build_id"])
        _error(exc, "INDEX_READBACK_MISMATCH")
        row[VECTOR] = [1.0] + [0.0] * 1023
        for path in (next((folder / "docs").glob("*.json")), folder / "manifest.json"):
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with pytest.raises(RetrievalError) as exc:
                case.service.activate(out["build_id"])
            _error(exc, "INDEX_CATALOG_INVALID")
            assert case.pointer() == before
            path.write_bytes(original)

    def test_recipe_and_foreign_scope(self, case: _Case) -> None:
        out = case.service.build()
        _, meta = case.catalog.read(out["build_id"])
        foreign = PhysicalIndex(
            scope=case.scope.model_copy(update={"environment": "a" * 64}),
            build_id=meta.target.build_id,
            nonce=meta.target.nonce,
        )
        with pytest.raises(RetrievalError) as exc:
            case.store.create(foreign)
        _error(exc, "INDEX_SCOPE_MISMATCH")
        case.recipe = case.recipe.model_copy(update={"config_sha256": "0" * 64})
        with pytest.raises(RetrievalError) as exc:
            case.service.activate(out["build_id"])
        _error(exc, "INDEX_RECIPE_CHANGED")
        assert case.catalog.active() is None

    def test_interrupt(self, case: _Case, monkeypatch: pytest.MonkeyPatch) -> None:
        case.publish()
        before = case.pointer()
        with monkeypatch.context() as patch:
            patch.setattr(case.encoder, "embed_documents", MagicMock(side_effect=KeyboardInterrupt))
            with pytest.raises(KeyboardInterrupt):
                case.service.build(force=True)
        status = case.catalog.status()
        assert not status["locked"] and case.pointer() == before
        assert any(v["state"] == "FAILED" for v in status["versions"])
        assert case.remote.batches == [1]
        assert case.service.build(force=True)["outcome"] == "READY"


class TestD:
    def test_locked_and_abandoned(self, case: _Case) -> None:
        path = case.base / "build.lock"
        with case.catalog.writer():
            token = path.read_bytes()
            with pytest.raises(RetrievalError) as exc:
                case.service.build()
            _error(exc, "INDEX_LOCKED")
            assert path.read_bytes() == token
        assert not path.exists()
        path.write_bytes(b"unknown-owner")
        with pytest.raises(RetrievalError) as exc:
            case.service.rollback()
        _error(exc, "INDEX_LOCKED")
        assert path.read_bytes() == b"unknown-owner" and not case.remote.batches

    def test_windows_replace(self, case: _Case, monkeypatch: pytest.MonkeyPatch) -> None:
        case.publish()
        before = case.pointer()
        out = case.service.build(force=True)
        original = os.replace
        calls = 0

        def busy(src: Any, dst: Any) -> None:
            nonlocal calls
            assert Path(src).parent == Path(dst).parent == case.base
            calls += 1
            if calls <= 5:
                raise PermissionError
            original(src, dst)

        monkeypatch.setattr(os, "replace", busy)
        with pytest.raises(RetrievalError) as exc:
            case.service.activate(out["build_id"])
        _error(exc, "INDEX_PUBLISH_FAILED")
        assert case.pointer() == before and calls == 4 and not list(case.base.glob("*.tmp"))
        assert case.service.activate(out["build_id"])["outcome"] == "ACTIVE"
        assert calls == 6 and case.pointer() != before and not list(case.base.glob("*.tmp"))

    def test_stale_generation_even_after_rollback(self, case: _Case) -> None:
        first = case.publish()
        next_id = case.service.build(force=True)["build_id"]
        stale = case.service.build(force=True)["build_id"]
        case.service.activate(next_id)
        for expected in (next_id, first["build_id"]):
            if expected != next_id:
                case.service.rollback()
            before = case.pointer()
            with pytest.raises(RetrievalError) as exc:
                case.service.activate(stale)
            _error(exc, "INDEX_STALE_BASE")
            assert case.catalog.status()["build_id"] == expected and case.pointer() == before
        assert len(case.remote.rows) == 4

    def test_rollback_restore_and_missing_document(self, case: _Case) -> None:
        first = case.publish()
        with pytest.raises(RetrievalError) as exc:
            case.service.rollback()
        _error(exc, "INDEX_NO_PREVIOUS")
        old = next(iter(case.source.docs))
        extra = case.source.add("第二篇")
        second = case.publish()
        back = case.service.rollback()
        assert back["build_id"] == first["build_id"] and back["excluded_document_ids"] == [extra]
        assert case.catalog.status()["previous"] == second["build_id"]
        restored = case.service.rollback()
        assert restored["build_id"] == second["build_id"] and not restored["excluded_document_ids"]
        before = case.pointer()
        del case.source.docs[old]
        with pytest.raises(RetrievalError) as exc:
            case.service.rollback()
        _error(exc, "SOURCE_STALE")
        assert case.pointer() == before and case.remote.rows["knowledge_chunks"] == [
            {"old": "untouched"}
        ]
