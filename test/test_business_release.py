"""7.1d 使用临时业务目录、真实校准包与原子替换，所有外部传输和推理离线。"""

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
import test_business_index as biz
from test_business_calibration import _ARGS, _root, _setup
from test_business_diagnostics import _Run
from test_business_diagnostics import run as run
from test_business_index import lab as lab

from knowledge_base_agent.bootstrap import chat_runtime as rt
from knowledge_base_agent.bootstrap import knowledge_profile as profile
from knowledge_base_agent.bootstrap import retrieval_agent as boot
from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.integrations.milvus.store import SCALARS, MilvusIndexStore
from knowledge_base_agent.retrieval import index_catalog as cat
from knowledge_base_agent.retrieval.chunking import DocumentChunker
from knowledge_base_agent.retrieval.document_source import LocalDocumentSource
from knowledge_base_agent.retrieval.index_service import IndexService
from knowledge_base_agent.retrieval.search_service import pin_candidate
from scripts import index_documents as cli

Row = dict[str, Any]
_BASE = ["--profile", "business", "--confirm-business"]


def _activate(bid: str, cid: str, generation: str = "none") -> list[str]:
    return [
        *_BASE,
        "--activate",
        bid,
        "--approve-calibration",
        cid,
        "--expect-generation",
        generation,
    ]


def _undo(state: Row, number: int | None = None) -> list[str]:
    args = [
        *_BASE,
        "--rollback",
        "--expect-generation",
        state["generation"],
        "--expect-previous",
        state["previous"] or "none",
    ]
    if number is not None:
        args += ["--confirm-excluded", str(number)]
    return args


def _threshold(r: _Run, score: float | None) -> None:
    cfg = r.base.cfg
    r.base.cfg = cfg.model_copy(
        update={"retrieval": cfg.retrieval.model_copy(update={"min_score": score})}
    )


class _Site:
    def __init__(self, r: _Run, patch: pytest.MonkeyPatch):
        self.r = r
        self.command = r.base.run
        self.patch = patch
        self.ptr = r.catalog.storage.root / r.catalog.base / "active.json"
        self.legacy = self.ptr.parent / "reports" / "agent-calibration.json"
        self.a = r.bid
        _threshold(r, 0.5)
        _setup(r, patch)
        self.cid = r.run(*_ARGS)["calibration_id"]
        self.package = _root(r) / self.cid
        self.start = _activate(self.a, self.cid)
        patch.setattr(cli, "inspect_model", lambda *a: r.base.runtime.load.return_value)
        patch.setattr(boot, "BGERuntime", r.base.factory)
        patch.setattr(boot, "current_recipe", lambda rt: r.manifest.recipe)
        patch.setattr(boot, "BGEEmbedder", lambda rt: r.models)
        patch.setattr(boot, "BGEReranker", lambda rt: r.models)
        patch.setattr(boot, "create_mongo_client", r.base.mongo)
        patch.setattr(boot, "connect", r.base.connect)
        patch.setattr(boot, "create_chat_model", Mock(side_effect=AssertionError("未授权模型")))

    def second(self, *, extra: bool = True) -> list[str]:
        r = self.r
        base = r.base
        current = r.catalog.active()
        assert current
        if extra:
            base.lib.add(2)
            r.ready = self.command(biz._build(base.token(), 2))
            old = base.remote.search

            def search(collection_name: str, **kw: Any) -> list[list[Row]]:
                if kw["limit"] == 1:
                    return old(collection_name, **kw)
                return [
                    [
                        {"id": x["chunk_id"], "entity": {k: x[k] for k in SCALARS}, "distance": 1.0}
                        for x in base.remote.rows[collection_name]
                    ]
                ]

            self.patch.setattr(base.remote, "search", search)
        else:
            # 仅测试中模拟同快照的新物理版本，业务 CLI 不开放强制重建。
            cfg = base.cfg
            user = cfg.app.default_user_id
            repo = cli.MongoDocumentRepository(base.client, cfg.mongo.database, user_id=user)
            service = IndexService(
                LocalDocumentSource(repo, r.catalog.storage, user_id=user),
                DocumentChunker(base.runtime.budget),
                base.encoder,
                MilvusIndexStore(base.remote, r.catalog.scope, cfg.milvus.collection),
                r.catalog,
                lambda: r.manifest.recipe,
            )
            r.ready = service.build(force=True)
        r.bid = r.ready["build_id"]
        r.ref, r.manifest = pin_candidate(r.catalog, r.bid)
        r.folder = r.folder.parent / r.bid
        r.args[-1] = r.bid
        _setup(r, self.patch, pos=0.70)
        new = r.run(*_ARGS)
        assert new["min_score"] == 0.40
        _threshold(r, 0.40)
        return _activate(r.bid, new["calibration_id"], current.generation)

    def verify(self, cid: str, code: int = 0) -> Row:
        return self.r.run(
            "--verify-active", "--calibration-id", cid, "--questions", "frozen.json", code=code
        )


@pytest.fixture
def site(run: _Run, monkeypatch: pytest.MonkeyPatch) -> _Site:
    return _Site(run, monkeypatch)


def test_reject_before_settings_and_no_cross_profile(
    lab: biz._Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = Mock(side_effect=AssertionError("读取配置过早"))
    monkeypatch.setattr(cli, "load_settings", load)
    args = _activate("a" * 32, "b" * 64)
    for bad in (
        args[2:],
        args[:-2],
        args[:2] + args[3:],
        args[:5] + args[7:],
        [*_BASE, "--rollback"],
    ):
        assert lab.run(bad, 3)["error_code"] == "INDEX_BUSINESS_READ_ONLY"
    for bad in (
        [*args, "--expect-generation", "none"],
        [*args, "--confirm-excluded", "1"],
        [*args, "--rollback"],
        _activate("a" * 32, "c" * 55),
        ["--profile", "acceptance", *args[2:]],
        _activate("a" * 32, "b" * 64, "bad"),
    ):
        with pytest.raises(SystemExit) as e:
            cli.main(bad)
        assert e.value.code == 2
        lab.capture.readouterr()
    load.assert_not_called()
    lab.disconnected()


def test_first_release_and_same_command_do_not_roll_previous(site: _Site) -> None:
    status = site.command(["--status"])
    assert not status["remote_verified"] and status["releases"][0]["threshold_matches"]
    state = site.command(site.start)
    raw = site.ptr.read_bytes()
    pointer = site.r.catalog.active()
    assert pointer and pointer.schema_version == 2 and pointer.current_calibration_id == site.cid
    assert pointer.current == site.r.ref and not pointer.previous and state["remote_verified"]
    again = site.command(site.start)
    assert again["outcome"] == "ALREADY_ACTIVE" and site.ptr.read_bytes() == raw
    assert site.command(_undo(state), 3)["error_code"] == "INDEX_NO_PREVIOUS"
    assert not site.legacy.exists()


def test_threshold_lock_recipe_and_stale_generation(site: _Site) -> None:
    r = site.r
    for score in (None, 0.1):
        _threshold(r, score)
        assert site.command(site.start, 3)["error_code"] == "CALIBRATION_MISMATCH"
    _threshold(r, 0.5)
    assert site.command(_activate(r.bid, site.cid, "e" * 32), 3)["error_code"] == "INDEX_STALE_BASE"
    with r.catalog.writer():
        assert site.command(site.start, 3)["error_code"] == "INDEX_LOCKED"
    site.patch.setattr(cli, "_rank_identity", lambda _: "d" * 64)
    assert site.command(site.start, 3)["error_code"] == "INDEX_RECIPE_CHANGED"
    assert not site.ptr.exists()


def test_remote_owner_and_last_inventory_check(site: _Site) -> None:
    r = site.r
    row = r.base.remote.details[r.ready["collection"]]
    row["collection_id"] += 1
    assert site.command(site.start, 1)["error_code"] == "INDEX_OWNER_MISMATCH"
    row["collection_id"] -= 1
    original = cli._verify_inventory

    def change(*args: Any) -> None:
        r.base.lib.add(2)
        original(*args)

    site.patch.setattr(cli, "_verify_inventory", change)
    assert site.command(site.start, 3)["error_code"] == "INDEX_PLAN_MISMATCH"
    assert not site.ptr.exists()


def test_activate_b_rollback_a_and_no_reverse_on_repeat(site: _Site) -> None:
    a = site.command(site.start)
    args = site.second()
    b = site.command(args)
    assert b["previous"] == site.a and b["previous_calibration_id"] == site.cid
    assert b["calibration_id"] != site.cid and b["generation"] != a["generation"]
    assert site.command(args)["generation"] == b["generation"]
    undo = _undo(b, 1)
    assert site.command(undo, 3)["error_code"] == "CALIBRATION_MISMATCH"
    _threshold(site.r, 0.5)
    assert site.command(_undo(b), 3)["excluded_documents"] == 1
    assert site.command(_undo(b, 2), 3)["error_code"] == "INDEX_EXCLUDED_MISMATCH"
    assert (
        site.command(_undo({**b, "previous": "b" * 32}), 3)["error_code"]
        == "INDEX_PREVIOUS_MISMATCH"
    )
    back = site.command(undo)
    assert back["current"] == site.a and back["calibration_id"] == site.cid
    assert (
        back["previous_calibration_id"] == b["calibration_id"] and back["previous"] == b["current"]
    )
    assert back["excluded_documents"] == 1 and len(site.r.base.lib.rows) == 2
    raw = site.ptr.read_bytes()
    assert (
        site.command(undo, 3)["error_code"] == "INDEX_STALE_BASE" and site.ptr.read_bytes() == raw
    )


def test_missing_or_changed_historical_document_blocks_rollback(site: _Site) -> None:
    site.command(site.start)
    b = site.command(site.second())
    _threshold(site.r, 0.5)
    before = site.ptr.read_bytes()
    rows = site.r.base.lib.rows
    old = rows.pop(0)
    assert site.command(_undo(b, 1), 3)["error_code"] == "SOURCE_STALE"
    site.r.base.lib.add(1, attempt=2)
    assert old["attempt_count"] == 1
    assert site.command(_undo(b, 1), 3)["error_code"] == "SOURCE_STALE"
    assert site.ptr.read_bytes() == before


def test_same_fingerprint_wrong_package_and_scope(site: _Site) -> None:
    first = site.command(site.start)
    args = site.second(extra=False)
    r = site.r
    a = profile.read_calibration(r.catalog)
    other = site.command(["--status"])["releases"]
    assert len(other) == 2
    assert (
        site.command(_activate(r.bid, site.cid, first["generation"]), 3)["error_code"]
        == "CALIBRATION_RELEASE_INVALID"
    )
    b = site.command(args)
    assert (
        b["current"] != site.a and profile.read_calibration(r.catalog).fingerprint == a.fingerprint
    )
    assert profile.read_calibration(r.catalog).min_score != a.min_score


def test_v1_canonical_and_business_migration_stop(site: _Site) -> None:
    c = site.r.catalog
    with c.writer():
        c.switch(None, site.r.ref)
    original = site.ptr.read_bytes()
    assert b"calibration_id" not in original
    site.legacy.write_bytes((site.package / "agent-calibration.json").read_bytes())
    assert profile.read_calibration(c).min_score == 0.5
    assert site.command(site.start, 3)["error_code"] == "INDEX_MIGRATION_REQUIRED"
    assert site.ptr.read_bytes() == original


def test_v2_corruption_does_not_fall_back(site: _Site) -> None:
    site.command(site.start)
    file = site.package / "agent-calibration.json"
    site.legacy.write_bytes(file.read_bytes())
    file.unlink()
    assert not site.command(["--status"])["releases"][0]["valid"]
    with pytest.raises(RetrievalError) as e:
        profile.read_calibration(site.r.catalog)
    assert e.value.code == "CALIBRATION_RELEASE_INVALID"
    file.write_bytes(site.legacy.read_bytes())
    report = site.package / "report.json"
    report.write_bytes(report.read_bytes() + b" ")
    with pytest.raises(RetrievalError):
        profile.read_calibration(site.r.catalog)


def test_every_call_and_ready_reject_aba(site: _Site) -> None:
    site.command(site.start)
    r = site.r
    p = r.catalog.active()
    assert p
    with boot.open_search_service(
        r.base.cfg,
        r.catalog,
        database="default",
        calibration=profile.read_calibration(r.catalog),
        pointer=p,
    ) as svc:
        assert isinstance(svc, boot._BoundSearch)
        rt._verify(r.base.cfg, svc)
        model = Mock()
        model.ainvoke = AsyncMock(return_value=boot.AIMessage(content="ok"))
        guard = boot._GuardedClient(model)
        guard.service = svc
        site.patch.setattr(boot, "_tracing_v2_is_enabled", lambda: False)
        asyncio.run(guard.ainvoke([]))
        before = site.ptr.read_bytes()
        site.ptr.write_bytes(
            p.model_copy(update={"generation": uuid4().hex}).model_dump_json().encode()
        )
        with pytest.raises(RetrievalError) as e:
            asyncio.run(guard.ainvoke([]))
        assert e.value.code == "INDEX_ACTIVE_CHANGED" and model.ainvoke.await_count == 1
        site.ptr.write_bytes(before)
        with pytest.raises(RetrievalError):
            rt._verify(r.base.cfg, svc)


def test_verify_active_formal_search_wrong_set_and_replay(site: _Site) -> None:
    site.r.write("other-draft.json", {**site.r.draft(), "dataset_id": "different"})
    site.r.run("--locate", "--questions", "other-draft.json", "--output", "other.json")
    site.command(site.start)
    r = site.r
    r.models.queries.clear()
    result = site.verify(site.cid)
    assert result["positives_passed"] == 6 and result["negatives_passed"] == 4
    assert len(r.models.queries) == 10
    assert site.verify("0" * 64, 3)["error_code"] == "INDEX_ACTIVE_CHANGED"
    site.patch.setattr(r.models, "score", lambda q, p: [0.0] * len(p))
    assert site.verify(site.cid, 3)["error_code"] == "CALIBRATION_REPLAY_MISMATCH"
    wrong = r.run(
        "--verify-active", "--calibration-id", site.cid, "--questions", "other.json", code=3
    )
    assert wrong["error_code"] == "CALIBRATION_RELEASE_INVALID"


def test_changed_pointer_during_calibration_read(site: _Site) -> None:
    site.command(site.start)
    original = profile.read_release
    p = site.r.catalog.active()
    assert p

    def switch(*a: Any, **kw: Any) -> Any:
        result = original(*a, **kw)
        site.ptr.write_bytes(
            p.model_copy(update={"generation": uuid4().hex}).model_dump_json().encode()
        )
        return result

    site.patch.setattr(profile, "read_release", switch)
    with pytest.raises(RetrievalError) as e:
        profile.read_calibration(site.r.catalog, pointer=p)
    assert e.value.code == "INDEX_ACTIVE_CHANGED"


def test_temporarily_busy_replace_retries(site: _Site) -> None:
    replace = cat.os.replace
    calls = 0

    def busy(a: Path, b: Path) -> None:
        nonlocal calls
        calls += 1
        if calls < 4:
            raise PermissionError
        replace(a, b)

    site.patch.setattr(cat.os, "replace", busy)
    site.patch.setattr(cat, "sleep", lambda _: None)
    assert site.command(site.start)["outcome"] == "ACTIVE" and calls == 4


def test_replace_failed_before_commit_preserves_old(site: _Site) -> None:
    site.command(site.start)
    args = site.second(extra=False)
    before = site.ptr.read_bytes()
    busy = Mock(side_effect=PermissionError())
    site.patch.setattr(cat.os, "replace", busy)
    site.patch.setattr(cat, "sleep", lambda _: None)
    assert site.command(args, 1)["error_code"] == "INDEX_PUBLISH_FAILED"
    assert site.ptr.read_bytes() == before and busy.call_count == 4
    assert not list(site.ptr.parent.glob("*.tmp"))


def test_lost_ack_recognizes_committed_pointer(site: _Site) -> None:
    replace = cat.os.replace

    def lost(a: Path, b: Path) -> None:
        replace(a, b)
        raise OSError

    site.patch.setattr(cat.os, "replace", lost)
    state = site.command(site.start)
    assert (
        state["outcome"] == "ACTIVE"
        and site.command(site.start)["generation"] == state["generation"]
    )


def test_uncertain_write_no_retry_or_reverse(site: _Site) -> None:
    calls = 0

    def uncertain(a: Path, b: Path) -> None:
        nonlocal calls
        calls += 1
        b.write_bytes(b"{}")
        raise OSError

    site.patch.setattr(cat.os, "replace", uncertain)
    assert site.command(site.start, 4)["error_code"] == "INDEX_PUBLISH_UNKNOWN"
    assert calls == 1 and site.ptr.read_bytes() == b"{}"
