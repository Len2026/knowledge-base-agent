"""7.1c 真实目录、候选、分词预算与选择流程。网关和模型使用离线替身。"""

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from test_business_diagnostics import _Run
from test_business_diagnostics import run as run
from test_business_index import lab as lab

from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.retrieval import business_calibration as bc
from knowledge_base_agent.retrieval import ranking, release
from knowledge_base_agent.retrieval.models import SearchDiagnostic
from scripts import calibrate_knowledge as cli

_ARGS = ("--calibrate", "--confirm-business", "--questions", "frozen.json")


def _setup(run: _Run, patch: pytest.MonkeyPatch, pos: float = 0.9, neg: float = 0.09) -> None:
    run.locate(run.draft())

    def score(query: str, passages: Sequence[str]) -> list[float]:
        return [pos if query.startswith("私人") else neg] * len(passages)

    patch.setattr(run.models, "score", score)


def _root(run: _Run) -> Path:
    return run.catalog.storage.resolve_path(f"{run.catalog.base}/reports/releases/{run.bid}")


def test_confirm_only_calibration_before_io(run: _Run) -> None:
    for args in (
        ("--calibrate", "--questions", "frozen.json"),
        (*_ARGS, "--confirm-business"),
        (*_ARGS, "--output", "result.json"),
        (*_ARGS, "--diagnose"),
        ("--check", "--confirm-business", "--questions", "frozen.json"),
    ):
        with pytest.raises(SystemExit) as e:
            cli.main([*run.args, *args])
        assert e.value.code == 2
        run.base.capture.readouterr()
    run.base.disconnected()
    with run.catalog.writer():
        assert run.run(*_ARGS, code=3)["error_code"] == "INDEX_LOCKED"
    run.base.disconnected()


def test_private_trace_locations_and_no_overwrite(
    run: _Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(run, monkeypatch)
    args = ("--diagnose", "--questions", "frozen.json", "--output", "review.json")
    summary = run.run(*args)
    assert "trials" not in summary and not _root(run).exists()
    trace = run.read("review.json")
    assert len(trace["trials"]) == 10 and trace["questions_sha256"] == summary["questions_sha256"]
    first = trace["trials"][0]
    hit = first["ranked"][0]
    assert first["selected"] == [hit["chunk_id"]] and hit["chunk_id"] in first["groups"][0]
    assert hit["start_char"] < hit["end_char"] and hit["rerank_score"] == 0.9
    assert "私人" not in json.dumps(trace, ensure_ascii=False)
    assert run.run(*args, code=3)["error_code"] == "PRIVATE_OUTPUT_EXISTS"


def test_grid_selection_replay_and_reuse(run: _Run, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup(run, monkeypatch)
    cfg = run.base.cfg
    run.base.cfg = cfg.model_copy(
        update={"retrieval": cfg.retrieval.model_copy(update={"min_score": 1.0})}
    )
    out = run.run(*_ARGS)
    assert out["interval"] == [0.10, 0.90] and out["min_score"] == 0.50
    assert not out["boundary_sensitive"] and not out["reused"] and out["requires_review"]
    assert len(run.models.queries) == 20 and run.base.remote.closes == 1
    cid = out["calibration_id"]
    report = release.read_release(
        run.catalog, run.ref, cid, questions_sha256=out["questions_sha256"]
    )
    assert report.grid[9].negatives_passed == 0 and report.grid[10].negatives_passed == 4
    assert report.grid[90].positives_passed == 6 and report.grid[91].positives_passed == 0
    assert len(report.grid) == 101 and len(report.replay) == 10
    folder = _root(run) / cid
    agent = folder / "agent-calibration.json"
    assert (
        agent.read_bytes() == report.agent().model_dump_json().encode()
        and agent.stat().st_size <= 4096
    )
    assert set(json.loads(agent.read_bytes())) == {"fingerprint", "min_score"}
    assert "知识库" not in report.model_dump_json()
    stamp = agent.stat().st_mtime_ns
    again = run.run(*_ARGS)
    assert again["reused"] and again["calibration_id"] == cid and agent.stat().st_mtime_ns == stamp
    assert run.catalog.active() is None
    assert not (_root(run).parent.parent / "agent-calibration.json").exists()


def test_interval_ties_round_up_and_bounds() -> None:
    assert bc.choose([0, 1, 2, 3, 10, 11, 12, 13]) == bc.Choice(low=10, high=13, percent=12)
    assert bc.choose([0, 1, 2, 99, 100]).percent == 1
    assert bc.choose([99, 100]).percent == 100
    assert bc.choose([0]).percent == 0
    for bad in ([], [1, 1], [101], [-1, 1]):
        with pytest.raises(RetrievalError):
            bc.choose(bad)


def test_single_point_warning_and_no_solution(run: _Run, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup(run, monkeypatch, 0.5, 0.5)
    assert run.run(*_ARGS, code=3)["error_code"] == "CALIBRATION_NO_THRESHOLD"
    assert not _root(run).exists() and len(run.models.queries) == 10
    monkeypatch.setattr(
        run.models, "score", lambda q, p: [0.50 if q.startswith("私人") else 0.49] * len(p)
    )
    out = run.run(*_ARGS)
    assert out["boundary_sensitive"] and out["min_score"] == 0.5


def test_recall_missing_one_required_group_blocks_package(
    run: _Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(run, monkeypatch)
    original = bc.prepare

    def missing(*args: Any) -> bc.Prepared:
        prep = original(*args)
        groups = list(prep.groups)
        groups[4] = (*groups[4], frozenset({"f" * 64}))
        return replace(prep, groups=tuple(groups))

    monkeypatch.setattr(bc, "prepare", missing)
    out = run.run(*_ARGS, code=3)
    assert out["error_code"] == "CALIBRATION_RECALL_MISS" and out["question_number"] == 5
    assert not _root(run).exists()


def test_selection_budget_and_second_pass_cannot_use_max_score(
    run: _Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(run, monkeypatch)
    original = bc.diagnose

    def blocked(*args: Any) -> tuple[SearchDiagnostic, ...]:
        ds = list(original(*args))
        d = ds[0]
        h = d.ranked[0]
        too_big = h.metadata.model_copy(update={"body_tokens": ranking.BODY_LIMIT + 1})
        ds[0] = replace(d, ranked=(replace(h, metadata=too_big, rerank_score=0.99),))
        return tuple(ds)

    monkeypatch.setattr(bc, "diagnose", blocked)
    assert run.run(*_ARGS, code=3)["error_code"] == "CALIBRATION_NO_THRESHOLD"
    assert not _root(run).exists()


def test_replay_must_keep_same_ids_even_when_both_pass(
    run: _Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(run, monkeypatch)
    original = bc.diagnose
    prepare = bc.prepare
    other = "f" * 64

    def equivalent(*args: Any) -> bc.Prepared:
        prep = prepare(*args)
        groups = list(prep.groups)
        groups[0] = (groups[0][0] | {other},)
        return replace(prep, groups=tuple(groups))

    def drift(*args: Any) -> tuple[SearchDiagnostic, ...]:
        ds = list(original(*args))
        if len(run.models.queries) > 10:
            h = ds[0].ranked[0]
            changed = replace(h, metadata=h.metadata.model_copy(update={"chunk_id": other}))
            ds[0] = replace(ds[0], ranked=(changed,))
        return tuple(ds)

    monkeypatch.setattr(bc, "prepare", equivalent)
    monkeypatch.setattr(bc, "diagnose", drift)
    assert run.run(*_ARGS, code=3)["error_code"] == "CALIBRATION_REPLAY_MISMATCH"
    assert not _root(run).exists()


def test_changed_input_before_install_discards_stage(
    run: _Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(run, monkeypatch)
    write = release._write

    def edit(path: Path, raw: bytes) -> None:
        write(path, raw)
        if path.name == "agent-calibration.json":
            run.write("frozen.json", {})

    monkeypatch.setattr(release, "_write", edit)
    assert run.run(*_ARGS, code=3)["error_code"] == "QUESTIONS_STALE"
    assert not list(_root(run).iterdir()) and not run.catalog.active()


def test_binding_tamper_and_incomplete_release_fail_closed(
    run: _Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(run, monkeypatch)
    out = run.run(*_ARGS)
    cid = out["calibration_id"]
    folder = _root(run) / cid
    with pytest.raises(RetrievalError):
        release.read_release(run.catalog, run.ref, cid, questions_sha256="0" * 64)
    with pytest.raises(RetrievalError):
        release.read_release(run.catalog, run.ref.model_copy(update={"build_id": "b" * 32}), cid)
    with pytest.raises(RetrievalError):
        release.read_release(run.catalog, run.ref, "../" + cid)
    report = folder / "report.json"
    raw = report.read_bytes()
    report.write_bytes(raw + b" ")
    with pytest.raises(RetrievalError):
        release.read_release(run.catalog, run.ref, cid)
    report.write_bytes(raw)
    agent = folder / "agent-calibration.json"
    agent.write_bytes(b"{}")
    assert run.run(*_ARGS, code=3)["error_code"] == "CALIBRATION_RELEASE_INVALID"
    assert agent.read_bytes() == b"{}"
    agent.unlink()
    with pytest.raises(RetrievalError):
        release.read_release(run.catalog, run.ref, cid)


def test_windows_busy_retry_bounded_and_cleanup(run: _Run, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup(run, monkeypatch)
    busy = Mock(side_effect=PermissionError("secret"))
    monkeypatch.setattr(release, "sleep", lambda n: None)
    monkeypatch.setattr(Path, "rename", busy)
    assert run.run(*_ARGS, code=1)["error_code"] == "CALIBRATION_OPERATION_FAILED"
    assert busy.call_count == 4 and not list(_root(run).iterdir())
    assert run.catalog.active() is None


def test_unknown_rename_no_blind_retry(run: _Run, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup(run, monkeypatch)
    rename = Path.rename

    def lost(path: Path, target: Path) -> None:
        rename(path, target)
        raise OSError("secret")

    monkeypatch.setattr(Path, "rename", lost)
    assert run.run(*_ARGS, code=4)["error_code"] == "CALIBRATION_WRITE_UNKNOWN"
    folders = list(_root(run).iterdir())
    assert len(folders) == 1 and len(folders[0].name) == 64
    release.read_release(run.catalog, run.ref, folders[0].name)
    assert run.catalog.active() is None
