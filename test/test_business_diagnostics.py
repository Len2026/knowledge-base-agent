"""7.1b。用 7.1a 合成库生成真实 READY，替换网络与模型，覆盖冻结前后边界。"""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import test_business_index as biz
import test_retrieval_index as idx
import test_retrieval_search as search
from test_business_index import lab as lab

from knowledge_base_agent.bootstrap.knowledge_profile import ACCEPT_DB
from knowledge_base_agent.config.settings import MongoSettings
from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.retrieval import business_calibration as bc
from knowledge_base_agent.retrieval.config import RetrievalSettings
from knowledge_base_agent.retrieval.models import IndexReference
from knowledge_base_agent.retrieval.search_service import SearchService, pin_candidate
from knowledge_base_agent.retrieval.token_budget import digest
from scripts import calibrate_knowledge as cli

Row = dict[str, Any]


class _Run:
    def __init__(self, base: biz._Lab, patch: pytest.MonkeyPatch):
        self.base = base
        self.catalog = base.catalog
        self.ready = base.run(biz._build(base.token()))
        self.bid = self.ready["build_id"]
        self.ref, self.manifest = pin_candidate(self.catalog, self.bid)
        self.folder = self.catalog.storage.resolve_path(f"{self.catalog.base}/private/{self.bid}")
        self.args = ["--profile", "business", "--build-id", self.bid]
        base.connect.reset_mock()
        base.mongo.reset_mock()
        base.factory.reset_mock()
        base.remote.closes = 0
        self.models = search._Models()
        base.runtime.device = "cpu"
        patch.setattr(cli, "load_settings", lambda: base.cfg)
        patch.setattr(cli, "create_mongo_client", base.mongo)
        patch.setattr(cli, "connect", base.connect)
        patch.setattr(cli, "BGERuntime", base.factory)
        patch.setattr(cli, "BGEEmbedder", lambda rt: self.models)
        patch.setattr(cli, "BGEReranker", lambda rt: self.models)
        patch.setattr(cli, "current_recipe", lambda rt: self.manifest.recipe)
        patch.setattr(cli, "inspect_model", lambda *a: base.runtime.load.return_value)

    def run(self, *args: str, code: int = 0) -> Row:
        status = cli.main([*self.args, *args])
        output = self.base.capture.readouterr()
        assert not output.err
        result: Row = json.loads(output.out)
        for secret in (
            "资料 1",
            "私人问题",
            "知识库",
            "相同段落",
            "密码",
            "secret",
            "host.invalid",
            str(self.folder),
        ):
            assert secret not in json.dumps(result, ensure_ascii=False)
        assert status == code and result["ok"] == (code == 0), result
        return result

    def draft(self) -> Row:
        doc = self.manifest.snapshot.entries[0].document_id
        qs = [
            {
                "id": f"P{i}",
                "kind": "positive",
                "query": f"私人问题{i}",
                "expected_facts": ["知识库"],
                "required_evidence_groups": [[{"document_id": doc, "quote": "知识库 📚"}]],
            }
            for i in range(1, 7)
        ]
        qs.extend(
            {"id": f"N{i}", "kind": "negative", "query": f"无证据{i}", "reason": "密码不在文中"}
            for i in range(1, 5)
        )
        return {
            "schema_version": 1,
            "dataset_id": "notes_v1",
            "snapshot_sha256": self.ready["source"],
            "questions": qs,
        }

    def write(self, name: str, data: Row) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def locate(self, data: Row, code: int = 0) -> Row:
        self.write("draft.json", data)
        return self.run(
            "--locate", "--questions", "draft.json", "--output", "frozen.json", code=code
        )

    def read(self, name: str = "frozen.json") -> Row:
        data: Row = json.loads((self.folder / name).read_bytes())
        return data


@pytest.fixture
def run(lab: biz._Lab, monkeypatch: pytest.MonkeyPatch) -> _Run:
    return _Run(lab, monkeypatch)


def test_inventory_locate_check_six_four_and_unicode(run: _Run) -> None:
    report = run.run("--inventory", "--output", "inventory.json")
    assert (report["documents"], report["chunks"]) == (1, 1)
    entry = run.read("inventory.json")["items"][0]
    assert run.catalog.storage.resolve_path(entry["content_path"]).is_file()
    data = run.draft()
    assert (
        entry["document_id"]
        == data["questions"][0]["required_evidence_groups"][0][0]["document_id"]
    )
    report = run.locate(data)
    frozen = run.read()
    anchor = frozen["questions"][0]["required_evidence_groups"][0][0]
    assert anchor["content_sha256"] == entry["content_sha256"]
    assert (anchor["start_char"], anchor["end_char"]) == (4, 9)
    assert frozen["manifest_sha256"] == run.ref.manifest_sha256
    check = run.run("--check", "--questions", "frozen.json")
    assert check["positives"] == 6 and check["negatives"] == 4
    assert check["questions_sha256"] == report["questions_sha256"] == frozen["questions_sha256"]
    run.base.connect.assert_not_called()
    run.base.factory.assert_not_called()
    assert run.catalog.active() is None


def test_minimum_duplicate_label_and_query_budget(run: _Run) -> None:
    data = run.draft()
    for rows in (data["questions"][4:], data["questions"][:7]):
        assert run.locate({**data, "questions": rows}, 3)["error_code"] == "QUESTIONS_TOO_FEW"
    for field, value, code in (
        ("id", "p1", "QUESTIONS_DUPLICATE"),
        ("query", " 私人问题１ ", "QUESTIONS_DUPLICATE"),
        ("query", "x" * 81, "QUERY_TOO_LONG"),
        ("query", "  ", "QUESTIONS_INVALID"),
        ("required_evidence_groups", [], "QUESTIONS_INVALID"),
    ):
        bad = deepcopy(data)
        bad["questions"][-1][field] = value
        result = run.locate(bad, 3)
        assert result["error_code"] == code and result["question_number"] == 10
    data["questions"] = data["questions"][:3] + data["questions"][-2:]
    assert run.locate(data)["positives"] == 3


def test_strict_schema_duplicate_json_and_negative_anchors(run: _Run) -> None:
    for raw in (b'{"id":1,"id":2}', b'{"bad":NaN}', b"\xff"):
        with pytest.raises(bc.QuestionError):
            bc.parse_questions(raw, draft=True)
    for field, value in (
        ("expected_facts", []),
        ("required_evidence_groups", [[]]),
        ("answerable", True),
    ):
        data = run.draft()
        data["questions"][0][field] = value
        assert run.locate(data, 3)["error_code"] == "QUESTIONS_INVALID"
    data = run.draft()
    data["questions"][-1]["required_evidence_groups"] = data["questions"][0][
        "required_evidence_groups"
    ]
    assert run.locate(data, 3)["error_code"] == "QUESTIONS_INVALID"
    assert not (run.folder / "frozen.json").exists()


def test_explicit_positions_and_every_alternative_checked(run: _Run) -> None:
    data = run.draft()
    groups = data["questions"][0]["required_evidence_groups"]
    groups.append([{**groups[0][0], "quote": "相同段落"}])
    assert run.locate(data, 3)["error_code"] == "ANCHOR_AMBIGUOUS"
    groups[1][0].update(start_char=11, end_char=15)
    groups[1].append({**groups[0][0], "quote": "不存在的证据"})
    assert run.locate(data, 3)["error_code"] == "ANCHOR_NOT_FOUND"
    groups[1][-1]["quote"] = "尾部"
    run.locate(data)
    assert len(run.read()["questions"][0]["required_evidence_groups"][1]) == 2


def test_stale_unknown_and_invalid_ranges(run: _Run) -> None:
    for fields, code in (
        ({"document_id": "04040404-0404-4404-8404-040404040404"}, "ANCHOR_DOCUMENT_UNKNOWN"),
        ({"content_sha256": "f" * 64}, "ANCHOR_STALE"),
        ({"start_char": 4}, "ANCHOR_RANGE_INVALID"),
        ({"start_char": 4, "end_char": 8}, "ANCHOR_RANGE_INVALID"),
        ({"start_char": False, "end_char": 9}, "QUESTIONS_INVALID"),
    ):
        data = run.draft()
        data["questions"][0]["required_evidence_groups"][0][0].update(fields)
        assert run.locate(data, 3)["error_code"] == code
    assert (
        run.locate({**run.draft(), "snapshot_sha256": "0" * 64}, 3)["error_code"]
        == "QUESTIONS_STALE"
    )


def test_no_cross_chunk_and_overlap_keeps_all_ids(run: _Run) -> None:
    index = run.catalog.read_doc(run.manifest, 0)
    part = index.chunks[0]
    a = bc.Anchor(document_id=index.entry.document_id, quote="abc")
    text = "12abc34"
    left = part.model_copy(update={"start_char": 0, "end_char": 4})
    right = part.model_copy(update={"start_char": 3, "end_char": 7, "chunk_id": "b" * 64})
    with pytest.raises(bc.QuestionError) as error:
        bc._locate(a, index.model_copy(update={"chunks": (left, right)}), text, 1)
    assert error.value.code == "ANCHOR_UNCOVERED"
    both = (left.model_copy(update={"end_char": 5}), right.model_copy(update={"start_char": 2}))
    _, ids = bc._locate(a, index.model_copy(update={"chunks": both}), text, 1)
    assert ids == {left.chunk_id, right.chunk_id}


def test_frozen_digest_build_and_anchor_sealing(run: _Run) -> None:
    run.locate(run.draft())
    original = run.read()
    for field, value in (
        ("manifest_sha256", "f" * 64),
        ("build_id", "a" * 32),
        ("snapshot_sha256", "0" * 64),
    ):
        run.write("test.json", {**original, field: value})
        assert (
            run.run("--check", "--questions", "test.json", code=3)["error_code"]
            == "QUESTIONS_STALE"
        )
    original["questions"][0]["query"] = "已篡改"
    run.write("test.json", original)
    assert (
        run.run("--check", "--questions", "test.json", code=3)["error_code"]
        == "QUESTIONS_DIGEST_MISMATCH"
    )
    original["questions"][0]["required_evidence_groups"][0][0]["content_sha256"] = None
    original.pop("questions_sha256")
    run.write("test.json", {**original, "questions_sha256": digest(original)})
    assert (
        run.run("--check", "--questions", "test.json", code=3)["error_code"] == "ANCHOR_INCOMPLETE"
    )


def test_cli_isolation_traversal_overwrite_and_secrets(
    run: _Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    for args in (
        ["--profile", "acceptance"],
        ["--check", "--questions", "../draft.json"],
        ["--diagnose", "--questions", "C:\\draft.json"],
        ["--activate"],
        ["--profile=business", "--inventory", "--output", "a.json"],
    ):
        with pytest.raises(SystemExit) as exc:
            cli.main([*run.args, *args])
        assert exc.value.code == 2
        run.base.capture.readouterr()
    with monkeypatch.context() as patch:
        bad = run.base.cfg.model_copy(update={"mongo": MongoSettings(database=ACCEPT_DB)})
        patch.setattr(cli, "load_settings", lambda: bad)
        assert (
            run.run("--inventory", "--output", "a.json", code=3)["error_code"]
            == "INDEX_PROFILE_MISMATCH"
        )
    run.base.disconnected()
    run.run("--inventory", "--output", "a.json")
    before = (run.folder / "a.json").read_bytes()
    assert (
        run.run("--inventory", "--output", "a.json", code=3)["error_code"]
        == "PRIVATE_OUTPUT_EXISTS"
    )
    assert (run.folder / "a.json").read_bytes() == before
    with monkeypatch.context() as patch:
        patch.setattr(cli, "PROJECT_ROOT", run.catalog.storage.root)
        patch.setattr(cli.subprocess, "run", Mock(return_value=Mock(returncode=1)))
        assert (
            run.run("--inventory", "--output", "b.json", code=3)["error_code"]
            == "PRIVATE_PATH_UNSAFE"
        )


def test_no_active_candidate_diagnosis_without_calibration(run: _Run) -> None:
    run.locate(run.draft())
    cfg = run.base.cfg
    run.base.cfg = cfg.model_copy(
        update={"retrieval": cfg.retrieval.model_copy(update={"min_score": 1.0})}
    )
    result = run.run("--diagnose", "--questions", "frozen.json")
    assert len(result["results"]) == len(run.models.queries) == 10
    assert all(row["selected_covered"] == 1 for row in result["results"][:6])
    assert all(row["max_score"] == 0.2 and row["selected"] == 1 for row in result["results"])
    assert run.base.remote.closes == 1 and run.catalog.active() is None
    run.base.connect.assert_called_once_with(cfg.milvus, database="default")
    assert not run.catalog.storage.resolve_path(run.catalog.base + "/reports").exists()


def test_old_service_stays_active_and_approval_cannot_move(tmp_path: Path) -> None:
    case = idx._Case(tmp_path)
    first = case.publish()
    before = case.pointer()
    second = case.service.build(force=True)
    ref, _ = pin_candidate(case.catalog, second["build_id"])
    models = search._Models()
    service = SearchService(
        case.source,
        case.worker,
        models,
        models,
        case.store,
        case.catalog,
        settings=RetrievalSettings(collection_prefix=case.scope.prefix),
        recipe=case.recipe,
        reranker_fingerprint="3" * 64,
    )
    assert service.diagnose("q").build_id == first["build_id"]
    assert service._diagnose_candidate("q", ref).build_id == ref.build_id
    with pytest.raises(RetrievalError, match="尚未校准"):
        service.search("q")
    assert case.pointer() == before
    service.expected_build = first["build_id"]
    with pytest.raises(RetrievalError):
        service._diagnose_candidate("q", ref)
    third = case.service.build(force=True)
    case.service.activate(third["build_id"])
    with pytest.raises(RetrievalError) as stale:
        pin_candidate(case.catalog, ref.build_id, ref)
    assert stale.value.code == "INDEX_STALE_BASE"
    for bid in (first["build_id"], third["build_id"]):
        with pytest.raises(RetrievalError) as invalid:
            pin_candidate(case.catalog, bid)
        assert invalid.value.code == "INDEX_NOT_CANDIDATE"


def test_receipt_foreign_collection_and_failed_build(run: _Run) -> None:
    wrong = IndexReference(build_id=run.bid, manifest_sha256="b" * 64)
    with pytest.raises(RetrievalError):
        pin_candidate(run.catalog, run.bid, wrong)
    run.locate(run.draft())
    run.base.remote.details[run.ready["collection"]]["collection_id"] += 1
    assert (
        run.run("--diagnose", "--questions", "frozen.json", code=3)["error_code"]
        == "INDEX_OWNER_MISMATCH"
    )
    assert not run.models.queries
    run.base.lib.add(2)
    run.base.remote.fault = "count"
    failed = run.base.run(biz._build(run.base.token(), 2), 1)
    with pytest.raises(RetrievalError) as invalid:
        pin_candidate(run.catalog, failed["build_id"])
    assert invalid.value.code == "INDEX_NOT_READY"


def test_late_drift_and_reranker_errors_no_partial_report(
    run: _Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    run.locate(run.draft())
    args = ("--diagnose", "--questions", "frozen.json")
    with monkeypatch.context() as patch:
        patch.setattr(run.models, "score", Mock(side_effect=RuntimeError("密码")))
        error = run.run(*args, code=3)
        assert error["error_code"] == "SEARCH_FAILED" and "results" not in error
    with monkeypatch.context() as patch:
        patch.setattr(cli, "inspect_model", Mock(side_effect=[{}, {"weight_sha256": "moved"}]))
        error = run.run(*args, code=3)
        assert error["error_code"] == "INDEX_RECIPE_CHANGED" and "results" not in error
    called = 0

    def change(query: str, passages: Any) -> list[float]:
        nonlocal called
        called += 1
        if called == 10:
            run.base.lib.add(2)
        return [0.4] * len(passages)

    monkeypatch.setattr(run.models, "score", change)
    error = run.run(*args, code=3)
    assert error["error_code"] == "SOURCE_STALE" and "results" not in error
    assert run.base.remote.closes == 3 and run.catalog.active() is None
