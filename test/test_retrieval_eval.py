"""5B.8 离线评测。传输和打分替身只验证流程，分数没有业务意义。"""

import json
import shutil
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import test_retrieval_index as idx
from test_stage5a_integration import _copy, _Documents

from knowledge_base_agent.config.settings import PROJECT_ROOT, Settings
from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.documents.models import ContentFormat
from knowledge_base_agent.documents.storage import LocalStorage
from knowledge_base_agent.integrations.milvus.schema import SCALARS
from knowledge_base_agent.retrieval import calibration as cal
from knowledge_base_agent.retrieval import evaluation as ev
from knowledge_base_agent.retrieval import ranking
from knowledge_base_agent.retrieval.models import ChunkMetadata, SearchCandidate, SearchDiagnostic
from scripts import evaluate_retrieval as cli

_BUILD = "b" * 32
_FP = "a" * 64
_ID = dict(fingerprint=_FP, build_id=_BUILD, dev=ev.DEV)
Row = dict[str, Any]


def _diagnose(hits: Sequence[SearchCandidate]) -> SearchDiagnostic:
    order = ranking.order(hits)
    return SearchDiagnostic(
        _BUILD,
        _FP,
        len(order),
        order,
        ev.keys(ranking.select(ranking.order(order, dense=True), 5)),
        ev.keys(ranking.select(order, 5)),
        (("total", 2.0),),
    )


class _Sample:
    def __init__(self, folder: Path):
        case = idx._Case(folder)
        self.texts = ev.corpus(PROJECT_ROOT)
        self.docs: dict[str, tuple[ChunkMetadata, ...]] = {}
        self.hits: dict[str, SearchCandidate] = {}
        for key, text in self.texts.items():
            doc = case.source.docs[case.source.add(text)]
            fmt = ContentFormat.PLAIN_TEXT if key == "E" else ContentFormat.MARKDOWN
            parts = case.worker.split(replace(doc, content_format=fmt))
            self.docs[key] = tuple(p.metadata for p in parts)
            for p in parts:
                self.hits[p.metadata.chunk_id] = SearchCandidate(
                    p.metadata, ev.NAMES[key], p.text, "", 0.5, 0.2
                )
        self.dev = [ev.resolve(q, self.docs) for q in ev.questions(PROJECT_ROOT, "dev", self.texts)]
        self.fixed = [
            ev.resolve(q, self.docs) for q in ev.questions(PROJECT_ROOT, "fixed", self.texts)
        ]

    def runs(self, questions: Sequence[ev.Gold]) -> dict[str, SearchDiagnostic]:
        result = {}
        for g in questions:
            right = set().union(*g.groups) if g.groups else set()
            hits = [
                replace(h, dense_score=0.95, rerank_score=0.9) if k in right else h
                for k, h in self.hits.items()
            ]
            result[g.question.id] = _diagnose(ranking.order(hits)[:20])
        return result


@pytest.fixture(scope="module")
def sample(tmp_path_factory: pytest.TempPathFactory) -> _Sample:
    return _Sample(tmp_path_factory.mktemp("金标"))


@pytest.fixture
def root(tmp_path: Path) -> Path:
    shutil.copytree(PROJECT_ROOT / "eval" / "stage5b", tmp_path / "eval" / "stage5b")
    return tmp_path


class TestA:
    def test_disjoint_and_counts(self, sample: _Sample) -> None:
        assert len(sample.docs) == 6 and len(sample.hits) >= 30
        assert [len(g.groups) for g in sample.dev] == [1] * 4 + [0] * 4
        assert [len(g.groups) for g in sample.fixed] == [1] * 12 + [2] * 4 + [0] * 4
        assert len({g.question.query for g in sample.dev + sample.fixed}) == 28
        assert sample.fixed[15].groups[0].isdisjoint(sample.fixed[15].groups[1])

    def test_windows_checkout(self, root: Path, sample: _Sample) -> None:
        for path in (root / "eval").rglob("*"):
            if path.suffix in {".md", ".txt", ".jsonl"}:
                path.write_bytes(
                    path.read_text(encoding="utf-8-sig").replace("\n", "\r\n").encode("utf-8-sig")
                )
        assert ev.corpus(root) == sample.texts
        assert ev.questions(root, "fixed", sample.texts) == tuple(g.question for g in sample.fixed)

    def test_corpus_membership_and_digest(self, root: Path) -> None:
        folder = root / "eval/stage5b/corpus"
        p = folder / "未授权.md"
        p.write_bytes(b"x")
        with pytest.raises(RetrievalError):
            ev.corpus(root)
        p.unlink()
        (folder / ev.NAMES["C"]).write_bytes(b"wrong")
        with pytest.raises(RetrievalError) as exc:
            ev.corpus(root)
        assert exc.value.code == "EVAL_CORPUS_CHANGED"

    def test_set_and_anchor_mutation(self, root: Path, sample: _Sample) -> None:
        with pytest.raises(RetrievalError) as exc:
            ev.questions(root, "fixed", {**sample.texts, "A": "变更"})
        assert exc.value.code == "EVAL_ANCHOR_INVALID"
        p = root / "eval/stage5b/dev.jsonl"
        p.write_bytes(p.read_bytes() * 2)
        with pytest.raises(RetrievalError) as exc:
            ev.questions(root, "dev", sample.texts)
        assert exc.value.code == "EVAL_SET_CHANGED"

    def test_whole_anchor_required(self, sample: _Sample) -> None:
        g = sample.fixed[0]
        a = g.question.required_evidence_groups[0][0]
        h = sample.hits[min(g.groups[0])].metadata
        for changes in (
            {"start_char": a.start + 1},
            {"end_char": a.end - 1},
            {"content_sha256": "3" * 64},
        ):
            with pytest.raises(RetrievalError) as exc:
                ev.resolve(g.question, {a.doc: [h.model_copy(update=changes)]})
            assert exc.value.code == "EVAL_GOLD_UNCOVERED"


class TestB:
    def test_saturated_baseline(self, sample: _Sample) -> None:
        result = ev.metrics(sample.fixed, sample.runs(sample.fixed), 0.21, {})
        assert result["passed"] and result["recall_groups"] == 20
        assert result["dense_mrr5"] == result["rerank_mrr5"] == 1
        assert result["final_complete"] == 16 and result["negative_empty"] == 4

    def test_recall_denominators(self, sample: _Sample) -> None:
        runs = sample.runs(sample.fixed)
        for i in (12, 13):
            key = sample.fixed[i].question.id
            runs[key] = _diagnose(
                [
                    h
                    for h in runs[key].ranked
                    if h.metadata.chunk_id not in sample.fixed[i].groups[1]
                ]
            )
            r = ev.metrics(sample.fixed, runs, 0.21, {})
            assert r["any_at_20"] == 1 and r["complete_at_20"] == (27 - i) / 16
            assert r["recall_at_20"] == (31 - i) / 20 and r["passed"] == (i == 12)
        assert r["missed"]["final"] == ["Q13", "Q14"]

    def test_first_relevant_rank_with_cutoff(self) -> None:
        groups = (frozenset({"a", "b"}), frozenset({"c"}))
        assert ev.reciprocal(groups, ("x", "c", "a")) == 0.5
        assert ev.reciprocal(groups, ("x",) * 5 + ("a",)) == 0
        assert ev.coverage(groups, ("a", "a", "b")) == 1

    def test_mrr_regression_fails(self, sample: _Sample) -> None:
        runs = sample.runs(sample.fixed)
        d = runs["Q01"]
        runs["Q01"] = replace(d, reranked_ids=("wrong", *d.reranked_ids[:4]))
        r = ev.metrics(sample.fixed, runs, 0.21, {})
        assert r["rerank_mrr5"] == 15.5 / 16 and not r["gates"]["mrr"]

    def test_threshold_and_dual_groups(self, sample: _Sample) -> None:
        runs = sample.runs(sample.fixed)
        for g in sample.fixed[12:14]:
            key = g.question.id
            runs[key] = _diagnose(
                [
                    replace(h, rerank_score=0.09) if h.metadata.chunk_id in g.groups[1] else h
                    for h in runs[key].ranked
                ]
            )
        r = ev.metrics(sample.fixed, runs, 0.9, {})
        assert r["recall_groups"] == 20 and r["final_complete"] == 14
        assert r["dual_complete"] == 2 and not r["gates"]["dual"]
        assert r["rows"]["Q13"]["candidates"][-1]["decision"] == "threshold"

    def test_failure_never_rewards_empty(self, sample: _Sample) -> None:
        runs = sample.runs(sample.fixed)
        assert ev.metrics(sample.fixed, runs, 0.2, {})["negative_empty"] == 0
        for k in ("Q17", "Q01"):
            runs.pop(k)
        r = ev.metrics(sample.fixed, runs, 0.21, {"Q17": "SEARCH_TIMEOUT", "Q01": "SEARCH_FAILED"})
        assert r["negative_empty"] == 3 and r["dense_mrr5"] == 15 / 16 and not r["passed"]
        with pytest.raises(RetrievalError):
            ev.metrics(sample.fixed, runs, 0.21, {})


class TestC:
    def test_full_grid_and_inclusive(self, sample: _Sample) -> None:
        r = cal.calibrate(sample.dev, sample.runs(sample.dev), _ID)
        assert len(r["grid"]) == 101 and r["grid"][20] == [4, 0] and r["grid"][90] == [4, 4]
        assert r["grid"][91] == [0, 4] and r["min_score"] == 0.21
        assert cal.validated(r, _ID, 0.21).fingerprint == _FP

    def test_order_and_tie(self) -> None:
        grid = [[2, 4] for _ in range(101)]
        grid[4:9] = [[3, 4], [4, 3], [4, 3], [4, 2], [4, 1]]
        assert cal.choose(grid) == 5
        grid[6] = [4, 4]
        assert cal.choose(grid) == 6

    def test_refuse_invalid_or_infeasible(self) -> None:
        for grid in ([[4, 2]] * 101, [[2, 4]] * 101, [[3, 4]] * 100, [[3, 5]] * 101):
            with pytest.raises(RetrievalError) as exc:
                cal.choose(grid)
            assert exc.value.code == (
                "UNCALIBRATED" if grid[0] in ([4, 2], [2, 4]) else "CALIBRATION_MISMATCH"
            )

    def test_dev_only(self, sample: _Sample) -> None:
        runs = sample.runs(sample.dev)
        for gold in (sample.fixed, sample.dev[:-1], sample.dev + sample.fixed):
            with pytest.raises(RetrievalError):
                cal.calibrate(gold, runs, _ID)
        runs["Q01"] = runs["D01"]
        with pytest.raises(RetrievalError):
            cal.calibrate(sample.dev, runs, _ID)

    def test_fingerprint_threshold_and_grid(self, sample: _Sample) -> None:
        r = cal.calibrate(sample.dev, sample.runs(sample.dev), _ID)
        for k in _ID:
            with pytest.raises(RetrievalError):
                cal.validated(r, {**_ID, k: "changed"}, 0.21)
        for n in (None, 0.22):
            with pytest.raises(RetrievalError):
                cal.validated(r, _ID, n)
        r["grid"][19] = [4, 4]
        with pytest.raises(RetrievalError):
            cal.validated(r, _ID, 0.21)

    def test_atomic_report_and_corruption(self, tmp_path: Path) -> None:
        path = tmp_path / "报告 文件" / "dev.json"
        cal.persist(path, _ID)
        with pytest.raises(RetrievalError):
            cal.persist(path, {"override": True})
        assert cal.read_report(path) == _ID and not list(path.parent.glob("*.tmp"))
        path.write_bytes(path.read_bytes().replace(b"a" * 64, b"c" * 64))
        with pytest.raises(RetrievalError) as exc:
            cal.read_report(path)
        assert exc.value.code == "EVAL_REPORT_INVALID"


class _Database(_Documents):
    def find(self, query: Row) -> Row | None:
        assert query["user_id"] in (cli.USER, cli.OTHER)
        for row in self.rows.values():
            if all(row.get(k) == v for k, v in query.items()):
                return _copy(row)
        return None

    def cursor(self, query: Row, **kw: Any) -> MagicMock:
        rows = [
            _copy(r)
            for _, r in sorted(self.rows.items())
            if all(r[k] == v for k, v in query.items())
        ]
        cursor = MagicMock()
        cursor.__enter__.return_value = rows[: kw["limit"]]
        return cursor

    def client(self) -> MagicMock:
        mongo = MagicMock()
        mongo.__enter__.return_value = mongo
        db = mongo.get_database.return_value
        db.list_collection_names.return_value = ["documents"]
        table = db.get_collection.return_value
        table.find_one.side_effect = self.find
        table.create_indexes.side_effect = self.create_indexes
        table.insert_one.side_effect = self.insert
        table.find_one_and_update.side_effect = self.update
        table.find.side_effect = self.cursor
        return mongo


class _Models(idx._Encoder):
    """仅测试用的确定性打分器。随问题切换模拟向量召回。"""

    def __init__(self, sample: _Sample):
        super().__init__()
        self.answers = {
            g.question.query: [a for group in g.question.required_evidence_groups for a in group]
            for g in sample.dev + sample.fixed
        }
        self.queries: list[str] = []

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [1.0] + [0.0] * 1023

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [0.9 if any(a.quote in p for a in self.answers[query]) else 0.2 for p in passages]


class _Milvus(idx._Remote):
    def __init__(self, models: _Models):
        super().__init__()
        self.models = models

    def close(self) -> None:
        pass

    def list_collections(self, **kwargs: Any) -> list[str]:
        return list(self.details)

    def search(self, collection_name: str, **kw: Any) -> list[list[Row]]:
        if kw["limit"] != 20:
            return super().search(collection_name, **kw)
        assert collection_name.startswith(cli.PREFIX + "_")
        anchors = self.models.answers[self.models.queries[-1]]

        def relevant(r: Row) -> bool:
            return any(
                r["content_sha256"] == a.sha256
                and r["start_char"] <= a.start
                and r["end_char"] >= a.end
                for a in anchors
            )

        rows = sorted(self.rows[collection_name], key=relevant, reverse=True)
        return [
            [
                dict(id=r["chunk_id"], entity={k: r[k] for k in SCALARS}, distance=0.99 - i / 50)
                for i, r in enumerate(rows[:20])
            ]
        ]


def _config(score: float | None = None) -> Settings:
    return Settings.model_validate(
        dict(
            mongo=dict(database=cli.DB, uri=f"mongodb://{cli.HOST}:27017"),
            milvus=dict(uri=f"http://{cli.HOST}:19530"),
            app=dict(data_dir=cli.DIR, default_user_id=cli.USER),
            retrieval=dict(collection_prefix=cli.PREFIX, min_score=score),
        )
    )


class TestD:
    def test_fail_closed_profiles(self, root: Path) -> None:
        cfg = _config()
        assert cli.guard(cfg, root).root == root / cli.DIR
        for section, field, value in (
            ("app", "data_dir", "./data"),
            ("app", "data_dir", "data/other/../stage5b_eval"),
            ("app", "default_user_id", "me"),
            ("mongo", "database", "knowledge_base_agent"),
            ("retrieval", "collection_prefix", "kba_5b_v1"),
            ("milvus", "uri", "http://192.168.10.150:19530/default"),
            ("mongo", "uri", "mongodb://192.168.10.150:27017/other"),
            ("retrieval", "recall_k", 21),
        ):
            data = cfg.model_dump()
            data[section][field] = value
            with pytest.raises(RetrievalError):
                cli.guard(Settings.model_validate(data), root)
        assert not (root / "data").exists()

    def test_cli_permissions(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = MagicMock()
        monkeypatch.setattr(cli, "load_settings", stub)
        for args in (
            ["--prepare"],
            ["--profile", "business", "--prepare"],
            ["--profile", "eval", "--calibrate", "--retrieval"],
        ):
            with pytest.raises(SystemExit) as exc:
                cli.main(args)
            assert exc.value.code == 2
        capsys.readouterr()
        assert cli.main(["--profile", "eval", "--agent", "--provider", "deepseek"]) == 3
        assert json.loads(capsys.readouterr().out)["error_code"] == "REMOTE_CONTEXT_DENIED"
        stub.assert_not_called()

    def test_extra_data_and_unknown_collection(
        self, root: Path, monkeypatch: pytest.MonkeyPatch, sample: _Sample
    ) -> None:
        from contextlib import ExitStack

        db = _Database(LocalStorage(root))
        db.rows["x"] = {"user_id": cli.USER, "file_name": "不在清单"}
        with pytest.raises(RetrievalError) as exc:
            cli._inventory(db.client(), sample.texts, partial_ok=True)
        assert exc.value.code == "EVAL_EXTRA_OR_INVALID_RECORD"
        remote = MagicMock()
        remote.list_collections.return_value = ["knowledge_chunks"]
        monkeypatch.setattr(cli, "connect", lambda *a, **kw: remote)
        cfg = _config()
        with ExitStack() as stack, pytest.raises(RetrievalError) as exc:
            cli._remote(cfg, stack, cli._catalog(cfg, cli.guard(cfg, root)), False)
        assert exc.value.code == "EVAL_UNKNOWN_COLLECTION"
        remote.drop_collection.assert_not_called()
        remote.close.assert_called_once()

    def test_error_redaction_drift_and_bad_hits(self, sample: _Sample) -> None:
        svc = MagicMock()
        d = sample.runs(sample.dev)["D01"]
        svc.diagnose.side_effect = [
            RuntimeError("secret"),
            replace(d, build_id="e" * 32),
            replace(d, recalled=19),
            d,
        ]
        runs, errors = cli.collect(svc, sample.dev[:4], {}, _ID, None)
        assert not runs and errors == {
            "D01": "EVAL_FAILED",
            "D02": "EVAL_DRIFT",
            "D03": "EVAL_RANK_INVALID",
            "D04": "EVAL_HIT_INVALID",
        }
        svc.search.assert_not_called()

    def test_offline_workflow(
        self,
        root: Path,
        monkeypatch: pytest.MonkeyPatch,
        sample: _Sample,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        cfg = _config()
        db = _Database(cli.guard(cfg, root))
        mongo = db.client()
        models = _Models(sample)
        remote = _Milvus(models)
        admin = MagicMock()
        admin.list_databases.side_effect = [[], [cli.MILVUS], [cli.MILVUS]]

        def connect(_: Any, *, database: str) -> Any:
            assert database in ("default", cli.MILVUS)
            return admin if database == "default" else remote

        runtime = MagicMock()
        case = idx._Case(root / "tokens")
        runtime.budget = case.worker.budget
        runtime.__enter__.return_value = runtime
        runtime.device = "cpu"
        runtime.load.return_value = {"weight_sha256": "f" * 64, "config_sha256": "d" * 64}
        monkeypatch.setattr(cli, "PROJECT_ROOT", root)
        monkeypatch.setattr(cli, "load_settings", lambda: cfg)
        monkeypatch.setattr(cli, "create_mongo_client", lambda _: mongo)
        monkeypatch.setattr(cli, "connect", connect)
        monkeypatch.setattr(cli, "BGERuntime", lambda *a, **kw: runtime)
        monkeypatch.setattr(cli, "current_recipe", lambda _: case.recipe)
        monkeypatch.setattr(cli, "BGEEmbedder", lambda _: models)
        monkeypatch.setattr(cli, "BGEReranker", lambda _: models)

        def run(mode: str, expected: int = 0) -> Row:
            code = cli.main(["--profile", "eval", "--" + mode])
            out = capsys.readouterr().out
            assert code == expected and len(out.splitlines()) == 1, out
            obj: Row = json.loads(out)
            assert obj["ok"] == (code == 0)
            return obj

        assert run("check")["fixed"] == 20
        assert not mongo.get_database.called
        first = run("prepare")
        assert first["chunks"] >= 30 and len(db.rows) == 7 and first["documents"] == 6
        assert run("prepare")["build_id"] == first["build_id"]
        admin.create_database.assert_called_once_with(db_name=cli.MILVUS, timeout=20)
        path = root / cli.DIR / "retrieval" / ev.sha(cli.USER)[:12]
        pointer = (path / "active.json").read_bytes()
        fixed = root / "eval/stage5b/questions.jsonl"
        hidden = fixed.rename(root / "hidden")
        selected = run("calibrate")
        assert selected["min_score"] == 0.21 and selected["positive"] == selected["negative"] == 4
        assert run("calibrate")["outcome"] == "FROZEN"
        assert models.queries == [g.question.query for g in sample.dev]
        hidden.rename(fixed)
        record = path / "reports" / selected["report"]
        before = record.read_bytes()
        assert run("retrieval", 3)["error_code"] == "UNCALIBRATED"
        cfg = _config(0.35)
        assert run("retrieval", 3)["error_code"] == "CALIBRATION_MISMATCH"
        cfg = _config(0.21)
        report = run("retrieval")
        assert report["passed"] and report["final_complete"] == 16
        saved = cal.read_report(path / "reports" / report["report"])
        assert len(saved["rows"]) == 20 and saved["fixed"] == ev.FIXED
        assert sample.fixed[0].question.query not in json.dumps(saved, ensure_ascii=False)
        perf = run("benchmark")
        assert perf["rounds"] == 3 and perf["p95_ms"]["total"] >= perf["p50_ms"]["total"]
        assert models.queries[-4:] == [sample.dev[0].question.query] * 4
        assert before == record.read_bytes() and pointer == (path / "active.json").read_bytes()
        assert remote.rows["knowledge_chunks"] == [{"old": "untouched"}]
