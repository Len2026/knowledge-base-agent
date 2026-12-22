"""5B.6 以 5B.5 的真实本地发布目录为输入，无网络、无模型下载。"""

import asyncio
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from test_retrieval_index import _Case

from knowledge_base_agent.config.settings import Settings
from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.integrations.milvus.schema import SCALARS
from knowledge_base_agent.retrieval import ranking
from knowledge_base_agent.retrieval.config import RetrievalSettings
from knowledge_base_agent.retrieval.models import SearchCalibration, SearchCandidate
from knowledge_base_agent.retrieval.runtime import SearchRuntime
from knowledge_base_agent.retrieval.search_service import SearchService
from scripts import search_knowledge as cli

Row = dict[str, Any]
_QUERY = "蓝色  样本"
_BODY = "# 星桥计划\n\n编号 ALPHA-51，蓝色。📘\n"
_OTHER = "编号 BETA-52，橙色。"


class _Models:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.pairs: list[tuple[str, str]] = []

    def embed_query(self, query: str) -> Sequence[float]:
        self.queries.append(query)
        return [1.0] + [0.0] * 1023

    def score(self, query: str, passages: Sequence[str]) -> Sequence[float]:
        self.pairs.extend((query, p) for p in passages)
        return [0.9 if "ALPHA" in p else 0.2 for p in passages]


class _Fixture:
    def __init__(self, folder: Path, patch: pytest.MonkeyPatch):
        case = self.case = _Case(folder / "中文 资料")
        case.source.docs.clear()
        self.a = case.source.add(_BODY)
        self.b = case.source.add(_OTHER)
        self.info = case.publish()
        self.models = _Models()
        self.rows: list[Row] = []
        for r in case.remote.rows[self.info["collection"]]:
            self.rows.append(
                {k: r[k] for k in SCALARS}
                | {"distance": 0.25 if r["document_id"] == self.a else 0.85}
            )
        self.rows.sort(key=lambda r: -r["distance"])
        self.filters: list[str] = []
        patch.setattr(case.remote, "search", self.hits)
        self.settings = RetrievalSettings(collection_prefix=case.scope.prefix, min_score=0.5)
        self.service = SearchService(
            case.source,
            case.worker,
            self.models,
            self.models,
            case.store,
            case.catalog,
            settings=self.settings,
            recipe=case.recipe,
            reranker_fingerprint="8" * 64,
        )

    def hits(self, collection_name: str, **kwargs: Any) -> list[list[Row]]:
        assert collection_name == self.info["collection"] and kwargs["limit"] == 20
        assert kwargs["consistency_level"] == "Strong" and set(kwargs["output_fields"]) == set(
            SCALARS
        )
        self.filters.append(kwargs["filter"])
        return [
            [
                {
                    "id": r["chunk_id"],
                    "entity": {k: v for k, v in r.items() if k != "distance"},
                    "distance": r["distance"],
                }
                for r in self.rows
            ]
        ]

    def calibrate(self, threshold: float = 0.5) -> None:
        report = self.service.diagnose(_QUERY)
        self.service.settings = self.settings.model_copy(update={"min_score": threshold})
        self.service.calibration = SearchCalibration(
            fingerprint=report.fingerprint, min_score=threshold
        )
        self.models.queries.clear()
        self.models.pairs.clear()
        self.filters.clear()


@pytest.fixture
def fx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Fixture:
    return _Fixture(tmp_path, monkeypatch)


def _error(exc: pytest.ExceptionInfo[RetrievalError], code: str) -> None:
    assert exc.value.code == code and _QUERY not in str(exc.value)


class TestA:
    def test_query_validation(self, fx: _Fixture) -> None:
        invalid: tuple[Any, ...] = (" ", "a\x00b", "a" * 257, "问" * 81, None, True)
        for query in invalid:
            with pytest.raises(RetrievalError) as exc:
                fx.service.diagnose(query)
            assert exc.value.code in ("QUERY_INVALID", "QUERY_TOO_LONG")
        assert not fx.models.queries
        fx.service.diagnose(" \t" + _QUERY + "\n")
        assert fx.models.queries == [_QUERY] and all(q == _QUERY for q, _ in fx.models.pairs)

    def test_strict_top_k(self, fx: _Fixture) -> None:
        invalid: tuple[Any, ...] = (0, 6, True, "2", 1.0)
        for k in invalid:
            with pytest.raises(RetrievalError) as exc:
                fx.service.diagnose(_QUERY, k)
            _error(exc, "TOP_K_INVALID")
        result = fx.service.diagnose(_QUERY, 1)
        assert len(result.reranked_ids) == 1 and len(result.ranked) == 2

    def test_fixed_scope_and_filter(self, fx: _Fixture) -> None:
        before = fx.case.pointer()
        result = fx.service.diagnose(_QUERY)
        assert fx.filters == [
            f'user_key == "{fx.case.scope.user_key}" and build_id == "{result.build_id}"'
        ]
        assert before == fx.case.pointer() and result.build_id == fx.info["build_id"]
        for field, value in (("user_key", "0" * 64), ("build_id", "b" * 32)):
            old = fx.rows[0][field]
            fx.rows[0][field] = value
            with pytest.raises(RetrievalError) as exc:
                fx.service.diagnose(_QUERY)
            _error(exc, "INDEX_SEARCH_INVALID")
            fx.rows[0][field] = old

    def test_one_pointer_per_request(self, fx: _Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
        active = MagicMock(wraps=fx.case.catalog.active)
        monkeypatch.setattr(fx.case.catalog, "active", active)
        fx.service.diagnose(_QUERY)
        active.assert_called_once_with()
        fx.service.expected_build = "0" * 32
        with pytest.raises(RetrievalError) as exc:
            fx.service.diagnose(_QUERY)
        _error(exc, "INDEX_ACTIVE_CHANGED")
        assert len(fx.filters) == 1

    def test_cli_closed_and_private(
        self, fx: _Fixture, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        guard = MagicMock(side_effect=AssertionError("unexpected I/O"))
        monkeypatch.setattr(cli, "load_settings", guard)
        assert cli.main(["--query", _QUERY]) == 3
        assert json.loads(capsys.readouterr().out)["error_code"] == "UNCALIBRATED"
        guard.assert_not_called()
        monkeypatch.setattr(cli, "load_settings", Settings)
        monkeypatch.setattr(cli, "connect", guard)
        monkeypatch.setattr(cli, "create_mongo_client", guard)
        assert cli.main(["--diagnose", "--query", _QUERY]) == 3
        assert json.loads(capsys.readouterr().out)["error_code"] == "INDEX_PROFILE_MISMATCH"
        guard.assert_not_called()
        for flag in ("--user", "--collection", "--threshold", "--profile"):
            with pytest.raises(SystemExit) as exc:
                cli.main(["--diagnose", "--query", _QUERY, flag, "business"])
            assert exc.value.code == 2 and _QUERY not in capsys.readouterr().err
        result = fx.service.diagnose(_QUERY)
        monkeypatch.setattr(cli, "_run", lambda args: cli._summary(result))
        assert cli.main(["--diagnose", "--query", _QUERY]) == 0
        raw = capsys.readouterr().out
        assert len(raw.splitlines()) == 1
        data = json.loads(raw)
        assert data["outcome"] == "DIAGNOSTIC" and data["candidates"] == 2
        assert not data["threshold_applied"] and "hits" not in data
        assert set(data["timings_ms"]) == {
            "pin",
            "ready",
            "embed",
            "recall",
            "verify",
            "rerank",
            "select",
            "total",
        }
        assert not any(s in str(data) for s in (_QUERY, "ALPHA", "秘密", fx.case.scope.user_key))


class TestB:
    def test_local_offsets_and_passage(self, fx: _Fixture) -> None:
        fx.calibrate()
        result = fx.service.search(_QUERY)
        (hit,) = result.hits
        m = hit.metadata
        assert m.document_id == fx.a and hit.excerpt == _BODY[m.start_char : m.end_char]
        assert "📘" in hit.excerpt and hit.file_name == "秘密 文件.md"
        assert result.status == "ok" and result.user_key == fx.case.scope.user_key
        assert result.build_id == fx.info["build_id"] and "ALPHA" not in repr(result)
        assert (_QUERY, hit.excerpt) in fx.models.pairs

    def test_one_read_and_duplicate_pk(self, fx: _Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
        reader = MagicMock(wraps=fx.case.source.read)
        monkeypatch.setattr(fx.case.source, "read", reader)
        fx.rows.extend([dict(fx.rows[1], distance=0.97), dict(fx.rows[0])])
        result = fx.service.diagnose(_QUERY)
        assert reader.call_count == 2 and len(fx.models.pairs) == 2
        assert (
            result.recalled == 4
            and len(result.ranked) == 2
            and result.ranked[0].dense_score == 0.97
        )
        fx.rows[-1]["chunk_no"] = 100
        with pytest.raises(RetrievalError) as exc:
            fx.service.diagnose(_QUERY)
        _error(exc, "INDEX_HIT_INVALID")

    def test_bad_metadata(self, fx: _Fixture) -> None:
        for key, value in (
            ("document_id", str(uuid4())),
            ("chunk_sha256", "0" * 64),
            ("chunk_no", -1),
            ("attempt_count", 2),
            ("start_char", False),
            ("end_char", 900),
            ("path", r"C:\evil"),
        ):
            original = fx.rows[0].copy()
            fx.rows[0][key] = value
            with pytest.raises(RetrievalError) as exc:
                fx.service.diagnose(_QUERY)
            _error(exc, "INDEX_HIT_INVALID")
            fx.rows[0] = original
        assert not fx.models.pairs

    def test_source_changed(self, fx: _Fixture) -> None:
        doc = fx.case.source.docs[fx.a]
        fx.case.source.docs[fx.a] = replace(doc, text=doc.text.replace("蓝色", "红色"))
        with pytest.raises(RetrievalError) as exc:
            fx.service.diagnose(_QUERY)
        _error(exc, "CHUNK_MISMATCH")
        entry = doc.entry.model_copy(update={"attempt_id": str(uuid4())})
        fx.case.source.docs[fx.a] = replace(doc, entry=entry)
        with pytest.raises(RetrievalError) as exc:
            fx.service.diagnose(_QUERY)
        _error(exc, "SOURCE_STALE")
        assert not fx.models.pairs

    def test_manifest_and_recipe(self, fx: _Fixture) -> None:
        fx.service.recipe = fx.case.recipe.model_copy(update={"weight_sha256": "9" * 64})
        with pytest.raises(RetrievalError) as exc:
            fx.service.diagnose(_QUERY)
        _error(exc, "INDEX_RECIPE_CHANGED")
        assert not fx.models.queries
        fx.service.recipe = fx.case.recipe
        path = fx.case.base / "builds" / fx.info["build_id"] / "docs" / f"{fx.a}.json"
        path.write_bytes(path.read_bytes() + b" ")
        with pytest.raises(RetrievalError) as exc:
            fx.service.diagnose(_QUERY)
        _error(exc, "INDEX_CATALOG_INVALID")
        assert not fx.models.pairs


def _item(
    base: SearchCandidate,
    i: int,
    *,
    start: int | None = None,
    body: str = "样本",
    tokens: int = 10,
    doc: str | None = None,
) -> SearchCandidate:
    pos = i * 10 if start is None else start
    meta = base.metadata.model_copy(
        update={
            "chunk_id": f"{i:064x}",
            "chunk_sha256": f"{i:064x}",
            "chunk_no": i,
            "document_id": doc or base.metadata.document_id,
            "body_tokens": tokens,
            "start_char": pos,
            "end_char": pos + 10,
        }
    )
    return replace(base, metadata=meta, excerpt=body, context="")


class TestC:
    def test_rerank_and_tiebreak(self, fx: _Fixture) -> None:
        result = fx.service.diagnose(_QUERY)
        a, b = result.ranked
        assert a.metadata.document_id == fx.a and b.metadata.document_id == fx.b
        assert result.dense_ids == (b.metadata.chunk_id, a.metadata.chunk_id)
        assert result.reranked_ids == tuple(reversed(result.dense_ids))
        tied = replace(b, rerank_score=a.rerank_score)
        assert ranking.order((a, tied)) == (tied, a)
        x, y = _item(a, 1), _item(a, 2)
        assert ranking.order((y, x)) == (x, y)

    def test_calibration_and_empty(self, fx: _Fixture) -> None:
        with pytest.raises(RetrievalError) as exc:
            fx.service.search(_QUERY)
        _error(exc, "UNCALIBRATED")
        assert not fx.models.queries
        fx.calibrate(0.9)
        assert len(fx.service.search(_QUERY).hits) == 1
        fx.service.reranker_fingerprint = "4" * 64
        with pytest.raises(RetrievalError) as exc:
            fx.service.search(_QUERY)
        _error(exc, "CALIBRATION_MISMATCH")
        fx.calibrate(0.91)
        assert fx.service.search(_QUERY).status == "no_evidence"
        assert len(fx.service.diagnose(_QUERY).reranked_ids) == 2
        fx.rows.clear()
        fx.models.pairs.clear()
        empty = fx.service.search(_QUERY)
        assert empty.status == "no_evidence" and empty.hits == () and not fx.models.pairs

    def test_dedup_overlap_and_diversity(self, fx: _Fixture) -> None:
        base = fx.service.diagnose(_QUERY).ranked[0]
        a, b, c = (_item(base, i) for i in (0, 1, 2))
        overlap = _item(base, 3, start=2)
        other = _item(base, 4, doc=fx.b)
        clone = _item(base, 2, doc=fx.b)
        assert ranking.select((a, overlap), 5) == (a,)
        near = _item(base, 3, start=3)
        assert ranking.select((a, near), 5) == (a, near)
        assert ranking.select((a, b, c, clone, other), 4) == (a, b, other, c)
        assert ranking.select((a, b, c), 3) == (a, b, c)

    def test_whole_evidence_budgets(self, fx: _Fixture) -> None:
        base = fx.service.diagnose(_QUERY).ranked[0]
        items = [_item(base, i, tokens=384, body=f"片段{i}") for i in range(5)]
        small = _item(base, 5, tokens=264)
        assert ranking.select([*items, small], 5) == (*items[:4], small)
        big = _item(base, 6, body="文" * 8192)
        selected = ranking.select((big, small), 5)
        assert selected == (small,)
        public = ranking.public_json(selected)
        assert len(public.encode("utf-8")) <= 24 * 1024
        assert json.loads(public) == {
            "status": "ok",
            "hits": [{"ref": "S1", "context": "", "excerpt": small.excerpt}],
        }

    def test_no_dense_fallback(self, fx: _Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
        fx.calibrate()
        for scores in ([0.9], [float("nan"), 0.3], [True, 0.8], [-0.1, 0.8], [0.1, 1.1]):
            monkeypatch.setattr(fx.models, "score", MagicMock(return_value=scores))
            with pytest.raises(RetrievalError) as exc:
                fx.service.search(_QUERY)
            _error(exc, "RERANK_OUTPUT_INVALID")
        monkeypatch.setattr(fx.models, "score", MagicMock(side_effect=RuntimeError(_QUERY)))
        with pytest.raises(RetrievalError) as exc:
            fx.service.search(_QUERY)
        _error(exc, "SEARCH_FAILED")
        fx.rows[0]["distance"] = float("inf")
        with pytest.raises(RetrievalError) as exc:
            fx.service.diagnose(_QUERY)
        _error(exc, "INDEX_SEARCH_INVALID")


class TestD:
    def test_readiness_and_reload(self, fx: _Fixture, tmp_path: Path) -> None:
        fx.case.remote.loaded.clear()
        fx.service.diagnose(_QUERY)
        assert fx.info["collection"] in fx.case.remote.loaded
        fx.service.catalog = _Case(tmp_path / "空目录").catalog
        with pytest.raises(RetrievalError) as exc:
            fx.service.diagnose(_QUERY)
        _error(exc, "INDEX_NOT_READY")
        assert len(fx.filters) == 1 and not (tmp_path / "空目录").exists()

    def test_timeout_occupies_slot(self, fx: _Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
        entered = Event()
        release = Event()

        def blocked(query: str) -> list[float]:
            entered.set()
            assert release.wait(5)
            return [1.0] + [0.0] * 1023

        monkeypatch.setattr(fx.models, "embed_query", blocked)
        with SearchRuntime(fx.service, timeout=0.75, queue_size=0) as runtime:
            try:
                with pytest.raises(RetrievalError) as exc:
                    runtime.diagnose(_QUERY)
                _error(exc, "SEARCH_TIMEOUT")
                assert entered.is_set()
                with pytest.raises(RetrievalError) as exc:
                    runtime.diagnose(_QUERY)
                _error(exc, "SEARCH_BUSY")
            finally:
                release.set()
        assert not fx.filters

    def test_async_cancel_and_close(self, fx: _Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
        fx.calibrate()
        release = Event()
        entered = Event()
        cleanup = MagicMock()
        runtime = SearchRuntime(fx.service, queue_size=0, cleanup=cleanup)

        def blocked(query: str) -> list[float]:
            entered.set()
            assert release.wait(5)
            return [1.0] + [0.0] * 1023

        async def exercise() -> None:
            assert (await runtime.asearch(_QUERY)).status == "ok"
            fx.filters.clear()
            monkeypatch.setattr(fx.models, "embed_query", blocked)
            task = asyncio.create_task(runtime.asearch(_QUERY))
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                with pytest.raises(RetrievalError) as exc:
                    await runtime.asearch(_QUERY)
                _error(exc, "SEARCH_BUSY")
                cleanup.assert_not_called()
            finally:
                release.set()
                await runtime.aclose()

        asyncio.run(exercise())
        runtime.close()
        cleanup.assert_called_once_with()
        assert not fx.filters
        with pytest.raises(RetrievalError) as exc:
            runtime.search(_QUERY)
        _error(exc, "SEARCH_CLOSED")
