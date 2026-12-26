"""正式检索只绑定活动版本。独立校准入口可对已固定的 READY 候选做只读诊断。"""

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.integrations.milvus.schema import DIMENSION, SCALARS
from knowledge_base_agent.integrations.milvus.store import SCHEMA_HASH, scalars
from knowledge_base_agent.retrieval import ranking
from knowledge_base_agent.retrieval.chunking import DocumentChunker
from knowledge_base_agent.retrieval.config import RetrievalSettings
from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
from knowledge_base_agent.retrieval.models import (
    Chunk,
    IndexManifest,
    IndexRecipe,
    IndexReference,
    SearchCalibration,
    SearchCandidate,
    SearchDiagnostic,
    SearchResult,
)
from knowledge_base_agent.retrieval.protocol import (
    DocumentSource,
    PassageReranker,
    QueryEncoder,
    SearchStore,
)
from knowledge_base_agent.retrieval.token_budget import digest

Row = dict[str, Any]


def _check(condition: bool, code: str) -> None:
    if not condition:
        raise RetrievalError("本地检索校验失败", code=code)


def _number(value: object, low: float, high: float, code: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise RetrievalError("分数格式或范围不合法", code=code)
    return float(value)


@dataclass(frozen=True, slots=True, repr=False)
class _Passage:
    file_name: str
    chunk: Chunk
    score: float


def _idle() -> None:
    pass


def pin_candidate(
    catalog: IndexCatalog, build_id: str, pinned: IndexReference | None = None
) -> tuple[IndexReference, IndexManifest]:
    """仅供离线校准。旧代次、已发布版本和无有效回执的构建均不可用。"""
    active = catalog.active()
    ref, manifest = catalog.read(build_id, pinned)
    if active:
        _check(
            build_id != active.current.build_id
            and (active.previous is None or build_id != active.previous.build_id),
            "INDEX_NOT_CANDIDATE",
        )
    _check(
        manifest.base_generation == (active.generation if active else None)
        and catalog.active() == active,
        "INDEX_STALE_BASE",
    )
    return ref, manifest


class SearchService:
    """同步核心。用户和模型由装配层绑定，查询参数不能覆盖。"""

    def __init__(
        self,
        source: DocumentSource,
        chunker: DocumentChunker,
        encoder: QueryEncoder,
        reranker: PassageReranker,
        store: SearchStore,
        catalog: IndexCatalog,
        *,
        settings: RetrievalSettings,
        recipe: IndexRecipe,
        reranker_fingerprint: str,
        calibration: SearchCalibration | None = None,
        expected_build: str | None = None,
    ):
        self.source = source
        self.chunker = chunker
        self.encoder = encoder
        self.reranker = reranker
        self.store = store
        self.catalog = catalog
        self.settings = settings
        self.recipe = recipe
        self.reranker_fingerprint = reranker_fingerprint
        self.calibration = calibration
        self.expected_build = expected_build

    def _pin(self) -> IndexManifest:
        pointer = self.catalog.active()
        if pointer is None:
            raise RetrievalError("尚未发布索引", code="INDEX_NOT_READY")
        _check(
            self.expected_build is None or self.expected_build == pointer.current.build_id,
            "INDEX_ACTIVE_CHANGED",
        )
        _, m = self.catalog.read(pointer.current.build_id, pointer.current)
        _check(pointer.scope == self.catalog.scope, "INDEX_SCOPE_MISMATCH")
        self._validate_manifest(m)
        return m

    def _validate_manifest(self, m: IndexManifest) -> None:
        _check(
            m.target.scope == self.catalog.scope
            and m.target.scope.prefix == self.settings.collection_prefix
            and m.snapshot.user_key == self.catalog.scope.user_key,
            "INDEX_SCOPE_MISMATCH",
        )
        _check(
            m.recipe == self.recipe
            and self.recipe.schema_fingerprint == SCHEMA_HASH
            and self.recipe.settings_fingerprint == self.chunker.fingerprint,
            "INDEX_RECIPE_CHANGED",
        )

    def _fingerprint(self, m: IndexManifest) -> str:
        return digest(
            [
                m.target.scope.model_dump(mode="json"),
                m.snapshot.fingerprint,
                self.recipe.model_dump(mode="json"),
                self.reranker_fingerprint,
                self.settings.recall_k,
                self.settings.top_k,
                ranking.POLICY,
                ranking.BODY_LIMIT,
                ranking.WIRE_LIMIT,
                ranking.PER_DOCUMENT,
            ]
        )

    def _minimum(self, fingerprint: str) -> float:
        report = self.calibration
        if report is None or self.settings.min_score is None:
            raise RetrievalError("尚未校准，不开放正式检索", code="UNCALIBRATED")
        _check(
            report.fingerprint == fingerprint and report.min_score == self.settings.min_score,
            "CALIBRATION_MISMATCH",
        )
        return _number(report.min_score, 0, 1, "CALIBRATION_MISMATCH")

    def _restore(
        self, m: IndexManifest, rows: Sequence[Row], checkpoint: Callable[[], None]
    ) -> list[_Passage]:
        positions = {e.document_id: i for i, e in enumerate(m.snapshot.entries)}
        groups: dict[str, list[Row]] = defaultdict(list)
        user = m.target.scope.user_key
        for row in rows:
            _check(
                set(row) == {*SCALARS, "distance"}
                and row["user_key"] == user
                and row["build_id"] == m.target.build_id
                and isinstance(row["document_id"], str)
                and row["document_id"] in positions,
                "INDEX_HIT_INVALID",
            )
            groups[row["document_id"]].append(row)
        found: dict[str, _Passage] = {}
        for doc_id, group in groups.items():
            checkpoint()
            index = self.catalog.read_doc(m, positions[doc_id])
            doc = self.source.read(index.entry)
            _check(doc.entry == index.entry and doc.entry.user_key == user, "SOURCE_STALE")
            for row in group:
                n = row["chunk_no"]
                _check(type(n) is int and 0 <= n < len(index.chunks), "INDEX_HIT_INVALID")
                meta = index.chunks[n]
                expected = scalars(m.target, meta)
                _check(
                    all(type(row[k]) is type(v) and row[k] == v for k, v in expected.items()),
                    "INDEX_HIT_INVALID",
                )
                score = _number(row["distance"], -1.0001, 1.0001, "INDEX_HIT_INVALID")
                prior = found.get(meta.chunk_id)
                if prior is not None:
                    _check(prior.chunk.metadata == meta, "INDEX_HIT_INVALID")
                    if prior.score >= score:
                        continue
                chunk = self.chunker.restore(doc, meta)
                _check(
                    self.chunker.budget.embed.count(chunk.text) == meta.body_tokens,
                    "CHUNK_MISMATCH",
                )
                found[meta.chunk_id] = _Passage(doc.file_name, chunk, score)
            del doc
        return sorted(found.values(), key=lambda p: (-p.score, p.chunk.metadata.chunk_id))

    def _execute(
        self,
        query: str,
        top_k: int | None,
        *,
        diagnostic: bool,
        checkpoint: Callable[[], None],
        candidate: IndexReference | None = None,
    ) -> SearchResult | SearchDiagnostic:
        start = last = perf_counter()
        timings: dict[str, float] = {}

        def stage(name: str) -> None:
            nonlocal last
            checkpoint()
            now = perf_counter()
            timings[name] = round((now - last) * 1000, 3)
            last = now

        try:
            checkpoint()
            _check(type(query) is str, "QUERY_INVALID")
            clean = self.chunker.budget.check_query(query)
            k = self.settings.top_k if top_k is None else top_k
            _check(type(k) is int and 1 <= k <= 5, "TOP_K_INVALID")
            if candidate is None:
                m = self._pin()
            else:
                _check(
                    diagnostic and self.calibration is None and self.expected_build is None,
                    "INDEX_NOT_CANDIDATE",
                )
                _, m = pin_candidate(self.catalog, candidate.build_id, candidate)
                self._validate_manifest(m)
            fingerprint = self._fingerprint(m)
            minimum = None if diagnostic else self._minimum(fingerprint)
            stage("pin")
            self.store.ensure_loaded(m.target, m.collection_id)
            stage("ready")
            vector = self.encoder.embed_query(clean)
            _check(
                len(vector) == DIMENSION and math.isclose(math.hypot(*vector), 1.0, abs_tol=1e-4),
                "EMBED_OUTPUT_INVALID",
            )
            stage("embed")
            rows = self.store.search(m.target, vector, self.settings.recall_k)
            _check(len(rows) <= self.settings.recall_k, "INDEX_HIT_INVALID")
            stage("recall")
            passages = self._restore(m, rows, checkpoint)
            stage("verify")
            scores: Sequence[float] = ()
            if passages:
                scores = self.reranker.score(clean, [p.chunk.passage for p in passages])
            _check(len(scores) == len(passages), "RERANK_OUTPUT_INVALID")
            candidates = [
                SearchCandidate(
                    p.chunk.metadata,
                    p.file_name,
                    p.chunk.text,
                    p.chunk.passage.removesuffix(p.chunk.text).rstrip(),
                    p.score,
                    _number(score, 0, 1, "RERANK_OUTPUT_INVALID"),
                )
                for p, score in zip(passages, scores, strict=True)
            ]
            stage("rerank")
            ranked = ranking.order(candidates)
            chosen = ranking.select(ranked, k, minimum=minimum)
            if not diagnostic:
                checkpoint()
                return SearchResult(m.target.build_id, m.target.scope.user_key, chosen)
            dense = ranking.select(ranking.order(candidates, dense=True), k)
            if candidate is not None:
                pin_candidate(self.catalog, candidate.build_id, candidate)
            stage("select")
            timings["total"] = round((last - start) * 1000, 3)
            return SearchDiagnostic(
                m.target.build_id,
                fingerprint,
                len(rows),
                ranked,
                tuple(c.metadata.chunk_id for c in dense),
                tuple(c.metadata.chunk_id for c in chosen),
                tuple(timings.items()),
            )
        except RetrievalError:
            raise
        except TimeoutError:
            raise RetrievalError("检索超时", code="SEARCH_TIMEOUT") from None
        except Exception:
            raise RetrievalError("检索依赖异常", code="SEARCH_FAILED") from None

    def search(
        self, query: str, top_k: int | None = None, *, checkpoint: Callable[[], None] = _idle
    ) -> SearchResult:
        result = self._execute(query, top_k, diagnostic=False, checkpoint=checkpoint)
        assert isinstance(result, SearchResult)
        return result

    def diagnose(
        self, query: str, top_k: int | None = None, *, checkpoint: Callable[[], None] = _idle
    ) -> SearchDiagnostic:
        result = self._execute(query, top_k, diagnostic=True, checkpoint=checkpoint)
        assert isinstance(result, SearchDiagnostic)
        return result

    def _diagnose_candidate(self, query: str, ref: IndexReference) -> SearchDiagnostic:
        result = self._execute(query, None, diagnostic=True, checkpoint=_idle, candidate=ref)
        assert isinstance(result, SearchDiagnostic)
        return result
