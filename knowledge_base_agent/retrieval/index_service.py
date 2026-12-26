"""全量重建只生成 READY。单独校验、比较代次后发布，旧版本保留。"""

from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any
from uuid import uuid4

from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.integrations.bge import BGERuntime
from knowledge_base_agent.integrations.milvus.schema import VECTOR
from knowledge_base_agent.integrations.milvus.store import BATCH, SCHEMA_HASH, scalars
from knowledge_base_agent.retrieval.chunking import DocumentChunker
from knowledge_base_agent.retrieval.config import EMBEDDER, inspect_model
from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
from knowledge_base_agent.retrieval.models import (
    ActiveIndex,
    ChunkMetadata,
    CorpusSnapshot,
    DocumentIndex,
    IndexManifest,
    IndexRecipe,
    IndexReference,
    PhysicalIndex,
)
from knowledge_base_agent.retrieval.protocol import DocumentSource, IndexEncoder, IndexStore
from knowledge_base_agent.retrieval.release import read_release
from knowledge_base_agent.retrieval.token_budget import TokenBudget

Report = dict[str, Any]


@dataclass(frozen=True, slots=True)
class ConfirmedBuild:
    """业务 CLI 已核对的计划。独立导入进程不持有索引锁，须复查非完成记录。"""

    generation: str | None
    source: str
    settings: str
    chunks: int
    verify_inventory: Callable[[CorpusSnapshot], None]
    prepare_encoder: Callable[[IndexRecipe], None]


@dataclass(frozen=True, slots=True)
class ReleaseApproval:
    """仅用于业务入口。回滚目标由锁内读取的 previous 决定。"""

    generation: str | None
    build_id: str
    calibration_id: str | None
    excluded: int
    minimum: float | None
    verify_inventory: Callable[[CorpusSnapshot], None]
    reranker: Callable[[], str]


def _require(ok: bool, code: str) -> None:
    if not ok:
        raise RetrievalError("构建校验失败", code=code)


def current_recipe(runtime: BGERuntime) -> IndexRecipe:
    """读取磁盘真实状态，防止长时间构建中分词文件或编码权重被替换。"""
    cfg = runtime.settings
    budget = TokenBudget.from_local(cfg, project_root=runtime.root)
    _require(budget.fingerprint == runtime.budget.fingerprint, "INDEX_RECIPE_CHANGED")
    info = inspect_model(cfg.bge_m3, EMBEDDER, runtime.root)
    return IndexRecipe(
        settings_fingerprint=budget.fingerprint,
        schema_fingerprint=SCHEMA_HASH,
        weight_sha256=str(info["weight_sha256"]),
        config_sha256=str(info["config_sha256"]),
        tokenizer_fingerprint=budget.embed.fingerprint,
        precision="fp32" if runtime.device == "cpu" else "fp16",
        flagembedding=version("FlagEmbedding"),
        torch=version("torch"),
    )


def _report(outcome: str, m: IndexManifest) -> Report:
    return {
        "outcome": outcome,
        "build_id": m.target.build_id,
        "collection": m.collection,
        "documents": m.documents,
        "chunks": m.chunks,
        "vector_bytes": m.chunks * 4096,
        "source": m.snapshot.fingerprint,
        "error_code": None,
    }


class ExcludedMismatch(RetrievalError):
    def __init__(self, count: int):
        super().__init__("请确认排除的新增文档数", code="INDEX_EXCLUDED_MISMATCH")
        self.count = count


class IndexService:
    def __init__(
        self,
        source: DocumentSource,
        chunker: DocumentChunker,
        encoder: IndexEncoder,
        store: IndexStore,
        catalog: IndexCatalog,
        recipe: Callable[[], IndexRecipe],
    ):
        self.source = source
        self.chunker = chunker
        self.encoder = encoder
        self.store = store
        self.catalog = catalog
        self.recipe = recipe
        self.attempt: PhysicalIndex | None = None

    def _snapshot(self) -> CorpusSnapshot:
        snap = self.source.snapshot()
        _require(snap.user_key == self.catalog.scope.user_key, "INDEX_SCOPE_MISMATCH")
        return snap

    def _settings(self) -> IndexRecipe:
        recipe = self.recipe()
        _require(
            recipe.settings_fingerprint == self.chunker.fingerprint
            and recipe.schema_fingerprint == SCHEMA_HASH,
            "INDEX_RECIPE_CHANGED",
        )
        return recipe

    def _prepare(self, target: PhysicalIndex, snap: CorpusSnapshot) -> tuple[tuple[str, ...], int]:
        hashes = []
        ids: set[str] = set()
        for entry in snap.entries:
            doc = self.source.read(entry)
            _require(doc.entry == entry, "SOURCE_STALE")
            chunks = tuple(part.metadata for part in self.chunker.split(doc))
            for m in chunks:
                _require(m.chunk_id not in ids, "INDEX_DUPLICATE_CHUNK")
                ids.add(m.chunk_id)
            hashes.append(self.catalog.write_doc(target, DocumentIndex(entry=entry, chunks=chunks)))
        _require(bool(ids), "INDEX_EMPTY")
        return tuple(hashes), len(ids)

    def _metadata(
        self, target: PhysicalIndex, snap: CorpusSnapshot, hashes: tuple[str, ...]
    ) -> Iterator[ChunkMetadata]:
        for entry, checksum in zip(snap.entries, hashes, strict=True):
            doc = self.catalog.read_part(target, entry.document_id, checksum)
            _require(doc.entry == entry, "INDEX_CATALOG_INVALID")
            for meta in doc.chunks:
                _require(
                    meta.settings_fingerprint == self.chunker.fingerprint, "INDEX_RECIPE_CHANGED"
                )
                yield meta

    def _write(
        self, target: PhysicalIndex, snap: CorpusSnapshot, hashes: tuple[str, ...]
    ) -> list[float]:
        sample: list[float] = []
        pending: list[dict[str, Any]] = []
        for entry, checksum in zip(snap.entries, hashes, strict=True):
            index = self.catalog.read_part(target, entry.document_id, checksum)
            doc = self.source.read(entry)
            _require(index.entry == doc.entry == entry, "SOURCE_STALE")
            parts = self.chunker.split(doc)
            _require(tuple(part.metadata for part in parts) == index.chunks, "INDEX_CHUNKS_CHANGED")
            for start in range(0, len(parts), BATCH):
                group = parts[start : start + BATCH]
                vectors = self.encoder.embed_documents([part.passage for part in group])
                _require(len(vectors) == len(group), "EMBED_OUTPUT_INVALID")
                for part, vector in zip(group, vectors, strict=True):
                    values = list(vector)
                    if not sample:
                        sample = values.copy()
                    pending.append({**scalars(target, part.metadata), VECTOR: values})
                    if len(pending) == BATCH:
                        self.store.insert(target, pending)
                        pending = []
        if pending:
            self.store.insert(target, pending)
        self.store.finish(target)
        return sample

    def _verify(self, m: IndexManifest, *, allow_extra: bool = False) -> list[str]:
        _require(self._settings() == m.recipe, "INDEX_RECIPE_CHANGED")
        self.store.verify(
            m.target,
            m.collection_id,
            self._metadata(m.target, m.snapshot, m.doc_hashes),
            m.chunks,
            m.vectors_sha256,
        )
        _require(self._settings() == m.recipe, "INDEX_RECIPE_CHANGED")
        if not allow_extra:
            self.source.verify_snapshot(m.snapshot)
            return []
        current = {e.document_id: e for e in self._snapshot().entries}
        for item in m.snapshot.entries:
            _require(current.pop(item.document_id, None) == item, "SOURCE_STALE")
        return sorted(current)

    def _reuse_ready(
        self, plan: ConfirmedBuild, snap: CorpusSnapshot, recipe: IndexRecipe
    ) -> IndexManifest | None:
        for row in self.catalog.status()["versions"]:
            # 无法辨认的候选可能是损坏的 READY。先人工核查，避免静默再建一份。
            _require(row["state"] != "INCOMPLETE", "INDEX_CATALOG_INVALID")
            if not row["unreferenced"] or row["state"] != "READY":
                continue
            _, candidate = self.catalog.read(row["build_id"])
            if (
                candidate.base_generation == plan.generation
                and candidate.snapshot == snap
                and candidate.recipe == recipe
            ):
                return candidate
        return None

    def _check_base(
        self, active: ActiveIndex | None, plan: ConfirmedBuild | None, snap: CorpusSnapshot
    ) -> None:
        if plan is not None:
            plan.verify_inventory(snap)
        _require(self.catalog.active() == active, "INDEX_STALE_BASE")

    def build(self, *, force: bool = False, plan: ConfirmedBuild | None = None) -> Report:
        self.attempt = None
        with self.catalog.writer():
            active = self.catalog.active()
            generation = active.generation if active else None
            if plan is not None:
                _require(not force, "INDEX_BUSINESS_READ_ONLY")
                _require(plan.generation == generation, "INDEX_STALE_BASE")
            snap = self._snapshot()
            if plan is not None:
                self._check_base(active, plan, snap)
                _require(
                    plan.source == snap.fingerprint and plan.settings == self.chunker.fingerprint,
                    "INDEX_PLAN_MISMATCH",
                )
            recipe = self._settings()
            if active and not force:
                _, old = self.catalog.read(active.current.build_id, active.current)
                if old.snapshot == snap and old.recipe == recipe:
                    self._verify(old)
                    if plan is not None:
                        _require(old.chunks == plan.chunks, "INDEX_PLAN_MISMATCH")
                        self._check_base(active, plan, snap)
                    return _report("UNCHANGED", old)
            if plan is not None:
                candidate = self._reuse_ready(plan, snap, recipe)
                if candidate is not None:
                    _require(candidate.chunks == plan.chunks, "INDEX_PLAN_MISMATCH")
                    self._verify(candidate)
                    self._check_base(active, plan, snap)
                    return {**_report("READY", candidate), "reused": True}
            target = PhysicalIndex(
                scope=self.catalog.scope, build_id=uuid4().hex, nonce=uuid4().hex
            )
            if active:
                _require(target.build_id != active.current.build_id, "INDEX_COLLISION")
            self.catalog.begin(target)
            self.attempt = target
            try:
                hashes, count = self._prepare(target, snap)
                if plan is not None:
                    _require(count == plan.chunks, "INDEX_PLAN_MISMATCH")
                    plan.prepare_encoder(recipe)
                    self.source.verify_snapshot(snap)
                    self._check_base(active, plan, snap)
                key = self.store.create(target)
                sample = self._write(target, snap, hashes)
                checksum = self.store.verify(
                    target, key, self._metadata(target, snap, hashes), count, None, sample
                )
                _require(self._settings() == recipe, "INDEX_RECIPE_CHANGED")
                self.source.verify_snapshot(snap)
                self._check_base(active, plan, snap)
                manifest = IndexManifest(
                    target=target,
                    collection=target.collection,
                    collection_id=key,
                    base_generation=generation,
                    recipe=recipe,
                    snapshot=snap,
                    documents=len(hashes),
                    chunks=count,
                    doc_hashes=hashes,
                    vectors_sha256=checksum,
                )
                self.catalog.ready(manifest)
            except (Exception, KeyboardInterrupt):
                with suppress(Exception):
                    self.store.abandon(target)
                with suppress(Exception):
                    self.catalog.progress(target, "FAILED")
                raise
            return _report("READY", manifest)

    def publish(self, approval: ReleaseApproval, *, rollback: bool = False) -> Report:
        """复验两侧绑定。重复激活不滚动 previous，过期回滚不能反向切换。"""
        with self.catalog.writer():
            old = self.catalog.active()
            _require(old is None or old.schema_version == 2, "INDEX_MIGRATION_REQUIRED")
            generation = old.generation if old else None
            same = False
            if rollback:
                if not old or not old.previous:
                    raise RetrievalError("没有前一成功版本", code="INDEX_NO_PREVIOUS")
                _require(generation == approval.generation, "INDEX_STALE_BASE")
                _require(
                    old.previous.build_id == approval.build_id and approval.calibration_id is None,
                    "INDEX_PREVIOUS_MISMATCH",
                )
                ref, m = self.catalog.read(approval.build_id, old.previous)
                cid = old.previous_calibration_id
            else:
                cid = approval.calibration_id
                same = bool(old and old.current.build_id == approval.build_id)
                if same:
                    _require(
                        old is not None and cid == old.current_calibration_id,
                        "CALIBRATION_MISMATCH",
                    )
                else:
                    _require(generation == approval.generation, "INDEX_STALE_BASE")
                ref, m = self.catalog.read(approval.build_id, old.current if old and same else None)
                _require(same or m.base_generation == generation, "INDEX_STALE_BASE")
            if cid is None:
                raise RetrievalError("缺少校准包确认", code="CALIBRATION_MISMATCH")
            self._check_calibration(ref, cid, approval)
            extra = self._verify(m, allow_extra=rollback)
            if len(extra) != approval.excluded:
                raise ExcludedMismatch(len(extra))
            self._check_calibration(ref, cid, approval)
            current = self._snapshot()
            expected = {e.document_id: e for e in current.entries}
            for e in m.snapshot.entries:
                _require(expected.pop(e.document_id, None) == e, "SOURCE_STALE")
            _require(sorted(expected) == extra, "SOURCE_STALE")
            approval.verify_inventory(current)
            self.catalog._held()
            _require(self.catalog.active() == old, "INDEX_STALE_BASE")
            if same and old:
                pointer = old
                outcome = "ALREADY_ACTIVE"
            else:
                pointer = self.catalog.switch(old, ref, calibration_id=cid)
                outcome = "ROLLED_BACK" if rollback else "ACTIVE"
            return {
                **_report(outcome, m),
                "generation": pointer.generation,
                "current": pointer.current.build_id,
                "calibration_id": cid,
                "previous": pointer.previous.build_id if pointer.previous else None,
                "previous_calibration_id": pointer.previous_calibration_id,
                "min_score": approval.minimum,
                "excluded_documents": len(extra),
                "remote_verified": True,
                "schema_version": 2,
            }

    def _check_calibration(self, ref: IndexReference, cid: str, approval: ReleaseApproval) -> None:
        report = read_release(self.catalog, ref, cid)
        _require(report.agent().min_score == approval.minimum, "CALIBRATION_MISMATCH")
        _require(report.reranker_fingerprint == approval.reranker(), "INDEX_RECIPE_CHANGED")

    def activate(self, build_id: str) -> Report:
        with self.catalog.writer():
            old = self.catalog.active()
            ref, m = self.catalog.read(build_id)
            _require(m.base_generation == (old.generation if old else None), "INDEX_STALE_BASE")
            self._verify(m)
            self.catalog.switch(old, ref)
            return _report("ACTIVE", m)

    def rollback(self) -> Report:
        with self.catalog.writer():
            old = self.catalog.active()
            if old is None or old.previous is None:
                raise RetrievalError("没有前一成功版本", code="INDEX_NO_PREVIOUS")
            ref, m = self.catalog.read(old.previous.build_id, old.previous)
            extra = self._verify(m, allow_extra=True)
            self.catalog.switch(old, ref)
            return {**_report("ROLLED_BACK", m), "excluded_document_ids": extra}
