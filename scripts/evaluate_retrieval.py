"""青禾检索评测。只允许 eval 配置，固定题不参与阈值搜索。"""

import argparse
import asyncio
import json
import logging
import os
import re
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, NoReturn
from urllib.parse import urlsplit
from uuid import uuid4

from knowledge_base_agent.config.settings import PROJECT_ROOT, Settings, load_settings
from knowledge_base_agent.core.exceptions import AppError, RetrievalError
from knowledge_base_agent.documents.import_service import DocumentImportService
from knowledge_base_agent.documents.models import DocumentStatus, ImportOutcome
from knowledge_base_agent.documents.parsers.text_parser import TextParser
from knowledge_base_agent.documents.repository import MongoDocumentRepository, create_mongo_client
from knowledge_base_agent.documents.storage import LocalStorage
from knowledge_base_agent.integrations.bge import BGEEmbedder, BGEReranker, BGERuntime
from knowledge_base_agent.integrations.milvus.store import MilvusIndexStore, connect
from knowledge_base_agent.retrieval import evaluation as ev
from knowledge_base_agent.retrieval import ranking
from knowledge_base_agent.retrieval.calibration import calibrate, persist, read_report, validated
from knowledge_base_agent.retrieval.chunking import DocumentChunker
from knowledge_base_agent.retrieval.config import EMBEDDER, RERANKER
from knowledge_base_agent.retrieval.document_source import LocalDocumentSource
from knowledge_base_agent.retrieval.evaluation import Gold, Report, check, sha
from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
from knowledge_base_agent.retrieval.index_service import IndexService, current_recipe
from knowledge_base_agent.retrieval.models import (
    ActiveIndex,
    ChunkMetadata,
    IndexManifest,
    IndexScope,
    PhysicalIndex,
    SearchDiagnostic,
)
from knowledge_base_agent.retrieval.search_service import SearchService
from knowledge_base_agent.retrieval.token_budget import digest

DB = "knowledge_base_agent_stage5b_eval"
MILVUS = "kba_stage5b_eval"
DIR = "data/stage5b_eval"
USER = "stage5b_eval_user"
PREFIX = "kba_5b_eval"
OTHER = "stage5b_eval_sentinel"
CANARY = "隔离标记.txt"
MARK = "青禾隔离验证，仅属于另一用户。编号 QH-SENTINEL-8037。\n"
HOST = "192.168.10.150"


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(2, "Invalid evaluation arguments. See --help.\n")


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    p = _Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("--profile", required=True, choices=["eval"])
    modes = p.add_mutually_exclusive_group(required=True)
    for name in ("check", "prepare", "calibrate", "retrieval", "agent", "benchmark"):
        modes.add_argument("--" + name, dest="mode", action="store_const", const=name)
    p.add_argument("--provider", choices=["deepseek", "qwen"])
    p.add_argument("--allow-remote-context", action="store_true")
    args = p.parse_args(argv)
    if args.mode != "agent" and (args.allow_remote_context or args.provider):
        p.error("agent flags")
    if args.mode == "agent" and not args.provider:
        p.error("provider")
    return args


def guard(cfg: Settings, root: Path) -> LocalStorage:
    """先验证配置和目录的每一层。拒绝把业务环境默默切换成评测配置。"""
    path = LocalStorage(root).resolve_path(DIR)
    code = "EVAL_PROFILE_MISMATCH"
    check(
        cfg.mongo.database == DB
        and cfg.app.default_user_id == USER
        and cfg.retrieval.collection_prefix == PREFIX
        and cfg.app.data_dir in (Path(DIR), path)
        and (root / cfg.app.data_dir).resolve() == path
        and (not path.exists() or path.is_dir())
        and cfg.retrieval.recall_k == 20
        and cfg.retrieval.top_k == 5,
        code,
    )
    mongo = urlsplit(cfg.mongo.uri.get_secret_value())
    milvus = urlsplit(cfg.milvus.uri)
    check(
        mongo.scheme == "mongodb"
        and mongo.hostname == HOST
        and mongo.port == 27017
        and mongo.path in ("", "/", f"/{DB}")
        and not mongo.query
        and not mongo.fragment
        and milvus.scheme in ("http", "https")
        and milvus.hostname == HOST
        and milvus.port == 19530
        and not milvus.username
        and not milvus.password
        and not milvus.query
        and not milvus.fragment
        and milvus.path in ("", "/"),
        code,
    )
    return LocalStorage(path, cfg.document.max_file_bytes)


def _catalog(cfg: Settings, storage: LocalStorage) -> IndexCatalog:
    environment = digest(
        [HOST, 27017, DB, os.path.normcase(str(storage.root)), cfg.milvus.uri.rstrip("/"), MILVUS]
    )
    return IndexCatalog(
        storage, IndexScope(user_key=sha(USER), prefix=PREFIX, environment=environment)
    )


def _inventory(mongo: Any, texts: dict[str, str], *, partial_ok: bool) -> None:
    database = mongo.get_database(DB)
    check(set(database.list_collection_names()) <= {"documents"}, "EVAL_MONGO_NOT_ISOLATED")
    expected = {(USER, ev.NAMES[k]): sha(text) for k, text in texts.items()}
    expected[OTHER, CANARY] = sha(MARK)
    with database.get_collection("documents").find(
        {}, projection={"user_id": 1, "file_name": 1, "file_sha256": 1, "status": 1}, limit=8
    ) as cursor:
        for row in cursor:
            key = (row.get("user_id"), row.get("file_name"))
            check(
                key in expected
                and expected.pop(key) == row.get("file_sha256")
                and row.get("status") == DocumentStatus.COMPLETED.value,
                "EVAL_EXTRA_OR_INVALID_RECORD",
            )
    check(partial_ok or not expected, "EVAL_INCOMPLETE")


def _remote(cfg: Settings, stack: ExitStack, catalog: IndexCatalog, prepare: bool) -> Any:
    if prepare:
        admin = connect(cfg.milvus, database="default")
        try:
            if MILVUS not in admin.list_databases(timeout=10):
                admin.create_database(db_name=MILVUS, timeout=20)
                check(MILVUS in admin.list_databases(timeout=10), "EVAL_DATABASE_UNCERTAIN")
        finally:
            admin.close()
    client = connect(cfg.milvus, database=MILVUS)
    stack.callback(client.close)
    status = catalog.status()
    check(not status["locked"], "INDEX_LOCKED")
    known = {
        catalog.read(v["build_id"])[1].collection
        for v in status["versions"]
        if v["state"] == "READY"
    }
    check(set(client.list_collections(timeout=10)) == known, "EVAL_UNKNOWN_COLLECTION")
    return client


def _import(mongo: Any, storage: LocalStorage, texts: dict[str, str]) -> None:
    # Git checkout 在 Windows 上可能把 LF 改成 CRLF。仅导入摘要已确认的 LF 副本。
    with TemporaryDirectory(prefix="kba-eval-") as folder:
        for user, files in (
            (USER, {ev.NAMES[k]: v for k, v in texts.items()}),
            (OTHER, {CANARY: MARK}),
        ):
            repo = MongoDocumentRepository(mongo, DB, user_id=user)
            service = DocumentImportService(
                user_id=user, repository=repo, storage=storage, text_parser=TextParser()
            )
            for name, text in files.items():
                path = Path(folder) / name
                path.write_bytes(text.encode("utf-8"))
                result = service.import_file(path)
                check(
                    result.outcome in {ImportOutcome.IMPORTED, ImportOutcome.SKIPPED_DUPLICATE}
                    and result.status == DocumentStatus.COMPLETED,
                    "EVAL_IMPORT_FAILED",
                )


def _map(
    catalog: IndexCatalog, m: IndexManifest, source: LocalDocumentSource, texts: dict[str, str]
) -> dict[str, tuple[ChunkMetadata, ...]]:
    check(
        m.documents == 6 and m.chunks >= 30 and m.snapshot.user_key == sha(USER), "EVAL_INDEX_SIZE"
    )
    source.verify_snapshot(m.snapshot)
    docs: dict[str, tuple[ChunkMetadata, ...]] = {}
    names = {name: k for k, name in ev.NAMES.items()}
    for i, entry in enumerate(m.snapshot.entries):
        doc = source.read(entry)
        key = names.get(doc.file_name)
        if (
            key is None
            or key in docs
            or doc.text != texts[key]
            or entry.user_key != sha(USER)
            or entry.content_sha256 != sha(texts[key])
            or entry.file_sha256 != sha(texts[key])
        ):
            raise RetrievalError("语料与版本不匹配", code="EVAL_SOURCE_CHANGED")
        indexed = catalog.read_doc(m, i)
        check(
            indexed.entry == entry
            and all(
                meta.chunk_sha256 == sha(doc.text[meta.start_char : meta.end_char])
                for meta in indexed.chunks
            ),
            "EVAL_METADATA_INVALID",
        )
        docs[key] = indexed.chunks
    check(
        set(docs) == set(ev.NAMES)
        and len({h.chunk_id for parts in docs.values() for h in parts}) == m.chunks,
        "EVAL_INDEX_INVALID",
    )
    return docs


def _identity(
    service: SearchService, m: IndexManifest, runtime: BGERuntime, rerank: Report
) -> Report:
    return dict(
        schema=1,
        build_id=m.target.build_id,
        fingerprint=service._fingerprint(m),
        scope=m.target.scope.model_dump(mode="json"),
        snapshot=m.snapshot.fingerprint,
        corpus=ev.CORPUS,
        dev=ev.DEV,
        recipe=m.recipe.model_dump(mode="json"),
        device=runtime.device,
        reranker=rerank,
        recall_k=20,
        top_k=5,
        policy=ranking.POLICY,
        embed_batch=service.settings.embed_batch,
        rerank_batch=service.settings.rerank_batch,
        body_limit=ranking.BODY_LIMIT,
        wire_limit=ranking.WIRE_LIMIT,
        per_document=ranking.PER_DOCUMENT,
    )


def _safe(exc: Exception) -> str:
    if isinstance(exc, AppError) and re.fullmatch("[A-Z][A-Z0-9_]{1,63}", exc.code):
        return exc.code
    return "EVAL_FAILED"


def collect(
    service: SearchService,
    gold: Sequence[Gold],
    meta: dict[str, ChunkMetadata],
    identity: Report,
    minimum: float | None,
) -> tuple[dict[str, SearchDiagnostic], dict[str, str]]:
    runs: dict[str, SearchDiagnostic] = {}
    failures: dict[str, str] = {}
    for g in gold:
        q = g.question
        try:
            check(q.split == ("dev" if minimum is None else "fixed"), "EVAL_SPLIT_INVALID")
            d = service.diagnose(q.query, 5)
            check(
                d.build_id == identity["build_id"] and d.fingerprint == identity["fingerprint"],
                "EVAL_DRIFT",
            )
            ev.verify_ranks(d, meta)
            if minimum is not None:
                formal = service.search(q.query, 5)
                check(
                    formal.build_id == d.build_id
                    and formal.user_key == sha(USER)
                    and formal.hits == ranking.select(d.ranked, 5, minimum=minimum),
                    "EVAL_REPLAY_MISMATCH",
                )
            runs[q.id] = d
        except Exception as exc:
            failures[q.id] = _safe(exc)
    return runs, failures


def _file(catalog: IndexCatalog, name: str) -> Path:
    return catalog.storage.resolve_path(f"{catalog.base}/reports/{name}.json")


def _stable(service: SearchService, m: IndexManifest) -> None:
    check(service._pin() == m, "EVAL_DRIFT")
    service.source.verify_snapshot(m.snapshot)


def _score(
    service: SearchService,
    m: IndexManifest,
    identity: Report,
    gold: list[Gold],
    meta: dict[str, ChunkMetadata],
    dev: bool,
    summary: Report,
) -> None:
    catalog = service.catalog
    key = digest(identity)
    calibration = _file(catalog, "dev-" + key)
    if dev and calibration.exists():
        saved = read_report(calibration)
        locked = validated(saved, identity, saved.get("min_score"))
        summary.update(
            outcome="FROZEN",
            min_score=locked.min_score,
            positive=saved["positive"],
            negative=saved["negative"],
            report=calibration.name,
        )
        return
    minimum = None
    if not dev:
        service.calibration = validated(
            read_report(calibration), identity, service.settings.min_score
        )
        minimum = service.calibration.min_score
    runs, errors = collect(service, gold, meta, identity, minimum)
    _stable(service, m)
    if dev:
        rows = {k: ev.details(d, None) for k, d in runs.items()}
        try:
            check(not errors, "EVAL_DEV_ERROR")
            record = calibrate(gold, runs, identity)
        except RetrievalError:
            failure = _file(catalog, "dev-failed-" + uuid4().hex)
            persist(failure, dict(identity=identity, rows=rows, errors=errors))
            summary.update(report=failure.name, errors=errors)
            raise
        record.update(
            rows=rows, ready_ms=summary["ready_ms"], documents=m.documents, chunks=m.chunks
        )
        persist(calibration, record)
        summary.update(
            outcome="CALIBRATED",
            min_score=record["min_score"],
            positive=record["positive"],
            negative=record["negative"],
            report=calibration.name,
        )
        return
    assert minimum is not None
    result = ev.metrics(gold, runs, minimum, errors)
    path = _file(catalog, "fixed-" + uuid4().hex)
    persist(
        path,
        dict(
            identity=identity,
            fixed=ev.FIXED,
            min_score=minimum,
            calibration=calibration.name,
            ready_ms=summary["ready_ms"],
            documents=m.documents,
            chunks=m.chunks,
            **result,
        ),
    )
    summary.update(
        {k: v for k, v in result.items() if k != "rows"},
        report=path.name,
        outcome="RETRIEVAL",
        min_score=minimum,
    )
    check(result["passed"], "EVAL_GATE_FAILED")


def _benchmark(service: SearchService, q: str) -> Report:
    """固定开发问题预热后测三次，不查询固定题。"""
    import math
    import sys

    service.search(q, 5)
    times = []
    for _ in range(3):
        sample = service.diagnose(q, 5)
        times.append(dict(sample.timings_ms))

    def percentile(p: float) -> Report:
        return {k: sorted(row[k] for row in times)[math.ceil(p * len(times)) - 1] for k in times[0]}

    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("faults", wintypes.DWORD),
                ("peak", ctypes.c_size_t),
                ("rest", ctypes.c_size_t * 7),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.c_void_p(-1)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        peak = int(counters.peak) if ok else None
    else:
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (
            1 if sys.platform == "darwin" else 1024
        )
    torch = sys.modules.get("torch")
    gpu = int(torch.cuda.max_memory_allocated()) if torch and torch.cuda.is_initialized() else None
    return dict(
        outcome="BENCHMARK",
        rounds=3,
        query_id="D01",
        p50_ms=percentile(0.5),
        p95_ms=percentile(0.95),
        peak_rss_bytes=peak,
        peak_cuda_allocated_bytes=gpu,
    )


def citation_ids(
    sources: list[dict[str, str]],
    meta: dict[str, ChunkMetadata],
    build: str | None,
    by_digest: dict[str, tuple[str, str]],
) -> list[str]:
    """5B 和 HTTP 验收共用同一原文坐标校验。"""
    ids = []
    for s in sources:
        h = meta[s["chunk_id"]]
        name, body = by_digest[h.content_sha256]
        check(
            s["build_id"] == build
            and s["document_id"] == h.document_id
            and s["file_name"] == name
            and s["excerpt"] == body[h.start_char : h.end_char][:240]
            and s["content_sha256"] == h.content_sha256
            and all(
                s[k] == str(getattr(h, k))
                for k in (
                    "attempt_count",
                    "start_char",
                    "end_char",
                    "start_line",
                    "end_line",
                )
            ),
            "EVAL_CITATION",
        )
        ids.append(h.chunk_id)
    return ids


async def _agent(
    cfg: Settings,
    service: SearchService,
    gold: list[Gold],
    meta: dict[str, ChunkMetadata],
    args: argparse.Namespace,
) -> Report:
    from knowledge_base_agent.agent.prompts import INSUFFICIENT
    from knowledge_base_agent.agent.protocol import AgentContext
    from knowledge_base_agent.bootstrap.retrieval_agent import retrieval_agent

    provider = args.provider
    chosen = [
        g for g in gold if provider == "deepseek" or g.question.id in {"Q01", "Q08", "Q13", "Q20"}
    ]
    cfg = cfg.model_copy(
        update={
            "llm": cfg.llm.model_copy(
                update={"provider": provider, "temperature": 0.0, "max_retries": 0}
            )
        }
    )
    check(
        (cfg.deepseek.model if provider == "deepseek" else cfg.qwen.model)
        == ("deepseek-flash" if provider == "deepseek" else "qwen4-max"),
        "EVAL_PROVIDER",
    )
    rows: Report = {}
    review: Report = {}
    texts = ev.corpus(PROJECT_ROOT)
    by_digest = {sha(body): (ev.NAMES[k], body) for k, body in texts.items()}
    positives = negatives = closed = 0
    async with retrieval_agent(
        cfg, service, allow_remote_context=args.allow_remote_context, require_search=True
    ) as agent:
        for g in chosen:
            q = g.question
            started = perf_counter()
            try:
                result = await agent.run(
                    AgentContext(
                        session_id=uuid4().hex, request_id=uuid4().hex, query=q.query, user_id=USER
                    )
                )
                ids = citation_ids(result.sources, meta, service.expected_build, by_digest)
                closed += 1

                def compact(text: str) -> str:
                    return "".join(text.lower().split())

                answer = compact(result.answer)
                if q.answerable:
                    match = (
                        ev.coverage(g.groups, ids) == len(g.groups)
                        and all(compact(v) in answer for v in q.expected_facts)
                        and not any(compact(v) in answer for v in q.forbidden_facts)
                    )
                    positives += match
                else:
                    match = not ids and result.answer == INSUFFICIENT
                    negatives += match
                rows[q.id] = {"auto_match": match, "chunk_ids": ids}
                review[q.id] = {"answer": result.answer, "sources": result.sources}
            except Exception as exc:
                rows[q.id] = {"error_code": _safe(exc)}
            rows[q.id]["elapsed_ms"] = round((perf_counter() - started) * 1000, 3)
    gate = closed == len(chosen) and positives >= (14 if provider == "deepseek" else 3)
    gate = gate and negatives == (4 if provider == "deepseek" else 1)
    return dict(
        provider=provider,
        closed=closed,
        positive=positives,
        negative=negatives,
        auto_passed=gate,
        manual_review_required=True,
        rows=rows,
        review=review,
    )


class _LoadedStore(MilvusIndexStore):
    """6.7 只读验收不调用 load_collection，未加载时由操作人检查 5B 环境。"""

    def ensure_loaded(self, target: PhysicalIndex, collection_id: int) -> None:
        from pymilvus.client.types import LoadState

        self._identify(target, collection_id)
        self._ready_index(target.collection)
        state = self.client.get_load_state(collection_name=target.collection, timeout=10)
        check(state["state"] == LoadState.Loaded, "EVAL_COLLECTION_NOT_LOADED")


@dataclass(frozen=True)
class Evaluation:
    service: SearchService
    manifest: IndexManifest
    pointer: ActiveIndex
    identity: Report
    gold: list[Gold]
    meta: dict[str, ChunkMetadata]


def _assemble(
    cfg: Settings,
    storage: LocalStorage,
    catalog: IndexCatalog,
    texts: dict[str, str],
    cases: list[ev.Question],
    summary: Report,
    stack: ExitStack,
    *,
    prepare: bool = False,
    read_only: bool = False,
) -> Evaluation | None:
    check(not (prepare and read_only), "EVAL_PROFILE_MISMATCH")
    mongo = stack.enter_context(create_mongo_client(cfg.mongo))
    _inventory(mongo, texts, partial_ok=prepare)
    pointer = catalog.active()
    check(prepare or pointer is not None, "INDEX_NOT_READY")
    remote = _remote(cfg, stack, catalog, prepare)
    store_type = _LoadedStore if read_only else MilvusIndexStore
    store = store_type(remote, catalog.scope, cfg.milvus.collection)
    cold = perf_counter()
    runtime = stack.enter_context(BGERuntime(cfg.retrieval, root=PROJECT_ROOT))
    worker = DocumentChunker(runtime.budget)
    for q in cases:
        runtime.budget.check_query(q.query)
    embed = runtime.load(EMBEDDER)
    encoder = BGEEmbedder(runtime)
    repo = MongoDocumentRepository(mongo, DB, user_id=USER)
    source = LocalDocumentSource(repo, storage, user_id=USER)
    index = IndexService(source, worker, encoder, store, catalog, partial(current_recipe, runtime))
    if prepare:
        _import(mongo, storage, texts)
        _inventory(mongo, texts, partial_ok=False)
        built = index.build()
        _, manifest = catalog.read(built["build_id"])
    else:
        assert pointer is not None
        _, manifest = catalog.read(pointer.current.build_id, pointer.current)
        index._verify(manifest)
    check(
        embed["weight_sha256"] == manifest.recipe.weight_sha256
        and embed["config_sha256"] == manifest.recipe.config_sha256,
        "INDEX_RECIPE_CHANGED",
    )
    docs = _map(catalog, manifest, source, texts)
    meta = {m.chunk_id: m for parts in docs.values() for m in parts}
    gold = [ev.resolve(q, docs) for q in cases]
    summary.update(
        build_id=manifest.target.build_id,
        documents=len(docs),
        chunks=len(meta),
        device=runtime.device,
        source=manifest.snapshot.fingerprint,
    )
    if prepare:
        if built["outcome"] == "READY":
            index.activate(manifest.target.build_id)
        active = catalog.active()
        check(
            active is not None and active.current.build_id == manifest.target.build_id,
            "INDEX_ACTIVE_CHANGED",
        )
        summary.update(
            outcome="PREPARED",
            build=built["outcome"],
            dev=8,
            fixed=20,
            collection=manifest.collection,
            sentinel_excluded=True,
        )
        return None
    rerank = runtime.load(RERANKER)
    service = SearchService(
        source,
        worker,
        encoder,
        BGEReranker(runtime),
        store,
        catalog,
        settings=cfg.retrieval,
        recipe=manifest.recipe,
        reranker_fingerprint=digest([rerank, runtime.device, "sigmoid-v1"]),
        expected_build=manifest.target.build_id,
    )
    identity = _identity(service, manifest, runtime, rerank)
    summary.update(
        fingerprint=identity["fingerprint"], ready_ms=round((perf_counter() - cold) * 1000, 3)
    )
    assert pointer is not None
    return Evaluation(service, manifest, pointer, identity, gold, meta)


@contextmanager
def open_readonly(cfg: Settings, *, check_only: bool) -> Iterator[Evaluation]:
    """只读打开 5B 的固定评测环境。预检可报告匹配阈值，执行必须显式给定。"""
    from pydantic import SecretStr

    storage = guard(cfg, PROJECT_ROOT)
    catalog = _catalog(cfg, storage)
    texts = ev.corpus(PROJECT_ROOT)
    ev.questions(PROJECT_ROOT, "dev", texts)
    cases = list(ev.questions(PROJECT_ROOT, "fixed", texts))
    uri = cfg.mongo.uri.get_secret_value()
    check("?" not in uri and "#" not in uri, "EVAL_PROFILE_MISMATCH")
    if not urlsplit(uri).path:
        uri += "/"
    mongo = cfg.mongo.model_copy(update={"uri": SecretStr(uri + "?directConnection=true")})
    with ExitStack() as stack:
        bundle = _assemble(
            cfg.model_copy(update={"mongo": mongo}),
            storage,
            catalog,
            texts,
            cases,
            {},
            stack,
            read_only=True,
        )
        assert bundle is not None
        record = read_report(_file(catalog, "dev-" + digest(bundle.identity)))
        minimum = cfg.retrieval.min_score
        if minimum is None and check_only:
            minimum = record.get("min_score")
        calibration = validated(record, bundle.identity, minimum)
        bundle.service.calibration = calibration
        if cfg.retrieval.min_score is None:
            bundle.service.settings = cfg.retrieval.model_copy(
                update={"min_score": calibration.min_score}
            )
        _stable(bundle.service, bundle.manifest)
        yield bundle
        check(catalog.active() == bundle.pointer, "EVAL_DRIFT")


def _execute(args: argparse.Namespace, summary: Report) -> None:
    mode = args.mode
    if mode == "agent":
        check(args.allow_remote_context is True, "REMOTE_CONTEXT_DENIED")
    cfg = load_settings()
    storage = guard(cfg, PROJECT_ROOT)
    catalog = _catalog(cfg, storage)
    texts = ev.corpus(PROJECT_ROOT)
    # 校准链路不打开固定集，prepare 仅校验锚点和切片覆盖。
    cases: list[ev.Question] = []
    if mode in {"retrieval", "agent"}:
        # 只校验开发集的版本，不将其加入正式题目或参与计分。
        ev.questions(PROJECT_ROOT, "dev", texts)
    if mode in {"check", "prepare", "calibrate", "benchmark"}:
        cases.extend(ev.questions(PROJECT_ROOT, "dev", texts))
    if mode in {"check", "prepare", "retrieval", "agent"}:
        cases.extend(ev.questions(PROJECT_ROOT, "fixed", texts))
    check(len({q.query for q in cases}) == len(cases))
    summary.update(questions=len(cases), corpus=ev.CORPUS)
    if mode in {"prepare", "check", "retrieval", "agent"}:
        summary.update(fixed_sha256=ev.FIXED)
    if mode == "check":
        summary.update(outcome="CHECKED", documents=len(texts), dev=8, fixed=20)
        return
    prepare = mode == "prepare"
    if not prepare and mode != "calibrate":
        check(cfg.retrieval.min_score is not None, "UNCALIBRATED")
    if mode == "calibrate":
        check(cfg.retrieval.min_score is None, "EVAL_CLEAR_THRESHOLD")
    with ExitStack() as stack:
        bundle = _assemble(cfg, storage, catalog, texts, cases, summary, stack, prepare=prepare)
        if bundle is None:
            return
        service, manifest, pointer = bundle.service, bundle.manifest, bundle.pointer
        identity, gold, meta = bundle.identity, bundle.gold, bundle.meta
        if mode in {"retrieval", "calibrate"}:
            _score(service, manifest, identity, gold, meta, mode == "calibrate", summary)
        else:
            record = read_report(_file(catalog, "dev-" + digest(identity)))
            service.calibration = validated(record, identity, cfg.retrieval.min_score)
            if mode == "benchmark":
                result = _benchmark(service, cases[0].query)
            else:
                result = asyncio.run(_agent(cfg, service, gold, meta, args))
                summary["review"] = result.pop("review")
            _stable(service, manifest)
            path = _file(catalog, mode + "-" + uuid4().hex)
            persist(
                path,
                dict(
                    identity=identity,
                    min_score=cfg.retrieval.min_score,
                    ready_ms=summary["ready_ms"],
                    documents=manifest.documents,
                    chunks=manifest.chunks,
                    fixed=ev.FIXED if mode == "agent" else None,
                    **result,
                ),
            )
            summary.update(result, report=path.name)
            if mode == "agent":
                summary.update(outcome="REVIEW_REQUIRED")
                check(result["auto_passed"], "EVAL_AGENT_GATE_FAILED")
        check(catalog.active() == pointer, "EVAL_DRIFT")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse(argv)
    start = perf_counter()
    summary: Report = dict(
        profile="eval", mode=args.mode, milvus_database=MILVUS, outcome="FAILED", error_code=None
    )
    previous = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        with (
            open(os.devnull, "w", encoding="utf-8") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            _execute(args, summary)
    except KeyboardInterrupt:
        summary["error_code"] = "INTERRUPTED"
    except Exception as exc:
        summary["error_code"] = _safe(exc)
    finally:
        logging.disable(previous)
    code = summary["error_code"]
    summary.update(ok=code is None, elapsed_ms=round((perf_counter() - start) * 1000, 3))
    print(json.dumps(summary, ensure_ascii=True, allow_nan=False))
    if code == "INTERRUPTED":
        return 130
    if code in {
        "UNCALIBRATED",
        "CALIBRATION_MISMATCH",
        "REMOTE_CONTEXT_DENIED",
        "EVAL_PROFILE_MISMATCH",
        "EVAL_REPORT_MISSING",
    }:
        return 3
    return 1 if code else 0


if __name__ == "__main__":
    raise SystemExit(main())
