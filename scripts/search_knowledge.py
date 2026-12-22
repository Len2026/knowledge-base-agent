"""5B.6 隔离库本地诊断。无阈值时不开放业务检索。"""

import argparse
import json
import logging
import os
import re
from collections.abc import Sequence
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from time import perf_counter
from typing import Any, NoReturn

from knowledge_base_agent.config.settings import PROJECT_ROOT, load_settings
from knowledge_base_agent.core.exceptions import AppError, RetrievalError
from knowledge_base_agent.documents.repository import MongoDocumentRepository, create_mongo_client
from knowledge_base_agent.documents.storage import LocalStorage
from knowledge_base_agent.integrations.bge import BGEEmbedder, BGEReranker, BGERuntime
from knowledge_base_agent.integrations.milvus.store import MilvusIndexStore, connect
from knowledge_base_agent.retrieval.chunking import DocumentChunker
from knowledge_base_agent.retrieval.config import EMBEDDER, RERANKER
from knowledge_base_agent.retrieval.document_source import LocalDocumentSource
from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
from knowledge_base_agent.retrieval.index_service import current_recipe
from knowledge_base_agent.retrieval.models import SearchDiagnostic
from knowledge_base_agent.retrieval.runtime import SearchRuntime
from knowledge_base_agent.retrieval.search_service import SearchService
from knowledge_base_agent.retrieval.token_budget import digest
from scripts.index_documents import ACCEPT_MILVUS_DB, check_acceptance, index_scope


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(2, "Invalid search arguments. See --help.\n")


def _args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--profile", choices=["acceptance"], default="acceptance")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, choices=range(1, 6))
    parser.add_argument("--expect-build")
    args = parser.parse_args(argv)
    if args.expect_build is not None and not re.fullmatch("[0-9a-f]{32}", args.expect_build):
        parser.error("build")
    return args


def _summary(result: SearchDiagnostic) -> dict[str, Any]:
    dense = sorted(result.ranked, key=lambda c: (-c.dense_score, c.metadata.chunk_id))
    positions = {c.metadata.chunk_id: i for i, c in enumerate(dense, 1)}
    return {
        "build_id": result.build_id,
        "fingerprint": result.fingerprint,
        "recalled": result.recalled,
        "candidates": len(result.ranked),
        "dense_top": result.dense_ids,
        "rerank_top": result.reranked_ids,
        "timings_ms": dict(result.timings_ms),
        "ranking": [
            {
                "dense_rank": positions[c.metadata.chunk_id],
                "rerank_rank": i,
                "dense_score": c.dense_score,
                "rerank_score": c.rerank_score,
                "document_id": c.metadata.document_id,
                "chunk_id": c.metadata.chunk_id,
                "chunk_no": c.metadata.chunk_no,
                "start_char": c.metadata.start_char,
                "end_char": c.metadata.end_char,
                "start_line": c.metadata.start_line,
                "end_line": c.metadata.end_line,
            }
            for i, c in enumerate(result.ranked, 1)
        ],
    }


def _run(args: argparse.Namespace) -> dict[str, Any]:
    if not args.diagnose:
        raise RetrievalError("尚未校准", code="UNCALIBRATED")
    cfg = load_settings()
    check_acceptance(cfg)
    user = cfg.app.default_user_id
    storage = LocalStorage(cfg.app.data_dir, cfg.document.max_file_bytes, project_root=PROJECT_ROOT)
    scope = index_scope(cfg, storage)
    catalog = IndexCatalog(storage, scope)
    if not storage.resolve_path(f"{catalog.base}/active.json").is_file():
        raise RetrievalError("无活动索引", code="INDEX_NOT_READY")
    with ExitStack() as stack:
        cold = perf_counter()
        runtime = stack.enter_context(BGERuntime(cfg.retrieval, root=PROJECT_ROOT))
        chunker = DocumentChunker(runtime.budget)
        query = runtime.budget.check_query(args.query)
        recipe = current_recipe(runtime)
        embed = runtime.load(EMBEDDER)
        if (
            embed["weight_sha256"] != recipe.weight_sha256
            or embed["config_sha256"] != recipe.config_sha256
        ):
            raise RetrievalError("编码器发生变化", code="INDEX_RECIPE_CHANGED")
        rerank = digest([runtime.load(RERANKER), runtime.device, "sigmoid-v1"])
        cold_ms = round((perf_counter() - cold) * 1000, 3)
        mongo = stack.enter_context(create_mongo_client(cfg.mongo))
        repo = MongoDocumentRepository(mongo, cfg.mongo.database, user_id=user)
        source = LocalDocumentSource(repo, storage, user_id=user)
        client = connect(cfg.milvus, database=ACCEPT_MILVUS_DB)
        stack.callback(client.close)
        store = MilvusIndexStore(client, scope, cfg.milvus.collection)
        service = SearchService(
            source,
            chunker,
            BGEEmbedder(runtime),
            BGEReranker(runtime),
            store,
            catalog,
            settings=cfg.retrieval,
            recipe=recipe,
            reranker_fingerprint=rerank,
            expected_build=args.expect_build,
        )
        worker = stack.enter_context(SearchRuntime(service))
        result = worker.diagnose(query, args.top_k)
        return {**_summary(result), "device": runtime.device, "cold_ms": cold_ms}


def main(argv: Sequence[str] | None = None) -> int:
    args = _args(argv)
    started = perf_counter()
    report: dict[str, Any] = {
        "profile": args.profile,
        "milvus_database": ACCEPT_MILVUS_DB,
        "mode": "diagnose" if args.diagnose else "search",
        "threshold_applied": False,
        "outcome": "FAILED",
        "error_code": None,
    }
    previous = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        with (
            open(os.devnull, "w", encoding="utf-8") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            report.update(_run(args))
        report["outcome"] = "DIAGNOSTIC"
    except KeyboardInterrupt:
        report["error_code"] = "INTERRUPTED"
    except AppError as exc:
        report["error_code"] = (
            exc.code if re.fullmatch("[A-Z][A-Z0-9_]{1,63}", exc.code) else "SEARCH_FAILED"
        )
    except Exception:
        report["error_code"] = "SEARCH_FAILED"
    finally:
        logging.disable(previous)
    code = report["error_code"]
    report.update(ok=code is None, elapsed_ms=round((perf_counter() - started) * 1000, 3))
    print(json.dumps(report, ensure_ascii=True, allow_nan=False))
    if code == "INTERRUPTED":
        return 130
    if code in {
        "UNCALIBRATED",
        "INDEX_PROFILE_MISMATCH",
        "INDEX_NOT_READY",
        "INDEX_ACTIVE_CHANGED",
        "SOURCE_STALE",
        "INDEX_RECIPE_CHANGED",
    }:
        return 3
    return 1 if code else 0


if __name__ == "__main__":
    raise SystemExit(main())
