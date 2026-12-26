"""业务默认只读。显式确认计划可构建 READY 候选，业务激活与回滚仍关闭。"""

import argparse
import json
import logging
import os
import re
import sys
from collections.abc import Iterator, Sequence
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from pathlib import Path
from time import monotonic
from typing import Any, NoReturn

from knowledge_base_agent.bootstrap.knowledge_profile import (
    ACCEPT_DB,
    ACCEPT_DIR,
    ACCEPT_PREFIX,
    ACCEPT_USER,
    business_storage,
    index_database,
    index_scope,
)
from knowledge_base_agent.bootstrap.knowledge_profile import (
    ACCEPT_MILVUS_DB as ACCEPT_MILVUS_DB,
)
from knowledge_base_agent.config.settings import PROJECT_ROOT, Settings, load_settings
from knowledge_base_agent.core.exceptions import AppError, RetrievalError
from knowledge_base_agent.documents.models import DocumentRecord
from knowledge_base_agent.documents.repository import MongoDocumentRepository, create_mongo_client
from knowledge_base_agent.documents.storage import LocalStorage
from knowledge_base_agent.integrations.bge import BGEEmbedder, BGERuntime
from knowledge_base_agent.integrations.bge.runtime import TokenMismatch
from knowledge_base_agent.integrations.milvus.store import MilvusIndexStore, connect
from knowledge_base_agent.retrieval.chunking import DocumentChunker
from knowledge_base_agent.retrieval.config import EMBEDDER
from knowledge_base_agent.retrieval.document_source import LocalDocumentSource
from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
from knowledge_base_agent.retrieval.index_service import (
    ConfirmedBuild,
    IndexService,
    current_recipe,
)
from knowledge_base_agent.retrieval.models import CorpusSnapshot, IndexRecipe
from knowledge_base_agent.retrieval.token_budget import TokenBudget, digest

Report = dict[str, Any]


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(2, "Invalid index arguments. See --help.\n")


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--profile", choices=("business", "acceptance"))
    modes = parser.add_mutually_exclusive_group(required=True)
    for flag in ("plan", "build", "status", "rollback"):
        modes.add_argument("--" + flag, action="store_true")
    modes.add_argument("--activate", metavar="BUILD_ID")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--confirm-business", action="store_true", help="仅确认业务候选构建")
    parser.add_argument("--expect-plan", metavar="SHA256", help="只读计划的 plan_digest")
    parser.add_argument("--expect-documents", metavar="N", help="已复核的正整数文档数")
    raw = list(sys.argv[1:] if argv is None else argv)
    flags = [arg.partition("=")[0] for arg in raw if arg.startswith("--")]
    if len(flags) != len(set(flags)):
        parser.error("duplicate")
    args = parser.parse_args(raw)
    args.explicit_business = args.profile == "business"
    args.profile = args.profile or "business"
    if args.expect_plan is not None and not re.fullmatch("[0-9a-f]{64}", args.expect_plan):
        parser.error("plan")
    if args.expect_documents is not None:
        if not re.fullmatch("[1-9][0-9]{0,9}", args.expect_documents):
            parser.error("documents")
        args.expect_documents = int(args.expect_documents)
    if (args.confirm_business or args.expect_plan or args.expect_documents) and (
        not args.build or args.profile != "business"
    ):
        parser.error("business")
    if args.force_rebuild and not args.build:
        parser.error("force")
    if args.activate is not None and not re.fullmatch("[0-9a-f]{32}", args.activate):
        parser.error("build_id")
    return args


def check_acceptance(settings: Settings) -> None:
    """供隔离导入预检与索引入口共用，禁止目录通过软链接、junction 重定向。"""
    expected = LocalStorage(PROJECT_ROOT).resolve_path(ACCEPT_DIR)
    path = settings.app.data_dir
    if (
        settings.mongo.database != ACCEPT_DB
        or settings.app.default_user_id != ACCEPT_USER
        or settings.retrieval.collection_prefix != ACCEPT_PREFIX
        or path not in (Path(ACCEPT_DIR), expected)
        or (PROJECT_ROOT / path).resolve() != expected
    ):
        raise RetrievalError("验收配置未完全隔离", code="INDEX_PROFILE_MISMATCH")


def _authorize(args: argparse.Namespace) -> None:
    """只看命令行，缺少任一确认在读取配置之前拒绝。"""
    if args.profile == "acceptance" or args.plan or args.status:
        return
    if not (
        args.build
        and args.explicit_business
        and args.confirm_business
        and args.expect_plan
        and args.expect_documents
        and not args.force_rebuild
    ):
        raise RetrievalError("业务写入未获确认或未开放", code="INDEX_BUSINESS_READ_ONLY")


def _guard(settings: Settings, args: argparse.Namespace) -> LocalStorage:
    _authorize(args)
    if args.profile == "acceptance":
        check_acceptance(settings)
        return LocalStorage(
            settings.app.data_dir, settings.document.max_file_bytes, project_root=PROJECT_ROOT
        )
    if not re.fullmatch(r"[\w-]+", settings.mongo.database):
        raise RetrievalError("业务库名不安全", code="INDEX_PROFILE_MISMATCH")
    storage = business_storage(settings)
    # 在建连前检查索引和文档子树入口的 Windows reparse point。
    storage.resolve_path("documents")
    storage.resolve_path("retrieval/" + index_scope(settings, storage).user_key[:12])
    return storage


class _One:
    """按单文档复用 5B.2 校验，计划模式可统计多条无效记录。"""

    def __init__(self, repo: MongoDocumentRepository, key: str):
        self.repo = repo
        self.key = key

    def iter_completed(self) -> Iterator[DocumentRecord]:
        record = self.repo.get_by_id(self.key)
        if record is not None:
            yield record

    def get_by_id(self, document_id: str) -> DocumentRecord | None:
        return self.repo.get_by_id(document_id)


def _inventory(settings: Settings, client: Any) -> tuple[list[str], dict[str, int], int]:
    user = settings.app.default_user_id
    excluded = {"PENDING": 0, "PROCESSING": 0, "FAILED": 0}
    invalid = 0
    keys: list[str] = []
    collection = client[settings.mongo.database]["documents"]
    with collection.find(
        {"user_id": user}, {"_id": 1, "status": 1, "user_id": 1}, collation={"locale": "simple"}
    ) as cursor:
        for row in cursor:
            state = row.get("status")
            if row.get("user_id") != user:
                raise RetrievalError("用户不一致", code="SOURCE_USER_MISMATCH")
            if isinstance(state, str) and state in excluded:
                excluded[state] += 1
            elif state == "COMPLETED" and isinstance(row.get("_id"), str):
                keys.append(row["_id"])
            else:
                invalid += 1
    return sorted(keys), excluded, invalid


def _plan(
    settings: Settings,
    client: Any,
    repo: MongoDocumentRepository,
    storage: LocalStorage,
    source: LocalDocumentSource,
) -> Report:
    user = settings.app.default_user_id
    keys, excluded, invalid = _inventory(settings, client)
    entries = []
    count = 0
    worker = DocumentChunker(TokenBudget.from_local(settings.retrieval, project_root=PROJECT_ROOT))
    for key in keys:
        one = LocalDocumentSource(_One(repo, key), storage, user_id=user)
        try:
            entry = one.snapshot().entries[0]
            count += len(worker.split(one.read(entry)))
            entries.append(entry)
        except AppError as exc:
            if exc.code in {"SOURCE_UNAVAILABLE", "MONGO_CONNECTION_ERROR"}:
                raise
            invalid += 1
    report: Report = {
        "outcome": "PLAN",
        "eligible": len(entries),
        "documents": len(entries),
        "chunks": count,
        "excluded": excluded,
        "invalid": invalid,
        "vector_bytes": count * 4096,
        "settings": worker.fingerprint,
    }
    if invalid or not entries:
        report["error_code"] = "INDEX_SOURCE_INVALID" if invalid else "SOURCE_EMPTY"
        return report
    snap = CorpusSnapshot(user_key=source.user_key, entries=tuple(entries))
    source.verify_snapshot(snap)
    report["source"] = snap.fingerprint
    return report


def _business_plan(catalog: IndexCatalog, plan: Report, generation: str | None) -> Report:
    """只为全量有效的计划签发摘要。标识绑定原始作用域，输出只展示短摘要。"""
    current = catalog.active()
    if (current.generation if current else None) != generation:
        raise RetrievalError("计划期间活动版本变化", code="INDEX_STALE_BASE")
    if not plan.get("error_code"):
        if plan["invalid"] or any(plan["excluded"].values()) or plan["chunks"] <= 0:
            plan["error_code"] = "INDEX_PLAN_INCOMPLETE"
        else:
            plan["plan_digest"] = digest(
                ["business-plan-v1", catalog.scope.model_dump(), generation, plan]
            )
    return plan


def _verify_inventory(settings: Settings, client: Any, snapshot: CorpusSnapshot) -> None:
    keys, excluded, invalid = _inventory(settings, client)
    if invalid or any(excluded.values()) or keys != [e.document_id for e in snapshot.entries]:
        raise RetrievalError("业务导入记录发生变化", code="INDEX_PLAN_MISMATCH")


def _prepare_encoder(runtime: BGERuntime, recipe: IndexRecipe) -> None:
    info = runtime.load(EMBEDDER)
    if (
        info["weight_sha256"] != recipe.weight_sha256
        or info["config_sha256"] != recipe.config_sha256
        or info["tokenizer_fingerprint"] != recipe.tokenizer_fingerprint
    ):
        raise RetrievalError("加载的编码器与配方不符", code="INDEX_RECIPE_CHANGED")


def _run(settings: Settings, args: argparse.Namespace, report: Report) -> None:
    storage = _guard(settings, args)
    scope = index_scope(settings, storage)
    catalog = IndexCatalog(storage, scope)
    database = index_database(args.profile)
    report["milvus_database"] = database
    business = args.profile == "business"
    active = catalog.active()
    generation = active.generation if active else None
    if business:
        report.update(
            mongo_database=settings.mongo.database,
            prefix=scope.prefix,
            user_key=scope.user_key[:12],
            environment=scope.environment[:12],
            generation=generation,
            current=active.current.build_id if active else None,
            previous=active.previous.build_id if active and active.previous else None,
        )
    if args.status:
        report.update(catalog.status())
        if catalog.active() != active:
            raise RetrievalError("状态读取期间活动版本变化", code="INDEX_STALE_BASE")
        return
    user = settings.app.default_user_id
    with create_mongo_client(settings.mongo) as client:
        repo = MongoDocumentRepository(client, settings.mongo.database, user_id=user)
        source = LocalDocumentSource(repo, storage, user_id=user)
        if args.plan or business:
            preview = _plan(settings, client, repo, storage, source)
            if business:
                preview = _business_plan(catalog, preview, generation)
            if args.plan:
                report.update(preview)
                return
            if preview.get("error_code"):
                raise RetrievalError("业务计划不可构建", code=preview["error_code"])
            if (
                preview["documents"] != args.expect_documents
                or preview["plan_digest"] != args.expect_plan
            ):
                raise RetrievalError("请重新审核业务计划", code="INDEX_PLAN_MISMATCH")
            report.update(plan_digest=args.expect_plan, reused=False)
        with BGERuntime(settings.retrieval, root=PROJECT_ROOT) as runtime:
            worker = DocumentChunker(runtime.budget)
            plan = None
            if business:
                plan = ConfirmedBuild(
                    generation=generation,
                    source=preview["source"],
                    settings=preview["settings"],
                    chunks=preview["chunks"],
                    verify_inventory=partial(_verify_inventory, settings, client),
                    prepare_encoder=partial(_prepare_encoder, runtime),
                )
            remote = connect(settings.milvus, database=database)
            try:
                store = MilvusIndexStore(remote, scope, settings.milvus.collection)
                service = IndexService(
                    source,
                    worker,
                    BGEEmbedder(runtime),
                    store,
                    catalog,
                    partial(current_recipe, runtime),
                )
                try:
                    if business:
                        result = service.build(plan=plan)
                    elif args.build:
                        result = service.build(force=args.force_rebuild)
                    elif args.activate:
                        result = service.activate(args.activate)
                    else:
                        result = service.rollback()
                    report.update(result)
                finally:
                    if service.attempt:
                        report.update(
                            build_id=service.attempt.build_id, collection=service.attempt.collection
                        )
            finally:
                try:
                    remote.close()
                except Exception:
                    report["close_error"] = "MILVUS_CLOSE_FAILED"


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    report: Report = {
        "profile": args.profile,
        "milvus_database": None,
        "outcome": "FAILED",
        "build_id": args.activate,
        "collection": None,
        "documents": None,
        "chunks": None,
        "error_code": None,
    }
    before = logging.root.manager.disable
    start = monotonic()
    try:
        logging.disable(logging.CRITICAL)
        with (
            open(os.devnull, "w", encoding="utf-8") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            _authorize(args)
            _run(load_settings(), args, report)
    except KeyboardInterrupt:
        report["error_code"] = "INTERRUPTED"
    except TokenMismatch as exc:
        report.update(error_code=exc.code, token_mismatch_stage=exc.stage)
    except AppError as exc:
        report["error_code"] = exc.code
    except OSError:
        report["error_code"] = "INDEX_IO_FAILED"
    except Exception:
        report["error_code"] = "INDEX_OPERATION_FAILED"
    finally:
        logging.disable(before)
    code = report["error_code"]
    report.update(ok=not code, elapsed_ms=round((monotonic() - start) * 1000, 2))
    print(json.dumps(report, ensure_ascii=True, allow_nan=False))
    if code == "INTERRUPTED":
        return 130
    if code in {"INDEX_PUBLISH_UNKNOWN", "INDEX_INSERT_UNKNOWN"}:
        return 4
    if code in {
        "INDEX_LOCKED",
        "INDEX_LOCK_LOST",
        "INDEX_STALE_BASE",
        "SOURCE_STALE",
        "INDEX_NOT_READY",
        "INDEX_NO_PREVIOUS",
        "SOURCE_EMPTY",
        "INDEX_BUSINESS_READ_ONLY",
        "INDEX_PROFILE_MISMATCH",
        "INDEX_PLAN_INCOMPLETE",
        "INDEX_PLAN_MISMATCH",
        "INDEX_SOURCE_INVALID",
        "INDEX_SCOPE_MISMATCH",
        "INDEX_RECIPE_CHANGED",
        "STORAGE_PATH_ERROR",
    }:
        return 3
    return 1 if code or report.get("close_error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
