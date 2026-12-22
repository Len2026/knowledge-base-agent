"""5B.5 业务配置只开放 --plan。隔离验收必须显式指定 --profile acceptance。"""

import argparse
import hashlib
import json
import logging
import os
import re
from collections.abc import Iterator, Sequence
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from pathlib import Path
from time import monotonic
from typing import Any, NoReturn

from knowledge_base_agent.config.settings import PROJECT_ROOT, Settings, load_settings
from knowledge_base_agent.core.exceptions import AppError, RetrievalError
from knowledge_base_agent.documents.models import DocumentRecord
from knowledge_base_agent.documents.repository import MongoDocumentRepository, create_mongo_client
from knowledge_base_agent.documents.storage import LocalStorage
from knowledge_base_agent.integrations.bge import BGEEmbedder, BGERuntime
from knowledge_base_agent.integrations.milvus.store import MilvusIndexStore, connect
from knowledge_base_agent.retrieval.chunking import DocumentChunker
from knowledge_base_agent.retrieval.document_source import LocalDocumentSource
from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
from knowledge_base_agent.retrieval.index_service import IndexService, current_recipe
from knowledge_base_agent.retrieval.models import CorpusSnapshot, IndexScope
from knowledge_base_agent.retrieval.token_budget import TokenBudget, digest

ACCEPT_DB = "knowledge_base_agent_stage5b_accept"
ACCEPT_MILVUS_DB = "kba_stage5b_accept"
ACCEPT_DIR = "data/stage5b_accept"
ACCEPT_PREFIX = "kba_5b_accept"
ACCEPT_USER = "stage5b_accept_user"
Report = dict[str, Any]


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(2, "Invalid index arguments. See --help.\n")


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--profile", choices=("business", "acceptance"), default="business")
    modes = parser.add_mutually_exclusive_group(required=True)
    for flag in ("plan", "build", "status", "rollback"):
        modes.add_argument("--" + flag, action="store_true")
    modes.add_argument("--activate", metavar="BUILD_ID")
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(argv)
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


def _guard(settings: Settings, args: argparse.Namespace) -> None:
    if args.profile == "acceptance":
        check_acceptance(settings)
        return
    if not args.plan:
        raise RetrievalError("业务环境仅开放只读计划", code="INDEX_BUSINESS_READ_ONLY")
    if (
        settings.mongo.database == ACCEPT_DB
        or settings.app.default_user_id == ACCEPT_USER
        or settings.retrieval.collection_prefix == ACCEPT_PREFIX
        or (PROJECT_ROOT / settings.app.data_dir).resolve() == (PROJECT_ROOT / ACCEPT_DIR).resolve()
    ):
        raise RetrievalError("业务计划混入验收配置", code="INDEX_PROFILE_MISMATCH")


def index_scope(settings: Settings, storage: LocalStorage) -> IndexScope:
    user = settings.app.default_user_id
    # 不将 URI 或密钥写入清单。Mongo 只取集群地址，排除认证信息及连接参数。
    cluster = settings.mongo.uri.get_secret_value().split("://", 1)[-1].rsplit("@", 1)[-1]
    return IndexScope(
        user_key=hashlib.sha256(user.encode("utf-8")).hexdigest(),
        prefix=settings.retrieval.collection_prefix,
        environment=digest(
            [
                cluster.split("/", 1)[0].split("?", 1)[0].lower(),
                settings.mongo.database,
                os.path.normcase(str(storage.root)),
                settings.milvus.uri.strip().rstrip("/"),
                ACCEPT_MILVUS_DB if settings.mongo.database == ACCEPT_DB else "default",
            ]
        ),
    )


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


def _plan(
    settings: Settings,
    client: Any,
    repo: MongoDocumentRepository,
    storage: LocalStorage,
    source: LocalDocumentSource,
) -> Report:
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
    entries = []
    count = 0
    worker = DocumentChunker(TokenBudget.from_local(settings.retrieval, project_root=PROJECT_ROOT))
    for key in sorted(keys):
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


def _run(settings: Settings, args: argparse.Namespace, report: Report) -> None:
    _guard(settings, args)
    storage = LocalStorage(
        settings.app.data_dir, settings.document.max_file_bytes, project_root=PROJECT_ROOT
    )
    scope = index_scope(settings, storage)
    catalog = IndexCatalog(storage, scope)
    if args.status:
        report.update(catalog.status())
        return
    user = settings.app.default_user_id
    with create_mongo_client(settings.mongo) as client:
        repo = MongoDocumentRepository(client, settings.mongo.database, user_id=user)
        source = LocalDocumentSource(repo, storage, user_id=user)
        if args.plan:
            catalog.active()
            report.update(_plan(settings, client, repo, storage, source))
            return
        with BGERuntime(settings.retrieval, root=PROJECT_ROOT) as runtime:
            worker = DocumentChunker(runtime.budget)
            remote = connect(settings.milvus, database=ACCEPT_MILVUS_DB)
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
                    if args.build:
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
        "milvus_database": ACCEPT_MILVUS_DB if args.profile == "acceptance" else None,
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
            _run(load_settings(), args, report)
    except KeyboardInterrupt:
        report["error_code"] = "INTERRUPTED"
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
    }:
        return 3
    return 1 if code or report.get("close_error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
