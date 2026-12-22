"""询问已发布且已校准的业务知识库。默认拒绝发送问题与证据。"""

import argparse
import asyncio
import json
import logging
import os
import re
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout
from typing import TYPE_CHECKING, Any, NoReturn
from uuid import uuid4

from knowledge_base_agent.core.exceptions import AgentError, AppError, RetrievalError

if TYPE_CHECKING:
    from knowledge_base_agent.config.settings import Settings
    from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
    from knowledge_base_agent.retrieval.models import SearchCalibration
    from knowledge_base_agent.retrieval.search_service import SearchService


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(2, "Invalid arguments. See --help.\n")


def _args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--query", required=True, help="本次问题")
    parser.add_argument("--provider", choices=("deepseek", "qwen"))
    parser.add_argument("--require-search", action="store_true", help="拒绝模型跳过检索的直接回答")
    parser.add_argument(
        "--allow-remote-context",
        action="store_true",
        help="允许将本次问题及必要的资料原文、章节发送给所选模型",
    )
    args = parser.parse_args(argv)
    if not args.query.strip() or "\x00" in args.query:
        parser.error("query")
    return args


def _calibration(catalog: "IndexCatalog") -> "SearchCalibration":
    """只读取 5B.8 通过复核后在当前用户目录发布的最小校准记录。"""
    from knowledge_base_agent.retrieval.models import SearchCalibration

    path = catalog.storage.resolve_path(f"{catalog.base}/reports/agent-calibration.json")
    try:
        with path.open("rb") as stream:
            raw = stream.read(4097)
        if len(raw) > 4096:
            raise ValueError
        item = SearchCalibration.model_validate_json(raw)
        if raw != item.model_dump_json().encode("utf-8"):
            raise ValueError
        return item
    except FileNotFoundError:
        raise RetrievalError("尚未校准", code="UNCALIBRATED") from None
    except (OSError, ValueError):
        raise RetrievalError("校准记录异常", code="CALIBRATION_MISMATCH") from None


async def _ask(
    args: argparse.Namespace, settings: "Settings", service: "SearchService"
) -> dict[str, Any]:
    from knowledge_base_agent.agent.protocol import AgentContext
    from knowledge_base_agent.bootstrap.retrieval_agent import retrieval_agent

    async with retrieval_agent(
        settings,
        service,
        allow_remote_context=args.allow_remote_context,
        require_search=args.require_search,
    ) as agent:
        result = await agent.run(
            AgentContext(
                session_id=uuid4().hex,
                request_id=uuid4().hex,
                user_id=settings.app.default_user_id,
                query=args.query,
            )
        )
        return result.model_dump()


def _run(args: argparse.Namespace) -> dict[str, Any]:
    if not args.allow_remote_context:
        raise AgentError("未允许外发", code="REMOTE_CONTEXT_DENIED")
    from knowledge_base_agent.config.settings import PROJECT_ROOT, load_settings

    cfg = load_settings()
    if cfg.retrieval.min_score is None:
        raise RetrievalError("尚未校准", code="UNCALIBRATED")
    if args.provider:
        cfg = cfg.model_copy(update={"llm": cfg.llm.model_copy(update={"provider": args.provider})})

    from knowledge_base_agent.bootstrap.retrieval_agent import open_search_service
    from knowledge_base_agent.documents.storage import LocalStorage
    from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
    from scripts.index_documents import (
        ACCEPT_DB,
        ACCEPT_DIR,
        ACCEPT_PREFIX,
        ACCEPT_USER,
        index_scope,
    )

    storage = LocalStorage(cfg.app.data_dir, cfg.document.max_file_bytes, project_root=PROJECT_ROOT)
    if (
        cfg.mongo.database in {ACCEPT_DB, "knowledge_base_agent_stage5b_eval"}
        or cfg.retrieval.collection_prefix in {ACCEPT_PREFIX, "kba_5b_eval"}
        or cfg.app.default_user_id in {ACCEPT_USER, "stage5b_eval_user"}
        or storage.root
        in {(PROJECT_ROOT / folder).resolve() for folder in (ACCEPT_DIR, "data/stage5b_eval")}
    ):
        raise RetrievalError("业务问答与测试配置混用", code="INDEX_PROFILE_MISMATCH")
    catalog = IndexCatalog(storage, index_scope(cfg, storage))
    report = _calibration(catalog)
    with open_search_service(cfg, catalog, database="default", calibration=report) as service:
        return asyncio.run(_ask(args, cfg, service))


def main(argv: Sequence[str] | None = None) -> int:
    args = _args(argv)
    previous = logging.root.manager.disable
    output: dict[str, Any] = {}
    code = None
    try:
        logging.disable(logging.CRITICAL)
        with (
            open(os.devnull, "w", encoding="utf-8") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            output = _run(args)
    except KeyboardInterrupt:
        code = "INTERRUPTED"
    except AppError as exc:
        code = exc.code if re.fullmatch("[A-Z][A-Z0-9_]{1,63}", exc.code) else "ASK_FAILED"
    except Exception:
        code = "ASK_FAILED"
    finally:
        logging.disable(previous)
    print(json.dumps({"ok": code is None, "error_code": code, **output}, ensure_ascii=True))
    if code == "INTERRUPTED":
        return 130
    if code in {
        "REMOTE_CONTEXT_DENIED",
        "UNCALIBRATED",
        "CALIBRATION_MISMATCH",
        "INDEX_PROFILE_MISMATCH",
        "INDEX_NOT_READY",
    }:
        return 3
    return 1 if code else 0


if __name__ == "__main__":
    raise SystemExit(main())
