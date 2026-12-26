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

from knowledge_base_agent.bootstrap.knowledge_profile import business_storage, index_scope
from knowledge_base_agent.bootstrap.knowledge_profile import read_calibration as _calibration
from knowledge_base_agent.core.exceptions import AgentError, AppError, RetrievalError

if TYPE_CHECKING:
    from knowledge_base_agent.config.settings import Settings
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
    from knowledge_base_agent.config.settings import load_settings

    cfg = load_settings()
    if cfg.retrieval.min_score is None:
        raise RetrievalError("尚未校准", code="UNCALIBRATED")
    if args.provider:
        cfg = cfg.model_copy(update={"llm": cfg.llm.model_copy(update={"provider": args.provider})})

    from knowledge_base_agent.bootstrap.retrieval_agent import open_search_service
    from knowledge_base_agent.retrieval.index_catalog import IndexCatalog

    storage = business_storage(cfg)
    catalog = IndexCatalog(storage, index_scope(cfg, storage))
    pointer = catalog.active()
    if pointer is None:
        raise RetrievalError("尚未发布索引", code="INDEX_NOT_READY")
    report = _calibration(catalog, pointer=pointer)
    with open_search_service(
        cfg, catalog, database="default", calibration=report, pointer=pointer
    ) as service:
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
        "CALIBRATION_RELEASE_INVALID",
        "INDEX_ACTIVE_CHANGED",
        "INDEX_CATALOG_INVALID",
        "INDEX_PROFILE_MISMATCH",
        "INDEX_NOT_READY",
    }:
        return 3
    return 1 if code else 0


if __name__ == "__main__":
    raise SystemExit(main())
