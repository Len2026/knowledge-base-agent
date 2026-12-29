"""停服检查业务图边界。默认只读统计，不调用模型，不修改 Mongo。"""

import argparse
import asyncio
import json
from collections.abc import Sequence

from knowledge_base_agent.checkpoints.maintenance import maintain
from knowledge_base_agent.checkpoints.scope import Scope
from knowledge_base_agent.config.settings import load_settings
from knowledge_base_agent.conversations.repository import MongoConversationRepository
from knowledge_base_agent.documents.repository import create_mongo_client
from scripts.serve_api import SafeParser, quiet_console


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    p = SafeParser(description=__doc__, allow_abbrev=False)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--clean", action="store_true", help="清理最多 100 条符合条件的过期链")
    mode.add_argument("--compact", action="store_true", help="无挂起、无损坏时检查 WAL 并压缩")
    p.add_argument("--confirm-stopped", action="store_true")
    p.add_argument("--session-id", action="append")
    p.add_argument("--request-id", action="append")
    args = p.parse_args(argv)
    if (args.clean or args.compact) != args.confirm_stopped:
        p.error("confirmation")
    if args.session_id or args.request_id:
        if (
            args.confirm_stopped
            or len(args.session_id or []) != 1
            or len(args.request_id or []) != 1
        ):
            p.error("target")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse(argv)
    try:
        with quiet_console():
            cfg = load_settings()
            scope = Scope.business(cfg)
            target = (
                scope.thread(args.session_id[0], args.request_id[0]) if args.session_id else None
            )
            with create_mongo_client(cfg.mongo) as client:
                repo = MongoConversationRepository(
                    client, cfg.mongo.database, user_id=cfg.app.default_user_id
                )
                report = asyncio.run(
                    maintain(scope, repo, clean=args.clean, compact=args.compact, target=target)
                )
    except KeyboardInterrupt:
        return 130
    except Exception:
        print(json.dumps({"ok": False, "error_code": "CHECKPOINT_UNAVAILABLE"}))
        return 1
    print(json.dumps(dict(ok=True, **report)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
