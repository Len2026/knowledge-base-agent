"""只读列出本用户的挂起轮次，或在确认停服后精确恢复单个请求。"""

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, NoReturn

from pydantic import TypeAdapter, ValidationError

from knowledge_base_agent.config.settings import load_settings
from knowledge_base_agent.conversations.models import ProcessingTurn
from knowledge_base_agent.conversations.protocol import ConversationRepository
from knowledge_base_agent.conversations.repository import MongoConversationRepository
from knowledge_base_agent.core.exceptions import AppError
from knowledge_base_agent.documents.models import UUID4String
from knowledge_base_agent.documents.repository import create_mongo_client

_UUID: TypeAdapter[str] = TypeAdapter(UUID4String)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(2, "Invalid arguments. See --help.\n")


def _args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = _Parser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="只读列出 PROCESSING")
    action.add_argument("--mark-interrupted", action="store_true", help="仅标记指定的挂起请求")
    parser.add_argument("--session-id", action="append")
    parser.add_argument("--request-id", action="append")
    parser.add_argument("--confirm-stopped", action="store_true", help="确认原服务已停止")
    args = parser.parse_args(argv)
    if args.list:
        if args.session_id or args.request_id or args.confirm_stopped:
            parser.error("list")
    else:
        if (
            not args.confirm_stopped
            or len(args.session_id or []) != 1
            or len(args.request_id or []) != 1
        ):
            parser.error("target")
        try:
            args.session_id = _UUID.validate_python(args.session_id[0])
            args.request_id = _UUID.validate_python(args.request_id[0])
        except ValidationError:
            parser.error("id")
    return args


def _run(repo: ConversationRepository, args: argparse.Namespace) -> dict[str, Any]:
    if args.list:
        items = [
            {
                "session_id": p.session_id,
                "request_id": p.request_id,
                "turn_no": p.turn_no,
                "started_at": p.started_at.isoformat(),
            }
            for p in repo.list_pending()
        ]
        return {"ok": True, "count": len(items), "items": items}

    pending = repo.get_request(args.session_id, args.request_id)
    if pending is None:
        return {"ok": False, "error_code": "REQUEST_NOT_FOUND"}
    if not isinstance(pending, ProcessingTurn):
        return {"ok": False, "error_code": "REQUEST_NOT_PENDING"}
    failed = repo.recover_interrupted(
        pending, finished_at=max(datetime.now(UTC), pending.started_at)
    )
    if failed is None:
        return {"ok": False, "error_code": "REQUEST_STATE_CHANGED"}
    return {
        "ok": True,
        "session_id": failed.session_id,
        "request_id": failed.request_id,
        "status": failed.status,
        "error_code": failed.error_code,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _args(argv)
    try:
        cfg = load_settings()
        with create_mongo_client(cfg.mongo) as client:
            repo = MongoConversationRepository(
                client, cfg.mongo.database, user_id=cfg.app.default_user_id
            )
            output = _run(repo, args)
        exit_code = 0 if output["ok"] else 3
    except KeyboardInterrupt:
        output, exit_code = {"ok": False, "error_code": "INTERRUPTED"}, 130
    except AppError as exc:
        safe = {
            "INVALID_MONGO_CONFIG",
            "MONGO_CONNECTION_ERROR",
            "MONGO_INDEX_ERROR",
            "MONGO_READ_ERROR",
            "MONGO_WRITE_ERROR",
            "MONGO_STATE_UNKNOWN",
        }
        code = exc.code if exc.code in safe else "RECOVERY_FAILED"
        output, exit_code = {"ok": False, "error_code": code}, 1
    except Exception:
        output, exit_code = {"ok": False, "error_code": "RECOVERY_FAILED"}, 1
    print(json.dumps(output, ensure_ascii=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
