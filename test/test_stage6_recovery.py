"""6.4 停服恢复命令。以真实仓储和离线集合替身验证，不连接 MongoDB。"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import test_stage6_repository as records
from stage6_mongo_fake import OfflineMongo

from knowledge_base_agent.conversations.models import CompletedTurn, FailedTurn, ProcessingTurn
from knowledge_base_agent.conversations.repository import MongoConversationRepository
from knowledge_base_agent.core.exceptions import RepositoryError
from scripts import recover_chat


def _args(turn: ProcessingTurn) -> list[str]:
    return [
        "--mark-interrupted",
        "--session-id",
        turn.session_id,
        "--request-id",
        turn.request_id,
        "--confirm-stopped",
    ]


class _Lab:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.db = OfflineMongo()
        self.repo = MongoConversationRepository(self.db.client, "offline", user_id=records.USER)
        self.closed = 0
        cfg = SimpleNamespace(
            mongo=SimpleNamespace(database="offline"),
            app=SimpleNamespace(default_user_id=records.USER),
        )
        monkeypatch.setattr(recover_chat, "load_settings", lambda: cfg)

        @contextmanager
        def client(settings: object) -> Iterator[object]:
            assert settings is cfg.mongo
            try:
                yield self.db.client
            finally:
                self.closed += 1

        monkeypatch.setattr(recover_chat, "create_mongo_client", client)

    def pending(self) -> ProcessingTurn:
        session, _ = self.repo.create_session(records._session())
        return self.repo.claim_turn(records._claim(session))


def test_listing_only_safe_fields_and_no_writes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lab = _Lab(monkeypatch)
    pending = lab.pending()
    done = lab.pending()
    lab.repo.complete_turn(records._completed(done, "敏感信息"))
    other = MongoConversationRepository(lab.db.client, "offline", user_id="other")
    session, _ = other.create_session(records._session(user_id="other"))
    other.claim_turn(records._claim(session))
    before = dict(lab.db.turns.rows)
    assert recover_chat.main(["--list"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output == {
        "ok": True,
        "count": 1,
        "items": [
            {
                "session_id": pending.session_id,
                "request_id": pending.request_id,
                "turn_no": pending.turn_no,
                "started_at": pending.started_at.isoformat(),
            }
        ],
    }
    assert lab.closed == 1 and before == lab.db.turns.rows


def test_rejects_missing_confirmation_ambiguous_targets_and_invalid_ids(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    load = Mock(side_effect=AssertionError("不应读取配置"))
    monkeypatch.setattr(recover_chat, "load_settings", load)
    args = [
        "--mark-interrupted",
        "--session-id",
        records._id(),
        "--request-id",
        records._id(),
        "--confirm-stopped",
    ]
    for invalid in (
        [],
        args[:-1],
        args + ["--list"],
        args + ["--session-id", records._id()],
        ["--list", "--confirm-stopped"],
        ["--list", "--session-id", records._id()],
        ["--mark-interrupted", "--confirm-stopped"],
        [*args[:2], "敏感信息", *args[3:]],
        [*args[:-1], "--confirm"],
    ):
        with pytest.raises(SystemExit) as exc:
            recover_chat.main(invalid)
        assert exc.value.code == 2
    assert "敏感信息" not in capsys.readouterr().err
    load.assert_not_called()


def test_recover_only_exact_pending_once(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lab = _Lab(monkeypatch)
    target, another = lab.pending(), lab.pending()
    wrong = _args(target)
    wrong[4] = another.request_id
    assert recover_chat.main(wrong) == 3
    assert json.loads(capsys.readouterr().out)["error_code"] == "REQUEST_NOT_FOUND"
    assert recover_chat.main(_args(target)) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "FAILED" and result["error_code"] == "INTERRUPTED"
    failed = lab.repo.get_request(target.session_id, target.request_id)
    assert isinstance(failed, FailedTurn) and failed.error_code == "INTERRUPTED"
    assert list(lab.repo.list_pending()) == [another]
    assert recover_chat.main(_args(target)) == 3
    assert json.loads(capsys.readouterr().out)["error_code"] == "REQUEST_NOT_PENDING"
    assert lab.repo.get_request(target.session_id, target.request_id) == failed
    assert lab.closed == 3


def test_terminal_race_and_driver_errors_do_not_leak(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lab = _Lab(monkeypatch)
    target = lab.pending()

    def finish_first() -> None:
        lab.repo.complete_turn(records._completed(target, "敏感信息"))

    lab.db.turns.before_replace = finish_first
    assert recover_chat.main(_args(target)) == 3
    assert json.loads(capsys.readouterr().out)["error_code"] == "REQUEST_STATE_CHANGED"
    assert isinstance(lab.repo.get_request(target.session_id, target.request_id), CompletedTurn)
    for exc, expected in (
        (RepositoryError("敏感信息", code="MONGO_STATE_UNKNOWN"), "MONGO_STATE_UNKNOWN"),
        (RuntimeError("敏感信息"), "RECOVERY_FAILED"),
    ):
        monkeypatch.setattr(MongoConversationRepository, "list_pending", Mock(side_effect=exc))
        assert recover_chat.main(["--list"]) == 1
        captured = capsys.readouterr()
        assert json.loads(captured.out) == {"ok": False, "error_code": expected}
        assert not captured.err
    assert lab.closed == 3
