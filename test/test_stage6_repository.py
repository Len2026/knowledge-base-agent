"""6.2 仓储专项。A 索引与隔离 5，B 会话分页 4，C 竞争及条件写 7，D 故障 6。"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest
from bson.codec_options import CodecOptions
from bson.errors import InvalidBSON
from pymongo import WriteConcern
from pymongo.errors import ConnectionFailure, OperationFailure, WriteConcernError
from stage6_mongo_fake import OfflineMongo
from test_stage6_models import _source

from knowledge_base_agent.conversations import repository
from knowledge_base_agent.conversations.models import (
    MAX_TURN_BYTES,
    CompletedTurn,
    FailedTurn,
    ProcessingTurn,
    SessionCursor,
    SessionRecord,
    TurnClaim,
    query_digest,
)
from knowledge_base_agent.conversations.protocol import ConversationRepository
from knowledge_base_agent.conversations.repository import MongoConversationRepository
from knowledge_base_agent.core.exceptions import (
    ConfigurationError,
    ConversationError,
    RepositoryError,
)

NOW = datetime(2026, 12, 22, 8, 0, 0, 123000, tzinfo=UTC)
USER = "owner"
QUERY = "制度的提交期限？"


def _id() -> str:
    return str(uuid4())


def _session(**changes: Any) -> SessionRecord:
    return SessionRecord.model_validate(
        {
            "_id": _id(),
            "user_id": USER,
            "creation_id": _id(),
            "title": "报销制度",
            "created_at": NOW,
            **changes,
        }
    )


def _claim(session: SessionRecord, **changes: Any) -> TurnClaim:
    return TurnClaim.model_validate(
        {
            "_id": _id(),
            "user_id": session.user_id,
            "session_id": session.session_id,
            "request_id": _id(),
            "started_at": NOW,
            "query_sha256": query_digest(QUERY),
            **changes,
        }
    )


def _completed(
    pending: ProcessingTurn,
    answer: str = "请提供更多信息。",
    *,
    sources: list[dict[str, str]] | None = None,
) -> CompletedTurn:
    n = pending.turn_no * 2
    end = pending.started_at + timedelta(seconds=1)
    return CompletedTurn.model_validate(
        {
            **pending.model_dump(by_alias=True),
            "status": "COMPLETED",
            "finished_at": end,
            "user_message": dict(
                message_id=_id(),
                seq=n - 1,
                role="user",
                content=QUERY,
                created_at=pending.started_at,
                sources=[],
            ),
            "assistant_message": dict(
                message_id=_id(),
                seq=n,
                role="assistant",
                content=answer,
                created_at=end,
                sources=sources or [],
            ),
        }
    )


def _failed(pending: ProcessingTurn) -> FailedTurn:
    return FailedTurn.model_validate(
        {
            **pending.model_dump(by_alias=True),
            "status": "FAILED",
            "finished_at": pending.started_at,
            "error_code": "LLM_TIMEOUT",
        }
    )


@contextmanager
def _error(code: str) -> Iterator[None]:
    with pytest.raises((ConversationError, ConfigurationError, RepositoryError)) as caught:
        yield
    assert caught.value.code == code
    assert "敏感信息" not in str(caught.value)


def _disconnect() -> None:
    raise ConnectionFailure("敏感信息")


@pytest.fixture
def db() -> OfflineMongo:
    return OfflineMongo()


@pytest.fixture
def repo(db: OfflineMongo) -> ConversationRepository:
    return MongoConversationRepository(db.client, "offline", user_id=USER)


@pytest.fixture
def session(repo: ConversationRepository) -> SessionRecord:
    record, created = repo.create_session(_session())
    assert created
    return record


class TestIndexesAndScope:
    def test_constructor_has_no_io(self, db: OfflineMongo, repo: ConversationRepository) -> None:
        assert not db.sessions.indexes and not db.turns.indexes
        assert not db.sessions.cursors and not db.turns.cursors
        with _error("INVALID_MONGO_CONFIG"):
            MongoConversationRepository(db.client, "", user_id=USER)
        with _error("INVALID_MONGO_CONFIG"):
            MongoConversationRepository(db.client, "offline", user_id=" ")

    def test_rejects_unacknowledged_writes_and_naive_time(self, db: OfflineMongo) -> None:
        db.sessions.write_concern = WriteConcern(w=0)
        with _error("INVALID_MONGO_CONFIG"):
            MongoConversationRepository(db.client, "offline", user_id=USER)
        db.sessions.write_concern = WriteConcern()
        db.turns.codec_options = CodecOptions(tz_aware=False)
        with _error("INVALID_MONGO_CONFIG"):
            MongoConversationRepository(db.client, "offline", user_id=USER)

    def test_index_definitions(self, repo: ConversationRepository, db: OfflineMongo) -> None:
        repo.ensure_indexes()
        repo.ensure_indexes()
        indexes = {**db.sessions.indexes, **db.turns.indexes}
        assert len(db.sessions.indexes) == 2 and len(db.turns.indexes) == 4
        scope = [("user_id", 1), ("session_id", 1)]
        expected = {
            "uq_session_creation": [("user_id", 1), ("creation_id", 1)],
            "ix_session_created": [("user_id", 1), ("created_at", -1), ("_id", -1)],
            "uq_turn_request": scope + [("request_id", 1)],
            "uq_turn_number": scope + [("turn_no", 1)],
            "uq_turn_processing": scope,
            "ix_turn_history": scope + [("status", 1), ("turn_no", -1)],
        }
        for name, keys in expected.items():
            index = indexes[name]
            assert list(index["key"].items()) == keys
            assert bool(index.get("unique")) == name.startswith("uq_")
            assert index["collation"] == {"locale": "simple"}
            partial = {"status": "PROCESSING"} if name == "uq_turn_processing" else None
            assert index.get("partialFilterExpression") == partial

    def test_index_error_blocks_writes(
        self, db: OfflineMongo, repo: ConversationRepository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(*_: object) -> None:
            raise OperationFailure("敏感信息")

        repo.ensure_indexes()
        monkeypatch.setattr(db.turns, "create_indexes", broken)
        with _error("MONGO_INDEX_ERROR"):
            repo.ensure_indexes()
        with _error("MONGO_INDEX_ERROR"):
            repo.create_session(_session())
        assert not db.sessions.rows

    def test_user_scope(
        self, db: OfflineMongo, repo: ConversationRepository, session: SessionRecord
    ) -> None:
        other = MongoConversationRepository(db.client, "offline", user_id="other")
        item = repo.claim_turn(_claim(session))
        assert other.get_session(session.session_id) is None
        assert other.get_request(item.session_id, item.request_id) is None
        assert not list(other.list_pending())
        assert not other.list_sessions(before=None, limit=10)
        assert not other.page_completed(session.session_id, before_turn=None, limit=10)
        with _error("CONVERSATION_STATE_CONFLICT"):
            other.create_session(session)
        with _error("CONVERSATION_STATE_CONFLICT"):
            other.fail_turn(_failed(item))
        with _error("SESSION_NOT_FOUND"):
            other.claim_turn(_claim(session, user_id="other"))
        foreign, created = other.create_session(
            _session(user_id="other", creation_id=session.creation_id)
        )
        assert created and foreign.user_id == "other"
        assert repo.get_request(item.session_id, item.request_id) == item


class TestSessions:
    def test_create_replay_and_conflict(
        self, repo: ConversationRepository, session: SessionRecord
    ) -> None:
        replay = _session(creation_id=session.creation_id)
        assert repo.create_session(replay) == (session, False)
        assert repo.get_session(session.session_id) == session
        with _error("IDEMPOTENCY_CONFLICT"):
            repo.create_session(_session(creation_id=session.creation_id, title="另一标题"))
        with _error("MONGO_WRITE_ERROR"):
            repo.create_session(_session(_id=session.session_id))

    def test_session_insert_race(self, db: OfflineMongo, repo: ConversationRepository) -> None:
        winner = _session()

        def compete() -> None:
            repo.create_session(winner)

        db.sessions.before_insert = compete
        assert repo.create_session(_session(creation_id=winner.creation_id)) == (winner, False)
        assert len(db.sessions.rows) == 1

    def test_keyset_order_and_closed_cursor(
        self, db: OfflineMongo, repo: ConversationRepository
    ) -> None:
        records = [_session(created_at=NOW + timedelta(seconds=i // 3)) for i in range(7)]
        for record in records:
            repo.create_session(record)
        cursor = None
        seen: list[SessionRecord] = []
        while page := repo.list_sessions(before=cursor, limit=2):
            seen.extend(page)
            assert len(seen) <= len(records)
            cursor = SessionCursor(created_at=page[-1].created_at, session_id=page[-1].session_id)
        assert seen == sorted(records, key=lambda s: (s.created_at, s.session_id), reverse=True)
        assert all(c.closed for c in db.sessions.cursors)

    def test_rejects_bad_inputs(self, repo: ConversationRepository, session: SessionRecord) -> None:
        for bad in (True, 0, -1, 101):
            with _error("CONVERSATION_STATE_CONFLICT"):
                repo.list_sessions(before=None, limit=bad)
        with _error("CONVERSATION_STATE_CONFLICT"):
            repo.get_request(session.session_id, "x")
        with _error("CONVERSATION_STATE_CONFLICT"):
            repo.page_completed(session.session_id, before_turn=0, limit=1)
        with _error("CONVERSATION_STATE_CONFLICT"):
            repo.create_session(session.model_copy(update={"title": " "}))


class TestTransitions:
    def test_same_request_all_states(
        self, repo: ConversationRepository, session: SessionRecord
    ) -> None:
        claim = _claim(session)
        p = repo.claim_turn(claim)
        assert p.turn_no == 1
        same = _claim(session, request_id=claim.request_id)
        with _error("REQUEST_IN_PROGRESS"):
            repo.claim_turn(same)
        with _error("IDEMPOTENCY_CONFLICT"):
            repo.claim_turn(same.model_copy(update={"query_sha256": query_digest("其他")}))
        result = _completed(p)
        assert repo.complete_turn(result) == result
        with _error("REQUEST_COMPLETED"):
            repo.claim_turn(same)
        assert repo.get_request(session.session_id, claim.request_id) == result
        next_claim = _claim(session)
        repo.fail_turn(_failed(repo.claim_turn(next_claim)))
        with _error("REQUEST_FAILED"):
            repo.claim_turn(next_claim)

    def test_one_active_turn_per_session(
        self, repo: ConversationRepository, session: SessionRecord
    ) -> None:
        first = repo.claim_turn(_claim(session))
        with _error("SESSION_BUSY"):
            repo.claim_turn(_claim(session))
        another, _ = repo.create_session(_session())
        second = repo.claim_turn(_claim(another, request_id=first.request_id))
        assert second.turn_no == 1
        assert {x.turn_id for x in repo.list_pending()} == {first.turn_id, second.turn_id}

    def test_stale_number_race_never_retries(
        self, db: OfflineMongo, repo: ConversationRepository, session: SessionRecord
    ) -> None:
        def compete() -> None:
            winner = repo.claim_turn(_claim(session))
            repo.complete_turn(_completed(winner))

        db.turns.before_insert = compete
        with _error("SESSION_BUSY"):
            repo.claim_turn(_claim(session))
        assert len(db.turns.rows) == 1
        assert repo.claim_turn(_claim(session)).turn_no == 2

    def test_finish_guards_and_terminal_race(
        self, db: OfflineMongo, repo: ConversationRepository, session: SessionRecord
    ) -> None:
        p = repo.claim_turn(_claim(session))
        for patch in (
            {"turn_id": _id()},
            {"session_id": _id()},
            {"request_id": _id()},
            {"turn_no": 2},
            {"started_at": NOW - timedelta(seconds=1)},
            {"query_sha256": query_digest("不同")},
        ):
            assert repo.fail_turn(_failed(p.model_copy(update=patch))) is None
        result = _completed(p)

        def complete_first() -> None:
            assert repo.complete_turn(result) == result

        db.turns.before_replace = complete_first
        assert repo.fail_turn(_failed(p)) is None
        assert repo.complete_turn(_completed(p, "另一个答案")) is None
        assert repo.get_request(p.session_id, p.request_id) == result

    def test_history_paging_skips_failed_and_pending(
        self, db: OfflineMongo, repo: ConversationRepository, session: SessionRecord
    ) -> None:
        for n in range(1, 6):
            p = repo.claim_turn(_claim(session))
            assert p.turn_no == n
            if n == 2:
                repo.fail_turn(_failed(p))
            elif n != 5:
                repo.complete_turn(_completed(p))
        sid = session.session_id
        recent = repo.recent_completed(sid, before_turn=5, limit=2)
        assert [t.turn_no for t in recent] == [4, 3]
        page = repo.page_completed(sid, before_turn=None, limit=2)
        assert [t.user_message.seq for t in page] == [5, 7]
        older = repo.page_completed(sid, before_turn=page[0].turn_no, limit=2)
        assert [t.assistant_message.seq for t in older] == [2]
        assert all(c.closed for c in db.turns.cursors)

    def test_recover_is_conditional_and_paged(
        self, db: OfflineMongo, repo: ConversationRepository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(repository, "_PAGE_SIZE", 2)
        for _ in range(5):
            repo.claim_turn(_claim(repo.create_session(_session())[0]))
        pending = list(repo.list_pending())
        assert len(pending) == 5
        assert [p.turn_id for p in pending] == sorted(db.turns.rows)
        p = pending[0]
        failed = repo.recover_interrupted(p, finished_at=NOW)
        assert failed is not None and failed.error_code == "INTERRUPTED"
        assert repo.recover_interrupted(p, finished_at=NOW) is None
        assert repo.complete_turn(_completed(p)) is None
        assert len(list(repo.list_pending())) == 4
        assert all(c.closed for c in db.turns.cursors)

    def test_bson_byte_limit_leaves_claim_intact(
        self, repo: ConversationRepository, session: SessionRecord
    ) -> None:
        p = repo.claim_turn(_claim(session))
        with _error("ANSWER_TOO_LARGE"):
            repo.complete_turn(_completed(p, "字" * (MAX_TURN_BYTES // 3)))
        assert repo.get_request(p.session_id, p.request_id) == p
        assert repo.fail_turn(_failed(p)) is not None


class TestFailures:
    def test_corrupt_records_fail_closed(
        self, db: OfflineMongo, repo: ConversationRepository, session: SessionRecord
    ) -> None:
        p = repo.claim_turn(_claim(session))
        repo.complete_turn(_completed(p))
        del db.turns.rows[p.turn_id]["assistant_message"]
        with _error("MONGO_READ_ERROR"):
            repo.get_request(p.session_id, p.request_id)
        with _error("MONGO_READ_ERROR"):
            repo.page_completed(p.session_id, before_turn=None, limit=10)
        db.sessions.rows[session.session_id]["created_at"] = NOW.isoformat()
        with _error("MONGO_READ_ERROR"):
            repo.get_session(session.session_id)

    def test_driver_failures_are_sanitized(
        self,
        db: OfflineMongo,
        repo: ConversationRepository,
        session: SessionRecord,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def fail(*args: object, **kwargs: object) -> None:
            raise OperationFailure("敏感信息")

        monkeypatch.setattr(db.turns, "insert_one", fail)
        with _error("MONGO_WRITE_ERROR"):
            repo.claim_turn(_claim(session))
        monkeypatch.setattr(db.turns, "find_one", fail)
        with _error("MONGO_READ_ERROR"):
            repo.get_request(session.session_id, _id())

        def disconnected(*args: object, **kwargs: object) -> None:
            _disconnect()

        monkeypatch.setattr(db.sessions, "find_one", disconnected)
        with _error("MONGO_CONNECTION_ERROR"):
            repo.get_session(session.session_id)

    def test_session_lost_ack(self, db: OfflineMongo, repo: ConversationRepository) -> None:
        db.sessions.after_write = _disconnect
        record = _session()
        assert repo.create_session(record) == (record, True)
        assert repo.create_session(record) == (record, False)
        assert len(db.sessions.rows) == 1

    def test_claim_lost_ack_requires_exact_identity(
        self, db: OfflineMongo, repo: ConversationRepository, session: SessionRecord
    ) -> None:
        db.turns.after_write = _disconnect
        claim = _claim(session)
        p = repo.claim_turn(claim)
        assert p.turn_id == claim.turn_id
        db.turns.before_insert = _disconnect
        with _error("MONGO_STATE_UNKNOWN"):
            repo.claim_turn(_claim(session, request_id=p.request_id))
        assert len(db.turns.rows) == 1

    def test_completion_lost_ack_and_replay(
        self, db: OfflineMongo, repo: ConversationRepository, session: SessionRecord
    ) -> None:
        def lost() -> None:
            raise WriteConcernError("敏感信息")

        p = repo.claim_turn(_claim(session))
        sources = [_source(2), _source(1)]
        result = _completed(p, "请看材料[S2][S1]。", sources=sources)
        db.turns.after_write = lost
        assert repo.complete_turn(result) == result
        assert db.turns.rows[p.turn_id]["assistant_message"]["sources"] == sources
        assert repo.fail_turn(_failed(p)) is None
        assert repo.get_request(p.session_id, p.request_id) == result

    def test_uncertain_write_and_failed_confirmation(
        self,
        db: OfflineMongo,
        repo: ConversationRepository,
        session: SessionRecord,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        p = repo.claim_turn(_claim(session))
        db.turns.before_replace = _disconnect
        with _error("MONGO_STATE_UNKNOWN"):
            repo.complete_turn(_completed(p))
        assert repo.get_request(p.session_id, p.request_id) == p

        def broken(*args: object, **kwargs: object) -> None:
            raise InvalidBSON("敏感信息")

        result = _completed(p)
        with monkeypatch.context() as patch:
            patch.setattr(db.turns, "find_one", broken)
            db.turns.after_write = _disconnect
            with _error("MONGO_STATE_UNKNOWN"):
                repo.complete_turn(result)
        assert repo.get_request(p.session_id, p.request_id) == result
