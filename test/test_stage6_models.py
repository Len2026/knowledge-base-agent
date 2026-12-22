"""6.1 离线契约测试。A 身份与时间 4 项，B 轮次 6 项，C 消息与来源 6 项。"""

from datetime import UTC, datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

import pytest
from bson import BSON
from bson.codec_options import CodecOptions
from pydantic import ValidationError

from knowledge_base_agent.conversations.models import (
    DEFAULT_TITLE,
    TURN_ADAPTER,
    CompletedTurn,
    FailedTurn,
    Message,
    ProcessingTurn,
    SessionRecord,
    SourceSnapshot,
    TurnStatus,
    query_digest,
)
from knowledge_base_agent.core.exceptions import AppError, ConversationError
from knowledge_base_agent.tools.evidence import Evidence, sha

Row = dict[str, Any]
START = datetime(2026, 12, 22, 8, 12, 30, 125000, tzinfo=UTC)
END = START + timedelta(seconds=1)
QUERY = "提交期限是什么？"


def _session() -> Row:
    return dict(
        _id=str(uuid4()),
        user_id="default_user",
        creation_id=str(uuid4()),
        title=DEFAULT_TITLE,
        created_at=START,
    )


def _pending() -> Row:
    return dict(
        _id=str(uuid4()),
        user_id="default_user",
        session_id=str(uuid4()),
        request_id=str(uuid4()),
        query_sha256=query_digest(QUERY),
        turn_no=3,
        status="PROCESSING",
        started_at=START,
    )


def _completed() -> Row:
    return {
        **_pending(),
        "status": "COMPLETED",
        "finished_at": END,
        "user_message": dict(
            message_id=str(uuid4()), seq=5, role="user", content=QUERY, created_at=START, sources=[]
        ),
        "assistant_message": dict(
            message_id=str(uuid4()),
            seq=6,
            role="assistant",
            content="当前知识库没有足够依据回答这个问题。",
            created_at=END,
            sources=[],
        ),
    }


def _source(number: int) -> dict[str, str]:
    body = "材料" * 130
    hit = Evidence(
        ref=f"S{number}",
        document_id=str(uuid4()),
        file_name="制度.md",
        chunk_id=sha(str(number)),
        section="",
        start_line=1,
        end_line=1,
        start_char=0,
        end_char=len(body),
        attempt_count=1,
        content_sha256=sha(body),
        chunk_sha256=sha(body),
        excerpt=body,
        dense_score=0.9,
        rerank_score=0.8,
    )
    assert hit.valid()
    return hit.source("a" * 32)


def _roundtrip(data: Row) -> Row:
    options: CodecOptions[Row] = CodecOptions(tz_aware=True, tzinfo=UTC)
    return BSON.encode(data).decode(codec_options=options)


def _reject_turn(data: Row) -> None:
    with pytest.raises(ValidationError):
        TURN_ADAPTER.validate_python(data)


class TestIdentityAndTime:
    def test_session_alias_and_required_fields(self) -> None:
        data = _session()
        record = SessionRecord.model_validate(data)
        assert record.session_id == data["_id"]
        assert record.model_dump(by_alias=True) == data
        for field in data:
            with pytest.raises(ValidationError):
                SessionRecord.model_validate({k: v for k, v in data.items() if k != field})
        for title in ("", "  ", " 前缀", "题" * 81, "a\x00b"):
            with pytest.raises(ValidationError):
                SessionRecord.model_validate({**data, "title": title})

    def test_uuid4_identity_and_user_scope(self) -> None:
        for key in ("_id", "creation_id", "user_id"):
            with pytest.raises(ValidationError):
                SessionRecord.model_validate({**_session(), key: " "})
        for key in ("_id", "session_id", "request_id"):
            for bad in (uuid4().hex, "deadbeef-1234-1aaa-8000-0123456789ab", 1):
                _reject_turn({**_pending(), key: bad})
        data = _completed()
        data["user_message"]["message_id"] = "DEADBEEF-1234-4AAA-8000-0123456789AB"
        _reject_turn(data)

    def test_utc_milliseconds_survive_bson(self) -> None:
        local = START.astimezone(timezone(timedelta(hours=8))) + timedelta(microseconds=999)
        record = SessionRecord.model_validate({**_session(), "created_at": local})
        assert record.created_at.tzinfo is UTC
        assert record.created_at == START
        assert SessionRecord.model_validate(_roundtrip(record.model_dump(by_alias=True))) == record

    def test_invalid_and_reversed_times(self) -> None:
        for value in (START.replace(tzinfo=None), START.isoformat(), 0):
            _reject_turn({**_pending(), "started_at": value})
        _reject_turn(
            {
                **_pending(),
                "status": "FAILED",
                "finished_at": START - timedelta(seconds=1),
                "error_code": "LLM_TIMEOUT",
            }
        )
        data = _completed()
        data["assistant_message"]["created_at"] = START
        _reject_turn(data)


class TestTurnState:
    def test_processing_has_no_terminal_payload(self) -> None:
        data = _pending()
        turn = TURN_ADAPTER.validate_python(data)
        assert isinstance(turn, ProcessingTurn)
        assert turn.status is TurnStatus.PROCESSING
        assert turn.model_dump(by_alias=True) == data
        for key in (
            "query",
            "answer",
            "user_message",
            "assistant_message",
            "error_code",
            "finished_at",
            "artifact",
        ):
            _reject_turn({**data, key: None})

    def test_unknown_or_incomplete_record_is_rejected(self) -> None:
        data = _pending()
        for key in data:
            _reject_turn({k: v for k, v in data.items() if k != key})
        for bad in ("PENDING", "completed", "", None):
            _reject_turn({**data, "status": bad})
        for number in (0, -1, True, "3", 2**62):
            _reject_turn({**data, "turn_no": number})

    def test_completed_pair_is_atomic(self) -> None:
        data = _completed()
        turn = TURN_ADAPTER.validate_python(data)
        assert isinstance(turn, CompletedTurn)
        assert turn.status is TurnStatus.COMPLETED
        assert turn.user_message.seq == 5 and turn.assistant_message.seq == 6
        for key in ("user_message", "assistant_message", "finished_at"):
            _reject_turn({k: v for k, v in data.items() if k != key})
        _reject_turn({**data, "error_code": None})

    def test_failed_payload_only_allows_safe_codes(self) -> None:
        data = {**_pending(), "status": "FAILED", "finished_at": END}
        _reject_turn(data)
        for code in ("LLM_TIMEOUT", "INTERRUPTED", "ANSWER_TOO_LARGE"):
            turn = TURN_ADAPTER.validate_python({**data, "error_code": code})
            assert isinstance(turn, FailedTurn)
            assert turn.error_code == code
            assert TURN_ADAPTER.validate_python(_roundtrip(turn.model_dump(by_alias=True))) == turn
        for invalid_code in (None, "not safe", "ARBITRARY_CODE", "MONGO_STATE_UNKNOWN"):
            _reject_turn({**data, "error_code": invalid_code})
        for key in ("query", "user_message", "assistant_message", "error_message"):
            _reject_turn({**data, "error_code": "INTERRUPTED", key: "私密正文"})

    def test_completed_question_matches_claim(self) -> None:
        assert query_digest(" \n" + QUERY + "\t") == sha(QUERY)
        data = _completed()
        _reject_turn({**data, "query_sha256": "bad"})
        _reject_turn({**data, "query_sha256": sha("另一条问题")})
        data["user_message"]["content"] = "不同的问题"
        _reject_turn(data)

    def test_conflict_exception_and_hidden_validation_input(self) -> None:
        error = ConversationError("请求正在处理", code="REQUEST_IN_PROGRESS")
        assert isinstance(error, AppError)
        assert error.code == "REQUEST_IN_PROGRESS"
        assert str(error) == error.message == "请求正在处理"
        assert ConversationError("会话异常").code == "CONVERSATION_ERROR"
        with pytest.raises(ValidationError) as info:
            FailedTurn.model_validate(
                {**_pending(), "status": "FAILED", "finished_at": END, "error_code": "私密正文"}
            )
        assert "私密正文" not in str(info.value)
        with pytest.raises(ValidationError) as union_error:
            TURN_ADAPTER.validate_python({**_pending(), "query": "私密正文"})
        assert "私密正文" not in str(union_error.value)


class TestMessagesAndSources:
    def test_sequence_roles_and_independent_ids(self) -> None:
        data = _completed()
        for side, role, seq in (("user_message", "assistant", 1), ("assistant_message", "user", 2)):
            for patch in ({"role": role}, {"seq": seq}, {"seq": True}, {"role": "tool"}):
                _reject_turn({**data, side: {**data[side], **patch}})
        data["assistant_message"]["message_id"] = data["user_message"]["message_id"]
        _reject_turn(data)

    def test_question_limit_and_nonblank_answer(self) -> None:
        data = _completed()
        user = data["user_message"]
        assert len(Message.model_validate({**user, "content": "问" * 2000}).content) == 2000
        for value in ("问" * 2001, "  ", " 问", "问\x00", 1):
            with pytest.raises(ValidationError):
                Message.model_validate({**user, "content": value})
        answer = data["assistant_message"]
        with pytest.raises(ValidationError):
            Message.model_validate({**answer, "content": "\n\t"})
        assert Message.model_validate({**answer, "content": " 答 "}).content == " 答 "

    def test_user_cannot_supply_sources(self) -> None:
        data = _completed()
        data["user_message"]["sources"] = [_source(1)]
        _reject_turn(data)
        del data["user_message"]["sources"]
        _reject_turn(data)

    def test_stage5b_snapshot_roundtrip_preserves_order_and_types(self) -> None:
        sources = [_source(2), _source(1)]
        data = _completed()
        data["assistant_message"].update(content="见材料[S2][S1]。", sources=sources)
        turn = TURN_ADAPTER.validate_python(data)
        assert isinstance(turn, CompletedTurn)
        encoded = turn.model_dump(by_alias=True)
        assert encoded == data
        assert TURN_ADAPTER.validate_python(_roundtrip(encoded)) == turn
        assert turn.model_dump(mode="json")["assistant_message"]["sources"] == sources
        assert all(len(item) == 13 and len(item["excerpt"]) == 240 for item in sources)
        sources.clear()
        assert [s.ref for s in turn.assistant_message.sources] == ["S2", "S1"]
        assert "见材料" not in repr(turn)
        assert "制度.md" not in repr(turn)

    def test_snapshot_requires_exact_public_fields(self) -> None:
        source = _source(1)
        for key in source:
            with pytest.raises(ValidationError):
                SourceSnapshot.model_validate({k: v for k, v in source.items() if k != key})
        for patch in (
            {"artifact": "secret"},
            {"start_line": 1},
            {"end_line": "0"},
            {"start_char": "01"},
            {"end_char": "3"},
            {"excerpt": "x" * 241},
            {"build_id": "bad"},
            {"ref": "S6"},
            {"file_name": "E:/doc.md"},
            {"attempt_count": 1},
        ):
            with pytest.raises(ValidationError):
                SourceSnapshot.model_validate({**source, **patch})

    def test_sources_must_be_unique_and_from_one_build(self) -> None:
        first, second = _source(1), _source(2)
        answer = _completed()["assistant_message"]
        for patch in (
            {"ref": first["ref"]},
            {"chunk_id": first["chunk_id"]},
            {"build_id": "b" * 32},
        ):
            with pytest.raises(ValidationError):
                Message.model_validate({**answer, "sources": [first, {**second, **patch}]})
