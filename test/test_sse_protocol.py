"""7.2a 协议回归：事件顺序、分片编码、安全与快照各 4 项。"""

import codecs
import json
from typing import Any, cast
from uuid import uuid4

import pytest
from pydantic import ValidationError
from test_stage6_models import _completed, _source

from knowledge_base_agent.agent.prompts import INSUFFICIENT
from knowledge_base_agent.api.schemas import ChatOut
from knowledge_base_agent.api.sse import HEARTBEAT, MEDIA_TYPE, StreamFrames, StreamProtocolError
from knowledge_base_agent.api.stream_schemas import (
    CompletedData,
    DeltaData,
    StartData,
    ToolEndData,
    ToolOutcome,
    ToolStartData,
)
from knowledge_base_agent.conversations.models import CompletedTurn
from knowledge_base_agent.conversations.service import ChatResult
from knowledge_base_agent.core.exceptions import AgentError, RepositoryError, ToolError

Row = dict[str, Any]
SECRET = "DO_NOT_SEND_PRIVATE_TEXT"


def _result(answer: str, *refs: int, replayed: bool = False) -> ChatResult:
    row = _completed()
    row["assistant_message"].update(content=answer, sources=[_source(n) for n in refs])
    return ChatResult(CompletedTurn.model_validate(row), replayed)


def _stream(result: ChatResult, *, required: bool = True) -> StreamFrames:
    turn = result.turn
    return StreamFrames(
        turn.session_id,
        turn.request_id,
        turn.turn_no,
        replayed=result.replayed,
        require_search=required,
    )


def _read(frame: bytes) -> tuple[str, Row]:
    event, data, empty, end = frame.decode("utf-8").split("\n")
    assert event.startswith("event: ") and data.startswith("data: ")
    assert empty == end == "" and "\r" not in data
    return event[7:], json.loads(data[6:])


def _texts(result: ChatResult, *, searched: bool = False) -> list[str]:
    stream = _stream(result, required=searched)
    stream.start()
    if searched:
        stream.tool_start()
        stream.tool_end("hits")
    frames = [_read(raw) for raw in stream.complete(result)]
    assert frames[-1][0] == "completed" and len(frames) >= 2
    assert all(name == "delta" for name, _ in frames[:-1])
    texts = [row["text"] for _, row in frames[:-1]]
    assert all(1 <= len(text) <= 128 for text in texts)
    assert (
        "".join(texts) == frames[-1][1]["result"]["answer"] == result.turn.assistant_message.content
    )
    assert frames[-1][1]["seq"] == len(texts) + (4 if searched else 2)
    return texts


class TestSequence:
    def test_hit_sequence_and_exact_snapshot(self) -> None:
        result = _result("甲 [S2] 乙 [S1][S2]", 2, 1)
        stream = _stream(result)
        wire = [
            stream.start(),
            stream.tool_start(),
            stream.tool_end("hits"),
            *stream.complete(result),
        ]
        frames = [_read(frame) for frame in wire]
        assert [name for name, _ in frames] == [
            "start",
            "tool_start",
            "tool_end",
            "delta",
            "completed",
        ]
        rows = [data for _, data in frames]
        out = ChatOut.from_turn(result.turn).model_dump(mode="json")
        for seq, row in enumerate(rows, 1):
            assert row.pop("v") == 1 and row.pop("seq") == seq
            assert row.pop("session_id") == out["session_id"]
            assert row.pop("request_id") == out["request_id"]
        assert rows == [
            {"turn_no": 3, "replayed": False},
            {"name": "knowledge_search"},
            {"name": "knowledge_search", "outcome": "hits"},
            {"text": out["answer"]},
            {"result": out},
        ]
        assert [s["ref"] for s in out["sources"]] == ["S2", "S1"]
        assert all(len(s) == 13 and s["start_char"] == "0" for s in out["sources"])
        assert out["user_seq"] == 5 and out["assistant_seq"] == 6

    def test_both_abstentions_and_legacy_direct(self) -> None:
        result = _result(INSUFFICIENT)
        for outcome in ("hits", "no_evidence"):
            stream = _stream(result)
            stream.start()
            stream.tool_start()
            _, progress = _read(stream.tool_end(outcome))
            delta, final = map(_read, stream.complete(result))
            assert progress["outcome"] == outcome
            assert delta[1]["text"] == final[1]["result"]["answer"] == INSUFFICIENT
            assert final[1]["result"]["sources"] == []
        assert _texts(_result("你好")) == ["你好"]

    def test_replay_resets_seq_and_preserves_old_snapshot(self) -> None:
        for result in (_result("旧直答", replayed=True), _result("旧来源 [S1]", 1, replayed=True)):
            stream = _stream(result)
            name, start = _read(stream.start())
            assert name == "start" and start["replayed"] is True and start["seq"] == 1
            with pytest.raises(StreamProtocolError):
                stream.tool_start()
            with pytest.raises(StreamProtocolError):
                stream.error(RuntimeError(SECRET))
            (only,) = stream.complete(result)
            event, end = _read(only)
            assert event == "completed" and end["seq"] == 2
            assert end["result"] == ChatOut.from_turn(result.turn).model_dump(mode="json")

    def test_order_and_single_terminal_even_if_reader_stops(self) -> None:
        result = _result("答 [S1]", 1)
        stream = _stream(result)
        with pytest.raises(StreamProtocolError):
            stream.tool_start()
        with pytest.raises(StreamProtocolError):
            stream.error(RuntimeError())
        stream.start()
        with pytest.raises(StreamProtocolError):
            stream.start()
        with pytest.raises(StreamProtocolError):
            stream.tool_end("hits")
        stream.tool_start()
        with pytest.raises(StreamProtocolError):
            stream.complete(result)
        with pytest.raises(StreamProtocolError):
            stream.tool_start()
        stream.tool_end("hits")
        with pytest.raises(StreamProtocolError):
            stream.tool_end("hits")
        pending = stream.complete(result)
        assert _read(next(pending))[0] == "delta"
        with pytest.raises(StreamProtocolError):
            stream.error(RuntimeError())
        with pytest.raises(StreamProtocolError):
            stream.complete(result)
        assert _read(next(pending))[0] == "completed"


class TestEncoding:
    def test_codepoints_exact_limits_and_whitespace(self) -> None:
        for length in (1, 127, 128, 129, 256, 257):
            text = "🦉" * length
            assert _texts(_result(text)) == [text[i : i + 128] for i in range(0, length, 128)]
        assert _texts(_result(" " * 128 + "甲\n")) == [" " * 128, "甲\n"]
        assert _texts(_result("中" * 128 + "\r\n "))[-1] == "\r\n "

    def test_every_citation_and_boundary(self) -> None:
        for index in range(1, 6):
            ref = f"[S{index}]"
            for start in range(123, 130):
                answer = "字" * start + ref * 2 + "。\n"
                parts = _texts(_result(answer, index), searched=True)
                assert sum(part.count(ref) for part in parts) == 2
        parts = _texts(
            _result("字" * 127 + "[S1][S2]" + "字" * 119 + "[S3]", 1, 2, 3), searched=True
        )
        assert [s[:4] for s in parts[1:]] == ["[S1]", "[S3]"]

    def test_line_injection_and_control_characters(self) -> None:
        text = '中\r\n\nevent: error\ndata: {"v":2}\rretry: 0\nid: 1\n\n:\t\x01\x85\u2028\u2029"\\'
        result = _result(text)
        stream = _stream(result, required=False)
        wire = [stream.start(), *stream.complete(result)]
        assert all(len(frame.decode().splitlines()) == 3 for frame in wire)
        assert [name for name, _ in map(_read, wire)] == ["start", "delta", "completed"]
        assert _read(wire[1])[1]["text"] == _read(wire[2])[1]["result"]["answer"] == text

    def test_heartbeat_and_fragmented_utf8(self) -> None:
        result = _result("中文🦉")
        stream = _stream(result, required=False)
        assert MEDIA_TYPE == "text/event-stream; charset=utf-8"
        assert HEARTBEAT == b": ping\n\n"
        raw = stream.start() + HEARTBEAT + b"".join(stream.complete(result))
        assert "中文🦉".encode() in raw
        decoder = codecs.getincrementaldecoder("utf-8")()
        text = "".join(decoder.decode(bytes([b])) for b in raw) + decoder.decode(b"", final=True)
        events = [part for part in text.split("\n\n") if part and not part.startswith(":")]
        assert [_read((part + "\n\n").encode())[1]["seq"] for part in events] == [1, 2, 3]


class TestSafety:
    def test_strict_whitelists_and_hidden_fields(self) -> None:
        result = _result(SECRET)
        first = _read(_stream(result).start())[1]
        for bad in (
            {"v": True},
            {"seq": 2},
            {"turn_no": 0},
            {"replayed": 1},
            {"session_id": uuid4().hex},
            {"request_id": str(uuid4()).upper() + "!"},
            {"query": SECRET},
        ):
            with pytest.raises(ValidationError) as err:
                StartData.model_validate(first | bad)
            assert SECRET not in str(err.value)
        data = dict(session_id=result.turn.session_id, request_id=result.turn.request_id, seq=2)
        for key in (
            "query",
            "args",
            "sources",
            "artifact",
            "user_id",
            "tool_call_id",
            "event",
            "name",
        ):
            with pytest.raises(ValidationError):
                ToolStartData.model_validate(data | {key: SECRET})
        with pytest.raises(ValidationError):
            ToolEndData.model_validate(data | {"outcome": SECRET})
        for text in ("", "字" * 129, True):
            with pytest.raises(ValidationError):
                DeltaData.model_validate(data | {"text": text})
        assert SECRET not in repr(DeltaData.model_validate(data | {"text": SECRET}))
        assert SECRET not in repr(
            CompletedData.model_validate(data | {"result": ChatOut.from_turn(result.turn)})
        )

    def test_errors_have_no_body_and_no_exception_text(self) -> None:
        result = _result(SECRET)
        for step, exc, status, code, action in [
            (
                0,
                AgentError(SECRET, code="AGENT_SEARCH_REQUIRED"),
                502,
                "AGENT_SEARCH_REQUIRED",
                "new_request",
            ),
            (
                1,
                ToolError(SECRET, code="TOOL_EXECUTION_ERROR"),
                502,
                "TOOL_EXECUTION_ERROR",
                "new_request",
            ),
            (
                2,
                AgentError(SECRET, code="AGENT_INVALID_CITATION"),
                502,
                "AGENT_INVALID_CITATION",
                "new_request",
            ),
            (
                2,
                RepositoryError(SECRET, code="MONGO_STATE_UNKNOWN"),
                503,
                "MONGO_STATE_UNKNOWN",
                "check_request",
            ),
            (0, AgentError(SECRET, code=SECRET), 500, "INTERNAL_ERROR", "check_request"),
            (0, RuntimeError(SECRET), 500, "INTERNAL_ERROR", "check_request"),
        ]:
            stream = _stream(result)
            frames = [stream.start()]
            if step >= 1:
                frames.append(stream.tool_start())
            if step >= 2:
                frames.append(stream.tool_end("hits"))
            frames.append(stream.error(exc))
            raw = b"".join(frames)
            assert all(
                token not in raw
                for token in (
                    SECRET.encode(),
                    b"event: delta",
                    b"event: completed",
                    b'"answer"',
                    b'"sources"',
                )
            )
            name, data = _read(frames[-1])
            assert name == "error" and data["seq"] == step + 2 and data["http_status"] == status
            detail = data["error"]
            assert detail["request_id"] == result.turn.request_id
            assert (detail["code"], detail["next_action"], detail["cause_code"]) == (
                code,
                action,
                None,
            )
            with pytest.raises(StreamProtocolError):
                stream.error(exc)
            with pytest.raises(StreamProtocolError):
                stream.complete(result)

    def test_mixed_identity_or_bad_evidence_fails_before_delta(self) -> None:
        valid = _result("甲 [S1]", 1)
        t = valid.turn
        for other in (
            StreamFrames(str(uuid4()), t.request_id, t.turn_no, replayed=True),
            StreamFrames(t.session_id, str(uuid4()), t.turn_no, replayed=True),
            StreamFrames(t.session_id, t.request_id, t.turn_no + 1, replayed=True),
        ):
            other.start()
            with pytest.raises(StreamProtocolError):
                other.complete(ChatResult(t, True))
        stream = _stream(valid)
        stream.start()
        with pytest.raises(StreamProtocolError):
            stream.complete(ChatResult(t, True))
        cases: list[tuple[ChatResult, ToolOutcome | None]] = [
            (_result(SECRET), None),
            (_result(SECRET), "no_evidence"),
            (_result(SECRET), "hits"),
            (_result(INSUFFICIENT, 1), "hits"),
            (_result("错序 [S1][S2]", 2, 1), "hits"),
        ]
        for bad, outcome in cases:
            stream = _stream(bad)
            stream.start()
            if outcome:
                stream.tool_start()
                stream.tool_end(outcome)
            with pytest.raises(StreamProtocolError):
                stream.complete(bad)
        stream = _stream(valid)
        stream.start()
        with pytest.raises(StreamProtocolError):
            stream.complete(cast(ChatResult, t))
        # model_copy(update=...) 可跳过 Pydantic 构造校验，编码前应重验整轮。
        tampered = t.model_copy(update={"assistant_message": t.user_message})
        stream = _stream(valid)
        stream.start()
        stream.tool_start()
        stream.tool_end("hits")
        with pytest.raises(ValidationError):
            stream.complete(ChatResult(tampered, False))

    def test_final_encoding_failure_cannot_emit_delta(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = _result(SECRET * 500)
        stream = _stream(result, required=False)
        stream.start()
        encoded: list[str] = []

        def broken(self: CompletedData) -> str:
            encoded.append("completed")
            raise ValueError("encoding failed")

        def unexpected(self: DeltaData) -> str:
            pytest.fail("终帧验证前不能生成正文")

        monkeypatch.setattr(CompletedData, "model_dump_json", broken)
        monkeypatch.setattr(DeltaData, "model_dump_json", unexpected)
        with pytest.raises(ValueError, match="encoding failed"):
            stream.complete(result)
        assert encoded == ["completed"]
        with pytest.raises(StreamProtocolError):
            stream.error(RuntimeError())
