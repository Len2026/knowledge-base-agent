"""7.2e 路由、受理前后边界及 JSON/SSE 共享轮次，离线 ASGI。"""

import asyncio
import json
from unittest.mock import patch

import httpx
from pymongo.errors import ConnectionFailure
from test_stage6_api import ROOT, SECRET, Row, _case, _data, _error, _id, _Lab
from test_stage6_api import _offline as _offline
from test_stage6_integration import _create, _url
from test_stage6_models import _source
from test_stage6_service import USER

from knowledge_base_agent.agent.progress import SearchStep, report_search
from knowledge_base_agent.agent.protocol import AgentContext, AgentResult
from knowledge_base_agent.bootstrap.chat_runtime import ChatRuntime
from knowledge_base_agent.conversations.service import ChatService
from knowledge_base_agent.core.exceptions import LLMError, RetrievalError

Events = list[tuple[str, Row]]


def _events(response: httpx.Response) -> Events:
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/event-stream; charset=utf-8"
    assert response.headers["cache-control"] == "no-store"
    assert "content-length" not in response.headers
    text = response.content.decode("utf-8")
    assert text.endswith("\n\n")
    result: Events = []
    for raw in text[:-2].split("\n\n"):
        if raw.startswith(":"):
            continue
        name, data = raw.split("\n")
        assert name.startswith("event: ") and data.startswith("data: ")
        payload = json.loads(data[6:])
        assert payload["v"] == 1 and payload["seq"] == len(result) + 1
        if result:
            for key in ("session_id", "request_id"):
                assert payload[key] == result[0][1][key]
        result.append((name[7:], payload))
    assert result[0][0] == "start" and result[-1][0] in ("completed", "error")
    assert all(n in ("tool_start", "tool_end", "delta") for n, _ in result[1:-1])
    return result


async def _stream(lab: _Lab, **changes: object) -> httpx.Response:
    return await lab.client.post(lab.messages + "/stream", json=lab.body | changes)


def _replayed(response: httpx.Response, expected: Row) -> None:
    assert response.headers["idempotent-replayed"] == "true"
    first, last = _events(response)
    assert first[1]["replayed"] is True and first[1]["turn_no"] == expected["turn_no"]
    assert last[0] == "completed" and last[1]["result"] == expected


def _local(lab: _Lab) -> None:
    lab.app.state.runtime = ChatRuntime(
        ChatService(lab.repo, user_id=USER), lab.mongo, None, "REMOTE_CONTEXT_DENIED"
    )


@_case
async def test_post_only_host_path_and_query(lab: _Lab) -> None:
    url = lab.messages + "/stream"
    _error(await lab.client.get(url), 405, "METHOD_NOT_ALLOWED")
    _error(await lab.client.post(url + "/", json=lab.body), 404, "NOT_FOUND")
    _error(await lab.client.post(url + "?stream=true", json=lab.body), 422, "VALIDATION_ERROR")
    _error(
        await lab.client.post(url, json=lab.body, headers={"Host": "external.invalid"}),
        400,
        "BAD_REQUEST",
    )
    _error(
        await lab.client.post(ROOT + "/bad/messages/stream", json=lab.body), 422, "VALIDATION_ERROR"
    )
    assert not lab.db.turns.rows


@_case
async def test_media_duplicate_consent_and_malformed_utf8(lab: _Lab) -> None:
    url = lab.messages + "/stream"
    raw = json.dumps(lab.body).encode()
    for data in (raw[:-1] + b',"allow_remote_context":false}', b"\xff"):
        _error(
            await lab.client.post(url, content=data, headers={"Content-Type": "application/json"}),
            422,
            "VALIDATION_ERROR",
        )
    _error(
        await lab.client.post(url, content=raw, headers={"Content-Type": "text/plain"}),
        415,
        "UNSUPPORTED_MEDIA_TYPE",
    )
    assert not lab.agent.calls


@_case
async def test_strict_body_and_no_client_policy_override(lab: _Lab) -> None:
    extra: Row
    for extra in (
        {"query": " "},
        {"query": "字" * 2001},
        {"request_id": "bad"},
        {"allow_remote_context": 1},
        {"history": [SECRET]},
        {"require_search": False},
        {"sources": []},
        {"user_id": SECRET},
    ):
        _error(await _stream(lab, **extra), 422, "VALIDATION_ERROR")
    assert not lab.db.turns.rows and not lab.agent.calls


@_case
async def test_both_consent_gates_and_user_scope(lab: _Lab) -> None:
    _error(await _stream(lab, allow_remote_context=False), 403, "REMOTE_CONTEXT_DENIED", lab.rid)
    _local(lab)
    _error(await _stream(lab), 503, "CHAT_NOT_READY", lab.rid, "check_service")
    lab.app.state.runtime = lab.runtime
    lab.db.sessions.rows[lab.sid]["user_id"] = "other"
    _error(await _stream(lab), 404, "SESSION_NOT_FOUND", lab.rid)
    assert not lab.agent.calls and not lab.db.turns.rows


@_case
async def test_preflight_returns_json_and_does_not_claim(lab: _Lab) -> None:
    lab.check.side_effect = RetrievalError(SECRET, code="INDEX_ACTIVE_CHANGED")
    _error(await _stream(lab), 503, "INDEX_ACTIVE_CHANGED", lab.rid, "check_service")
    _error(await lab.client.get(lab.status), 404, "REQUEST_NOT_FOUND", lab.rid)
    assert not lab.agent.calls


@_case
async def test_accepted_timeout_has_one_safe_error_and_no_partial_history(lab: _Lab) -> None:
    lab.agent.failure = LLMError(SECRET, code="LLM_TIMEOUT")
    response = await _stream(lab)
    first, last = _events(response)
    assert not first[1]["replayed"] and last[0] == "error" and SECRET not in response.text
    assert last[1]["http_status"] == 504 and last[1]["error"]["code"] == "LLM_TIMEOUT"
    lab.failed("LLM_TIMEOUT")
    assert not _data(await lab.client.get(lab.messages))["items"]
    _error(await lab.post(), 409, "REQUEST_FAILED", lab.rid, "new_request", "LLM_TIMEOUT")
    _error(await _stream(lab), 409, "REQUEST_FAILED", lab.rid, "new_request", "LLM_TIMEOUT")


@_case
async def test_unknown_commit_requires_status_without_answer(lab: _Lab) -> None:
    def drop() -> None:
        raise ConnectionFailure(SECRET)

    lab.db.turns.before_replace = drop
    response = await _stream(lab)
    _, last = _events(response)
    assert last[0] == "error" and last[1]["error"]["code"] == "MONGO_STATE_UNKNOWN"
    assert last[1]["error"]["next_action"] == "check_request"
    assert lab.agent.answer not in response.text and SECRET not in response.text
    assert _data(await lab.client.get(lab.status))["status"] == "PROCESSING"


@_case
async def test_legacy_direct_chunk_boundaries_and_injection(lab: _Lab) -> None:
    lab.runtime.require_search = False
    lab.agent.answer = "汉" * 127 + "🙂\n\nevent: error\ndata: {}\n" + "文" * 130
    response = await _stream(lab)
    assert "idempotent-replayed" not in response.headers
    events = _events(response)
    assert [n for n, _ in events] == ["start", "delta", "delta", "delta", "completed"]
    assert "".join(d["text"] for _, d in events[1:-1]) == lab.agent.answer
    assert events[-1][1]["result"]["answer"] == lab.agent.answer


@_case
async def test_cited_snapshot_equals_status_and_paired_history(lab: _Lab) -> None:
    lab.agent.answer = "引用 [S2][S1]"
    lab.agent.sources = [_source(2), _source(1)]
    run = lab.agent.run

    async def hit(ctx: AgentContext) -> AgentResult:
        report_search(SearchStep.START)
        report_search(SearchStep.HITS)
        return await run(ctx)

    with patch.object(lab.agent, "run", hit):
        events = _events(await _stream(lab))
    assert [n for n, _ in events] == ["start", "tool_start", "tool_end", "delta", "completed"]
    result = events[-1][1]["result"]
    assert result == _data(await lab.client.get(lab.status))["result"]
    assert result["session_id"] == lab.sid and result["request_id"] == lab.rid
    user, answer = _data(await lab.client.get(lab.messages))["items"]
    assert user["message_id"] == result["user_message_id"]
    assert answer["content"] == result["answer"] == events[3][1]["text"]
    assert answer["sources"] == result["sources"] == lab.agent.sources


@_case
async def test_json_to_stream_replay_on_read_only_restart(lab: _Lab) -> None:
    result = _data(await lab.post())
    _local(lab)
    _error(await _stream(lab, allow_remote_context=False), 403, "REMOTE_CONTEXT_DENIED", lab.rid)
    _replayed(await _stream(lab), result)
    _error(await _stream(lab, query="不同"), 409, "IDEMPOTENCY_CONFLICT", lab.rid)
    assert len(lab.agent.calls) == 1


@_case
async def test_stream_to_json_replay_and_conflict(lab: _Lab) -> None:
    lab.runtime.require_search = False
    result = _events(await _stream(lab))[-1][1]["result"]
    reply = await lab.post()
    assert _data(reply) == result and reply.headers["idempotent-replayed"] == "true"
    _error(await lab.post(query="不同"), 409, "IDEMPOTENCY_CONFLICT", lab.rid)
    _replayed(await _stream(lab), result)
    assert len(lab.agent.calls) == len(lab.db.turns.rows) == 1


async def _race(lab: _Lab, *, stream_first: bool) -> None:
    lab.runtime.require_search = False
    lab.agent.release.clear()
    active = asyncio.create_task(_stream(lab) if stream_first else lab.post())

    async def second(**changes: object) -> httpx.Response:
        return await lab.post(**changes) if stream_first else await _stream(lab, **changes)

    try:
        await asyncio.wait_for(lab.agent.started.wait(), 5)
        _error(await second(), 409, "REQUEST_IN_PROGRESS", lab.rid, "check_request")
        _error(await second(query="不同"), 409, "IDEMPOTENCY_CONFLICT", lab.rid)
        other = _id()
        _error(await second(request_id=other), 409, "SESSION_BUSY", other, "retry_same")
    finally:
        lab.agent.release.set()
        response = await active
    assert response.status_code == 200 and len(lab.agent.calls) == 1


@_case
async def test_stream_owner_blocks_json(lab: _Lab) -> None:
    await _race(lab, stream_first=True)


@_case
async def test_json_owner_blocks_stream(lab: _Lab) -> None:
    await _race(lab, stream_first=False)


@_case
async def test_shared_capacity_allows_completed_replay(lab: _Lab) -> None:
    saved = _data(await lab.post())
    lab.runtime.require_search = False
    urls = [_url(await _create(lab.client)) for _ in range(3)]
    lab.agent.release.clear()
    both = asyncio.Event()
    lab.check.side_effect = lambda: both.set() if lab.check.await_count >= 3 else None
    tasks = [
        asyncio.create_task(lab.client.post(url, json=lab.body))
        for url in (urls[0], urls[1] + "/stream")
    ]
    try:
        await asyncio.wait_for(both.wait(), 5)
        for suffix in ("", "/stream"):
            _error(
                await lab.client.post(urls[2] + suffix, json=lab.body),
                429,
                "CHAT_BUSY",
                lab.rid,
                "retry_same",
            )
        _replayed(await _stream(lab), saved)
    finally:
        lab.agent.release.set()
        results = await asyncio.gather(*tasks)
    assert all(r.status_code == 200 for r in results) and len(lab.agent.calls) == 3
