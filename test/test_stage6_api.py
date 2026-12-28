"""6.6 离线 HTTP 契约。路由 8，输入和脱敏 6，异常 7，健康与生命周期 3。"""

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import MagicMock, Mock, patch
from uuid import uuid4

import httpx
import httpx2
import pytest
import test_stage3_integration as sdk
import test_stage5b_integration as wire
import test_stage6_repository as records
import test_stage6_runtime as runtime
import test_stage6_service as service
from fastapi import FastAPI
from test_knowledge_search_agent import QUERY
from test_knowledge_search_agent import fx as fx
from test_retrieval_search import _Fixture

from knowledge_base_agent.api import app as api
from knowledge_base_agent.bootstrap.chat_runtime import ChatRuntime, Readiness
from knowledge_base_agent.config.settings import Settings
from knowledge_base_agent.core.exceptions import (
    AgentError,
    ConversationError,
    LLMError,
    RepositoryError,
    RetrievalError,
    ToolError,
)

ROOT = "/api/v1/sessions"
SECRET = "private-input-do-not-log"
Row = dict[str, Any]


def _id() -> str:
    return str(uuid4())


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def reject(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("不应读取本机配置或访问外部网络")

    monkeypatch.setattr(api, "load_settings", reject)
    monkeypatch.setattr(api, "open_chat_runtime", reject)
    for module in (httpx, httpx2):
        monkeypatch.setattr(module.HTTPTransport, "handle_request", reject)
        monkeypatch.setattr(module.AsyncHTTPTransport, "handle_async_request", reject)


def _client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1")


class _Lab(service._Lab):
    def __init__(self) -> None:
        super().__init__()
        self.mongo = MagicMock()
        self.mongo.admin.command.return_value = {"ok": 1}
        self.runtime = ChatRuntime(self.chat, self.mongo, self.check, None)
        self.app = api.create_app(runtime_factory=self.factory)
        self.client = _client(self.app)
        self.one = ROOT + "/" + self.sid
        self.messages = self.one + "/messages"
        self.status = self.one + "/requests/" + self.rid
        self.body: Row = dict(request_id=self.rid, query="你好", allow_remote_context=True)
        self.events: list[str] = []

    @asynccontextmanager
    async def factory(self) -> AsyncIterator[ChatRuntime]:
        self.events.append("start")
        try:
            yield self.runtime
        finally:
            self.events.append("stop")

    async def post(self, **changes: Any) -> httpx.Response:
        return await self.client.post(self.messages, json=self.body | changes)


def _case(fn: Callable[[_Lab], Awaitable[None]]) -> Callable[[], None]:
    """为每个用例开启独立事件循环。ASGITransport 本身不会驱动 lifespan。"""

    async def run() -> None:
        lab = _Lab()
        async with lab.app.router.lifespan_context(lab.app), lab.client:
            await fn(lab)
        assert lab.events == ["start", "stop"]
        assert not hasattr(lab.app.state, "runtime")

    def test() -> None:
        asyncio.run(run())

    test.__name__ = fn.__name__
    return test


def _data(response: httpx.Response, status: int = 200) -> Row:
    assert response.status_code == status, response.text
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["content-type"].startswith("application/json")
    value = response.json()
    assert isinstance(value, dict)
    return value


def _error(
    response: httpx.Response,
    status: int,
    code: str,
    rid: str | None = None,
    action: str = "fix_input",
    cause: str | None = None,
) -> None:
    data = _data(response, status)
    assert set(data) == {"error"}
    detail = data["error"]
    assert detail == dict(
        code=code, request_id=rid, cause_code=cause, message=detail["message"], next_action=action
    )
    assert detail["message"] and SECRET not in response.text and "Traceback" not in response.text


# A：会话、整轮消息及请求状态。
@_case
async def test_create_default_trim_and_replay(lab: _Lab) -> None:
    key = _id()
    first = _data(await lab.client.post(ROOT, json={"creation_id": key}), 201)
    assert set(first) == {"session_id", "created_at", "title"}
    assert first["title"] == "新会话" and first["created_at"].endswith("Z")
    replay = await lab.client.post(ROOT, json={"creation_id": key, "title": " 新会话 "})
    assert _data(replay) == first and replay.headers["idempotent-replayed"] == "true"
    conflict = await lab.client.post(ROOT, json={"creation_id": key, "title": "不同"})
    _error(conflict, 409, "IDEMPOTENCY_CONFLICT")


@_case
async def test_session_detail_and_user_isolation(lab: _Lab) -> None:
    assert _data(await lab.client.get(lab.one)) == {
        "session_id": lab.sid,
        "title": "报销制度",
        "created_at": "2026-12-22T08:00:00.123000Z",
    }
    lab.db.sessions.rows[lab.sid]["user_id"] = "other"
    for url in (lab.one, lab.messages, lab.status):
        _error(
            await lab.client.get(url),
            404,
            "SESSION_NOT_FOUND",
            lab.rid if url == lab.status else None,
        )
    assert not lab.agent.calls


@_case
async def test_session_cursor_same_millisecond_full_last_page(lab: _Lab) -> None:
    ids = [lab.sid]
    for _ in range(3):
        session, _ = lab.repo.create_session(records._session())
        ids.append(session.session_id)
    first = _data(await lab.client.get(ROOT, params={"limit": 2}))
    cursor = first["next_cursor"]
    assert cursor and lab.sid not in cursor
    second = _data(await lab.client.get(ROOT, params={"limit": 2, "cursor": cursor}))
    assert second["next_cursor"] is None
    assert [s["session_id"] for s in first["items"] + second["items"]] == sorted(ids, reverse=True)


@_case
async def test_message_page_keeps_pairs_and_skips_failed_turns(lab: _Lab) -> None:
    assert _data(await lab.client.get(lab.messages)) == {"items": [], "next_before_turn": None}
    for n in range(1, 6):
        p = lab.repo.claim_turn(records._claim(lab.session))
        if n == 2:
            lab.repo.fail_turn(records._failed(p))
        else:
            lab.repo.complete_turn(records._completed(p))
    page = _data(await lab.client.get(lab.messages, params={"limit_turns": 2}))
    assert page["next_before_turn"] == 4
    assert [m["seq"] for m in page["items"]] == [7, 8, 9, 10]
    prior = _data(await lab.client.get(lab.messages, params={"limit_turns": 2, "before_turn": 4}))
    assert prior["next_before_turn"] is None
    assert [m["seq"] for m in prior["items"]] == [1, 2, 5, 6]
    assert [m["role"] for m in prior["items"]] == ["user", "assistant"] * 2
    assert not lab.agent.calls


@_case
async def test_chat_direct_projection_and_idempotent_header(lab: _Lab) -> None:
    first = _data(await lab.post(query="  你好\n"))
    assert set(first) == {
        "session_id",
        "request_id",
        "answer",
        "sources",
        "turn_no",
        "user_message_id",
        "assistant_message_id",
        "user_seq",
        "assistant_seq",
        "completed_at",
    }
    assert first["sources"] == [] and first["answer"] == lab.agent.answer
    assert first["session_id"] == lab.sid and first["request_id"] == lab.rid
    assert (first["turn_no"], first["user_seq"], first["assistant_seq"]) == (1, 1, 2)
    assert first["completed_at"].endswith("Z")
    replay = await lab.post()
    assert _data(replay) == first and replay.headers["idempotent-replayed"] == "true"
    assert len(lab.agent.calls) == 1 and lab.agent.calls[0].query == "你好"


def test_sources_unchanged_in_answer_history_and_status(
    fx: _Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 复用 6.5 的离线资源装配，保留真实 ChatService、图、工具、引用校验和 SDK。
    lab = runtime._Lab(fx, monkeypatch)
    exchange = sdk.install_http_mock(
        monkeypatch, [wire._call(QUERY), wire._reply("有依据 [S2][S1]")], "async"
    )
    app = api.create_app(runtime_factory=lab.start)

    async def run() -> None:
        async with app.router.lifespan_context(app), _client(app) as client:
            session = _data(await client.post(ROOT, json={"creation_id": _id()}), 201)
            one = ROOT + "/" + session["session_id"]
            messages = one + "/messages"
            rid = _id()
            body = {"query": QUERY, "request_id": rid, "allow_remote_context": True}
            result = _data(await client.post(messages, json=body))
            assert result["answer"] == "有依据 [S2][S1]"
            sources = result["sources"]
            assert [s["ref"] for s in sources] == ["S2", "S1"]
            assert [s["document_id"] for s in sources] == [fx.b, fx.a]
            assert all(len(s) == 13 and all(type(v) is str for v in s.values()) for s in sources)
            user, assistant = _data(await client.get(messages))["items"]
            assert (
                set(user)
                == set(assistant)
                == {
                    "message_id",
                    "request_id",
                    "turn_no",
                    "seq",
                    "role",
                    "content",
                    "created_at",
                    "sources",
                }
            )
            assert user["sources"] == [] and assistant["sources"] == sources
            assert user["message_id"] == result["user_message_id"]
            assert assistant["message_id"] == result["assistant_message_id"]
            assert assistant["created_at"] == result["completed_at"]
            assert _data(await client.get(one + "/requests/" + rid)) == dict(
                request_id=rid, status="COMPLETED", turn_no=1, result=result, error_code=None
            )
            assert _data(await client.post(messages, json=body)) == result

    asyncio.run(run())
    assert len(exchange.requests) == 2 and fx.models.queries == [QUERY]
    assert lab.events == ["milvus", "bge", "mongo"]


@_case
async def test_processing_and_failed_status_never_show_half_messages(lab: _Lab) -> None:
    pending = lab.repo.claim_turn(records._claim(lab.session, request_id=lab.rid))
    row = dict(request_id=lab.rid, status="PROCESSING", turn_no=1, result=None, error_code=None)
    assert _data(await lab.client.get(lab.status)) == row
    lab.repo.fail_turn(records._failed(pending))
    assert _data(await lab.client.get(lab.status)) == row | {
        "status": "FAILED",
        "error_code": "LLM_TIMEOUT",
    }
    assert not _data(await lab.client.get(lab.messages))["items"]
    assert not lab.agent.calls


@_case
async def test_only_nine_operations_and_no_documentation_or_redirects(lab: _Lab) -> None:
    paths = lab.app.openapi()["paths"]
    session = ROOT + "/{session_id}"
    messages = session + "/messages"
    assert {(method, path) for path, methods in paths.items() for method in methods} == {
        ("get", "/health/live"),
        ("get", "/health/ready"),
        ("post", ROOT),
        ("get", ROOT),
        ("get", session),
        ("get", messages),
        ("post", messages),
        ("post", messages + "/stream"),
        ("get", session + "/requests/{request_id}"),
    }
    content = paths[messages + "/stream"]["post"]["responses"]["200"]["content"]
    assert set(content) == {"text/event-stream"}
    for url in ("/docs", "/redoc", "/openapi.json", ROOT + "/", "/api/v1/other"):
        _error(await lab.client.get(url), 404, "NOT_FOUND")
    _error(await lab.client.delete(lab.one), 405, "METHOD_NOT_ALLOWED")
    _error(await lab.client.get(lab.status), 404, "REQUEST_NOT_FOUND", lab.rid)
    _error(await lab.client.get(ROOT + "/" + _id()), 404, "SESSION_NOT_FOUND")


# B：输入、脱敏、Host 和内容类型。
@_case
async def test_creation_rejects_extra_fields_invalid_ids_and_titles(lab: _Lab) -> None:
    for extra in (
        {"title": None},
        {"title": "   "},
        {"title": "题" * 81},
        {"title": "a\x00b"},
        {"title": True},
        {"creation_id": _id().replace("-", "")},
        {"creation_id": 123},
        {"user_id": SECRET},
        {"history": [SECRET]},
        {"session_id": _id()},
    ):
        response = await lab.client.post(ROOT, json={"creation_id": _id()} | extra)
        _error(response, 422, "VALIDATION_ERROR")
    assert len(lab.db.sessions.rows) == 1
    value = _data(
        await lab.client.post(ROOT, json={"creation_id": _id(), "title": " " + "题" * 80}), 201
    )
    assert value["title"] == "题" * 80


@_case
async def test_chat_strict_boolean_limits_and_no_client_context(lab: _Lab) -> None:
    for field in (
        "user_id",
        "role",
        "sources",
        "model",
        "history",
        "session_id",
        "provider",
        "api_key",
    ):
        _error(await lab.post(**{field: SECRET}), 422, "VALIDATION_ERROR")
    flags: tuple[object, ...] = ("true", "false", 1, 0, None, [])
    for flag in flags:
        _error(await lab.post(allow_remote_context=flag), 422, "VALIDATION_ERROR")
    for text in ("", " \n", "a\x00b", "字" * 2001, 100, None):
        _error(await lab.post(query=text), 422, "VALIDATION_ERROR")
    assert not lab.db.turns.rows and not lab.agent.calls
    _data(await lab.post(query="字" * 2000))


@_case
async def test_path_and_request_uuid_v4_canonical_only(lab: _Lab) -> None:
    for value in (
        SECRET,
        "0" * 32,
        "00000000-0000-1000-8000-000000000000",
        "AAAA0000-0000-4000-8000-000000000000",
    ):
        _error(await lab.post(request_id=value), 422, "VALIDATION_ERROR")
        _error(await lab.client.get(ROOT + "/" + value), 422, "VALIDATION_ERROR")
        _error(await lab.client.get(lab.one + "/requests/" + value), 422, "VALIDATION_ERROR")
    assert not lab.agent.calls


@_case
async def test_pagination_rejects_invalid_cursor_ranges_and_duplicates(lab: _Lab) -> None:
    for value in ("", "-1", "1.0", "1e0", "00", "02", "0", "101", " 2", "９", "true"):
        _error(await lab.client.get(ROOT, params={"limit": value}), 422, "VALIDATION_ERROR")
    for value in ("!", "", "e30", "A" * 193, "%%%", "W10", "AAAA", "非ASCII"):
        _error(await lab.client.get(ROOT, params={"cursor": value}), 422, "VALIDATION_ERROR")
    for query in (
        "before_turn=0",
        "before_turn=9223372036854775808",
        "limit_turns=51",
        "limit_turns=0",
        "before_turn=1&before_turn=2",
        "limit=1",
        "user_id=" + SECRET,
    ):
        _error(await lab.client.get(lab.messages + "?" + query), 422, "VALIDATION_ERROR")
    _error(await lab.client.get(ROOT + "?limit=1&limit=2"), 422, "VALIDATION_ERROR")
    _data(await lab.client.get(ROOT + "?limit=100"))
    _data(await lab.client.get(lab.messages + "?limit_turns=50&before_turn=9223372036854775807"))


@_case
async def test_json_only_no_duplicate_authorization_or_input_reflection(lab: _Lab) -> None:
    headers = {"Content-Type": "application/json"}
    for content in (
        b"",
        b"\xff",
        b"null",
        b"[]",
        b'{"query":"private-input-do-not-log"',
        json.dumps(lab.body).encode()[:-1] + b',"allow_remote_context":false}',
        json.dumps(lab.body | {"query": "\ud800"}).encode(),
    ):
        _error(
            await lab.client.post(lab.messages, content=content, headers=headers),
            422,
            "VALIDATION_ERROR",
        )
    for media in (None, "text/plain", "application/json; charset=utf-16"):
        _error(
            await lab.client.post(
                lab.messages,
                content=json.dumps(lab.body).encode(),
                headers={"Content-Type": media} if media else {},
            ),
            415,
            "UNSUPPORTED_MEDIA_TYPE",
        )
    _error(await lab.client.request("GET", lab.one, content=SECRET), 422, "VALIDATION_ERROR")
    assert not lab.agent.calls


@_case
async def test_host_restriction_and_no_wildcard_cors(lab: _Lab) -> None:
    for host in ("example.invalid", "localhost.evil", "127.0.0.1:65536", "127.0.0.1@evil", "[::2]"):
        _error(await lab.client.get("/health/live", headers={"Host": host}), 400, "BAD_REQUEST")
    dup = await lab.client.get(
        lab.one, headers=[("Host", "localhost"), ("Host", "example.invalid")]
    )
    _error(dup, 400, "BAD_REQUEST")
    for host in ("127.0.0.1:8000", "localhost", "[::1]:8000"):
        res = await lab.client.get(
            lab.one, headers={"Host": host, "Origin": "https://external.invalid"}
        )
        _data(res)
        assert "access-control-allow-origin" not in res.headers


# C：异常映射，含 6.4 已受理失败和受理前拒绝的不同重试建议。
@_case
async def test_missing_consent_conflict_and_failed_replay(lab: _Lab) -> None:
    denied = await lab.client.post(lab.messages, json={"request_id": lab.rid, "query": "你好"})
    _error(denied, 403, "REMOTE_CONTEXT_DENIED", lab.rid)
    assert not lab.db.turns.rows
    lab.agent.failure = LLMError(SECRET, code="LLM_TIMEOUT")
    _error(await lab.post(), 504, "LLM_TIMEOUT", lab.rid, "check_request")
    _error(await lab.post(), 409, "REQUEST_FAILED", lab.rid, "new_request", "LLM_TIMEOUT")
    _error(await lab.post(query="别的问题"), 409, "IDEMPOTENCY_CONFLICT", lab.rid)
    assert len(lab.agent.calls) == 1


@_case
async def test_real_single_flight_and_capacity_status_codes(lab: _Lab) -> None:
    lab.agent.release.clear()
    active = asyncio.create_task(lab.post())
    second = asyncio.Event()
    lab.check.side_effect = lambda: second.set() if lab.agent.calls else None
    tasks = [active]
    try:
        await asyncio.wait_for(lab.agent.started.wait(), 5)
        _error(await lab.post(), 409, "REQUEST_IN_PROGRESS", lab.rid, "check_request")
        _error(await lab.post(query="不同"), 409, "IDEMPOTENCY_CONFLICT", lab.rid)
        other = _id()
        _error(await lab.post(request_id=other), 409, "SESSION_BUSY", other, "retry_same")
        urls = [
            ROOT + "/" + lab.repo.create_session(records._session())[0].session_id + "/messages"
            for _ in range(2)
        ]
        tasks.append(asyncio.create_task(lab.client.post(urls[0], json=lab.body)))
        await asyncio.wait_for(second.wait(), 5)
        busy = await lab.client.post(urls[1], json=lab.body)
        _error(busy, 429, "CHAT_BUSY", lab.rid, "retry_same")
    finally:
        lab.agent.release.set()
        results = await asyncio.gather(*tasks)
    assert [r.status_code for r in results] == [200, 200] and len(lab.agent.calls) == 2


@_case
async def test_agent_and_tool_output_is_502_not_input_error(lab: _Lab) -> None:
    for failure in (
        ToolError(SECRET, code="INVALID_TOOL_ARGUMENTS"),
        AgentError(SECRET, code="INVALID_TOOL_CALL"),
        AgentError(SECRET, code="AGENT_INVALID_CITATION"),
        AgentError(SECRET, code="AGENT_INVALID_FINAL_RESPONSE"),
        AgentError(SECRET, code="AGENT_SEARCH_REQUIRED"),
        LLMError(SECRET, code="LLM_REQUEST_ERROR"),
        ConversationError(SECRET, code="ANSWER_TOO_LARGE"),
    ):
        code = failure.code
        lab.agent.failure = failure
        rid = _id()
        _error(await lab.post(request_id=rid), 502, code, rid, "new_request")


@_case
async def test_unavailable_and_uncertain_writes_do_not_trigger_retry(lab: _Lab) -> None:
    for code in ("INDEX_NOT_READY", "INDEX_ACTIVE_CHANGED", "UNCALIBRATED", "CALIBRATION_MISMATCH"):
        lab.check.side_effect = RetrievalError(SECRET, code=code)
        _error(await lab.post(), 503, code, lab.rid, "check_service")
    assert not lab.agent.calls and not lab.db.turns.rows
    with patch.object(
        lab.chat, "ask", side_effect=RepositoryError(SECRET, code="MONGO_STATE_UNKNOWN")
    ):
        _error(await lab.post(), 503, "MONGO_STATE_UNKNOWN", lab.rid, "check_request")
    lab.check.side_effect = None
    for code in ("LLM_AUTH_ERROR", "LLM_CONNECTION_ERROR", "SEARCH_FAILED", "SOURCE_STALE"):
        kind = LLMError if code.startswith("LLM_") else ToolError
        lab.agent.failure = kind(SECRET, code=code)
        rid = _id()
        _error(await lab.post(request_id=rid), 503, code, rid, "check_request")


@_case
async def test_rate_limits_and_timeouts_use_original_id(lab: _Lab) -> None:
    for code in ("SEARCH_BUSY", "LLM_RATE_LIMIT", "LLM_TIMEOUT", "SEARCH_TIMEOUT", "CHAT_TIMEOUT"):
        kind = LLMError if code.startswith("LLM_") else ToolError
        lab.agent.failure = kind(SECRET, code=code) if code != "CHAT_TIMEOUT" else TimeoutError()
        status = 429 if code in {"SEARCH_BUSY", "LLM_RATE_LIMIT"} else 504
        rid = _id()
        _error(await lab.post(request_id=rid), status, code, rid, "check_request")
    assert len(lab.agent.calls) == 5


@_case
async def test_wrong_exception_type_state_failure_and_unknown_are_safe(lab: _Lab) -> None:
    for failure in (
        RuntimeError(SECRET),
        AgentError(SECRET, code="VALIDATION_ERROR"),
        ConversationError(SECRET, code=SECRET),
        AgentError(SECRET, code="AGENT_USER_MISMATCH"),
        AgentError(SECRET, code="AGENT_RECURSION_LIMIT_EXCEEDED"),
    ):
        with patch.object(lab.chat, "ask", side_effect=failure):
            _error(await lab.post(), 500, "INTERNAL_ERROR", lab.rid, "check_request")


def test_unexpected_service_error_never_logs_payload_or_traceback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    @_case
    async def run(lab: _Lab) -> None:
        with patch.object(lab.chat, "get_session", side_effect=RuntimeError(SECRET)):
            _error(await lab.client.get(lab.one), 500, "INTERNAL_ERROR", action="none")
        _error(await lab.post(query=SECRET, extra=SECRET), 422, "VALIDATION_ERROR")

    run()
    assert SECRET not in caplog.text
    assert all(
        not rec.exc_info
        for rec in caplog.records
        if rec.name.startswith("knowledge_base_agent.api")
    )


# D：健康检查和真实 FastAPI lifespan。
@_case
async def test_live_is_in_memory_ready_rechecks_without_agent(lab: _Lab) -> None:
    assert _data(await lab.client.get("/health/live")) == {"status": "alive"}
    lab.mongo.admin.command.assert_not_called()
    assert _data(await lab.client.get("/health/ready")) == {
        "sessions_ready": True,
        "chat_ready": True,
        "code": None,
    }
    lab.check.side_effect = RetrievalError(SECRET, code="INDEX_ACTIVE_CHANGED")
    assert _data(await lab.client.get("/health/ready"), 503) == {
        "sessions_ready": True,
        "chat_ready": False,
        "code": "INDEX_ACTIVE_CHANGED",
    }
    with patch.object(lab.runtime, "ready", return_value=Readiness(True, False, SECRET)):
        assert _data(await lab.client.get("/health/ready"), 503)["code"] == "CHAT_NOT_READY"
    lab.mongo.admin.command.return_value = {"ok": 0}
    assert _data(await lab.client.get("/health/ready"), 503) == {
        "sessions_ready": False,
        "chat_ready": False,
        "code": "MONGO_CONNECTION_ERROR",
    }
    assert not lab.agent.calls


def test_factory_defers_loading_and_propagates_startup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings()
    load = Mock(return_value=settings)
    monkeypatch.setattr(api, "load_settings", load)
    lab = _Lab()
    start = Mock(return_value=lab.factory())
    monkeypatch.setattr(api, "open_chat_runtime", start)
    app = api.create_app(allow_remote_context=True)
    load.assert_not_called()
    start.assert_not_called()

    async def run() -> None:
        async with app.router.lifespan_context(app):
            assert app.state.runtime is lab.runtime
            load.assert_called_once_with()
            start.assert_called_once_with(settings, allow_remote_context=True)
        assert not hasattr(app.state, "runtime")
        start.side_effect = RuntimeError("startup")
        with pytest.raises(RuntimeError, match="startup"):
            async with app.router.lifespan_context(app):
                pytest.fail("startup must abort")
        assert not hasattr(app.state, "runtime")

    asyncio.run(run())


def test_local_only_mode_reads_replay_and_releases_on_cancel() -> None:
    async def run() -> None:
        lab = _Lab()
        result = await lab.ask(query="你好")
        lab.runtime = ChatRuntime(
            service.ChatService(lab.repo, user_id=service.USER),
            lab.mongo,
            None,
            "REMOTE_CONTEXT_DENIED",
        )
        async with lab.app.router.lifespan_context(lab.app), lab.client:
            assert _data(await lab.client.get("/health/ready"), 503)["sessions_ready"]
            assert _data(await lab.post())["answer"] == result.turn.assistant_message.content
            rid = _id()
            _error(await lab.post(request_id=rid), 503, "CHAT_NOT_READY", rid, "check_service")
            assert _data(await lab.client.get(lab.messages))["items"]
        assert len(lab.agent.calls) == 1

        live = _Lab()
        live.agent.release.clear()
        async with live.app.router.lifespan_context(live.app), live.client:
            task = asyncio.create_task(live.post())
            await asyncio.wait_for(live.agent.started.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            live.failed("INTERRUPTED")
            assert (await live.runtime.ready()).chat_ready
        assert live.events == ["start", "stop"]

    asyncio.run(run())
