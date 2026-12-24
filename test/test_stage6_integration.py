"""6.8 端到端离线验收。多轮与重启 4，图和引用 5，并发与故障 4，授权与 Windows 3。"""

import asyncio
import json
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import httpx
import httpx2
import pytest
import test_stage3_integration as sdk
import test_stage5b_integration as wire
import test_stage6_runtime as runtime
from pymongo.errors import ConnectionFailure
from test_knowledge_search_agent import QUERY, USER
from test_knowledge_search_agent import fx as fx
from test_retrieval_search import _Fixture
from test_stage3_integration import block_network as block_network
from test_stage6_api import ROOT, SECRET, _data, _error

from knowledge_base_agent.agent.prompts import INSUFFICIENT
from knowledge_base_agent.api.app import create_app
from knowledge_base_agent.bootstrap import retrieval_agent as boot
from knowledge_base_agent.conversations.repository import MongoConversationRepository
from scripts import recover_chat

Row = dict[str, Any]


def _id() -> str:
    return str(uuid4())


def _body(query: str) -> Row:
    return dict(query=query, request_id=_id(), allow_remote_context=True)


async def _create(http: httpx.AsyncClient, key: str | None = None) -> str:
    result = _data(await http.post(ROOT, json={"creation_id": key or _id()}), 201)
    return str(result["session_id"])


def _url(sid: str) -> str:
    return f"{ROOT}/{sid}/messages"


async def _ask(http: httpx.AsyncClient, sid: str, body: Row) -> Row:
    result = _data(await http.post(_url(sid), json=body))
    assert (result["session_id"], result["request_id"]) == (sid, body["request_id"])
    return result


async def _status(http: httpx.AsyncClient, sid: str, body: Row) -> Row:
    return _data(await http.get(f"{ROOT}/{sid}/requests/{body['request_id']}"))


class _Flow:
    """所有请求都经真实 lifespan、API、服务和仓储，SDK 报文只在传输边界替换。"""

    def __init__(self, data: _Fixture, patch: pytest.MonkeyPatch) -> None:
        self.patch = patch
        for key in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
            patch.setenv(key, "false")
        self.lab = runtime._Lab(data, patch)
        self.sdk = sdk.install_http_mock(patch, [], "async")
        self.arrivals: asyncio.Queue[None] = asyncio.Queue()
        self.release = asyncio.Event()
        self.release.set()
        send = httpx2.AsyncClient.send

        async def controlled(
            client: httpx2.AsyncClient, request: httpx2.Request, *args: Any, **kwargs: Any
        ) -> httpx2.Response:
            if not self.release.is_set():
                self.arrivals.put_nowait(None)
                await asyncio.wait_for(self.release.wait(), 15)
            return await send(client, request, *args, **kwargs)

        patch.setattr(httpx2.AsyncClient, "send", controlled)

    def reply(self, *replies: sdk.MockReply) -> None:
        self.sdk.replies.extend(replies)

    def messages(self, index: int = -1) -> list[Row]:
        return [
            sdk.require_object(m)
            for m in sdk.require_array(self.sdk.requests[index].payload["messages"])
        ]

    @asynccontextmanager
    async def open(self, *, allowed: bool = True) -> AsyncIterator[httpx.AsyncClient]:
        app = create_app(self.lab.cfg, allow_remote_context=allowed)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1", trust_env=False
            ) as http,
        ):
            yield http
        assert not hasattr(app.state, "runtime") and http.is_closed


def _case(fn: Callable[[_Flow], Awaitable[None]]) -> Callable[[_Fixture, pytest.MonkeyPatch], None]:
    def run(fx: _Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
        async def scenario() -> None:
            flow = _Flow(fx, monkeypatch)
            await fn(flow)
            assert len(flow.sdk.requests) == len(flow.sdk.replies)
            assert all(c.root_async_client.is_closed() for c in flow.lab.clients)

        asyncio.run(scenario())

    run.__name__ = fn.__name__
    return run


# A. 验证重建应用后的持久化结果，并直接检查 SDK 收到的历史。
@_case
async def test_restart_creation_cursor_and_local_replay(flow: _Flow) -> None:
    flow.reply(wire._reply("第一轮"))
    creation, body = _id(), _body("开始")
    async with flow.open() as http:
        sid = await _create(http, creation)
        other = await _create(http)
        first = await _ask(http, sid, body)
        page = _data(await http.get(ROOT, params={"limit": 1}))
    async with flow.open(allowed=False) as http:
        assert _data(await http.get("/health/live")) == {"status": "alive"}
        assert _data(await http.get("/health/ready"), 503)["sessions_ready"]
        second = _data(await http.get(ROOT, params={"limit": 1, "cursor": page["next_cursor"]}))
        assert {p["items"][0]["session_id"] for p in (page, second)} == {sid, other}
        assert second["next_cursor"] is None
        res = await http.post(ROOT, json={"creation_id": creation})
        assert _data(res) == _data(await http.get(f"{ROOT}/{sid}"))
        assert res.headers["idempotent-replayed"] == "true"
        replay = await http.post(_url(sid), json=body)
        assert replay.headers["idempotent-replayed"] == "true" and _data(replay) == first
        assert (await _status(http, sid, body))["result"] == first
    assert flow.lab.events == ["milvus", "bge", "mongo", "mongo"]


@_case
async def test_six_pairs_survive_restart_and_page_without_overlap(flow: _Flow) -> None:
    flow.reply(*(wire._reply(f"答{i}") for i in range(8)))
    async with flow.open() as http:
        sid = await _create(http)
        for i in range(7):
            assert (await _ask(http, sid, _body(f"问{i}")))["turn_no"] == i + 1
    async with flow.open() as http:
        await _ask(http, sid, _body("问7"))
        expected = [s for i in range(1, 7) for s in (f"问{i}", f"答{i}")]
        assert [m["content"] for m in flow.messages()[1:]] == [*expected, "问7"]
        params = {"limit_turns": 4}
        recent = _data(await http.get(_url(sid), params=params))
        older = _data(
            await http.get(_url(sid), params=params | {"before_turn": recent["next_before_turn"]})
        )
        assert older["next_before_turn"] is None
        items = older["items"] + recent["items"]
        assert [m["seq"] for m in items] == list(range(1, 17))
        assert len({m["message_id"] for m in items}) == 16


@_case
async def test_unicode_budget_exact_then_stop_at_first_overflow(flow: _Flow) -> None:
    answer = "📘" * 5999
    flow.reply(wire._reply(answer), wire._reply("短"), wire._reply("末"))
    async with flow.open() as http:
        sid = await _create(http)
        for query in ("甲", "乙", "丙"):
            await _ask(http, sid, _body(query))
        assert [m["content"] for m in flow.messages(1)[1:]] == ["甲", answer, "乙"]
        assert [m["content"] for m in flow.messages(2)[1:]] == ["乙", "短", "丙"]
        assert _data(await http.get(_url(sid)))["items"][1]["content"] == answer


@_case
async def test_same_keys_are_scoped_by_session_and_configured_owner(flow: _Flow) -> None:
    flow.reply(wire._reply("一"), wire._reply("二"))
    key, body = _id(), _body("同一问题")
    async with flow.open() as http:
        sid = await _create(http, key)
        other = await _create(http)
        assert (await _ask(http, sid, body))["answer"] == "一"
        assert (await _ask(http, other, body))["answer"] == "二"
        assert len(flow.messages()) == 2
    cfg = flow.lab.cfg
    flow.lab.cfg = cfg.model_copy(
        update={"app": cfg.app.model_copy(update={"default_user_id": "other"})}
    )
    async with flow.open(allowed=False) as http:
        assert not _data(await http.get(ROOT))["items"]
        assert await _create(http, key) != sid
        for path in (f"{ROOT}/{sid}", _url(sid)):
            _error(await http.get(path), 404, "SESSION_NOT_FOUND")
        rid = body["request_id"]
        status = await http.get(f"{ROOT}/{sid}/requests/{rid}")
        _error(status, 404, "SESSION_NOT_FOUND", rid)


# B. 从 SDK 的真实工具调用报文到 HTTP 来源快照。
@_case
async def test_tool_order_and_exact_public_sources_after_restart(flow: _Flow) -> None:
    flow.reply(wire._call(QUERY), wire._reply("橙色 [S2]，蓝色 [S1]，再见 [S2]"))
    body = _body(QUERY)
    async with flow.open() as http:
        sid = await _create(http)
        result = await _ask(http, sid, body)
        assert [m["role"] for m in flow.messages()] == ["system", "user", "assistant", "tool"]
        assert flow.lab.data.models.queries == [QUERY]
        sources = result["sources"]
        assert [s["ref"] for s in sources] == ["S2", "S1"]
        assert [s["document_id"] for s in sources] == [flow.lab.data.b, flow.lab.data.a]
        for s in sources:
            assert len(s) == 13 and s["build_id"] == flow.lab.data.info["build_id"]
            doc = flow.lab.data.case.source.docs[s["document_id"]]
            assert s["excerpt"] == doc.text[int(s["start_char"]) : int(s["end_char"])][:240]
    async with flow.open(allowed=False) as http:
        assert await _ask(http, sid, body) == result
        items = _data(await http.get(_url(sid)))["items"]
        assert items[0]["sources"] == [] and items[1]["sources"] == sources
        assert items[1]["message_id"] == result["assistant_message_id"]


@_case
async def test_followup_with_reused_call_id_uses_only_fresh_evidence(flow: _Flow) -> None:
    flow.reply(
        wire._call(QUERY),
        wire._reply("蓝色 [S1]"),
        wire._call("橙色编号"),
        wire._reply("橙色 [S1]"),
    )
    async with flow.open() as http:
        sid = await _create(http)
        first = await _ask(http, sid, _body(QUERY))
        flow.lab.data.rows[:] = [
            r for r in flow.lab.data.rows if r["document_id"] == flow.lab.data.b
        ]
        second = await _ask(http, sid, _body("另一个呢"))
        assert first["sources"][0]["document_id"] == flow.lab.data.a
        assert second["sources"][0]["document_id"] == flow.lab.data.b
        prior = flow.messages(2)[1:]
        assert [m["role"] for m in prior] == ["user", "assistant", "user"]
        assert prior[1]["content"].strip() == "蓝色"
        assert "ALPHA-51" not in json.dumps(prior) and "tool_calls" not in json.dumps(prior)
        assert flow.lab.data.models.queries == [QUERY, "橙色编号"]


@_case
async def test_fabricated_history_reference_fails_without_half_turn(flow: _Flow) -> None:
    flow.reply(
        wire._call(QUERY), wire._reply("蓝色 [S1]"), wire._reply("复用 [S1]"), wire._reply("新回答")
    )
    bad = _body(SECRET)
    async with flow.open() as http:
        sid = await _create(http)
        await _ask(http, sid, _body(QUERY))
        _error(
            await http.post(_url(sid), json=bad),
            502,
            "AGENT_INVALID_CITATION",
            bad["request_id"],
            "new_request",
        )
        status = await _status(http, sid, bad)
        assert status["status"] == "FAILED" and status["result"] is None
        assert status["error_code"] == "AGENT_INVALID_CITATION"
        final = await _ask(http, sid, _body("新问题"))
        assert final["user_seq"] == 5 and SECRET not in json.dumps(flow.messages())
        items = _data(await http.get(_url(sid)))["items"]
        assert [m["seq"] for m in items] == [1, 2, 5, 6]


@_case
async def test_qwen_empty_retrieval_overrides_untrusted_answer(flow: _Flow) -> None:
    cfg = sdk.make_test_settings("qwen")
    flow.lab.cfg = flow.lab.cfg.model_copy(update={"llm": cfg.llm, "qwen": cfg.qwen})
    flow.lab.data.rows.clear()
    flow.reply(wire._call(QUERY, "qwen"), wire._reply("凭空回答 [S1]", "qwen"))
    async with flow.open() as http:
        sid = await _create(http)
        body = _body(QUERY)
        result = await _ask(http, sid, body)
        assert all(req.url.startswith(sdk.QWEN_TEST_URL) for req in flow.sdk.requests)
        assert result["answer"] == INSUFFICIENT and not result["sources"]
        assert (await _status(http, sid, body))["result"] == result


@_case
async def test_build_switch_blocks_inference_but_keeps_cited_replay(flow: _Flow) -> None:
    flow.reply(wire._call(QUERY), wire._reply("蓝色 [S1]"))
    async with flow.open() as http:
        sid = await _create(http)
        body = _body(QUERY)
        original = await _ask(http, sid, body)
        case = flow.lab.data.case
        flow.patch.delattr(case.remote, "search")
        await asyncio.to_thread(case.publish)
        assert _data(await http.get("/health/ready"), 503)["code"] == "INDEX_ACTIVE_CHANGED"
        other = _body("切版后")
        _error(
            await http.post(_url(sid), json=other),
            503,
            "INDEX_ACTIVE_CHANGED",
            other["request_id"],
            "check_service",
        )
        assert await _ask(http, sid, body) == original
        assert len(flow.lab.db.turns.rows) == 1


# C. 用 SDK 传输屏障控制并发，仓储故障发生在真实条件写入边界。
@_case
async def test_two_inflight_busy_replay_and_slot_release(flow: _Flow) -> None:
    flow.reply(*(wire._reply("收到") for _ in range(4)))
    async with flow.open() as http:
        a, b, c = [await _create(http) for _ in range(3)]
        cached = _body("已有答案")
        original = await _ask(http, c, cached)
        flow.release.clear()
        body = _body("在途")
        tasks = [asyncio.create_task(http.post(_url(sid), json=body)) for sid in (a, b)]
        try:
            for _ in tasks:
                await asyncio.wait_for(flow.arrivals.get(), 5)
            assert (await _status(http, a, body))["status"] == "PROCESSING"
            assert not _data(await http.get(_url(a)))["items"]
            _error(
                await http.post(_url(a), json=body),
                409,
                "REQUEST_IN_PROGRESS",
                body["request_id"],
                "check_request",
            )
            other = _body("竞争")
            _error(
                await http.post(_url(a), json=other),
                409,
                "SESSION_BUSY",
                other["request_id"],
                "retry_same",
            )
            _error(
                await http.post(_url(c), json=other),
                429,
                "CHAT_BUSY",
                other["request_id"],
                "retry_same",
            )
            assert await _ask(http, c, cached) == original
        finally:
            flow.release.set()
            results = await asyncio.gather(*tasks)
        assert [_data(r)["session_id"] for r in results] == [a, b]
        assert (await _ask(http, c, other))["turn_no"] == 2


@_case
async def test_sdk_timeout_failed_key_is_terminal_across_restart(flow: _Flow) -> None:
    flow.reply(sdk.MockReply(timeout=True), wire._reply("恢复"))
    body = _body(SECRET)
    async with flow.open() as http:
        sid = await _create(http)
        _error(
            await http.post(_url(sid), json=body),
            504,
            "LLM_TIMEOUT",
            body["request_id"],
            "check_request",
        )
        row = next(iter(flow.lab.db.turns.rows.values()))
        assert "user_message" not in row and "assistant_message" not in row
        assert SECRET not in repr(row)
    async with flow.open() as http:
        _error(
            await http.post(_url(sid), json=body),
            409,
            "REQUEST_FAILED",
            body["request_id"],
            "new_request",
            "LLM_TIMEOUT",
        )
        _error(
            await http.post(_url(sid), json=body | {"query": "异文"}),
            409,
            "IDEMPOTENCY_CONFLICT",
            body["request_id"],
        )
        assert (await _ask(http, sid, _body("重试")))["turn_no"] == 2
        assert len(flow.messages()) == 2


@_case
async def test_cancel_during_sdk_marks_interrupted_and_frees_session(flow: _Flow) -> None:
    flow.reply(wire._reply("下一轮"))
    async with flow.open() as http:
        sid = await _create(http)
        body = _body("取消")
        flow.release.clear()
        task = asyncio.create_task(http.post(_url(sid), json=body))
        try:
            await asyncio.wait_for(flow.arrivals.get(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            flow.release.set()
            await asyncio.gather(task, return_exceptions=True)
        status = await _status(http, sid, body)
        assert status["error_code"] == "INTERRUPTED" and status["result"] is None
        assert (await _ask(http, sid, _body("继续")))["user_seq"] == 3
        assert len(flow.messages()) == 2


@_case
async def test_unknown_commit_stays_pending_until_targeted_offline_recovery(flow: _Flow) -> None:
    def drop() -> None:
        raise ConnectionFailure(SECRET)

    flow.reply(wire._reply("未写入的回答"), wire._reply("已恢复"))
    body = _body(SECRET)
    async with flow.open() as http:
        sid = await _create(http)
        flow.lab.db.turns.before_replace = drop
        _error(
            await http.post(_url(sid), json=body),
            503,
            "MONGO_STATE_UNKNOWN",
            body["request_id"],
            "check_request",
        )
        assert (await _status(http, sid, body))["status"] == "PROCESSING"
        _error(
            await http.post(_url(sid), json=body),
            409,
            "REQUEST_IN_PROGRESS",
            body["request_id"],
            "check_request",
        )
    repo = MongoConversationRepository(flow.lab.db.client, "offline", user_id=USER)
    pending = recover_chat._run(repo, recover_chat._args(["--list"]))
    assert pending["count"] == 1 and SECRET not in repr(pending)
    args = recover_chat._args(
        [
            "--mark-interrupted",
            "--confirm-stopped",
            "--session-id",
            sid,
            "--request-id",
            body["request_id"],
        ]
    )
    assert recover_chat._run(repo, args)["error_code"] == "INTERRUPTED"
    assert recover_chat._run(repo, args)["error_code"] == "REQUEST_NOT_PENDING"
    async with flow.open() as http:
        assert (await _status(http, sid, body))["error_code"] == "INTERRUPTED"
        assert (await _ask(http, sid, _body("继续")))["turn_no"] == 2
        assert len(flow.messages()) == 2


# D. 授权、运行中跟踪开关与 Windows 文件句柄。
@_case
async def test_both_grants_required_before_claim_and_replay(flow: _Flow) -> None:
    flow.reply(wire._reply("允许"))
    body = _body("问题")
    async with flow.open(allowed=False) as http:
        sid = await _create(http)
        _error(
            await http.post(_url(sid), json=body),
            503,
            "CHAT_NOT_READY",
            body["request_id"],
            "check_service",
        )
        flow.lab.models.assert_not_called()
        assert not flow.lab.clients
    async with flow.open() as http:
        denied = body | {"allow_remote_context": False}
        _error(
            await http.post(_url(sid), json=denied),
            403,
            "REMOTE_CONTEXT_DENIED",
            body["request_id"],
        )
        assert not flow.lab.db.turns.rows and not flow.sdk.requests
        assert (await _ask(http, sid, body))["turn_no"] == 1
        _error(
            await http.post(_url(sid), json=denied),
            403,
            "REMOTE_CONTEXT_DENIED",
            body["request_id"],
        )


@_case
async def test_tracing_switch_and_bad_calibration_prevent_disclosure(flow: _Flow) -> None:
    tracing = Mock(return_value=False)
    flow.patch.setattr(boot, "_tracing_v2_is_enabled", tracing)
    flow.reply(wire._reply("恢复服务"))
    async with flow.open() as http:
        sid = await _create(http)
        body = _body(SECRET)
        report = flow.lab.report.read_bytes()
        for code in ("AGENT_TRACING_ENABLED", "CALIBRATION_MISMATCH"):
            tracing.return_value = code == "AGENT_TRACING_ENABLED"
            if not tracing.return_value:
                flow.lab.report.write_bytes(b"{}")
            ready = _data(await http.get("/health/ready"), 503)
            assert ready["code"] == code and ready["sessions_ready"]
            _error(
                await http.post(_url(sid), json=body),
                503,
                code,
                body["request_id"],
                "check_service",
            )
            assert not flow.sdk.requests and not flow.lab.db.turns.rows
        flow.lab.report.write_bytes(report)
        assert (await _ask(http, sid, body))["turn_no"] == 1


@_case
async def test_windows_unicode_files_can_move_after_lifespan_and_reopen(flow: _Flow) -> None:
    flow.reply(wire._call(QUERY), wire._reply("蓝色 [S1]"))
    async with flow.open() as http:
        sid = await _create(http)
        body = _body(QUERY)
        answer = await _ask(http, sid, body)
    assert flow.lab.events == ["milvus", "bge", "mongo"]
    assert not any(t.name.startswith("local-search") for t in threading.enumerate())
    report = flow.lab.report
    moved = report.rename(report.with_name("归档 副本 📘.json"))
    moved.rename(report)
    folder = flow.lab.folder
    alternate = folder.rename(folder.with_name("重启 验收 📘"))
    alternate.rename(folder)
    async with flow.open() as http:
        assert _data(await http.get("/health/ready"))["chat_ready"]
        assert await _ask(http, sid, body) == answer
    assert flow.lab.events == ["milvus", "bge", "mongo"] * 2
