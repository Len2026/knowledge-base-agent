"""7.1e 合成个人库。真实发布、API、图与引用，只替换数据库传输、BGE 和 SDK 报文。"""

import asyncio
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from typing import Any

import httpx
import test_stage3_integration as sdk
import test_stage5b_integration as wire
from stage6_mongo_fake import OfflineMongo
from test_business_diagnostics import run as run
from test_business_index import lab as lab
from test_business_release import _Site, _threshold, _undo
from test_business_release import site as site
from test_stage3_integration import block_network as block_network
from test_stage6_api import _data, _error
from test_stage6_integration import _ask, _body, _create, _status, _url

from knowledge_base_agent.agent.prompts import INSUFFICIENT
from knowledge_base_agent.api.app import create_app
from knowledge_base_agent.bootstrap import chat_runtime as rt
from knowledge_base_agent.bootstrap import retrieval_agent as boot
from knowledge_base_agent.llm.factory import create_chat_model
from knowledge_base_agent.retrieval.models import SearchResult
from knowledge_base_agent.retrieval.runtime import SearchRuntime

Row = dict[str, Any]
_POS = "私人问题1"
_NEG = "无证据1"


class _Personal:
    """沿用 7.1 的真实候选与不可变包。应用重启时只保留磁盘和模拟数据库。"""

    def __init__(self, site: _Site) -> None:
        self.site = site
        self.base = site.r.base
        patch = site.patch
        for key in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
            patch.setenv(key, "false")
        patch.delenv("OPENAI_PROXY", raising=False)
        self.http = sdk.install_http_mock(patch, [], "async")
        patch.setattr(boot, "create_chat_model", create_chat_model)

        self.db = OfflineMongo()
        client = self.base.client
        client.admin.command.return_value = {"ok": 1}
        client.codec_options = self.db.turns.codec_options
        collections = {
            "documents": self.base.lib.collection,
            "sessions": self.db.sessions,
            "chat_turns": self.db.turns,
        }
        client.get_database.return_value.get_collection.side_effect = lambda name, **kw: (
            collections[name]
        )
        patch.setattr(rt, "create_mongo_client", self.base.mongo)
        site.r.models.queries.clear()

    def activate(self) -> Row:
        return self.site.command(self.site.start)

    def evidence(self, answer: str, query: str = _POS, provider: sdk.Provider = "deepseek") -> None:
        self.http.replies.extend([wire._call(query, provider), wire._reply(answer, provider)])

    @asynccontextmanager
    async def open(
        self, *, allowed: bool = True, provider: sdk.Provider = "deepseek"
    ) -> AsyncIterator[httpx.AsyncClient]:
        fake = sdk.make_test_settings(provider)
        cfg = self.base.cfg.model_copy(
            update={"llm": fake.llm, "deepseek": fake.deepseek, "qwen": fake.qwen}
        )
        app = create_app(cfg, allow_remote_context=allowed)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1", trust_env=False
            ) as client,
        ):
            yield client
        assert client.is_closed and not hasattr(app.state, "runtime")


def _case(fn: Callable[[_Personal], Coroutine[Any, Any, None]]) -> Callable[[_Site], None]:
    def run_case(site: _Site) -> None:
        flow = _Personal(site)
        asyncio.run(fn(flow))
        assert len(flow.http.requests) == len(flow.http.replies)
        assert not site.command(["--status"])["locked"]

    run_case.__name__ = fn.__name__
    return run_case


async def _ready(client: httpx.AsyncClient, code: str | None = None) -> None:
    assert _data(await client.get("/health/ready"), 503 if code else 200) == {
        "sessions_ready": True,
        "chat_ready": code is None,
        "code": code,
    }


@_case
async def test_candidate_to_verified_release_requires_restart(flow: _Personal) -> None:
    site = flow.site
    frozen = site.r.run("--check", "--questions", "frozen.json")
    assert site.command(["--status"])["outcome"] == "NO_ACTIVE"
    async with flow.open() as client:
        await _ready(client, "INDEX_NOT_READY")
        sid = await _create(client)
        active = flow.activate()
        await _ready(client, "INDEX_NOT_READY")
    checked = site.verify(site.cid)
    assert checked["generation"] == active["generation"]
    assert checked["questions_sha256"] == frozen["questions_sha256"]
    assert (checked["positives_passed"], checked["negatives_passed"]) == (6, 4)
    assert len(site.r.models.queries) == 10
    async with flow.open() as client:
        await _ready(client)
        assert _data(await client.get(_url(sid)))["items"] == []


@_case
async def test_active_release_does_not_grant_remote_consent(flow: _Personal) -> None:
    flow.activate()
    body = _body(_POS)
    async with flow.open(allowed=False) as client:
        await _ready(client, "REMOTE_CONTEXT_DENIED")
        sid = await _create(client)
        _error(
            await client.post(_url(sid), json=body),
            503,
            "CHAT_NOT_READY",
            body["request_id"],
            "check_service",
        )
    async with flow.open() as client:
        await _ready(client)
        denied = body | {"allow_remote_context": False}
        _error(
            await client.post(_url(sid), json=denied),
            403,
            "REMOTE_CONTEXT_DENIED",
            body["request_id"],
        )
    assert not flow.db.turns.rows and not flow.site.r.models.queries


@_case
async def test_cited_turn_replays_locally_without_inference(flow: _Personal) -> None:
    a = flow.activate()
    flow.evidence("来自合成笔记 [S1]")
    body = _body(_POS)
    async with flow.open() as client:
        sid = await _create(client)
        result = await _ask(client, sid, body)
        (source,) = result["sources"]
        assert len(source) == 13 and source["ref"] == "S1"
        assert source["build_id"] == a["current"] and "知识库" in source["excerpt"]
        assert source["document_id"] == flow.site.r.manifest.snapshot.entries[0].document_id
    async with flow.open(allowed=False) as client:
        replay = await client.post(_url(sid), json=body)
        assert replay.headers["idempotent-replayed"] == "true" and _data(replay) == result
        assert (await _status(client, sid, body))["result"] == result
        pair = _data(await client.get(_url(sid)))["items"]
        assert len(pair) == 2 and pair[0]["sources"] == [] and pair[1]["sources"] == [source]
    assert flow.site.r.models.queries == [_POS]


@_case
async def test_qwen_below_threshold_cannot_reuse_old_reference(flow: _Personal) -> None:
    flow.activate()
    flow.evidence("第一轮 [S1]", provider="qwen")
    flow.evidence("套用旧来源 [S1]", _NEG, "qwen")
    async with flow.open(provider="qwen") as client:
        sid = await _create(client)
        first = await _ask(client, sid, _body(_POS))
        assert first["sources"][0]["build_id"] == flow.site.a
        second = await _ask(client, sid, _body(_NEG))
        assert second["answer"] == INSUFFICIENT and second["sources"] == []
        assert _data(await client.get(_url(sid)))["items"][-1]["sources"] == []
    assert flow.site.r.models.queries == [_POS, _NEG]
    assert all(req.url.startswith(sdk.QWEN_TEST_URL) for req in flow.http.requests)


@_case
async def test_b_and_rollback_preserve_versioned_sources_and_replay(flow: _Personal) -> None:
    site = flow.site
    a = flow.activate()
    first, second = _body(_POS), _body(_POS)
    flow.evidence("版本甲 [S1]")
    flow.evidence("版本乙 [S1]")
    async with flow.open() as client:
        sid = await _create(client)
        old = await _ask(client, sid, first)
    b = site.command(site.second())
    assert b["min_score"] == 0.4 and b["previous"] == a["current"]
    async with flow.open() as client:
        await _ready(client)
        new = await _ask(client, sid, second)
        assert new["sources"][0]["build_id"] == b["current"] != a["current"]
    _threshold(site.r, 0.5)
    restored = site.command(_undo(b, 1))
    assert restored["calibration_id"] == a["calibration_id"] and restored["excluded_documents"] == 1
    async with flow.open() as client:
        await _ready(client)
        assert await _ask(client, sid, first) == old
        assert await _ask(client, sid, second) == new
        rows = _data(await client.get(_url(sid)))["items"]
        assert [m["sources"][0]["build_id"] for m in rows[1::2]] == [site.a, b["current"]]
        assert len(rows) == 4 and len(flow.db.turns.rows) == 2


@_case
async def test_aba_unobserved_between_probes_invalidates_old_process(flow: _Personal) -> None:
    site = flow.site
    a = flow.activate()
    async with flow.open() as client:
        sid = await _create(client)
        await _ready(client)
        b = site.command(site.second())
        _threshold(site.r, 0.5)
        back = site.command(_undo(b, 1))
        assert back["generation"] != a["generation"] and back["current"] == site.a
        await _ready(client, "INDEX_ACTIVE_CHANGED")
        body = _body(_POS)
        _error(
            await client.post(_url(sid), json=body),
            503,
            "INDEX_ACTIVE_CHANGED",
            body["request_id"],
            "check_service",
        )
        assert not flow.db.turns.rows
    async with flow.open() as client:
        await _ready(client)


@_case
async def test_bad_threshold_and_missing_package_keep_only_local_history(flow: _Personal) -> None:
    site = flow.site
    flow.activate()
    flow.evidence("已保存 [S1]")
    body = _body(_POS)
    async with flow.open() as client:
        sid = await _create(client)
        result = await _ask(client, sid, body)
    _threshold(site.r, 0.1)
    async with flow.open() as client:
        await _ready(client, "CALIBRATION_MISMATCH")
        assert await _ask(client, sid, body) == result
    _threshold(site.r, 0.5)
    (site.package / "agent-calibration.json").rename(site.legacy)
    async with flow.open() as client:
        await _ready(client, "CALIBRATION_RELEASE_INVALID")
        assert await _ask(client, sid, body) == result
        fresh = _body(_NEG)
        _error(
            await client.post(_url(sid), json=fresh),
            503,
            "CHAT_NOT_READY",
            fresh["request_id"],
            "check_service",
        )
    assert len(flow.db.turns.rows) == 1


@_case
async def test_switch_after_tool_blocks_second_send_and_partial_history(flow: _Personal) -> None:
    site = flow.site
    flow.activate()
    switch = site.second()
    _threshold(site.r, 0.5)
    original = SearchRuntime.asearch

    async def change(worker: SearchRuntime, query: str, top_k: int | None = None) -> SearchResult:
        result = await original(worker, query, top_k)
        assert result.build_id == site.a and result.hits
        _threshold(site.r, 0.4)
        site.command(switch)
        return result

    site.patch.setattr(SearchRuntime, "asearch", change)
    flow.http.replies.append(wire._call(_POS))
    async with flow.open() as client:
        sid = await _create(client)
        body = _body(_POS)
        # 工具已经运行，轮次已受理。必须查原请求，避免重复提交。
        _error(
            await client.post(_url(sid), json=body),
            503,
            "INDEX_ACTIVE_CHANGED",
            body["request_id"],
            "check_request",
        )
        failed = await _status(client, sid, body)
        assert failed["status"] == "FAILED" and failed["result"] is None
        assert failed["error_code"] == "INDEX_ACTIVE_CHANGED"
        assert _data(await client.get(_url(sid)))["items"] == []
        assert len(flow.http.requests) == 1
        await _ready(client, "INDEX_ACTIVE_CHANGED")
