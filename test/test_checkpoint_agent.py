"""7.3d 用临时目录、合成发布包及离线 SDK 装配原图与会话服务。"""

import json
import sqlite3
from functools import partial
from typing import Any
from unittest.mock import Mock

import pytest
import test_stage5b_integration as wire
from test_business_diagnostics import run as run
from test_business_index import lab as lab
from test_business_release import _threshold
from test_business_release import site as site
from test_stage3_integration import block_network as block_network
from test_stage6_api import _data, _error
from test_stage6_integration import _ask, _body, _create, _status, _url
from test_stage7_personal_integration import _NEG, _POS, _case, _Personal, _ready

from knowledge_base_agent.agent.prompts import INSUFFICIENT
from knowledge_base_agent.api import app
from knowledge_base_agent.bootstrap import chat_runtime as rt
from knowledge_base_agent.checkpoints.scope import Scope
from knowledge_base_agent.retrieval.models import SearchResult
from knowledge_base_agent.retrieval.runtime import SearchRuntime
from scripts import serve_api as serve


def enable(flow: _Personal) -> Scope:
    flow.site.patch.setattr(
        app, "open_chat_runtime", partial(rt.open_chat_runtime, checkpoint_sqlite=True)
    )
    return Scope.business(flow.base.cfg)


def snapshots(scope: Scope) -> dict[str, list[dict[str, Any]]]:
    items: dict[str, list[dict[str, Any]]] = {}
    conn = sqlite3.connect(scope.path.as_uri() + "?mode=ro", uri=True)
    try:
        for thread, raw in conn.execute(
            "SELECT thread_id,checkpoint FROM checkpoints ORDER BY checkpoint_id"
        ):
            items.setdefault(thread, []).append(json.loads(raw)["channel_values"])
    finally:
        conn.close()
    return items


def test_switch_never_grants_consent(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = rt.Settings()
    runtime = Mock()
    factory = Mock()
    monkeypatch.setattr(serve, "load_settings", lambda: cfg)
    monkeypatch.setattr(serve, "create_app", factory)
    monkeypatch.setattr(serve, "open_chat_runtime", runtime)
    monkeypatch.setattr(serve.uvicorn, "Server", Mock())
    assert serve.main(["--checkpoint-sqlite"]) == 0
    factory.call_args.kwargs["runtime_factory"]()
    runtime.assert_called_once_with(cfg, allow_remote_context=False, checkpoint_sqlite=True)
    with pytest.raises(SystemExit):
        serve.main(["--checkpoint-sqlite=filename"])


@_case
async def test_default_off(flow: _Personal) -> None:
    flow.activate()
    flow.evidence("来自合成资料 [S1]")
    async with flow.open() as client:
        await _ask(client, await _create(client), _body(_POS))
    assert not (flow.base.lib.storage.root / "checkpoints").exists()


@_case
async def test_readonly_never_opens(flow: _Personal) -> None:
    flow.activate()
    scope = enable(flow)
    async with flow.open(allowed=False) as client:
        await _ready(client, "REMOTE_CONTEXT_DENIED")
        await _create(client)
    assert not (scope.root / "checkpoints").exists()


@_case
async def test_missing_release_skips_sqlite(flow: _Personal) -> None:
    scope = enable(flow)
    async with flow.open() as client:
        await _ready(client, "INDEX_NOT_READY")
    assert not (scope.root / "checkpoints").exists()


@_case
async def test_deepseek_hit_live_chain(flow: _Personal) -> None:
    flow.activate()
    scope = enable(flow)
    flow.evidence("引用 [S1]")
    body = _body(_POS)
    async with flow.open() as client:
        sid = await _create(client)
        result = await _ask(client, sid, body)
        assert result["sources"][0]["build_id"] == flow.site.a
    states = snapshots(scope)[scope.thread(sid, body["request_id"])]
    assert "__start__" in states[0] and "branch:to:tools" in states[2]
    assert (states[-1]["llm_calls"], states[-1]["tool_calls"]) == (2, 1)
    assert _POS.encode() not in scope.path.read_bytes()


@_case
async def test_qwen_empty_evidence(flow: _Personal) -> None:
    flow.activate()
    enable(flow)
    flow.evidence("猜测", _NEG, "qwen")
    async with flow.open(provider="qwen") as client:
        result = await _ask(client, await _create(client), _body(_NEG))
        assert result["answer"] == INSUFFICIENT and result["sources"] == []
    assert "tools" not in flow.http.requests[1].payload
    assert flow.site.r.models.queries == [_NEG]


@_case
async def test_missing_tool_fails(flow: _Personal) -> None:
    flow.activate()
    enable(flow)
    flow.http.replies.append(wire._reply("自行回答"))
    async with flow.open() as client:
        sid = await _create(client)
        body = _body(_POS)
        _error(
            await client.post(_url(sid), json=body),
            502,
            "AGENT_SEARCH_REQUIRED",
            body["request_id"],
            "new_request",
        )
        assert not _data(await client.get(_url(sid)))["items"]
        await _ready(client)


@_case
async def test_end_is_not_mongo_commit(flow: _Personal) -> None:
    flow.activate()
    scope = enable(flow)
    flow.evidence("无效 [S9]")
    async with flow.open() as client:
        sid = await _create(client)
        body = _body(_POS)
        _error(
            await client.post(_url(sid), json=body),
            502,
            "AGENT_INVALID_CITATION",
            body["request_id"],
            "new_request",
        )
        assert (await _status(client, sid, body))["status"] == "FAILED"
        assert not _data(await client.get(_url(sid)))["items"]
    assert snapshots(scope)[scope.thread(sid, body["request_id"])][-1]["llm_calls"] == 2


@_case
async def test_independent_turns_only_mongo_history(flow: _Personal) -> None:
    flow.activate()
    scope = enable(flow)
    flow.evidence("旧资料 [S1]")
    flow.evidence("旧资料 [S1]", _NEG)
    async with flow.open() as client:
        sid = await _create(client)
        await _ask(client, sid, _body(_POS))
        assert (await _ask(client, sid, _body(_NEG)))["answer"] == INSUFFICIENT
    chains = snapshots(scope)
    assert len(chains) == 2
    for rows in chains.values():
        assert rows[1]["llm_calls"] == rows[1]["tool_calls"] == 0
    msgs = flow.http.requests[2].payload["messages"]
    assert isinstance(msgs, list)
    assert len(msgs) == 4 and "[S1]" not in msgs[2]["content"]


@_case
async def test_second_tool_denied(flow: _Personal) -> None:
    flow.activate()
    enable(flow)
    flow.http.replies.extend([wire._call(_POS), wire._call(_NEG)])
    async with flow.open() as client:
        sid = await _create(client)
        body = _body(_POS)
        _error(
            await client.post(_url(sid), json=body),
            502,
            "TOOL_CALL_LIMIT_EXCEEDED",
            body["request_id"],
            "new_request",
        )
        await _ready(client)
    assert flow.site.r.models.queries == [_POS]


@_case
async def test_six_turn_history_limit(flow: _Personal) -> None:
    flow.activate()
    scope = enable(flow)
    async with flow.open() as client:
        sid = await _create(client)
        for i in range(8):
            flow.evidence(f"合成第{i}轮 [S1]")
            await _ask(client, sid, _body(_POS))
    history = flow.http.requests[-2].payload["messages"]
    assert isinstance(history, list)
    assert len(history) == 14 and "第1轮" in history[2]["content"]
    assert len(snapshots(scope)) == 8


@_case
async def test_denied_request_no_thread(flow: _Personal) -> None:
    flow.activate()
    scope = enable(flow)
    async with flow.open() as client:
        sid = await _create(client)
        body = _body(_POS) | {"allow_remote_context": False}
        assert (await client.post(_url(sid), json=body)).status_code == 403
    assert not snapshots(scope) and not flow.db.turns.rows


@_case
async def test_tracing_preflight(flow: _Personal) -> None:
    flow.activate()
    scope = enable(flow)
    async with flow.open() as client:
        sid = await _create(client)
        # 测试替换实际探测点，避免跟踪库缓存环境变量或初始化真实追踪。
        flow.site.patch.setattr(
            "knowledge_base_agent.bootstrap.retrieval_agent._tracing_v2_is_enabled", lambda: True
        )
        await _ready(client, "AGENT_TRACING_ENABLED")
        response = await client.post(_url(sid), json=_body(_POS))
        assert response.status_code == 503
    assert not snapshots(scope) and not flow.db.turns.rows


@_case
async def test_switch_before_second_send(flow: _Personal) -> None:
    flow.activate()
    enable(flow)
    switch = flow.site.second()
    _threshold(flow.site.r, 0.5)
    original = SearchRuntime.asearch

    async def changed(worker: SearchRuntime, query: str, top_k: int | None = None) -> SearchResult:
        result = await original(worker, query, top_k)
        _threshold(flow.site.r, 0.4)
        flow.site.command(switch)
        return result

    flow.site.patch.setattr(SearchRuntime, "asearch", changed)
    flow.http.replies.append(wire._call(_POS))
    async with flow.open() as client:
        sid = await _create(client)
        body = _body(_POS)
        _error(
            await client.post(_url(sid), json=body),
            503,
            "INDEX_ACTIVE_CHANGED",
            body["request_id"],
            "check_request",
        )
        assert not _data(await client.get(_url(sid)))["items"]
        await _ready(client, "INDEX_ACTIVE_CHANGED")
