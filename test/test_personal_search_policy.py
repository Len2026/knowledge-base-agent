"""V2 个人库检索约束。检查 SDK 实际序列化报文及 HTTP 结果，全程使用合成资料。"""

import asyncio
import json
from typing import Any

import httpx2
import pytest
import test_stage3_integration as sdk
import test_stage5b_integration as wire
from test_business_diagnostics import run as run
from test_business_index import lab as lab
from test_business_release import site as site
from test_stage3_integration import block_network as block_network
from test_stage6_api import _data, _error
from test_stage6_integration import _ask, _body, _create, _status, _url
from test_stage7_personal_integration import _NEG, _POS, _case, _Personal

from knowledge_base_agent.agent.prompts import INSUFFICIENT
from knowledge_base_agent.bootstrap import knowledge_profile, retrieval_agent
from knowledge_base_agent.core.exceptions import AgentError
from knowledge_base_agent.tools.evidence import SEARCH_TOOL
from scripts import ask_knowledge

Row = dict[str, Any]


def _wire(flow: _Personal, index: int, *, hit: bool) -> None:
    first: Row = flow.http.requests[index].payload
    final: Row = flow.http.requests[index + 1].payload
    assert first["tool_choice"] == {"type": "function", "function": {"name": SEARCH_TOOL}}
    assert [tool["function"]["name"] for tool in first["tools"]] == [SEARCH_TOOL]
    prompt = first["messages"][0]["content"]
    assert "必须" in prompt and SEARCH_TOOL in prompt and "可直接回答" not in prompt
    assert first["messages"][-1]["role"] == "user"
    assert "tools" not in final and "tool_choice" not in final
    messages = final["messages"]
    assert messages[:-2] == first["messages"]
    call, result = messages[-2:]
    assert call["role"] == "assistant" and result["role"] == "tool"
    assert call["tool_calls"][0]["id"] == result["tool_call_id"]
    public = json.loads(result["content"])
    assert public["status"] == ("ok" if hit else "no_evidence")
    assert bool(public["hits"]) == hit
    assert all(set(h) == {"ref", "context", "excerpt"} for h in public["hits"])
    assert flow.site.a not in json.dumps(final)


@_case
async def test_deepseek_two_turns_require_fresh_search(flow: _Personal) -> None:
    flow.activate()
    flow.evidence("合成笔记 [S1]")
    flow.evidence("猜测 [S1]", _NEG)
    async with flow.open() as client:
        sid = await _create(client)
        yes = await _ask(client, sid, _body(_POS))
        no = await _ask(client, sid, _body(_NEG))
        assert yes["sources"][0]["build_id"] == flow.site.a
        assert no["answer"] == INSUFFICIENT and no["sources"] == []
    _wire(flow, 0, hit=True)
    _wire(flow, 2, hit=False)
    for request in flow.http.requests:
        assert request.payload["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in request.payload
    history: Any = flow.http.requests[2].payload["messages"]
    assert len(history) == 4 and "[S1]" not in history[2]["content"]
    assert flow.site.r.models.queries == [_POS, _NEG]


@_case
async def test_qwen_final_request_has_no_tool_binding(flow: _Personal) -> None:
    flow.activate()
    flow.evidence("资料 [S1]", provider="qwen")
    async with flow.open(provider="qwen") as client:
        result = await _ask(client, await _create(client), _body(_POS))
        assert [s["ref"] for s in result["sources"]] == ["S1"]
    _wire(flow, 0, hit=True)
    assert flow.http.requests[0].payload["reasoning_effort"] == "none"
    assert "reasoning_effort" not in flow.http.requests[1].payload
    assert all(r.url.startswith(sdk.QWEN_TEST_URL) for r in flow.http.requests)


@_case
async def test_plain_answer_rejected_for_both_labels_without_partial_turn(flow: _Personal) -> None:
    flow.activate()
    flow.http.replies.extend([wire._reply("无来源正例"), wire._reply("无来源负例")])
    async with flow.open() as client:
        sid = await _create(client)
        for query in (_POS, _NEG):
            body = _body(query)
            response = await client.post(_url(sid), json=body)
            _error(response, 502, "AGENT_SEARCH_REQUIRED", body["request_id"], "new_request")
            status = await _status(client, sid, body)
            assert status["status"] == "FAILED" and status["result"] is None
            assert status["error_code"] == "AGENT_SEARCH_REQUIRED"
        assert not _data(await client.get(_url(sid)))["items"]
    assert not flow.site.r.models.queries


@_case
async def test_no_evidence_requires_a_real_search_even_for_abstention(flow: _Personal) -> None:
    flow.activate()
    flow.http.replies.append(wire._reply(INSUFFICIENT))
    flow.evidence("模型自行补充", _NEG)
    async with flow.open() as client:
        sid = await _create(client)
        body = _body(_NEG)
        _error(
            await client.post(_url(sid), json=body),
            502,
            "AGENT_SEARCH_REQUIRED",
            body["request_id"],
            "new_request",
        )
        result = await _ask(client, sid, _body(_NEG))
        assert result["answer"] == INSUFFICIENT and result["sources"] == []
    _wire(flow, 1, hit=False)
    assert flow.site.r.models.queries == [_NEG]


@_case
async def test_uncited_hit_cannot_be_persisted(flow: _Personal) -> None:
    flow.activate()
    flow.evidence("没有标注来源的答案")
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
        assert not _data(await client.get(_url(sid)))["items"]
    _wire(flow, 0, hit=True)


@_case
async def test_second_tool_call_remains_forbidden(flow: _Personal) -> None:
    flow.activate()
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
    assert flow.site.r.models.queries == [_POS]
    _wire(flow, 0, hit=True)


@_case
async def test_two_sessions_share_no_phase_counter(flow: _Personal) -> None:
    flow.activate()
    flow.http.replies.extend(
        [wire._call(_POS), wire._call(_POS), wire._reply("结果 [S1]"), wire._reply("结果 [S1]")]
    )
    both = asyncio.Event()
    send = httpx2.AsyncClient.send

    async def overlap(
        client: httpx2.AsyncClient, req: httpx2.Request, *args: Any, **kwargs: Any
    ) -> httpx2.Response:
        first = json.loads(req.content)["messages"][-1]["role"] == "user"
        response = await send(client, req, *args, **kwargs)
        if first:
            if len(flow.http.requests) == 2:
                both.set()
            await asyncio.wait_for(both.wait(), 10)
        return response

    flow.site.patch.setattr(httpx2.AsyncClient, "send", overlap)
    async with flow.open() as client:
        ids = [await _create(client), await _create(client)]
        rows = await asyncio.gather(*(_ask(client, sid, _body(_POS)) for sid in ids))
        assert all(row["sources"][0]["build_id"] == flow.site.a for row in rows)
    assert [r.payload.get("tool_choice") for r in flow.http.requests] == [
        {"type": "function", "function": {"name": SEARCH_TOOL}},
        {"type": "function", "function": {"name": SEARCH_TOOL}},
        None,
        None,
    ]
    assert flow.site.r.models.queries == [_POS, _POS]


@_case
async def test_business_cli_defaults_to_same_v2_policy(flow: _Personal) -> None:
    flow.activate()
    fake = sdk.make_test_settings("deepseek")
    cfg = flow.base.cfg.model_copy(update={"llm": fake.llm, "deepseek": fake.deepseek})
    flow.http.replies.append(wire._reply("绕过工具"))
    args = ask_knowledge._args(["--query", _POS, "--allow-remote-context"])

    catalog = flow.site.r.catalog
    report = knowledge_profile.read_calibration(catalog)
    with retrieval_agent.open_search_service(
        cfg, catalog, database="default", calibration=report
    ) as svc:
        with pytest.raises(AgentError) as error:
            await ask_knowledge._ask(args, cfg, svc)
        assert error.value.code == "AGENT_SEARCH_REQUIRED"
    assert flow.http.requests[0].payload["tool_choice"] != "auto"
