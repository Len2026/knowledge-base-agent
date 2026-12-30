"""通过真实业务装配验证两种模型的请求、隔离、回放和 SQLite 边界。"""

import json
from functools import partial
from uuid import uuid4

import test_stage3_integration as sdk
import test_stage5b_integration as wire
from test_business_diagnostics import run as run
from test_business_index import lab as lab
from test_business_release import site as site
from test_checkpoint_agent import snapshots
from test_stage3_integration import block_network as block_network
from test_stage6_api import ROOT
from test_stage6_integration import _ask, _body, _create
from test_stage7_personal_integration import _POS, _case, _Personal
from test_web_api import events
from test_web_evidence import Fake

from knowledge_base_agent.api import app
from knowledge_base_agent.bootstrap import chat_runtime as rt
from knowledge_base_agent.checkpoints.scope import Scope


class Provider(Fake):
    closed = False

    async def aclose(self) -> None:
        self.closed = True


async def exercise(flow: _Personal, provider: sdk.Provider, sqlite: bool) -> None:
    flow.activate()
    patch = flow.site.patch
    search = Provider()
    patch.setattr(rt, "TavilySearch", lambda *args, **kwargs: search)
    patch.setattr(
        app,
        "open_chat_runtime",
        partial(rt.open_chat_runtime, allow_web_search=True, checkpoint_sqlite=sqlite),
    )
    query = "PUBLIC_SEARCH_SENTINEL"
    answer = "PUBLIC_ANSWER_SENTINEL [S2]"
    flow.evidence("LOCAL_ANSWER_SENTINEL [S1]", provider=provider)
    call = sdk.make_sdk_tool_call({}, "web-sentinel-call")
    sdk.require_object(call["function"])["name"] = "web_search"
    flow.http.replies.extend(
        [sdk.MockReply(sdk.make_sdk_tool_response(provider, [call])), wire._reply(answer, provider)]
    )
    body = _body(query) | {"allow_web_search": True}
    async with flow.open(provider=provider) as client:
        assert (await client.get("/health/ready?scope=web")).status_code == 200
        local = await _ask(client, await _create(client), _body(_POS))
        assert local["sources"] and not search.sent
        session = await client.post(ROOT + "?scope=web", json={"creation_id": str(uuid4())})
        one = ROOT + "/" + session.json()["session_id"]
        data = events(await client.post(one + "/messages/stream?scope=web", json=body))
        assert data[-1][0] == "completed", data[-1][0]
        assert data[2][1]["outcome"] == "hits"
        result = data[-1][1]["result"]
        assert search.sent == [query]
        first, last = [rec.payload for rec in flow.http.requests[2:]]
        assert len(sdk.require_array(first["messages"])) == 2
        assert first["tool_choice"] == {"type": "function", "function": {"name": "web_search"}}
        assert "knowledge_search" not in json.dumps(first["tools"])
        assert "tools" not in last and "tool_choice" not in last
        wire_data = json.dumps([first, last], ensure_ascii=False)
        assert all(
            x not in wire_data
            for x in ("LOCAL_ANSWER_SENTINEL", _POS, "https://docs.example.org", body["request_id"])
        )
        if provider == "qwen":
            assert first["reasoning_effort"] == "none"
    assert search.closed
    patch.setattr(app, "open_chat_runtime", rt.open_chat_runtime)
    async with flow.open(allowed=False, provider=provider) as client:
        assert (await client.get(one + "/requests/" + body["request_id"] + "?scope=web")).json()[
            "result"
        ] == result
        assert (await client.post(one + "/messages?scope=web", json=body)).json() == result
        assert (await client.get(one + "/messages?scope=web")).json()["items"][1][
            "content"
        ] == answer
    assert len(search.sent) == 1 and len(flow.http.requests) == 4
    if sqlite:
        scope = Scope.business(flow.base.cfg)
        assert len(snapshots(scope)) == 2
        for path in scope.path.parent.iterdir():
            if path.is_file():
                raw = path.read_bytes()
                for value in [
                    query,
                    answer,
                    "web-sentinel-call",
                    "docs.example.org",
                    body["request_id"],
                ]:
                    assert value.encode() not in raw


@_case
async def test_web_deepseek_sqlite(flow: _Personal) -> None:
    await exercise(flow, "deepseek", True)


@_case
async def test_web_qwen_no_checkpoint(flow: _Personal) -> None:
    await exercise(flow, "qwen", False)
