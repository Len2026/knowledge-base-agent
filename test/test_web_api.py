"""合成模型、网页替身、真实单图和进程内 HTTP。"""

import json
from uuid import uuid4

import httpx
from test_stage6_api import ROOT, _case, _Lab
from test_web_agent import Model, agent
from test_web_evidence import Fake

from knowledge_base_agent.agent.web import WEB_INSUFFICIENT
from knowledge_base_agent.bootstrap.chat_runtime import ChatRuntime
from knowledge_base_agent.conversations.service import ChatService


def events(response: httpx.Response) -> list[tuple[str, dict[str, object]]]:
    assert response.status_code == 200, response.text
    result: list[tuple[str, dict[str, object]]] = []
    for chunk in response.text.strip().split("\n\n"):
        if chunk.startswith(":"):
            continue
        title, data = chunk.splitlines()
        body = json.loads(data[6:])
        assert body["v"] == 2 and body["seq"] == len(result) + 1
        result.append((title[7:], body))
    return result


async def setup(lab: _Lab, model: Model, provider: Fake) -> str:
    graph = agent(model, provider, user=lab.session.user_id)
    chat = ChatService(
        lab.repo, user_id=lab.session.user_id, agent=graph, preflight=lab.check, web_enabled=True
    )
    lab.app.state.runtime = ChatRuntime(chat, lab.mongo, lab.check, None)
    row = await lab.client.post(ROOT + "?scope=web", json={"creation_id": str(uuid4())})
    assert row.status_code == 201
    return ROOT + "/" + str(row.json()["session_id"])


@_case
async def test_range_and_consent(lab: _Lab) -> None:
    provider = Fake()
    one = await setup(lab, Model(), provider)
    assert (await lab.client.get(one)).status_code == 404
    assert (await lab.client.get(one + "?scope=web")).status_code == 200
    assert (await lab.client.get("/health/live?scope=web")).status_code == 422
    assert (await lab.client.get("/health/ready?scope=web")).status_code == 200
    for suffix in ("?scope=", "?scope=x", "?scope=web&scope=web"):
        assert (await lab.client.get(ROOT + suffix)).status_code == 422
    assert (await lab.client.get(ROOT)).json()["items"][0]["session_id"] == lab.sid
    assert len((await lab.client.get(ROOT + "?scope=web")).json()["items"]) == 1
    for endpoint in ("/messages", "/messages/stream"):
        url = one + endpoint + "?scope=web"
        for override, status in [
            ({}, 403),
            ({"allow_web_search": 1}, 422),
            ({"allow_web_search": True, "query": "x" * 257}, 422),
            ({"allow_web_search": True, "allow_remote_context": False}, 403),
        ]:
            assert isinstance(override, dict)
            response = await lab.client.post(url, json=lab.body | override)
            assert response.status_code == status, response.text
    assert (await lab.post(allow_web_search=True)).status_code == 422
    assert not provider.sent


@_case
async def test_json_first_stream_replay(lab: _Lab) -> None:
    provider = Fake()
    one = await setup(lab, Model(), provider)
    body = lab.body | {"allow_web_search": True}
    reply = await lab.client.post(one + "/messages?scope=web", json=body)
    assert reply.status_code == 200, reply.text
    data = reply.json()
    assert [s["ref"] for s in data["sources"]] == ["S2", "S1"]
    stream = events(await lab.client.post(one + "/messages/stream?scope=web", json=body))
    assert [e for e, _ in stream] == ["start", "completed"]
    assert stream[0][1]["replayed"] and stream[-1][1]["result"] == data
    assert len(provider.sent) == 1


@_case
async def test_stream_hits_json_replay_and_lookup(lab: _Lab) -> None:
    provider = Fake()
    one = await setup(lab, Model(), provider)
    body = lab.body | {"allow_web_search": True}
    stream = events(await lab.client.post(one + "/messages/stream?scope=web", json=body))
    assert [e for e, _ in stream] == ["start", "tool_start", "tool_end", "delta", "completed"]
    assert stream[1][1]["name"] == stream[2][1]["name"] == "web_search"
    data = stream[-1][1]["result"]
    assert (await lab.client.post(one + "/messages?scope=web", json=body)).json() == data
    assert (await lab.client.get(one + "/requests/" + lab.rid + "?scope=web")).json()[
        "result"
    ] == data
    assert (await lab.client.get(one + "/requests/" + lab.rid)).status_code == 404
    history = (await lab.client.get(one + "/messages?scope=web")).json()["items"]
    assert history[1]["sources"][0]["kind"] == "web"
    assert len(provider.sent) == 1


@_case
async def test_invalid_citation_zero_text(lab: _Lab) -> None:
    one = await setup(lab, Model("fake [S5]"), Fake())
    stream = events(
        await lab.client.post(
            one + "/messages/stream?scope=web", json=lab.body | {"allow_web_search": True}
        )
    )
    assert [e for e, _ in stream] == ["start", "tool_start", "tool_end", "error"]
    assert stream[-1][1]["http_status"] == 502
    assert (await lab.client.get(one + "/messages?scope=web")).json()["items"] == []


@_case
async def test_empty_and_disabled(lab: _Lab) -> None:
    assert (await lab.client.get("/health/ready?scope=web")).status_code == 503
    one = await setup(lab, Model(), Fake(()))
    data = events(
        await lab.client.post(
            one + "/messages/stream?scope=web", json=lab.body | {"allow_web_search": True}
        )
    )
    assert data[2][1]["outcome"] == "no_evidence" and data[3][1]["text"] == WEB_INSUFFICIENT
