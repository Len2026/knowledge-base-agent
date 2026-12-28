"""7.2f 合成发布链路 4，帧与断线 3，验收入口 3。默认不绑定端口。"""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC
from unittest.mock import MagicMock, Mock

import httpx
import pytest
import test_stage5b_integration as wire
from fastapi import FastAPI
from starlette.types import Message
from test_business_diagnostics import run as run
from test_business_index import lab as lab
from test_business_release import site as site
from test_sse_api import _events, _replayed
from test_stage3_integration import block_network as block_network
from test_stage6_api import SECRET, _data
from test_stage6_commands import _config, _repo
from test_stage6_integration import _ask, _body, _create, _status, _url
from test_stage7_personal_integration import _NEG, _POS, _case, _Personal

from knowledge_base_agent.agent.prompts import INSUFFICIENT
from knowledge_base_agent.api.app import create_app
from knowledge_base_agent.bootstrap.chat_runtime import ChatRuntime
from scripts import check_chat_api as cli


@_case
async def test_deepseek_real_graph_to_sse_and_readonly_replay(flow: _Personal) -> None:
    active = flow.activate()
    answer = "字" * 126 + " [S1] 末尾"
    flow.evidence(answer)
    body = _body(_POS)
    async with flow.open() as client:
        sid = await _create(client)
        url = _url(sid) + "/stream"
        events = _events(await client.post(url, json=body))
        assert [n for n, _ in events] == [
            "start",
            "tool_start",
            "tool_end",
            "delta",
            "delta",
            "completed",
        ]
        assert events[2][1]["outcome"] == "hits" and events[4][1]["text"].startswith("[S1]")
        result = events[-1][1]["result"]
        (source,) = result["sources"]
        assert source["build_id"] == active["current"] and source["ref"] == "S1"
        assert result["answer"] == answer == events[3][1]["text"] + events[4][1]["text"]
        assert (await _status(client, sid, body))["result"] == result
    async with flow.open(allowed=False) as client:
        _replayed(await client.post(url, json=body), result)
        assert await _ask(client, sid, body) == result
    assert flow.site.r.models.queries == [_POS]


@_case
async def test_qwen_json_then_sse_miss_replaces_old_reference(flow: _Personal) -> None:
    flow.activate()
    flow.evidence("第一轮 [S1]", provider="qwen")
    flow.evidence(SECRET + " [S1]", _NEG, "qwen")
    async with flow.open(provider="qwen") as client:
        sid = await _create(client)
        assert (await _ask(client, sid, _body(_POS)))["sources"]
        response = await client.post(_url(sid) + "/stream", json=_body(_NEG))
        events = _events(response)
        assert [n for n, _ in events] == ["start", "tool_start", "tool_end", "delta", "completed"]
        assert events[2][1]["outcome"] == "no_evidence" and SECRET not in response.text
        result = events[-1][1]["result"]
        assert result["turn_no"] == 2 and result["answer"] == events[3][1]["text"] == INSUFFICIENT
        assert result["sources"] == [] and "[S1]" not in response.text
    assert flow.site.r.models.queries == [_POS, _NEG]


async def _rejected(flow: _Personal, code: str, prefix: list[str]) -> None:
    async with flow.open() as client:
        sid = await _create(client)
        body = _body(_POS)
        response = await client.post(_url(sid) + "/stream", json=body)
        events = _events(response)
        assert [n for n, _ in events] == ["start", *prefix, "error"]
        assert SECRET.encode() not in response.content and b'"sources"' not in response.content
        assert events[-1][1]["error"]["code"] == code
        state = await _status(client, sid, body)
        assert (
            state["status"] == "FAILED" and state["error_code"] == code and state["result"] is None
        )
        assert not _data(await client.get(_url(sid)))["items"]


@_case
async def test_no_tool_fails_without_false_progress(flow: _Personal) -> None:
    flow.activate()
    flow.http.replies.append(wire._reply(SECRET))
    await _rejected(flow, "AGENT_SEARCH_REQUIRED", [])
    assert not flow.site.r.models.queries


@_case
async def test_invalid_final_reference_withholds_even_first_chunk(flow: _Personal) -> None:
    flow.activate()
    flow.evidence(SECRET * 10 + " [S1] [S9]")
    await _rejected(flow, "AGENT_INVALID_CITATION", ["tool_start", "tool_end"])
    assert flow.site.r.models.queries == [_POS]


class _Wire(httpx.AsyncByteStream):
    """异步逐帧传输。客户端关闭读端时通过 receive 通知真正的响应任务。"""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.closed = asyncio.Event()
        self.task: asyncio.Task[None]

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while (data := await self.queue.get()) is not None:
            yield data

    async def aclose(self) -> None:
        self.closed.set()
        await asyncio.wait_for(self.task, 5)


class _Transport(httpx.ASGITransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if not request.url.path.endswith("/stream"):
            return await super().handle_async_request(request)
        wire_stream = _Wire()
        head: asyncio.Future[Message] = asyncio.get_running_loop().create_future()
        body = await request.aread()
        sent = False

        async def receive() -> Message:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await wire_stream.closed.wait()
            return {"type": "http.disconnect"}

        async def send(message: Message) -> None:
            if message["type"] == "http.response.start":
                head.set_result(message)
            elif message.get("body"):
                wire_stream.queue.put_nowait(message["body"])

        async def serve() -> None:
            try:
                await self.app(
                    dict(
                        type="http",
                        http_version="1.1",
                        method="POST",
                        scheme="http",
                        path=request.url.path,
                        headers=[(key.lower(), value) for key, value in request.headers.raw],
                        query_string=b"",
                        server=("127.0.0.1", 80),
                        client=("127.0.0.1", 40000),
                    ),
                    receive,
                    send,
                )
            finally:
                wire_stream.queue.put_nowait(None)
                if not head.done():
                    head.set_exception(AssertionError("missing headers"))

        wire_stream.task = asyncio.create_task(serve())
        try:
            start = await asyncio.wait_for(head, 5)
        except BaseException:
            await wire_stream.aclose()
            raise
        return httpx.Response(start["status"], headers=start["headers"], stream=wire_stream)


@asynccontextmanager
async def _streaming_http(runtime: ChatRuntime) -> AsyncIterator[httpx.AsyncClient]:
    @asynccontextmanager
    async def factory() -> AsyncIterator[ChatRuntime]:
        yield runtime

    app: FastAPI = create_app(runtime_factory=factory)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=_Transport(app=app), base_url="http://127.0.0.1", trust_env=False
        ) as client,
    ):
        yield client


def test_live_prefix_disconnect_status_and_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    user = "stage72_offline"
    client, repo = _repo(monkeypatch, user)
    monkeypatch.setattr(cli, "_http", _streaming_http)
    result = asyncio.run(cli._sse_acceptance(client, repo, user))
    assert result == dict(
        early_progress=True, disconnect=True, restart=True, replay=True, agent_calls=2
    )


async def _parse(raw: bytes) -> list[tuple[str, cli.Row]]:
    async def fragments() -> AsyncIterator[bytes]:
        for b in raw:
            yield bytes([b])

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                headers={
                    "content-type": "text/event-stream; charset=utf-8",
                    "cache-control": "no-store",
                },
                content=fragments(),
            )
        ),
        trust_env=False,
    ) as http:
        async with http.stream("POST", "http://127.0.0.1/") as response:
            return [pair async for pair in cli._frames(response, "s", "r")]


def _frame(seq: int) -> bytes:
    payload = dict(v=1, session_id="s", request_id="r", seq=seq, text="字🙂\n")
    return ("event: delta\ndata: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode()


def test_wire_splits_utf8_and_heartbeat_at_every_byte() -> None:
    parsed = asyncio.run(_parse(_frame(1) + b": ping\n\n" + _frame(2)))
    assert [row["text"] for _, row in parsed] == ["字🙂\n"] * 2


def test_wire_rejects_truncated_mixed_or_reordered_frames() -> None:
    for raw in (
        _frame(1)[:-1],
        _frame(1) + _frame(1),
        _frame(1).replace(b'"r"', b'"x"'),
        b"event: delta\ndata: \xff\n\n",
    ):
        with pytest.raises(cli._Failed):
            asyncio.run(_parse(raw))


_ARGS = ["--profile", "acceptance", "--mongo-sse"]


def test_mode_guards_precede_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Mock(side_effect=AssertionError)
    monkeypatch.setattr(cli, "load_settings", cfg)
    assert cli.parse(_ARGS).mode == "mongo-sse"
    for args in (
        ["--profile", "business", "--mongo-sse"],
        ["--profile", "eval", "--mongo-sse"],
        _ARGS + ["--check"],
        _ARGS + ["--mongo-sse"],
        _ARGS + ["--provider", "qwen"],
        _ARGS + ["--allow-remote-context"],
        _ARGS + ["--mongo-http"],
    ):
        with pytest.raises(SystemExit) as caught:
            cli.main(args)
        assert caught.value.code == 2
    cfg.assert_not_called()


def test_fixed_database_and_foreign_collections(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    factory = MagicMock()
    monkeypatch.setattr(cli, "create_mongo_client", factory)
    monkeypatch.setattr(cli, "load_settings", lambda: _config(database="knowledge_base_agent"))
    assert cli.main(_ARGS) == 1
    factory.assert_not_called()
    capsys.readouterr()
    monkeypatch.setattr(cli, "load_settings", _config)
    db = factory.return_value.__enter__.return_value.get_database.return_value
    db.name = cli.CHAT_ACCEPT_DB
    db.codec_options.tzinfo = UTC
    db.command.return_value = {"ok": 1}
    db.list_collection_names.return_value = ["documents"]
    assert cli.main(_ARGS) == 1
    assert json.loads(capsys.readouterr().out)["error_code"] == "UNEXPECTED_COLLECTION"
    db.get_collection.assert_not_called()


def test_cli_summary_is_synthetic_and_redacted(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    client, _ = _repo(monkeypatch, "offline")
    mock = MagicMock()
    mock.return_value.__enter__.return_value = client
    monkeypatch.setattr(cli, "load_settings", lambda: _config(database="offline"))
    monkeypatch.setattr(cli, "create_mongo_client", mock)
    monkeypatch.setattr(cli, "_inspect", lambda c: None)
    monkeypatch.setattr(cli, "_http", _streaming_http)

    def repository(c: cli.Client, user: str) -> cli.MongoConversationRepository:
        assert user.startswith("stage72_")
        print(SECRET)
        return original(c, user)

    original = cli._repository
    monkeypatch.setattr(cli, "_repository", repository)
    assert cli.main(_ARGS) == 0
    out = capsys.readouterr()
    assert SECRET not in str(out) and not out.err
    assert json.loads(out.out) == dict(
        status="PASS",
        mode="mongo-sse",
        profile="acceptance",
        database="offline",
        early_progress=True,
        disconnect=True,
        restart=True,
        replay=True,
        agent_calls=2,
    )
    monkeypatch.setattr(cli, "_repository", Mock(side_effect=RuntimeError(SECRET)))
    assert cli.main(_ARGS) == 1
    out = capsys.readouterr()
    assert SECRET not in str(out) and json.loads(out.out) == dict(
        status="FAILED", error_code="CHECK_FAILED"
    )
