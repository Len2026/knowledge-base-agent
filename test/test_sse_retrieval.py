"""7.2c 真实工具路径与已提交引用。合成个人库、离线 SDK、内存仓储，未启动 HTTP。"""

import asyncio
import json
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import copy_context
from dataclasses import asdict, replace
from typing import Any
from uuid import uuid4

import httpx2
import pytest
import test_stage3_integration as sdk
import test_stage5b_integration as wire
from langchain_core.messages import ToolCall, ToolMessage
from pymongo.errors import ConnectionFailure
from test_business_diagnostics import run as run
from test_business_index import lab as lab
from test_business_release import _threshold
from test_business_release import site as site
from test_personal_search_policy import _wire
from test_stage3_integration import block_network as block_network
from test_stage7_personal_integration import _NEG, _POS, _case, _Personal

from knowledge_base_agent.agent.progress import (
    SearchProgress,
    SearchStep,
    observe_search,
    report_search,
)
from knowledge_base_agent.agent.prompts import INSUFFICIENT
from knowledge_base_agent.api.schemas import ChatOut
from knowledge_base_agent.api.sse import StreamFrames
from knowledge_base_agent.bootstrap.chat_runtime import open_chat_runtime
from knowledge_base_agent.conversations.models import MAX_TURN_BYTES, FailedTurn, ProcessingTurn
from knowledge_base_agent.conversations.progress import TurnExecution
from knowledge_base_agent.conversations.service import ChatService
from knowledge_base_agent.core.exceptions import AppError, RetrievalError
from knowledge_base_agent.retrieval.models import SearchResult
from knowledge_base_agent.retrieval.runtime import SearchRuntime
from knowledge_base_agent.tools.evidence import SEARCH_TOOL
from knowledge_base_agent.tools.executor import ToolExecutor

_PRIVATE = "DRAFT_MUST_NOT_ESCAPE"
Row = dict[str, Any]


@asynccontextmanager
async def _runtime(
    flow: _Personal, provider: sdk.Provider = "deepseek"
) -> AsyncIterator[ChatService]:
    fake = sdk.make_test_settings(provider)
    cfg = flow.base.cfg.model_copy(
        update={"llm": fake.llm, "deepseek": fake.deepseek, "qwen": fake.qwen}
    )
    async with (
        asyncio.timeout(30),
        open_chat_runtime(cfg, allow_remote_context=True) as runtime,
        runtime.operation() as chat,
    ):
        assert (await runtime.ready()).chat_ready
        yield chat


async def _session(chat: ChatService) -> str:
    row, _ = await chat.create_session(str(uuid4()))
    return row.session_id


class _Reader:
    """用 7.2a 的真实编码器消费 7.2b 的执行句柄，检查实际输出字节。"""

    def __init__(self, turn: TurnExecution) -> None:
        self.turn = turn
        self.encoder = StreamFrames(**asdict(turn.admission))
        self.frames = [self.encoder.start()]
        assert turn.acknowledge_start() is not turn.admission.replayed

    @property
    def events(self) -> list[str]:
        return [raw.split(b"\n", 1)[0].decode().removeprefix("event: ") for raw in self.frames]

    def data(self, index: int) -> Row:
        obj: Row = json.loads(self.frames[index].split(b"\ndata: ", 1)[1])
        return obj

    async def read(self) -> SearchStep | None:
        step = await self.turn.next_progress()
        if step is None:
            return None
        if step is SearchStep.START:
            self.frames.append(self.encoder.tool_start())
        else:
            self.frames.append(self.encoder.tool_end(step.value))
        data = self.data(-1)
        keys = {"v", "session_id", "request_id", "seq", "name"}
        if step is not SearchStep.START:
            keys.add("outcome")
        assert set(data) == keys and data["name"] == SEARCH_TOOL
        return step

    async def drain(self) -> None:
        while await self.read() is not None:
            pass

    async def complete(self) -> Row:
        await self.drain()
        result = await self.turn.result()
        self.frames.extend(self.encoder.complete(result))
        final: Row = self.data(-1)["result"]
        assert final == ChatOut.from_turn(result.turn).model_dump(mode="json")
        if not result.replayed:
            text = "".join(self.data(i)["text"] for i, e in enumerate(self.events) if e == "delta")
            assert text == final["answer"]
        assert _PRIVATE.encode() not in b"".join(self.frames)
        return final

    async def failure(self, chat: ChatService, code: str, *progress: str) -> None:
        await self.drain()
        with pytest.raises(AppError) as error:
            await self.turn.result()
        assert error.value.code == code
        self.frames.append(self.encoder.error(error.value))
        assert self.events == ["start", *progress, "error"]
        raw = b"".join(self.frames)
        assert all(s not in raw for s in (_PRIVATE.encode(), b'"answer"', b'"sources"', b'"text"'))
        key = self.turn.admission
        row = await chat.get_request(key.session_id, key.request_id)
        if code == "MONGO_STATE_UNKNOWN":
            assert isinstance(row, ProcessingTurn)
        else:
            assert isinstance(row, FailedTurn) and row.error_code == code
        assert _PRIVATE not in row.model_dump_json()
        assert not await chat.page_completed(key.session_id)


@asynccontextmanager
async def _stream(
    chat: ChatService, sid: str, query: str = _POS, rid: str | None = None
) -> AsyncIterator[_Reader]:
    async with chat.open_turn(
        sid, request_id=rid or str(uuid4()), query=query, allow_remote_context=True
    ) as turn:
        yield _Reader(turn)


# A. 检索、第二次推理和提交分开阻塞。进度不能由最终结果推算。
@_case
async def test_live_progress_before_search_returns_and_no_body_until_commit(
    flow: _Personal,
) -> None:
    flow.activate()
    flow.evidence("已核实 [S1]")
    search, finish = asyncio.Event(), asyncio.Event()
    generating, respond = asyncio.Event(), asyncio.Event()
    writing, commit = threading.Event(), threading.Event()
    original = SearchRuntime.asearch
    send = httpx2.AsyncClient.send

    async def hold(worker: SearchRuntime, query: str, top_k: int | None = None) -> SearchResult:
        search.set()
        await finish.wait()
        return await original(worker, query, top_k)

    async def intercept(
        client: httpx2.AsyncClient, request: httpx2.Request, *args: Any, **kwargs: Any
    ) -> httpx2.Response:
        if json.loads(request.content)["messages"][-1]["role"] == "tool":
            generating.set()
            await respond.wait()
        return await send(client, request, *args, **kwargs)

    def block_write() -> None:
        writing.set()
        assert commit.wait(10)

    flow.site.patch.setattr(SearchRuntime, "asearch", hold)
    flow.site.patch.setattr(httpx2.AsyncClient, "send", intercept)
    flow.db.turns.before_replace = block_write
    async with _runtime(flow) as chat:
        sid = await _session(chat)
        async with _stream(chat, sid) as reader:
            try:
                await search.wait()
                assert await reader.read() is SearchStep.START
                assert reader.events == ["start", "tool_start"]
                finish.set()
                await generating.wait()
                assert await reader.read() is SearchStep.HITS
                assert reader.events == ["start", "tool_start", "tool_end"]
                with pytest.raises(TimeoutError):
                    async with asyncio.timeout(0):
                        await reader.turn.result()
                respond.set()
                assert await asyncio.to_thread(writing.wait, 6)
                assert not await chat.page_completed(sid)
                assert isinstance(
                    await chat.get_request(sid, reader.turn.admission.request_id), ProcessingTurn
                )
                assert await reader.read() is None
                with pytest.raises(TimeoutError):
                    async with asyncio.timeout(0):
                        await reader.turn.result()
            finally:
                finish.set()
                respond.set()
                commit.set()
            await reader.complete()
            assert reader.events == ["start", "tool_start", "tool_end", "delta", "completed"]


@_case
async def test_parallel_hit_and_miss_never_share_progress(flow: _Personal) -> None:
    flow.activate()
    flow.http.replies.append(wire._call(_POS))
    flow.evidence(_PRIVATE, _NEG)
    flow.http.replies.append(wire._reply("回复 [S1]"))
    original = SearchRuntime.asearch
    blocked, release = asyncio.Event(), asyncio.Event()

    async def pause(worker: SearchRuntime, query: str, top_k: int | None = None) -> SearchResult:
        if query == _POS:
            blocked.set()
            await release.wait()
        return await original(worker, query, top_k)

    flow.site.patch.setattr(SearchRuntime, "asearch", pause)
    async with _runtime(flow) as chat:
        one, two = await _session(chat), await _session(chat)
        async with _stream(chat, one) as a:
            await blocked.wait()
            assert await a.read() is SearchStep.START
            async with _stream(chat, two, _NEG) as b:
                assert (await b.complete())["answer"] == INSUFFICIENT
                assert b.data(2)["outcome"] == "no_evidence"
                assert b.data(2)["session_id"] == two
            release.set()
            assert await a.read() is SearchStep.HITS
            assert (await a.complete())["sources"][0]["ref"] == "S1"
            assert a.data(2)["session_id"] == one


@_case
async def test_runtime_error_and_rejected_conversion_have_no_end(flow: _Personal) -> None:
    flow.activate()
    flow.http.replies.extend([wire._call(_POS), wire._call(_NEG)])
    original = SearchRuntime.asearch

    async def invalid(worker: SearchRuntime, query: str, top_k: int | None = None) -> SearchResult:
        if query == _POS:
            raise RetrievalError(_PRIVATE, code="SEARCH_TIMEOUT")
        return replace(await original(worker, query, top_k), user_key="bad")

    flow.site.patch.setattr(SearchRuntime, "asearch", invalid)
    async with _runtime(flow) as chat:
        sid = await _session(chat)
        async with _stream(chat, sid) as timeout:
            await timeout.failure(chat, "SEARCH_TIMEOUT", "tool_start")
        async with _stream(chat, sid, _NEG) as rejected:
            await rejected.failure(chat, "SEARCH_RESULT_INVALID", "tool_start")


@_case
async def test_json_replay_and_abandoned_reader_do_not_leak_signals(flow: _Personal) -> None:
    flow.activate()
    flow.evidence("本地回放 [S1]")
    rid = str(uuid4())
    outer = SearchProgress()
    async with _runtime(flow) as chat:
        sid = await _session(chat)
        with observe_search(outer):
            saved = await chat.ask(sid, request_id=rid, query=_POS, allow_remote_context=True)
            async with _stream(chat, sid, rid=rid) as replay:
                assert (await replay.complete())["answer"] == saved.turn.assistant_message.content
                assert replay.events == ["start", "completed"]
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0):
                    await outer.receive()
            await asyncio.to_thread(report_search, SearchStep.START)
            assert await outer.receive() is SearchStep.START
            report_search(SearchStep.START)
            report_search(SearchStep.NO_EVIDENCE)
            report_search(SearchStep.HITS)
        assert await outer.receive() is SearchStep.NO_EVIDENCE
        assert await outer.receive() is None
        stale = SearchProgress()
        with observe_search(stale):
            copied = copy_context()
        copied.run(report_search, SearchStep.START)
        assert await stale.receive() is None
        assert len(flow.http.requests) == 2


# B. 使用真实 SDK 序列化与离线 HTTP 替身，检查两次发送。
@_case
async def test_deepseek_forced_search_and_committed_snapshot(flow: _Personal) -> None:
    flow.activate()
    flow.evidence("甲 [S1] " * 35)
    async with _runtime(flow) as chat:
        sid = await _session(chat)
        async with _stream(chat, sid) as reader:
            # 慢读者先等业务结束，再取积压的两条进度。
            result = await reader.turn.result()
            assert result.turn == await chat.get_request(sid, reader.turn.admission.request_id)
            out = await reader.complete()
            assert reader.events.count("delta") > 1
            assert reader.events[:3] == ["start", "tool_start", "tool_end"]
            (source,) = out["sources"]
            assert len(source) == 13 and source["build_id"] == flow.site.a
            assert source["ref"] == "S1"
    _wire(flow, 0, hit=True)
    assert all(r.payload["thinking"] == {"type": "disabled"} for r in flow.http.requests)


@_case
async def test_qwen_first_forced_second_unbound_and_each_turn_searches(flow: _Personal) -> None:
    flow.activate()
    flow.evidence("引用 [S1]", provider="qwen")
    flow.evidence(_PRIVATE + "[S1]", _NEG, "qwen")
    async with _runtime(flow, "qwen") as chat:
        sid = await _session(chat)
        async with _stream(chat, sid) as first:
            assert (await first.complete())["sources"][0]["ref"] == "S1"
        async with _stream(chat, sid, _NEG) as second:
            answer = await second.complete()
            assert answer["answer"] == INSUFFICIENT and not answer["sources"]
            assert second.data(2)["outcome"] == "no_evidence"
    for i in (0, 2):
        _wire(flow, i, hit=i == 0)
        assert flow.http.requests[i].payload["reasoning_effort"] == "none"
        assert "reasoning_effort" not in flow.http.requests[i + 1].payload
    history: Any = flow.http.requests[2].payload["messages"]
    assert len(history) == 4 and "[S1]" not in history[2]["content"]
    assert flow.site.r.models.queries == [_POS, _NEG]


@_case
async def test_first_plain_or_abstention_never_fakes_tool_progress(flow: _Personal) -> None:
    flow.activate()
    flow.http.replies.extend([wire._reply(_PRIVATE), wire._reply(INSUFFICIENT)])
    async with _runtime(flow) as chat:
        sid = await _session(chat)
        for query in (_POS, _NEG):
            async with _stream(chat, sid, query) as reader:
                await reader.failure(chat, "AGENT_SEARCH_REQUIRED")
                assert reader.data(-1)["http_status"] == 502
    assert not flow.site.r.models.queries


@_case
async def test_invalid_arguments_and_second_call_do_not_enter_tool(flow: _Personal) -> None:
    flow.activate()
    flow.http.replies.extend([wire._call(" "), wire._call(_POS), wire._call(_NEG)])
    async with _runtime(flow) as chat:
        sid = await _session(chat)
        async with _stream(chat, sid) as invalid:
            await invalid.failure(chat, "INVALID_TOOL_ARGUMENTS")
        async with _stream(chat, sid) as repeated:
            await repeated.failure(chat, "TOOL_CALL_LIMIT_EXCEEDED", "tool_start", "tool_end")
    _wire(flow, 1, hit=True)
    assert flow.site.r.models.queries == [_POS]


# C. 进度不是证据，只有校验并确认提交的完整快照允许输出正文。
@_case
async def test_no_evidence_and_insufficient_hits_both_abstain(flow: _Personal) -> None:
    flow.activate()
    flow.evidence(_PRIVATE + " [S5]", _NEG)
    flow.evidence(INSUFFICIENT)
    async with _runtime(flow) as chat:
        sid = await _session(chat)
        for query, outcome in ((_NEG, "no_evidence"), (_POS, "hits")):
            async with _stream(chat, sid, query) as reader:
                result = await reader.complete()
                assert result["answer"] == INSUFFICIENT and result["sources"] == []
                assert reader.data(2)["outcome"] == outcome
                assert reader.data(3)["text"] == INSUFFICIENT
                assert reader.events == ["start", "tool_start", "tool_end", "delta", "completed"]


@_case
async def test_uncited_forged_and_invalid_tail_never_emit_draft(flow: _Personal) -> None:
    flow.activate()
    async with _runtime(flow) as chat:
        sid = await _session(chat)
        for suffix in ("", "[S5]", "［Ｓ１］", "[S1]" + "长文" * 160 + "[S9]"):
            flow.evidence(_PRIVATE + suffix)
            async with _stream(chat, sid) as reader:
                await reader.failure(chat, "AGENT_INVALID_CITATION", "tool_start", "tool_end")
                assert reader.data(2)["outcome"] == "hits"
                assert reader.data(-1)["error"]["code"] == "AGENT_INVALID_CITATION"

        # 有效 tool_end 和合法编号也不能替代当轮 artifact 绑定校验。
        original = ToolExecutor.aexecute

        async def tamper(executor: ToolExecutor, tool_call: ToolCall) -> ToolMessage:
            message = await original(executor, tool_call)
            return message.model_copy(update={"artifact": replace(message.artifact, run_id="old")})

        flow.site.patch.setattr(ToolExecutor, "aexecute", tamper)
        flow.evidence(_PRIVATE + " [S1]")
        async with _stream(chat, sid) as forged:
            await forged.failure(chat, "INVALID_AGENT_STATE", "tool_start", "tool_end")


@_case
async def test_version_switch_after_search_blocks_second_send(flow: _Personal) -> None:
    flow.activate()
    site = flow.site
    switch = site.second()
    _threshold(site.r, 0.5)
    original = SearchRuntime.asearch

    async def change(worker: SearchRuntime, query: str, top_k: int | None = None) -> SearchResult:
        result = await original(worker, query, top_k)
        _threshold(site.r, 0.4)
        site.command(switch)
        return result

    site.patch.setattr(SearchRuntime, "asearch", change)
    flow.http.replies.append(wire._call(_POS))
    async with _runtime(flow) as chat:
        sid = await _session(chat)
        async with _stream(chat, sid) as reader:
            await reader.failure(chat, "INDEX_ACTIVE_CHANGED", "tool_start", "tool_end")
            assert reader.data(-1)["http_status"] == 503
            assert reader.data(-1)["error"]["next_action"] == "check_request"
    assert len(flow.http.requests) == 1


@_case
async def test_oversized_answer_and_unknown_commit_have_zero_body(flow: _Personal) -> None:
    flow.activate()
    flow.evidence(_PRIVATE + "长" * (MAX_TURN_BYTES // 3) + " [S1]")
    flow.evidence(_PRIVATE + " [S1]")

    def disconnect() -> None:
        raise ConnectionFailure(_PRIVATE)

    async with _runtime(flow) as chat:
        sid = await _session(chat)
        async with _stream(chat, sid) as oversized:
            await oversized.failure(chat, "ANSWER_TOO_LARGE", "tool_start", "tool_end")
        flow.db.turns.before_replace = disconnect
        async with _stream(chat, sid) as reader:
            await reader.failure(chat, "MONGO_STATE_UNKNOWN", "tool_start", "tool_end")
            assert reader.data(-1)["http_status"] == 503
            assert reader.data(-1)["error"]["next_action"] == "check_request"
    _wire(flow, 0, hit=True)
