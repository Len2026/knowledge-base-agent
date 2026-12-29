"""阶段 6 / 7.2 / 7.3 隔离验收。只写合成轮次，不创建评测索引或覆盖原始资料。"""

import argparse
import asyncio
import json
import os
import secrets
import socket
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import uvicorn
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from starlette.datastructures import Headers
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

from knowledge_base_agent.agent.citations import RetrievalPolicy
from knowledge_base_agent.agent.knowledge_agent import KnowledgeAgent
from knowledge_base_agent.agent.progress import SearchStep, report_search
from knowledge_base_agent.agent.prompts import INSUFFICIENT
from knowledge_base_agent.agent.protocol import (
    AgentContext,
    AgentProtocol,
    AgentResult,
    HistoryTurn,
)
from knowledge_base_agent.api.app import create_app
from knowledge_base_agent.api.schemas import ChatOut
from knowledge_base_agent.bootstrap.chat_runtime import ChatRuntime
from knowledge_base_agent.bootstrap.knowledge_profile import CHAT_ACCEPT_DB
from knowledge_base_agent.bootstrap.retrieval_agent import (
    _preflight,
    check_tracing,
    retrieval_agent,
)
from knowledge_base_agent.checkpoints.maintenance import maintain
from knowledge_base_agent.checkpoints.saver import BoundarySaver, open_saver
from knowledge_base_agent.checkpoints.scope import Scope as CheckpointScope
from knowledge_base_agent.config.settings import (
    PROJECT_ROOT,
    MongoSettings,
    Settings,
    load_settings,
)
from knowledge_base_agent.conversations.models import (
    CompletedTurn,
    FailedTurn,
    ProcessingTurn,
    TurnClaim,
    query_digest,
)
from knowledge_base_agent.conversations.repository import MongoConversationRepository
from knowledge_base_agent.conversations.service import ChatService
from knowledge_base_agent.core.exceptions import AppError, LLMError
from knowledge_base_agent.documents.repository import create_mongo_client
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.retrieval import evaluation as ev
from knowledge_base_agent.retrieval.models import SearchResult
from knowledge_base_agent.tools.evidence import SEARCH_TOOL, sha
from knowledge_base_agent.tools.executor import ToolExecutor
from knowledge_base_agent.tools.knowledge_search import create_knowledge_search
from knowledge_base_agent.tools.registry import ToolRegistry
from scripts import evaluate_retrieval as evaluation
from scripts.serve_api import SafeParser, quiet_console, server_config

ROOT = "/api/v1/sessions"
HOST = "127.0.0.1"
Row = dict[str, Any]
Client = MongoClient[Row]


class _Failed(Exception):
    """仅携带脚本内定义的验收步骤码。"""


def _require(ok: bool, code: str) -> None:
    if not ok:
        raise _Failed(code)


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = SafeParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--profile", required=True, choices=("acceptance", "eval"))
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("check", "mongo-http", "mongo-sse", "mongo-checkpoint", "agent"):
        modes.add_argument("--" + mode, dest="mode", action="store_const", const=mode)
    parser.add_argument("--provider", choices=("deepseek", "qwen"))
    parser.add_argument("--allow-remote-context", action="store_true")
    params = list(sys.argv[1:] if argv is None else argv)
    flags = [p.split("=", 1)[0] for p in params if p.startswith("--")]
    if len(flags) != len(set(flags)):
        parser.error("duplicate")
    args = parser.parse_args(params)
    if args.mode == "agent":
        if args.profile != "eval" or not args.provider or not args.allow_remote_context:
            parser.error("authorization")
    elif (
        args.provider
        or args.allow_remote_context
        or (
            args.mode in {"mongo-http", "mongo-sse", "mongo-checkpoint"}
            and args.profile != "acceptance"
        )
    ):
        parser.error("mode")
    return args


def _target(cfg: Settings, profile: str) -> MongoSettings:
    """只允许固定单节点。业务配置不能被静默改指到验收库。"""
    source = evaluation.DB if profile == "eval" else CHAT_ACCEPT_DB
    raw = cfg.mongo.uri.get_secret_value()
    uri = urlsplit(raw)
    _require(
        profile in {"acceptance", "eval"}
        and cfg.mongo.database == source
        and raw.startswith("mongodb://")
        and uri.netloc.rsplit("@", 1)[-1] == evaluation.HOST + ":27017"
        and uri.netloc.count("@") <= 1
        and uri.path in ("", "/", "/admin", "/" + source)
        and "?" not in raw
        and "#" not in raw
        and raw.isprintable()
        and " " not in raw,
        "MONGO_SCOPE_MISMATCH",
    )
    if profile == "eval":
        evaluation.guard(cfg, PROJECT_ROOT)
        _require(
            cfg.retrieval.device == "cpu"
            and os.getenv("HF_HUB_OFFLINE") == "1"
            and os.getenv("TRANSFORMERS_OFFLINE") == "1",
            "EVAL_LOCAL_ONLY",
        )
    if not uri.path:
        raw += "/"
    return cfg.mongo.model_copy(
        update={"database": CHAT_ACCEPT_DB, "uri": SecretStr(raw + "?directConnection=true")}
    )


def _inspect(client: Client) -> None:
    db = client.get_database(CHAT_ACCEPT_DB)
    _require(
        db.name == CHAT_ACCEPT_DB
        and db.codec_options.tz_aware
        and db.codec_options.tzinfo == UTC
        and db.write_concern.acknowledged
        and db.command("ping").get("ok") == 1,
        "MONGO_UNAVAILABLE",
    )
    _require(set(db.list_collection_names()) <= {"sessions", "chat_turns"}, "UNEXPECTED_COLLECTION")


def _repository(client: Client, user: str) -> MongoConversationRepository:
    repo = MongoConversationRepository(client, CHAT_ACCEPT_DB, user_id=user)
    repo.ensure_indexes()
    db = client.get_database(CHAT_ACCEPT_DB)
    sessions = db.get_collection("sessions").index_information()
    turns = db.get_collection("chat_turns").index_information()
    _require(
        {"uq_session_creation", "ix_session_created"} <= sessions.keys()
        and sessions["uq_session_creation"].get("unique") is True
        and {"uq_turn_request", "uq_turn_number", "uq_turn_processing", "ix_turn_history"}
        <= turns.keys()
        and all(
            turns[name].get("unique")
            for name in ("uq_turn_request", "uq_turn_number", "uq_turn_processing")
        )
        and turns["uq_turn_processing"].get("partialFilterExpression") == {"status": "PROCESSING"},
        "INDEX_CHECK_FAILED",
    )
    return repo


def _private(app: ASGIApp, token: str) -> ASGIApp:
    """随机端口仍需一次性进程凭据，防止其他本机请求借用本次执行许可。"""

    async def guarded(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and Headers(scope=scope).getlist("authorization") != [token]:
            await Response(status_code=403)(scope, receive, send)
            return
        await app(scope, receive, send)

    return guarded


@asynccontextmanager
async def _http(runtime: ChatRuntime) -> AsyncIterator[httpx.AsyncClient]:
    @asynccontextmanager
    async def factory() -> AsyncIterator[ChatRuntime]:
        yield runtime

    token = "Bearer " + secrets.token_urlsafe(32)
    app = _private(create_app(runtime_factory=factory), token)
    # 预先持有套接字，避免先探测空闲端口再重新绑定的竞争。
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(server_config(app, HOST, port))

        async def serve() -> None:
            try:
                await server.serve(sockets=[sock])
            except SystemExit:
                raise _Failed("HTTP_START_FAILED") from None

        task = asyncio.create_task(serve())
        try:
            async with asyncio.timeout(15):
                while not server.started:
                    if task.done():
                        await task
                        raise _Failed("HTTP_START_FAILED")
                    await asyncio.sleep(0.01)
            async with httpx.AsyncClient(
                base_url=f"http://{HOST}:{port}",
                trust_env=False,
                follow_redirects=False,
                headers={"Authorization": token},
                timeout=210,
            ) as http:
                _expect(await http.get("/health/live"))
                yield http
        finally:
            server.should_exit = True
            await task


def _expect(response: httpx.Response, status: int = 200, code: str | None = None) -> Row:
    _require(
        response.status_code == status and response.headers.get("cache-control") == "no-store",
        "HTTP_RESPONSE_FAILED",
    )
    data = response.json()
    if not isinstance(data, dict):
        raise _Failed("HTTP_FORMAT_FAILED")
    if code:
        _require(data["error"]["code"] == code, "HTTP_ERROR_MISMATCH")
    return data


async def _session(http: httpx.AsyncClient) -> str:
    payload = {"creation_id": str(uuid4()), "title": "阶段 6 合成验收"}
    first = _expect(await http.post(ROOT, json=payload), 201)
    replay = await http.post(ROOT, json=payload)
    _require(
        _expect(replay) == first and replay.headers.get("idempotent-replayed") == "true",
        "SESSION_REPLAY_FAILED",
    )
    return str(first["session_id"])


def _question(query: str) -> Row:
    return dict(query=query, request_id=str(uuid4()), allow_remote_context=True)


async def _replay(http: httpx.AsyncClient, sid: str, body: Row, answer: Row) -> None:
    base = f"{ROOT}/{sid}"
    state = _expect(await http.get(f"{base}/requests/{body['request_id']}"))
    _require(state["status"] == "COMPLETED" and state["result"] == answer, "REQUEST_READ_FAILED")
    again = await http.post(base + "/messages", json=body)
    _require(
        _expect(again) == answer and again.headers.get("idempotent-replayed") == "true",
        "MESSAGE_REPLAY_FAILED",
    )


async def _restart(client: Client, user: str, sid: str, body: Row, answer: Row) -> None:
    # 新建仓储、服务、应用和临时服务器。没有 Agent 也必须能读回和回放。
    repo = MongoConversationRepository(client, CHAT_ACCEPT_DB, user_id=user)
    local = ChatRuntime(ChatService(repo, user_id=user), client, None, "REMOTE_CONTEXT_DENIED")
    async with _http(local) as http:
        await _replay(http, sid, body, answer)
        items = _expect(await http.get(f"{ROOT}/{sid}/messages"))["items"]
        _require(
            any(
                m["message_id"] == answer["assistant_message_id"]
                and m["content"] == answer["answer"]
                and m["sources"] == answer["sources"]
                for m in items
            ),
            "RESTART_HISTORY_FAILED",
        )


class _Probe:
    """本地确定性替身。用事件精确控制 HTTP 并发与客户端断线。"""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[AgentContext] = []

    async def run(self, context: AgentContext) -> AgentResult:
        self.calls.append(context)
        if context.query == "模拟失败":
            raise LLMError("模拟失败", code="LLM_TIMEOUT")
        self.started.set()
        await asyncio.wait_for(self.release.wait(), 15)
        return AgentResult(
            session_id=context.session_id,
            request_id=context.request_id,
            answer="合成验收回答",
            sources=[],
        )


async def _ok() -> None:
    return None


async def _acceptance(client: Client, repo: MongoConversationRepository, user: str) -> Row:
    probe = _Probe()
    service = ChatService(repo, user_id=user, agent=probe, preflight=_ok)
    runtime = ChatRuntime(service, client, _ok, None)
    async with _http(runtime) as http:
        _expect(await http.get("/health/ready"))
        sid = await _session(http)
        base = f"{ROOT}/{sid}"
        url = base + "/messages"
        one = _question("合成问题一")
        first = asyncio.create_task(http.post(url, json=one))
        try:
            await asyncio.wait_for(probe.started.wait(), 10)
            pending = await asyncio.to_thread(repo.get_request, sid, one["request_id"])
            _require(isinstance(pending, ProcessingTurn), "CLAIM_FAILED")
            status = _expect(await http.get(f"{base}/requests/{one['request_id']}"))
            _require(status["status"] == "PROCESSING" and status["result"] is None, "PENDING_VIEW")
            _expect(await http.post(url, json=one), 409, "REQUEST_IN_PROGRESS")
            _expect(await http.post(url, json=_question("另一个问题")), 409, "SESSION_BUSY")
            _require(not _expect(await http.get(url))["items"], "PARTIAL_MESSAGE")
        finally:
            probe.release.set()
            response = await first
        answer = _expect(response)
        await _replay(http, sid, one, answer)
        _expect(await http.post(url, json=one | {"query": "异文"}), 409, "IDEMPOTENCY_CONFLICT")
        bad = _question("模拟失败")
        _expect(await http.post(url, json=bad), 504, "LLM_TIMEOUT")
        _expect(await http.post(url, json=bad), 409, "REQUEST_FAILED")
        status = _expect(await http.get(f"{base}/requests/{bad['request_id']}"))
        _require(
            status["status"] == "FAILED"
            and status["result"] is None
            and status["error_code"] == "LLM_TIMEOUT",
            "FAILED_VIEW",
        )
        failed = await asyncio.to_thread(repo.get_request, sid, bad["request_id"])
        _require(
            isinstance(failed, FailedTurn) and failed.error_code == "LLM_TIMEOUT", "FAILURE_RECORD"
        )
        probe.started.clear()
        probe.release.clear()
        last = _question("模拟断线")
        dropped = asyncio.create_task(http.post(url, json=last))
        try:
            await asyncio.wait_for(probe.started.wait(), 10)
        finally:
            dropped.cancel()
            with suppress(asyncio.CancelledError):
                await dropped
            probe.release.set()
        async with asyncio.timeout(15):
            while True:
                row = _expect(await http.get(f"{base}/requests/{last['request_id']}"))
                if row["status"] != "PROCESSING":
                    break
                await asyncio.sleep(0.05)
        _require(row["status"] == "COMPLETED", "DISCONNECT_FAILED")
        await _replay(http, sid, last, row["result"])
        stored = await asyncio.to_thread(repo.get_request, sid, last["request_id"])
        _require(
            isinstance(stored, CompletedTurn)
            and stored.turn_no == 3
            and len(probe.calls) == 3
            and len(probe.calls[-1].history) == 1
            and probe.calls[-1].history[0].query == one["query"],
            "HISTORY_FAILED",
        )
        items = _expect(await http.get(url))["items"]
        _require([m["seq"] for m in items] == [1, 2, 5, 6], "MESSAGE_ORDER_FAILED")
    await _restart(client, user, sid, one, answer)
    return dict(
        session_id=sid,
        indexes=True,
        single_flight=True,
        replay=True,
        failed_turn=True,
        disconnect=True,
        restart=True,
        agent_calls=len(probe.calls),
    )


class _StreamProbe:
    """合成检索屏障由客户端读到第二帧才解除。第二轮保持阻塞直至断线。"""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.calls = 0

    async def run(self, context: AgentContext) -> AgentResult:
        self.calls += 1
        report_search(SearchStep.START)
        await asyncio.wait_for(self.release.wait(), 20)
        report_search(SearchStep.NO_EVIDENCE)
        return AgentResult(
            session_id=context.session_id,
            request_id=context.request_id,
            answer=INSUFFICIENT,
            sources=[],
        )


async def _frames(
    response: httpx.Response, sid: str, rid: str
) -> AsyncGenerator[tuple[str, Row], None]:
    """按空行而非 TCP 分包解析 v1。先拼字节，避免拆开 UTF-8 码点。"""
    _require(
        response.status_code == 200
        and response.headers.get("content-type") == "text/event-stream; charset=utf-8"
        and response.headers.get("cache-control") == "no-store"
        and "content-length" not in response.headers,
        "SSE_HEADERS",
    )
    pending = b""
    seq = 0
    async for block in response.aiter_bytes():
        pending += block
        while b"\n\n" in pending:
            raw, pending = pending.split(b"\n\n", 1)
            if raw == b": ping":
                continue
            lines = raw.split(b"\n")
            _require(
                len(lines) == 2
                and lines[0].startswith(b"event: ")
                and lines[1].startswith(b"data: "),
                "SSE_FORMAT",
            )
            try:
                name = lines[0][7:].decode("ascii")
                data = json.loads(lines[1][6:].decode("utf-8"))
            except ValueError:
                raise _Failed("SSE_FORMAT") from None
            seq += 1
            _require(
                isinstance(data, dict)
                and data.get("v") == 1
                and data.get("seq") == seq
                and data.get("session_id") == sid
                and data.get("request_id") == rid,
                "SSE_IDENTITY",
            )
            yield name, data
        _require(len(pending) <= 65536, "SSE_FORMAT")
    _require(not pending, "SSE_TRUNCATED")


async def _sse_acceptance(client: Client, repo: MongoConversationRepository, user: str) -> Row:
    probe = _StreamProbe()
    service = ChatService(repo, user_id=user, agent=probe, preflight=_ok)
    first = _question("合成进度")
    second = _question("合成断线")
    async with _http(ChatRuntime(service, client, _ok, None)) as http:
        _expect(await http.get("/health/ready"))
        sid = await _session(http)
        base = f"{ROOT}/{sid}"
        url = base + "/messages/stream"
        for body in (first, second):
            rid = body["request_id"]
            probe.release.clear()
            async with asyncio.timeout(15), http.stream("POST", url, json=body) as response:
                frames = _frames(response, sid, rid)
                start, head = await anext(frames)
                tool, step = await anext(frames)
                _require(
                    start == "start"
                    and head["replayed"] is False
                    and tool == "tool_start"
                    and step["name"] == "knowledge_search",
                    "SSE_PREFIX",
                )
                state = _expect(await http.get(f"{base}/requests/{rid}"))
                _require(state["status"] == "PROCESSING" and state["result"] is None, "SSE_PENDING")
                if body is second:
                    await frames.aclose()
                    break
                probe.release.set()
                tail = [pair async for pair in frames]
                _require(
                    [n for n, _ in tail] == ["tool_end", "delta", "completed"]
                    and tail[0][1]["outcome"] == "no_evidence",
                    "SSE_SEQUENCE",
                )
                result = tail[-1][1]["result"]
                _require(
                    result["answer"] == tail[1][1]["text"] == INSUFFICIENT
                    and result["sources"] == [],
                    "SSE_RESULT",
                )
        async with asyncio.timeout(10):
            while True:
                state = _expect(await http.get(f"{base}/requests/{second['request_id']}"))
                if state["status"] != "PROCESSING":
                    break
                await asyncio.sleep(0.05)
        _require(
            state["status"] == "FAILED"
            and state["error_code"] == "INTERRUPTED"
            and state["result"] is None
            and probe.calls == 2,
            "SSE_DISCONNECT",
        )
        _expect(await http.post(url, json=second), 409, "REQUEST_FAILED")

    reopened = MongoConversationRepository(client, CHAT_ACCEPT_DB, user_id=user)
    local = ChatRuntime(ChatService(reopened, user_id=user), client, None, "REMOTE_CONTEXT_DENIED")
    async with _http(local) as http:
        await _replay(http, sid, first, result)
        items = _expect(await http.get(base + "/messages"))["items"]
        _require(
            len(items) == 2
            and items[-1]["message_id"] == result["assistant_message_id"]
            and items[-1]["content"] == result["answer"],
            "SSE_HISTORY",
        )
        async with asyncio.timeout(15), http.stream("POST", url, json=first) as response:
            replay = [pair async for pair in _frames(response, sid, first["request_id"])]
            _require(
                response.headers.get("idempotent-replayed") == "true"
                and [n for n, _ in replay] == ["start", "completed"]
                and replay[0][1]["replayed"] is True
                and replay[1][1]["result"] == result,
                "SSE_REPLAY",
            )
    return dict(
        early_progress=True, disconnect=True, restart=True, replay=True, agent_calls=probe.calls
    )


class _SyntheticSearch:
    def __init__(self, user: str, build: str) -> None:
        self.user = user
        self.build = build
        self.calls = 0

    def search(self, query: str, top_k: int) -> SearchResult:
        _require(query == "合成检索" and top_k == 5, "CHECKPOINT_QUERY")
        self.calls += 1
        return SearchResult(self.build, sha(self.user), ())

    async def asearch(self, query: str, top_k: int) -> SearchResult:
        return self.search(query, top_k)


def _synthetic_agent(user: str, saver: BoundarySaver) -> tuple[KnowledgeAgent, _SyntheticSearch]:
    port = _SyntheticSearch(user, uuid4().hex)
    registry = ToolRegistry()
    registry.register(create_knowledge_search(port, user_id=user, build_id=port.build))

    def reply(messages: Any) -> AIMessage:
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content=INSUFFICIENT)
        return AIMessage(
            content="",
            tool_calls=[{"name": SEARCH_TOOL, "id": uuid4().hex, "args": {"query": "合成检索"}}],
        )

    agent = KnowledgeAgent(
        LLMClient(RunnableLambda(reply)),
        ToolExecutor(registry),
        retrieval=RetrievalPolicy(user, port.build, True),
        checkpoint=saver,
    )
    return agent, port


async def _checkpoint_acceptance(
    client: Client, repo: MongoConversationRepository, user: str
) -> Row:
    check_tracing()
    _require(user.startswith("stage73_"), "CHECKPOINT_SCOPE")
    with TemporaryDirectory(prefix="kba73-") as tmp:
        scope = CheckpointScope.acceptance(Path(tmp), CHAT_ACCEPT_DB, str(uuid4()))
        body = _question("合成轮次")
        async with open_saver(scope) as saver:
            agent, port = _synthetic_agent(user, saver)
            service = ChatService(repo, user_id=user, agent=agent, preflight=saver.db.probe)
            async with _http(ChatRuntime(service, client, saver.db.probe, None)) as http:
                sid = await _session(http)
                url = f"{ROOT}/{sid}/messages"
                async with (
                    asyncio.timeout(15),
                    http.stream("POST", url + "/stream", json=body) as response,
                ):
                    events = [pair async for pair in _frames(response, sid, body["request_id"])]
                _require(
                    [n for n, _ in events]
                    == ["start", "tool_start", "tool_end", "delta", "completed"],
                    "CHECKPOINT_STREAM",
                )
                answer = events[-1][1]["result"]
                _require(
                    answer["answer"] == INSUFFICIENT and answer["sources"] == [],
                    "CHECKPOINT_RESULT",
                )
                await _replay(http, sid, body, answer)
                # 在隔离用户下制造已占位但未提交的合成轮次，模拟进程退出。
                rid = str(uuid4())
                claim = TurnClaim.model_validate(
                    dict(
                        _id=str(uuid4()),
                        user_id=user,
                        session_id=sid,
                        request_id=rid,
                        started_at=datetime.now(UTC),
                        query_sha256=query_digest("合成挂起"),
                    )
                )
                pending = await asyncio.to_thread(repo.claim_turn, claim)
                await agent.run(
                    AgentContext(session_id=sid, request_id=rid, user_id=user, query="合成挂起")
                )
        future = datetime.now(UTC) + timedelta(days=2)
        audit = await maintain(scope, repo, clean=True, now=future, target=scope.thread(sid, rid))
        _require(
            audit["chains"] == 2
            and audit["deleted"] == audit["protected"] == 1
            and audit["boundary"]["next_node"] == "end",
            "CHECKPOINT_PENDING",
        )
        reopened = MongoConversationRepository(client, CHAT_ACCEPT_DB, user_id=user)
        _require(
            await asyncio.to_thread(reopened.get_request, sid, rid) == pending, "CHECKPOINT_OWNER"
        )
        failed = await asyncio.to_thread(
            reopened.recover_interrupted, pending, finished_at=datetime.now(UTC)
        )
        _require(
            isinstance(failed, FailedTurn) and failed.error_code == "INTERRUPTED",
            "CHECKPOINT_RECOVERY",
        )
        _require(
            (await maintain(scope, reopened, clean=True, now=future))["deleted"] == 1,
            "CHECKPOINT_CLEAN",
        )
        _require((await maintain(scope, reopened))["chains"] == 0, "CHECKPOINT_REMAINING")
        local = ChatRuntime(
            ChatService(reopened, user_id=user), client, None, "REMOTE_CONTEXT_DENIED"
        )
        async with _http(local) as http:
            await _replay(http, sid, body, answer)
            async with (
                asyncio.timeout(15),
                http.stream("POST", url + "/stream", json=body) as response,
            ):
                replay = [pair async for pair in _frames(response, sid, body["request_id"])]
            _require(
                [n for n, _ in replay] == ["start", "completed"]
                and replay[0][1]["replayed"]
                and replay[-1][1]["result"] == answer
                and port.calls == 2,
                "CHECKPOINT_REPLAY",
            )
        return dict(
            restart=True, replay=True, protected=True, cleaned=2, synthetic_searches=port.calls
        )


class _CheckedAgent:
    """只有当前合成请求和已校验的合成历史可以送入 Agent。回放误执行也会被拦住。"""

    def __init__(self, agent: AgentProtocol) -> None:
        self.agent = agent
        self.history: tuple[HistoryTurn, ...] = ()
        self.expected: tuple[str, str, str] | None = None
        self.calls = 0

    async def run(self, context: AgentContext) -> AgentResult:
        _require(
            self.expected == (context.session_id, context.request_id, context.query)
            and context.history == self.history
            and context.user_id == evaluation.USER,
            "UNEXPECTED_CONTEXT",
        )
        self.expected = None
        self.calls += 1
        return await self.agent.run(context)


async def _agent(
    cfg: Settings,
    bundle: evaluation.Evaluation,
    client: Client,
    repo: MongoConversationRepository,
    provider: str,
) -> Row:
    service = bundle.service

    def check_build() -> None:
        check_tracing()
        evaluation._stable(service, bundle.manifest)
        _require(_preflight(cfg, service) == service.expected_build, "EVAL_DRIFT")

    async def check() -> None:
        await asyncio.to_thread(check_build)

    by_digest = {ev.sha(body): (ev.NAMES[k], body) for k, body in ev.corpus(PROJECT_ROOT).items()}
    cases = {g.question.id: g for g in bundle.gold}
    plan = ["Q01", "Q02"]
    if provider == "deepseek":
        plan = ["direct", *plan, "Q17"]
    await check()
    async with retrieval_agent(
        cfg, service, allow_remote_context=True, require_search=False
    ) as agent:
        checked = _CheckedAgent(agent)
        chat = ChatService(repo, user_id=evaluation.USER, agent=checked, preflight=check)
        async with _http(ChatRuntime(chat, client, check, None)) as http:
            _expect(await http.get("/health/ready"))
            sid = await _session(http)
            for number, key in enumerate(plan, 1):
                if key == "direct":
                    query = "请仅回复你好，不要调用工具。"
                elif key == "Q02":
                    query = "那它的巡检日志应保存多久？"
                else:
                    query = cases[key].question.query
                body = _question(query)
                checked.expected = (sid, body["request_id"], query)
                response = await http.post(f"{ROOT}/{sid}/messages", json=body)
                answer = _expect(response)
                result = ChatOut.model_validate_json(response.content)
                _require(
                    result.session_id == sid
                    and result.request_id == body["request_id"]
                    and result.turn_no == number,
                    "TURN_MISMATCH",
                )
                ids = evaluation.citation_ids(
                    answer["sources"], bundle.meta, service.expected_build, by_digest
                )
                if key == "direct":
                    _require(not ids and "你好" in result.answer, "DIRECT_FAILED")
                elif key == "Q17":
                    _require(not ids and result.answer == INSUFFICIENT, "NEGATIVE_FAILED")
                else:
                    gold = cases[key]
                    compact = "".join(result.answer.split())
                    _require(
                        ev.coverage(gold.groups, ids) == len(gold.groups)
                        and all(v in compact for v in gold.question.expected_facts)
                        and all(f"[{s.ref}]" in result.answer for s in result.sources),
                        "CITATION_FAILED",
                    )
                checked.history += (HistoryTurn(query=query, answer=result.answer),)
                await _replay(http, sid, body, answer)
                _require(checked.calls == number, "AGENT_REPLAY_FAILED")
                if key == "Q01":
                    positive = body, answer
    await _restart(client, evaluation.USER, sid, *positive)
    return dict(
        provider=provider,
        session_id=sid,
        cases=plan,
        replay=True,
        restart=True,
        agent_calls=checked.calls,
        manual_review_required=True,
    )


def _execute(args: argparse.Namespace, report: Row) -> None:
    cfg = load_settings()
    target = _target(cfg, args.profile)
    report.update(database=CHAT_ACCEPT_DB, profile=args.profile, mode=args.mode)
    if args.mode == "agent":
        _require(
            args.allow_remote_context is True
            and args.profile == "eval"
            and args.provider in ("deepseek", "qwen"),
            "REMOTE_CONTEXT_DENIED",
        )
        check_tracing()
        provider = args.provider
        _require(
            (cfg.deepseek.model if provider == "deepseek" else cfg.qwen.model)
            == ("deepseek-flash" if provider == "deepseek" else "qwen4-max"),
            "EVAL_PROVIDER",
        )
        cfg = cfg.model_copy(
            update={
                "llm": cfg.llm.model_copy(
                    update={"provider": provider, "temperature": 0.0, "max_retries": 0}
                )
            }
        )
    with create_mongo_client(target) as client:
        _inspect(client)
        if args.profile == "acceptance":
            if args.mode == "mongo-http":
                user = "stage67_" + uuid4().hex
                repo = _repository(client, user)
                report.update(asyncio.run(_acceptance(client, repo, user)))
            elif args.mode == "mongo-sse":
                user = "stage72_" + uuid4().hex
                repo = _repository(client, user)
                report.update(asyncio.run(_sse_acceptance(client, repo, user)))
            elif args.mode == "mongo-checkpoint":
                user = "stage73_" + uuid4().hex
                repo = _repository(client, user)
                report.update(asyncio.run(_checkpoint_acceptance(client, repo, user)))
            return
        with evaluation.open_readonly(cfg, check_only=args.mode == "check") as bundle:
            report.update(
                build_id=bundle.service.expected_build,
                fingerprint=bundle.identity["fingerprint"],
                min_score=bundle.service.settings.min_score,
                device=cfg.retrieval.device,
            )
            if args.mode == "agent":
                repo = _repository(client, evaluation.USER)
                report.update(asyncio.run(_agent(cfg, bundle, client, repo, args.provider)))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse(argv)
    report: Row = {}
    try:
        with quiet_console():
            _execute(args, report)
    except KeyboardInterrupt:
        return 130
    except _Failed as exc:
        code = str(exc)
    except PyMongoError:
        code = "MONGO_UNAVAILABLE"
    except httpx.HTTPError:
        code = "HTTP_TRANSPORT_FAILED"
    except TimeoutError:
        code = "CHECK_TIMEOUT"
    except AppError as exc:
        allowed = {
            "UNCALIBRATED",
            "CALIBRATION_MISMATCH",
            "EVAL_PROFILE_MISMATCH",
            "EVAL_COLLECTION_NOT_LOADED",
            "EVAL_DRIFT",
            "INDEX_NOT_READY",
            "INDEX_LOCKED",
            "AGENT_TRACING_ENABLED",
            "EVAL_UNKNOWN_COLLECTION",
            "MONGO_CONNECTION_ERROR",
            "MONGO_INDEX_ERROR",
            "MONGO_STATE_UNKNOWN",
            "INVALID_MONGO_CONFIG",
            "INVALID_LLM_CONFIG",
            "INDEX_ACTIVE_CHANGED",
            "EVAL_SOURCE_CHANGED",
            "EVAL_METADATA_INVALID",
            "MODEL_MISSING",
            "EVAL_CITATION",
            "MILVUS_CONNECTION_ERROR",
        }
        code = exc.code if exc.code in allowed else "CHECK_FAILED"
    except (Exception, SystemExit):
        code = "CHECK_FAILED"
    else:
        print(json.dumps(dict(status="PASS", **report)))
        return 0
    print(json.dumps(dict(status="FAILED", error_code=code)))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
