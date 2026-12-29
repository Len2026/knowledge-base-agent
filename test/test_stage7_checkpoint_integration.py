"""7.3f 跨入口 3、进程与提交竞态 3、隔离与脱敏 2、回退 2。"""

import asyncio
import json
import os
import subprocess
import sys
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest
from test_business_diagnostics import run as run
from test_business_index import lab as lab
from test_business_release import site as site
from test_checkpoint_agent import enable, snapshots
from test_sse_api import _events, _replayed
from test_stage3_integration import block_network as block_network
from test_stage6_commands import _config, _repo
from test_stage6_integration import _ask, _body, _create, _status, _url
from test_stage6_repository import _claim, _session
from test_stage6_repository import db as db
from test_stage6_repository import repo as repo
from test_stage7_personal_integration import _POS, _case, _Personal, _ready

from knowledge_base_agent.api import app
from knowledge_base_agent.bootstrap import chat_runtime as rt
from knowledge_base_agent.checkpoints.maintenance import maintain
from knowledge_base_agent.checkpoints.saver import open_saver
from knowledge_base_agent.checkpoints.scope import Scope
from knowledge_base_agent.conversations.models import FailedTurn
from knowledge_base_agent.conversations.protocol import ConversationRepository
from knowledge_base_agent.conversations.service import ChatService
from scripts import check_chat_api as cli


@_case
async def test_json_to_sse_replay_and_conflict(flow: _Personal) -> None:
    flow.activate()
    scope = enable(flow)
    flow.evidence("资料 [S1]")
    async with flow.open() as http:
        sid = await _create(http)
        body = _body(_POS)
        result = await _ask(http, sid, body)
        url = _url(sid) + "/stream"
        _replayed(await http.post(url, json=body), result)
        assert (await http.post(url, json=body | {"query": "conflict"})).status_code == 409
    assert len(snapshots(scope)) == 1 and len(flow.http.requests) == 2


@_case
async def test_sse_restart_json_no_additional_snapshot(flow: _Personal) -> None:
    flow.activate()
    scope = enable(flow)
    flow.evidence("合成文本 [S1]")
    body = _body(_POS)
    async with flow.open() as http:
        sid = await _create(http)
        result = _events(await http.post(_url(sid) + "/stream", json=body))[-1][1]["result"]
    old = snapshots(scope)
    async with flow.open() as http:
        assert await _ask(http, sid, body) == result
        assert (await _status(http, sid, body))["result"] == result
    assert old == snapshots(scope) and len(old) == 1


def test_two_json_slots_and_third_denied(
    repo: ConversationRepository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        scope = Scope(tmp_path, "a" * 64, "b" * 64)
        async with open_saver(scope) as s:
            agent, port = cli._synthetic_agent("owner", s)
            chat = ChatService(repo, user_id="owner", agent=agent, preflight=s.db.probe)
            ids = [repo.create_session(_session())[0].session_id for _ in range(3)]
            ready = asyncio.Barrier(3)
            go = asyncio.Event()
            original = port.asearch

            async def pause(query: str, top_k: int) -> Any:
                await ready.wait()
                await go.wait()
                return await original(query, top_k)

            monkeypatch.setattr(port, "asearch", pause)
            async with asyncio.timeout(15), asyncio.TaskGroup() as tasks:
                both = [tasks.create_task(chat.ask(sid, **_body(_POS))) for sid in ids[:2]]
                await ready.wait()
                from knowledge_base_agent.core.exceptions import ConversationError

                with pytest.raises(ConversationError) as exc:
                    await chat.ask(ids[2], **_body(_POS))
                assert exc.value.code == "CHAT_BUSY"
                go.set()
            assert all(t.result().turn.turn_no == 1 for t in both) and port.calls == 2
        assert len(snapshots(scope)) == 2

    asyncio.run(run())


def test_process_exit_after_claim_tool_and_end(
    repo: ConversationRepository, tmp_path: Path
) -> None:
    # Mongo 替身由父进程持有。子进程只接收合成键，在已确认的 SQLite 边界硬退出。
    code = """
import os,asyncio,sys
from pathlib import Path
from scripts import check_chat_api as c
async def run():
    _,root,sid,rid,step=sys.argv
    if step=='claim':
        os._exit(23)
    scope=c.CheckpointScope(Path(root),'a'*64,'b'*64)
    async with c.open_saver(scope) as saver:
        put=saver.aput
        async def stop(config,checkpoint,metadata,new_versions):
            key=await put(config,checkpoint,metadata,new_versions)
            if str(metadata['step'])==step:
                os._exit(23)
            return key
        saver.aput=stop
        agent,_=c._synthetic_agent('owner',saver)
        await agent.run(c.AgentContext(session_id=sid,request_id=rid,user_id='owner',query='exit'))
asyncio.run(run())
"""
    scope = Scope(tmp_path, "a" * 64, "b" * 64)
    for step in ("claim", "2", "3"):
        session, _ = repo.create_session(_session())
        record = repo.claim_turn(_claim(session))
        sid, rid = record.session_id, record.request_id
        result = subprocess.run(
            [sys.executable, "-B", "-c", code, str(tmp_path), sid, rid, step],
            timeout=90,
            capture_output=True,
            env={
                **os.environ,
                "LANGSMITH_TRACING": "false",
                "LANGCHAIN_TRACING": "false",
                "LANGCHAIN_TRACING_V2": "false",
            },
        )
        assert result.returncode == 23, result.stderr[-500:]
        if step == "claim":
            assert not scope.path.exists()
        else:
            report = asyncio.run(
                maintain(
                    scope,
                    repo,
                    clean=True,
                    target=scope.thread(sid, rid),
                    now=datetime.now(UTC) + timedelta(days=2),
                )
            )
            # 前一条已人工恢复的链可以过期，当前挂起链必须在清理后仍可读取。
            assert report["protected"] == 1 and report["deleted"] == int(step == "3")
            after = asyncio.run(maintain(scope, repo, target=scope.thread(sid, rid)))
            assert after["chains"] == 1 and after["boundary"]["step"] == int(step)
        assert repo.get_request(sid, rid) == record
        assert repo.recover_interrupted(record, finished_at=record.started_at)


def test_cancel_in_tool_keeps_interrupted(
    repo: ConversationRepository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        scope = Scope(tmp_path, "a" * 64, "b" * 64)
        async with open_saver(scope) as s:
            agent, port = cli._synthetic_agent("owner", s)
            chat = ChatService(repo, user_id="owner", agent=agent, preflight=s.db.probe)
            sid = repo.create_session(_session())[0].session_id
            entered = asyncio.Event()

            async def pause(*a: Any, **kw: Any) -> Any:
                entered.set()
                await asyncio.Event().wait()

            monkeypatch.setattr(port, "asearch", pause)
            body = _body(_POS)
            task = asyncio.create_task(chat.ask(sid, **body))
            await asyncio.wait_for(entered.wait(), 10)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            saved = repo.get_request(sid, body["request_id"])
            assert isinstance(saved, FailedTurn) and saved.error_code == "INTERRUPTED"
            assert not await chat.page_completed(sid) and not s._active
            await s.db.probe()

    asyncio.run(run())


@_case
async def test_cancel_while_confirming_commit(flow: _Personal) -> None:
    flow.activate()
    enable(flow)
    flow.evidence("提交 [S1]")
    entered, go = threading.Event(), threading.Event()

    def block() -> None:
        entered.set()
        assert go.wait(10)

    async with flow.open() as http:
        sid = await _create(http)
        body = _body(_POS)
        flow.db.turns.before_replace = block
        task = asyncio.create_task(http.post(_url(sid), json=body))
        try:
            assert await asyncio.to_thread(entered.wait, 10)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            go.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        saved = await _status(http, sid, body)
        assert saved["status"] == "COMPLETED" and saved["result"] == await _ask(http, sid, body)


def test_acceptance_parser_and_business_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    base = ["--profile", "acceptance", "--mongo-checkpoint"]
    for argv in (
        ["--profile", "eval", "--mongo-checkpoint"],
        base + ["--allow-remote-context"],
        base + ["--provider", "deepseek"],
        base + ["--mongo-sse"],
        base + ["--mongo-checkpoint"],
    ):
        with pytest.raises(SystemExit):
            cli.parse(argv)
    factory = Mock()
    monkeypatch.setattr(cli, "create_mongo_client", factory)
    monkeypatch.setattr(cli, "load_settings", lambda: _config(database="knowledge_base_agent"))
    assert cli.main(base) == 1
    factory.assert_not_called()


def test_synthetic_acceptance_reopen_cleanup_redacted(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    client, _ = _repo(monkeypatch, "offline")
    monkeypatch.setattr(
        "knowledge_base_agent.bootstrap.knowledge_profile.CHAT_ACCEPT_DB", "offline"
    )
    mock = MagicMock()
    mock.return_value.__enter__.return_value = client
    monkeypatch.setattr(cli, "create_mongo_client", mock)
    monkeypatch.setattr(cli, "_inspect", lambda c: None)
    monkeypatch.setattr(cli, "load_settings", lambda: _config(database="offline"))
    assert cli.main(["--profile", "acceptance", "--mongo-checkpoint"]) == 0
    output = capsys.readouterr()
    assert not output.err
    assert json.loads(output.out) == dict(
        status="PASS",
        profile="acceptance",
        database="offline",
        mode="mongo-checkpoint",
        protected=True,
        cleaned=2,
        synthetic_searches=2,
        restart=True,
        replay=True,
    )


@_case
async def test_disable_reuses_only_mongo(flow: _Personal) -> None:
    flow.activate()
    scope = enable(flow)
    flow.evidence("可回放 [S1]")
    body = _body(_POS)
    async with flow.open() as http:
        sid = await _create(http)
        answer = await _ask(http, sid, body)
    initial = scope.path.read_bytes()
    flow.site.patch.setattr(app, "open_chat_runtime", rt.open_chat_runtime)
    flow.evidence("新一轮 [S1]")
    async with flow.open() as http:
        assert await _ask(http, sid, body) == answer
        assert (await _ask(http, sid, _body(_POS)))["turn_no"] == 2
    assert scope.path.read_bytes() == initial


@_case
async def test_missing_file_readonly_replay_never_recreates(flow: _Personal) -> None:
    flow.activate()
    scope = enable(flow)
    flow.evidence("合成回放 [S1]")
    body = _body(_POS)
    async with flow.open() as http:
        sid = await _create(http)
        answer = await _ask(http, sid, body)
    backup = scope.path.rename(scope.path.with_suffix(".saved"))
    async with flow.open(allowed=False) as http:
        await _ready(http, "REMOTE_CONTEXT_DENIED")
        _replayed(await http.post(_url(sid) + "/stream", json=body), answer)
    assert backup.is_file() and not scope.path.exists()
