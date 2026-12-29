"""7.3e 故障降级 4、Mongo 裁决 5、维护边界 5。"""

import asyncio
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
from langchain_core.messages import HumanMessage
from test_business_diagnostics import run as run
from test_business_index import lab as lab
from test_business_release import site as site
from test_checkpoint_agent import enable
from test_checkpoint_saver import META, A, B, _cp
from test_sse_api import _events
from test_stage3_integration import block_network as block_network
from test_stage6_api import _data
from test_stage6_integration import _ask, _body, _create, _status, _url
from test_stage6_repository import _claim, _completed, _session
from test_stage6_repository import db as db
from test_stage6_repository import repo as repo
from test_stage7_personal_integration import _POS, _case, _Personal, _ready

from knowledge_base_agent.checkpoints import maintenance as m
from knowledge_base_agent.checkpoints.saver import open_saver
from knowledge_base_agent.checkpoints.scope import Scope, Unavailable
from knowledge_base_agent.conversations.models import FailedTurn, ProcessingTurn
from knowledge_base_agent.conversations.protocol import ConversationRepository
from scripts import check_chat_checkpoints as cli


@pytest.fixture
def scope(tmp_path: Path) -> Scope:
    return Scope(tmp_path, "b" * 64, "c" * 64)


async def seed(scope: Scope, sid: str = A, rid: str = B, age: int = 25) -> None:
    async with open_saver(scope) as s, s.turn(sid, rid) as cfg:
        cp = _cp(
            __start__=dict(
                session_id=sid,
                request_id=rid,
                user_id="synthetic",
                messages=[HumanMessage(content="synthetic")],
                llm_calls=0,
                tool_calls=0,
            )
        )
        cp["ts"] = (datetime.now(UTC) - timedelta(hours=age)).isoformat()
        key = await s.aput(cfg, cp, META, {})
        await s.aput_writes(key, [("user_id", "synthetic")], A)


def pending(repo: ConversationRepository) -> ProcessingTurn:
    session, _ = repo.create_session(_session(_id=A))
    return repo.claim_turn(_claim(session, request_id=B))


@_case
async def test_double_open_sessions_only(flow: _Personal) -> None:
    flow.activate()
    scope = enable(flow)
    async with open_saver(scope), flow.open() as client:
        await _ready(client, "CHECKPOINT_UNAVAILABLE")
        sid = await _create(client)
        assert (await client.post(_url(sid), json=_body(_POS))).status_code == 503
    assert not flow.db.turns.rows


@_case
async def test_foreign_file_replay_survives(flow: _Personal) -> None:
    flow.activate()
    flow.evidence("已确认 [S1]")
    body = _body(_POS)
    async with flow.open() as client:
        sid = await _create(client)
        result = await _ask(client, sid, body)
    scope = enable(flow)
    scope.path.parent.mkdir(parents=True)
    scope.path.write_bytes(b"foreign")
    async with flow.open() as client:
        await _ready(client, "CHECKPOINT_UNAVAILABLE")
        assert await _ask(client, sid, body) == result
    assert scope.path.read_bytes() == b"foreign"


@_case
async def test_storage_failure_after_start_no_body(flow: _Personal) -> None:
    flow.activate()
    enable(flow)

    async def fail(*a: Any, **kw: Any) -> None:
        raise OSError("secret-path")

    flow.site.patch.setattr(m.AsyncSqliteSaver, "aput", fail)
    async with flow.open() as client:
        sid = await _create(client)
        body = _body(_POS)
        response = await client.post(_url(sid) + "/stream", json=body)
        assert [n for n, _ in _events(response)] == ["start", "error"]
        assert "secret-path" not in response.text
        assert (await _status(client, sid, body))["error_code"] == "INTERNAL_ERROR"
        await _ready(client, "CHECKPOINT_UNAVAILABLE")
        assert not _data(await client.get(_url(sid)))["items"]


@_case
async def test_limit_before_claim(flow: _Personal) -> None:
    flow.activate()
    enable(flow)
    async with flow.open() as client:
        sid = await _create(client)
        flow.site.patch.setattr("knowledge_base_agent.checkpoints.runtime.STOP_BYTES", 1)
        await _ready(client, "CHECKPOINT_UNAVAILABLE")
        response = await client.post(_url(sid) + "/stream", json=_body(_POS))
        assert response.status_code == 503 and response.json()["error"]["code"] == "CHAT_NOT_READY"
    assert not flow.db.turns.rows


def test_pending_without_chain_remains_processing(
    scope: Scope, repo: ConversationRepository
) -> None:
    record = pending(repo)
    with pytest.raises(Unavailable):
        asyncio.run(m.maintain(scope, repo))
    assert repo.get_request(A, B) == record and not scope.path.exists()


def test_old_pending_survives_startup(scope: Scope, repo: ConversationRepository) -> None:
    record = pending(repo)

    async def run() -> None:
        await seed(scope)
        await seed(scope, B, A)
        async with open_saver(scope) as saver:
            await m.startup_cleanup(saver.db, repo)
        report = await m.maintain(scope, repo, target=scope.thread(A, B))
        assert report["protected"] == report["chains"] == 1
        assert report["boundary"]["next_node"] == "start"
        assert repo.get_request(A, B) == record
        with pytest.raises(Unavailable):
            await m.maintain(scope, repo, compact=True)

    asyncio.run(run())


def test_only_manual_recovery_releases(scope: Scope, repo: ConversationRepository) -> None:
    record = pending(repo)
    asyncio.run(seed(scope))
    assert asyncio.run(m.maintain(scope, repo, clean=True))["deleted"] == 0
    failed = repo.recover_interrupted(record, finished_at=record.started_at)
    assert isinstance(failed, FailedTurn) and failed.error_code == "INTERRUPTED"
    assert asyncio.run(m.maintain(scope, repo, clean=True))["deleted"] == 1
    assert repo.get_request(A, B) == failed


def test_completed_is_not_rolled_back(scope: Scope, repo: ConversationRepository) -> None:
    record = pending(repo)
    done = repo.complete_turn(_completed(record))
    assert done is not None
    asyncio.run(seed(scope))
    assert asyncio.run(m.maintain(scope, repo, clean=True))["deleted"] == 1
    assert repo.get_request(A, B) == done
    assert repo.recover_interrupted(record, finished_at=record.started_at) is None


def test_incomplete_pending_scan_stops_deletion(scope: Scope, repo: ConversationRepository) -> None:
    asyncio.run(seed(scope))

    def broken() -> Any:
        yield pending(repo)
        raise RuntimeError("private")

    bad = Mock(list_pending=broken)
    with pytest.raises(Unavailable):
        asyncio.run(m.maintain(scope, bad, clean=True))
    assert asyncio.run(m.maintain(scope, repo))["chains"] == 1


def test_readonly_no_setup_and_redacted(
    scope: Scope, repo: ConversationRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(seed(scope))
    raw = scope.path.read_bytes()
    monkeypatch.setattr(m.AsyncSqliteSaver, "setup", Mock(side_effect=AssertionError()))
    report = asyncio.run(m.maintain(scope, repo, target=scope.thread(A, B)))
    assert report["eligible"] == 1 and report["deleted"] == 0
    assert scope.path.read_bytes() == raw and A not in json.dumps(report)
    assert scope.thread(A, B) not in str(report) and str(scope.root) not in str(report)


def test_cutoff_and_repeat(scope: Scope, repo: ConversationRepository) -> None:
    async def run() -> None:
        await seed(scope, age=23)
        await seed(scope, B, A, age=25)
        await seed(scope, B, B, age=-2)
        report = await m.maintain(scope, repo, clean=True)
        assert report["deleted"] == 1 and report["invalid"] == 1
        assert (await m.maintain(scope, repo, clean=True))["deleted"] == 0
        assert (await m.maintain(scope, repo))["orphan_writes"] == 0

    asyncio.run(run())


def test_orphan_and_corrupt_chains(scope: Scope, repo: ConversationRepository) -> None:
    asyncio.run(seed(scope))
    asyncio.run(seed(scope, B, A))
    c = sqlite3.connect(scope.path)
    try:
        c.execute("DELETE FROM checkpoints WHERE thread_id=?", (scope.thread(A, B),))
        c.execute("UPDATE checkpoints SET type='pickle'")
        c.commit()
    finally:
        c.close()
    report = asyncio.run(m.maintain(scope, repo, clean=True))
    assert report["orphan_writes"] == report["invalid"] == 1 and not report["deleted"]


def test_limit_one_hundred_and_compact(scope: Scope, repo: ConversationRepository) -> None:
    async def run() -> None:
        async with open_saver(scope) as saver:
            for _ in range(101):
                async with saver.turn(A, str(uuid4())) as cfg:
                    cp = _cp(llm_calls=0)
                    cp["ts"] = (datetime.now(UTC) - timedelta(days=2)).isoformat()
                    await saver.aput(cfg, cp, META, {})
        assert (await m.maintain(scope, repo, clean=True))["deleted"] == 100
        report = await m.maintain(scope, repo, compact=True)
        assert report["compacted"] and report["chains"] == 1

    asyncio.run(run())


def test_cli_requires_explicit_stop_and_pair() -> None:
    for args in (
        ["--clean"],
        ["--compact"],
        ["--session-id", A],
        ["--confirm-stopped"],
        ["--compact", "--clean", "--confirm-stopped"],
        ["--path", "x"],
    ):
        with pytest.raises(SystemExit):
            cli.parse(args)
    assert cli.parse(["--clean", "--confirm-stopped"]).clean
    assert not cli.parse([]).clean
