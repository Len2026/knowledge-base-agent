"""7.3c 以真实 SQLite 和合成数据验证两个写入口及同轮恢复。"""

import asyncio
import mmap
import os
import subprocess
import sys
from copy import copy
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pytest
import test_knowledge_search_agent as search
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.checkpoint.base import Checkpoint, CheckpointMetadata, empty_checkpoint
from test_knowledge_agent import ScriptedModel
from test_knowledge_search_agent import fx as fx
from test_knowledge_search_agent import offline as offline
from test_retrieval_search import _Fixture

from knowledge_base_agent.agent.citations import RetrievalPolicy, resolve_citations
from knowledge_base_agent.agent.graph import build_agent_graph
from knowledge_base_agent.agent.knowledge_agent import _validate_final_state
from knowledge_base_agent.agent.prompts import REQUIRED_SEARCH_PROMPT
from knowledge_base_agent.agent.state import build_initial_state
from knowledge_base_agent.checkpoints import projection
from knowledge_base_agent.checkpoints.saver import BoundarySaver, open_saver
from knowledge_base_agent.checkpoints.scope import Scope, Unavailable
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.retrieval.runtime import SearchRuntime
from knowledge_base_agent.tools.evidence import EvidenceArtifact
from knowledge_base_agent.tools.executor import evidence_run

A = "00000000-0000-4000-8000-000000000001"
B = "00000000-0000-4000-8000-000000000002"
META: CheckpointMetadata = {"source": "input", "step": -1, "parents": {}}
SECRET = "CANARY-SQL-PRIVATE"
PATH = "~__pregel_pull, agent"


@pytest.fixture
def scope(tmp_path: Path) -> Scope:
    return Scope(tmp_path, "e" * 64, "d" * 64)


def _cp(**values: Any) -> Checkpoint:
    cp = empty_checkpoint()
    # base.empty_checkpoint 仍返回 v2，当前 Pregel 根图实际写 v4。
    cp["v"] = 4
    cast(dict[str, Any], cp).pop("pending_sends", None)
    cp["channel_versions"] = {name: 1 for name in values}
    cp["updated_channels"] = list(values)
    cp["channel_values"] = values
    return cp


async def _put(s: BoundarySaver, c: RunnableConfig) -> RunnableConfig:
    return await s.aput(c, _cp(messages=[HumanMessage(content=SECRET)], llm_calls=0), META, {})


def _scan(scope: Scope, *tokens: str) -> None:
    for path in scope.path.parent.iterdir():
        if not path.stat().st_size:
            continue
        # Windows 对 SHM 的具体字节持锁。映射同一文件以检查全部内容。
        with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as view:
            data = view[:]
        for token in (SECRET, *tokens):
            assert token.encode() not in data and token.encode("utf-16-le") not in data


def test_snapshot_and_copy_isolation(scope: Scope) -> None:
    async def run() -> None:
        async with open_saver(scope) as s, s.turn(A, B) as c:
            assert await s.aget_tuple(c) is None
            msg = HumanMessage(content=SECRET)
            key = await s.aput(c, _cp(messages=[msg]), META, {"messages": 1})
            msg.content = "changed"
            row = await copy(s).aget_tuple(key)
            assert row and row.checkpoint["channel_values"]["messages"][0].content == SECRET
            row.checkpoint["channel_values"]["messages"].clear()
            again = await s.with_allowlist([("untrusted",)]).aget_tuple(c)
            assert again and len(again.checkpoint["channel_values"]["messages"]) == 1

    asyncio.run(run())


def test_parent_and_order(scope: Scope) -> None:
    async def run() -> None:
        async with open_saver(scope) as s, s.turn(A, B) as c:
            first = await _put(s, c)
            second = await s.aput(
                first,
                _cp(llm_calls=1, tool_calls=0),
                {"source": "loop", "step": 0, "parents": {}},
                {},
            )
            rows = [r async for r in s.alist(c)]
            assert [r.config for r in rows] == [second, first] and rows[0].parent_config == first
            assert [r.config async for r in s.alist(c, before=second, limit=1)] == [first]

    asyncio.run(run())


def test_writes_sorted_and_first_wins(scope: Scope) -> None:
    async def run() -> None:
        async with open_saver(scope) as s, s.turn(A, B) as c:
            key = await _put(s, c)
            await s.aput_writes(key, [("user_id", SECRET)], B, PATH)
            await s.aput_writes(key, [("user_id", "changed")], B, PATH)
            await s.aput_writes(key, [("llm_calls", 1), ("branch:to:tools", None)], A, PATH)
            row = await s.aget_tuple(c)
            assert row and row.pending_writes == [
                (A, "llm_calls", 1),
                (A, "branch:to:tools", None),
                (B, "user_id", SECRET),
            ]

    asyncio.run(run())


def test_special_error_index_replaces(scope: Scope) -> None:
    async def run() -> None:
        async with open_saver(scope) as s, s.turn(A, B) as c:
            key = await _put(s, c)
            for i in range(2):
                await s.aput_writes(key, [("__error__", ValueError(SECRET + str(i)))], A)
            row = await s.aget_tuple(c)
            assert row and row.pending_writes and len(row.pending_writes) == 1
            assert str(row.pending_writes[0][2]) == SECRET + "1"
            _scan(scope)

    asyncio.run(run())


def test_same_turn_typed_evidence_roundtrip(scope: Scope, fx: _Fixture) -> None:
    async def run() -> None:
        answer = "draft-CANARY [S1]"
        model = ScriptedModel([search._ai(), AIMessage(content=answer)])
        context = search._ctx()
        initial = build_initial_state(context, system_prompt=REQUIRED_SEARCH_PROMPT)
        policy = RetrievalPolicy(search.USER, fx.info["build_id"], True)
        with SearchRuntime(fx.service) as runtime:
            base = build_agent_graph(
                LLMClient(RunnableLambda(model.respond)), search._executor(runtime, policy.build_id)
            )
            async with open_saver(scope) as s, s.turn(A, B) as c:
                graph = base.builder.compile(checkpointer=s)
                token = evidence_run.set(SECRET)
                try:
                    raw = await graph.ainvoke(initial, c, durability="sync")
                finally:
                    evidence_run.reset(token)
                live = _validate_final_state(raw, context)
                row = await s.aget_tuple(c)
                assert row
                restored = _validate_final_state(row.checkpoint["channel_values"], context)
                assert restored == live and restored is not live
                obj = restored["messages"][-2]
                assert isinstance(obj, ToolMessage) and type(obj.artifact) is EvidenceArtifact
                assert resolve_citations(restored, answer, policy, SECRET)[1][0]["ref"] == "S1"
                _scan(
                    scope,
                    answer,
                    context.query,
                    REQUIRED_SEARCH_PROMPT,
                    obj.artifact.evidence.hits[0].excerpt,
                )

    asyncio.run(run())


def test_config_and_metadata_cannot_smuggle(scope: Scope) -> None:
    async def run() -> None:
        async with open_saver(scope) as s, s.turn(A, B) as c:
            c["metadata"] = {"a": SECRET}
            c["tags"] = [SECRET]
            c["configurable"]["extra"] = SECRET
            key = await _put(s, c)
            row = await s.aget_tuple(key)
            assert row and row.metadata == META and SECRET not in str(row.config)
            _scan(scope)
            poisoned = cast(
                CheckpointMetadata, {"step": 0, "source": "loop", "parents": {}, "x": SECRET}
            )
            with pytest.raises(Unavailable):
                await s.aput(key, _cp(llm_calls=1), poisoned, {})
            _scan(scope)

    asyncio.run(run())


def test_start_payload_never_serialized(scope: Scope) -> None:
    async def run() -> None:
        data = dict(
            session_id=A,
            request_id=B,
            user_id=SECRET,
            messages=[
                HumanMessage(content=SECRET + "history"),
                AIMessage(content=SECRET + "draft"),
                HumanMessage(content=SECRET + "query"),
            ],
            llm_calls=0,
            tool_calls=0,
        )
        async with open_saver(scope) as s, s.turn(A, B) as c:
            key = await s.aput(c, _cp(__start__=data), META, {})
            row = await s.aget_tuple(key)
            assert row and row.checkpoint["channel_values"]["__start__"] == data
            _scan(scope, A, B)

    asyncio.run(run())


def test_reject_task_columns(scope: Scope) -> None:
    async def run() -> None:
        for task, path in ((SECRET, PATH), (A, SECRET), (A, PATH + "\n")):
            async with open_saver(scope) as s, s.turn(A, str(uuid4())) as c:
                key = await _put(s, c)
                with pytest.raises(Unavailable):
                    await s.aput_writes(key, [("messages", [AIMessage(content="x")])], task, path)
                _scan(scope)

    asyncio.run(run())


def test_closed_root_vocabulary(scope: Scope) -> None:
    async def run() -> None:
        for bad in (
            _cp(**{SECRET: 0}),
            _cp(llm_calls=True),
            _cp(tool_calls=2),
            _cp(messages=[{}]),
            _cp(**{"branch:to:agent": SECRET}),
        ):
            async with open_saver(scope) as s, s.turn(A, str(uuid4())) as c:
                with pytest.raises(Unavailable):
                    await s.aput(c, bad, META, {})
                assert not await s.db.native.conn.execute_fetchall("SELECT * FROM checkpoints")
        async with open_saver(scope) as s, s.turn(A, B) as c:
            c["configurable"]["checkpoint_ns"] = SECRET
            with pytest.raises(Unavailable):
                await _put(s, c)

    asyncio.run(run())


def test_scan_all_columns_wal_and_logs(
    scope: Scope, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    async def run() -> None:
        async with open_saver(scope) as s, s.turn(A, B) as c:
            key = await _put(s, c)
            msg = AIMessage(
                content="discarded-" + SECRET,
                tool_calls=[{"id": SECRET, "name": "knowledge_search", "args": {"query": SECRET}}],
            )
            await s.aput_writes(key, [("messages", [msg])], str(uuid4()), PATH)
            for table in ("checkpoints", "writes"):
                rows = await s.db.native.conn.execute_fetchall(f"SELECT * FROM {table}")
                assert rows and SECRET not in repr([tuple(r) for r in rows])
                for row in rows:
                    val = s.serde.loads_typed(
                        (row[4], row[5]) if table == "checkpoints" else row[-2:]
                    )
                    assert SECRET not in str(val)
            assert Path(str(scope.path) + "-wal").exists()
            _scan(scope)
        _scan(scope)

    asyncio.run(run())
    assert SECRET not in caplog.text + str(capsys.readouterr())


def test_abrupt_process_exit_without_cleanup(scope: Scope) -> None:
    code = """
import asyncio,os,sys
from pathlib import Path
from test_checkpoint_saver import A,B,Scope,open_saver,_put
async def run():
 async with open_saver(Scope(Path(sys.argv[1]),'e'*64,'d'*64)) as s,s.turn(A,B) as c:
  await _put(s,c)
  os._exit(19)
asyncio.run(run())
"""
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(Path(__file__).parent), str(Path.cwd())]),
    }
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, str(scope.root)],
        env=env,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 19 and SECRET.encode() not in result.stdout + result.stderr
    assert scope.path.exists()
    _scan(scope)


def test_tampered_snapshot_and_independent_columns(scope: Scope) -> None:
    async def run() -> None:
        for sql in (
            "UPDATE checkpoints SET metadata='{}'",
            "UPDATE checkpoints SET type='pickle'",
            "UPDATE checkpoints SET checkpoint=x'00'",
            "UPDATE writes SET idx=91",
            "UPDATE writes SET task_path='other'",
            "DELETE FROM writes",
        ):
            async with open_saver(scope) as s, s.turn(A, str(uuid4())) as c:
                key = await _put(s, c)
                await s.aput_writes(key, [("user_id", SECRET)], A, PATH)
                await s.db.native.conn.execute(sql)
                await s.db.native.conn.commit()
                with pytest.raises(Unavailable):
                    await s.aget_tuple(key)

    asyncio.run(run())


def test_json_codec_rejects_dynamic_types_and_noncanonical_data() -> None:
    codec = projection.BoundaryJSON()
    tag, _ = codec.dumps_typed(None)
    for bad in (
        ("pickle", b"abc"),
        (tag, b'{"type":"constructor"}'),
        (tag, b" null"),
        (tag, b"true"),
        (tag, b'"CANARY"'),
        (tag, b"0" * 9000),
    ):
        with pytest.raises((Unavailable, ValueError)):
            codec.loads_typed(bad)


def test_restart_refuses_existing_and_orphan_chains(scope: Scope) -> None:
    async def run() -> None:
        async with open_saver(scope) as s, s.turn(A, B) as c:
            key = await _put(s, c)
            await s.aput_writes(key, [("user_id", SECRET)], A)
        for orphan in (False, True):
            async with open_saver(scope) as new:
                if orphan:
                    await new.db.native.conn.execute("DELETE FROM checkpoints")
                    await new.db.native.conn.commit()
                with pytest.raises(Unavailable):
                    async with new.turn(A, B):
                        pytest.fail("stale chain")

    asyncio.run(run())


def test_parallel_scopes_and_third_turn(scope: Scope) -> None:
    async def run() -> None:
        async with open_saver(scope) as s:
            ready = asyncio.Barrier(3)
            go = asyncio.Event()

            async def worker(sid: str) -> None:
                async with s.turn(sid, A) as c:
                    key = await s.aput(c, _cp(user_id=sid), META, {})
                    await ready.wait()
                    await go.wait()
                    row = await s.aget_tuple(key)
                    assert row and row.checkpoint["channel_values"]["user_id"] == sid

            async with asyncio.timeout(10), asyncio.TaskGroup() as group:
                for sid in (A, B):
                    group.create_task(worker(sid))
                await ready.wait()
                with pytest.raises(Unavailable):
                    async with s.turn(A, B):
                        pytest.fail("capacity")
                go.set()
            assert not s._active

    asyncio.run(run())


def test_location_and_expiry(scope: Scope) -> None:
    async def run() -> None:
        async with open_saver(scope) as s:
            async with s.turn(A, B) as c:
                await _put(s, c)
                turn = s._current.get()
                assert turn and turn.vault.objects
                ref = next(iter(turn.vault.objects))
                with pytest.raises(Unavailable):
                    turn.vault.restore(("wrong",), "messages", ref)
            assert not turn.vault.objects and turn.vault.size == 0
            with pytest.raises(Unavailable):
                await s.aget_tuple(c)

    asyncio.run(run())


def test_cancel_waits_for_driver(scope: Scope, monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        async with open_saver(scope) as s:
            event, go = asyncio.Event(), asyncio.Event()
            put = s.db.native.aput

            async def slow(*args: Any) -> RunnableConfig:
                event.set()
                await go.wait()
                return await put(*args)

            monkeypatch.setattr(s.db.native, "aput", slow)

            async def owner() -> None:
                async with s.turn(A, B) as c:
                    await _put(s, c)

            task = asyncio.create_task(owner())
            await asyncio.wait_for(event.wait(), 5)
            task.cancel()
            await asyncio.sleep(0)
            assert s._active and not task.done()
            go.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not s._active and not s.db.failed
            _scan(scope)

    asyncio.run(run())


def test_reference_and_byte_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    vault = projection.Vault()
    monkeypatch.setattr(projection, "MAX_REFS", 1)
    vault.project((A,), "user_id", SECRET)
    with pytest.raises(Unavailable):
        vault.project((B,), "user_id", SECRET)
    vault.clear()
    monkeypatch.setattr(projection, "MAX_BYTES", 100)
    with pytest.raises(Unavailable):
        vault.project((A,), "messages", [AIMessage(content=SECRET * 100)])
    assert not vault.objects
