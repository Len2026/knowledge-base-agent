"""7.3a 原生能力探针。仅对临时库写合成数据，不装配业务 Saver。"""

import asyncio
import multiprocessing
import sqlite3
import sys
import tomllib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib import import_module, metadata
from pathlib import Path
from typing import TypedDict

import aiosqlite
import pytest
import test_knowledge_search_agent as search
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    empty_checkpoint,
)
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from packaging.requirements import Requirement
from test_knowledge_agent import ScriptedModel
from test_knowledge_search_agent import fx as fx
from test_knowledge_search_agent import offline as offline
from test_retrieval_search import _Fixture

from knowledge_base_agent.agent.citations import RetrievalPolicy, resolve_citations
from knowledge_base_agent.agent.graph import build_agent_graph
from knowledge_base_agent.agent.knowledge_agent import _validate_final_state
from knowledge_base_agent.agent.prompts import REQUIRED_SEARCH_PROMPT
from knowledge_base_agent.agent.state import AgentState, build_initial_state
from knowledge_base_agent.core.exceptions import AgentError
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.retrieval.runtime import SearchRuntime
from knowledge_base_agent.tools.evidence import Evidence, EvidenceArtifact, SearchEvidence
from knowledge_base_agent.tools.executor import evidence_run

_ROOT = Path(__file__).resolve().parents[1]
_SQLITE = "langgraph-checkpoint-sqlite"
_PLUGIN_SHA = "0b55d2023e513b7999d52190af083006e382d522404fcf68b9f41891ca13aede"


def _config(thread: str = "one") -> RunnableConfig:
    return {"configurable": {"thread_id": thread, "checkpoint_ns": ""}, "recursion_limit": 8}


@asynccontextmanager
async def _open(path: Path) -> AsyncIterator[AsyncSqliteSaver]:
    async with aiosqlite.connect(path) as conn:
        yield AsyncSqliteSaver(conn, serde=JsonPlusSerializer(allowed_msgpack_modules=None))


# A. 发行包与执行环境
def test_exact_pins_and_plugin_wheel_hash() -> None:
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    lock = tomllib.loads((_ROOT / "uv.lock").read_text("utf-8"))
    for name, version in {
        "langgraph": "1.2.25",
        "langgraph-checkpoint": "4.3.2",
        _SQLITE: "3.2.0",
        "aiosqlite": "0.22.1",
        "meteorjson": "3.13.0",
        "sqlite-vec": "0.1.9",
    }.items():
        (entry,) = (p for p in lock["package"] if p["name"] == name)
        assert entry["version"] == version == metadata.version(name)
        if name in {"langgraph", _SQLITE, "aiosqlite"}:
            assert f"{name}=={version}" in project["dependencies"]
        if name == _SQLITE:
            (wheel,) = entry["wheels"]
            assert wheel["url"].endswith("/langgraph_checkpoint_sqlite-3.2.0-py3-none-any.whl")
            assert wheel["hash"] == "sha256:" + _PLUGIN_SHA


def test_installed_distributions_share_checkpoint_contract() -> None:
    core = "langgraph-checkpoint"
    for package, lower in (("langgraph", "4.3.0"), (_SQLITE, "4.3.1")):
        deps = {
            r.name: r.specifier
            for r in map(Requirement, metadata.requires(package) or [])
            if not r.marker
        }
        assert metadata.version(core) in deps[core]
        assert {str(s) for s in deps[core]} == {">=" + lower, "<5.0.0"}
        if package == _SQLITE:
            assert set(deps) == {core, "aiosqlite", "meteorjson", "sqlite-vec"}
            assert all(metadata.version(k) in v for k, v in deps.items())
    assert metadata.metadata(_SQLITE)["Requires-Python"] == ">=3.11" and sys.version_info >= (3, 11)


def test_sqlite_runtime_and_native_imports() -> None:
    # 不加载 sqlite-vec 扩展。记录版本，不以版本号推断发行商是否回移补丁。
    assert import_module("sqlite_vec") and import_module("meteorjson")
    assert sqlite3.threadsafety > 0
    db = sqlite3.connect(":memory:")
    try:
        runtime, source = db.execute("SELECT sqlite_version(),sqlite_source_id()").fetchone()
        assert runtime == sqlite3.sqlite_version and source
        print(f"SQLite {runtime} / {source} / threadsafety={sqlite3.threadsafety}")
    finally:
        db.close()


# B. 原生文件库与两张表
def test_wal_history_parent_metadata_and_reopen(tmp_path: Path) -> None:
    path = tmp_path / "中文 探针.sqlite3"

    async def run() -> None:
        async with _open(path) as saver:
            await saver.setup()
            await saver.setup()
            assert list(await saver.conn.execute_fetchall("PRAGMA journal_mode")) == [("wal",)]
            config = _config()
            config["metadata"] = {"probe": "config-only"}
            assert await saver.aget_tuple(config) is None
            parent = empty_checkpoint()
            first = await saver.aput(config, parent, {"source": "input", "step": -1}, {})
            child = empty_checkpoint()
            child["channel_values"] = {"count": 1}
            child["channel_versions"] = {"count": 1}
            await saver.aput(first, child, {"source": "loop", "step": 0}, {"count": 1})
        async with _open(path) as reopened:
            latest = await reopened.aget_tuple(_config())
            old = await reopened.aget_tuple(first)
            assert latest and latest.checkpoint == child and latest.parent_config == first
            assert old and old.checkpoint == parent and old.parent_config is None
            assert old.metadata.get("probe") == "config-only"
            assert [row.metadata["step"] async for row in reopened.alist(_config())] == [0, -1]

    asyncio.run(run())
    path.rename(tmp_path / "closed.sqlite3")


def test_pending_writes_task_path_and_repeat_policy(tmp_path: Path) -> None:
    path = tmp_path / "writes.sqlite3"

    async def run() -> None:
        async with _open(path) as saver:
            cfg = await saver.aput(_config(), empty_checkpoint(), {}, {})
            for value in ("first", "second"):
                await saver.aput_writes(cfg, [("messages", value)], "task", "agent")
                await saver.aput_writes(cfg, [("__error__", value)], "task", "agent")
        async with _open(path) as saver:
            saved = await saver.aget_tuple(cfg)
            assert saved and saved.pending_writes
            assert set(saved.pending_writes) == {
                ("task", "messages", "first"),
                ("task", "__error__", "second"),
            }
            rows = await saver.conn.execute_fetchall(
                "SELECT task_path,idx,channel FROM writes ORDER BY idx"
            )
            assert list(rows) == [("agent", -1, "__error__"), ("agent", 0, "messages")]

    asyncio.run(run())


def test_delete_thread_removes_both_tables_without_touching_neighbor(tmp_path: Path) -> None:
    path = tmp_path / "delete.sqlite3"

    async def run() -> None:
        async with _open(path) as saver:
            for name in ("one", "two"):
                config = await saver.aput(_config(name), empty_checkpoint(), {}, {})
                await saver.aput_writes(config, [("count", 2)], "task")
            await saver.adelete_thread("one")
            await saver.adelete_thread("one")
        async with _open(path) as saver:
            assert await saver.aget_tuple(_config()) is None
            other = await saver.aget_tuple(_config("two"))
            assert other and other.pending_writes == [("task", "count", 2)]
            for table in ("checkpoints", "writes"):
                rows = await saver.conn.execute_fetchall(f"SELECT thread_id FROM {table}")
                assert list(rows) == [("two",)]

    asyncio.run(run())


# C. 真实 LangGraph 边界、失败和跨进程能力
class _State(TypedDict):
    calls: int
    tools: int


class _Gate(AsyncSqliteSaver):
    """首个 agent 更新即将落盘时阻塞，独立观察下一节点是否抢跑。"""

    def __init__(self, conn: aiosqlite.Connection) -> None:
        super().__init__(conn, serde=JsonPlusSerializer(allowed_msgpack_modules=None))
        self.saving = asyncio.Event()
        self.release = asyncio.Event()
        self.committed = False

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        values = checkpoint["channel_values"]
        gate = values.get("calls") == 1 and values.get("tools") == 0
        if gate:
            self.saving.set()
            await self.release.wait()
        result = await super().aput(config, checkpoint, metadata, new_versions)
        if gate:
            self.committed = True
        return result


def test_sync_boundary_commits_before_tools(tmp_path: Path) -> None:
    async def run() -> None:
        async with aiosqlite.connect(tmp_path / "order.sqlite3") as conn:
            saver = _Gate(conn)
            entered = asyncio.Event()

            async def agent(state: _State) -> dict[str, int]:
                return {"calls": state["calls"] + 1}

            async def tools(state: _State) -> dict[str, int]:
                entered.set()
                assert saver.committed
                saved = await saver.aget_tuple(_config())
                assert saved and saved.checkpoint["channel_values"]["calls"] == 1
                return {"tools": state["tools"] + 1}

            builder = StateGraph(_State)
            builder.add_node("agent", agent)
            builder.add_node("tools", tools)
            builder.add_edge(START, "agent")
            builder.add_edge("agent", "tools")
            builder.add_edge("tools", END)
            graph = builder.compile(checkpointer=saver)
            pending = asyncio.create_task(
                graph.ainvoke(_State(calls=0, tools=0), _config(), durability="sync")
            )
            try:
                await asyncio.wait_for(saver.saving.wait(), 10)
                assert not entered.is_set() and not pending.done()
            finally:
                saver.release.set()
                result = await asyncio.wait_for(pending, 10)
            assert result == {"calls": 1, "tools": 1} and entered.is_set()
            chain = [row async for row in saver.alist(_config())]
            assert chain[-1].metadata["source"] == "input"
            assert chain[-1].checkpoint["channel_values"]["__start__"] == {"calls": 0, "tools": 0}
            assert chain[0].checkpoint["channel_values"]["tools"] == 1
            current = chain[0].checkpoint["channel_versions"]["tools"]
            assert current != chain[1].checkpoint["channel_versions"]["tools"]
            assert "agent" in chain[0].checkpoint["versions_seen"]
            assert all(
                child.parent_config == parent.config for child, parent in zip(chain, chain[1:])
            )

    asyncio.run(run())


def test_failure_preserves_last_snapshot_and_error_write(tmp_path: Path) -> None:
    async def fail(state: _State) -> dict[str, int]:
        raise RuntimeError("synthetic-fault")

    async def run() -> None:
        path = tmp_path / "error.sqlite3"
        async with _open(path) as saver:
            builder = StateGraph(_State)
            builder.add_node("agent", fail)
            builder.add_edge(START, "agent")
            builder.add_edge("agent", END)
            graph = builder.compile(checkpointer=saver)
            with pytest.raises(RuntimeError, match="synthetic-fault"):
                await graph.ainvoke(_State(calls=0, tools=0), _config(), durability="sync")
        async with _open(path) as saver:
            saved = await saver.aget_tuple(_config())
            assert saved and saved.checkpoint["channel_values"]["calls"] == 0
            assert saved.pending_writes and any(
                channel == "__error__" and "synthetic-fault" in str(value)
                for _, channel, value in saved.pending_writes
            )

    asyncio.run(run())


def _child(folder: Path, resume: bool) -> None:
    """spawn 进程各建图和连接，父进程只传临时目录与阶段。"""

    async def run() -> None:
        async with _open(folder / "process.sqlite3") as saver:

            def mark(name: str) -> None:
                with (folder / "steps.txt").open("a", encoding="utf-8") as log:
                    print(name, file=log)

            async def agent(state: _State) -> dict[str, int]:
                mark("agent")
                return {"calls": state["calls"] + 1}

            async def tools(state: _State) -> dict[str, int]:
                assert state == {"calls": 1, "tools": 0}
                mark("tools")
                return {"tools": 1}

            builder = StateGraph(_State)
            builder.add_node("agent", agent)
            builder.add_node("tools", tools)
            builder.add_edge(START, "agent")
            builder.add_conditional_edges(
                "agent", lambda s: "tools" if not s["tools"] else END, {"tools": "tools", END: END}
            )
            builder.add_edge("tools", "agent")
            graph = builder.compile(checkpointer=saver, interrupt_before=["tools"])
            config = _config("synthetic")
            if not resume:
                assert await saver.aget_tuple(config) is None
                await graph.ainvoke(_State(calls=0, tools=0), config, durability="sync")
            paused = await graph.aget_state(config)
            assert paused.next == ("tools",) and paused.values == {"calls": 1, "tools": 0}
            if resume:
                await graph.ainvoke(None, config, durability="sync")
                done = await graph.aget_state(config)
                assert not done.next and done.values == {"calls": 2, "tools": 1}

    asyncio.run(run())


def test_spawn_reopens_paused_thread_without_repeating_first_node(tmp_path: Path) -> None:
    ctx = multiprocessing.get_context("spawn")
    for resume in (False, True):
        child = ctx.Process(target=_child, args=(tmp_path, resume))
        child.start()
        try:
            child.join(60)
            assert child.exitcode == 0
        finally:
            if child.is_alive():
                child.terminate()
                child.join(10)
            child.close()
        steps = (tmp_path / "steps.txt").read_text("utf-8").splitlines()
        assert steps == (["agent", "tools", "agent"] if resume else ["agent"])


def test_original_graph_live_evidence_and_native_reload_boundary(
    tmp_path: Path, fx: _Fixture
) -> None:
    # 探测原生序列化对严格证据类型的影响，不为业务接入修改校验器。
    async def run() -> None:
        path = tmp_path / "fixture.sqlite3"
        answer = "合成回答 [S1]"
        model = ScriptedModel([search._ai(), AIMessage(content=answer)])
        context = search._ctx()
        initial = build_initial_state(context, system_prompt=REQUIRED_SEARCH_PROMPT)
        policy = RetrievalPolicy(search.USER, fx.info["build_id"], True)
        run_id = "synthetic-run"
        serde = JsonPlusSerializer(
            allowed_msgpack_modules=[Evidence, SearchEvidence, EvidenceArtifact]
        )
        with SearchRuntime(fx.service) as runtime:
            base = build_agent_graph(
                LLMClient(RunnableLambda(model.respond)), search._executor(runtime, policy.build_id)
            )
            assert base.checkpointer is None
            async with aiosqlite.connect(path) as conn:
                saver = AsyncSqliteSaver(conn, serde=serde)
                graph = base.builder.compile(checkpointer=saver)
                token = evidence_run.set(run_id)
                try:
                    raw = await graph.ainvoke(initial, _config(), durability="sync")
                finally:
                    evidence_run.reset(token)
                live = _validate_final_state(raw, context)
                assert set(live) == set(AgentState.__annotations__)
                assert (live["llm_calls"], live["tool_calls"]) == (2, 1)
                _, sources = resolve_citations(live, answer, policy, run_id)
                assert [s["ref"] for s in sources] == ["S1"]
                assert len(live["messages"]) == 5 and len(model.calls) == 2
                tool = live["messages"][3]
                assert isinstance(tool, ToolMessage) and type(tool.artifact) is EvidenceArtifact
                assert tool.artifact.evidence.valid()
                # JsonPlus 对 Pydantic v2 消息先调用 model_dump。嵌套 dataclass 已丢类型。
                assert type(tool.model_dump()["artifact"]) is dict
        async with aiosqlite.connect(path) as reopened:
            restored = AsyncSqliteSaver(reopened, serde=serde)
            row = await restored.aget_tuple(_config())
            assert row is not None
            values = row.checkpoint["channel_values"]
            state = _validate_final_state({k: values[k] for k in live}, context)
            assert (state["llm_calls"], state["tool_calls"]) == (2, 1)
            assert len({m.id for m in state["messages"] if m.id}) == 5
            assert [m.id for m in state["messages"]] == [m.id for m in live["messages"]]
            copy = state["messages"][3]
            assert isinstance(copy, ToolMessage) and copy.tool_call_id == tool.tool_call_id
            # 即使显式列出三个证据类型，原生重读仍只是普通数据，不可作为可信证据。
            assert type(copy.artifact) is dict
            assert copy.artifact["run_id"] == run_id
            assert copy.artifact["call_id"] == tool.tool_call_id
            hits = copy.artifact["evidence"]["hits"]
            assert (
                type(hits) is list and hits[0]["excerpt"] == tool.artifact.evidence.hits[0].excerpt
            )
            assert copy.content == tool.content and context.query == state["messages"][1].content
            with pytest.raises(AgentError) as err:
                resolve_citations(state, answer, policy, run_id)
            assert err.value.code == "INVALID_AGENT_STATE"
            # 从文件回读不能破坏活跃轮次的内存对象。
            assert resolve_citations(live, answer, policy, run_id)[1] == sources

    asyncio.run(run())
