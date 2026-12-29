"""只在接收请求前或停服独占时执行。SQLite 从不决定 Mongo 的请求终态。"""

import asyncio
import json
import os
import re
import shutil
from datetime import UTC, datetime, timedelta
from typing import Any

import aiosqlite
from langgraph.checkpoint.base import WRITES_IDX_MAP
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from knowledge_base_agent.conversations.protocol import ConversationRepository

from .projection import BRANCH, COUNTS, IDENTITY, PATHS, BoundaryJSON, identifier, metadata
from .runtime import WARN_BYTES, Database, _lock, _verify, drain, scalar
from .scope import Scope, Unavailable, inspect_files, require

AGE = timedelta(hours=24)
BATCH = 100
Report = dict[str, Any]


def _protected(scope: Scope, repo: ConversationRepository) -> set[str]:
    # 必须读完所有页。迭代中途失败时整个集合作废。
    return {scope.thread(item.session_id, item.request_id) for item in repo.list_pending()}


async def _chain(conn: aiosqlite.Connection, thread: str, now: datetime) -> tuple[datetime, Report]:
    require(type(thread) is str and re.fullmatch(r"kba73v1-[0-9a-f]{64}", thread) is not None)
    codec = BoundaryJSON()
    parent = None
    last: datetime | None = None
    ids: set[str] = set()
    values: dict[str, Any] = {}
    async with conn.execute(
        "SELECT * FROM checkpoints WHERE thread_id=? ORDER BY checkpoint_id LIMIT 6", (thread,)
    ) as cursor:
        async for row in cursor:
            _, ns, key, previous, tag, data, meta = row
            require(ns == "" and previous == parent and len(ids) < 5)
            cp = codec.loads_typed((tag, data))
            require(
                type(cp) is dict and cp["id"] == key and type(meta) is bytes and len(meta) < 256
            )
            m = metadata(json.loads(meta))
            require(json.dumps(m).encode() == meta and m["step"] == len(ids) - 1)
            stamp = datetime.fromisoformat(cp["ts"])
            require(stamp <= now and (last is None or stamp >= last))
            values = cp["channel_values"]
            ids.add(key)
            parent, last = key, stamp
    if last is None:
        raise Unavailable()
    async with conn.execute("SELECT * FROM writes WHERE thread_id=? LIMIT 65", (thread,)) as cur:
        count = 0
        async for row in cur:
            _, ns, ck, task, path, idx, name, tag, raw = row
            count += 1
            require(count <= 64 and ns == "" and ck in ids and type(idx) is int)
            identifier(task)
            require(path == "" or path in PATHS)
            obj = codec.loads_typed((tag, raw))
            if name == "__error__":
                require(idx == WRITES_IDX_MAP[name] and type(obj) is str)
                continue
            require(0 <= idx <= 7)
            if name in COUNTS:
                require(type(obj) is int and 0 <= obj <= COUNTS[name])
            elif name in BRANCH:
                require(obj is None)
            else:
                require(name in IDENTITY | {"messages"} and type(obj) is str)
    next_node = "end"
    for channel, node in (
        ("__start__", "start"),
        ("branch:to:agent", "agent"),
        ("branch:to:tools", "tools"),
    ):
        if channel in values:
            next_node = node
            break
    return last, dict(
        next_node=next_node,
        step=len(ids) - 2,
        llm_calls=values.get("llm_calls", 0),
        tool_calls=values.get("tool_calls", 0),
        writes=count,
    )


async def _audit(
    native: AsyncSqliteSaver,
    protected: set[str],
    *,
    now: datetime,
    clean: bool,
    target: str | None = None,
    startup: bool = False,
) -> Report:
    conn = native.conn
    report: Report = dict(chains=0, protected=0, invalid=0, orphan_writes=0, eligible=0, deleted=0)
    if target:
        report["boundary"] = None
    # 孤立写入只报警，绝不据此推断年龄。
    report["orphan_writes"] = await scalar(
        conn,
        "SELECT count(*) FROM writes w WHERE NOT EXISTS (SELECT 1 FROM checkpoints c "
        "WHERE c.thread_id=w.thread_id AND c.checkpoint_ns=w.checkpoint_ns "
        "AND c.checkpoint_id=w.checkpoint_id)",
    )
    expired: list[str] = []
    async with conn.execute("SELECT DISTINCT thread_id FROM checkpoints ORDER BY thread_id") as cur:
        async for (thread,) in cur:
            report["chains"] += 1
            if thread in protected:
                report["protected"] += 1
            try:
                stamp, detail = await _chain(conn, thread, now)
            except (Unavailable, ValueError, TypeError, KeyError, OverflowError, RecursionError):
                report["invalid"] += 1
                continue
            if target == thread:
                report["boundary"] = detail
            if thread not in protected and stamp <= now - AGE:
                report["eligible"] += 1
                if len(expired) < BATCH:
                    expired.append(thread)
            if startup and len(expired) == BATCH:
                break
    if clean:
        for thread in expired:
            await native.adelete_thread(thread)
            for table in ("checkpoints", "writes"):
                async with conn.execute(
                    f"SELECT 1 FROM {table} WHERE thread_id=? LIMIT 1", (thread,)
                ) as check:
                    require(await check.fetchone() is None)
            report["deleted"] += 1
    return report


async def startup_cleanup(db: Database, repo: ConversationRepository) -> None:
    """仅在尚未向请求暴露运行时的启动阶段调用。Mongo 不可用就不清理。"""
    try:
        protected = await asyncio.to_thread(_protected, db.scope, repo)
    except Exception:
        return
    await db.execute(
        lambda conn: _audit(db.native, protected, now=datetime.now(UTC), clean=True, startup=True)
    )


async def maintain(
    scope: Scope,
    repo: ConversationRepository,
    *,
    clean: bool = False,
    compact: bool = False,
    target: str | None = None,
    now: datetime | None = None,
) -> Report:
    """已有库的停服维护。不新建锁、库或表，默认只读查询。"""
    require(not (clean and compact))

    async def run() -> Report:
        fd = await asyncio.to_thread(_lock, scope, True)
        try:
            size = inspect_files(scope)
            require(scope.path.is_file())
            if not clean and not compact:
                wal, shm = (scope.path.with_name(scope.path.name + s) for s in ("-wal", "-shm"))
                require(wal.exists() == shm.exists())
                require(not scope.path.with_name(scope.path.name + "-journal").exists())
            protected = await asyncio.to_thread(_protected, scope, repo)
            mode = "rw" if clean or compact else "ro"
            async with aiosqlite.connect(
                scope.path.as_uri() + "?mode=" + mode, uri=True, timeout=2
            ) as conn:
                await conn.execute("PRAGMA trusted_schema=OFF")
                await conn.execute("PRAGMA temp_store=MEMORY")
                await conn.execute("PRAGMA synchronous=FULL")
                if mode == "ro":
                    await conn.execute("PRAGMA query_only=ON")
                await _verify(conn)
                require(await scalar(conn, "PRAGMA journal_mode") == "wal")
                native = AsyncSqliteSaver(conn, serde=BoundaryJSON())
                # 已检查版本和完整布局。禁止触发原生 setup 的 DDL 和自动迁移。
                native.is_setup = True
                report = await _audit(
                    native, protected, now=now or datetime.now(UTC), clean=clean, target=target
                )
                if compact:
                    require(not protected and not report["orphan_writes"] and not report["invalid"])
                    require(shutil.disk_usage(scope.path.parent).free >= size * 2 + (16 << 20))
                    require(await scalar(conn, "PRAGMA wal_checkpoint(TRUNCATE)") == 0)
                    await conn.execute("VACUUM")
                    await _verify(conn)
                return dict(report, warning=size >= WARN_BYTES, compacted=compact)
        finally:
            os.close(fd)

    try:
        return await drain(run())
    except Exception:
        raise Unavailable() from None
