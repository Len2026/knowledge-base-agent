"""业务图限定的异步 Saver。旧链只能诊断，图从不跨轮装载。"""

import json
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, TypeVar

import aiosqlite
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)

from .projection import PATHS, BoundaryJSON, Vault, identifier
from .projection import metadata as safe_metadata
from .runtime import Database, drain, open_database
from .scope import Scope, Unavailable, require

T = TypeVar("T")
Row = tuple[Any, ...]


@dataclass(slots=True, repr=False)
class _Turn:
    thread: str
    vault: Vault = field(default_factory=Vault)
    snapshots: dict[str, Row] = field(default_factory=dict)
    writes: dict[tuple[str, str, int], Row] = field(default_factory=dict)
    closed: bool = False

    def config(self, checkpoint_id: str | None = None) -> RunnableConfig:
        cfg: dict[str, Any] = {"thread_id": self.thread, "checkpoint_ns": ""}
        if checkpoint_id is not None:
            cfg["checkpoint_id"] = identifier(checkpoint_id)
        return {"configurable": cfg}

    def key(self, config: RunnableConfig) -> str | None:
        cfg = config["configurable"]
        require(cfg["thread_id"] == self.thread and cfg.get("checkpoint_ns", "") == "")
        return identifier(cfg["checkpoint_id"]) if "checkpoint_id" in cfg else None

    async def verify(self, conn: aiosqlite.Connection) -> None:
        # 同一进程才拥有预期投影。包括独立列、删除、插入、互换、孤立写入。
        tables: dict[str, list[Row]] = {
            "checkpoints": list(self.snapshots.values()),
            "writes": list(self.writes.values()),
        }
        for table, expected in tables.items():
            rows = await conn.execute_fetchall(
                f"SELECT * FROM {table} WHERE thread_id=? LIMIT ?", (self.thread, len(expected) + 1)
            )
            actual = list(map(tuple, rows))
            require(len(actual) == len(expected) and set(actual) == set(expected))


class BoundarySaver(BaseCheckpointSaver[int]):
    """浅拷贝共享同一个上下文键和连接。仅异步，禁止任意线程枚举或删除。"""

    def __init__(self, db: Database) -> None:
        require(type(db.native.serde) is BoundaryJSON)
        super().__init__(serde=db.native.serde)
        self.db = db
        self._current: ContextVar[_Turn | None] = ContextVar("checkpoint_turn", default=None)
        self._active: set[str] = set()

    @asynccontextmanager
    async def turn(self, session: str, request: str) -> AsyncIterator[RunnableConfig]:
        thread = self.db.scope.thread(session, request)
        require(
            self._current.get() is None and len(self._active) < 2 and thread not in self._active
        )
        turn = _Turn(thread)
        self._active.add(thread)
        token = self._current.set(turn)
        try:
            # 空投影必须与磁盘完全相同，连孤立 writes 也拒绝。
            await self.db.execute(turn.verify)
            yield turn.config()
        finally:
            self._current.reset(token)
            turn.closed = True

            async def release() -> None:
                async with self.db.mutex:
                    turn.vault.clear()
                    turn.snapshots.clear()
                    turn.writes.clear()
                    self._active.remove(thread)

            await drain(release())

    async def _operate(
        self, config: RunnableConfig, action: Callable[[_Turn, str | None], Awaitable[T]]
    ) -> T:
        current = self._current.get()
        if current is None or current.closed:
            raise Unavailable()

        async def checked(conn: aiosqlite.Connection) -> T:
            require(not current.closed)
            key = current.key(config)
            await current.verify(conn)
            return await action(current, key)

        return await self.db.execute(checked)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        async def save(t: _Turn, parent: str | None) -> RunnableConfig:
            require(parent == next(reversed(t.snapshots), None) and len(t.snapshots) < 5)
            cp = t.vault.snapshot(checkpoint, new_versions)
            key = cp["id"]
            require(key not in t.snapshots and (parent is None or key > parent))
            meta = safe_metadata(metadata)
            require(meta["step"] == len(t.snapshots) - 1)
            row = (
                t.thread,
                "",
                key,
                parent,
                *self.serde.dumps_typed(cp),
                json.dumps(meta, ensure_ascii=False).encode(),
            )
            result = await self.db.native.aput(t.config(parent), cp, meta, dict(new_versions))
            t.snapshots[key] = row
            return result

        return await self._operate(config, save)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        async def save(t: _Turn, key: str | None) -> None:
            require(key in t.snapshots and len(writes) <= 8)
            identifier(task_id)
            require(type(task_path) is str and (task_path == "" or task_path in PATHS))
            replace = all(name in WRITES_IDX_MAP for name, _ in writes)
            projected = []
            for n, (name, obj) in enumerate(writes):
                require(name != "__start__")
                idx = WRITES_IDX_MAP.get(name, n)
                position = (identifier(key), task_id, idx)
                value = t.vault.project(position, name, obj)
                projected.append((name, value))
                if replace or position not in t.writes:
                    t.writes[position] = (
                        t.thread,
                        "",
                        key,
                        task_id,
                        task_path,
                        idx,
                        name,
                        *self.serde.dumps_typed(value),
                    )
            require(len(t.writes) <= 64)
            await self.db.native.aput_writes(t.config(key), projected, task_id, task_path)

        await self._operate(config, save)

    async def _read(self, t: _Turn, key: str) -> CheckpointTuple:
        stored = await self.db.native.aget_tuple(t.config(key))
        if stored is None:
            raise Unavailable()
        cp = stored.checkpoint
        require(cp["id"] == key)
        values = {k: t.vault.restore((key,), k, v) for k, v in cp["channel_values"].items()}
        pending = []
        rows = sorted(
            (r for r in t.writes.values() if r[2] == key), key=lambda r: (r[4], r[3], r[5])
        )
        for row, (task, name, value) in zip(rows, stored.pending_writes or [], strict=True):
            require((task, name) == (row[3], row[6]))
            pending.append((task, name, t.vault.restore((key, task, row[5]), name, value)))
        return CheckpointTuple(
            stored.config,
            {**cp, "channel_values": values},
            safe_metadata(stored.metadata),
            stored.parent_config,
            pending,
        )

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        async def read(t: _Turn, key: str | None) -> CheckpointTuple | None:
            key = key or next(reversed(t.snapshots), None)
            if key is None:
                return None
            require(key in t.snapshots)
            return await self._read(t, key)

        return await self._operate(config, read)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        if config is None:
            raise Unavailable()

        async def keys(t: _Turn, key: str | None) -> list[str]:
            require(filter is None and (limit is None or type(limit) is int and limit >= 0))
            cutoff = t.key(before) if before else None
            return [
                k
                for k in reversed(t.snapshots)
                if (key is None or k == key) and (cutoff is None or k < cutoff)
            ][:limit]

        for key in await self._operate(config, keys):
            # 不持锁越过 yield，迭代器不能在轮次退出后继续提取消息。
            cfg: RunnableConfig = {"configurable": {**config["configurable"], "checkpoint_id": key}}
            row = await self.aget_tuple(cfg)
            if row is not None:
                yield row


@asynccontextmanager
async def open_saver(scope: Scope) -> AsyncIterator[BoundarySaver]:
    async with open_database(scope, serde=BoundaryJSON()) as db:
        yield BoundarySaver(db)
