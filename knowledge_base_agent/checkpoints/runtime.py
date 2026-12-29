"""每个作用域独占一条异步连接。锁内只运行短数据库操作。"""

import asyncio
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, TypeVar

import aiosqlite
from langgraph.checkpoint.serde.base import SerializerProtocol
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from .scope import LOCK, Scope, Unavailable, inspect_files, require

T = TypeVar("T")
APP_ID = 0x4B424137
VERSION = 1
WARN_BYTES = 256 << 20
STOP_BYTES = 512 << 20

# 锁定驱动 v3.2.0 的布局。旧库在 setup 之前校验，禁止自动迁移或修复。
_SCHEMA = (
    "CREATE TABLE checkpoints (thread_id TEXT NOT NULL,checkpoint_ns TEXT NOT NULL DEFAULT '',"
    "checkpoint_id TEXT NOT NULL,parent_checkpoint_id TEXT,type TEXT,checkpoint BLOB,"
    "metadata BLOB,PRIMARY KEY (thread_id,checkpoint_ns,checkpoint_id))",
    "CREATE TABLE writes (thread_id TEXT NOT NULL,checkpoint_ns TEXT NOT NULL DEFAULT '',"
    "checkpoint_id TEXT NOT NULL,task_id TEXT NOT NULL,task_path TEXT NOT NULL DEFAULT '',"
    "idx INTEGER NOT NULL,channel TEXT NOT NULL,type TEXT,value BLOB,"
    "PRIMARY KEY (thread_id,checkpoint_ns,checkpoint_id,task_id,idx))",
)


async def drain(job: Coroutine[Any, Any, T]) -> T:
    """取消只中止等待方。驱动线程必须先完成，不能将未决事务带给下轮。"""
    task = asyncio.create_task(job)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled():
            task.exception()
        raise


def _lock(scope: Scope, maintenance: bool = False) -> int:
    size = inspect_files(scope, create=not maintenance)
    require(maintenance or size < STOP_BYTES)
    fd = os.open(
        scope.path.with_name(LOCK),
        (0 if maintenance else os.O_CREAT) | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inspect_files(scope)
        require(os.path.samestat(os.fstat(fd), scope.path.with_name(LOCK).lstat()))
        return fd
    except BaseException:
        os.close(fd)
        raise


async def scalar(conn: aiosqlite.Connection, sql: str) -> Any:
    async with conn.execute(sql) as cursor:
        row = await cursor.fetchone()
        require(row is not None)
        return row[0] if row is not None else None


async def _verify(conn: aiosqlite.Connection) -> None:
    require(await scalar(conn, "PRAGMA application_id") == APP_ID)
    require(await scalar(conn, "PRAGMA user_version") == VERSION)
    require(await scalar(conn, "PRAGMA quick_check(1)") == "ok")
    rows = await conn.execute_fetchall(
        "SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY name LIMIT 3"
    )
    require(
        tuple("".join(row[0].split()) for row in rows) == tuple("".join(s.split()) for s in _SCHEMA)
    )


class Database:
    def __init__(self, scope: Scope, native: AsyncSqliteSaver) -> None:
        self.scope = scope
        self.native = native
        self.loop = asyncio.get_running_loop()
        self.mutex = asyncio.Lock()
        self.failed = False
        self.closing = False
        self.warning = False
        self._files = (scope.path, scope.path.with_name(LOCK))
        self._identity = tuple(p.lstat() for p in self._files)

    def _size(self) -> int:
        size = inspect_files(self.scope)
        for path, expected in zip(self._files, self._identity, strict=True):
            require(os.path.samestat(path.lstat(), expected))
        return size

    async def execute(self, job: Callable[[aiosqlite.Connection], Awaitable[T]]) -> T:
        require(self.loop is asyncio.get_running_loop())
        async with self.mutex:
            require(not self.closing and not self.failed)

            async def transaction() -> T:
                conn = self.native.conn
                try:
                    size = await asyncio.to_thread(self._size)
                    self.warning = size >= WARN_BYTES
                    require(size < STOP_BYTES)
                    result = await job(conn)
                    require(not conn.in_transaction)
                    return result
                except BaseException:
                    self.failed = True
                    if conn.in_transaction:
                        await conn.rollback()
                    raise

            try:
                return await drain(transaction())
            except Exception:
                self.failed = True
                raise Unavailable() from None

    async def probe(self) -> None:
        async def check(conn: aiosqlite.Connection) -> None:
            require(await scalar(conn, "PRAGMA application_id") == APP_ID)
            require(await scalar(conn, "PRAGMA user_version") == VERSION)
            await conn.execute("BEGIN IMMEDIATE")
            await conn.execute("DELETE FROM writes WHERE 0")
            await conn.rollback()

        await self.execute(check)

    async def stop(self) -> None:
        self.closing = True
        async with self.mutex:
            pass


async def _start(stack: AsyncExitStack, scope: Scope, serde: SerializerProtocol | None) -> Database:
    fd = await asyncio.to_thread(_lock, scope)
    stack.callback(os.close, fd)
    new = not scope.path.exists()
    if new:
        os.close(os.open(scope.path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600))
    else:
        require(scope.path.stat().st_size >= 100)
    await asyncio.to_thread(inspect_files, scope)
    conn = await stack.enter_async_context(
        aiosqlite.connect(scope.path.as_uri() + "?mode=rw", uri=True, timeout=2.0)
    )
    await conn.execute("PRAGMA trusted_schema=OFF")
    await conn.execute("PRAGMA temp_store=MEMORY")
    await conn.execute("PRAGMA busy_timeout=2000")
    if not new:
        await _verify(conn)
    native = AsyncSqliteSaver(conn, serde=serde)
    await native.setup()
    if new:
        await conn.execute(f"PRAGMA application_id={APP_ID}")
        await conn.execute(f"PRAGMA user_version={VERSION}")
        await conn.commit()
    await _verify(conn)
    await conn.execute("PRAGMA synchronous=FULL")
    require(await scalar(conn, "PRAGMA journal_mode") == "wal")
    require(await scalar(conn, "PRAGMA synchronous") == 2)
    require(await scalar(conn, "PRAGMA busy_timeout") == 2000)
    db = Database(scope, native)
    stack.push_async_callback(db.stop)
    await db.probe()
    return db


@asynccontextmanager
async def open_database(
    scope: Scope, *, serde: SerializerProtocol | None = None
) -> AsyncIterator[Database]:
    stack = AsyncExitStack()
    try:
        try:
            db = await drain(_start(stack, scope, serde))
        except Exception:
            raise Unavailable() from None
        yield db
    finally:
        await drain(stack.aclose())
