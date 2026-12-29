"""7.3b 身份 4、文件边界 4、连接 6。"""

import asyncio
import hashlib
import multiprocessing
import os
import sqlite3
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import aiosqlite
import pytest

from knowledge_base_agent.bootstrap.knowledge_profile import CHAT_ACCEPT_DB
from knowledge_base_agent.checkpoints import runtime as rt
from knowledge_base_agent.checkpoints.scope import DATABASE, LOCK, Scope, Unavailable, inspect_files

A = "00000000-0000-4000-8000-000000000001"
B = "00000000-0000-4000-8000-000000000002"


@pytest.fixture
def scope(tmp_path: Path) -> Scope:
    return Scope(tmp_path / "合成 数据#%", "a" * 64, "b" * 64)


def test_thread_encoding(scope: Scope) -> None:
    data = f'["kba-chat-checkpoint-v1","business","{"a" * 64}","{"b" * 64}","{A}","{B}"]'
    assert scope.thread(A, B) == "kba73v1-" + hashlib.sha256(data.encode()).hexdigest()
    assert not scope.root.exists()


def test_full_partition(scope: Scope) -> None:
    keys = {
        scope.thread(A, B),
        scope.thread(B, B),
        scope.thread(A, A),
        replace(scope, environment="a" * 63 + "1").thread(A, B),
        replace(scope, user_key="b" * 63 + "1").thread(A, B),
    }
    assert len(keys) == 5


def test_reject_invalid_ids(scope: Scope) -> None:
    for v in (
        "",
        "../",
        "a" * 32,
        A.replace("-", ""),
        str(uuid4()).upper() + "X",
        A.replace("4000", "1000"),
    ):
        with pytest.raises(Unavailable):
            scope.thread(A, v)
        with pytest.raises(Unavailable):
            scope.thread(v, B)


def test_fixed_business_path(scope: Scope) -> None:
    assert (
        scope.path == scope.root / "checkpoints" / "business" / ("a" * 64) / ("b" * 64) / DATABASE
    )
    for v in ("a" * 12, "A" * 64, "../" + "a" * 61):
        with pytest.raises(Unavailable):
            replace(scope, user_key=v)


def test_acceptance_is_not_eval(scope: Scope) -> None:
    run = Scope.acceptance(scope.root, CHAT_ACCEPT_DB, A)
    assert run.path == scope.root / "checkpoints" / "acceptance" / A / DATABASE
    assert run.thread(A, B) != scope.thread(A, B)
    for db in ("knowledge_base_agent", "knowledge_base_agent_stage5b_eval"):
        with pytest.raises(Unavailable):
            Scope.acceptance(scope.root, db, A)


def test_path_components(scope: Scope) -> None:
    for root in (scope.root / ".." / "x", Path("relative"), Path("//server/share/db")):
        with pytest.raises(Unavailable):
            replace(scope, root=root)
    scope.root.write_text("synthetic")
    with pytest.raises(Unavailable):
        inspect_files(scope, create=True)


def test_refuse_hardlinks_on_all_files(scope: Scope, monkeypatch: pytest.MonkeyPatch) -> None:
    inspect_files(scope, create=True)
    original = scope.root / "outside"
    original.write_bytes(b"secret")
    for name in (DATABASE, LOCK, DATABASE + "-wal", DATABASE + "-shm", DATABASE + "-journal"):
        link = scope.path.with_name(name)
        if name != DATABASE:
            scope.path.touch()
        with monkeypatch.context() as patch:
            try:
                os.link(original, link)
            except PermissionError:
                # 受限 Windows 进程不允许建链，仍逐一校验五类文件的 st_nlink 分支。
                from knowledge_base_agent.checkpoints import scope as paths

                stat_file = paths._stat
                link.touch()

                def linked(p: Path) -> os.stat_result:
                    info = stat_file(p)
                    if p != link:
                        return info
                    fields = list(info)
                    fields[3] = 2
                    return os.stat_result(fields)

                patch.setattr(paths, "_stat", linked)
            with pytest.raises(Unavailable):
                inspect_files(scope)
        link.unlink()
    assert original.read_bytes() == b"secret"


def test_sidecars_and_fake_lock(scope: Scope) -> None:
    inspect_files(scope, create=True)
    for name in (LOCK, DATABASE + "-wal", DATABASE + ".bak"):
        path = scope.path.with_name(name)
        path.write_bytes(b"fake")
        with pytest.raises(Unavailable):
            inspect_files(scope)
        path.unlink()


def test_setup_and_close(scope: Scope) -> None:
    async def run() -> None:
        for _ in range(2):
            async with rt.open_database(scope) as db:
                conn = db.native.conn
                for key, val in (
                    ("journal_mode", "wal"),
                    ("busy_timeout", 2000),
                    ("synchronous", 2),
                    ("application_id", rt.APP_ID),
                    ("user_version", 1),
                ):
                    assert await rt.scalar(conn, f"PRAGMA {key}") == val
                await db.probe()
            with pytest.raises(Unavailable):
                await db.probe()
            scope.path.rename(scope.path.with_suffix(".tmp")).rename(scope.path)

    asyncio.run(run())


def _contender(scope: Scope) -> None:
    async def try_open() -> None:
        with pytest.raises(Unavailable):
            async with rt.open_database(scope):
                pytest.fail("second writer")

    asyncio.run(try_open())


def test_process_and_local_exclusion(scope: Scope) -> None:
    async def run() -> None:
        async with rt.open_database(scope) as db:
            with pytest.raises(Unavailable):
                async with rt.open_database(scope):
                    pytest.fail("second connection")
            p = multiprocessing.get_context("spawn").Process(target=_contender, args=(scope,))
            p.start()
            try:
                await asyncio.to_thread(p.join, 60)
                assert p.exitcode == 0
            finally:
                if p.is_alive():
                    p.terminate()
                    p.join(10)
                p.close()
            await db.probe()
        async with rt.open_database(scope) as reopened:
            await reopened.probe()

    asyncio.run(run())


def test_serialization_and_drain(scope: Scope) -> None:
    async def run() -> None:
        entered, go = asyncio.Event(), asyncio.Event()

        async def slow(c: aiosqlite.Connection) -> None:
            await c.execute("BEGIN IMMEDIATE")
            entered.set()
            await go.wait()
            await c.rollback()

        async with rt.open_database(scope) as db:
            task = asyncio.create_task(db.execute(slow))
            await asyncio.wait_for(entered.wait(), 5)
            other = asyncio.create_task(db.probe())
            task.cancel()
            await asyncio.sleep(0)
            blocked = not task.done() and not other.done()
            go.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            await other
            assert blocked and not db.failed

    asyncio.run(run())


def test_rollback_and_poison(scope: Scope) -> None:
    async def fail(c: aiosqlite.Connection) -> None:
        await c.execute("INSERT INTO checkpoints VALUES('x','','y',NULL,NULL,NULL,NULL)")
        raise RuntimeError("secret")

    async def run() -> None:
        async with rt.open_database(scope) as db:
            with pytest.raises(Unavailable) as e:
                await db.execute(fail)
            assert "secret" not in str(e.value) and db.failed
            assert not db.native.conn.in_transaction
            with pytest.raises(Unavailable):
                await db.probe()
        async with rt.open_database(scope) as fresh:
            assert await rt.scalar(fresh.native.conn, "SELECT count(*) FROM checkpoints") == 0

    asyncio.run(run())


def test_refuse_foreign_corrupt_or_future(scope: Scope) -> None:
    async def reject() -> None:
        with pytest.raises(Unavailable):
            async with rt.open_database(scope):
                pytest.fail("unexpected migration")

    async def run() -> None:
        inspect_files(scope, create=True)
        for data in (b"", b"x" * 256):
            scope.path.write_bytes(data)
            await reject()
            assert scope.path.read_bytes() == data
        scope.path.unlink()
        async with rt.open_database(scope):
            pass
        for sql in ("PRAGMA user_version=2", "PRAGMA application_id=7", "DROP TABLE writes"):
            conn = sqlite3.connect(scope.path)
            try:
                conn.execute("PRAGMA user_version=1")
                conn.execute(f"PRAGMA application_id={rt.APP_ID}")
                conn.execute(sql)
                conn.commit()
            finally:
                conn.close()
            await reject()

    asyncio.run(run())


def test_capacity_preflight(scope: Scope, monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        async with rt.open_database(scope) as db:
            monkeypatch.setattr(rt, "WARN_BYTES", 1)
            await db.probe()
            assert db.warning
            monkeypatch.setattr(rt, "STOP_BYTES", 2)
            with pytest.raises(Unavailable):
                await db.probe()
            assert db.failed
        with pytest.raises(Unavailable):
            async with rt.open_database(scope):
                pytest.fail("over limit")

    asyncio.run(run())
