"""7.2b 共享业务执行。预检与占位 4，回放及冲突 5，单飞与容量 4，失败及写入 3。"""

import asyncio
import threading
from collections.abc import Callable, Coroutine
from contextlib import AbstractAsyncContextManager
from dataclasses import asdict
from typing import Any
from unittest.mock import patch

import pytest
import test_stage6_repository as records
from pymongo.errors import ConnectionFailure
from test_stage6_models import _source
from test_stage6_service import QUESTION, USER, _error, _id, _Lab

from knowledge_base_agent.conversations.models import CompletedTurn, ProcessingTurn
from knowledge_base_agent.conversations.progress import TurnExecution
from knowledge_base_agent.conversations.service import ChatService, RequestFailed
from knowledge_base_agent.core.exceptions import AgentError, RetrievalError


def _case(fn: Callable[[_Lab], Coroutine[Any, Any, None]]) -> Callable[[], None]:
    def run_case() -> None:
        async def run() -> None:
            lab = _Lab()
            async with asyncio.timeout(15):
                await fn(lab)
            assert not lab.chat._active
            assert not (asyncio.all_tasks() - {asyncio.current_task()})

        asyncio.run(run())

    run_case.__name__ = fn.__name__
    return run_case


def _open(
    lab: _Lab,
    *,
    chat: ChatService | None = None,
    sid: str | None = None,
    rid: str | None = None,
    query: str = QUESTION,
    allowed: bool = True,
) -> AbstractAsyncContextManager[TurnExecution]:
    return (chat or lab.chat).open_turn(
        sid or lab.sid,
        request_id=rid or lab.rid,
        query=query,
        allow_remote_context=allowed,
    )


async def _rejected(context: AbstractAsyncContextManager[TurnExecution], code: str) -> None:
    with _error(code):
        async with context:
            pytest.fail("受理前错误不能发布 start")


# A. 通过事件或显式触发超时控制先后，不用睡眠猜测后台进度。
@_case
async def test_start_waits_for_claim_and_gates_history_and_agent(lab: _Lab) -> None:
    with patch.object(lab.repo, "recent_completed", wraps=lab.repo.recent_completed) as history:
        async with _open(lab) as execution:
            assert asdict(execution.admission) == {
                "session_id": lab.sid,
                "request_id": lab.rid,
                "turn_no": 1,
                "replayed": False,
            }
            assert QUESTION not in repr(execution)
            assert isinstance(await lab.chat.get_request(lab.sid, lab.rid), ProcessingTurn)
            assert not await lab.chat.page_completed(lab.sid)
            history.assert_not_called()
            assert not lab.agent.calls
            assert execution.acknowledge_start()
            assert not execution.acknowledge_start()
            result = await execution.result()
            assert not result.replayed and await execution.result() is result
            assert result.turn == await lab.chat.get_request(lab.sid, lab.rid)
        history.assert_called_once()
    lab.check.assert_awaited_once()
    assert len(lab.agent.calls) == 1


@_case
async def test_denials_and_preflight_failure_never_admit(lab: _Lab) -> None:
    await _rejected(_open(lab, allowed=False), "REMOTE_CONTEXT_DENIED")
    await _rejected(_open(lab, query=" "), "VALIDATION_ERROR")
    await _rejected(_open(lab, sid=_id()), "SESSION_NOT_FOUND")
    await _rejected(_open(lab, chat=ChatService(lab.repo, user_id=USER)), "CHAT_NOT_READY")
    lab.check.assert_not_awaited()
    lab.check.side_effect = RetrievalError("预检拒绝", code="INDEX_ACTIVE_CHANGED")
    await _rejected(_open(lab), "INDEX_ACTIVE_CHANGED")
    assert not lab.db.turns.rows and not lab.agent.calls
    lab.check.side_effect = None
    assert (await lab.ask()).turn.turn_no == 1


@_case
async def test_cancel_during_claim_drains_worker_without_admission(lab: _Lab) -> None:
    entered, release = threading.Event(), threading.Event()

    def block() -> None:
        entered.set()
        assert release.wait(6)

    async def sender() -> None:
        async with _open(lab):
            pytest.fail("占位未返回时不能发出受理通知")

    lab.db.turns.before_insert = block
    owner = asyncio.create_task(sender())
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        owner.cancel()
        await asyncio.sleep(0)
        owner.cancel()
        await asyncio.sleep(0)
        assert not owner.done()
        with _error("SESSION_BUSY"):
            await lab.ask(_id())
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await owner
    lab.failed("INTERRUPTED")
    assert not lab.agent.calls
    assert (await lab.ask(_id())).turn.turn_no == 2


@_case
async def test_start_timeout_uses_original_budget_and_rejects_late_ack(lab: _Lab) -> None:
    budget = asyncio.timeout(None)
    with patch(
        "knowledge_base_agent.conversations.service.asyncio.timeout", return_value=budget
    ) as clock:
        async with _open(lab) as execution:
            clock.assert_called_once_with(180)
            budget.reschedule(asyncio.get_running_loop().time())
            with _error("CHAT_TIMEOUT"):
                await execution.result()
            assert not execution.acknowledge_start()
    lab.failed("CHAT_TIMEOUT")
    assert not lab.agent.calls and not await lab.chat.page_completed(lab.sid)


# B. 普通 ask 和 open_turn 共用同一请求空间。
@_case
async def test_json_to_stream_local_replay_keeps_consent_and_snapshot(lab: _Lab) -> None:
    lab.agent.answer = "已引用 [S1]"
    lab.agent.sources = [_source(1)]
    saved = await lab.ask()
    local = ChatService(lab.repo, user_id=USER)
    await _rejected(_open(lab, chat=local, allowed=False), "REMOTE_CONTEXT_DENIED")
    async with _open(lab, chat=local, query=" \n" + QUESTION + " ") as execution:
        assert execution.admission.replayed and not execution.acknowledge_start()
        copy = await execution.result()
        assert copy.replayed and copy.turn == saved.turn
    lab.check.assert_awaited_once()
    assert len(lab.agent.calls) == 1


@_case
async def test_stream_to_json_replay_and_no_capacity_during_delivery(lab: _Lab) -> None:
    async with _open(lab) as execution:
        assert execution.acknowledge_start()
        saved = await execution.result()
        copy = await lab.ask()
        assert copy.replayed and copy.turn == saved.turn
        assert len(lab.agent.calls) == 1 and not lab.chat._active
        # 发送者仍持有首轮快照，业务容量已经释放。
        again = await lab.ask(_id(), query="第二问")
        assert again.turn.turn_no == 2
        assert lab.agent.calls[-1].history[0].query == QUESTION
    assert len(lab.db.turns.rows) == 2


@_case
async def test_same_key_different_question_both_directions(lab: _Lab) -> None:
    await lab.ask()
    await _rejected(_open(lab, query="其他问题"), "IDEMPOTENCY_CONFLICT")
    key = _id()
    async with _open(lab, rid=key) as execution:
        assert execution.acknowledge_start()
        await execution.result()
    with _error("IDEMPOTENCY_CONFLICT"):
        await lab.ask(key, query="另一个问题")
    assert len(lab.agent.calls) == len(lab.db.turns.rows) == 2


@_case
async def test_failed_key_retains_cause_requires_new_request(lab: _Lab) -> None:
    lab.agent.failure = AgentError("敏感信息", code="AGENT_INVALID_CITATION")
    async with _open(lab) as execution:
        assert execution.acknowledge_start()
        with _error("AGENT_INVALID_CITATION"):
            await execution.result()
    lab.failed("AGENT_INVALID_CITATION")
    lab.agent.failure = None
    with pytest.raises(RequestFailed) as old:
        await lab.ask()
    with pytest.raises(RequestFailed) as repeated:
        async with _open(lab):
            pytest.fail("同键不能重新受理")
    assert old.value.cause_code == repeated.value.cause_code == "AGENT_INVALID_CITATION"
    assert len(lab.agent.calls) == 1
    assert (await lab.ask(_id())).turn.turn_no == 2
    assert not lab.agent.calls[-1].history


@_case
async def test_winner_between_read_and_claim_replays_without_ack(lab: _Lab) -> None:
    def compete() -> None:
        pending = lab.repo.claim_turn(records._claim(lab.session, request_id=lab.rid))
        lab.repo.complete_turn(records._completed(pending, "并发赢家"))

    lab.db.turns.before_insert = compete
    async with _open(lab) as execution:
        assert execution.admission.replayed
        result = await execution.result()
        assert result.replayed and result.turn.assistant_message.content == "并发赢家"
        assert not execution.acknowledge_start()
    assert not lab.agent.calls and len(lab.db.turns.rows) == 1


# C. _active 和仓储唯一索引同时保护两种入口。
@_case
async def test_stream_waiting_for_ack_blocks_both_paths(lab: _Lab) -> None:
    async with _open(lab) as execution:
        for chat in (lab.chat, lab.new_service()):
            with _error("REQUEST_IN_PROGRESS"):
                await lab.ask(chat=chat)
            with _error("SESSION_BUSY"):
                await lab.ask(_id(), chat=chat)
            await _rejected(_open(lab, chat=chat), "REQUEST_IN_PROGRESS")
            await _rejected(_open(lab, rid=_id(), chat=chat), "SESSION_BUSY")
        assert not lab.agent.calls
        assert execution.acknowledge_start()
        await execution.result()
    assert len(lab.agent.calls) == 1


@_case
async def test_json_preflight_blocks_stream_before_database_claim(lab: _Lab) -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        entered.set()
        await release.wait()

    lab.check.side_effect = hold
    task = asyncio.create_task(lab.ask())
    try:
        await entered.wait()
        await _rejected(_open(lab), "REQUEST_IN_PROGRESS")
        await _rejected(_open(lab, query="不同问题"), "IDEMPOTENCY_CONFLICT")
        await _rejected(_open(lab, rid=_id()), "SESSION_BUSY")
        assert not lab.db.turns.rows
    finally:
        release.set()
        await task
    assert len(lab.agent.calls) == 1


@_case
async def test_two_mixed_slots_allow_replay_but_block_third(lab: _Lab) -> None:
    saved = await lab.ask()
    other, _ = await lab.chat.create_session(_id())
    third, _ = await lab.chat.create_session(_id())
    lab.agent.started.clear()
    lab.agent.release.clear()
    task = asyncio.create_task(lab.ask(sid=other.session_id))
    try:
        await lab.agent.started.wait()
        async with _open(lab, rid=_id()) as current:
            with _error("CHAT_BUSY"):
                await lab.ask(sid=third.session_id)
            await _rejected(_open(lab, sid=third.session_id), "CHAT_BUSY")
            async with _open(lab) as replay:
                assert replay.admission.replayed
                assert (await replay.result()).turn == saved.turn
            assert (await lab.ask()).turn == saved.turn
            assert lab.check.await_count == 3 and len(lab.agent.calls) == 2
            lab.agent.release.set()
            assert current.acknowledge_start()
            await current.result()
    finally:
        lab.agent.release.set()
        await task
    assert (await lab.ask(sid=third.session_id)).turn.turn_no == 1


@_case
async def test_independent_ack_and_abandoned_start_release_slot(lab: _Lab) -> None:
    other, _ = await lab.chat.create_session(_id())
    with pytest.raises(BrokenPipeError):
        async with _open(lab) as first:
            async with _open(lab, sid=other.session_id) as second:
                assert second.acknowledge_start()
                assert (await second.result()).turn.session_id == other.session_id
                assert [call.session_id for call in lab.agent.calls] == [other.session_id]
            raise BrokenPipeError("模拟 start 写出失败")
    assert not first.acknowledge_start()
    lab.failed("INTERRUPTED")
    assert not await lab.chat.page_completed(lab.sid)
    assert (await lab.ask(_id())).turn.turn_no == 2


# D. 断开与写确认丢失。工作线程的退出由屏障控制。
@_case
async def test_cancel_after_start_fails_only_claimed_turn(lab: _Lab) -> None:
    lab.agent.release.clear()

    async def sender() -> None:
        async with _open(lab) as execution:
            assert execution.acknowledge_start()
            await execution.result()

    owner = asyncio.create_task(sender())
    await lab.agent.started.wait()
    owner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await owner
    lab.failed("INTERRUPTED")
    assert not await lab.chat.page_completed(lab.sid)
    lab.agent.release.set()
    assert (await lab.ask(_id())).turn.turn_no == 2
    assert not lab.agent.calls[-1].history


@_case
async def test_lost_commit_ack_is_confirmed_or_remains_unknown(lab: _Lab) -> None:
    def disconnected() -> None:
        raise ConnectionFailure("敏感信息")

    async with _open(lab) as execution:
        lab.db.turns.after_write = disconnected
        assert execution.acknowledge_start()
        result = await execution.result()
    assert (await lab.ask()).turn == result.turn
    key = _id()
    async with _open(lab, rid=key) as uncertain:
        lab.db.turns.before_replace = disconnected
        assert uncertain.acknowledge_start()
        with _error("MONGO_STATE_UNKNOWN"):
            await uncertain.result()
    assert isinstance(await lab.chat.get_request(lab.sid, key), ProcessingTurn)
    await _rejected(_open(lab, rid=key), "REQUEST_IN_PROGRESS")
    assert await lab.chat.page_completed(lab.sid) == [result.turn]
    assert len(lab.agent.calls) == 2


@_case
async def test_cancel_during_commit_waits_and_never_overwrites_success(lab: _Lab) -> None:
    entered, release = threading.Event(), threading.Event()

    def block() -> None:
        entered.set()
        assert release.wait(6)

    async def sender() -> None:
        async with _open(lab) as execution:
            assert execution.acknowledge_start()
            await execution.result()

    lab.db.turns.before_replace = block
    owner = asyncio.create_task(sender())
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        owner.cancel()
        await asyncio.sleep(0)
        owner.cancel()
        await asyncio.sleep(0)
        assert not owner.done()
        with _error("SESSION_BUSY"):
            await lab.ask(_id())
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await owner
    saved = await lab.chat.get_request(lab.sid, lab.rid)
    assert isinstance(saved, CompletedTurn)
    async with _open(lab) as replay:
        assert replay.admission.replayed and (await replay.result()).turn == saved
    assert len(lab.agent.calls) == 1
