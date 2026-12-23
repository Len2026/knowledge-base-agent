"""6.4 服务专项。A 基本流程 4，B 幂等和并发 8，C 故障与取消 6。"""

import asyncio
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import test_stage6_repository as records
from pymongo.errors import ConnectionFailure, OperationFailure
from stage6_mongo_fake import OfflineMongo
from test_stage6_models import _source

from knowledge_base_agent.agent.protocol import AgentContext, AgentResult
from knowledge_base_agent.conversations import service
from knowledge_base_agent.conversations.models import (
    MAX_TURN_BYTES,
    CompletedTurn,
    FailedTurn,
    ProcessingTurn,
    SessionCursor,
)
from knowledge_base_agent.conversations.repository import MongoConversationRepository
from knowledge_base_agent.conversations.service import ChatResult, ChatService, RequestFailed
from knowledge_base_agent.core.exceptions import (
    AgentError,
    AppError,
    LLMError,
    RepositoryError,
    RetrievalError,
)

USER = records.USER
QUESTION = records.QUERY


def _id() -> str:
    return str(uuid4())


@contextmanager
def _error(code: str) -> Iterator[None]:
    with pytest.raises(AppError) as err:
        yield
    assert err.value.code == code
    assert "敏感信息" not in str(err.value)


class _Agent:
    def __init__(self) -> None:
        self.calls: list[AgentContext] = []
        self.answer = "已收到。"
        self.sources: list[dict[str, str]] = []
        self.failure: Exception | None = None
        self.wrong_id = False
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()

    async def run(self, context: AgentContext) -> AgentResult:
        self.calls.append(context)
        self.started.set()
        await self.release.wait()
        if self.failure:
            raise self.failure
        return AgentResult(
            session_id=context.session_id,
            request_id=_id() if self.wrong_id else context.request_id,
            answer=self.answer,
            sources=self.sources,
        )


class _Lab:
    def __init__(self) -> None:
        self.db = OfflineMongo()
        self.repo = MongoConversationRepository(self.db.client, "offline", user_id=USER)
        self.agent = _Agent()
        self.check = AsyncMock(return_value=None)
        self.chat = self.new_service()
        self.session, _ = self.repo.create_session(records._session())
        self.sid = self.session.session_id
        self.rid = _id()

    def new_service(self) -> ChatService:
        return ChatService(self.repo, user_id=USER, agent=self.agent, preflight=self.check)

    async def ask(
        self,
        rid: str | None = None,
        query: str = QUESTION,
        *,
        sid: str | None = None,
        chat: ChatService | None = None,
    ) -> ChatResult:
        return await (chat or self.chat).ask(
            sid or self.sid, request_id=rid or self.rid, query=query, allow_remote_context=True
        )

    def failed(self, code: str, rid: str | None = None) -> None:
        row = self.repo.get_request(self.sid, rid or self.rid)
        assert isinstance(row, FailedTurn) and row.error_code == code
        raw = self.db.turns.rows[row.turn_id]
        assert set(raw) == {
            "_id",
            "user_id",
            "session_id",
            "request_id",
            "query_sha256",
            "turn_no",
            "status",
            "started_at",
            "finished_at",
            "error_code",
        }
        assert QUESTION not in str(raw) and "敏感信息" not in str(raw)


@pytest.fixture
def lab() -> _Lab:
    return _Lab()


class TestFlow:
    def test_session_crud_and_read_only_mode(self, lab: _Lab) -> None:
        async def run() -> None:
            chat = ChatService(lab.repo, user_id=USER)
            key = _id()
            new, created = await chat.create_session(key)
            assert created and new.title == "新会话"
            assert await chat.create_session(key, title=" 新会话 ") == (new, False)
            with _error("IDEMPOTENCY_CONFLICT"):
                await chat.create_session(key, title="其他")
            assert await chat.get_session(new.session_id) == new
            assert await chat.list_sessions(limit=1) == [new]
            cursor = SessionCursor(created_at=new.created_at, session_id=new.session_id)
            assert await chat.list_sessions(before=cursor) == [lab.session]
            assert not await chat.page_completed(lab.sid)
            with _error("REQUEST_NOT_FOUND"):
                await chat.get_request(lab.sid, lab.rid)
            with _error("CHAT_NOT_READY"):
                await lab.ask(chat=chat)
            assert not lab.db.turns.rows

        asyncio.run(run())

    def test_exact_pair_and_sources(self, lab: _Lab) -> None:
        lab.agent.answer = "结论[S2][S1]。"
        lab.agent.sources = [_source(2), _source(1)]
        result = asyncio.run(lab.ask(query="  " + QUESTION + "\n"))
        turn = result.turn
        assert not result.replayed and turn.turn_no == 1
        assert turn.user_message.content == lab.agent.calls[0].query == QUESTION
        assert lab.agent.calls[0].user_id == USER and not lab.agent.calls[0].history
        assert turn.assistant_message.content == lab.agent.answer
        assert [s.model_dump() for s in turn.assistant_message.sources] == lab.agent.sources
        assert (turn.user_message.seq, turn.assistant_message.seq) == (1, 2)
        assert turn.user_message.message_id != turn.assistant_message.message_id
        assert asyncio.run(lab.chat.get_request(lab.sid, lab.rid)) == turn
        assert asyncio.run(lab.chat.page_completed(lab.sid)) == [turn]

    def test_multiturn_uses_six_clean_pairs_and_keeps_originals(self, lab: _Lab) -> None:
        async def run() -> None:
            lab.agent.sources = [_source(1)]
            for n in range(8):
                lab.agent.answer = f"答{n}[S1]"
                await lab.ask(_id(), query=f"问{n}")
            history = lab.agent.calls[-1].history
            assert [(p.query, p.answer) for p in history] == [
                (f"问{i}", f"答{i}") for i in range(1, 7)
            ]
            page = await lab.chat.page_completed(lab.sid, before_turn=8, limit=2)
            assert [t.assistant_message.content for t in page] == ["答5[S1]", "答6[S1]"]
            assert len(lab.agent.calls) == 8

        asyncio.run(run())

    def test_rejections_before_claim_do_not_consume_turn(self, lab: _Lab) -> None:
        async def run() -> None:
            for text in ("  ", "a\x00b", "字" * 2001):
                with _error("VALIDATION_ERROR"):
                    await lab.ask(query=text)
            with _error("VALIDATION_ERROR"):
                await lab.ask("bad")
            with _error("REMOTE_CONTEXT_DENIED"):
                await lab.chat.ask(lab.sid, request_id=lab.rid, query=QUESTION)
            with _error("SESSION_NOT_FOUND"):
                await lab.ask(sid=_id())
            lab.check.assert_not_awaited()
            for code in ("UNCALIBRATED", "INDEX_ACTIVE_CHANGED", "AGENT_TRACING_ENABLED"):
                lab.check.side_effect = RetrievalError("预检失败", code=code)
                with _error(code):
                    await lab.ask()
            assert not lab.db.turns.rows and not lab.agent.calls
            lab.check.side_effect = None
            assert (await lab.ask(query="字" * 2000)).turn.turn_no == 1

        asyncio.run(run())


class TestIdempotencyAndCapacity:
    def test_replay_after_restart_without_agent(self, lab: _Lab) -> None:
        lab.agent.answer = "证据[S1]"
        lab.agent.sources = [_source(1)]
        first = asyncio.run(lab.ask())
        restarted = ChatService(lab.repo, user_id=USER)
        second = asyncio.run(lab.ask(query="\n" + QUESTION + " ", chat=restarted))
        assert second.replayed and second.turn == first.turn
        assert len(lab.db.turns.rows) == len(lab.agent.calls) == 1
        lab.check.assert_awaited_once()

    def test_same_id_different_question(self, lab: _Lab) -> None:
        first = asyncio.run(lab.ask())
        with _error("IDEMPOTENCY_CONFLICT"):
            asyncio.run(lab.ask(query="不同的问题"))
        assert lab.repo.get_request(lab.sid, lab.rid) == first.turn
        assert len(lab.agent.calls) == 1

    def test_failed_key_is_terminal_and_new_id_can_retry(self, lab: _Lab) -> None:
        lab.agent.failure = LLMError("敏感信息", code="LLM_TIMEOUT")
        with _error("LLM_TIMEOUT"):
            asyncio.run(lab.ask())
        lab.failed("LLM_TIMEOUT")
        lab.agent.failure = None
        with pytest.raises(RequestFailed) as exc:
            asyncio.run(lab.ask())
        assert exc.value.code == "REQUEST_FAILED" and exc.value.cause_code == "LLM_TIMEOUT"
        assert len(lab.agent.calls) == 1
        turn = asyncio.run(lab.ask(_id())).turn
        assert turn.user_message.seq == 3 and not lab.agent.calls[-1].history
        assert asyncio.run(lab.chat.page_completed(lab.sid)) == [turn]

    def test_single_flight_during_preflight(self, lab: _Lab) -> None:
        async def run() -> None:
            entered, release = asyncio.Event(), asyncio.Event()

            async def pause() -> None:
                entered.set()
                await release.wait()

            lab.check.side_effect = pause
            task = asyncio.create_task(lab.ask())
            await asyncio.wait_for(entered.wait(), 3)
            try:
                with _error("REQUEST_IN_PROGRESS"):
                    await lab.ask()
                with _error("IDEMPOTENCY_CONFLICT"):
                    await lab.ask(query="其他")
                with _error("SESSION_BUSY"):
                    await lab.ask(_id())
                assert not lab.db.turns.rows
            finally:
                release.set()
                await task
            assert len(lab.agent.calls) == 1

        asyncio.run(run())

    def test_single_flight_during_agent_and_across_instances(self, lab: _Lab) -> None:
        async def run() -> None:
            lab.agent.release.clear()
            task = asyncio.create_task(lab.ask())
            await asyncio.wait_for(lab.agent.started.wait(), 3)
            try:
                assert isinstance(await lab.chat.get_request(lab.sid, lab.rid), ProcessingTurn)
                assert not await lab.chat.page_completed(lab.sid)
                for chat in (lab.chat, lab.new_service()):
                    with _error("REQUEST_IN_PROGRESS"):
                        await lab.ask(chat=chat)
                    with _error("SESSION_BUSY"):
                        await lab.ask(_id(), chat=chat)
                assert len(lab.agent.calls) == 1
            finally:
                lab.agent.release.set()
                await task

        asyncio.run(run())

    def test_two_inflight_third_rejected_and_slot_released(self, lab: _Lab) -> None:
        async def run() -> None:
            second, _ = await lab.chat.create_session(_id())
            third, _ = await lab.chat.create_session(_id())
            lab.agent.release.clear()
            first = asyncio.create_task(lab.ask())
            await asyncio.wait_for(lab.agent.started.wait(), 3)
            lab.agent.started.clear()
            another = asyncio.create_task(lab.ask(sid=second.session_id))
            await asyncio.wait_for(lab.agent.started.wait(), 3)
            try:
                with _error("CHAT_BUSY"):
                    await lab.ask(sid=third.session_id)
                assert lab.repo.get_request(third.session_id, lab.rid) is None
                assert len(lab.agent.calls) == 2
            finally:
                lab.agent.release.set()
                await asyncio.gather(first, another)
            assert (await lab.ask(sid=third.session_id)).turn.turn_no == 1

        asyncio.run(run())

    def test_replay_bypasses_busy_and_preflight(self, lab: _Lab) -> None:
        async def run() -> None:
            original = await lab.ask()
            lab.agent.release.clear()
            tasks = []
            try:
                for _ in range(2):
                    other, _ = await lab.chat.create_session(_id())
                    lab.agent.started.clear()
                    tasks.append(asyncio.create_task(lab.ask(sid=other.session_id)))
                    await asyncio.wait_for(lab.agent.started.wait(), 3)
                lab.check.side_effect = RetrievalError("不可用", code="INDEX_NOT_READY")
                replay = await lab.ask()
                assert replay.replayed and replay.turn == original.turn
                assert lab.check.await_count == 3
                assert await lab.chat.get_request(lab.sid, lab.rid) == original.turn
            finally:
                lab.agent.release.set()
                await asyncio.gather(*tasks)

        asyncio.run(run())

    def test_winner_commits_between_read_and_claim(self, lab: _Lab) -> None:
        def compete() -> None:
            winner = lab.repo.claim_turn(records._claim(lab.session, request_id=lab.rid))
            lab.repo.complete_turn(records._completed(winner, "其他执行者的回答"))

        lab.db.turns.before_insert = compete
        result = asyncio.run(lab.ask())
        assert result.replayed and result.turn.assistant_message.content == "其他执行者的回答"
        assert not lab.agent.calls and len(lab.db.turns.rows) == 1


class TestFailure:
    def test_invalid_result_and_oversized_answer(self, lab: _Lab) -> None:
        for code, answer in (
            ("INVALID_AGENT_STATE", "答案"),
            ("AGENT_INVALID_FINAL_RESPONSE", "   "),
            ("ANSWER_TOO_LARGE", "字" * (MAX_TURN_BYTES // 3)),
        ):
            rid = _id()
            lab.agent.wrong_id = code == "INVALID_AGENT_STATE"
            lab.agent.answer = answer
            with _error(code):
                asyncio.run(lab.ask(rid))
            lab.failed(code, rid)
        assert not asyncio.run(lab.chat.page_completed(lab.sid))

    def test_whitelist_unknown_failure_and_history_error(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for failure, code in (
            (AgentError("敏感信息", code="AGENT_INVALID_CITATION"), "AGENT_INVALID_CITATION"),
            (RuntimeError("敏感信息"), "INTERNAL_ERROR"),
            (AgentError("敏感信息", code="UNTRUSTED"), "INTERNAL_ERROR"),
        ):
            rid = _id()
            lab.agent.failure = failure
            with _error(code):
                asyncio.run(lab.ask(rid))
            lab.failed(code, rid)

        def broken(*args: object, **kwargs: object) -> None:
            raise RepositoryError("敏感信息", code="MONGO_READ_ERROR")

        monkeypatch.setattr(lab.repo, "recent_completed", broken)
        with _error("MONGO_READ_ERROR"):
            asyncio.run(lab.ask())
        lab.failed("MONGO_READ_ERROR")
        assert len(lab.agent.calls) == 3

    def test_timeout_boundaries(self, lab: _Lab, monkeypatch: pytest.MonkeyPatch) -> None:
        async def run() -> None:
            async def hang() -> None:
                await asyncio.Event().wait()

            monkeypatch.setattr(service, "CHAT_TIMEOUT_SECONDS", 0.2)
            lab.check.side_effect = hang
            with _error("CHAT_TIMEOUT"):
                await lab.ask()
            assert not lab.db.turns.rows
            lab.check.side_effect = None
            lab.agent.release.clear()
            with _error("CHAT_TIMEOUT"):
                await lab.ask()
            lab.failed("CHAT_TIMEOUT")
            lab.agent.release.set()
            assert (await lab.ask(_id())).turn.turn_no == 2

        asyncio.run(run())

    def test_cancel_inference_and_release_capacity(self, lab: _Lab) -> None:
        async def run() -> None:
            lab.agent.release.clear()
            task = asyncio.create_task(lab.ask())
            await asyncio.wait_for(lab.agent.started.wait(), 3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            lab.failed("INTERRUPTED")
            lab.agent.release.set()
            assert (await lab.ask(_id())).turn.turn_no == 2

        asyncio.run(run())

    def test_cancel_during_claim_or_commit_waits_for_worker(self, lab: _Lab) -> None:
        async def run() -> None:
            for hook in ("before_insert", "before_replace"):
                rid = _id()
                entered, release = threading.Event(), threading.Event()

                def pause() -> None:
                    entered.set()
                    assert release.wait(5)

                setattr(lab.db.turns, hook, pause)
                task = asyncio.create_task(lab.ask(rid))
                try:
                    assert await asyncio.to_thread(entered.wait, 3)
                    task.cancel()
                    await asyncio.sleep(0)
                    task.cancel()
                    assert not task.done()
                finally:
                    release.set()
                with pytest.raises(asyncio.CancelledError):
                    await task
                if hook == "before_insert":
                    lab.failed("INTERRUPTED", rid)
                    assert not lab.agent.calls
                else:
                    assert isinstance(lab.repo.get_request(lab.sid, rid), CompletedTurn)
                    assert (await lab.ask(rid)).replayed
                    assert len(lab.agent.calls) == 1

        asyncio.run(run())

    def test_write_outcomes_do_not_overwrite_or_repeat(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refused() -> None:
            raise OperationFailure("敏感信息")

        lab.db.turns.before_replace = refused
        with _error("MONGO_WRITE_ERROR"):
            asyncio.run(lab.ask())
        lab.failed("MONGO_WRITE_ERROR")

        original = lab.repo.complete_turn

        def ack_lost(result: CompletedTurn) -> None:
            original(result)
            raise RepositoryError("敏感信息", code="MONGO_STATE_UNKNOWN")

        with monkeypatch.context() as patch:
            patch.setattr(lab.repo, "complete_turn", ack_lost)
            rid = _id()
            result = asyncio.run(lab.ask(rid))
            assert asyncio.run(lab.ask(rid)).turn == result.turn

        def disconnect() -> None:
            raise ConnectionFailure("敏感信息")

        uncertain = _id()
        lab.db.turns.before_replace = disconnect
        with _error("MONGO_STATE_UNKNOWN"):
            asyncio.run(lab.ask(uncertain))
        assert isinstance(lab.repo.get_request(lab.sid, uncertain), ProcessingTurn)
        with _error("REQUEST_IN_PROGRESS"):
            asyncio.run(lab.ask(uncertain))
        assert len(lab.agent.calls) == 3
