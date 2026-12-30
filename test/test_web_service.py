"""BSON 仓储与共同受理链。"""

import asyncio
from uuid import uuid4

import pytest
from test_stage6_service import _Lab

from knowledge_base_agent.agent.web import WEB_INSUFFICIENT
from knowledge_base_agent.conversations.service import ChatService
from knowledge_base_agent.core.exceptions import AppError


def uid() -> str:
    return str(uuid4())


def web(lab: _Lab) -> ChatService:
    lab.chat.web_enabled = True
    lab.agent.answer = WEB_INSUFFICIENT
    return lab.chat.web_view()


def test_scope_isolation_and_creation_conflict() -> None:
    async def exercise() -> None:
        lab = _Lab()
        w = web(lab)
        key = uid()
        session, _ = await w.create_session(key)
        assert [session] == await w.list_sessions()
        assert [lab.session] == await lab.chat.list_sessions()
        for op, code in [
            (lab.chat.create_session(key), "IDEMPOTENCY_CONFLICT"),
            (w.get_session(lab.sid), "SESSION_NOT_FOUND"),
            (lab.chat.get_session(session.session_id), "SESSION_NOT_FOUND"),
        ]:
            with pytest.raises(AppError) as exc:
                await op
            assert exc.value.code == code
        assert "scope" not in lab.session.model_dump()
        assert session.model_dump()["scope"] == "web"

    asyncio.run(exercise())


def test_post_replay_after_shutdown_and_history_isolation() -> None:
    async def exercise() -> None:
        lab = _Lab()
        w = web(lab)
        session, _ = await w.create_session(uid())
        sid = session.session_id
        for rid in [uid(), lab.rid]:
            await w.ask(
                sid,
                request_id=rid,
                query="question",
                allow_remote_context=True,
                allow_web_search=True,
            )
        assert len(lab.agent.calls) == 2
        assert all(c.history == () and c.web_grant and c.web_deadline for c in lab.agent.calls)
        disabled = lab.new_service().web_view()
        replay = await disabled.ask(
            sid,
            request_id=lab.rid,
            query="question",
            allow_remote_context=True,
            allow_web_search=True,
        )
        assert replay.replayed and replay.turn.scope == "web"
        assert len(await disabled.page_completed(sid)) == 2
        assert (await disabled.get_request(sid, lab.rid)) == replay.turn
        for rid, code in [(uid(), "WEB_SEARCH_NOT_READY"), (lab.rid, "IDEMPOTENCY_CONFLICT")]:
            with pytest.raises(AppError) as err:
                await disabled.ask(
                    sid,
                    request_id=rid,
                    query="changed",
                    allow_remote_context=True,
                    allow_web_search=True,
                )
            assert err.value.code == code
        assert len(lab.agent.calls) == 2

    asyncio.run(exercise())


@pytest.mark.parametrize("remote,search", [(False, True), (True, False), (False, False)])
def test_no_claim_without_consent(remote: bool, search: bool) -> None:
    async def exercise() -> None:
        lab = _Lab()
        w = web(lab)
        session, _ = await w.create_session(uid())
        with pytest.raises(AppError):
            await w.ask(
                session.session_id,
                request_id=lab.rid,
                query="test",
                allow_remote_context=remote,
                allow_web_search=search,
            )
        assert not lab.agent.calls and lab.repo.get_request(session.session_id, lab.rid) is None

    asyncio.run(exercise())


def test_web_and_local_share_capacity() -> None:
    async def exercise() -> None:
        lab = _Lab()
        w = web(lab)
        s1, _ = await w.create_session(uid())
        s2, _ = await w.create_session(uid())
        lab.agent.release.clear()
        first = asyncio.create_task(lab.ask())
        await asyncio.wait_for(lab.agent.started.wait(), 3)
        lab.agent.started.clear()
        second = asyncio.create_task(
            w.ask(
                s1.session_id,
                request_id=uid(),
                query="test",
                allow_remote_context=True,
                allow_web_search=True,
            )
        )
        try:
            await asyncio.wait_for(lab.agent.started.wait(), 3)
            with pytest.raises(AppError) as exc:
                await w.ask(
                    s2.session_id,
                    request_id=uid(),
                    query="test",
                    allow_remote_context=True,
                    allow_web_search=True,
                )
            assert exc.value.code == "CHAT_BUSY"
        finally:
            lab.agent.release.set()
            await asyncio.gather(first, second)

    asyncio.run(exercise())


def test_web_cancel_no_half_turn() -> None:
    async def exercise() -> None:
        lab = _Lab()
        w = web(lab)
        s, _ = await w.create_session(uid())
        lab.agent.release.clear()
        task = asyncio.create_task(
            w.ask(
                s.session_id,
                request_id=lab.rid,
                query="test",
                allow_remote_context=True,
                allow_web_search=True,
            )
        )
        await asyncio.wait_for(lab.agent.started.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        row = await w.get_request(s.session_id, lab.rid)
        assert row.status == "FAILED" and row.scope == "web"
        assert await w.page_completed(s.session_id) == []

    asyncio.run(exercise())
