"""6.3 离线专项。A 历史窗口 6，B 输入与状态 4，C 当轮引用及防篡改 8。"""

import asyncio
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import test_knowledge_search_agent as search
import test_stage6_repository as records
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import ValidationError
from stage6_mongo_fake import OfflineMongo
from test_knowledge_agent import ScriptedModel
from test_knowledge_search_agent import fx as fx
from test_knowledge_search_agent import offline as offline
from test_retrieval_search import _Fixture
from test_stage6_models import _source

from knowledge_base_agent.agent import knowledge_agent as entry
from knowledge_base_agent.agent.citations import RetrievalPolicy, resolve_citations
from knowledge_base_agent.agent.prompts import DEFAULT_SYSTEM_PROMPT, INSUFFICIENT
from knowledge_base_agent.agent.protocol import AgentContext, HistoryTurn
from knowledge_base_agent.agent.state import AgentState, build_initial_state
from knowledge_base_agent.conversations.history import load_history
from knowledge_base_agent.conversations.models import CompletedTurn, ProcessingTurn
from knowledge_base_agent.conversations.protocol import ConversationRepository
from knowledge_base_agent.conversations.repository import MongoConversationRepository
from knowledge_base_agent.core.exceptions import AgentError, RepositoryError
from knowledge_base_agent.retrieval.runtime import SearchRuntime
from knowledge_base_agent.tools.executor import evidence_run


def _pending(number: int = 10) -> ProcessingTurn:
    raw = records._claim(records._session()).model_dump(by_alias=True)
    return ProcessingTurn.model_validate({**raw, "status": "PROCESSING", "turn_no": number})


def _older(pending: ProcessingTurn, number: int, answer: str) -> CompletedTurn:
    turn = pending.model_copy(
        update={"turn_no": number, "turn_id": records._id(), "request_id": records._id()}
    )
    return records._completed(turn, answer)


def _repo(*rows: object) -> Mock:
    repo = Mock(spec=ConversationRepository)
    repo.recent_completed.return_value = list(rows)
    return repo


def _context(*pairs: HistoryTurn) -> AgentContext:
    return AgentContext(
        session_id="session",
        request_id="current",
        user_id=search.USER,
        query="那橙色呢？",
        history=pairs or (HistoryTurn(query="蓝色？", answer="上次回答[S1]"),),
    )


class TestWindow:
    def test_real_repository_reads_only_previous_successes(self) -> None:
        db = OfflineMongo()
        repo = MongoConversationRepository(db.client, "offline", user_id=records.USER)
        session, _ = repo.create_session(records._session())
        first = repo.claim_turn(records._claim(session))
        assert load_history(repo, first) == ()
        repo.complete_turn(
            records._completed(first, "旧回答[S2][S1]", sources=[_source(2), _source(1)])
        )
        repo.fail_turn(records._failed(repo.claim_turn(records._claim(session))))
        third = repo.claim_turn(records._claim(session))
        repo.complete_turn(records._completed(third, "较新回答"))
        current = repo.claim_turn(records._claim(session))
        history = load_history(repo, current)
        assert [pair.answer for pair in history] == ["旧回答", "较新回答"]
        assert all(set(pair.model_dump()) == {"query", "answer"} for pair in history)
        stored = repo.get_request(first.session_id, first.request_id)
        assert isinstance(stored, CompletedTurn)
        assert stored.assistant_message.content == "旧回答[S2][S1]"
        assert [s.ref for s in stored.assistant_message.sources] == ["S2", "S1"]

    def test_six_latest_pairs_chronological(self) -> None:
        pending = _pending()
        repo = _repo(*(_older(pending, n, str(n)) for n in range(9, 0, -1)))
        history = load_history(repo, pending)
        repo.recent_completed.assert_called_once_with(pending.session_id, before_turn=10, limit=6)
        assert [turn.answer for turn in history] == ["4", "5", "6", "7", "8", "9"]

    def test_budget_is_unicode_characters_before_cleanup(self) -> None:
        pending = _pending()
        answer = "📘" * (6000 - len(records.QUERY) - 4) + "[S1]"
        exact = _older(pending, 9, answer)
        assert load_history(_repo(exact), pending)[0].answer == answer[:-4]
        over = _older(pending, 9, answer + "字")
        assert load_history(_repo(over, _older(pending, 8, "短")), pending) == ()

    def test_stops_at_first_pair_that_does_not_fit(self) -> None:
        pending = _pending()
        rows = [_older(pending, 8, "新"), _older(pending, 7, "长" * 5999), _older(pending, 4, "旧")]
        assert [p.answer for p in load_history(_repo(*rows), pending)] == ["新"]

    def test_exact_refs_only_and_empty_pair_stops(self) -> None:
        pending = _pending()
        newest = _older(pending, 9, r"原文[S1][S5]，保留\[S2]与[[S3]]")
        empty = _older(pending, 8, " [S2][S1] ")
        repo = _repo(newest, empty, _older(pending, 6, "不可跳过空轮"))
        assert [p.answer for p in load_history(repo, pending)] == [r"原文，保留\[S2]与[[S3]]"]
        assert HistoryTurn(query="解释[S1]", answer="旧[S3]").query == "解释"

    def test_rejects_foreign_failed_current_and_unordered_rows(self) -> None:
        pending = _pending()
        valid = _older(pending, 7, "正确")
        wrong_role = valid.assistant_message.model_copy(update={"role": "user"})
        for rows in (
            [valid.model_copy(update={"assistant_message": wrong_role})],
            [valid.model_copy(update={"session_id": records._id()})],
            [valid.model_copy(update={"user_id": "other"})],
            [valid.model_copy(update={"turn_id": pending.turn_id})],
            [valid.model_copy(update={"request_id": pending.request_id})],
            [_older(pending, 10, "当前")],
            [valid, valid],
            [valid, _older(pending, 8, "顺序错误")],
            [records._failed(pending)],
            [pending],
        ):
            with pytest.raises(RepositoryError) as exc:
                load_history(_repo(*rows), pending)
            assert exc.value.code == "MONGO_READ_ERROR"


class TestAgentInput:
    def test_empty_history_preserves_original_path(self) -> None:
        ctx = search._ctx("  当前[S1]  ")
        assert ctx.history == ()
        state = build_initial_state(ctx)
        assert [m.content for m in state["messages"]] == [DEFAULT_SYSTEM_PROMPT, ctx.query]
        assert state["llm_calls"] == state["tool_calls"] == 0

    def test_roles_fields_and_counters(self) -> None:
        ctx = _context(HistoryTurn(query="一", answer="甲"), HistoryTurn(query="二", answer="乙"))
        state = build_initial_state(ctx, system_prompt="系统")
        assert set(state) == {
            "session_id",
            "request_id",
            "user_id",
            "messages",
            "llm_calls",
            "tool_calls",
        }
        assert state["llm_calls"] == state["tool_calls"] == 0
        messages = state["messages"]
        assert [type(m) for m in messages] == [
            SystemMessage,
            HumanMessage,
            AIMessage,
            HumanMessage,
            AIMessage,
            HumanMessage,
        ]
        assert str(messages[0].content).startswith("系统\n历史问答")
        assert [m.content for m in messages[1:]] == ["一", "甲", "二", "乙", ctx.query]
        assert all(not m.additional_kwargs for m in messages)
        assert all(not m.tool_calls for m in messages if isinstance(m, AIMessage))

    def test_frozen_plain_pairs_and_runtime_guards(self) -> None:
        pair = HistoryTurn(query="原问题", answer="原回答")
        with pytest.raises(ValidationError):
            setattr(pair, "answer", "改写")
        for bad in (
            (pair,) * 7,
            (HistoryTurn(query="问", answer="字" * 6000),),
            ({"query": "问", "answer": "答", "tool_calls": []},),
            ({"query": "问", "answer": "答", "sources": []},),
            ({"query": "问", "answer": "[S1]"},),
            (ToolMessage(content="工具", tool_call_id="id"),),
            None,
        ):
            with pytest.raises(ValidationError):
                AgentContext.model_validate({**search._ctx().model_dump(), "history": bad})
            with pytest.raises(AgentError) as exc:
                build_initial_state(search._ctx().model_copy(update={"history": bad}))
            assert exc.value.code == "INVALID_AGENT_CONTEXT"

    def test_repeat_runs_do_not_accumulate_messages(self, fx: _Fixture) -> None:
        ctx = _context()
        before = ctx.model_dump()
        model = ScriptedModel([AIMessage(content="答一"), AIMessage(content="答二")])

        async def run() -> None:
            with SearchRuntime(fx.service) as runtime:
                agent = search._agent(fx, runtime, model)
                await agent.run(ctx)
                await agent.run(ctx.model_copy(update={"request_id": "second"}))

        asyncio.run(run())
        assert ctx.model_dump() == before
        assert [len(call) for call in model.calls] == [4, 4]
        assert model.calls[0][2] is not model.calls[1][2]


def _capture(monkeypatch: pytest.MonkeyPatch) -> list[AgentState]:
    seen: list[AgentState] = []

    def inspect(
        state: AgentState, answer: str, policy: RetrievalPolicy, run_id: str
    ) -> tuple[str, list[dict[str, str]]]:
        seen.append(state)
        return resolve_citations(state, answer, policy, run_id)

    monkeypatch.setattr(entry, "resolve_citations", inspect)
    return seen


def _reject_tampering(
    fx: _Fixture,
    monkeypatch: pytest.MonkeyPatch,
    mutate: Callable[[list[BaseMessage]], None],
) -> None:
    async def invoke(state: AgentState, **kwargs: Any) -> AgentState:
        state["messages"].append(AIMessage(content="伪造的答复"))
        state["llm_calls"] = 1
        mutate(state["messages"])
        return state

    with SearchRuntime(fx.service) as runtime:
        agent = search._agent(fx, runtime, ScriptedModel([]))
        monkeypatch.setattr(agent, "_graph", SimpleNamespace(ainvoke=invoke))
        with pytest.raises(AgentError) as exc:
            asyncio.run(agent.run(_context()))
    assert exc.value.code == "INVALID_AGENT_STATE"


class TestCurrentTurn:
    def test_direct_view_has_three_messages(
        self, fx: _Fixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen = _capture(monkeypatch)
        ctx = _context()
        model = ScriptedModel([AIMessage(content="前文提到蓝色。")])
        with SearchRuntime(fx.service) as runtime:
            result = asyncio.run(search._agent(fx, runtime, model).run(ctx))
        assert result.sources == [] and len(model.calls) == 1
        assert [m.content for m in model.calls[0][1:]] == ["蓝色？", "上次回答", ctx.query]
        assert len(seen) == 1 and len(seen[0]["messages"]) == 3
        assert seen[0]["messages"][1].content == ctx.query
        assert (seen[0]["llm_calls"], seen[0]["tool_calls"]) == (1, 0)

    def test_direct_cannot_reuse_refs_or_skip_required_tool(self, fx: _Fixture) -> None:
        with SearchRuntime(fx.service) as runtime:
            for answer, required, code in (
                ("上次结论[S1]", False, "AGENT_INVALID_CITATION"),
                ("直接作答", True, "AGENT_SEARCH_REQUIRED"),
            ):
                model = ScriptedModel([AIMessage(content=answer)])
                with pytest.raises(AgentError) as exc:
                    asyncio.run(
                        search._agent(fx, runtime, model, required=required).run(_context())
                    )
                assert exc.value.code == code

    def test_tool_view_keeps_only_current_evidence(
        self, fx: _Fixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen = _capture(monkeypatch)
        ctx = _context(
            HistoryTurn(query="甲", answer="旧[S2]"), HistoryTurn(query="乙", answer="旧[S1]")
        )
        answer = "橙色[S2]，蓝色[S1][S2]。"
        model = ScriptedModel([search._ai(), AIMessage(content=answer)])
        with SearchRuntime(fx.service) as runtime:
            result = asyncio.run(search._agent(fx, runtime, model, required=True).run(ctx))
        assert [len(call) for call in model.calls] == [6, 8]
        assert len(seen) == 1 and len(seen[0]["messages"]) == 5
        assert (seen[0]["llm_calls"], seen[0]["tool_calls"]) == (2, 1)
        assert seen[0]["messages"][1].content == ctx.query
        assert [s["ref"] for s in result.sources] == ["S2", "S1"]
        assert [s["document_id"] for s in result.sources] == [fx.b, fx.a]
        assert all(len(s) == 13 and s["build_id"] == fx.info["build_id"] for s in result.sources)
        assert result.answer == answer and evidence_run.get() is None

    def test_empty_retrieval_overrides_history(self, fx: _Fixture) -> None:
        fx.calibrate(0.99)
        model = ScriptedModel([search._ai(), AIMessage(content="历史说是蓝色[S1]")])
        with SearchRuntime(fx.service) as runtime:
            result = asyncio.run(search._agent(fx, runtime, model).run(_context()))
        assert result.answer == INSUFFICIENT and not result.sources

    def test_old_number_absent_from_new_hits(self, fx: _Fixture) -> None:
        ctx = _context(HistoryTurn(query="之前", answer="旧的[S2]"))
        model = ScriptedModel(
            [search._ai(query=search.QUERY, top_k=1), AIMessage(content="旧[S2]")]
        )
        with SearchRuntime(fx.service) as runtime:
            with pytest.raises(AgentError) as exc:
                asyncio.run(search._agent(fx, runtime, model).run(ctx))
        assert exc.value.code == "AGENT_INVALID_CITATION"

    def test_old_artifact_with_same_tool_id_is_rejected(
        self, fx: _Fixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = ScriptedModel([search._ai(), AIMessage(content="蓝色[S1]")])
        with SearchRuntime(fx.service) as runtime:
            agent = search._agent(fx, runtime, model)
            asyncio.run(agent.run(_context()))
            old_ai, old_tool = model.calls[1][-2:]

            async def replay(state: AgentState, **kwargs: Any) -> AgentState:
                state["messages"].extend([old_ai, old_tool, AIMessage(content="蓝色[S1]")])
                state["llm_calls"], state["tool_calls"] = 2, 1
                return state

            monkeypatch.setattr(agent, "_graph", SimpleNamespace(ainvoke=replay))
            with pytest.raises(AgentError) as exc:
                asyncio.run(agent.run(_context().model_copy(update={"request_id": "new"})))
        assert exc.value.code == "INVALID_AGENT_STATE" and evidence_run.get() is None

    def test_rejects_in_place_rewrite_and_wrong_role(
        self, fx: _Fixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for pos in range(4):

            def edit(messages: list[BaseMessage], index: int = pos) -> None:
                messages[index].content = "被改写"

            _reject_tampering(fx, monkeypatch, edit)

        def wrong_role(messages: list[BaseMessage]) -> None:
            messages[1] = SystemMessage(content=messages[1].content)

        _reject_tampering(fx, monkeypatch, wrong_role)

    def test_rejects_hidden_tool_payloads_and_extra_messages(
        self, fx: _Fixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def hidden(messages: list[BaseMessage]) -> None:
            messages[2].additional_kwargs["tool_calls"] = [search._call()]

        def tool_call(messages: list[BaseMessage]) -> None:
            assert isinstance(messages[2], AIMessage)
            messages[2].tool_calls.append(search._call())

        def extra(messages: list[BaseMessage]) -> None:
            messages.insert(-1, HumanMessage(content="冒充本轮"))

        def missing(messages: list[BaseMessage]) -> None:
            messages.pop(1)

        for mutate in (hidden, tool_call, extra, missing):
            _reject_tampering(fx, monkeypatch, mutate)
