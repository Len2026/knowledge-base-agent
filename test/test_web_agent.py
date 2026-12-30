"""同一张真实图，模型和网页提供商均为进程内替身。"""

import asyncio
from typing import cast

import pytest
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from test_web_evidence import Fake

from knowledge_base_agent.agent.citations import RetrievalPolicy
from knowledge_base_agent.agent.knowledge_agent import KnowledgeAgent
from knowledge_base_agent.agent.protocol import AgentContext
from knowledge_base_agent.agent.web import WEB_INSUFFICIENT, is_web
from knowledge_base_agent.bootstrap.retrieval_agent import _ScopedExecutor
from knowledge_base_agent.core.exceptions import AppError
from knowledge_base_agent.integrations.web_search.port import WebGrant
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.tools.executor import evidence_run
from knowledge_base_agent.tools.registry import ToolRegistry
from knowledge_base_agent.tools.web_search import create_web_search


class Model:
    def __init__(self, answer: str = "说明 [S2][S1][S2]", tool: str = "web_search") -> None:
        self.answer = answer
        self.tool = tool
        self.calls: list[int] = []

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.calls.append(len(messages))
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content=self.answer)
        if not is_web(evidence_run.get()):
            return AIMessage(content="local")
        if not self.tool:
            return AIMessage(content="direct")
        return AIMessage(content="", tool_calls=[{"name": self.tool, "args": {}, "id": "tool"}])


def agent(model: Model, provider: Fake, user: str = "user") -> KnowledgeAgent:
    registry = ToolRegistry()
    registry.register(create_web_search(provider))
    return KnowledgeAgent(
        cast(LLMClient, model),
        _ScopedExecutor(registry),
        retrieval=RetrievalPolicy(user, "a" * 32, True),
        web_enabled=True,
    )


def context(query: str = "问题") -> AgentContext:
    grant = WebGrant.issue(
        user_id="user",
        session_id="session",
        request_id="request",
        query=query,
        allow_remote_context=True,
        allow_web_search=True,
    )
    return AgentContext(
        session_id="session",
        request_id="request",
        user_id="user",
        query=query,
        scope="web",
        web_grant=grant,
        web_deadline=asyncio.get_running_loop().time() + 10,
    )


def test_web_graph() -> None:
    async def run() -> None:
        model, provider = Model(), Fake()
        result = await agent(model, provider).run(context())
        assert provider.sent == ["问题"] and model.calls == [2, 4]
        assert [s["ref"] for s in result.sources] == ["S2", "S1"]
        assert all(s["kind"] == "web" and len(s) == 6 for s in result.sources)
        assert evidence_run.get() is None

    asyncio.run(run())


@pytest.mark.parametrize(
    "change",
    [
        {"web_grant": None},
        {"request_id": "x"},
        {"session_id": "x"},
        {"query": "other"},
        {"scope": "knowledge"},
        {"web_deadline": 0},
        {"user_id": "other"},
    ],
)
def test_denied_before_model(change: dict[str, object]) -> None:
    async def run() -> None:
        model, provider = Model(), Fake()
        with pytest.raises(AppError):
            await agent(model, provider).run(context().model_copy(update=change))
        assert not model.calls and not provider.sent

    asyncio.run(run())


@pytest.mark.parametrize("answer", ["没引用", "只在代码 `[S1]`", "[S2]", "错误 [S3]"])
def test_invalid_citations(answer: str) -> None:
    async def run() -> None:
        with pytest.raises(AppError) as err:
            await agent(Model(answer), Fake()).run(context())
        assert err.value.code == "AGENT_INVALID_CITATION"

    asyncio.run(run())


@pytest.mark.parametrize("tool", ["knowledge_search", ""])
def test_wrong_tool_or_direct(tool: str) -> None:
    async def run() -> None:
        provider = Fake()
        with pytest.raises(AppError) as err:
            await agent(Model(tool=tool), provider).run(context())
        assert err.value.code == ("WEB_SEARCH_DENIED" if tool else "AGENT_SEARCH_REQUIRED")
        assert not provider.sent

    asyncio.run(run())


def test_no_evidence_and_concurrent_local() -> None:
    async def run() -> None:
        provider = Fake(())
        shared = agent(Model(), provider)
        local = AgentContext(user_id="user", query="private", session_id="s", request_id="r")
        result, other = await asyncio.gather(
            shared.run(context()), shared.run(local), return_exceptions=True
        )
        assert not isinstance(result, BaseException)
        assert result.answer == WEB_INSUFFICIENT and result.sources == []
        assert isinstance(other, AppError) and other.code == "AGENT_SEARCH_REQUIRED"
        assert provider.sent == ["问题"]

    asyncio.run(run())


@pytest.mark.parametrize("name", ["knowledge_search", "web_search"])
def test_missing_strategy_fails_before_registry(name: str) -> None:
    with pytest.raises(AppError) as err:
        asyncio.run(
            _ScopedExecutor(ToolRegistry()).aexecute({"name": name, "args": {}, "id": "synthetic"})
        )
    assert err.value.code == "WEB_SEARCH_DENIED"
