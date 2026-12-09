"""Agent 接口与数据模型测试。"""

import asyncio

import pytest
from pydantic import ValidationError

from knowledge_base_agent.agent.protocol import (
    AgentContext,
    AgentProtocol,
    AgentResult,
)


class MockAgent:
    """用于验证 Agent 接口的模拟实现。"""

    async def run(self, context: AgentContext) -> AgentResult:
        return AgentResult(
            session_id=context.session_id,
            request_id=context.request_id,
            answer=f"模拟回答：{context.query}",
        )


def test_agent_context() -> None:
    """验证 Agent 输入模型。"""

    context = AgentContext(
        session_id="session_001",
        request_id="request_001",
        query="什么是 RAG？",
    )

    assert context.session_id == "session_001"
    assert context.request_id == "request_001"
    assert context.query == "什么是 RAG？"
    assert context.user_id == "default_user"


def test_invalid_context_query() -> None:
    """验证空查询不能通过校验。"""

    with pytest.raises(ValidationError):
        AgentContext(
            session_id="session_001",
            request_id="request_001",
            query="",
        )


def test_invalid_context_session_id() -> None:
    """验证空会话标识不能通过校验。"""

    with pytest.raises(ValidationError):
        AgentContext(
            session_id="",
            request_id="request_001",
            query="测试问题",
        )


def test_agent_result() -> None:
    """验证 Agent 输出模型。"""

    result = AgentResult(
        session_id="session_001",
        request_id="request_001",
        answer="这是一个测试回答",
    )

    assert result.answer == "这是一个测试回答"
    assert result.sources == []


def test_agent_result_serialization() -> None:
    """验证 Agent 结果序列化。"""

    result = AgentResult(
        session_id="session_001",
        request_id="request_001",
        answer="RAG 是检索增强生成。",
        sources=[
            {
                "document_id": "doc_001",
                "title": "RAG 学习笔记",
                "chunk_id": "chunk_001",
            }
        ],
    )

    data = result.model_dump()

    assert data["session_id"] == "session_001"
    assert data["request_id"] == "request_001"
    assert data["sources"][0]["document_id"] == "doc_001"


def test_sources_are_independent() -> None:
    """验证不同结果对象的来源列表相互独立。"""

    first = AgentResult(
        session_id="session_001",
        request_id="request_001",
        answer="第一个回答",
    )

    second = AgentResult(
        session_id="session_001",
        request_id="request_002",
        answer="第二个回答",
    )

    first.sources.append({"document_id": "doc_001"})

    assert len(first.sources) == 1
    assert second.sources == []


def test_agent_protocol() -> None:
    """验证模拟 Agent 满足统一执行接口。"""

    agent: AgentProtocol = MockAgent()

    context = AgentContext(
        session_id="session_001",
        request_id="request_001",
        query="什么是 Agent？",
    )

    result = asyncio.run(agent.run(context))

    assert isinstance(result, AgentResult)
    assert result.session_id == context.session_id
    assert result.request_id == context.request_id
    assert result.answer == "模拟回答：什么是 Agent？"
    assert result.sources == []
