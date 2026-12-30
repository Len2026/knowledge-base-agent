"""Agent 执行接口与输入输出数据模型。"""

from typing import Literal, Protocol

from pydantic import BaseModel, Field

from knowledge_base_agent.conversations.history import HistoryTurn as HistoryTurn
from knowledge_base_agent.conversations.history import HistoryWindow
from knowledge_base_agent.integrations.web_search.port import WebGrant


class AgentContext(BaseModel):
    """一次 Agent 请求的输入上下文。"""

    session_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    user_id: str = Field(default="default_user", min_length=1)
    scope: Literal["knowledge", "web"] = "knowledge"
    web_grant: WebGrant | None = Field(default=None, exclude=True, repr=False)
    web_deadline: float | None = Field(default=None, exclude=True, repr=False)
    history: HistoryWindow = Field(default=(), repr=False)


class AgentResult(BaseModel):
    """一次 Agent 请求的执行结果。"""

    session_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    sources: list[dict[str, str]] = Field(default_factory=list)


class AgentProtocol(Protocol):
    """Agent 统一执行接口。"""

    async def run(self, context: AgentContext) -> AgentResult:
        """执行 Agent 请求并返回结果。"""
        ...
