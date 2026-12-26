"""7.2a SSE v1 的 data 白名单。事件名由编码器按类型指定。"""

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from knowledge_base_agent.api.schemas import ChatOut, ErrorDetail
from knowledge_base_agent.documents.models import PositiveInt, UUID4String, VersionOne
from knowledge_base_agent.tools.evidence import SEARCH_TOOL

DELTA_CHARS: Final = 128
ToolOutcome = Literal["hits", "no_evidence"]


class EventData(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", hide_input_in_errors=True)

    v: VersionOne = 1
    session_id: UUID4String
    request_id: UUID4String
    seq: PositiveInt


class StartData(EventData):
    seq: PositiveInt = Field(default=1, le=1)
    turn_no: PositiveInt = Field(le=(2**63 - 1) // 2)
    replayed: bool


class ToolStartData(EventData):
    name: Literal["knowledge_search"] = SEARCH_TOOL


class ToolEndData(ToolStartData):
    outcome: ToolOutcome


class DeltaData(EventData):
    # 整段可能只有换行或空格，不能套用整条消息的非空白规则。
    text: str = Field(min_length=1, max_length=DELTA_CHARS, repr=False)


class CompletedData(EventData):
    result: ChatOut = Field(repr=False)


class ErrorData(EventData):
    http_status: int = Field(ge=400, le=599)
    error: ErrorDetail = Field(repr=False)
