"""非流式 API 的白名单投影。禁止直接序列化 Mongo 业务记录。"""

from base64 import b64decode, urlsafe_b64encode
from typing import Annotated, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from knowledge_base_agent.conversations.models import (
    DEFAULT_TITLE,
    MAX_QUERY_CHARS,
    CompletedTurn,
    FailedTurn,
    FailureCode,
    Message,
    SessionCursor,
    SessionRecord,
    Source,
    Text,
    Timestamp,
    Title,
    TurnRecord,
    TurnStatus,
)
from knowledge_base_agent.core.exceptions import ConversationError
from knowledge_base_agent.documents.models import PositiveInt, UUID4String


class _Schema(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


def _strip(value: object) -> object:
    return value.strip() if isinstance(value, str) else value


class CreateSessionIn(_Schema):
    creation_id: UUID4String
    title: Annotated[Title, BeforeValidator(_strip)] = DEFAULT_TITLE


class ChatIn(_Schema):
    request_id: UUID4String
    query: Annotated[Text, Field(max_length=MAX_QUERY_CHARS), BeforeValidator(_strip)]
    allow_remote_context: bool = False


class WebChatIn(ChatIn):
    allow_web_search: bool = False


class SessionOut(_Schema):
    session_id: UUID4String
    title: Title
    created_at: Timestamp

    @classmethod
    def from_record(cls, item: SessionRecord) -> Self:
        return cls(session_id=item.session_id, title=item.title, created_at=item.created_at)


def encode_cursor(cursor: SessionCursor) -> str:
    raw = cursor.model_dump_json().encode("utf-8")
    return urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def decode_cursor(token: str) -> SessionCursor:
    """只接受本服务生成的规范编码。用户范围始终由仓储的固定用户决定。"""
    try:
        if not 1 <= len(token) <= 192:
            raise ValueError
        raw = b64decode(token + "=" * (-len(token) % 4), altchars=b"-_", validate=True)
        cursor = SessionCursor.model_validate_json(raw)
        if encode_cursor(cursor) != token:
            raise ValueError
        return cursor
    except (ValueError, OverflowError):
        raise ConversationError("分页游标无效", code="VALIDATION_ERROR") from None


class SessionPage(_Schema):
    items: list[SessionOut]
    next_cursor: str | None


# 沿用 6.1 的不可变 13 字段快照，保持 5B 首次引用顺序和数字字符串。
SourceOut = Source
Sources = Annotated[tuple[SourceOut, ...], Field(max_length=5)]


class MessageOut(_Schema):
    message_id: UUID4String
    request_id: UUID4String
    turn_no: PositiveInt
    seq: PositiveInt
    role: Literal["user", "assistant"]
    content: Text
    created_at: Timestamp
    sources: Sources

    @classmethod
    def from_message(cls, turn: CompletedTurn, message: Message) -> Self:
        return cls(
            message_id=message.message_id,
            request_id=turn.request_id,
            turn_no=turn.turn_no,
            seq=message.seq,
            role=message.role,
            content=message.content,
            created_at=message.created_at,
            sources=message.sources,
        )


class MessagePage(_Schema):
    items: list[MessageOut]
    next_before_turn: PositiveInt | None


class ChatOut(_Schema):
    session_id: UUID4String
    request_id: UUID4String
    answer: Text
    sources: Sources
    turn_no: PositiveInt
    user_message_id: UUID4String
    assistant_message_id: UUID4String
    user_seq: PositiveInt
    assistant_seq: PositiveInt
    completed_at: Timestamp

    @classmethod
    def from_turn(cls, turn: CompletedTurn) -> Self:
        return cls(
            session_id=turn.session_id,
            request_id=turn.request_id,
            answer=turn.assistant_message.content,
            sources=turn.assistant_message.sources,
            turn_no=turn.turn_no,
            user_message_id=turn.user_message.message_id,
            assistant_message_id=turn.assistant_message.message_id,
            user_seq=turn.user_message.seq,
            assistant_seq=turn.assistant_message.seq,
            completed_at=turn.finished_at,
        )


class RequestOut(_Schema):
    request_id: UUID4String
    status: TurnStatus
    turn_no: PositiveInt
    result: ChatOut | None
    error_code: FailureCode | None

    @classmethod
    def from_turn(cls, turn: TurnRecord) -> Self:
        return cls(
            request_id=turn.request_id,
            status=turn.status,
            turn_no=turn.turn_no,
            result=ChatOut.from_turn(turn) if isinstance(turn, CompletedTurn) else None,
            error_code=turn.error_code if isinstance(turn, FailedTurn) else None,
        )


class LiveOut(_Schema):
    status: Literal["alive"] = "alive"


class ReadyOut(_Schema):
    sessions_ready: bool
    chat_ready: bool
    code: str | None


Action = Literal["fix_input", "check_request", "retry_same", "new_request", "check_service", "none"]


class ErrorDetail(_Schema):
    code: str
    message: str
    request_id: UUID4String | None
    cause_code: FailureCode | None
    next_action: Action


class ErrorOut(_Schema):
    error: ErrorDetail
