"""会话、整轮问答与 5B 公开来源快照。持久化字段必须显式提供。"""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Final, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    field_serializer,
    model_validator,
)

from knowledge_base_agent.conversations.text import (
    MAX_HISTORY_CHARS as MAX_HISTORY_CHARS,
)
from knowledge_base_agent.conversations.text import (
    MAX_HISTORY_TURNS as MAX_HISTORY_TURNS,
)
from knowledge_base_agent.conversations.text import (
    MAX_QUERY_CHARS as MAX_QUERY_CHARS,
)
from knowledge_base_agent.conversations.text import (
    Text as Text,
)
from knowledge_base_agent.documents.models import (
    SHA256,
    FileName,
    PositiveInt,
    UTCDateTime,
    UUID4String,
)
from knowledge_base_agent.retrieval.models import BuildId
from knowledge_base_agent.tools.evidence import sha

DEFAULT_TITLE: Final = "新会话"
MAX_TITLE_CHARS: Final = 80
MAX_IN_FLIGHT: Final = 2
CHAT_TIMEOUT_SECONDS: Final = 180
MAX_TURN_BYTES: Final = 1_048_576


def _milliseconds(value: datetime) -> datetime:
    """先由 5A 的 UTCDateTime 统一时区，再对齐 BSON 精度。"""
    return value.replace(microsecond=value.microsecond // 1000 * 1000)


def _trimmed(value: str) -> str:
    if value != value.strip():
        raise ValueError("入库前应去除首尾空白")
    return value


def query_digest(query: str) -> str:
    """同一会话内用请求 ID 与规范化问题摘要识别重发。"""
    return sha(query.strip())


Timestamp = Annotated[UTCDateTime, AfterValidator(_milliseconds)]
Title = Annotated[Text, Field(max_length=MAX_TITLE_CHARS), AfterValidator(_trimmed)]
_PositiveString = Annotated[str, StringConstraints(pattern=r"^[1-9][0-9]*$", max_length=19)]
_Offset = Annotated[str, StringConstraints(pattern=r"^(0|[1-9][0-9]*)$", max_length=19)]


class _Record(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        populate_by_name=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )


class _Scoped(_Record):
    # 原始个人库文档和写回的终态均省略范围字段。
    scope: Literal["knowledge", "web"] = Field(
        default="knowledge", exclude_if=lambda v: v == "knowledge"
    )


class SessionRecord(_Scoped):
    """创建时由服务层填入默认标题，读取缺失标题的记录应失败。"""

    session_id: UUID4String = Field(alias="_id")
    user_id: Text
    creation_id: UUID4String
    title: Title = Field(repr=False)
    created_at: Timestamp


class SessionCursor(_Record):
    """与会话列表的双键降序索引对应。"""

    created_at: Timestamp
    session_id: UUID4String


class SourceSnapshot(_Record):
    """只保存 Evidence.source 的公开投影，不从历史重新推导引用。"""

    ref: Literal["S1", "S2", "S3", "S4", "S5"]
    document_id: UUID4String
    file_name: FileName = Field(repr=False)
    chunk_id: SHA256
    section: str = Field(repr=False)
    start_line: _PositiveString
    end_line: _PositiveString
    start_char: _Offset
    end_char: _PositiveString
    attempt_count: _PositiveString
    content_sha256: SHA256
    build_id: BuildId
    excerpt: str = Field(min_length=1, max_length=240, repr=False)

    @model_validator(mode="after")
    def validate_range(self) -> Self:
        if int(self.end_line) < int(self.start_line):
            raise ValueError("来源行号倒置")
        # 坐标指向完整片段，公开摘录仅保留前 240 字符。
        span = int(self.end_char) - int(self.start_char)
        if len(self.excerpt) != min(span, 240):
            raise ValueError("来源摘录长度与片段范围不符")
        return self


def _freeze_array(value: object) -> object:
    # BSON 数组解码为 list。只接收有序数组，拒绝集合或任意可迭代对象。
    return tuple(value) if isinstance(value, list) else value


class WebSourceSnapshot(_Record):
    kind: Literal["web"]
    ref: Literal["S1", "S2", "S3", "S4", "S5"]
    title: str = Field(min_length=1, max_length=160, repr=False)
    url: str = Field(min_length=1, max_length=2048, repr=False)
    excerpt: str = Field(min_length=1, max_length=240, repr=False)
    retrieved_at: str = Field(
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z$"
    )

    @model_validator(mode="after")
    def validate_web(self) -> Self:
        from knowledge_base_agent.integrations.web_search.policy import Candidate

        datetime.fromisoformat(self.retrieved_at)
        if Candidate.parse(self.title, self.url, self.excerpt) != Candidate(
            self.title, self.url, self.excerpt
        ):
            raise ValueError("网页来源无效")
        return self


Source = SourceSnapshot | WebSourceSnapshot


class Message(_Record):
    message_id: UUID4String
    seq: PositiveInt
    role: Literal["user", "assistant"]
    content: Text = Field(repr=False)
    created_at: Timestamp
    sources: Annotated[
        tuple[Source, ...], BeforeValidator(_freeze_array), Field(max_length=5, repr=False)
    ]

    @field_serializer("sources")
    def serialize_sources(self, sources: tuple[Source, ...]) -> list[Source]:
        return list(sources)

    @model_validator(mode="after")
    def validate_message(self) -> Self:
        if self.role == "user":
            if self.sources:
                raise ValueError("用户消息不能携带来源")
            if len(self.content) > MAX_QUERY_CHARS:
                raise ValueError("问题超过长度限制")
            _trimmed(self.content)
        if len({s.ref for s in self.sources}) != len(self.sources):
            raise ValueError("来源编号重复")
        local = [s for s in self.sources if isinstance(s, SourceSnapshot)]
        web = [s for s in self.sources if isinstance(s, WebSourceSnapshot)]
        if (
            (local and web)
            or len({w.url for w in web}) != len(web)
            or len({w.retrieved_at for w in web}) > 1
        ):
            raise ValueError("来源混用或网页快照不一致")
        if len({s.chunk_id for s in local}) != len(local):
            raise ValueError("来源片段重复")
        if len({s.build_id for s in local}) > 1:
            raise ValueError("来源构建版本不一致")
        return self


class TurnStatus(StrEnum):
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


# 只允许受理后的安全错误码。未知内部异常由服务层归一为 INTERNAL_ERROR。
FailureCode = Literal[
    "INTERRUPTED",
    "CHAT_TIMEOUT",
    "ANSWER_TOO_LARGE",
    "INTERNAL_ERROR",
    "MONGO_CONNECTION_ERROR",
    "MONGO_READ_ERROR",
    "MONGO_WRITE_ERROR",
    "LLM_AUTH_ERROR",
    "LLM_RATE_LIMIT",
    "LLM_CONNECTION_ERROR",
    "LLM_TIMEOUT",
    "LLM_REQUEST_ERROR",
    "AGENT_INVALID_FINAL_RESPONSE",
    "AGENT_INVALID_CITATION",
    "AGENT_SEARCH_REQUIRED",
    "AGENT_TRACING_ENABLED",
    "AGENT_USER_MISMATCH",
    "AGENT_RECURSION_LIMIT_EXCEEDED",
    "AGENT_LLM_CALL_LIMIT_EXCEEDED",
    "INVALID_AGENT_STATE",
    "INVALID_TOOL_CALL",
    "INVALID_TOOL_ARGUMENTS",
    "INVALID_TOOL_RESULT",
    "TOOL_CALL_LIMIT_EXCEEDED",
    "MULTIPLE_TOOL_CALLS_NOT_SUPPORTED",
    "TOOL_NOT_FOUND",
    "TOOL_EXECUTION_ERROR",
    "UNCALIBRATED",
    "CALIBRATION_MISMATCH",
    "INDEX_NOT_READY",
    "INDEX_ACTIVE_CHANGED",
    "INDEX_SCOPE_MISMATCH",
    "INDEX_RECIPE_CHANGED",
    "INDEX_HIT_INVALID",
    "INDEX_SEARCH_INVALID",
    "INDEX_CATALOG_INVALID",
    "SOURCE_STALE",
    "SOURCE_UNAVAILABLE",
    "CHUNK_MISMATCH",
    "EMBED_OUTPUT_INVALID",
    "RERANK_OUTPUT_INVALID",
    "SEARCH_FAILED",
    "SEARCH_TIMEOUT",
    "SEARCH_BUSY",
    "SEARCH_CLOSED",
    "SEARCH_RESULT_INVALID",
    "WEB_SEARCH_DENIED",
    "WEB_SEARCH_TIMEOUT",
    "WEB_SEARCH_UNAVAILABLE",
    "WEB_SEARCH_RATE_LIMIT",
    "WEB_SEARCH_INVALID_RESPONSE",
]


class TurnClaim(_Scoped):
    """申请占位的身份信息。仓储分配 turn_no，正文只在完成时写入。"""

    turn_id: UUID4String = Field(alias="_id")
    user_id: Text
    session_id: UUID4String
    request_id: UUID4String
    query_sha256: SHA256 = Field(repr=False)
    started_at: Timestamp


class _Turn(TurnClaim):
    # 2n 需要落入 BSON 有符号 64 位整数范围。
    turn_no: PositiveInt = Field(le=(2**63 - 1) // 2)


class ProcessingTurn(_Turn):
    status: Literal[TurnStatus.PROCESSING]


class _FinishedTurn(_Turn):
    finished_at: Timestamp

    @model_validator(mode="after")
    def validate_time(self) -> Self:
        if self.finished_at < self.started_at:
            raise ValueError("结束时间早于受理时间")
        return self


class FailedTurn(_FinishedTurn):
    status: Literal[TurnStatus.FAILED]
    error_code: FailureCode


class CompletedTurn(_FinishedTurn):
    status: Literal[TurnStatus.COMPLETED]
    user_message: Message
    assistant_message: Message

    @model_validator(mode="after")
    def validate_pair(self) -> Self:
        user, assistant = self.user_message, self.assistant_message
        if (user.role, assistant.role) != ("user", "assistant"):
            raise ValueError("一轮必须包含用户问题和助手回答")
        if user.message_id == assistant.message_id:
            raise ValueError("两条消息不能共用 ID")
        if (user.seq, assistant.seq) != (2 * self.turn_no - 1, 2 * self.turn_no):
            raise ValueError("消息顺序与轮次不匹配")
        if (user.created_at, assistant.created_at) != (self.started_at, self.finished_at):
            raise ValueError("消息时间与轮次时间不一致")
        if any(
            isinstance(s, WebSourceSnapshot) != (self.scope == "web") for s in assistant.sources
        ):
            raise ValueError("来源类型与会话不符")
        if self.scope == "web":
            from knowledge_base_agent.agent.citations import scan_citations
            from knowledge_base_agent.agent.web import WEB_INSUFFICIENT
            from knowledge_base_agent.core.exceptions import AppError
            from knowledge_base_agent.integrations.web_search.policy import check_query

            try:
                check_query(user.content)
                refs, has_text = scan_citations(assistant.content)
            except AppError:
                raise ValueError("网页问题或引用异常") from None
            if (
                refs != tuple(s.ref for s in assistant.sources)
                or not has_text
                or bool(refs) == (assistant.content == WEB_INSUFFICIENT)
            ):
                raise ValueError("网页回答与来源不一致")
        if self.query_sha256 != query_digest(user.content):
            raise ValueError("问题与受理时的摘要不匹配")
        return self


TurnRecord = Annotated[ProcessingTurn | CompletedTurn | FailedTurn, Field(discriminator="status")]
TURN_ADAPTER: Final[TypeAdapter[TurnRecord]] = TypeAdapter(
    TurnRecord, config=ConfigDict(hide_input_in_errors=True)
)
