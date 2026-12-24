"""从业务轮次投影出本次请求可使用的纯文本历史。"""

from typing import TYPE_CHECKING, Annotated, Final

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
)

from knowledge_base_agent.conversations.text import (
    MAX_HISTORY_CHARS,
    MAX_HISTORY_TURNS,
    MAX_QUERY_CHARS,
    Text,
)
from knowledge_base_agent.core.exceptions import RepositoryError

if TYPE_CHECKING:
    from knowledge_base_agent.conversations.models import ProcessingTurn
    from knowledge_base_agent.conversations.protocol import ConversationRepository


def _without_refs(text: str) -> str:
    # citations 经 state 依赖 AgentContext。推迟导入，沿用 5B 的合法编号边界。
    from knowledge_base_agent.agent.citations import _REF

    return _REF.sub("", text)


class HistoryTurn(BaseModel):
    """单轮纯文本，禁止携带角色、来源、工具参数或其他元数据。"""

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        hide_input_in_errors=True,
        revalidate_instances="always",
    )

    query: Text = Field(max_length=MAX_QUERY_CHARS, repr=False)
    answer: Text = Field(max_length=MAX_HISTORY_CHARS, repr=False)

    @field_validator("query", "answer")
    @classmethod
    def remove_old_refs(cls, value: str) -> str:
        cleaned = _without_refs(value)
        if not cleaned.strip():
            raise ValueError("移除旧引用后历史正文为空")
        return cleaned


def _check_budget(history: tuple[HistoryTurn, ...]) -> tuple[HistoryTurn, ...]:
    if sum(len(pair.query) + len(pair.answer) for pair in history) > MAX_HISTORY_CHARS:
        raise ValueError("历史正文超过字符预算")
    return history


HistoryWindow = Annotated[
    tuple[HistoryTurn, ...],
    Field(strict=True, max_length=MAX_HISTORY_TURNS),
    AfterValidator(_check_budget),
]
HISTORY_ADAPTER: Final[TypeAdapter[HistoryWindow]] = TypeAdapter(
    HistoryWindow, config=ConfigDict(hide_input_in_errors=True)
)


def load_history(
    repository: "ConversationRepository", pending: "ProcessingTurn"
) -> tuple[HistoryTurn, ...]:
    """占位后读取最近成功轮次。出现超长或清理后为空的轮次时停止向前取。"""
    # Agent 只需要上面的纯文本类型。读取业务轮次时才加载持久化模型。
    from knowledge_base_agent.conversations.models import CompletedTurn

    recent = repository.recent_completed(
        pending.session_id, before_turn=pending.turn_no, limit=MAX_HISTORY_TURNS
    )
    remaining = MAX_HISTORY_CHARS
    before = pending.turn_no
    selected: list[HistoryTurn] = []
    for row in recent[:MAX_HISTORY_TURNS]:
        # 重新验证嵌套消息，避免 model_copy(update=...) 把错误角色带进纯文本历史。
        try:
            record = CompletedTurn.model_validate(row)
        except ValidationError:
            raise RepositoryError("历史轮次数据不合法", code="MONGO_READ_ERROR") from None
        if (
            record.user_id != pending.user_id
            or record.session_id != pending.session_id
            or record.turn_id == pending.turn_id
            or record.request_id == pending.request_id
            or record.turn_no >= before
        ):
            raise RepositoryError("历史轮次身份或顺序异常", code="MONGO_READ_ERROR")
        before = record.turn_no
        query = record.user_message.content
        answer = record.assistant_message.content
        # 按原始正文计算预算，避免清理引用后塞入更多旧轮次。
        size = len(query) + len(answer)
        if size > remaining:
            break
        try:
            pair = HistoryTurn(query=query, answer=answer)
        except ValidationError:
            # 已校验的 CompletedTurn 可能只含合法编号，此时不能保留半轮。
            if not _without_refs(query).strip() or not _without_refs(answer).strip():
                break
            raise RepositoryError("历史消息正文异常", code="MONGO_READ_ERROR") from None
        selected.append(pair)
        remaining -= size
    return tuple(reversed(selected))
