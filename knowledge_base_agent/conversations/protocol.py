"""固定用户的同步会话仓储接口。调用方持有客户端并负责调度阻塞操作。"""

from collections.abc import Iterator
from datetime import datetime
from typing import Protocol

from knowledge_base_agent.conversations.models import (
    CompletedTurn,
    FailedTurn,
    ProcessingTurn,
    SessionCursor,
    SessionRecord,
    TurnClaim,
    TurnRecord,
)


class ConversationRepository(Protocol):
    """读写均限定构造时绑定的用户。写结果未知时须回查，不能假定失败。"""

    def ensure_indexes(self) -> None: ...

    def create_session(self, record: SessionRecord) -> tuple[SessionRecord, bool]:
        """返回会话与是否新建。同 creation_id 异标题必须报冲突。"""
        ...

    def get_session(self, session_id: str) -> SessionRecord | None: ...

    def list_sessions(
        self, *, before: SessionCursor | None, limit: int, web: bool = False
    ) -> list[SessionRecord]:
        """按 (created_at, _id) 降序，排除游标本身。"""
        ...

    def get_request(self, session_id: str, request_id: str) -> TurnRecord | None: ...

    def claim_turn(self, claim: TurnClaim) -> ProcessingTurn:
        """仅成功获得新执行权时返回。重复键或会话忙时抛出冲突并由调用方回查。"""
        ...

    def recent_completed(
        self, session_id: str, *, before_turn: int, limit: int
    ) -> list[CompletedTurn]:
        """仅返回当前轮次之前的成功历史，按轮次从新到旧供截断。"""
        ...

    def page_completed(
        self, session_id: str, *, before_turn: int | None, limit: int
    ) -> list[CompletedTurn]:
        """取游标之前最近的完整成功轮次，返回时按轮次升序。"""
        ...

    def complete_turn(self, record: CompletedTurn) -> CompletedTurn | None:
        """匹配原占位身份、摘要、轮次与 PROCESSING 后原子提交。未命中返回 None。"""
        ...

    def fail_turn(self, record: FailedTurn) -> FailedTurn | None:
        """与完成写使用同一条件，不得覆盖终态或留下半轮。"""
        ...

    def list_pending(self) -> Iterator[ProcessingTurn]:
        """按页读取本用户挂起的轮次，交给调用方前关闭本页游标。"""
        ...

    def recover_interrupted(
        self, pending: ProcessingTurn, *, finished_at: datetime
    ) -> FailedTurn | None:
        """停服核实后只允许将指定占位条件更新为 FAILED / INTERRUPTED。"""
        ...
