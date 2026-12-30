"""固定用户的会话仓储。调用方使用 5A create_mongo_client 并负责关闭客户端。"""

from collections.abc import Callable, Iterator
from datetime import datetime
from typing import Any, TypeVar

from bson import BSON
from bson.errors import BSONError, InvalidBSON
from pydantic import BaseModel, TypeAdapter
from pymongo import ASCENDING, DESCENDING, IndexModel, MongoClient, ReadPreference
from pymongo.collection import Collection
from pymongo.errors import (
    ConnectionFailure,
    DuplicateKeyError,
    InvalidName,
    PyMongoError,
    WriteConcernError,
)

from knowledge_base_agent.conversations.models import (
    MAX_TURN_BYTES,
    TURN_ADAPTER,
    CompletedTurn,
    FailedTurn,
    ProcessingTurn,
    SessionCursor,
    SessionRecord,
    TurnClaim,
    TurnRecord,
    TurnStatus,
)
from knowledge_base_agent.core.exceptions import (
    ConfigurationError,
    ConversationError,
    RepositoryError,
)
from knowledge_base_agent.documents.models import UUID4String

_Row = dict[str, Any]
_UUID: TypeAdapter[str] = TypeAdapter(UUID4String)
_Model = TypeVar("_Model", bound=BaseModel)
_Finished = TypeVar("_Finished", CompletedTurn, FailedTurn)
_Result = TypeVar("_Result")
_PAGE_SIZE = 100
_SIMPLE = {"locale": "simple"}


def _invalid() -> ConversationError:
    return ConversationError("会话身份或状态不合法", code="CONVERSATION_STATE_CONFLICT")


def _corrupt() -> RepositoryError:
    return RepositoryError("会话记录不合法", code="MONGO_READ_ERROR")


def _unknown() -> RepositoryError:
    return RepositoryError("会话写入结果未知，请按原键回查", code="MONGO_STATE_UNKNOWN")


def _write_error() -> RepositoryError:
    return RepositoryError("会话写入失败", code="MONGO_WRITE_ERROR")


def _uuid(value: str) -> str:
    try:
        return _UUID.validate_python(value)
    except ValueError:
        raise _invalid() from None


def _limit(value: int) -> int:
    if type(value) is not int or not 1 <= value <= _PAGE_SIZE:
        raise _invalid()
    return value


def _validated(model: type[_Model], value: _Model) -> _Model:
    # 防止 model_construct / model_copy(update=...) 绕过业务校验。
    if type(value) is not model:
        raise _invalid()
    try:
        return model.model_validate(value)
    except (ValueError, OverflowError):
        raise _invalid() from None


def _read(operation: Callable[[], _Result]) -> _Result:
    try:
        return operation()
    except ConnectionFailure:
        raise RepositoryError("无法连接 MongoDB", code="MONGO_CONNECTION_ERROR") from None
    except (PyMongoError, BSONError, OverflowError):
        raise _corrupt() from None


def _write(operation: Callable[[], _Result], confirm: Callable[[], _Result]) -> _Result:
    """写入可能已提交时只回查一次。无法证明成功则保留未知语义，禁止补写。"""
    try:
        return operation()
    except DuplicateKeyError:
        raise
    except (ConnectionFailure, WriteConcernError, InvalidBSON):
        pass
    except (PyMongoError, BSONError, OverflowError) as exc:
        if not isinstance(exc, PyMongoError) or not exc.timeout:
            raise _write_error() from None
    try:
        return confirm()
    except RepositoryError:
        raise _unknown() from None


class MongoConversationRepository:
    """仅操作 sessions 与 chat_turns。构造不发数据库命令。"""

    def __init__(self, client: MongoClient[_Row], database: str, *, user_id: str) -> None:
        try:
            if not database.strip() or not user_id.strip() or "\x00" in user_id:
                raise ValueError
            db = client.get_database(database)
            self._sessions = db.get_collection("sessions", read_preference=ReadPreference.PRIMARY)
            self._turns = db.get_collection("chat_turns", read_preference=ReadPreference.PRIMARY)
            for collection in (self._sessions, self._turns):
                if (
                    not collection.write_concern.acknowledged
                    or not collection.codec_options.tz_aware
                ):
                    raise ValueError
        except (InvalidName, PyMongoError, ValueError, TypeError, AttributeError):
            raise ConfigurationError("会话仓储配置不合法", code="INVALID_MONGO_CONFIG") from None
        self._user = user_id
        self._ready = False

    def ensure_indexes(self) -> None:
        self._ready = False
        user = [("user_id", ASCENDING)]
        scope = user + [("session_id", ASCENDING)]
        try:
            self._sessions.create_indexes(
                [
                    IndexModel(
                        user + [("creation_id", ASCENDING)],
                        name="uq_session_creation",
                        unique=True,
                        collation=_SIMPLE,
                    ),
                    IndexModel(
                        user + [("created_at", DESCENDING), ("_id", DESCENDING)],
                        name="ix_session_created",
                        collation=_SIMPLE,
                    ),
                ]
            )
            self._turns.create_indexes(
                [
                    IndexModel(
                        scope + [("request_id", ASCENDING)],
                        name="uq_turn_request",
                        unique=True,
                        collation=_SIMPLE,
                    ),
                    IndexModel(
                        scope + [("turn_no", ASCENDING)],
                        name="uq_turn_number",
                        unique=True,
                        collation=_SIMPLE,
                    ),
                    IndexModel(
                        scope,
                        name="uq_turn_processing",
                        unique=True,
                        partialFilterExpression={"status": "PROCESSING"},
                        collation=_SIMPLE,
                    ),
                    IndexModel(
                        scope + [("status", ASCENDING), ("turn_no", DESCENDING)],
                        name="ix_turn_history",
                        collation=_SIMPLE,
                    ),
                ]
            )
        except ConnectionFailure:
            raise RepositoryError("无法连接 MongoDB", code="MONGO_CONNECTION_ERROR") from None
        except PyMongoError:
            raise RepositoryError("会话索引初始化失败", code="MONGO_INDEX_ERROR") from None
        self._ready = True

    def _require_indexes(self) -> None:
        if not self._ready:
            self.ensure_indexes()

    def _find(
        self,
        collection: Collection[_Row],
        query: _Row,
        *,
        sort: list[tuple[str, int]] | None = None,
    ) -> _Row | None:
        return _read(
            lambda: collection.find_one(
                {**query, "user_id": self._user}, sort=sort, collation=_SIMPLE
            )
        )

    def _page(
        self, collection: Collection[_Row], query: _Row, sort: list[tuple[str, int]], limit: int
    ) -> list[_Row]:
        size = _limit(limit)

        def fetch() -> list[_Row]:
            with collection.find(
                {**query, "user_id": self._user}, sort=sort, limit=size, collation=_SIMPLE
            ) as cursor:
                return list(cursor)

        return _read(fetch)

    def _session(self, row: _Row) -> SessionRecord:
        try:
            record = SessionRecord.model_validate(row, by_alias=True, by_name=False)
        except (ValueError, OverflowError):
            raise _corrupt() from None
        if record.user_id != self._user or ("scope" in row and row["scope"] != "web"):
            raise _corrupt()
        return record

    def _turn(self, row: _Row, session_id: str | None = None) -> TurnRecord:
        try:
            turn = TURN_ADAPTER.validate_python(row, by_alias=True, by_name=False)
        except (ValueError, OverflowError):
            raise _corrupt() from None
        if "scope" in row and row["scope"] != "web":
            raise _corrupt()
        if turn.user_id != self._user or (session_id is not None and turn.session_id != session_id):
            raise _corrupt()
        return turn

    def create_session(self, record: SessionRecord) -> tuple[SessionRecord, bool]:
        record = _validated(SessionRecord, record)
        if record.user_id != self._user:
            raise _invalid()
        self._require_indexes()

        def insert() -> tuple[SessionRecord, bool]:
            self._sessions.insert_one(record.model_dump(by_alias=True))
            return record, True

        def confirm() -> tuple[SessionRecord, bool]:
            if self.get_session(record.session_id) != record:
                raise _unknown()
            return record, True

        try:
            return _write(insert, confirm)
        except DuplicateKeyError:
            row = self._find(self._sessions, {"creation_id": record.creation_id})
            if row is None:
                raise _write_error() from None
            winner = self._session(row)
            if winner.title != record.title or winner.scope != record.scope:
                raise ConversationError(
                    "创建键已用于不同标题", code="IDEMPOTENCY_CONFLICT"
                ) from None
            return winner, False

    def get_session(self, session_id: str) -> SessionRecord | None:
        row = self._find(self._sessions, {"_id": _uuid(session_id)})
        return self._session(row) if row is not None else None

    def list_sessions(
        self, *, before: SessionCursor | None, limit: int, web: bool = False
    ) -> list[SessionRecord]:
        query: _Row = {"scope": "web" if web else {"$exists": False}}
        if before is not None:
            cursor = _validated(SessionCursor, before)
            query["$or"] = [
                {"created_at": {"$lt": cursor.created_at}},
                {"created_at": cursor.created_at, "_id": {"$lt": cursor.session_id}},
            ]
        rows = self._page(self._sessions, query, [("created_at", -1), ("_id", -1)], limit)
        return [self._session(row) for row in rows]

    def get_request(self, session_id: str, request_id: str) -> TurnRecord | None:
        query = {"session_id": _uuid(session_id), "request_id": _uuid(request_id)}
        row = self._find(self._turns, query)
        return self._turn(row, session_id) if row is not None else None

    def _conflict(self, pending: ProcessingTurn) -> ConversationError | RepositoryError:
        # 不能依据驱动错误文本推断发生冲突的索引。
        same = self.get_request(pending.session_id, pending.request_id)
        if same is not None:
            if same.scope != pending.scope or same.query_sha256 != pending.query_sha256:
                return ConversationError("请求键已用于其他问题", code="IDEMPOTENCY_CONFLICT")
            if isinstance(same, ProcessingTurn):
                return ConversationError("请求正在处理", code="REQUEST_IN_PROGRESS")
            if isinstance(same, FailedTurn):
                return ConversationError("原请求已失败", code="REQUEST_FAILED")
            return ConversationError("请回放已完成的原请求", code="REQUEST_COMPLETED")
        scope = {"session_id": pending.session_id}
        if (
            self._find(self._turns, {**scope, "status": "PROCESSING"}) is not None
            or self._find(self._turns, {**scope, "turn_no": pending.turn_no}) is not None
        ):
            return ConversationError("会话已被其他请求占用", code="SESSION_BUSY")
        return _write_error()

    def claim_turn(self, claim: TurnClaim) -> ProcessingTurn:
        claim = _validated(TurnClaim, claim)
        if claim.user_id != self._user:
            raise _invalid()
        session = self.get_session(claim.session_id)
        if session is None or session.scope != claim.scope:
            raise ConversationError("会话不存在", code="SESSION_NOT_FOUND")
        self._require_indexes()
        last = self._find(self._turns, {"session_id": claim.session_id}, sort=[("turn_no", -1)])
        number = 1 if last is None else self._turn(last, claim.session_id).turn_no + 1
        try:
            pending = ProcessingTurn.model_validate(
                {**claim.model_dump(by_alias=True), "turn_no": number, "status": "PROCESSING"}
            )
        except ValueError:
            raise _invalid() from None

        def insert() -> ProcessingTurn:
            self._turns.insert_one(pending.model_dump(by_alias=True))
            return pending

        def confirm() -> ProcessingTurn:
            # 必须与本次生成的内部 turn_id 及全部占位字段一致，不能接管其他请求。
            if self.get_request(claim.session_id, claim.request_id) != pending:
                raise _unknown()
            return pending

        try:
            return _write(insert, confirm)
        except DuplicateKeyError:
            raise self._conflict(pending) from None

    def recent_completed(
        self, session_id: str, *, before_turn: int, limit: int
    ) -> list[CompletedTurn]:
        if before_turn is None:
            raise _invalid()
        history = self._history(session_id, before_turn, limit)
        if any(t.scope != "knowledge" for t in history):
            raise _corrupt()
        return history

    def page_completed(
        self, session_id: str, *, before_turn: int | None, limit: int
    ) -> list[CompletedTurn]:
        return self._history(session_id, before_turn, limit)[::-1]

    def _history(self, session_id: str, before: int | None, limit: int) -> list[CompletedTurn]:
        query: _Row = {"session_id": _uuid(session_id), "status": "COMPLETED"}
        if before is not None:
            if type(before) is not int or not 1 <= before <= 2**63 - 1:
                raise _invalid()
            query["turn_no"] = {"$lt": before}
        rows = self._page(self._turns, query, [("turn_no", -1)], limit)
        page: list[CompletedTurn] = []
        for row in rows:
            item = self._turn(row, session_id)
            if not isinstance(item, CompletedTurn):
                raise _corrupt()
            page.append(item)
        return page

    def _finish(self, record: _Finished) -> _Finished | None:
        if record.user_id != self._user:
            raise _invalid()
        data = record.model_dump(by_alias=True)
        try:
            if len(BSON.encode(data)) > MAX_TURN_BYTES:
                raise ConversationError("整轮问答超过存储限制", code="ANSWER_TOO_LARGE")
        except (BSONError, OverflowError, UnicodeError):
            raise _invalid() from None
        self._require_indexes()
        guard = {
            "scope": "web" if record.scope == "web" else {"$exists": False},
            "_id": record.turn_id,
            "user_id": self._user,
            "session_id": record.session_id,
            "request_id": record.request_id,
            "turn_no": record.turn_no,
            "query_sha256": record.query_sha256,
            "started_at": record.started_at,
            "status": "PROCESSING",
        }

        def replace() -> _Finished | None:
            result = self._turns.replace_one(guard, data, upsert=False, collation=_SIMPLE)
            return record if result.matched_count == 1 else None

        def confirm() -> _Finished | None:
            if self.get_request(record.session_id, record.request_id) != record:
                raise _unknown()
            return record

        try:
            return _write(replace, confirm)
        except DuplicateKeyError:
            raise _write_error() from None

    def complete_turn(self, record: CompletedTurn) -> CompletedTurn | None:
        return self._finish(_validated(CompletedTurn, record))

    def fail_turn(self, record: FailedTurn) -> FailedTurn | None:
        return self._finish(_validated(FailedTurn, record))

    def list_pending(self) -> Iterator[ProcessingTurn]:
        query: _Row = {"status": "PROCESSING"}
        while True:
            page = self._page(self._turns, query, [("_id", 1)], _PAGE_SIZE)
            for row in page:
                item = self._turn(row)
                if not isinstance(item, ProcessingTurn):
                    raise _corrupt()
                session = self.get_session(item.session_id)
                if session is None or item.scope != session.scope:
                    raise _corrupt()
                query["_id"] = {"$gt": item.turn_id}
                yield item
            if len(page) < _PAGE_SIZE:
                return

    def recover_interrupted(
        self, pending: ProcessingTurn, *, finished_at: datetime
    ) -> FailedTurn | None:
        pending = _validated(ProcessingTurn, pending)
        try:
            failed = FailedTurn.model_validate(
                {
                    **pending.model_dump(by_alias=True),
                    "status": TurnStatus.FAILED,
                    "error_code": "INTERRUPTED",
                    "finished_at": finished_at,
                }
            )
        except (ValueError, OverflowError):
            raise _invalid() from None
        return self.fail_turn(failed)
