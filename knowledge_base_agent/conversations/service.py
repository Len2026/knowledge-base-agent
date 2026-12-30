"""固定用户的对话服务。两种交付方式在同一事件循环中共享一个实例。"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from contextlib import asynccontextmanager
from copy import copy
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, TypeVar
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError

from knowledge_base_agent.agent.progress import observe_search
from knowledge_base_agent.agent.protocol import AgentContext, AgentProtocol, AgentResult
from knowledge_base_agent.bootstrap.retrieval_agent import require_consent
from knowledge_base_agent.conversations.history import load_history
from knowledge_base_agent.conversations.models import (
    CHAT_TIMEOUT_SECONDS,
    DEFAULT_TITLE,
    MAX_IN_FLIGHT,
    MAX_QUERY_CHARS,
    CompletedTurn,
    FailedTurn,
    FailureCode,
    ProcessingTurn,
    SessionCursor,
    SessionRecord,
    TurnClaim,
    TurnRecord,
    query_digest,
)
from knowledge_base_agent.conversations.progress import TurnExecution, TurnHandshake
from knowledge_base_agent.conversations.protocol import ConversationRepository
from knowledge_base_agent.core.exceptions import (
    AppError,
    ConfigurationError,
    ConversationError,
    RepositoryError,
)
from knowledge_base_agent.documents.models import UUID4String
from knowledge_base_agent.integrations.web_search.port import WebGrant

_T = TypeVar("_T")
_UUID: TypeAdapter[str] = TypeAdapter(UUID4String)
_CODE: TypeAdapter[FailureCode] = TypeAdapter(FailureCode)


@dataclass(frozen=True, slots=True)
class ChatResult:
    """首次提交与回放共用同一份不可变业务快照。"""

    turn: CompletedTurn
    replayed: bool


class RequestFailed(ConversationError):
    """同键重发已失败请求。只有新请求 ID 才能重新执行。"""

    def __init__(self, cause_code: FailureCode) -> None:
        super().__init__("原请求已失败", code="REQUEST_FAILED")
        self.cause_code = cause_code


def _invalid() -> ConversationError:
    return ConversationError("会话请求参数不合法", code="VALIDATION_ERROR")


def _unknown() -> RepositoryError:
    return RepositoryError("无法确认轮次终态，请查询原请求", code="MONGO_STATE_UNKNOWN")


def _uuid(value: str) -> str:
    try:
        return _UUID.validate_python(value)
    except ValidationError:
        raise _invalid() from None


def _failure_code(error: Exception) -> FailureCode:
    if isinstance(error, TimeoutError):
        return "CHAT_TIMEOUT"
    if isinstance(error, AppError):
        try:
            return _CODE.validate_python(error.code)
        except ValidationError:
            pass
    return "INTERNAL_ERROR"


async def _protected(operation: Coroutine[Any, Any, _T]) -> _T:
    """取消不能停止 PyMongo 线程。等操作真正结束，再把取消传回调用方。"""
    task = asyncio.create_task(operation)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled():
            task.exception()
        raise


def _completed(pending: ProcessingTurn, query: str, result: AgentResult) -> CompletedTurn:
    if not isinstance(result, AgentResult) or (
        result.session_id != pending.session_id or result.request_id != pending.request_id
    ):
        raise ConversationError("Agent 返回了其他请求的结果", code="INVALID_AGENT_STATE")
    end = max(pending.started_at, datetime.now(UTC))
    seq = pending.turn_no * 2
    try:
        return CompletedTurn.model_validate(
            {
                **pending.model_dump(by_alias=True),
                "status": "COMPLETED",
                "finished_at": end,
                "user_message": {
                    "message_id": str(uuid4()),
                    "seq": seq - 1,
                    "role": "user",
                    "created_at": pending.started_at,
                    "content": query,
                    "sources": [],
                },
                "assistant_message": {
                    "message_id": str(uuid4()),
                    "seq": seq,
                    "role": "assistant",
                    "created_at": end,
                    "content": result.answer,
                    "sources": result.sources,
                },
            }
        )
    except ValidationError:
        raise ConversationError(
            "回答或来源格式不合法", code="AGENT_INVALID_FINAL_RESPONSE"
        ) from None


class ChatService:
    """预检由装配层注入。没有可用 Agent 时仍可创建会话、查询和回放。"""

    def __init__(
        self,
        repository: ConversationRepository,
        *,
        user_id: str,
        agent: AgentProtocol | None = None,
        web_enabled: bool = False,
        preflight: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        if not user_id.strip() or "\x00" in user_id:
            raise ConfigurationError("固定用户不合法", code="INVALID_USER_ID")
        self._repo = repository
        self._user = user_id
        self._agent = agent
        self.web_enabled = web_enabled is True
        self._scope: Literal["knowledge", "web"] = "knowledge"
        self._preflight = preflight
        self._active: dict[str, tuple[str, str]] = {}

    def web_view(self) -> "ChatService":
        """同一服务的网页入口。共享仓储、模型与全局在途表，不修改正在执行的请求。"""
        view = copy(self)
        view._scope = "web"
        return view

    async def create_session(
        self, creation_id: str, *, title: str = DEFAULT_TITLE
    ) -> tuple[SessionRecord, bool]:
        if not isinstance(title, str):
            raise _invalid()
        try:
            record = SessionRecord.model_validate(
                {
                    "_id": str(uuid4()),
                    "user_id": self._user,
                    "scope": self._scope,
                    "creation_id": creation_id,
                    "title": title.strip(),
                    "created_at": datetime.now(UTC),
                }
            )
        except ValidationError:
            raise _invalid() from None
        return await _protected(asyncio.to_thread(self._repo.create_session, record))

    async def get_session(self, session_id: str) -> SessionRecord:
        record = await asyncio.to_thread(self._repo.get_session, _uuid(session_id))
        if (
            record is None
            or record.scope != self._scope
            or record.user_id != self._user
            or record.session_id != session_id
        ):
            raise ConversationError("会话不存在", code="SESSION_NOT_FOUND")
        return record

    async def list_sessions(
        self, *, before: SessionCursor | None = None, limit: int = 20
    ) -> list[SessionRecord]:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise _invalid()
        page = await asyncio.to_thread(
            self._repo.list_sessions, before=before, limit=limit, web=self._scope == "web"
        )
        if any(s.user_id != self._user or s.scope != self._scope for s in page):
            raise RepositoryError("会话范围不合法", code="MONGO_READ_ERROR")
        return page

    async def page_completed(
        self, session_id: str, *, before_turn: int | None = None, limit: int = 20
    ) -> list[CompletedTurn]:
        if type(limit) is not int or not 1 <= limit <= 50:
            raise _invalid()
        if before_turn is not None and (
            type(before_turn) is not int or not 1 <= before_turn < 2**63
        ):
            raise _invalid()
        await self.get_session(session_id)
        rows = await asyncio.to_thread(
            self._repo.page_completed, session_id, before_turn=before_turn, limit=limit
        )
        if any(
            t.scope != self._scope or t.session_id != session_id or t.user_id != self._user
            for t in rows
        ):
            raise RepositoryError("轮次范围异常", code="MONGO_READ_ERROR")
        return rows

    async def get_request(self, session_id: str, request_id: str) -> TurnRecord:
        _uuid(request_id)
        await self.get_session(session_id)
        record = await asyncio.to_thread(self._repo.get_request, session_id, request_id)
        if record is None:
            raise ConversationError("请求不存在", code="REQUEST_NOT_FOUND")
        if (
            record.scope != self._scope
            or record.session_id != session_id
            or record.request_id != request_id
            or record.user_id != self._user
        ):
            raise RepositoryError("请求范围异常", code="MONGO_READ_ERROR")
        return record

    async def _replay(self, sid: str, rid: str, digest: str) -> ChatResult | None:
        row = await asyncio.to_thread(self._repo.get_request, sid, rid)
        if row is None:
            return None
        if (
            row.scope != self._scope
            or row.user_id != self._user
            or row.session_id != sid
            or row.request_id != rid
        ):
            raise RepositoryError("请求范围不合法", code="MONGO_READ_ERROR")
        if row.query_sha256 != digest:
            raise ConversationError("请求键已用于其他问题", code="IDEMPOTENCY_CONFLICT")
        if isinstance(row, FailedTurn):
            raise RequestFailed(row.error_code)
        if isinstance(row, ProcessingTurn):
            raise ConversationError("请求正在处理", code="REQUEST_IN_PROGRESS")
        return ChatResult(row, replayed=True)

    @asynccontextmanager
    async def open_turn(
        self,
        session_id: str,
        *,
        request_id: str,
        query: str,
        allow_remote_context: bool = False,
        allow_web_search: bool = False,
    ) -> AsyncIterator[TurnExecution]:
        """先等新轮占位或既有回放。发送方写完 start 后确认，退出时不遗留执行任务。"""
        handshake = TurnHandshake()
        task = asyncio.create_task(
            self.ask(
                session_id,
                request_id=request_id,
                query=query,
                allow_remote_context=allow_remote_context,
                allow_web_search=allow_web_search,
                _handshake=handshake,
            )
        )

        # 回放、确认超时、历史读取失败等路径不会进入 Agent，也要唤醒进度读取者。
        task.add_done_callback(lambda _: handshake.progress.close())

        async def drain() -> None:
            # 取走子任务的取消或异常，不能覆盖发送方原有的断开异常。
            await asyncio.gather(task, return_exceptions=True)

        try:
            admission = await handshake.wait(task)
            yield TurnExecution(admission, handshake, task)
        finally:
            if not task.done():
                task.cancel()
                await _protected(drain())
            elif not task.cancelled():
                task.exception()

    async def ask(
        self,
        session_id: str,
        *,
        request_id: str,
        query: str,
        allow_remote_context: bool = False,
        allow_web_search: bool = False,
        _handshake: TurnHandshake | None = None,
    ) -> ChatResult:
        """同一用户会话内按 request_id 幂等，重放不占用模型容量。"""
        sid, rid = _uuid(session_id), _uuid(request_id)
        if not isinstance(query, str) or type(allow_remote_context) is not bool:
            raise _invalid()
        query = query.strip()
        if not query or "\x00" in query or len(query) > MAX_QUERY_CHARS:
            raise _invalid()
        require_consent(allow_remote_context)
        if type(allow_web_search) is not bool or (self._scope != "web" and allow_web_search):
            raise _invalid()
        grant = None
        if self._scope == "web":
            grant = WebGrant.issue(
                user_id=self._user,
                session_id=sid,
                request_id=rid,
                query=query,
                allow_remote_context=allow_remote_context,
                allow_web_search=allow_web_search,
            )
        try:
            digest = query_digest(query)
        except UnicodeError:
            raise _invalid() from None
        await self.get_session(sid)
        existing = await self._replay(sid, rid, digest)
        if existing is not None:
            return existing

        if self._scope == "web" and not self.web_enabled:
            raise ConversationError("网页服务未启用", code="WEB_SEARCH_NOT_READY")

        # 单事件循环中检查和占用之间没有 await。跨进程竞争仍由 Mongo 唯一索引裁决。
        active = self._active.get(sid)
        if active is not None or len(self._active) >= MAX_IN_FLIGHT:
            existing = await self._replay(sid, rid, digest)
            if existing is not None:
                return existing
            if active is None:
                raise ConversationError("问答容量已满", code="CHAT_BUSY")
            if active[0] != rid:
                raise ConversationError("会话正在处理其他请求", code="SESSION_BUSY")
            if active[1] != digest:
                raise ConversationError("请求键已用于其他问题", code="IDEMPOTENCY_CONFLICT")
            raise ConversationError("请求正在处理", code="REQUEST_IN_PROGRESS")

        self._active[sid] = (rid, digest)
        try:
            return await self._execute(sid, rid, digest, query, _handshake, grant)
        finally:
            del self._active[sid]

    async def _execute(
        self,
        sid: str,
        rid: str,
        digest: str,
        query: str,
        handshake: TurnHandshake | None,
        grant: WebGrant | None,
    ) -> ChatResult:
        agent = self._agent
        if agent is None or self._preflight is None:
            raise ConversationError("问答服务未就绪", code="CHAT_NOT_READY")
        pending: ProcessingTurn | None = None

        async def acquire() -> None:
            # 即使等待占位时请求取消，也要取回已写入的身份，用于有条件地结束本轮。
            nonlocal pending
            claim = TurnClaim.model_validate(
                {
                    "_id": str(uuid4()),
                    "user_id": self._user,
                    "session_id": sid,
                    "request_id": rid,
                    "scope": self._scope,
                    "query_sha256": digest,
                    "started_at": datetime.now(UTC),
                }
            )
            pending = await asyncio.to_thread(self._repo.claim_turn, claim)

        try:
            async with asyncio.timeout(CHAT_TIMEOUT_SECONDS) as budget:
                await self._preflight()
                try:
                    await _protected(acquire())
                except ConversationError as exc:
                    if exc.code in {
                        "REQUEST_COMPLETED",
                        "REQUEST_FAILED",
                        "REQUEST_IN_PROGRESS",
                        "SESSION_BUSY",
                        "IDEMPOTENCY_CONFLICT",
                    }:
                        existing = await self._replay(sid, rid, digest)
                        if existing is not None:
                            return existing
                        if exc.code == "REQUEST_COMPLETED":
                            raise _unknown() from None
                    raise
                if pending is None or pending.scope != self._scope:
                    raise _unknown()
                if handshake is not None:
                    # 只在确定获得本轮执行权后通知。确认等待共用原有问答超时预算。
                    await handshake.claimed(sid, rid, pending.turn_no)
                history = (
                    ()
                    if grant
                    else await _protected(asyncio.to_thread(load_history, self._repo, pending))
                )
                context = AgentContext(
                    session_id=sid,
                    request_id=rid,
                    user_id=self._user,
                    query=query,
                    history=history,
                    scope=self._scope,
                    web_grant=grant,
                    web_deadline=budget.when() if grant else None,
                )
                with observe_search(handshake.progress if handshake is not None else None):
                    result = await agent.run(context)
                if budget.expired():
                    raise TimeoutError
                completed = _completed(pending, query, result)
        except asyncio.CancelledError:
            if pending is not None:
                try:
                    await _protected(asyncio.to_thread(self._fail, pending, "INTERRUPTED"))
                except RepositoryError:
                    # 不掩盖取消。数据库不可用时保留原键，停服后可显式恢复。
                    pass
            raise
        except Exception as exc:
            if pending is None:
                if isinstance(exc, AppError):
                    raise
                code = _failure_code(exc)
                raise ConversationError("问答预检失败", code=code) from None
            code = _failure_code(exc)
            await _protected(asyncio.to_thread(self._fail, pending, code))
            raise ConversationError("本轮问答执行失败", code=code) from None

        # 成功写入已开始后，取消或确认丢失均不得走上方的失败分支。
        await _protected(asyncio.to_thread(self._commit, pending, completed))
        return ChatResult(completed, replayed=False)

    def _confirm(self, expected: CompletedTurn | FailedTurn) -> None:
        try:
            found = self._repo.get_request(expected.session_id, expected.request_id)
        except Exception:
            raise _unknown() from None
        if found != expected:
            raise _unknown()

    def _fail(self, pending: ProcessingTurn, code: FailureCode) -> None:
        failed = FailedTurn.model_validate(
            {
                **pending.model_dump(by_alias=True),
                "status": "FAILED",
                "error_code": code,
                "finished_at": max(datetime.now(UTC), pending.started_at),
            }
        )
        try:
            written = self._repo.fail_turn(failed)
        except Exception:
            written = None
        if written != failed:
            self._confirm(failed)

    def _commit(self, pending: ProcessingTurn, result: CompletedTurn) -> None:
        try:
            written = self._repo.complete_turn(result)
        except AppError as exc:
            # 6.2 仅在确定写入未成功时返回这些错误。未知写不得补写失败。
            if exc.code in {"ANSWER_TOO_LARGE", "MONGO_WRITE_ERROR"}:
                self._fail(pending, _failure_code(exc))
                raise ConversationError("本轮问答未能提交", code=exc.code) from None
            written = None
        except Exception:
            written = None
        if written != result:
            self._confirm(result)
