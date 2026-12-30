"""九个 HTTP 入口。只借用本次应用生命周期内的服务，业务决策留给 ChatService。"""

import json
import re
from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.routing import APIRoute
from pydantic import BeforeValidator

from knowledge_base_agent.api.schemas import (
    ChatOut,
    CreateSessionIn,
    LiveOut,
    MessageOut,
    MessagePage,
    ReadyOut,
    RequestOut,
    SessionOut,
    SessionPage,
    WebChatIn,
    decode_cursor,
    encode_cursor,
)
from knowledge_base_agent.api.stream_response import StreamResponse
from knowledge_base_agent.bootstrap.chat_runtime import _UNAVAILABLE, ChatRuntime
from knowledge_base_agent.conversations.models import SessionCursor
from knowledge_base_agent.conversations.service import ChatService
from knowledge_base_agent.core.exceptions import ConversationError
from knowledge_base_agent.documents.models import UUID4String

_SESSIONS = "/api/v1/sessions"
_ONE = _SESSIONS + "/{session_id}"
_MESSAGES = _ONE + "/messages"


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    item = dict(pairs)
    if len(pairs) != len(item):
        raise ValueError("重复字段")
    return item


class _JsonRequest(Request):
    async def json(self) -> Any:
        # 同一请求中不允许出现两份授权或两个请求 ID，避免解析器取值不一致。
        try:
            return json.loads((await self.body()).decode("utf-8"), object_pairs_hook=_object)
        except (ValueError, RecursionError):
            raise HTTPException(422) from None


class _Route(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handle = super().get_route_handler()
        allowed = {field.alias for field in self.dependant.query_params}
        if self.path != "/health/live":
            allowed.add("scope")

        async def checked(request: Request) -> Response:
            query = request.query_params
            if len(query.multi_items()) != len(query) or not allowed.issuperset(query):
                raise HTTPException(422)
            if "scope" in query and not _web(request):
                raise HTTPException(422)
            if request.method == "POST":
                media = request.headers.getlist("content-type")
                if len(media) != 1 or not re.fullmatch(
                    r'application/json(?:\s*;\s*charset\s*=\s*(?:utf-8|"utf-8"))?',
                    media[0].strip(),
                    re.IGNORECASE,
                ):
                    raise HTTPException(415)
                request = _JsonRequest(request.scope, request.receive)
            elif await request.body():
                raise HTTPException(422)
            return await handle(request)

        return checked


_READY_CODES = _UNAVAILABLE | {
    "WEB_SEARCH_NOT_READY",
    "MONGO_CONNECTION_ERROR",
    "CHAT_NOT_READY",
    "REMOTE_CONTEXT_DENIED",
}
router = APIRouter(route_class=_Route)


def _decimal(value: object) -> int:
    if type(value) is int:
        return value
    if not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]{0,18}", value):
        raise ValueError("必须是正整数")
    return int(value)


def _runtime(request: Request) -> ChatRuntime:
    runtime: ChatRuntime | None = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise ConversationError("服务尚未启动", code="CHAT_NOT_READY")
    return runtime


def _web(request: Request) -> bool:
    return request.query_params.get("scope") == "web"


def _permission(request: Request, body: WebChatIn) -> bool:
    if not _web(request) and "allow_web_search" in body.model_fields_set:
        raise HTTPException(422)
    return body.allow_web_search


async def _service(request: Request) -> AsyncIterator[ChatService]:
    async with _runtime(request).operation() as service:
        yield service.web_view() if _web(request) else service


_Service = Annotated[ChatService, Depends(_service, scope="function")]


@router.get("/health/live")
async def live() -> LiveOut:
    return LiveOut()


@router.get("/health/ready", responses={503: {"model": ReadyOut}})
async def ready(request: Request, response: Response) -> ReadyOut:
    state = (
        await _runtime(request).ready(web=True)
        if _web(request)
        else await _runtime(request).ready()
    )
    code = None
    if not (state.sessions_ready and state.chat_ready):
        response.status_code = 503
        code = state.code if state.code in _READY_CODES else "CHAT_NOT_READY"
    return ReadyOut(sessions_ready=state.sessions_ready, chat_ready=state.chat_ready, code=code)


@router.post(_SESSIONS, status_code=201, responses={200: {"model": SessionOut}})
async def create_session(body: CreateSessionIn, response: Response, chat: _Service) -> SessionOut:
    record, created = await chat.create_session(body.creation_id, title=body.title)
    if not created:
        response.status_code = 200
        response.headers["Idempotent-Replayed"] = "true"
    return SessionOut.from_record(record)


@router.get(_SESSIONS)
async def sessions(
    chat: _Service,
    limit: Annotated[int, BeforeValidator(_decimal), Query(ge=1, le=100)] = 20,
    cursor: Annotated[str | None, Query(max_length=192)] = None,
) -> SessionPage:
    before = decode_cursor(cursor) if cursor is not None else None
    rows = await chat.list_sessions(before=before, limit=limit)
    token = None
    if len(rows) == limit:
        last = rows[-1]
        key = SessionCursor(created_at=last.created_at, session_id=last.session_id)
        # 满页不等于还有下一页。探查一条，避免越过服务层 100 条的上限。
        if await chat.list_sessions(before=key, limit=1):
            token = encode_cursor(key)
    return SessionPage(items=[SessionOut.from_record(row) for row in rows], next_cursor=token)


@router.get(_ONE)
async def session(session_id: UUID4String, chat: _Service) -> SessionOut:
    return SessionOut.from_record(await chat.get_session(session_id))


@router.get(_MESSAGES)
async def messages(
    session_id: UUID4String,
    chat: _Service,
    limit_turns: Annotated[int, BeforeValidator(_decimal), Query(ge=1, le=50)] = 20,
    before_turn: Annotated[int | None, BeforeValidator(_decimal), Query(ge=1, le=2**63 - 1)] = None,
) -> MessagePage:
    rows = await chat.page_completed(session_id, before_turn=before_turn, limit=limit_turns)
    # 仓储已按页内升序返回，上一页从最早的完整轮次向前取。
    earlier = None
    if len(rows) == limit_turns and rows[0].turn_no > 1:
        if await chat.page_completed(session_id, before_turn=rows[0].turn_no, limit=1):
            earlier = rows[0].turn_no
    items = [
        MessageOut.from_message(turn, message)
        for turn in rows
        for message in (turn.user_message, turn.assistant_message)
    ]
    return MessagePage(items=items, next_before_turn=earlier)


@router.post(_MESSAGES)
async def ask(
    session_id: UUID4String, body: WebChatIn, request: Request, response: Response, chat: _Service
) -> ChatOut:
    request.state.request_id = body.request_id
    result = await chat.ask(
        session_id,
        request_id=body.request_id,
        query=body.query,
        allow_remote_context=body.allow_remote_context,
        allow_web_search=_permission(request, body),
    )
    if result.replayed:
        response.headers["Idempotent-Replayed"] = "true"
    return ChatOut.from_turn(result.turn)


@router.post(
    _MESSAGES + "/stream",
    response_class=StreamResponse,
    status_code=200,
    responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
)
async def stream_messages(
    session_id: UUID4String, body: WebChatIn, request: Request
) -> StreamResponse:
    # 路由返回时函数作用域依赖已释放。由响应在 ASGI 调用期间借用同一个运行时。
    request.state.request_id = body.request_id
    runtime = _runtime(request)
    _permission(request, body)
    return StreamResponse(
        runtime, session_id, body, require_search=runtime.require_search, web=_web(request)
    )


@router.get(_ONE + "/requests/{request_id}")
async def request_status(
    session_id: UUID4String, request_id: UUID4String, request: Request, chat: _Service
) -> RequestOut:
    request.state.request_id = request_id
    return RequestOut.from_turn(await chat.get_request(session_id, request_id))
