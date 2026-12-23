"""本机应用工厂。构造不读 .env、不打开数据库或模型。"""

import asyncio
import re
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from knowledge_base_agent.api.errors import error_response
from knowledge_base_agent.api.routes import router
from knowledge_base_agent.bootstrap.chat_runtime import ChatRuntime, open_chat_runtime
from knowledge_base_agent.config.settings import Settings, load_settings
from knowledge_base_agent.core.exceptions import AppError

RuntimeFactory = Callable[[], AbstractAsyncContextManager[ChatRuntime]]
_HOST = re.compile(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::([0-9]{1,5}))?", re.ASCII | re.I)


def _local(headers: Headers) -> bool:
    hosts = headers.getlist("host")
    if len(hosts) != 1 or (match := _HOST.fullmatch(hosts[0])) is None:
        return False
    return match[1] is None or 1 <= int(match[1]) <= 65535


class _HttpBoundary:
    """保留原生 ASGI 取消传播。响应前截获未知错误，避免框架向服务器重抛原始异常。"""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def no_store(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                MutableHeaders(scope=message)["Cache-Control"] = "no-store"
            await send(message)

        try:
            if not _local(Headers(scope=scope)):
                raise HTTPException(400)
            await self.app(scope, receive, no_store)
        except Exception as exc:
            if started:
                raise
            response = await error_response(Request(scope), exc)
            await response(scope, receive, no_store)


def create_app(
    settings: Settings | None = None,
    *,
    allow_remote_context: bool = False,
    runtime_factory: RuntimeFactory | None = None,
) -> FastAPI:
    """生产入口传入冻结配置和启动许可。离线测试可显式注入整套资源工厂。"""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resources: AbstractAsyncContextManager[ChatRuntime]
        if runtime_factory is None:
            cfg = settings if settings is not None else await asyncio.to_thread(load_settings)
            resources = open_chat_runtime(cfg, allow_remote_context=allow_remote_context)
        else:
            resources = runtime_factory()
        async with resources as runtime:
            app.state.runtime = runtime
            try:
                yield
            finally:
                del app.state.runtime

    app = FastAPI(
        title="Knowledge Agent",
        lifespan=lifespan,
        openapi_url=None,
        docs_url=None,
        redoc_url=None,
        redirect_slashes=False,
    )
    app.add_middleware(_HttpBoundary)
    for error_type in (RequestValidationError, HTTPException, AppError):
        app.add_exception_handler(error_type, error_response)
    app.include_router(router)
    return app
