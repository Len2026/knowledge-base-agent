"""业务进程的资源边界。由单 worker 的 lifespan 持有，导入时不连接服务。"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC
from typing import Any

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from knowledge_base_agent.bootstrap.knowledge_profile import (
    business_storage,
    index_scope,
    read_calibration,
)
from knowledge_base_agent.bootstrap.retrieval_agent import (
    _preflight,
    check_tracing,
    open_search_service,
    retrieval_agent,
)
from knowledge_base_agent.checkpoints.maintenance import startup_cleanup
from knowledge_base_agent.checkpoints.scope import Unavailable
from knowledge_base_agent.config.settings import Settings
from knowledge_base_agent.conversations.repository import MongoConversationRepository
from knowledge_base_agent.conversations.service import ChatService, _protected
from knowledge_base_agent.core.exceptions import (
    AppError,
    ConfigurationError,
    ConversationError,
    RepositoryError,
    RetrievalError,
)
from knowledge_base_agent.documents.repository import create_mongo_client
from knowledge_base_agent.documents.storage import LocalStorage
from knowledge_base_agent.integrations.web_search.tavily import TavilySearch
from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
from knowledge_base_agent.retrieval.search_service import SearchService

_Client = MongoClient[dict[str, Any]]
_Check = Callable[[], Awaitable[None]]

# 只有已知的问答依赖问题允许以仅会话模式启动。未知错误必须回滚并向上抛出。
_UNAVAILABLE = {
    "CHECKPOINT_UNAVAILABLE",
    "AGENT_TRACING_ENABLED",
    "INVALID_LLM_CONFIG",
    "UNCALIBRATED",
    "CALIBRATION_MISMATCH",
    "CALIBRATION_RELEASE_INVALID",
    "INDEX_NOT_READY",
    "INDEX_ACTIVE_CHANGED",
    "INDEX_SCOPE_MISMATCH",
    "INDEX_RECIPE_CHANGED",
    "INDEX_CATALOG_INVALID",
    "STORAGE_PATH_ERROR",
    "TOKENIZER_INVALID",
    "MODEL_MISSING",
    "MODEL_FILES_INVALID",
    "MODEL_PATH_INVALID",
    "MODEL_NOT_CONFIGURED",
    "MODEL_ID_MISMATCH",
    "MODEL_TOKEN_MISMATCH",
    "MODEL_WEIGHT_MISSING",
    "MODEL_WEIGHT_UNVERIFIED",
    "MODEL_DEVICE_MISMATCH",
    "MODEL_LOAD_FAILED",
    "MODEL_OOM",
    "CUDA_UNAVAILABLE",
    "DEVICE_CHECK_FAILED",
    "MILVUS_URI_INVALID",
    "MILVUS_CONNECTION_ERROR",
}


@dataclass(frozen=True, slots=True)
class Readiness:
    sessions_ready: bool
    chat_ready: bool
    code: str | None


def _ping(client: _Client) -> None:
    try:
        if client.admin.command("ping").get("ok") != 1:
            raise RepositoryError("会话数据库不可用", code="MONGO_CONNECTION_ERROR")
    except PyMongoError:
        raise RepositoryError("会话数据库不可用", code="MONGO_CONNECTION_ERROR") from None


def _sessions(
    stack: ExitStack, cfg: Settings
) -> tuple[LocalStorage, _Client, MongoConversationRepository]:
    storage = business_storage(cfg)
    client = create_mongo_client(cfg.mongo)
    stack.callback(client.close)
    _ping(client)
    if client.codec_options.tzinfo != UTC or not client.codec_options.tz_aware:
        raise ConfigurationError("会话数据库必须使用 UTC", code="INVALID_MONGO_CONFIG")
    repo = MongoConversationRepository(client, cfg.mongo.database, user_id=cfg.app.default_user_id)
    repo.ensure_indexes()
    return storage, client, repo


def _search(
    stack: ExitStack, cfg: Settings, storage: LocalStorage, client: _Client
) -> SearchService:
    if cfg.retrieval.min_score is None:
        raise RetrievalError("尚未校准", code="UNCALIBRATED")
    catalog = IndexCatalog(storage, index_scope(cfg, storage))
    pointer = catalog.active()
    if pointer is None:
        raise RetrievalError("尚未发布索引", code="INDEX_NOT_READY")
    report = read_calibration(catalog, pointer=pointer)
    from pymilvus.exceptions import MilvusException

    try:
        return stack.enter_context(
            open_search_service(
                cfg,
                catalog,
                database="default",
                calibration=report,
                mongo_client=client,
                pointer=pointer,
            )
        )
    except MilvusException:
        raise RetrievalError("向量库连接失败", code="MILVUS_CONNECTION_ERROR") from None


def _verify(cfg: Settings, service: SearchService) -> None:
    # 正式装配的检索服务在 _pin 内核验完整代次及其校准档。
    _preflight(cfg, service)


class ChatRuntime:
    """每个请求在 operation 范围内借用同一服务。关闭先拒绝新借用，再排空已有请求。"""

    def __init__(
        self,
        chat: ChatService,
        client: _Client,
        check: _Check | None,
        reason: str | None,
        *,
        require_search: bool = True,
    ) -> None:
        self._chat = chat
        self._client = client
        self._check = check
        self._reason = reason
        self.require_search = require_search
        self._stopping = False
        self._count = 0
        self._idle = asyncio.Event()
        self._idle.set()

    @asynccontextmanager
    async def operation(self) -> AsyncIterator[ChatService]:
        if self._stopping:
            raise ConversationError("服务正在关闭", code="CHAT_NOT_READY")
        self._count += 1
        self._idle.clear()
        try:
            yield self._chat
        finally:
            self._count -= 1
            if self._count == 0:
                self._idle.set()

    async def ready(self, *, web: bool = False) -> Readiness:
        if self._stopping:
            return Readiness(False, False, "CHAT_NOT_READY")
        async with self.operation():
            try:
                await _protected(asyncio.to_thread(_ping, self._client))
            except RepositoryError:
                return Readiness(False, False, "MONGO_CONNECTION_ERROR")
            if self._check is None:
                return Readiness(True, False, self._reason)
            try:
                await self._check()
            except AppError as exc:
                if exc.code not in _UNAVAILABLE:
                    raise
                return Readiness(True, False, exc.code)
            if web and not self._chat.web_enabled:
                return Readiness(True, False, "WEB_SEARCH_NOT_READY")
            return Readiness(True, True, None)


async def _start(
    stack: AsyncExitStack,
    cfg: Settings,
    allowed: bool,
    checkpoint_sqlite: bool = False,
    allow_web_search: bool = False,
) -> ChatRuntime:
    mongo = ExitStack()
    stack.push_async_callback(asyncio.to_thread, mongo.close)
    storage, client, repo = await asyncio.to_thread(_sessions, mongo, cfg)
    user = cfg.app.default_user_id

    def local(reason: str) -> ChatRuntime:
        return ChatRuntime(ChatService(repo, user_id=user), client, None, reason)

    if allowed is not True:
        return local("REMOTE_CONTEXT_DENIED")

    async with AsyncExitStack() as chat:
        resources = ExitStack()
        chat.push_async_callback(asyncio.to_thread, resources.close)
        try:
            check_tracing()
            service = await asyncio.to_thread(_search, resources, cfg, storage, client)
            options: dict[str, Any] = (
                {"checkpoint_sqlite": True} if checkpoint_sqlite is True else {}
            )
            web = None
            if allow_web_search is True:
                try:
                    web = TavilySearch(
                        cfg.tavily, allow_remote_context=allowed, allow_web_search=True
                    )
                except Exception:
                    # 可选搜索商初始化失败只关闭网页功能，不泄漏异常详情。
                    web = None
                else:
                    chat.push_async_callback(web.aclose)
            manager = (
                retrieval_agent(cfg, service, allow_remote_context=True, web_port=web, **options)
                if web is not None
                else retrieval_agent(cfg, service, allow_remote_context=True, **options)
            )
            agent = await chat.enter_async_context(manager)
            checkpoint = agent.checkpoint if checkpoint_sqlite is True else None
            if checkpoint_sqlite is True and checkpoint is None:
                raise Unavailable()
            if checkpoint is not None:
                await startup_cleanup(checkpoint.db, repo)
        except AppError as exc:
            if exc.code not in _UNAVAILABLE:
                raise
            return local(exc.code)

        changed = False

        async def check() -> None:
            nonlocal changed
            # 一旦观察到切版，本实例不再恢复外发，回滚也必须重新装配。
            check_tracing()
            if not changed:
                try:
                    await _protected(asyncio.to_thread(_verify, cfg, service))
                except RetrievalError as exc:
                    if exc.code != "INDEX_ACTIVE_CHANGED":
                        raise
                    changed = True
            if changed:
                raise RetrievalError("活动版本已变化，请重启服务", code="INDEX_ACTIVE_CHANGED")
            if checkpoint is not None:
                await checkpoint.db.probe()

        async def preflight() -> None:
            try:
                await check()
            except Unavailable:
                raise ConversationError("问答服务未就绪", code="CHAT_NOT_READY") from None

        bound = ChatService(
            repo,
            user_id=user,
            agent=agent,
            preflight=preflight,
            web_enabled=web is not None and agent.web_enabled,
        )
        stack.push_async_callback(chat.pop_all().aclose)
        return ChatRuntime(bound, client, check, None, require_search=agent.require_search)


@asynccontextmanager
async def open_chat_runtime(
    settings: Settings,
    *,
    allow_remote_context: bool = False,
    checkpoint_sqlite: bool = False,
    allow_web_search: bool = False,
) -> AsyncIterator[ChatRuntime]:
    """在启动或关闭期间收到取消时，仍等待同步资源登记或释放完毕。"""
    stack = AsyncExitStack()
    try:
        options = {"checkpoint_sqlite": True} if checkpoint_sqlite is True else {}
        if allow_web_search is True:
            options["allow_web_search"] = True
        runtime = await _protected(_start(stack, settings, allow_remote_context, **options))
        stack.push_async_callback(runtime._idle.wait)
        try:
            yield runtime
        finally:
            runtime._stopping = True
    finally:
        await _protected(stack.aclose())
