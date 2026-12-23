"""业务装配。进程入口持有底层服务，Agent 持有独立的有界检索线程。"""

import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager
from copy import copy
from typing import Any

from langchain_core.tracers.context import _tracing_v2_is_enabled
from pymongo import MongoClient

from knowledge_base_agent.agent.citations import RetrievalPolicy
from knowledge_base_agent.agent.knowledge_agent import KnowledgeAgent
from knowledge_base_agent.config.settings import PROJECT_ROOT, Settings
from knowledge_base_agent.core.exceptions import AgentError, RetrievalError
from knowledge_base_agent.documents.repository import MongoDocumentRepository, create_mongo_client
from knowledge_base_agent.integrations.bge import BGEEmbedder, BGEReranker, BGERuntime
from knowledge_base_agent.integrations.milvus.store import MilvusIndexStore, connect
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.llm.factory import create_chat_model
from knowledge_base_agent.retrieval.chunking import DocumentChunker
from knowledge_base_agent.retrieval.config import EMBEDDER, RERANKER
from knowledge_base_agent.retrieval.document_source import LocalDocumentSource
from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
from knowledge_base_agent.retrieval.index_service import current_recipe
from knowledge_base_agent.retrieval.models import SearchCalibration
from knowledge_base_agent.retrieval.runtime import SearchRuntime
from knowledge_base_agent.retrieval.search_service import SearchService
from knowledge_base_agent.retrieval.token_budget import digest
from knowledge_base_agent.tools.evidence import sha
from knowledge_base_agent.tools.executor import ToolExecutor
from knowledge_base_agent.tools.knowledge_search import create_knowledge_search
from knowledge_base_agent.tools.registry import ToolRegistry


def require_consent(allowed: bool) -> None:
    if allowed is not True:
        raise AgentError("未允许向模型提供问题与资料摘录", code="REMOTE_CONTEXT_DENIED")


@contextmanager
def open_search_service(
    cfg: Settings,
    catalog: IndexCatalog,
    *,
    database: str,
    calibration: SearchCalibration,
    mongo_client: MongoClient[dict[str, Any]] | None = None,
) -> Iterator[SearchService]:
    """复用 5B.6 的模型指纹与回查链路。仅在同步入口启动、释放重资源。"""
    if cfg.retrieval.min_score is None or cfg.retrieval.min_score != calibration.min_score:
        raise RetrievalError("配置缺少匹配的校准记录", code="CALIBRATION_MISMATCH")
    user = cfg.app.default_user_id
    if sha(user) != catalog.scope.user_key or not user.strip():
        raise RetrievalError("固定用户不匹配", code="INDEX_SCOPE_MISMATCH")
    active = catalog.active()
    if active is None:
        raise RetrievalError("无活动版本", code="INDEX_NOT_READY")
    with ExitStack() as stack:
        runtime = stack.enter_context(BGERuntime(cfg.retrieval, root=PROJECT_ROOT))
        chunker = DocumentChunker(runtime.budget)
        recipe = current_recipe(runtime)
        embed = runtime.load(EMBEDDER)
        if (
            embed["weight_sha256"] != recipe.weight_sha256
            or embed["config_sha256"] != recipe.config_sha256
        ):
            raise RetrievalError("编码器已变化", code="INDEX_RECIPE_CHANGED")
        rerank = digest([runtime.load(RERANKER), runtime.device, "sigmoid-v1"])
        # 外借客户端的生命周期由调用方管理，原 CLI 仍然独立创建和释放。
        mongo = mongo_client
        if mongo is None:
            mongo = stack.enter_context(create_mongo_client(cfg.mongo))
        repo = MongoDocumentRepository(mongo, cfg.mongo.database, user_id=user)
        source = LocalDocumentSource(repo, catalog.storage, user_id=user)
        milvus = connect(cfg.milvus, database=database)
        stack.callback(milvus.close)
        yield SearchService(
            source,
            chunker,
            BGEEmbedder(runtime),
            BGEReranker(runtime),
            MilvusIndexStore(milvus, catalog.scope, cfg.milvus.collection),
            catalog,
            settings=cfg.retrieval,
            recipe=recipe,
            reranker_fingerprint=rerank,
            calibration=calibration,
            expected_build=active.current.build_id,
        )


def _preflight(settings: Settings, service: SearchService) -> str:
    user = settings.app.default_user_id
    if (
        not user.strip()
        or sha(user) != service.catalog.scope.user_key
        or service.settings != settings.retrieval
    ):
        raise RetrievalError("请求范围不匹配", code="INDEX_SCOPE_MISMATCH")
    # 复用 5B.6 的同一校验逻辑，在问题外发前完成。正式查询还会再检查一次。
    manifest = service._pin()
    service._minimum(service._fingerprint(manifest))
    return manifest.target.build_id


def check_tracing() -> None:
    if _tracing_v2_is_enabled():
        raise AgentError("检索模式不允许外部跟踪", code="AGENT_TRACING_ENABLED")


@asynccontextmanager
async def retrieval_agent(
    settings: Settings,
    service: SearchService,
    *,
    allow_remote_context: bool = False,
    require_search: bool = False,
) -> AsyncIterator[KnowledgeAgent]:
    """一次装配绑定一个构建。切换活动指针后需重新装配。"""
    require_consent(allow_remote_context)
    check_tracing()
    pinned = copy(service)
    build = await asyncio.to_thread(_preflight, settings, pinned)
    pinned.expected_build = build
    user = settings.app.default_user_id
    async with AsyncExitStack() as stack:
        # 这里的 SDK 异步连接属于当前模型。锁定版本的默认同步池由库按配置缓存，
        # 只有独立创建的同步代理连接才由本次装配释放。
        raw = await asyncio.to_thread(create_chat_model, settings)
        if raw.http_client is not None:
            stack.push_async_callback(asyncio.to_thread, raw.root_client.close)
        stack.push_async_callback(raw.root_async_client.close)
        worker = SearchRuntime(pinned)
        stack.push_async_callback(worker.aclose)
        registry = ToolRegistry()
        registry.register(create_knowledge_search(worker, user_id=user, build_id=build))
        model = raw.bind_tools(registry.list_tools(), tool_choice="auto")
        yield KnowledgeAgent(
            LLMClient(model),
            ToolExecutor(registry),
            retrieval=RetrievalPolicy(user, build, require_search),
        )
