"""业务装配。进程入口持有底层服务，Agent 持有独立的有界检索线程。"""

import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager
from copy import copy
from threading import Event
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolCall, ToolMessage
from langchain_core.tracers.context import _tracing_v2_is_enabled
from pymongo import MongoClient

from knowledge_base_agent.agent.citations import RetrievalPolicy
from knowledge_base_agent.agent.knowledge_agent import KnowledgeAgent
from knowledge_base_agent.agent.web import is_web
from knowledge_base_agent.bootstrap.knowledge_profile import read_calibration
from knowledge_base_agent.checkpoints.saver import open_saver
from knowledge_base_agent.checkpoints.scope import Scope
from knowledge_base_agent.config.settings import PROJECT_ROOT, Settings
from knowledge_base_agent.core.exceptions import AgentError, RetrievalError, ToolError
from knowledge_base_agent.documents.repository import MongoDocumentRepository, create_mongo_client
from knowledge_base_agent.integrations.bge import BGEEmbedder, BGEReranker, BGERuntime
from knowledge_base_agent.integrations.milvus.store import MilvusIndexStore, connect
from knowledge_base_agent.integrations.web_search.port import WEB_TOOL, WebSearchPort
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.llm.factory import create_chat_model
from knowledge_base_agent.retrieval.chunking import DocumentChunker
from knowledge_base_agent.retrieval.config import EMBEDDER, RERANKER
from knowledge_base_agent.retrieval.document_source import LocalDocumentSource
from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
from knowledge_base_agent.retrieval.index_service import current_recipe
from knowledge_base_agent.retrieval.models import ActiveIndex, IndexManifest, SearchCalibration
from knowledge_base_agent.retrieval.runtime import SearchRuntime
from knowledge_base_agent.retrieval.search_service import SearchService
from knowledge_base_agent.retrieval.token_budget import digest
from knowledge_base_agent.tools.evidence import SEARCH_TOOL, sha
from knowledge_base_agent.tools.executor import ToolExecutor, evidence_run
from knowledge_base_agent.tools.knowledge_search import create_knowledge_search
from knowledge_base_agent.tools.registry import ToolRegistry
from knowledge_base_agent.tools.web_search import create_web_search


def require_consent(allowed: bool) -> None:
    if allowed is not True:
        raise AgentError("未允许向模型提供问题与资料摘录", code="REMOTE_CONTEXT_DENIED")


class _BoundSearch(SearchService):
    """浅拷贝与原实例共享失效标记，A→B→A 也必须重启。"""

    pointer: ActiveIndex
    changed: Event

    def _pin(self) -> IndexManifest:
        try:
            if self.changed.is_set() or self.catalog.active() != self.pointer:
                raise RetrievalError("活动版本已变化", code="INDEX_ACTIVE_CHANGED")
            manifest = super()._pin()
            if read_calibration(self.catalog, pointer=self.pointer) != self.calibration:
                raise RetrievalError("校准档已变化", code="CALIBRATION_MISMATCH")
            return manifest
        except RetrievalError as exc:
            if exc.code == "INDEX_ACTIVE_CHANGED":
                self.changed.set()
            raise


class _ScopedExecutor(ToolExecutor):
    """双工具装配必须显式取得当轮策略，不能把丢失的上下文当作个人库。"""

    @staticmethod
    def _validate_tool_call(tool_call: ToolCall) -> tuple[str, dict[str, object], str]:
        name, args, call_id = ToolExecutor._validate_tool_call(tool_call)
        expected = WEB_TOOL if is_web(evidence_run.get()) else SEARCH_TOOL
        if name != expected:
            raise ToolError("工具与本轮范围不符", code="WEB_SEARCH_DENIED")
        return name, args, call_id


class _GuardedClient(LLMClient):
    """两次异步模型调用都在发送前复核绑定，防止工具执行期间切换。"""

    service: _BoundSearch
    finalizer: LLMClient | None = None
    web_client: LLMClient | None = None

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        check_tracing()
        await asyncio.to_thread(self.service._pin)
        # 会话共用客户端，只按本轮末条消息选择模型，不能共享调用计数。
        web = self.web_client is not None and is_web(evidence_run.get())
        expected = WEB_TOOL if web else SEARCH_TOOL
        if self.finalizer is not None and messages and isinstance(messages[-1], ToolMessage):
            if self.web_client is not None and messages[-1].name != expected:
                raise AgentError("工具消息与本轮范围不符", code="WEB_SEARCH_DENIED")
            return await self.finalizer.ainvoke(messages)
        if web and self.web_client is not None:
            response = await self.web_client.ainvoke(messages)
        else:
            response = await super().ainvoke(messages)
        if self.web_client is not None and any(
            call.get("name") != expected for call in response.tool_calls
        ):
            raise AgentError("模型请求了其他范围的工具", code="WEB_SEARCH_DENIED")
        return response


@contextmanager
def open_search_service(
    cfg: Settings,
    catalog: IndexCatalog,
    *,
    database: str,
    calibration: SearchCalibration,
    pointer: ActiveIndex | None = None,
    mongo_client: MongoClient[dict[str, Any]] | None = None,
) -> Iterator[SearchService]:
    """复用 5B.6 的模型指纹与回查链路。仅在同步入口启动、释放重资源。"""
    if cfg.retrieval.min_score is None or cfg.retrieval.min_score != calibration.min_score:
        raise RetrievalError("配置缺少匹配的校准记录", code="CALIBRATION_MISMATCH")
    user = cfg.app.default_user_id
    if sha(user) != catalog.scope.user_key or not user.strip():
        raise RetrievalError("固定用户不匹配", code="INDEX_SCOPE_MISMATCH")
    active = catalog.active()
    if pointer is not None and active != pointer:
        raise RetrievalError("活动版本已变化", code="INDEX_ACTIVE_CHANGED")
    if active is None:
        raise RetrievalError("无活动版本", code="INDEX_NOT_READY")
    if read_calibration(catalog, pointer=active) != calibration:
        raise RetrievalError("校准绑定不同", code="CALIBRATION_MISMATCH")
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
        service = _BoundSearch(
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
        service.pointer = active
        service.changed = Event()
        _preflight(cfg, service)
        yield service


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
    checkpoint_sqlite: bool = False,
    web_port: WebSearchPort | None = None,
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
        # API 与 CLI 共享同一条 V2 规则。旧版及评测仍保留自动选工具模式。
        personal = isinstance(pinned, _BoundSearch) and pinned.pointer.schema_version == 2
        # Qwen4 默认思考模式不支持点名调用工具，仅在首轮关闭。DeepSeek 由工厂关闭。
        tools = registry.list_tools()
        if personal and settings.llm.provider == "qwen":
            model = raw.bind_tools(tools, tool_choice=SEARCH_TOOL, reasoning_effort="none")
        else:
            model = raw.bind_tools(tools, tool_choice=SEARCH_TOOL if personal else "auto")
        client: LLMClient
        if isinstance(pinned, _BoundSearch):
            guarded = _GuardedClient(model)
            guarded.service = pinned
            if personal:
                guarded.finalizer = LLMClient(raw)
                if web_port is not None:
                    web_tool = create_web_search(web_port)
                    if settings.llm.provider == "qwen":
                        web_model = raw.bind_tools(
                            [web_tool], tool_choice=WEB_TOOL, reasoning_effort="none"
                        )
                    else:
                        web_model = raw.bind_tools([web_tool], tool_choice=WEB_TOOL)
                    registry.register(web_tool)
                    guarded.web_client = LLMClient(web_model)
            client = guarded
        else:
            client = LLMClient(model)
        checkpoint = None
        if checkpoint_sqlite is True:
            scope = await asyncio.to_thread(Scope.business, settings)
            checkpoint = await stack.enter_async_context(open_saver(scope))
        yield KnowledgeAgent(
            client,
            _ScopedExecutor(registry)
            if personal and web_port is not None
            else ToolExecutor(registry),
            retrieval=RetrievalPolicy(user, build, require_search=personal or require_search),
            checkpoint=checkpoint,
            web_enabled=personal and web_port is not None,
        )
