"""6.5 离线验收。配置 5，授权与预检 5，资源 6，取消与活动版 4。"""

import asyncio
import shutil
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock
from uuid import uuid4

import pytest
import test_knowledge_search_agent as search
import test_stage3_integration as sdk
import test_stage5b_integration as wire
from pymongo import WriteConcern
from pymongo.errors import ConnectionFailure, OperationFailure
from stage6_mongo_fake import OfflineMongo
from test_knowledge_search_agent import fx as fx
from test_knowledge_search_agent import offline as offline
from test_retrieval_search import _Fixture

from knowledge_base_agent.bootstrap import chat_runtime as rt
from knowledge_base_agent.bootstrap import knowledge_profile as profile
from knowledge_base_agent.bootstrap import retrieval_agent as boot
from knowledge_base_agent.config.settings import AppSettings, MongoSettings, Settings
from knowledge_base_agent.conversations.service import ChatService
from knowledge_base_agent.core.exceptions import AppError, ConfigurationError
from knowledge_base_agent.documents.storage import LocalStorage
from knowledge_base_agent.retrieval.config import RetrievalSettings
from scripts import ask_knowledge, index_documents


def _id() -> str:
    return str(uuid4())


@contextmanager
def _error(code: str) -> Iterator[None]:
    with pytest.raises(AppError) as err:
        yield
    assert err.value.code == code and "敏感" not in str(err.value)


class _Mongo(OfflineMongo):
    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self.admin = MagicMock()
        self.admin.command.return_value = {"ok": 1}
        self.codec_options = self.turns.codec_options
        self.close = Mock(side_effect=lambda: events.append("mongo"))


class _Lab:
    """真实仓储、校准档、索引清单、Agent 图与 SDK，替换外部传输与重量级模型。"""

    def __init__(self, data: _Fixture, patch: pytest.MonkeyPatch) -> None:
        patch.delenv("OPENAI_PROXY", raising=False)
        self.data = data
        case = data.case
        catalog = case.catalog
        self.folder = catalog.storage.root
        self.report = self.folder / catalog.base / "reports" / "agent-calibration.json"
        self.report.parent.mkdir(exist_ok=True)
        assert data.service.calibration is not None
        self.report.write_bytes(data.service.calibration.model_dump_json().encode())
        self.cfg = search._cfg(data).model_copy(
            update={
                "app": AppSettings(default_user_id=search.USER, data_dir=self.folder),
                "mongo": MongoSettings(database="offline"),
            }
        )
        self.events: list[str] = []
        self.db = _Mongo(self.events)
        self.factory = Mock(return_value=self.db.client)
        patch.setattr(rt, "create_mongo_client", self.factory)
        patch.setattr(rt, "index_scope", lambda cfg, storage: case.scope)
        patch.setattr(boot, "create_mongo_client", Mock(side_effect=AssertionError("重复连接")))
        self.docs = Mock()
        patch.setattr(boot, "MongoDocumentRepository", self.docs)
        patch.setattr(boot, "LocalDocumentSource", lambda *a, **kw: case.source)
        self.bge = MagicMock()
        self.bge.__enter__.return_value = self.bge
        self.bge.__exit__.side_effect = lambda *a: self.events.append("bge")
        self.bge.budget = case.worker.budget
        self.bge.load.return_value = case.recipe.model_dump()
        self.models = Mock(return_value=self.bge)
        patch.setattr(boot, "BGERuntime", self.models)
        patch.setattr(boot, "current_recipe", lambda runtime: case.recipe)
        patch.setattr(boot, "digest", lambda value: "8" * 64)
        patch.setattr(boot, "BGEEmbedder", lambda runtime: data.models)
        patch.setattr(boot, "BGEReranker", lambda runtime: data.models)
        patch.setattr(case.remote, "close", lambda: self.events.append("milvus"), raising=False)
        self.connect = Mock(return_value=case.remote)
        patch.setattr(boot, "connect", self.connect)
        self.clients: list[Any] = []
        original = boot.create_chat_model

        def make(cfg: Settings) -> Any:
            assert threading.current_thread() is not threading.main_thread()
            model = original(cfg)
            self.clients.append(model)
            return model

        patch.setattr(boot, "create_chat_model", make)
        self.workers = Mock(wraps=boot.SearchRuntime)
        patch.setattr(boot, "SearchRuntime", self.workers)

    def start(self) -> Any:
        return rt.open_chat_runtime(self.cfg, allow_remote_context=True)


@pytest.fixture
def lab(fx: _Fixture, monkeypatch: pytest.MonkeyPatch) -> _Lab:
    return _Lab(fx, monkeypatch)


async def _session(chat: ChatService) -> str:
    row, created = await chat.create_session(_id())
    assert created
    return row.session_id


class TestProfile:
    def test_reserved_databases_blocked_before_mongo(self, monkeypatch: pytest.MonkeyPatch) -> None:
        factory = Mock(side_effect=AssertionError("不允许连接"))
        monkeypatch.setattr(rt, "create_mongo_client", factory)

        async def run() -> None:
            for name in (
                profile.ACCEPT_DB,
                "knowledge_base_agent_stage5b_eval",
                profile.CHAT_ACCEPT_DB.upper(),
            ):
                with _error("INDEX_PROFILE_MISMATCH"):
                    async with rt.open_chat_runtime(Settings(mongo=MongoSettings(database=name))):
                        pytest.fail("隔离配置不应启动")
            factory.assert_not_called()

        asyncio.run(run())

    def test_isolated_prefix_or_user_alone_is_rejected(self) -> None:
        for user in (profile.ACCEPT_USER, "stage5b_eval_user", "stage5b_eval_sentinel"):
            with _error("INDEX_PROFILE_MISMATCH"):
                profile.business_storage(Settings(app=AppSettings(default_user_id=user)))
        for prefix in (profile.ACCEPT_PREFIX, "kba_5b_eval"):
            with _error("INDEX_PROFILE_MISMATCH"):
                profile.business_storage(
                    Settings(retrieval=RetrievalSettings(collection_prefix=prefix))
                )

    def test_resolved_isolation_paths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(profile, "PROJECT_ROOT", tmp_path)
        for path in (
            Path(profile.ACCEPT_DIR),
            tmp_path / "data" / "stage5b_eval" / "nested",
            Path("data/other/../stage5b_accept"),
        ):
            with _error("INDEX_PROFILE_MISMATCH"):
                profile.business_storage(Settings(app=AppSettings(data_dir=path)))
        assert profile.business_storage(Settings()).root == tmp_path / "data"

    def test_scope_compatible_without_credentials(self, tmp_path: Path) -> None:
        assert index_documents.index_scope is profile.index_scope
        storage = LocalStorage(tmp_path)

        def scope(uri: str) -> Any:
            cfg = Settings(mongo=MongoSettings.model_validate({"uri": uri}))
            return index_documents.index_scope(cfg, storage)

        first = scope("mongodb://user:private@example.invalid:27017/?authSource=admin")
        assert first == scope("mongodb://example.invalid:27017")
        assert first != scope("mongodb://different.invalid:27017")
        assert "private" not in first.model_dump_json()

    def test_cli_calibration_is_shared_and_strict(self, lab: _Lab) -> None:
        assert ask_knowledge._calibration is profile.read_calibration
        catalog = lab.data.case.catalog
        assert profile.read_calibration(catalog) == lab.data.service.calibration
        for invalid in (lab.report.read_bytes() + b" ", b" " * 4097, b"{}"):
            lab.report.write_bytes(invalid)
            with _error("CALIBRATION_MISMATCH"):
                profile.read_calibration(catalog)
        lab.report.unlink()
        with _error("UNCALIBRATED"):
            profile.read_calibration(catalog)


class TestReadiness:
    def test_default_local_mode_no_model_and_replay(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        records = sdk.install_http_mock(monkeypatch, [wire._reply("你好。")], "async")

        async def run() -> None:
            rid = _id()
            async with lab.start() as app, app.operation() as chat:
                sid = await _session(chat)
                first = await chat.ask(sid, request_id=rid, query="你好", allow_remote_context=True)
            async with rt.open_chat_runtime(lab.cfg) as local, local.operation() as chat:
                assert await local.ready() == rt.Readiness(True, False, "REMOTE_CONTEXT_DENIED")
                assert await _session(chat) != sid
                replay = await chat.ask(
                    sid, request_id=rid, query="你好", allow_remote_context=True
                )
                assert replay.replayed and replay.turn == first.turn
                with _error("CHAT_NOT_READY"):
                    await chat.ask(sid, request_id=_id(), query="新", allow_remote_context=True)

        asyncio.run(run())
        assert len(records.requests) == len(lab.clients) == lab.models.call_count == 1

    def test_missing_index_or_calibration_keeps_sessions(self, lab: _Lab) -> None:
        async def run() -> None:
            lab.report.unlink()
            for reason in ("UNCALIBRATED", "INDEX_NOT_READY"):
                async with lab.start() as app, app.operation() as chat:
                    assert await app.ready() == rt.Readiness(True, False, reason)
                    assert await _session(chat)
                if reason == "UNCALIBRATED":
                    (lab.data.case.base / "active.json").unlink()

        asyncio.run(run())
        lab.models.assert_not_called()
        assert not lab.clients

    def test_per_request_consent_before_claim(self, lab: _Lab) -> None:
        async def run() -> None:
            async with lab.start() as app, app.operation() as chat:
                assert await app.ready() == rt.Readiness(True, True, None)
                sid = await _session(chat)
                with _error("REMOTE_CONTEXT_DENIED"):
                    await chat.ask(sid, request_id=_id(), query="不得外发")
                assert not lab.db.turns.rows and not lab.data.models.queries

        asyncio.run(run())

    def test_tracing_at_start_and_per_request(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tracing = Mock(return_value=True)
        monkeypatch.setattr(boot, "_tracing_v2_is_enabled", tracing)

        async def run() -> None:
            async with lab.start() as app:
                assert (await app.ready()).code == "AGENT_TRACING_ENABLED"
                lab.models.assert_not_called()
            tracing.return_value = False
            async with lab.start() as app, app.operation() as chat:
                sid = await _session(chat)
                tracing.return_value = True
                assert (await app.ready()).code == "AGENT_TRACING_ENABLED"
                with _error("AGENT_TRACING_ENABLED"):
                    await chat.ask(sid, request_id=_id(), query="问题", allow_remote_context=True)
                assert not lab.db.turns.rows

        asyncio.run(run())

    def test_ready_rechecks_mongo_and_report_without_inference(self, lab: _Lab) -> None:
        async def run() -> None:
            async with lab.start() as app, app.operation() as chat:
                sid = await _session(chat)
                lab.db.admin.command.side_effect = ConnectionFailure("敏感")
                assert await app.ready() == rt.Readiness(False, False, "MONGO_CONNECTION_ERROR")
                lab.db.admin.command.side_effect = None
                assert (await app.ready()).chat_ready
                lab.report.write_bytes(b"{}")
                assert await app.ready() == rt.Readiness(True, False, "CALIBRATION_MISMATCH")
                with _error("CALIBRATION_MISMATCH"):
                    await chat.ask(sid, request_id=_id(), query="问题", allow_remote_context=True)
                assert not lab.db.turns.rows and not lab.data.models.queries

        asyncio.run(run())


class TestResources:
    def test_ping_failure_aborts_and_closes_before_indexes(self, lab: _Lab) -> None:
        lab.db.admin.command.side_effect = ConnectionFailure("敏感")

        async def run() -> None:
            with _error("MONGO_CONNECTION_ERROR"):
                async with lab.start():
                    pytest.fail("ping failed")

        asyncio.run(run())
        assert lab.events == ["mongo"] and not lab.db.turns.indexes
        lab.models.assert_not_called()

    def test_utc_acknowledgement_and_index_failures(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def fail(code: str) -> None:
            with _error(code):
                async with lab.start():
                    pytest.fail("invalid repository")

        with monkeypatch.context() as patch:
            patch.setattr(lab.db, "codec_options", lab.db.codec_options.with_options(tzinfo=None))
            asyncio.run(fail("INVALID_MONGO_CONFIG"))
        with monkeypatch.context() as patch:
            patch.setattr(lab.db.sessions, "write_concern", WriteConcern(w=0))
            asyncio.run(fail("INVALID_MONGO_CONFIG"))
        monkeypatch.setattr(
            lab.db.turns, "create_indexes", Mock(side_effect=OperationFailure("敏感"))
        )
        asyncio.run(fail("MONGO_INDEX_ERROR"))
        assert lab.events == ["mongo"] * 3
        lab.models.assert_not_called()

    def test_shared_resources_real_graph_and_repeat_start(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        records = sdk.install_http_mock(
            monkeypatch,
            [wire._call(search.QUERY), wire._reply("蓝色 [S1]"), wire._reply("你好。")],
            "async",
        )

        async def run(query: str) -> None:
            async with lab.start() as app:
                async with app.operation() as first, app.operation() as second:
                    assert first is second and lab.db.turns.indexes and lab.db.sessions.indexes
                    sid = await _session(first)
                    result = await second.ask(
                        sid, request_id=_id(), query=query, allow_remote_context=True
                    )
                    assert bool(result.turn.assistant_message.sources) == (query == search.QUERY)
                    assert not lab.clients[-1].root_async_client.is_closed()
            assert lab.clients[-1].root_async_client.is_closed()
            assert not lab.clients[-1].root_client.is_closed()
            assert not any(t.name.startswith("local-search") for t in threading.enumerate())
            assert await app.ready() == rt.Readiness(False, False, "CHAT_NOT_READY")

        asyncio.run(run(search.QUERY))
        asyncio.run(run("你好"))
        assert len(records.requests) == 3 and lab.data.models.queries == [search.QUERY]
        assert lab.models.call_count == lab.workers.call_count == lab.factory.call_count == 2
        assert lab.connect.call_count == len(lab.clients) == 2
        assert lab.docs.call_count == 2
        lab.docs.assert_called_with(lab.db.client, "offline", user_id=search.USER)
        assert lab.events == ["milvus", "bge", "mongo"] * 2
        shutil.rmtree(lab.folder)
        assert not lab.folder.exists()

    def test_cli_still_owns_its_mongo(self, lab: _Lab, monkeypatch: pytest.MonkeyPatch) -> None:
        owner = MagicMock()
        owner.__enter__.return_value = lab.db.client
        factory = Mock(return_value=owner)
        monkeypatch.setattr(boot, "create_mongo_client", factory)
        report = lab.data.service.calibration
        assert report is not None
        with boot.open_search_service(
            lab.cfg, lab.data.case.catalog, database="default", calibration=report
        ) as service:
            assert service.catalog is lab.data.case.catalog
            owner.__exit__.assert_not_called()
        factory.assert_called_once_with(lab.cfg.mongo)
        owner.__exit__.assert_called_once()
        assert lab.events == ["milvus", "bge"]

    def test_known_failure_releases_chat_only(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            boot,
            "create_chat_model",
            Mock(side_effect=ConfigurationError("敏感", code="INVALID_LLM_CONFIG")),
        )

        async def run() -> None:
            async with lab.start() as app, app.operation() as chat:
                assert lab.events == ["milvus", "bge"]
                assert await app.ready() == rt.Readiness(True, False, "INVALID_LLM_CONFIG")
                assert await _session(chat)
                with _error("CHAT_NOT_READY"):
                    await chat.ask(
                        await _session(chat),
                        request_id=_id(),
                        query="不允许裸答",
                        allow_remote_context=True,
                    )
                assert not lab.db.turns.rows

        asyncio.run(run())
        assert lab.events == ["milvus", "bge", "mongo"]

    def test_unexpected_failure_after_model_unwinds_all(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(boot, "KnowledgeAgent", Mock(side_effect=RuntimeError("bug")))

        async def run() -> None:
            with pytest.raises(RuntimeError, match="bug"):
                async with lab.start():
                    pytest.fail("internal error must abort")

        asyncio.run(run())
        assert lab.clients[0].root_async_client.is_closed()
        assert lab.events == ["milvus", "bge", "mongo"]


class TestShutdown:
    def test_switch_blocks_new_question_but_replays_completed(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        records = sdk.install_http_mock(monkeypatch, [wire._reply("原回答")], "async")

        async def run() -> None:
            async with lab.start() as app, app.operation() as chat:
                sid, rid = await _session(chat), _id()
                first = await chat.ask(sid, request_id=rid, query="你好", allow_remote_context=True)
                # 解除只允许旧集合 top-20 查询的替身，恢复索引夹具的构建抽检。
                previous = lab.data.case.pointer()
                monkeypatch.delattr(lab.data.case.remote, "search")
                await asyncio.to_thread(lab.data.case.publish)
                assert (await app.ready()).code == "INDEX_ACTIVE_CHANGED"
                (lab.data.case.base / "active.json").write_bytes(previous)
                assert (await app.ready()).code == "INDEX_ACTIVE_CHANGED"
                with _error("INDEX_ACTIVE_CHANGED"):
                    await chat.ask(sid, request_id=_id(), query="问题", allow_remote_context=True)
                replay = await chat.ask(
                    sid, request_id=rid, query="你好", allow_remote_context=True
                )
                assert replay.replayed and replay.turn == first.turn

        asyncio.run(run())
        assert len(records.requests) == len(lab.db.turns.rows) == 1

    def test_cancel_startup_waits_for_owned_resources(self, lab: _Lab) -> None:
        entered, release = threading.Event(), threading.Event()

        def pause(command: str) -> dict[str, int]:
            assert command == "ping"
            entered.set()
            assert release.wait(8)
            return {"ok": 1}

        lab.db.admin.command.side_effect = pause

        async def start() -> None:
            async with rt.open_chat_runtime(lab.cfg):
                pytest.fail("cancelled startup")

        async def run() -> None:
            task = asyncio.create_task(start())
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                task.cancel()
                await asyncio.sleep(0)
                task.cancel()
                assert not lab.events and not task.done()
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(run())
        assert lab.events == ["mongo"]

    def test_shutdown_rejects_new_and_drains_commit_despite_cancel(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sdk.install_http_mock(monkeypatch, [wire._reply("已完成")], "async")
        entered, release = threading.Event(), threading.Event()

        def pause() -> None:
            entered.set()
            assert release.wait(8)

        lab.db.turns.before_replace = pause

        async def ask(app: rt.ChatRuntime) -> None:
            async with app.operation() as chat:
                await chat.ask(
                    await _session(chat), request_id=_id(), query="你好", allow_remote_context=True
                )

        async def run() -> None:
            cm = lab.start()
            app = await cm.__aenter__()
            request = asyncio.create_task(ask(app))
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                stop = asyncio.create_task(cm.__aexit__(None, None, None))
                await asyncio.sleep(0)
                with _error("CHAT_NOT_READY"):
                    async with app.operation():
                        pytest.fail("new request")
                stop.cancel()
                await asyncio.sleep(0)
                assert not stop.done() and not lab.events
            finally:
                release.set()
            await request
            with pytest.raises(asyncio.CancelledError):
                await stop

        asyncio.run(run())
        assert lab.events == ["milvus", "bge", "mongo"]
        assert next(iter(lab.db.turns.rows.values()))["status"] == "COMPLETED"

    def test_cancel_search_joins_worker_before_closing_models(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sdk.install_http_mock(monkeypatch, [wire._call(search.QUERY)], "async")
        entered, release = threading.Event(), threading.Event()
        original = lab.data.models.embed_query

        def pause(query: str) -> object:
            entered.set()
            assert release.wait(8)
            assert not lab.clients[0].root_async_client.is_closed()
            lab.events.append("worker")
            return original(query)

        monkeypatch.setattr(lab.data.models, "embed_query", pause)

        async def run() -> None:
            cm = lab.start()
            app = await cm.__aenter__()
            async with app.operation() as chat:
                sid = await _session(chat)
                task = asyncio.create_task(
                    chat.ask(sid, request_id=_id(), query=search.QUERY, allow_remote_context=True)
                )
                try:
                    assert await asyncio.to_thread(entered.wait, 5)
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                except BaseException:
                    release.set()
                    raise
            stop = asyncio.create_task(cm.__aexit__(None, None, None))
            try:
                await asyncio.sleep(0)
                assert not stop.done() and not lab.events
            finally:
                release.set()
            await stop

        asyncio.run(run())
        assert next(iter(lab.db.turns.rows.values()))["error_code"] == "INTERRUPTED"
        assert lab.events == ["worker", "milvus", "bge", "mongo"]
        assert lab.clients[0].root_async_client.is_closed()
        assert not any(t.name.startswith("local-search") for t in threading.enumerate())
