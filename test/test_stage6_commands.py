"""6.7 离线专项。启动 3，验收边界 4，HTTP 与恢复 2，评测 3。"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock

import httpx
import pytest
import test_retrieval_eval as fixtures
import test_stage5b_integration as integration
import test_stage6_runtime as runtime
from pymongo import ReadPreference
from test_retrieval_eval import root as root
from test_retrieval_eval import sample as sample
from test_stage6_models import _source

from knowledge_base_agent.agent.protocol import AgentContext, AgentResult
from knowledge_base_agent.api.app import create_app
from knowledge_base_agent.bootstrap.chat_runtime import ChatRuntime
from knowledge_base_agent.config.settings import Settings
from knowledge_base_agent.conversations.repository import MongoConversationRepository
from knowledge_base_agent.core.exceptions import AppError
from knowledge_base_agent.retrieval.token_budget import digest
from scripts import check_chat_api as cli
from scripts import evaluate_retrieval as evaluation
from scripts import serve_api as serve

URI = f"mongodb://{evaluation.HOST}:27017"
ACCEPT = ["--profile", "acceptance"]
EVAL = ["--profile", "eval"]
AGENT = ["--agent", "--provider", "deepseek", "--allow-remote-context"]
SECRET = "sensitive-do-not-print"


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def block(*args: Any, **kwargs: Any) -> None:
        pytest.fail("离线用例禁止读取环境配置、绑定端口或连接外部服务")

    for module in (cli, serve, evaluation):
        monkeypatch.setattr(module, "load_settings", block)
    for module in (cli, evaluation):
        monkeypatch.setattr(module, "create_mongo_client", block)
    monkeypatch.setattr(cli, "retrieval_agent", block)
    monkeypatch.setattr(evaluation, "connect", block)
    monkeypatch.setattr(serve.uvicorn.Server, "run", block)
    monkeypatch.setattr(cli, "socket", MagicMock(socket=block))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", block)


def _config(uri: str = URI, database: str = cli.CHAT_ACCEPT_DB) -> Settings:
    return Settings.model_validate({"mongo": {"database": database, "uri": uri}})


def test_loopback_and_single_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEB_CONCURRENCY", "9")
    for name, host in (("localhost", cli.HOST), (cli.HOST, cli.HOST), ("::1", "::1")):
        config = serve.server_config(create_app(), name, 8123)
        config.load()
        assert (config.host, config.port, config.workers) == (host, 8123, 1)
        assert config.lifespan == "on" and config.http == "h11" and config.ws == "none"
        assert not (config.reload or config.proxy_headers or config.access_log)


def test_start_uses_settings_and_explicit_consent(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings.model_validate({"app": {"api_port": 8123}})
    monkeypatch.setattr(serve, "load_settings", lambda: cfg)
    app = Mock(wraps=create_app)
    server = Mock()
    monkeypatch.setattr(serve, "create_app", app)
    monkeypatch.setattr(serve.uvicorn, "Server", server)
    for args in ([], ["--allow-remote-context"]):
        assert serve.main(args) == 0
        app.assert_called_with(cfg, allow_remote_context=bool(args))
        assert server.call_args.args[0].port == 8123
    assert server.return_value.run.call_count == 2
    server.return_value.started = False
    assert serve.main([]) == 1


def test_reject_public_binding_and_hide_start_errors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    server = Mock()
    monkeypatch.setattr(serve.uvicorn, "Server", server)
    for host in ("0.0.0.0", "::", "192.168.10.150", "localhost.example", SECRET):
        cfg = Settings.model_validate({"app": {"api_host": host}})
        monkeypatch.setattr(serve, "load_settings", Mock(return_value=cfg))
        assert serve.main([]) == 1
    server.assert_not_called()
    for flag in ("--reload", "--workers", "--host"):
        with pytest.raises(SystemExit) as err:
            serve.main([flag, SECRET])
        assert err.value.code == 2
    monkeypatch.setattr(serve, "load_settings", _config)
    server.return_value.run.side_effect = SystemExit(SECRET)
    assert serve.main([]) == 1
    assert SECRET not in str(capsys.readouterr())


def test_only_explicit_profile_mode_and_provider() -> None:
    for args in (ACCEPT + ["--check"], ACCEPT + ["--mongo-http"], EVAL + ["--check"], EVAL + AGENT):
        assert cli.parse(args).mode in ("check", "mongo-http", "agent")
    for args in (
        [],
        ACCEPT,
        ACCEPT + AGENT,
        EVAL + AGENT[:-1],
        EVAL + ["--agent", "--allow-remote-context"],
        EVAL + ["--mongo-http"],
        EVAL + AGENT + ["--provider=qwen"],
        ACCEPT + EVAL + AGENT,
        ACCEPT + ["--check", "--mongo-http"],
        ACCEPT + ["--check", "--allow-remote-context"],
        EVAL + ["--check", "--provider", "qwen"],
        ACCEPT + ["--check", "--database", "business"],
    ):
        with pytest.raises(SystemExit) as err:
            cli.main(args)
        assert err.value.code == 2


def test_reject_unsafe_mongo_targets() -> None:
    for uri in (
        URI + "/business",
        URI + "?replicaSet=abc",
        URI + "#x",
        URI + ",second:27017",
        URI.replace("150", "151"),
        URI.replace("mongodb", "mongodb+srv"),
        URI + "@elsewhere:27017",
        URI + "/?authSource=admin",
    ):
        with pytest.raises(cli._Failed):
            cli._target(_config(uri), "acceptance")
    for name in ("business", evaluation.DB, "admin"):
        with pytest.raises(cli._Failed):
            cli._target(_config(database=name), "acceptance")
    target = cli._target(_config(), "acceptance")
    assert target.database == cli.CHAT_ACCEPT_DB
    assert target.uri.get_secret_value() == URI + "/?directConnection=true"


def test_preflight_read_only_and_foreign_collections(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "load_settings", _config)
    factory = MagicMock()
    monkeypatch.setattr(cli, "create_mongo_client", factory)
    client = factory.return_value.__enter__.return_value
    db = client.get_database.return_value
    db.name = cli.CHAT_ACCEPT_DB
    db.codec_options.tzinfo = UTC
    db.command.return_value = {"ok": 1}
    db.list_collection_names.return_value = ["sessions", "chat_turns"]
    assert cli.main(ACCEPT + ["--check"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "PASS"
    client.get_database.assert_called_once_with(cli.CHAT_ACCEPT_DB)
    db.command.assert_called_once_with("ping")
    db.list_collection_names.return_value = ["documents"]
    assert cli.main(ACCEPT + ["--mongo-http"]) == 1
    assert "UNEXPECTED_COLLECTION" in capsys.readouterr().out
    db.get_collection.assert_not_called()
    assert factory.return_value.__exit__.call_count == 2


def test_no_secret_on_failure_and_restores_logging(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail() -> Settings:
        print(SECRET)
        logging.error(SECRET)
        raise RuntimeError(SECRET)

    before = logging.root.manager.disable
    monkeypatch.setattr(cli, "load_settings", fail)
    assert cli.main(ACCEPT + ["--check"]) == 1
    captured = capsys.readouterr()
    assert SECRET not in str(captured) and "CHECK_FAILED" in captured.out
    assert before == logging.root.manager.disable


def test_private_token_and_start_failure_closes_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        app = cli._private(create_app(), "Bearer good")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as http:
            for headers in ([], [("authorization", "bad")], [("authorization", "Bearer good")] * 2):
                assert (await http.get("/health/live", headers=headers)).status_code == 403
            assert (
                await http.get("/health/live", headers={"Authorization": "Bearer good"})
            ).status_code == 200
        sockets = MagicMock()
        monkeypatch.setattr(cli, "socket", sockets)
        sock = sockets.socket.return_value.__enter__.return_value
        sock.getsockname.return_value = (cli.HOST, 12345)
        server = MagicMock(started=False)
        server.serve = Mock(side_effect=SystemExit(1))
        monkeypatch.setattr(cli.uvicorn, "Server", Mock(return_value=server))
        with pytest.raises(cli._Failed, match="HTTP_START_FAILED"):
            async with cli._http(MagicMock()):
                pytest.fail("服务启动失败不能继续")
        sock.bind.assert_called_once_with((cli.HOST, 0))
        sockets.socket.return_value.__exit__.assert_called_once()
        assert server.should_exit is True

    asyncio.run(scenario())


@asynccontextmanager
async def _in_process(rt: ChatRuntime) -> AsyncIterator[httpx.AsyncClient]:
    @asynccontextmanager
    async def factory() -> AsyncIterator[ChatRuntime]:
        yield rt

    app = create_app(runtime_factory=factory)
    tasks: list[asyncio.Task[httpx.Response]] = []

    class Transport(httpx.ASGITransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            # 模拟两个独立任务。只取消客户端等待，不向服务端传播协程取消。
            task = asyncio.create_task(super().handle_async_request(request))
            tasks.append(task)
            return await asyncio.shield(task)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=Transport(app=app), base_url="http://127.0.0.1") as http,
    ):
        try:
            yield http
        finally:
            await asyncio.gather(*tasks)


def _repo(
    monkeypatch: pytest.MonkeyPatch, user: str
) -> tuple[cli.Client, MongoConversationRepository]:
    mongo = runtime._Mongo([])
    monkeypatch.setattr(cli, "CHAT_ACCEPT_DB", "offline")
    monkeypatch.setattr(cli, "_http", _in_process)
    for col in (mongo.sessions, mongo.turns):
        monkeypatch.setattr(col, "index_information", Mock(return_value=col.indexes), raising=False)
    # 验收入口与仓储共用同一对离线集合。
    original = mongo.get_collection
    monkeypatch.setattr(
        mongo,
        "get_collection",
        lambda name, **kw: original(name, read_preference=ReadPreference.PRIMARY),
    )
    return mongo.client, cli._repository(mongo.client, user)


def test_acceptance_uses_real_routes_and_offline_repository(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, repo = _repo(monkeypatch, "synthetic")
    report = asyncio.run(cli._acceptance(client, repo, "synthetic"))
    assert report["agent_calls"] == 3
    assert all(
        report[k]
        for k in ("indexes", "single_flight", "replay", "failed_turn", "disconnect", "restart")
    )


def test_eval_scope_cpu_and_offline_models(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = fixtures._config()
    monkeypatch.setattr(cli, "PROJECT_ROOT", root)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with pytest.raises(cli._Failed):
        cli._target(cfg, "eval")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    cfg = cfg.model_copy(update={"retrieval": cfg.retrieval.model_copy(update={"device": "cpu"})})
    target = cli._target(cfg, "eval")
    assert target.database == cli.CHAT_ACCEPT_DB and cfg.mongo.database == evaluation.DB
    with pytest.raises(AppError):
        cli._target(cfg.model_copy(update={"app": Settings().app}), "eval")


def test_readonly_requires_pinned_calibration_and_loaded_index(
    root: Path, sample: fixtures._Sample, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 用 5B 的离线装置建立独立样本。之后禁止任何导入、索引加载或报告发布。
    lab = integration._Lab(root, sample)
    service = lab.publish()
    pointer = lab.pointer()
    models = MagicMock()
    models.__enter__.return_value = models
    models.budget = lab.worker.budget
    models.device = "cpu"
    weights = {"weight_sha256": lab.recipe.weight_sha256, "config_sha256": lab.recipe.config_sha256}
    models.load.return_value = weights
    service.reranker_fingerprint = digest([weights, models.device, "sigmoid-v1"])
    identity = evaluation._identity(service, lab.manifest, models, weights)
    grid = [[0, 0] for _ in range(101)]
    grid[21] = [4, 4]
    record = dict(grid=grid, positive=4, negative=4, min_score=0.21, identity=identity)
    path = evaluation._file(lab.catalog, "dev-" + digest(identity))
    path.parent.mkdir(exist_ok=True)
    payload = json.dumps({"payload": record, "sha256": digest(record)}).encode()
    path.write_bytes(payload)
    lab.mongo.reset_mock()
    deny = Mock(side_effect=AssertionError("只读验收不能写入或加载集合"))
    for name in ("_import", "persist", "calibrate"):
        monkeypatch.setattr(evaluation, name, deny)
    monkeypatch.setattr(lab.remote, "load_collection", deny)
    monkeypatch.setattr(evaluation, "PROJECT_ROOT", root)
    monkeypatch.setattr(evaluation, "create_mongo_client", Mock(return_value=lab.mongo))
    remote = Mock(return_value=lab.remote)
    monkeypatch.setattr(evaluation, "connect", remote)
    monkeypatch.setattr(evaluation, "BGERuntime", Mock(return_value=models))
    monkeypatch.setattr(evaluation, "current_recipe", Mock(return_value=lab.recipe))
    monkeypatch.setattr(evaluation, "BGEEmbedder", Mock(return_value=lab.models))
    monkeypatch.setattr(evaluation, "BGEReranker", Mock(return_value=lab.models))
    with evaluation.open_readonly(fixtures._config(), check_only=True) as result:
        assert result.service.settings.min_score == 0.21
        assert result.meta == lab.meta and result.identity == identity
    remote.assert_called_once_with(lab.cfg.milvus, database=evaluation.MILVUS)
    with evaluation.open_readonly(lab.cfg, check_only=False) as result:
        assert cli._preflight(lab.cfg, result.service) == service.expected_build
    for score in (None, 0.2):
        with (
            pytest.raises(AppError),
            evaluation.open_readonly(fixtures._config(score), check_only=False),
        ):
            pytest.fail("未校准或阈值不匹配")
    lab.remote.loaded.clear()
    with pytest.raises(AppError) as err, evaluation.open_readonly(lab.cfg, check_only=True):
        pytest.fail("未加载的集合必须拒绝")
    assert err.value.code == "EVAL_COLLECTION_NOT_LOADED"
    assert lab.pointer() == pointer and path.read_bytes() == payload
    lab.mongo.get_database.return_value.get_collection.return_value.create_indexes.assert_not_called()
    deny.assert_not_called()


def test_both_provider_plans_with_synthetic_evidence(
    sample: fixtures._Sample, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, repo = _repo(monkeypatch, evaluation.USER)
    bundle = MagicMock()
    bundle.gold = sample.fixed
    bundle.meta = {key: h.metadata for key, h in sample.hits.items()}
    bundle.service.expected_build = "a" * 32
    monkeypatch.setattr(cli, "check_tracing", Mock())
    monkeypatch.setattr(cli, "_preflight", Mock(return_value="a" * 32))
    monkeypatch.setattr(evaluation, "_stable", Mock())

    class Agent:
        async def run(self, context: AgentContext) -> AgentResult:
            sources = []
            if "巡检" in context.query:
                i = int("日志" in context.query)
                hit = sample.hits[next(iter(sample.fixed[i].groups[0]))]
                meta = hit.metadata
                source = _source(1)
                source.update(file_name=hit.file_name, excerpt=hit.excerpt[:240])
                for k in (
                    "chunk_id",
                    "document_id",
                    "content_sha256",
                    "start_char",
                    "end_char",
                    "start_line",
                    "end_line",
                    "attempt_count",
                ):
                    source[k] = str(getattr(meta, k))
                sources.append(source)
                answer = ("22:30", "90 天")[i] + " [S1]"
            else:
                answer = "你好" if "你好" in context.query else cli.INSUFFICIENT
            return AgentResult(
                session_id=context.session_id,
                request_id=context.request_id,
                answer=answer,
                sources=sources,
            )

    @asynccontextmanager
    async def factory(*args: Any, **kwargs: Any) -> AsyncIterator[Agent]:
        assert kwargs == {"allow_remote_context": True, "require_search": False}
        yield Agent()

    monkeypatch.setattr(cli, "retrieval_agent", factory)
    for provider, count in (("deepseek", 4), ("qwen", 2)):
        result = asyncio.run(cli._agent(fixtures._config(0.1), bundle, client, repo, provider))
        assert result["agent_calls"] == count and result["manual_review_required"]
