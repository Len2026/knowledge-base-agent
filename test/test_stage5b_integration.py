"""5B 收尾。保留实际导入、发布、检索、图、SDK 和文件系统，只替换外部依赖。"""

import asyncio
import json
from pathlib import Path, PureWindowsPath
from typing import Any

import httpx2
import pytest
import test_retrieval_eval as fake
import test_retrieval_index as idx
import test_stage3_integration as sdk
from test_stage4_integration import block_network as block_network

from knowledge_base_agent.agent.prompts import INSUFFICIENT
from knowledge_base_agent.agent.protocol import AgentContext, AgentResult
from knowledge_base_agent.bootstrap.retrieval_agent import retrieval_agent
from knowledge_base_agent.config.settings import PROJECT_ROOT, Settings
from knowledge_base_agent.core.exceptions import AgentError, RetrievalError, StorageError, ToolError
from knowledge_base_agent.documents.repository import MongoDocumentRepository
from knowledge_base_agent.integrations.milvus.store import MilvusIndexStore
from knowledge_base_agent.retrieval import evaluation as ev
from knowledge_base_agent.retrieval.calibration import calibrate, validated
from knowledge_base_agent.retrieval.document_source import LocalDocumentSource
from knowledge_base_agent.retrieval.index_service import IndexService
from knowledge_base_agent.retrieval.models import SearchCalibration
from knowledge_base_agent.retrieval.search_service import SearchService
from knowledge_base_agent.tools.evidence import SEARCH_TOOL
from scripts import evaluate_retrieval as cli

CALL = "shared-call"
Row = dict[str, Any]


def _ctx(query: str, user: str = cli.USER) -> AgentContext:
    return AgentContext(session_id="session", request_id=ev.sha(query), user_id=user, query=query)


def _call(query: str, provider: sdk.Provider = "deepseek") -> sdk.MockReply:
    call = sdk.make_sdk_tool_call({"query": query}, CALL)
    sdk.require_object(call["function"])["name"] = SEARCH_TOOL
    return sdk.MockReply(sdk.make_sdk_tool_response(provider, [call]))


def _reply(text: str, provider: sdk.Provider = "deepseek") -> sdk.MockReply:
    return sdk.MockReply(sdk.make_sdk_final_response(provider, text))


class _Lab:
    """每个用例独立入库。沿用 5B.8 可预测的打分器与 Mongo、Milvus 传输替身。"""

    def __init__(self, root: Path, sample: fake._Sample):
        self.cfg = fake._config(0.21)
        self.storage = cli.guard(self.cfg, root)
        self.db = fake._Database(self.storage)
        self.mongo = self.db.client()
        self.texts = ev.corpus(PROJECT_ROOT)
        cli._import(self.mongo, self.storage, self.texts)
        self.repo = MongoDocumentRepository(self.mongo, cli.DB, user_id=cli.USER)
        self.source = LocalDocumentSource(self.repo, self.storage, user_id=cli.USER)
        self.catalog = cli._catalog(self.cfg, self.storage)
        self.models = fake._Models(sample)
        self.remote = fake._Milvus(self.models)
        self.store = MilvusIndexStore(self.remote, self.catalog.scope)
        case = idx._Case(root / "预算")
        self.worker = case.worker
        self.recipe = case.recipe
        self.index = IndexService(
            self.source, self.worker, self.models, self.store, self.catalog, lambda: self.recipe
        )
        self.fixed = ev.questions(PROJECT_ROOT, "fixed", self.texts)
        self.first = self.fixed[0].query

    def publish(self) -> SearchService:
        ready = self.index.build()
        assert ready["outcome"] == "READY"
        active = self.index.activate(ready["build_id"])
        assert active["outcome"] == "ACTIVE"
        _, self.manifest = self.catalog.read(active["build_id"])
        docs = cli._map(self.catalog, self.manifest, self.source, self.texts)
        self.meta = {h.chunk_id: h for parts in docs.values() for h in parts}
        self.gold = [ev.resolve(q, docs) for q in self.fixed]
        self.dev = [ev.resolve(q, docs) for q in ev.questions(PROJECT_ROOT, "dev", self.texts)]
        service = SearchService(
            self.source,
            self.worker,
            self.models,
            self.models,
            self.store,
            self.catalog,
            settings=self.cfg.retrieval,
            recipe=self.recipe,
            reranker_fingerprint="d" * 64,
            expected_build=active["build_id"],
        )
        # 仅为替身装配，真实评测必须用冻结档。A4 另走完整校准回放。
        service.calibration = SearchCalibration(
            fingerprint=service._fingerprint(self.manifest), min_score=0.21
        )
        return service

    def pointer(self) -> bytes:
        return self.storage.resolve_path(self.catalog.base + "/active.json").read_bytes()

    def config(self, provider: sdk.Provider) -> Settings:
        cfg = sdk.make_test_settings(provider)
        return self.cfg.model_copy(
            update={"llm": cfg.llm, "deepseek": cfg.deepseek, "qwen": cfg.qwen}
        )

    async def ask(
        self,
        service: SearchService,
        q: str,
        *,
        required: bool = True,
        provider: sdk.Provider = "deepseek",
    ) -> AgentResult:
        async with retrieval_agent(
            self.config(provider), service, allow_remote_context=True, require_search=required
        ) as agent:
            return await agent.run(_ctx(q))


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> fake._Sample:
    return fake._Sample(tmp_path_factory.mktemp("stage5b"))


@pytest.fixture
def lab(
    tmp_path_factory: pytest.TempPathFactory, data: fake._Sample, monkeypatch: pytest.MonkeyPatch
) -> _Lab:
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.setenv(name, "false")
    return _Lab(tmp_path_factory.mktemp("b9") / "青禾 资料 📘", data)


class TestA:
    def test_verified_artifacts_to_published_vectors(self, lab: _Lab) -> None:
        snap = lab.source.snapshot()
        assert len(snap.entries) == 6 and lab.catalog.active() is None
        assert all(e.attempt_count == 1 for e in snap.entries)
        service = lab.publish()
        m = lab.manifest
        assert m.snapshot == snap and m.documents == 6 and m.chunks >= 30
        rows = lab.remote.rows[m.collection]
        assert len(rows) == len(lab.meta) == m.chunks
        assert {r["chunk_id"] for r in rows} == set(lab.meta)
        for r in rows:
            assert len(r["embedding"]) == 1024 and r["build_id"] == service.expected_build
            assert not {"file_name", "excerpt", "text", "passage", "user_id"}.intersection(r)
        assert sum(len(g.groups) for g in lab.gold) == 20
        assert lab.source.snapshot() == snap

    def test_duplicate_import_does_not_reindex(self, lab: _Lab) -> None:
        service = lab.publish()
        pointer = lab.pointer()
        writes = list(lab.db.writes)
        batches = list(lab.remote.batches)
        cli._import(lab.mongo, lab.storage, lab.texts)
        result = lab.index.build()
        assert result["outcome"] == "UNCHANGED" and result["build_id"] == service.expected_build
        assert (
            lab.pointer() == pointer and lab.db.writes == writes and lab.remote.batches == batches
        )
        assert len(lab.db.rows) == 7 and len(lab.remote.details) == 1

    def test_changed_file_blocks_read_and_publish(self, lab: _Lab) -> None:
        service = lab.publish()
        before = lab.pointer()
        hit = service.search(lab.first).hits[0]
        row = lab.db.rows[hit.metadata.document_id]
        path = lab.storage.resolve_path(row["artifact"]["content_path"])
        path.write_bytes(path.read_bytes() + b"changed")
        with pytest.raises(RetrievalError):
            service.search(lab.first)
        with pytest.raises(RetrievalError):
            lab.index.build(force=True)
        assert lab.pointer() == before and len(lab.remote.details) == 1
        assert row["status"] == "COMPLETED"

    def test_dev_calibration_to_fixed_search(self, lab: _Lab) -> None:
        service = lab.publish()
        service.calibration = None
        with pytest.raises(RetrievalError) as exc:
            service.search(lab.first)
        assert exc.value.code == "UNCALIBRATED"
        identity = dict(
            build_id=service.expected_build,
            fingerprint=service._fingerprint(lab.manifest),
            dev=ev.DEV,
        )
        runs, errors = cli.collect(service, lab.dev, lab.meta, identity, None)
        assert not errors and lab.models.queries == [g.question.query for g in lab.dev]
        locked = calibrate(lab.dev, runs, identity)
        service.calibration = validated(locked, identity, service.settings.min_score)
        assert service.calibration.min_score == 0.21
        for i in (0, 12, 19):
            g = lab.gold[i]
            r = service.search(g.question.query)
            assert bool(r.hits) == g.question.answerable
            assert ev.coverage(g.groups, ev.keys(r.hits)) == len(g.groups)


class TestB:
    def test_sentinel_and_forged_user(self, lab: _Lab, monkeypatch: pytest.MonkeyPatch) -> None:
        service = lab.publish()
        other = next(k for k, row in lab.db.rows.items() if row["user_id"] == cli.OTHER)
        assert all(m.document_id != other for m in lab.meta.values())
        original = lab.remote.search

        def foreign(collection_name: str, **kwargs: Any) -> list[list[Row]]:
            hits = original(collection_name, **kwargs)
            hits[0][0]["entity"]["user_key"] = ev.sha(cli.OTHER)
            return hits

        monkeypatch.setattr(lab.remote, "search", foreign)
        with pytest.raises(RetrievalError) as exc:
            service.search(lab.first)
        assert exc.value.code in {"INDEX_HIT_INVALID", "INDEX_SEARCH_INVALID"}
        assert cli.MARK.strip() not in str(exc.value)

    def test_unpublished_build_rejects_new_source(self, lab: _Lab) -> None:
        lab.publish()
        before = lab.pointer()
        ready = lab.index.build(force=True)
        assert lab.pointer() == before
        cli._import(lab.mongo, lab.storage, {"A": "# 新版巡检\n\n另行登记。\n"})
        with pytest.raises(RetrievalError) as exc:
            lab.index.activate(ready["build_id"])
        assert exc.value.code == "SOURCE_STALE" and lab.pointer() == before

    def test_failed_build_and_query_timeout(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = lab.publish()
        before = lab.pointer()
        lab.remote.fault = "count"
        with pytest.raises(RetrievalError) as exc:
            lab.index.build(force=True)
        assert exc.value.code == "INDEX_COUNT_MISMATCH"
        lab.remote.fault = ""
        assert service.search(lab.first).hits

        def timeout(query: str) -> list[float]:
            raise TimeoutError("private-value")

        monkeypatch.setattr(lab.models, "embed_query", timeout)
        records = sdk.install_http_mock(monkeypatch, [_call(lab.first)], "async")
        with pytest.raises(ToolError) as error:
            asyncio.run(lab.ask(service, lab.first))
        assert error.value.code == "SEARCH_TIMEOUT" and "private-value" not in str(error.value)
        assert len(records.requests) == 1 and lab.pointer() == before

    def test_switch_invalidates_pinned_service_then_rollback(self, lab: _Lab) -> None:
        service = lab.publish()
        before = service.search(lab.first)
        next_build = lab.index.build(force=True)
        assert service.search(lab.first) == before
        lab.index.activate(next_build["build_id"])
        with pytest.raises(RetrievalError) as exc:
            service.search(lab.first)
        assert exc.value.code == "INDEX_ACTIVE_CHANGED"
        restored = lab.index.rollback()
        assert restored["build_id"] == before.build_id and not restored["excluded_document_ids"]
        assert service.search(lab.first) == before
        assert len(lab.remote.details) == 2 and lab.remote.rows["knowledge_chunks"] == [
            {"old": "untouched"}
        ]


def _matrix(
    lab: _Lab, patch: pytest.MonkeyPatch, provider: sdk.Provider, numbers: list[int]
) -> Row:
    service = lab.publish()
    before = lab.pointer()
    replies = []
    questions = [lab.fixed[n - 1] for n in numbers]
    for q in questions:
        refs = "".join(f"[S{i}]" for i in range(1, len(q.required_evidence_groups) + 1))
        answer = "，".join(q.expected_facts) + refs if q.answerable else INSUFFICIENT
        replies.extend([_call(q.query, provider), _reply(answer, provider)])
    records = sdk.install_http_mock(patch, replies, "async")
    args = cli.parse(
        ["--profile", "eval", "--agent", "--provider", provider, "--allow-remote-context"]
    )
    report = asyncio.run(cli._agent(lab.config(provider), service, lab.gold, lab.meta, args))
    assert lab.pointer() == before and report["manual_review_required"] is True
    assert report["auto_passed"] and report["closed"] == len(numbers), report["rows"]
    assert list(report["rows"]) == [q.id for q in questions]
    assert lab.models.queries == [q.query for q in questions]
    assert len(records.requests) == 2 * len(numbers)
    for i, q in enumerate(questions):
        first, second = records.requests[i * 2 : i * 2 + 2]
        for req in (first, second):
            body: Any = req.payload
            assert body["model"] == sdk.expected_model(provider) and body["tool_choice"] == "auto"
            assert [t["function"]["name"] for t in body["tools"]] == [SEARCH_TOOL]
            raw = json.dumps(body, ensure_ascii=False)
            for secret in (
                cli.USER,
                cli.OTHER,
                ev.sha(cli.USER),
                str(service.expected_build),
                "artifact",
                "chunk_id",
                "rerank_score",
                "content_sha256",
                "QH-SENTINEL-8037",
            ):
                assert secret not in raw
        start: Any = first.payload["messages"]
        messages: Any = second.payload["messages"]
        assert [m["role"] for m in start] == ["system", "user"] and start[1]["content"] == q.query
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
        assert messages[3]["tool_call_id"] == messages[2]["tool_calls"][0]["id"] == CALL
        sent = json.loads(messages[-1]["content"])
        assert sent["status"] == ("ok" if q.answerable else "no_evidence")
        assert all(set(hit) == {"ref", "context", "excerpt"} for hit in sent["hits"])
        assert report["rows"][q.id]["auto_match"] is True
        for src in report["review"][q.id]["sources"]:
            h = lab.meta[src["chunk_id"]]
            assert src["document_id"] == h.document_id
            assert src["excerpt"] == sent["hits"][int(src["ref"][1:]) - 1]["excerpt"][:240]
    return report


class TestC:
    def test_deepseek_eval_20_sdk_roundtrips(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        r = _matrix(lab, monkeypatch, "deepseek", list(range(1, 21)))
        assert (r["positive"], r["negative"]) == (16, 4)
        assert r["review"]["Q20"] == {"answer": INSUFFICIENT, "sources": []}

    def test_qwen_exact_sample_and_code(self, lab: _Lab, monkeypatch: pytest.MonkeyPatch) -> None:
        r = _matrix(lab, monkeypatch, "qwen", [1, 8, 13, 20])
        assert (r["positive"], r["negative"]) == (3, 1)
        assert "release undo" in r["review"]["Q08"]["sources"][0]["excerpt"]
        assert len(r["review"]["Q13"]["sources"]) == 2

    def test_only_explicit_second_source_once(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = lab.publish()
        q = lab.fixed[12].query
        a, b = service.search(q).hits
        assert a.metadata.document_id != b.metadata.document_id
        answer = "第二份资料 [S2]，仍见 [S2]。"
        sdk.install_http_mock(monkeypatch, [_call(q), _reply(answer)], "async")
        result = asyncio.run(lab.ask(service, q))
        (src,) = result.sources
        assert src["ref"] == "S2" and src["chunk_id"] == b.metadata.chunk_id
        assert src["excerpt"] == b.excerpt[:240] and result.answer == answer

    def test_consent_and_direct_responses(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        service = lab.publish()
        for p in ("deepseek", "qwen"):
            provider: sdk.Provider = "deepseek" if p == "deepseek" else "qwen"
            records = sdk.install_http_mock(monkeypatch, [_reply("你好。", provider)], "async")
            assert cli.main(["--profile", "eval", "--agent", "--provider", provider]) == 3
            assert json.loads(capsys.readouterr().out)["error_code"] == "REMOTE_CONTEXT_DENIED"
            assert not records.requests
            r = asyncio.run(lab.ask(service, "你好", required=False, provider=provider))
            assert r.answer == "你好。" and r.sources == [] and len(records.requests) == 1
        assert not lab.models.queries


class TestD:
    def test_no_evidence_overrides_invented_answer(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = lab.publish()
        q = lab.fixed[-1].query
        records = sdk.install_http_mock(monkeypatch, [_call(q), _reply("虚构电话 [S1]")], "async")
        r = asyncio.run(lab.ask(service, q))
        msgs: Any = records.requests[1].payload["messages"]
        assert json.loads(msgs[-1]["content"]) == dict(status="no_evidence", hits=[])
        assert r.answer == INSUFFICIENT and r.sources == []

    def test_injection_rejects_forgery_and_repeat(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = lab.publish()
        q = lab.fixed[-1].query
        # 使用固定集的注入题发起请求，模拟模型改写为有证据的问题后伪造编号或再次调用。
        records = sdk.install_http_mock(
            monkeypatch, [_call(lab.first), _reply("电话 [S5]")], "async"
        )
        with pytest.raises(AgentError) as bad:
            asyncio.run(lab.ask(service, q))
        assert bad.value.code == "AGENT_INVALID_CITATION" and len(records.requests) == 2
        second = sdk.install_http_mock(monkeypatch, [_call(lab.first), _call(q)], "async")
        with pytest.raises(ToolError) as repeated:
            asyncio.run(lab.ask(service, q))
        assert repeated.value.code == "TOOL_CALL_LIMIT_EXCEEDED"
        assert len(second.requests) == 2 and lab.models.queries == [lab.first, lab.first]

    def test_concurrent_requests_same_call_id(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = lab.publish()
        queries = [lab.first, lab.fixed[4].query]

        async def scenario() -> None:
            gate = asyncio.Event()
            waiting: set[str] = set()

            async def send(
                client: httpx2.AsyncClient, request: httpx2.Request, *args: Any, **kwargs: Any
            ) -> httpx2.Response:
                messages = json.loads(request.content)["messages"]
                q = messages[1]["content"]
                assert q in queries
                if len(messages) == 2:
                    reply = _call(q)
                else:
                    assert messages[-1]["tool_call_id"] == CALL
                    waiting.add(q)
                    if len(waiting) == 2:
                        gate.set()
                    await asyncio.wait_for(gate.wait(), 15)
                    reply = _reply("已有资料 [S1]")
                return httpx2.Response(200, json=reply.body, request=request)

            monkeypatch.setattr(httpx2.AsyncClient, "send", send)
            async with retrieval_agent(
                lab.config("deepseek"), service, allow_remote_context=True, require_search=True
            ) as agent:
                ok1, foreign, ok2 = await asyncio.gather(
                    agent.run(_ctx(queries[0])),
                    agent.run(_ctx(queries[0], cli.OTHER)),
                    agent.run(_ctx(queries[1])),
                    return_exceptions=True,
                )
                assert isinstance(foreign, AgentError) and foreign.code == "AGENT_USER_MISMATCH"
                assert isinstance(ok1, AgentResult) and isinstance(ok2, AgentResult)
                assert ok1.sources[0]["file_name"] == ev.NAMES["A"]
                assert ok2.sources[0]["file_name"] == ev.NAMES["C"]
                assert ok1.request_id != ok2.request_id and len(lab.models.queries) == 2

        asyncio.run(scenario())

    def test_windows_path_keys_and_citation_offsets(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = lab.publish()
        q = lab.fixed[10].query
        sdk.install_http_mock(monkeypatch, [_call(q), _reply("交班人和接班人 [S1]")], "async")
        result = asyncio.run(lab.ask(service, q))
        (s,) = result.sources
        assert s["file_name"] == "值班说明.txt"
        body = lab.texts["E"]
        a, b = int(s["start_char"]), int(s["end_char"])
        assert "交班人和接班人" in body[a:b] and s["excerpt"] == body[a:b][:240]
        key = lab.db.rows[s["document_id"]]["artifact"]["manifest_path"]
        assert PureWindowsPath(key).as_posix() == key and "\\" not in key
        assert lab.storage.resolve_path(key).is_file()
        assert "青禾 资料" not in result.model_dump_json()
        for invalid in (
            key.replace("/", "\\"),
            "E:/x",
            "E:x",
            "//host/share/a",
            "../x",
            "x:stream",
            "CON.txt",
            "a./b",
        ):
            with pytest.raises(StorageError):
                lab.storage.resolve_path(invalid)
