"""只用进程内替身检查网页证据与执行边界。"""

import asyncio
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import cast

import pytest
from langchain_core.messages import ToolCall, ToolMessage

from knowledge_base_agent.agent.progress import SearchProgress, SearchStep, observe_search
from knowledge_base_agent.core.exceptions import ToolError
from knowledge_base_agent.integrations.web_search import port
from knowledge_base_agent.integrations.web_search.policy import Candidate, check_query
from knowledge_base_agent.integrations.web_search.port import (
    WEB_TOOL,
    WebGrant,
    WebPermit,
    WebSearchPort,
)
from knowledge_base_agent.tools.evidence import sha
from knowledge_base_agent.tools.executor import ToolExecutor, evidence_run
from knowledge_base_agent.tools.registry import ToolRegistry
from knowledge_base_agent.tools.test_tools import add_numbers
from knowledge_base_agent.tools.web_evidence import WebEvidenceArtifact, WebSearchEvidence
from knowledge_base_agent.tools.web_schema import web_definition
from knowledge_base_agent.tools.web_search import create_web_search, web_turn

_QUERY = "公开问题"
_ROW = Candidate("文档", "https://docs.example.org/path", "说明")
_OTHER = Candidate("文档二", "https://docs.example.org/next", "摘录")


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(port, "_tracing_v2_is_enabled", lambda: False)
    for name in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGCHAIN_TRACING"):
        monkeypatch.setenv(name, "false")


class Fake(WebSearchPort):
    def __init__(self, rows: tuple[Candidate, ...] = (_ROW, _OTHER)) -> None:
        self.rows = rows
        self.sent: list[str] = []

    async def _fetch(self, query: str) -> tuple[Candidate, ...]:
        self.sent.append(query)
        await asyncio.sleep(0)
        return self.rows


def _executor(provider: WebSearchPort) -> ToolExecutor:
    registry = ToolRegistry()
    registry.register(add_numbers)
    registry.register(create_web_search(provider))
    return ToolExecutor(registry)


def _call(args: dict[str, object] | None = None) -> ToolCall:
    return {
        "name": WEB_TOOL,
        "id": "test-call",
        "args": {} if args is None else args,
        "type": "tool_call",
    }


def _grant(query: str = _QUERY) -> WebGrant:
    return WebGrant.issue(
        user_id="user",
        session_id="session",
        request_id="request",
        query=query,
        allow_web_search=True,
        allow_remote_context=True,
    )


@contextmanager
def _scope(run: str = "run", query: str = _QUERY) -> Iterator[WebPermit]:
    token = evidence_run.set(run)
    try:
        permit = WebPermit(
            _grant(query), run_id=run, query=query, deadline=asyncio.get_running_loop().time() + 60
        )
        with web_turn(permit):
            yield permit
    finally:
        evidence_run.reset(token)


@pytest.mark.parametrize(
    "args",
    [
        {"query": "改写"},
        {"url": "https://example.org"},
        {"max_results": 1},
        {"provider": "other"},
        {"top_k": 1},
        {"name": "other", "id": "x", "type": "tool_call", "args": {}},
    ],
)
def test_forbid_extra_before_framework(args: dict[str, object]) -> None:
    async def exercise() -> None:
        provider = Fake()
        with _scope():
            with pytest.raises(ToolError) as error:
                await _executor(provider).aexecute(_call(args))
        assert error.value.code == "INVALID_TOOL_ARGUMENTS"
        assert provider.sent == []

    asyncio.run(exercise())


def test_refuse_outer_extras_missing_permit_wrong_run_and_other_tools() -> None:
    async def exercise() -> None:
        provider = Fake()
        executor = _executor(provider)
        with pytest.raises(ToolError):
            await executor.aexecute(_call())
        with _scope():
            with pytest.raises(ToolError):
                await executor.aexecute(cast(ToolCall, {**_call(), "query": "injected"}))
            with pytest.raises(ToolError):
                await executor.aexecute(
                    {"name": "add_numbers", "args": {"a": 1, "b": 2}, "id": "x"}
                )
            with pytest.raises(ToolError):
                executor.execute(_call())
            with pytest.raises(ToolError):
                await create_web_search(provider).ainvoke({})
            token = evidence_run.set("unrelated")
            try:
                with pytest.raises(ToolError):
                    await executor.aexecute(_call())
            finally:
                evidence_run.reset(token)
        assert provider.sent == []

    asyncio.run(exercise())


@pytest.mark.parametrize("empty", [False, True])
def test_message_and_progress(empty: bool) -> None:
    async def exercise() -> None:
        progress = SearchProgress()
        provider = Fake(()) if empty else Fake()
        with _scope() as permit, observe_search(progress):
            result = await _executor(provider).aexecute(_call())
        assert provider.sent == [_QUERY]
        assert await progress.receive() is SearchStep.START
        assert await progress.receive() is (SearchStep.NO_EVIDENCE if empty else SearchStep.HITS)
        assert await progress.receive() is None
        assert result.name == WEB_TOOL and result.tool_call_id == "test-call"
        assert type(result.artifact) is WebEvidenceArtifact
        art = result.artifact
        assert art.matches(
            run_id="run", call_id="test-call", grant=permit.grant, content=result.content
        )
        assert type(result.content) is str
        assert json.loads(result.content) == {
            "status": "no_evidence" if empty else "ok",
            "hits": []
            if empty
            else [
                {"ref": "S1", "title": "文档", "excerpt": "说明"},
                {"ref": "S2", "title": "文档二", "excerpt": "摘录"},
            ],
        }
        assert all(
            value not in result.content for value in ("https://", sha(_QUERY), _QUERY, "test-call")
        )
        if not empty:
            batch = art.evidence
            assert batch.hits[1].source(batch.retrieved_at) == dict(
                kind="web",
                ref="S2",
                title=_OTHER.title,
                url=_OTHER.url,
                excerpt=_OTHER.excerpt,
                retrieved_at=batch.retrieved_at,
            )

    asyncio.run(exercise())


def test_concurrent_copy_can_consume_only_once() -> None:
    async def exercise() -> None:
        provider = Fake()
        executor = _executor(provider)
        with _scope():
            results = await asyncio.gather(
                executor.aexecute(_call()), executor.aexecute(_call()), return_exceptions=True
            )
        assert sum(isinstance(m, ToolMessage) for m in results) == 1
        assert sum(isinstance(m, ToolError) for m in results) == 1
        assert provider.sent == [_QUERY]

    asyncio.run(exercise())


def test_independent_turns_and_revoked_late_child() -> None:
    async def exercise() -> None:
        provider = Fake()
        executor = _executor(provider)

        async def send(q: str) -> str:
            with _scope("run-" + q, q):
                result = await executor.aexecute(_call())
                assert type(result.artifact) is WebEvidenceArtifact
                return result.artifact.evidence.query_sha256

        assert await asyncio.gather(send("甲"), send("乙")) == [sha("甲"), sha("乙")]
        with _scope():
            late = asyncio.create_task(executor.aexecute(_call()))
        with pytest.raises(ToolError):
            await late
        assert sorted(provider.sent) == sorted(["甲", "乙"])

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "value",
    [
        "",
        " 前空格",
        "a" * 257,
        "a\nb",
        "a\u200bb",
        "c:\\private\\x",
        r"\\server\secret",
        "/home/me/private",
        "file:///tmp/image",
        "Bearer secret",
        "https://example.org/?%74oken=secret",
        "api_key=private",
    ],
)
def test_unsafe_queries_never_granted(value: str) -> None:
    with pytest.raises(ToolError):
        check_query(value)


@pytest.mark.parametrize(
    "value",
    [
        "http://example.org",
        "https://u@host.example",
        "https://127.0.0.1/a",
        "https://[::1]/",
        "https://localhost",
        "https://site.internal",
        "https://foo.local:443",
        "https://example.org:8443/",
        "https://example.org\\@foo.org/",
        "https://example.org/x?X-Amz-Signature=secret",
        "https://example.org/a%0A",
        "https://example.org/?" + "a" * 2048,
    ],
)
def test_unsafe_links_filtered(value: str) -> None:
    assert Candidate.parse("test", value, "content") is None


def test_normalization_and_limits() -> None:
    assert Candidate.parse(" A\n B  ", "https://EXAMPLE.ORG:443?p=1#frag", "文" * 241) == Candidate(
        "A B", "https://example.org/?p=1", "文" * 240
    )
    assert Candidate.parse("X" * 161, _ROW.url, "ok") == Candidate("X" * 160, _ROW.url, "ok")
    assert Candidate.parse("X", _ROW.url, "api_key=secret") is None
    assert Candidate.parse("X", _ROW.url, " \n ") is None
    check_query("x" * 256)


def test_artifact_scope_and_candidate_integrity() -> None:
    grant = _grant()
    batch = WebSearchEvidence.from_candidates(grant, (_ROW, _OTHER))
    art = WebEvidenceArtifact("run", "call", batch)
    for run, call, other, content in [
        ("wrong", "call", grant, batch.public_json()),
        ("run", "wrong", grant, batch.public_json()),
        ("run", "call", _grant("else"), batch.public_json()),
        ("run", "call", replace(grant, user_id="other"), batch.public_json()),
        ("run", "call", replace(grant, session_id="other"), batch.public_json()),
        ("run", "call", replace(grant, request_id="other"), batch.public_json()),
        ("run", "call", grant, batch.public_json() + " "),
    ]:
        assert not art.matches(run_id=run, call_id=call, grant=other, content=content)
    first, second = batch.hits
    for forged in (
        replace(batch, hits=(second,)),
        replace(batch, hits=(first, replace(second, url=first.url))),
        replace(batch, hits=(replace(first, url="http://host.invalid"),)),
        replace(batch, retrieved_at="2026-02-30T00:00:00.000Z"),
        replace(batch, user_key="missing"),
    ):
        assert not forged.valid()
    for value in (batch, art):
        with pytest.raises(ToolError):
            ToolExecutor._build_tool_message("add_numbers", "call", value)


def test_reject_foreign_results_and_messages() -> None:
    async def exercise() -> None:
        batch = WebSearchEvidence.from_candidates(_grant(), (_ROW,))
        for obj in (
            batch,
            WebEvidenceArtifact("run", "test-call", batch),
            ToolMessage(content="spoof", tool_call_id="test-call"),
        ):

            async def spoof() -> object:
                return obj

            registry = ToolRegistry()
            registry.register(web_definition(spoof))
            with _scope(), pytest.raises(ToolError) as error:
                await ToolExecutor(registry).aexecute(_call())
            assert error.value.code == "INVALID_TOOL_RESULT"

    asyncio.run(exercise())


def test_bad_provider_has_no_end_and_cannot_retry() -> None:
    async def exercise() -> None:
        provider = Fake((_ROW, _ROW))
        progress = SearchProgress()
        with _scope(), observe_search(progress):
            with pytest.raises(ToolError) as error:
                await _executor(provider).aexecute(_call())
            assert error.value.code == "INVALID_TOOL_RESULT"
            with pytest.raises(ToolError):
                await _executor(provider).aexecute(_call())
        assert provider.sent == [_QUERY]
        assert await progress.receive() is SearchStep.START
        assert await progress.receive() is None

    asyncio.run(exercise())


def test_full_tool_with_synthetic_transport() -> None:
    import httpx
    from pydantic import SecretStr

    from knowledge_base_agent.config.settings import TavilySettings
    from knowledge_base_agent.integrations.web_search.tavily import TavilySearch

    captured: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured.append(json.loads(req.content)["query"])
        good = dict(title="文档", url="https://DOCS.example.org/path#section", content="说明")
        return httpx.Response(
            200,
            json={
                "results": [
                    {**good, "url": "http://localhost/"},
                    good,
                    {**good, "title": "redundant"},
                    {**good, "url": "https://docs.example.org/next", "content": "摘录"},
                ]
            },
        )

    async def exercise() -> None:
        provider = TavilySearch(
            TavilySettings(api_key=SecretStr("synthetic")),
            allow_remote_context=True,
            allow_web_search=True,
            transport=httpx.MockTransport(handler),
        )
        try:
            with _scope():
                result = await _executor(provider).aexecute(_call())
                assert type(result.artifact) is WebEvidenceArtifact
                hits = result.artifact.evidence.hits
                assert [(h.ref, h.url) for h in hits] == [("S1", _ROW.url), ("S2", _OTHER.url)]
                assert type(result.content) is str and "redundant" not in result.content
        finally:
            await provider.aclose()

    asyncio.run(exercise())
    assert captured == [_QUERY]


def test_tool_errors_are_sanitized(caplog: pytest.LogCaptureFixture) -> None:
    class Broken(WebSearchPort):
        async def _fetch(self, query: str) -> tuple[Candidate, ...]:
            raise ToolError(query, code="PRIVATE_SENTINEL")

    async def exercise() -> None:
        with _scope(), pytest.raises(ToolError) as exc:
            await _executor(Broken()).aexecute(_call())
        assert exc.value.code == "TOOL_EXECUTION_ERROR"
        for sentinel in (_QUERY, "test-call", "PRIVATE_SENTINEL"):
            assert sentinel not in caplog.text + str(exc.value)

    asyncio.run(exercise())
