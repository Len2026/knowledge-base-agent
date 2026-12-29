"""离线检查请求、预算、响应边界与真实 SDK 序列化。"""

import asyncio
import json
import socket
from pathlib import Path
from typing import Literal

import httpx
import httpx2
import pytest
from langchain_core.messages import HumanMessage
from pydantic import SecretStr

from knowledge_base_agent.config.settings import (
    DeepSeekSettings,
    LLMSettings,
    QwenSettings,
    Settings,
    TavilySettings,
    load_settings,
)
from knowledge_base_agent.core.exceptions import ToolError
from knowledge_base_agent.integrations.web_search import port
from knowledge_base_agent.integrations.web_search.port import WebGrant, WebPermit
from knowledge_base_agent.integrations.web_search.tavily import TavilySearch
from knowledge_base_agent.llm.factory import create_chat_model
from knowledge_base_agent.tools.web_schema import web_definition

_QUERY = "Python 任务组如何等待？"
_KEY = "synthetic-secret-value"
_SETTINGS = TavilySettings(api_key=SecretStr(_KEY))
_HIT = {
    "title": " Example  title ",
    "url": "https://Docs.Example.org:443/a#frag",
    "content": "First\nsentence",
    "raw_content": "private",
}


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def reject(*args: object, **kwargs: object) -> None:
        pytest.fail("不允许真实网络")

    # Windows 的 asyncio 使用回环 socketpair 唤醒事件循环，在 HTTP 传输层禁网。
    for module in (httpx, httpx2):
        monkeypatch.setattr(module.AsyncHTTPTransport, "handle_async_request", reject)
        monkeypatch.setattr(module.HTTPTransport, "handle_request", reject)
    monkeypatch.setattr(socket, "getaddrinfo", reject)
    monkeypatch.setattr(port, "_tracing_v2_is_enabled", lambda: False)
    for key in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
        monkeypatch.setenv(key, "false")


def _permit(remaining: float = 180) -> WebPermit:
    grant = WebGrant.issue(
        user_id="u",
        session_id="s",
        request_id="r",
        query=_QUERY,
        allow_remote_context=True,
        allow_web_search=True,
    )
    return WebPermit(
        grant, run_id="run", query=_QUERY, deadline=asyncio.get_running_loop().time() + remaining
    )


def _adapter(transport: httpx.AsyncBaseTransport) -> TavilySearch:
    return TavilySearch(
        _SETTINGS, allow_web_search=True, allow_remote_context=True, transport=transport
    )


def test_config_is_inert_and_redacted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / "test.env"
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert not load_settings(env).tavily.api_key.get_secret_value()
    env.write_text("TAVILY_API_KEY=from-file", encoding="utf-8")
    assert load_settings(env).tavily.api_key.get_secret_value() == "from-file"
    monkeypatch.setenv("TAVILY_API_KEY", _KEY)
    settings = load_settings(env)
    assert settings.tavily.api_key.get_secret_value() == _KEY
    assert _KEY not in repr(settings) + settings.model_dump_json()

    def fail_pool(*args: object, **kwargs: object) -> None:
        pytest.fail("禁用时不能创建连接池")

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", fail_pool)
    for model, remote, web in [
        (_SETTINGS, False, True),
        (_SETTINGS, True, False),
        (TavilySettings(), True, True),
        (TavilySettings(api_key=SecretStr("a\nb")), True, True),
    ]:
        with pytest.raises(ToolError) as error:
            TavilySearch(model, allow_remote_context=remote, allow_web_search=web)
        assert error.value.code == "WEB_SEARCH_NOT_READY"


def test_fixed_request_filtering_and_no_cookies(caplog: pytest.LogCaptureFixture) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"Set-Cookie": "private=yes"},
            json={
                "answer": "private",
                "results": [
                    None,
                    _HIT,
                    {**_HIT, "title": "duplicate", "url": "https://docs.example.org/a"},
                    {"title": "bad"},
                ],
            },
        )

    async def exercise() -> None:
        provider = _adapter(httpx.MockTransport(handler))
        try:
            for _ in range(2):
                permit = _permit()
                rows = await provider.search(permit, "run")
                assert len(rows) == 1
                assert (rows[0].url, rows[0].title, rows[0].excerpt) == (
                    "https://docs.example.org/a",
                    "Example title",
                    "First sentence",
                )
                assert "private" not in repr(rows)
                with pytest.raises(ToolError):
                    await provider.search(permit, "run")
        finally:
            await provider.aclose()

    asyncio.run(exercise())
    assert len(requests) == 2
    for req in requests:
        assert str(req.url) == "https://api.tavily.com/search" and req.method == "POST"
        assert req.headers["authorization"] == "Bearer " + _KEY
        assert "cookie" not in req.headers and req.headers["accept-encoding"] == "identity"
        assert req.extensions["timeout"]["connect"] == 3.0
        assert json.loads(req.content) == dict(
            query=_QUERY,
            topic="general",
            search_depth="basic",
            max_results=5,
            auto_parameters=False,
            include_answer=False,
            include_raw_content=False,
            include_images=False,
        )
    assert all(s not in caplog.text for s in (_QUERY, _KEY, "private"))


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (302, "WEB_SEARCH_INVALID_RESPONSE"),
        (401, "WEB_SEARCH_UNAVAILABLE"),
        (429, "WEB_SEARCH_RATE_LIMIT"),
        (503, "WEB_SEARCH_UNAVAILABLE"),
        (504, "WEB_SEARCH_TIMEOUT"),
    ],
)
def test_status_no_redirect_or_retry(status: int, code: str) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(status, text=_KEY, headers={"Location": "https://other.example.org/"})

    async def exercise() -> None:
        provider = _adapter(httpx.MockTransport(handler))
        try:
            with pytest.raises(ToolError) as error:
                await provider.search(_permit(), "run")
            assert error.value.code == code and _KEY not in str(error.value)
        finally:
            await provider.aclose()

    asyncio.run(exercise())
    assert seen == ["https://api.tavily.com/search"]


@pytest.mark.parametrize(
    "payload",
    [
        b"{}",
        b'{"results":null}',
        b'{"results":[],"results":[]}',
        b'{"error":"failed","results":[]}',
        b'{"results":[null]}',
        b'{"results":[1,2,3,4,5,6]}',
        b"\xff",
        b'{"results":[]}' + b" " * 524288,
    ],
)
def test_invalid_is_not_empty(payload: bytes) -> None:
    async def exercise() -> None:
        provider = _adapter(
            httpx.MockTransport(
                lambda _: httpx.Response(
                    200, content=payload, headers={"Content-Type": "application/json"}
                )
            )
        )
        try:
            with pytest.raises(ToolError) as error:
                await provider.search(_permit(), "run")
            assert error.value.code == "WEB_SEARCH_INVALID_RESPONSE"
        finally:
            await provider.aclose()

    asyncio.run(exercise())


def test_expired_invalid_run_closed_tracing_and_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[bool] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(True)
        return httpx.Response(200, json={"results": []})

    async def exercise() -> None:
        provider = _adapter(httpx.MockTransport(handler))
        try:
            closed = _permit()
            closed.close()
            for permit, run in [(closed, "run"), (_permit(-1), "run"), (_permit(), "other")]:
                with pytest.raises(ToolError):
                    await provider.search(permit, run)
            with monkeypatch.context() as patch:
                patch.setattr(port, "_tracing_v2_is_enabled", lambda: True)
                with pytest.raises(ToolError) as error:
                    await provider.search(_permit(), "run")
                assert error.value.code == "AGENT_TRACING_ENABLED"
            assert not sent
            assert await provider.search(_permit(), "run") == ()
        finally:
            await provider.aclose()

    asyncio.run(exercise())
    assert len(sent) == 1


@pytest.mark.parametrize("action", ["cancel", "timeout", "overflow"])
def test_close_stream(action: str) -> None:
    async def exercise() -> None:
        from collections.abc import AsyncIterator

        entered = asyncio.Event()

        class Body(httpx.AsyncByteStream):
            closed = False

            async def __aiter__(self) -> AsyncIterator[bytes]:
                entered.set()
                if action == "overflow":
                    yield b" " * 524288
                    yield b"!"
                    pytest.fail("收到超限数据后仍继续读取")
                await asyncio.Event().wait()

            async def aclose(self) -> None:
                self.closed = True

        stream = Body()
        provider = _adapter(
            httpx.MockTransport(
                lambda _: httpx.Response(
                    200, stream=stream, headers={"content-type": "application/json"}
                )
            )
        )
        try:
            task = asyncio.create_task(
                provider.search(_permit(0.2 if action == "timeout" else 180), "run")
            )
            await asyncio.wait_for(entered.wait(), 2)
            if action == "cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                with pytest.raises(ToolError) as error:
                    await asyncio.wait_for(task, 2)
                assert error.value.code == (
                    "WEB_SEARCH_TIMEOUT" if action == "timeout" else "WEB_SEARCH_INVALID_RESPONSE"
                )
            assert stream.closed
        finally:
            await provider.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("provider", ["deepseek", "qwen"])
def test_sdk_empty_schema(
    provider: Literal["deepseek", "qwen"], monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies: list[dict[str, object]] = []

    async def capture(
        self: httpx2.AsyncClient, request: httpx2.Request, *args: object, **kwargs: object
    ) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200,
            request=request,
            json={
                "id": "synthetic",
                "model": "fixture",
                "object": "chat.completion",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "id": "fake",
                                    "function": {"name": "web_search", "arguments": "{}"},
                                }
                            ],
                        },
                    }
                ],
            },
        )

    monkeypatch.setattr(httpx2.AsyncClient, "send", capture)

    async def unused() -> object:
        pytest.fail("探针不能执行工具")

    async def exercise() -> None:
        cfg = Settings(
            llm=LLMSettings(provider=provider, max_retries=0),
            deepseek=DeepSeekSettings(api_key=SecretStr("fake"), base_url="https://model.invalid"),
            qwen=QwenSettings(
                api_key=SecretStr("fake"), model="qwen4-max", base_url="https://model.invalid"
            ),
        )
        raw = create_chat_model(cfg)
        try:
            tool = web_definition(unused)
            model = (
                raw.bind_tools([tool], tool_choice="web_search", reasoning_effort="none")
                if provider == "qwen"
                else raw.bind_tools([tool], tool_choice="web_search")
            )
            reply = await model.ainvoke([HumanMessage(content="synthetic")])
            assert len(reply.tool_calls) == 1 and reply.tool_calls[0]["args"] == {}
        finally:
            await raw.root_async_client.close()
            if raw.http_client is not None:
                raw.root_client.close()

    asyncio.run(exercise())
    assert len(bodies) == 1
    body = bodies[0]
    assert body["tool_choice"] == {"type": "function", "function": {"name": "web_search"}}
    tools = body["tools"]
    assert isinstance(tools, list) and len(tools) == 1
    function = tools[0]["function"]
    params = function["parameters"]
    assert function["name"] == "web_search"
    assert params["type"] == "object" and params["properties"] == {}
    assert params["additionalProperties"] is False
    if provider == "qwen":
        assert body["reasoning_effort"] == "none"
    else:
        assert body["thinking"] == {"type": "disabled"}


@pytest.mark.parametrize(
    "model,web", [(False, False), (True, False), (False, True), (1, True), (True, 1)]
)
def test_both_consents_must_be_exact_booleans(model: bool, web: bool) -> None:
    with pytest.raises(ToolError) as exc:
        WebGrant.issue(
            user_id="u",
            session_id="s",
            request_id="r",
            query=_QUERY,
            allow_remote_context=model,
            allow_web_search=web,
        )
    assert exc.value.code == ("REMOTE_CONTEXT_DENIED" if model is not True else "WEB_SEARCH_DENIED")


def test_remaining_budget_and_revocation_before_send() -> None:
    async def exercise() -> None:
        sent: list[bool] = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent.append(True)
            return httpx.Response(200, json={"results": []})

        provider = _adapter(httpx.MockTransport(handler))
        try:
            loop = asyncio.get_running_loop()
            for seconds in (1.0, 180.0):
                start = loop.time()
                _, deadline = _permit(seconds).consume("run")
                assert start + min(seconds, 10) <= deadline <= loop.time() + min(seconds, 10)
            permit = _permit()
            with pytest.raises(ToolError):
                await provider.search(permit, "run", on_start=permit.close)
            with pytest.raises(ToolError):
                WebPermit(_permit().grant, run_id="run", query="other", deadline=loop.time() + 10)
            assert not sent
        finally:
            await provider.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("scenario", ["network", "read_timeout", "content_type", "encoding"])
def test_transport_errors_are_sanitized(scenario: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if scenario == "network":
            raise httpx.ConnectError(_KEY, request=request)
        if scenario == "read_timeout":
            raise httpx.ReadTimeout(_KEY, request=request)
        response = httpx.Response(200, json={"results": []})
        if scenario == "content_type":
            response.headers["content-type"] = "text/plain"
        else:
            response.headers["content-encoding"] = "gzip"
        return response

    async def exercise() -> None:
        provider = _adapter(httpx.MockTransport(handler))
        try:
            with pytest.raises(ToolError) as exc:
                await provider.search(_permit(), "run")
            assert exc.value.code == {
                "network": "WEB_SEARCH_UNAVAILABLE",
                "read_timeout": "WEB_SEARCH_TIMEOUT",
            }.get(scenario, "WEB_SEARCH_INVALID_RESPONSE")
            assert _KEY not in str(exc.value) and _QUERY not in str(exc.value)
        finally:
            await provider.aclose()

    asyncio.run(exercise())
