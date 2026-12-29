"""只查询固定 Search 端点。传输层复用连接，不接受重定向或 Cookie。"""

import json
from typing import Final

import httpx

from knowledge_base_agent.config.settings import TavilySettings
from knowledge_base_agent.core.exceptions import ToolError
from knowledge_base_agent.integrations.web_search.policy import Candidate
from knowledge_base_agent.integrations.web_search.port import WebSearchPort

_ENDPOINT: Final = "https://api.tavily.com/search"
_LIMIT: Final = 512 * 1024


def invalid_response() -> ToolError:
    return ToolError("网页搜索响应无效", code="WEB_SEARCH_INVALID_RESPONSE")


def _unavailable() -> ToolError:
    return ToolError("网页搜索暂不可用", code="WEB_SEARCH_UNAVAILABLE")


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _invalid_number(_: str) -> None:
    raise ValueError


def _parse(data: bytearray) -> tuple[Candidate, ...]:
    try:
        body = json.loads(
            data.decode("utf-8"), object_pairs_hook=_object, parse_constant=_invalid_number
        )
    except (ValueError, RecursionError):
        raise invalid_response() from None
    if type(body) is not dict or "error" in body:
        raise invalid_response()
    rows = body.get("results")
    if type(rows) is not list or len(rows) > 5:
        raise invalid_response()
    selected: dict[str, Candidate] = {}
    for row in rows:
        if type(row) is dict:
            item = Candidate.parse(row.get("title"), row.get("url"), row.get("content"))
            if item is not None:
                selected.setdefault(item.url, item)
    if rows and not selected:
        raise invalid_response()
    return tuple(selected.values())


async def _read(response: httpx.Response) -> tuple[Candidate, ...]:
    if response.status_code == 429:
        raise ToolError("网页搜索限流", code="WEB_SEARCH_RATE_LIMIT")
    if response.status_code in {408, 504}:
        raise ToolError("网页搜索超时", code="WEB_SEARCH_TIMEOUT")
    if response.status_code in {401, 403, 432, 433} or response.status_code >= 500:
        raise _unavailable()
    # 只协商 identity，拒绝意外压缩，避免在计数前展开不受控的压缩数据。
    if (
        response.status_code != 200
        or response.headers.get("content-type", "").partition(";")[0].strip().lower()
        != "application/json"
        or response.headers.get("content-encoding", "identity").lower() != "identity"
    ):
        raise invalid_response()
    data = bytearray()
    async for chunk in response.aiter_bytes():
        if len(data) + len(chunk) > _LIMIT:
            raise invalid_response()
        data.extend(chunk)
    return _parse(data)


class TavilySearch(WebSearchPort):
    """使用 httpx 异步连接池，直接发出单个请求，绕开会话 Cookie 和自动跳转。"""

    def __init__(
        self,
        settings: TavilySettings,
        *,
        allow_remote_context: bool = False,
        allow_web_search: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        key = settings.api_key.get_secret_value()
        if (
            allow_remote_context is not True
            or allow_web_search is not True
            or not key
            or not all(33 <= ord(c) <= 126 for c in key)
        ):
            raise ToolError("网页搜索未就绪", code="WEB_SEARCH_NOT_READY")
        self._key = settings.api_key
        self._transport = (
            transport
            if transport is not None
            else httpx.AsyncHTTPTransport(verify=True, trust_env=False, retries=0)
        )
        self._closed = False

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            await self._transport.aclose()

    async def _fetch(self, query: str) -> tuple[Candidate, ...]:
        if self._closed:
            raise _unavailable()
        request = httpx.Request(
            "POST",
            _ENDPOINT,
            headers={
                "Authorization": "Bearer " + self._key.get_secret_value(),
                "Accept": "application/json",
                "Accept-Encoding": "identity",
            },
            json={
                "query": query,
                "topic": "general",
                "search_depth": "basic",
                "max_results": 5,
                "auto_parameters": False,
                "include_answer": False,
                "include_raw_content": False,
                "include_images": False,
            },
            extensions={"timeout": httpx.Timeout(10.0, connect=3.0).as_dict()},
        )
        try:
            response = await self._transport.handle_async_request(request)
            try:
                return await _read(response)
            finally:
                await response.aclose()
        except (httpx.TimeoutException, TimeoutError):
            raise ToolError("网页搜索超时", code="WEB_SEARCH_TIMEOUT") from None
        except ToolError:
            raise
        except Exception:
            raise _unavailable() from None
