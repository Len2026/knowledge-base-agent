"""只接受已校准 search / asearch 的业务工具。用户和构建版本在装配时绑定。"""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Protocol

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from knowledge_base_agent.agent.progress import SearchStep, report_search
from knowledge_base_agent.core.exceptions import RetrievalError, ToolError
from knowledge_base_agent.retrieval import ranking
from knowledge_base_agent.retrieval.models import SearchResult
from knowledge_base_agent.tools.evidence import SEARCH_TOOL, Evidence, SearchEvidence, sha


class SearchPort(Protocol):
    def search(self, query: str, top_k: int) -> SearchResult: ...
    async def asearch(self, query: str, top_k: int) -> SearchResult: ...


class SearchInput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)
    query: str = Field(min_length=1, max_length=256, description="独立检索问题，最多 80 token")
    top_k: int = Field(default=5, ge=1, le=5, description="返回的最大片段数")

    @field_validator("query", mode="before")
    @classmethod
    def clean(cls, value: object) -> str:
        if type(value) is not str or "\x00" in value:
            raise ValueError("问题无效")
        return value.strip()


class _KnowledgeTool(StructuredTool):
    @property
    def tool_call_schema(self) -> type[SearchInput]:
        # 本工具没有注入参数。直接保留原 schema，避免框架重建子集丢失 extra=forbid。
        return SearchInput


_SAFE_CODES = frozenset(
    {
        "UNCALIBRATED",
        "CALIBRATION_MISMATCH",
        "INDEX_NOT_READY",
        "INDEX_ACTIVE_CHANGED",
        "INDEX_SCOPE_MISMATCH",
        "INDEX_RECIPE_CHANGED",
        "INDEX_HIT_INVALID",
        "SOURCE_STALE",
        "SEARCH_BUSY",
        "SEARCH_TIMEOUT",
        "SEARCH_CLOSED",
        "CHUNK_MISMATCH",
        "EMBED_OUTPUT_INVALID",
        "RERANK_OUTPUT_INVALID",
        "INDEX_SEARCH_INVALID",
        "INDEX_CATALOG_INVALID",
        "SOURCE_UNAVAILABLE",
        "SEARCH_RESULT_INVALID",
    }
)


@contextmanager
def _boundary() -> Iterator[None]:
    try:
        yield
    except RetrievalError as exc:
        code = exc.code if exc.code in _SAFE_CODES else "SEARCH_FAILED"
        if exc.code in {"QUERY_INVALID", "QUERY_TOO_LONG", "TOP_K_INVALID"}:
            code = "INVALID_TOOL_ARGUMENTS"
        raise ToolError("知识库检索失败", code=code) from None
    except Exception:
        raise ToolError("知识库检索失败", code="SEARCH_FAILED") from None


def _convert(
    result: SearchResult, user_key: str, build_id: str, query: str, k: int
) -> SearchEvidence:
    if (
        type(result) is not SearchResult
        or result.user_key != user_key
        or result.build_id != build_id
        or type(result.hits) is not tuple
        or len(result.hits) > k
    ):
        raise RetrievalError("检索返回不匹配", code="SEARCH_RESULT_INVALID")
    hits = []
    for i, hit in enumerate(result.hits, 1):
        m = hit.metadata
        hits.append(
            Evidence(
                ref=f"S{i}",
                document_id=m.document_id,
                file_name=hit.file_name,
                chunk_id=m.chunk_id,
                section=hit.context,
                start_line=m.start_line,
                end_line=m.end_line,
                start_char=m.start_char,
                end_char=m.end_char,
                attempt_count=m.attempt_count,
                content_sha256=m.content_sha256,
                chunk_sha256=m.chunk_sha256,
                excerpt=hit.excerpt,
                dense_score=hit.dense_score,
                rerank_score=hit.rerank_score,
            )
        )
    evidence = SearchEvidence(user_key, build_id, sha(query), k, tuple(hits))
    wire = ranking.public_json(result.hits)
    if (
        not evidence.valid()
        or evidence.public_json() != wire
        or len(wire.encode("utf-8")) > ranking.WIRE_LIMIT
        or sum(item.metadata.body_tokens for item in result.hits) > ranking.BODY_LIMIT
    ):
        raise RetrievalError("证据不合法", code="SEARCH_RESULT_INVALID")
    return evidence


def create_knowledge_search(runtime: SearchPort, *, user_id: str, build_id: str) -> StructuredTool:
    if not user_id.strip() or not re.fullmatch("[0-9a-f]{32}", build_id):
        raise ToolError("检索范围无效", code="INDEX_SCOPE_MISMATCH")
    user_key = sha(user_id)

    def converted(result: SearchResult, query: str, top_k: int) -> SearchEvidence:
        evidence = _convert(result, user_key, build_id, query, top_k)
        report_search(SearchStep.HITS if evidence.hits else SearchStep.NO_EVIDENCE)
        return evidence

    def invoke(query: str, top_k: int = 5) -> SearchEvidence:
        with _boundary():
            report_search(SearchStep.START)
            result = runtime.search(query, top_k)
            return converted(result, query, top_k)

    async def ainvoke(query: str, top_k: int = 5) -> SearchEvidence:
        with _boundary():
            report_search(SearchStep.START)
            result = await runtime.asearch(query, top_k)
            return converted(result, query, top_k)

    return _KnowledgeTool.from_function(
        func=invoke,
        coroutine=ainvoke,
        name=SEARCH_TOOL,
        args_schema=SearchInput,
        description="查询当前用户知识库的资料、制度、条款及出处。只提供检索问题和可选片段数。",
    )
