"""把当前一次检索的可信证据投影为来源，模型只能选择编号。"""

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from markdown_it import MarkdownIt
from markdown_it.common.utils import unescapeAll

from knowledge_base_agent.agent.prompts import INSUFFICIENT
from knowledge_base_agent.agent.state import AgentState
from knowledge_base_agent.core.exceptions import AgentError
from knowledge_base_agent.tools.evidence import SEARCH_TOOL, EvidenceArtifact, SearchEvidence, sha

_MARKER = r"\[(S[1-5])\](?![\]］】])"
_REF = re.compile(r"(?<![\[［【\\])" + _MARKER)
# 只供残留检查。转义或实体显示成的完整示例也要移除，绝不据此生成来源。
_DISPLAY_REF = re.compile(r"(?<![\[［【])" + _MARKER)
# 先移除精确匹配，规范化仅用于拒绝残留的伪标记，绝不据此生成来源。
_BROKEN = re.compile(
    r"(?i)(?:[\[【〔(]\s*s(?=[\s\d#?:,./\]】）+-]|[xX一二三四五六七八九十]\s*[\]】]|$)|s\s*\d+\s*[\]】〕])"
)


@dataclass(frozen=True, slots=True, repr=False)
class RetrievalPolicy:
    user_id: str
    build_id: str
    require_search: bool = False


def _invalid() -> AgentError:
    return AgentError("检索证据与本次调用不一致", code="INVALID_AGENT_STATE")


def _bad_ref() -> AgentError:
    return AgentError("回答引用无效", code="AGENT_INVALID_CITATION")


class _CitationParser(MarkdownIt):
    """仅供 parse 分词，不生成 HTML、不访问 URL，不能用作渲染器。"""

    def validateLink(self, url: str) -> bool:
        # 与 remark 一样按语法划分链接。目标协议即使不可点击，标签仍不属于正文。
        return True


# 禁用 text_join，保留转义与实体的原始拼写。
_MARKDOWN = _CitationParser("commonmark").enable(["table", "strikethrough"]).disable("text_join")


def _prose(answer: str) -> Iterator[str]:
    for block in _MARKDOWN.parse(answer):
        if block.type != "inline" or not block.children:
            continue
        # 围栏和缩进代码没有 inline 块。链接（含引用式）可能包含多层强调。
        depth = 0
        parts: list[str] = []
        for token in block.children:
            if not depth and token.type in ("text", "text_special"):
                parts.append(token.markup if token.type == "text_special" else token.content)
                continue
            if parts:
                yield "".join(parts)
                parts.clear()
            if token.type == "link_open":
                depth += 1
            elif token.type == "link_close":
                depth -= 1
        if parts:
            yield "".join(parts)


def scan_citations(answer: str) -> tuple[tuple[str, ...], bool]:
    """返回正文首次出现的引用和是否有实质文字。格式错误时拒绝，原回答不变。"""
    refs: dict[str, None] = {}
    rest: list[str] = []

    def record(match: re.Match[str]) -> str:
        refs[match[1]] = None
        return " "

    try:
        for raw in _prose(answer):
            # 先按原始边界取出真引用，邻接的实体不能改变它的合法性。
            residue = _REF.sub(record, raw)
            rest.append(_DISPLAY_REF.sub(" ", unescapeAll(residue)))
    except Exception:
        # 解析失败时不回退到全文匹配，也不把解析器异常中的原文带出边界。
        raise _bad_ref() from None

    text = " ".join(rest)
    normalized = unicodedata.normalize(
        "NFKC", "".join(c for c in text if unicodedata.category(c) != "Cf")
    )
    if _BROKEN.search(normalized):
        raise _bad_ref()
    return tuple(refs), any(c.isalnum() for c in text)


def _paired(state: AgentState, policy: RetrievalPolicy, run_id: str) -> SearchEvidence:
    messages = state["messages"]
    if len(messages) != 5:
        raise _invalid()
    ai, tool = messages[2:4]
    if (
        not isinstance(ai, AIMessage)
        or ai.invalid_tool_calls
        or len(ai.tool_calls) != 1
        or not isinstance(tool, ToolMessage)
        or tool.name != SEARCH_TOOL
        or tool.status != "success"
        or type(tool.artifact) is not EvidenceArtifact
    ):
        raise _invalid()
    call = ai.tool_calls[0]
    artifact = tool.artifact
    batch = artifact.evidence
    if (
        call.get("name") != SEARCH_TOOL
        or not tool.tool_call_id.strip()
        or call.get("id") != tool.tool_call_id
        or artifact.call_id != tool.tool_call_id
        or artifact.run_id != run_id
        or type(batch) is not SearchEvidence
        or not batch.valid()
        or batch.user_key != sha(policy.user_id)
        or batch.build_id != policy.build_id
        or tool.content != batch.public_json()
    ):
        raise _invalid()
    args = call.get("args")
    if not isinstance(args, dict) or set(args) - {"query", "top_k"}:
        raise _invalid()
    query = args.get("query")
    k = args.get("top_k", 5)
    if (
        type(query) is not str
        or sha(query.strip()) != batch.query_sha256
        or type(k) is not int
        or k != batch.top_k
    ):
        raise _invalid()
    return batch


def resolve_citations(
    state: AgentState, answer: str, policy: RetrievalPolicy, run_id: str
) -> tuple[str, list[dict[str, str]]]:
    messages = state["messages"]
    if (
        state["user_id"] != policy.user_id
        or len(messages) < 3
        or not isinstance(messages[0], SystemMessage)
        or not isinstance(messages[1], HumanMessage)
    ):
        raise _invalid()
    if not state["tool_calls"]:
        if len(messages) != 3:
            raise _invalid()
        if policy.require_search:
            raise AgentError("本次必须检索知识库", code="AGENT_SEARCH_REQUIRED")
        batch = None
    else:
        batch = _paired(state, policy, run_id)
        if not batch.hits or answer.strip() == INSUFFICIENT:
            return INSUFFICIENT, []

    refs, has_text = scan_citations(answer)
    if batch is None:
        if refs:
            raise _bad_ref()
        return answer, []
    known = {hit.ref: hit for hit in batch.hits}
    if not refs or not has_text or any(ref not in known for ref in refs):
        raise _bad_ref()
    return answer, [known[ref].source(batch.build_id) for ref in refs]
