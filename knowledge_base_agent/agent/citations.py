"""把当前一次检索的可信证据投影为来源，模型只能选择编号。"""

import re
import unicodedata
from dataclasses import dataclass

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from knowledge_base_agent.agent.prompts import INSUFFICIENT
from knowledge_base_agent.agent.state import AgentState
from knowledge_base_agent.core.exceptions import AgentError
from knowledge_base_agent.tools.evidence import SEARCH_TOOL, EvidenceArtifact, SearchEvidence, sha

_REF = re.compile(r"(?<![\[［【\\])\[(S[1-5])\](?![\]］】])")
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

    refs = list(dict.fromkeys(_REF.findall(answer)))
    rest = _REF.sub(" ", answer)
    normalized = unicodedata.normalize(
        "NFKC", "".join(c for c in rest if unicodedata.category(c) != "Cf")
    )
    if _BROKEN.search(normalized):
        raise _bad_ref()
    if batch is None:
        if refs:
            raise _bad_ref()
        return answer, []
    known = {hit.ref: hit for hit in batch.hits}
    if not refs or not any(c.isalnum() for c in rest) or any(ref not in known for ref in refs):
        raise _bad_ref()
    return answer, [known[ref].source(batch.build_id) for ref in refs]
