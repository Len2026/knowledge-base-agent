"""同一组候选的稳定排序、整片预算和文档多样性。"""

import json
from collections import Counter
from collections.abc import Sequence

from knowledge_base_agent.retrieval.models import SearchCandidate

BODY_LIMIT = 1800
WIRE_LIMIT = 24 * 1024
PER_DOCUMENT = 2
POLICY = "dense-rerank-v1:intersection-shorter-80:two-pass:whole"


def public_json(items: Sequence[SearchCandidate]) -> str:
    """与后续工具层共用精确的 UTF-8 预算，不序列化内部对象。"""
    hits = [
        {"ref": f"S{i}", "context": item.context, "excerpt": item.excerpt}
        for i, item in enumerate(items, 1)
    ]
    return json.dumps(
        {"status": "ok" if hits else "no_evidence", "hits": hits},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _overlap(a: SearchCandidate, b: SearchCandidate) -> bool:
    x, y = a.metadata, b.metadata
    if x.chunk_sha256 == y.chunk_sha256:
        return True
    if x.document_id != y.document_id:
        return False
    common = min(x.end_char, y.end_char) - max(x.start_char, y.start_char)
    return common * 5 >= 4 * min(x.end_char - x.start_char, y.end_char - y.start_char)


def order(items: Sequence[SearchCandidate], *, dense: bool = False) -> tuple[SearchCandidate, ...]:
    return tuple(
        sorted(
            items,
            key=lambda h: (0.0 if dense else -h.rerank_score, -h.dense_score, h.metadata.chunk_id),
        )
    )


def select(
    ranked: Sequence[SearchCandidate], top_k: int, *, minimum: float | None = None
) -> tuple[SearchCandidate, ...]:
    """按传入排名选取。只有正式检索传入经过校验的 minimum。"""
    selected: list[SearchCandidate] = []
    deferred: list[SearchCandidate] = []
    counts: Counter[str] = Counter()
    unique: list[SearchCandidate] = []
    for item in ranked:
        if minimum is not None and item.rerank_score < minimum:
            continue
        if not any(_overlap(item, x) for x in unique):
            unique.append(item)
    used = 0
    for first, sequence in ((True, unique), (False, deferred)):
        for item in sequence:
            if len(selected) == top_k:
                return tuple(selected)
            m = item.metadata
            if first and counts[m.document_id] >= PER_DOCUMENT:
                deferred.append(item)
                continue
            if used + m.body_tokens > BODY_LIMIT:
                continue
            if len(public_json([*selected, item]).encode("utf-8")) > WIRE_LIMIT:
                continue
            selected.append(item)
            counts[m.document_id] += 1
            used += m.body_tokens
    return tuple(selected)
