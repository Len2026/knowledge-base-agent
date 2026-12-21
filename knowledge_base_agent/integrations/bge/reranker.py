"""本地 bge-reranker-v2-m3 分数。排序、阈值和去重由检索层负责。"""

import math
from collections.abc import Sequence

from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.retrieval.config import RERANKER

from .runtime import BGERuntime


def _scores(raw: object, count: int) -> list[float]:
    values = list(raw) if isinstance(raw, (list, tuple)) else [raw]
    if len(values) != count:
        raise RetrievalError("重排分数数量不符", code="RERANK_OUTPUT_INVALID")
    scores: list[float] = []
    for value in values:
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not 0 <= value <= 1
            or not math.isfinite(value)
        ):
            raise RetrievalError("重排分数格式或范围异常", code="RERANK_OUTPUT_INVALID")
        scores.append(float(value))
    return scores


class BGEReranker:
    def __init__(self, runtime: BGERuntime) -> None:
        self.runtime = runtime

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """第 i 项是 query 与 passages[i] 的相关性分数。"""
        return self.runtime.infer(RERANKER, passages, query, _scores)
