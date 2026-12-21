"""BGE-M3 稠密向量，保持原顺序，每行是标准库 float32 数组。"""

from __future__ import annotations

import math
from array import array
from collections.abc import Sequence

from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.integrations.milvus.schema import DIMENSION
from knowledge_base_agent.retrieval.config import EMBEDDER

from .runtime import BGERuntime


def _vectors(raw: object, count: int) -> list[array[float]]:
    try:
        if not isinstance(raw, (list, tuple)) or len(raw) != count:
            raise ValueError
        result: list[array[float]] = []
        for row in raw:
            if not isinstance(row, (list, tuple)) or len(row) != DIMENSION:
                raise ValueError
            if any(type(v) not in (float, int) or not math.isfinite(v) for v in row):
                raise ValueError
            norm = math.hypot(*row)
            if not math.isfinite(norm) or norm <= 0:
                raise ValueError
            vector = array("f", (v / norm for v in row))
            if vector.itemsize != 4 or not math.isclose(math.hypot(*vector), 1.0, abs_tol=1e-5):
                raise ValueError
            result.append(vector)
        return result
    except (ValueError, TypeError, OverflowError):
        raise RetrievalError("稠密向量格式或范数异常", code="EMBED_OUTPUT_INVALID") from None


class BGEEmbedder:
    def __init__(self, runtime: BGERuntime) -> None:
        self.runtime = runtime

    def embed_documents(self, passages: Sequence[str]) -> list[array[float]]:
        """传入 Chunk.passage，按输入顺序返回 N 行向量。"""
        return self.runtime.infer(EMBEDDER, passages, None, _vectors)

    def embed_query(self, query: str) -> array[float]:
        """查询无指令前缀，与文档共用同一权重与归一化策略。"""
        if not isinstance(query, str):
            raise RetrievalError("查询必须是字符串", code="QUERY_INVALID")
        clean = self.runtime.budget.check_query(query)
        return self.embed_documents([clean])[0]
