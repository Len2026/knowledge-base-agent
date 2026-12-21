"""单进程本地检索模型。导入本包不会加载 torch、FlagEmbedding 或权重。"""

from .embedder import BGEEmbedder
from .reranker import BGEReranker
from .runtime import BGERuntime

__all__ = ["BGEEmbedder", "BGEReranker", "BGERuntime"]
