"""只依赖标准库的证据契约。原文和定位信息不参与默认对象展示。"""

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Final
from uuid import UUID

SEARCH_TOOL: Final = "knowledge_search"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _digest(value: str) -> bool:
    return bool(re.fullmatch("[a-f0-9]{64}", value))


# 路径和凭据不能作为定位信息。高风险片段整体拒绝，避免改写原文与偏移。
_PRIVATE = re.compile(
    r"(?i)(?:(?<![A-Za-z])[a-z]:[\\/]|\\\\[^\\\s]+\\|file://|(?:^|[\s（(])/(?:[^/\s]+/)+"
    r"|[?&](?:x-amz-signature|signature|sig|access_token|token)="
    r"|(?:bearer\s+\S+|(?:api[_-]?key|access[_-]?token)\s*[:=]\s*\S+|sk-[a-z0-9_-]{16,}))"
)


@dataclass(frozen=True, slots=True, repr=False)
class Evidence:
    ref: str
    document_id: str
    file_name: str
    chunk_id: str
    section: str
    start_line: int
    end_line: int
    start_char: int
    end_char: int
    attempt_count: int
    content_sha256: str
    chunk_sha256: str
    excerpt: str
    dense_score: float
    rerank_score: float

    def valid(self) -> bool:
        doc = UUID(self.document_id)
        coords = (
            self.start_line,
            self.end_line,
            self.start_char,
            self.end_char,
            self.attempt_count,
        )
        return (
            doc.version == 4
            and str(doc) == self.document_id
            and all(_digest(v) for v in (self.chunk_id, self.content_sha256, self.chunk_sha256))
            and all(type(n) is int for n in coords)
            and self.attempt_count > 0
            and 0 < self.start_line <= self.end_line
            and 0 <= self.start_char < self.end_char
            and self.end_char - self.start_char == len(self.excerpt)
            and self.end_line - self.start_line == self.excerpt[:-1].count("\n")
            and sha(self.excerpt) == self.chunk_sha256
            and bool(self.excerpt.strip())
            and bool(self.file_name.strip())
            and self.file_name not in {".", ".."}
            and not re.search(r'[\\/:*?"<>|\x00-\x1f]', self.file_name)
            and not any(_PRIVATE.search(s) for s in (self.file_name, self.section, self.excerpt))
            and all(
                type(s) in (int, float) and math.isfinite(s)
                for s in (self.dense_score, self.rerank_score)
            )
            and -1.0001 <= self.dense_score <= 1.0001
            and 0 <= self.rerank_score <= 1
        )

    def source(self, build_id: str) -> dict[str, str]:
        """只投影冻结的 13 个公开字段，保留原编号。"""
        return {
            "ref": self.ref,
            "document_id": self.document_id,
            "file_name": self.file_name,
            "chunk_id": self.chunk_id,
            "section": self.section,
            "start_line": str(self.start_line),
            "end_line": str(self.end_line),
            "start_char": str(self.start_char),
            "end_char": str(self.end_char),
            "attempt_count": str(self.attempt_count),
            "content_sha256": self.content_sha256,
            "build_id": build_id,
            "excerpt": self.excerpt[:240],
        }


@dataclass(frozen=True, slots=True, repr=False)
class SearchEvidence:
    user_key: str
    build_id: str
    query_sha256: str
    top_k: int
    hits: tuple[Evidence, ...]

    def valid(self) -> bool:
        try:
            return (
                _digest(self.user_key)
                and _digest(self.query_sha256)
                and bool(re.fullmatch("[a-f0-9]{32}", self.build_id))
                and type(self.top_k) is int
                and 1 <= self.top_k <= 5
                and type(self.hits) is tuple
                and len(self.hits) <= self.top_k
                and all(
                    type(hit) is Evidence and hit.ref == f"S{i}" and hit.valid()
                    for i, hit in enumerate(self.hits, 1)
                )
                and len({h.chunk_id for h in self.hits}) == len(self.hits)
            )
        except (ValueError, TypeError, AttributeError, OverflowError):
            return False

    def public_json(self) -> str:
        hits = [{"ref": h.ref, "context": h.section, "excerpt": h.excerpt} for h in self.hits]
        return json.dumps(
            {"status": "ok" if hits else "no_evidence", "hits": hits},
            ensure_ascii=False,
            separators=(",", ":"),
        )


@dataclass(frozen=True, slots=True, repr=False)
class EvidenceArtifact:
    run_id: str | None
    call_id: str
    evidence: SearchEvidence
