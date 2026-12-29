"""本轮网页证据。公开投影不提供 URL 字段或内部标识，来源以独立快照投影。"""

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from knowledge_base_agent.integrations.web_search.policy import Candidate
from knowledge_base_agent.integrations.web_search.port import WebGrant
from knowledge_base_agent.tools.evidence import sha


def _turn_key(grant: WebGrant) -> str:
    return sha(json.dumps([grant.session_id, grant.request_id], separators=(",", ":")))


@dataclass(frozen=True, slots=True, repr=False)
class WebHit:
    ref: str
    title: str
    url: str
    excerpt: str

    def valid(self) -> bool:
        return type(self.ref) is str and Candidate.parse(
            self.title, self.url, self.excerpt
        ) == Candidate(self.title, self.url, self.excerpt)

    def source(self, retrieved_at: str) -> dict[str, str]:
        return {
            "kind": "web",
            "ref": self.ref,
            "title": self.title,
            "url": self.url,
            "excerpt": self.excerpt,
            "retrieved_at": retrieved_at,
        }


@dataclass(frozen=True, slots=True, repr=False)
class WebSearchEvidence:
    user_key: str
    turn_key: str
    query_sha256: str
    provider: Literal["tavily"]
    retrieved_at: str
    hits: tuple[WebHit, ...]

    def valid(self) -> bool:
        try:
            if (
                type(self.provider) is not str
                or self.provider != "tavily"
                or not all(
                    type(d) is str and re.fullmatch("[a-f0-9]{64}", d)
                    for d in (self.user_key, self.turn_key, self.query_sha256)
                )
                or type(self.retrieved_at) is not str
                or not re.fullmatch(
                    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z",
                    self.retrieved_at,
                )
            ):
                return False
            datetime.fromisoformat(self.retrieved_at)
            return (
                type(self.hits) is tuple
                and len(self.hits) <= 5
                and all(
                    type(h) is WebHit and h.valid() and h.ref == f"S{i}"
                    for i, h in enumerate(self.hits, 1)
                )
                and len({h.url for h in self.hits}) == len(self.hits)
            )
        except (TypeError, ValueError, AttributeError, OverflowError):
            return False

    def public_json(self) -> str:
        return json.dumps(
            {
                "status": "ok" if self.hits else "no_evidence",
                "hits": [{"ref": h.ref, "title": h.title, "excerpt": h.excerpt} for h in self.hits],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )

    @classmethod
    def from_candidates(cls, grant: WebGrant, rows: tuple[Candidate, ...]) -> "WebSearchEvidence":
        if (
            type(rows) is not tuple
            or len(rows) > 5
            or not all(type(row) is Candidate for row in rows)
        ):
            raise ValueError("网页结果结构异常")
        hits = tuple(
            WebHit(f"S{i}", row.title, row.url, row.excerpt) for i, row in enumerate(rows, 1)
        )
        batch = cls(
            sha(grant.user_id),
            _turn_key(grant),
            grant.query_sha256,
            "tavily",
            datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            hits,
        )
        if not batch.valid():
            raise ValueError("网页结果无效")
        return batch


@dataclass(frozen=True, slots=True, repr=False)
class WebEvidenceArtifact:
    run_id: str
    call_id: str
    evidence: WebSearchEvidence

    def matches(self, *, run_id: str, call_id: str, grant: WebGrant, content: object) -> bool:
        batch = self.evidence
        return (
            type(self.run_id) is str
            and self.run_id == run_id
            and bool(run_id.strip())
            and type(self.call_id) is str
            and self.call_id == call_id
            and bool(call_id.strip())
            and type(batch) is WebSearchEvidence
            and batch.valid()
            and batch.user_key == sha(grant.user_id)
            and batch.turn_key == _turn_key(grant)
            and batch.query_sha256 == grant.query_sha256
            and type(content) is str
            and content == batch.public_json()
        )
