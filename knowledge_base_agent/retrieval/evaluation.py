"""青禾评测集 V1。原文锚点按内容版本和整段覆盖匹配，固定集只计算指标。"""

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.documents.storage import LocalStorage
from knowledge_base_agent.retrieval import ranking
from knowledge_base_agent.retrieval.models import ChunkMetadata, SearchCandidate, SearchDiagnostic
from knowledge_base_agent.retrieval.token_budget import digest

NAMES = {
    "A": "巡检手册.md",
    "B": "告警分级.md",
    "C": "备份与恢复.md",
    "D": "发布规范.md",
    "E": "值班说明.txt",
    "F": "历史制度.md",
}
CORPUS = "bd216964cfae6fba563e99d83ac2e33ff7e165b7e97601829b641689e357e6db"
DEV = "2cbe50bb8e29994ff1ced7bfb6ee50359b77c7ab1ca052a77c0cb2dc7034a441"
FIXED = "c921c64764fd348e22889f2bc4ba36210808dec7e360498b3deb752a9fb45d44"
Split = Literal["dev", "fixed"]
Report = dict[str, Any]
Groups = tuple[frozenset[str], ...]


def check(ok: bool, code: str = "EVAL_DATA_INVALID") -> None:
    if not ok:
        raise RetrievalError("评测校验失败", code=code)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, hide_input_in_errors=True)


class Anchor(_Strict):
    doc: str
    sha256: str
    quote: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class Question(_Strict):
    id: str
    split: Split
    query: str = Field(min_length=1, max_length=256)
    answerable: bool
    required_evidence_groups: tuple[tuple[Anchor, ...], ...]
    expected_facts: tuple[str, ...]
    forbidden_facts: tuple[str, ...]
    tags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Gold:
    question: Question
    groups: Groups


def _read(path: Path) -> str:
    try:
        check(path.is_file() and 0 < path.stat().st_size <= 262144)
        return path.read_bytes().decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except (OSError, UnicodeError):
        raise RetrievalError("评测文件不可读", code="EVAL_DATA_INVALID") from None


def corpus(root: Path) -> dict[str, str]:
    storage = LocalStorage(root)
    folder = storage.resolve_path("eval/stage5b/corpus")
    check(folder.is_dir() and {p.name for p in folder.iterdir()} == set(NAMES.values()))
    texts = {
        k: _read(storage.resolve_path(f"eval/stage5b/corpus/{name}")) for k, name in NAMES.items()
    }
    check(digest(texts) == CORPUS, "EVAL_CORPUS_CHANGED")
    return texts


def questions(root: Path, split: Split, texts: Mapping[str, str]) -> tuple[Question, ...]:
    check(split in ("dev", "fixed"))
    dev = split == "dev"
    filename = "dev.jsonl" if dev else "questions.jsonl"
    raw = _read(LocalStorage(root).resolve_path(f"eval/stage5b/{filename}"))
    check(sha(raw) == (DEV if dev else FIXED), "EVAL_SET_CHANGED")
    try:
        cases = tuple(Question.model_validate_json(line) for line in raw.splitlines())
    except ValidationError:
        raise RetrievalError("题目格式错误", code="EVAL_DATA_INVALID") from None
    check(len(cases) == len({q.query for q in cases}) == (8 if dev else 20))
    for i, q in enumerate(cases, 1):
        size = (1 if i <= 4 else 0) if dev else (1 if i <= 12 else 2 if i <= 16 else 0)
        check(
            q.id == ("D" if dev else "Q") + f"{i:02}"
            and q.split == split
            and q.answerable == bool(size) == bool(q.expected_facts)
            and len(q.required_evidence_groups) == size
            and bool(q.tags)
            and q.query == q.query.strip()
            and "\x00" not in q.query
        )
        for group in q.required_evidence_groups:
            check(bool(group))
            for a in group:
                body = texts.get(a.doc, "")
                check(
                    a.sha256 == sha(body)
                    and 0 <= a.start < a.end <= len(body)
                    and body.count(a.quote) == 1
                    and body[a.start : a.end] == a.quote,
                    "EVAL_ANCHOR_INVALID",
                )
    return cases


def resolve(q: Question, documents: Mapping[str, Sequence[ChunkMetadata]]) -> Gold:
    groups = []
    for group in q.required_evidence_groups:
        ids = frozenset(
            m.chunk_id
            for a in group
            for m in documents.get(a.doc, ())
            if m.content_sha256 == a.sha256 and m.start_char <= a.start and m.end_char >= a.end
        )
        check(bool(ids), "EVAL_GOLD_UNCOVERED")
        groups.append(ids)
    return Gold(q, tuple(groups))


def coverage(groups: Groups, ids: Sequence[str]) -> int:
    return sum(not group.isdisjoint(ids) for group in groups)


def reciprocal(groups: Groups, ids: Sequence[str]) -> float:
    return next((1.0 / i for i, key in enumerate(ids[:5], 1) if any(key in g for g in groups)), 0.0)


def keys(items: Sequence[SearchCandidate]) -> tuple[str, ...]:
    return tuple(c.metadata.chunk_id for c in items)


def verify_ranks(d: SearchDiagnostic, meta: Mapping[str, ChunkMetadata]) -> None:
    ids = keys(d.ranked)
    check(
        len(ids) == len(set(ids)) == d.recalled == 20
        and d.ranked == ranking.order(d.ranked)
        and d.dense_ids == keys(ranking.select(ranking.order(d.ranked, dense=True), 5))
        and d.reranked_ids == keys(ranking.select(d.ranked, 5)),
        "EVAL_RANK_INVALID",
    )
    for h in d.ranked:
        check(
            meta.get(h.metadata.chunk_id) == h.metadata
            and sha(h.excerpt) == h.metadata.chunk_sha256
            and 0 <= h.rerank_score <= 1
            and -1.0001 <= h.dense_score <= 1.0001,
            "EVAL_HIT_INVALID",
        )


def details(d: SearchDiagnostic, minimum: float | None) -> Report:
    dense = keys(ranking.order(d.ranked, dense=True))
    chosen = keys(ranking.select(d.ranked, 5, minimum=minimum))
    rows = []
    for i, h in enumerate(d.ranked, 1):
        m = h.metadata
        reason = (
            "selected"
            if m.chunk_id in chosen
            else "threshold"
            if minimum is not None and h.rerank_score < minimum
            else "dedup_budget_or_limit"
        )
        rows.append(
            dict(
                chunk_id=m.chunk_id,
                document_id=m.document_id,
                start_char=m.start_char,
                end_char=m.end_char,
                start_line=m.start_line,
                end_line=m.end_line,
                dense_rank=dense.index(m.chunk_id) + 1,
                rerank_rank=i,
                dense_score=h.dense_score,
                rerank_score=h.rerank_score,
                decision=reason,
            )
        )
    return dict(
        dense_top=d.dense_ids,
        rerank_top=d.reranked_ids,
        selected=chosen,
        candidates=rows,
        timings_ms=dict(d.timings_ms),
    )


def metrics(
    gold: Sequence[Gold],
    runs: Mapping[str, SearchDiagnostic],
    minimum: float,
    errors: Mapping[str, str],
) -> Report:
    """错误仍占原分母。空命中只有在正式检索成功时才能计为正确拒答。"""
    ids = [g.question.id for g in gold]
    check(
        ids == [f"Q{i:02}" for i in range(1, 21)]
        and [len(g.groups) for g in gold] == [1] * 12 + [2] * 4 + [0] * 4
        and not set(errors).intersection(runs)
        and set(ids) == set(errors) | set(runs)
        and 0 <= minimum <= 1,
        "EVAL_DENOMINATOR",
    )
    recall = any_hit = complete = final = dual = empty = 0
    dense_rr: list[float] = []
    rerank_rr: list[float] = []
    missed: dict[str, list[str]] = {
        k: [] for k in ("recall", "dense", "rerank", "final", "negative")
    }
    rows: Report = {}
    for g in gold:
        key = g.question.id
        if key in errors:
            rows[key] = {"error_code": errors[key]}
            continue
        d = runs[key]
        row = details(d, minimum)
        rows[key] = row
        n = len(g.groups)
        if not n:
            if not row["selected"]:
                empty += 1
            else:
                missed["negative"].append(key)
            continue
        count = coverage(g.groups, keys(d.ranked))
        delivered = coverage(g.groups, row["selected"])
        recall += count
        any_hit += count > 0
        complete += count == n
        final += delivered == n
        dual += n == 2 and delivered == n
        a, b = reciprocal(g.groups, d.dense_ids), reciprocal(g.groups, d.reranked_ids)
        dense_rr.append(a)
        rerank_rr.append(b)
        row.update(groups=n, recalled=count, delivered=delivered, dense_rr=a, rerank_rr=b)
        for name, ok in (
            ("recall", count == n),
            ("dense", a > 0),
            ("rerank", b > 0),
            ("final", delivered == n),
        ):
            if not ok:
                missed[name].append(key)
    dense = math.fsum(dense_rr) / 16
    rerank = math.fsum(rerank_rr) / 16
    gates = dict(
        recall=recall >= 19,
        mrr=rerank >= 0.75 and rerank >= dense,
        complete=final >= 14,
        dual=dual >= 3,
        negative=empty >= 3,
        healthy=not errors,
    )
    return dict(
        passed=all(gates.values()),
        gates=gates,
        errors=dict(errors),
        missed=missed,
        recall_groups=recall,
        recall_at_20=recall / 20,
        any_at_20=any_hit / 16,
        complete_at_20=complete / 16,
        dense_mrr5=dense,
        rerank_mrr5=rerank,
        final_complete=final,
        dual_complete=dual,
        negative_empty=empty,
        rows=rows,
    )
