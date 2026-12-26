"""个人库校准题集。只处理本地快照与证据，不发布索引、不调用 LLM。"""

import json
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.documents.models import (
    SHA256,
    NonBlank,
    NonNegativeInt,
    PositiveInt,
    UUID4String,
    VersionOne,
    attempt_key,
)
from knowledge_base_agent.retrieval.chunking import restore_text
from knowledge_base_agent.retrieval.evaluation import Groups, coverage, keys, sha
from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
from knowledge_base_agent.retrieval.models import (
    DocumentIndex,
    IndexManifest,
    IndexReference,
    SearchDiagnostic,
)
from knowledge_base_agent.retrieval.protocol import DocumentSource
from knowledge_base_agent.retrieval.search_service import SearchService, pin_candidate
from knowledge_base_agent.retrieval.token_budget import TokenBudget, digest

Identifier = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,47}$")]
Row = dict[str, Any]


class QuestionError(RetrievalError):
    def __init__(self, code: str, number: int | None = None):
        super().__init__("请核对私人题集与候选版本", code=code)
        self.number = number


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", hide_input_in_errors=True)


class Anchor(_Strict):
    document_id: UUID4String
    quote: NonBlank = Field(max_length=512)
    content_sha256: SHA256 | None = None
    start_char: NonNegativeInt | None = None
    end_char: PositiveInt | None = None


Alternatives = Annotated[tuple[Anchor, ...], Field(min_length=1)]


class _Question(_Strict):
    id: Identifier
    query: NonBlank = Field(max_length=256)


class Positive(_Question):
    kind: Literal["positive"]
    expected_facts: tuple[NonBlank, ...] = Field(min_length=1)
    required_evidence_groups: tuple[Alternatives, ...] = Field(min_length=1)


class Negative(_Question):
    kind: Literal["negative"]
    reason: NonBlank


Question = Annotated[Positive | Negative, Field(discriminator="kind")]


class QuestionSet(_Strict):
    schema_version: VersionOne
    dataset_id: Identifier
    snapshot_sha256: SHA256
    questions: tuple[Question, ...]


class FrozenSet(QuestionSet):
    build_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    manifest_sha256: SHA256
    questions_sha256: SHA256


def _unique(pairs: list[tuple[str, Any]]) -> Row:
    result: Row = {}
    for key, value in pairs:
        if key in result:
            raise ValueError
        result[key] = value
    return result


def parse_questions(raw: bytes, *, draft: bool) -> QuestionSet:
    """拒绝 JSON 重复字段。严格 JSON 模式允许数组映射为不可变元组。"""
    try:
        text = raw.decode("utf-8-sig")
        json.loads(text, object_pairs_hook=_unique)
        if draft:
            return QuestionSet.model_validate_json(text)
        return FrozenSet.model_validate_json(text)
    except (ValueError, RecursionError) as exc:
        if isinstance(exc, ValidationError):
            for error in exc.errors(include_input=False):
                loc = error["loc"]
                if len(loc) >= 2 and loc[0] == "questions" and isinstance(loc[1], int):
                    raise QuestionError("QUESTIONS_INVALID", loc[1] + 1) from None
        raise QuestionError("QUESTIONS_INVALID") from None


@dataclass(frozen=True, slots=True)
class Candidate:
    ref: IndexReference
    manifest: IndexManifest
    catalog: IndexCatalog
    source: DocumentSource

    def verify(self) -> None:
        self.source.verify_snapshot(self.manifest.snapshot)
        pin_candidate(self.catalog, self.ref.build_id, self.ref)

    def inventory(self) -> list[Row]:
        items = []
        seen: set[str] = set()
        for i, entry in enumerate(self.manifest.snapshot.entries):
            index = self.catalog.read_doc(self.manifest, i)
            doc = self.source.read(entry)
            if doc.entry != entry or sha(doc.text) != entry.content_sha256:
                raise RetrievalError("文档发生变化", code="SOURCE_STALE")
            for meta in index.chunks:
                restore_text(doc, meta)
                if meta.chunk_id in seen:
                    raise RetrievalError("片段 ID 重复", code="INDEX_CATALOG_INVALID")
                seen.add(meta.chunk_id)
            items.append(
                {
                    "document_id": entry.document_id,
                    "file_name": doc.file_name,
                    "content_path": attempt_key(entry.document_id, entry.attempt_count)
                    + "/content.md",
                    "content_sha256": entry.content_sha256,
                    "characters": len(doc.text),
                    "chunks": len(index.chunks),
                }
            )
        if len(seen) != self.manifest.chunks:
            raise RetrievalError("片段数与清单不一致", code="INDEX_CATALOG_INVALID")
        return items


def _locate(a: Anchor, index: DocumentIndex, text: str, number: int) -> tuple[Anchor, set[str]]:
    if a.content_sha256 is not None and a.content_sha256 != index.entry.content_sha256:
        raise QuestionError("ANCHOR_STALE", number)
    start, end = a.start_char, a.end_char
    if start is None and end is None:
        start = text.find(a.quote)
        if start == -1:
            raise QuestionError("ANCHOR_NOT_FOUND", number)
        if text.find(a.quote, start + 1) != -1:
            raise QuestionError("ANCHOR_AMBIGUOUS", number)
        end = start + len(a.quote)
    if (
        start is None
        or end is None
        or not 0 <= start < end <= len(text)
        or text[start:end] != a.quote
    ):
        raise QuestionError("ANCHOR_RANGE_INVALID", number)
    ids = {m.chunk_id for m in index.chunks if m.start_char <= start and end <= m.end_char}
    if not ids:
        raise QuestionError("ANCHOR_UNCOVERED", number)
    return Anchor(
        document_id=a.document_id,
        content_sha256=index.entry.content_sha256,
        quote=a.quote,
        start_char=start,
        end_char=end,
    ), ids


@dataclass(frozen=True, slots=True)
class Prepared:
    frozen: FrozenSet
    groups: tuple[Groups, ...]


def prepare(data: QuestionSet, target: Candidate, budget: TokenBudget) -> Prepared:
    """草稿只补全确切锚点。冻结文件不得补值，也不能变更快照或候选。"""
    m = target.manifest
    if data.snapshot_sha256 != m.snapshot.fingerprint:
        raise QuestionError("QUESTIONS_STALE")
    if budget.fingerprint != m.recipe.settings_fingerprint:
        raise RetrievalError("分词配方不一致", code="INDEX_RECIPE_CHANGED")
    frozen = isinstance(data, FrozenSet)
    if isinstance(data, FrozenSet):
        if (
            data.build_id != target.ref.build_id
            or data.manifest_sha256 != target.ref.manifest_sha256
        ):
            raise QuestionError("QUESTIONS_STALE")
        if data.questions_sha256 != digest(
            data.model_dump(mode="json", exclude={"questions_sha256"})
        ):
            raise QuestionError("QUESTIONS_DIGEST_MISMATCH")
    positives = sum(isinstance(q, Positive) for q in data.questions)
    if positives < 3 or len(data.questions) - positives < 2:
        raise QuestionError("QUESTIONS_TOO_FEW")
    positions = {e.document_id: i for i, e in enumerate(m.snapshot.entries)}
    question_ids: set[str] = set()
    queries: set[str] = set()
    resolved: list[Question] = []
    groups: list[Groups] = []
    for number, q in enumerate(data.questions, 1):
        try:
            clean = budget.check_query(q.query)
        except RetrievalError as exc:
            raise QuestionError(exc.code, number) from None
        key = " ".join(unicodedata.normalize("NFKC", clean).casefold().split())
        if q.id.casefold() in question_ids or key in queries:
            raise QuestionError("QUESTIONS_DUPLICATE", number)
        question_ids.add(q.id.casefold())
        queries.add(key)
        if isinstance(q, Negative):
            resolved.append(q.model_copy(update={"query": clean}))
            groups.append(())
            continue
        anchors = []
        matches = []
        for alternatives in q.required_evidence_groups:
            complete = []
            ids: set[str] = set()
            for a in alternatives:
                pos = positions.get(a.document_id)
                if pos is None:
                    raise QuestionError("ANCHOR_DOCUMENT_UNKNOWN", number)
                index = target.catalog.read_doc(m, pos)
                doc = target.source.read(index.entry)
                if doc.entry != index.entry or sha(doc.text) != index.entry.content_sha256:
                    raise QuestionError("ANCHOR_STALE", number)
                full, covered = _locate(a, index, doc.text, number)
                if frozen and a != full:
                    raise QuestionError("ANCHOR_INCOMPLETE", number)
                complete.append(full)
                ids.update(covered)
            anchors.append(tuple(complete))
            matches.append(frozenset(ids))
        resolved.append(
            q.model_copy(update={"query": clean, "required_evidence_groups": tuple(anchors)})
        )
        groups.append(tuple(matches))
    payload = {
        "schema_version": data.schema_version,
        "dataset_id": data.dataset_id,
        "snapshot_sha256": data.snapshot_sha256,
        "build_id": target.ref.build_id,
        "manifest_sha256": target.ref.manifest_sha256,
        "questions": [q.model_dump(mode="json") for q in resolved],
    }
    out = FrozenSet.model_validate_json(
        json.dumps({**payload, "questions_sha256": digest(payload)})
    )
    if frozen and data != out:
        raise QuestionError("QUESTIONS_DIGEST_MISMATCH")
    return Prepared(out, tuple(groups))


def diagnose(
    target: Candidate,
    prepared: Prepared,
    service: SearchService,
    verify_models: Callable[[], None],
) -> tuple[SearchDiagnostic, ...]:
    """完整原始重排名留在进程内供 7.1c 使用。无阈值，无正式命中输出。"""
    ref = target.ref
    if (
        service.catalog is not target.catalog
        or service.source is not target.source
        or prepared.frozen.build_id != ref.build_id
        or prepared.frozen.manifest_sha256 != ref.manifest_sha256
        or prepared.frozen.snapshot_sha256 != target.manifest.snapshot.fingerprint
    ):
        raise QuestionError("QUESTIONS_STALE")
    target.verify()
    verify_models()
    result = []
    for question in prepared.frozen.questions:
        d = service._diagnose_candidate(question.query, ref)
        if (
            d.build_id != ref.build_id
            or d.fingerprint != service._fingerprint(target.manifest)
            or d.recalled != min(target.manifest.chunks, service.settings.recall_k)
            or len(d.ranked) != d.recalled
        ):
            raise RetrievalError("候选召回不完整", code="INDEX_HIT_INVALID")
        result.append(d)
    verify_models()
    target.verify()
    return tuple(result)


def summary(prepared: Prepared, results: Sequence[SearchDiagnostic]) -> list[Row]:
    return [
        {
            "id": q.id,
            "recalled": d.recalled,
            "required_groups": len(groups),
            "recall_covered": coverage(groups, keys(d.ranked)),
            "selected_covered": coverage(groups, d.reranked_ids),
            "selected": len(d.reranked_ids),
            "max_score": max((h.rerank_score for h in d.ranked), default=None),
        }
        for q, groups, d in zip(prepared.frozen.questions, prepared.groups, results, strict=True)
    ]
