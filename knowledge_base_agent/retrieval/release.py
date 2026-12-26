"""7.1c 私有校准发布包。只允许完整目录一次就位，不修改活动指针。"""

import hashlib
import os
import re
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from time import sleep
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.documents.models import SHA256
from knowledge_base_agent.retrieval import business_calibration as bc
from knowledge_base_agent.retrieval import ranking
from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
from knowledge_base_agent.retrieval.models import (
    IndexManifest,
    IndexRecipe,
    IndexReference,
    IndexScope,
    SearchCalibration,
)
from knowledge_base_agent.retrieval.search_service import pin_candidate
from knowledge_base_agent.retrieval.token_budget import digest

_REPORT = "report.json"
_AGENT = "agent-calibration.json"
_SIZE = 32 * 1024 * 1024


class ReleaseReport(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, hide_input_in_errors=True)

    schema_version: Literal[1] = 1
    policy: Literal["business-all-grid-v1"] = "business-all-grid-v1"
    scope: IndexScope
    index: IndexReference
    snapshot_sha256: SHA256
    questions_sha256: SHA256
    dataset_id: bc.Identifier
    recipe: IndexRecipe
    device: Literal["cpu"] = "cpu"
    reranker: Literal["BAAI/bge-reranker-v2-m3"] = "BAAI/bge-reranker-v2-m3"
    reranker_fingerprint: SHA256
    fingerprint: SHA256
    recall_k: Literal[20] = 20
    top_k: Literal[5] = 5
    selection_policy: str
    choice: bc.Choice
    grid: tuple[bc.GridPoint, ...]
    trials: tuple[bc.Trial, ...]
    replay: tuple[tuple[SHA256, ...], ...]

    def agent(self) -> SearchCalibration:
        return SearchCalibration(fingerprint=self.fingerprint, min_score=self.choice.percent / 100)

    @property
    def calibration_id(self) -> str:
        return digest([hashlib.sha256(raw).hexdigest() for raw in _encode(self)])


def make_report(
    prepared: bc.Prepared, m: IndexManifest, result: bc.Verified, reranker: str
) -> ReleaseReport:
    f = prepared.frozen
    return ReleaseReport(
        scope=m.target.scope,
        index=IndexReference(build_id=f.build_id, manifest_sha256=f.manifest_sha256),
        snapshot_sha256=f.snapshot_sha256,
        questions_sha256=f.questions_sha256,
        dataset_id=f.dataset_id,
        recipe=m.recipe,
        reranker_fingerprint=reranker,
        fingerprint=result.fingerprint,
        selection_policy=ranking.POLICY,
        choice=result.choice,
        grid=result.grid,
        trials=result.first,
        replay=result.replay,
    )


def _require(ok: bool) -> None:
    if not ok:
        raise RetrievalError("校准包不完整或与预期不符", code="CALIBRATION_RELEASE_INVALID")


def _validate(r: ReleaseReport, ref: IndexReference, m: IndexManifest) -> None:
    _require(
        r.index == ref
        and r.scope == m.target.scope
        and r.recipe == m.recipe
        and r.snapshot_sha256 == m.snapshot.fingerprint
        and r.selection_policy == ranking.POLICY
    )
    fingerprint = digest(
        [
            r.scope.model_dump(mode="json"),
            r.snapshot_sha256,
            r.recipe.model_dump(mode="json"),
            r.reranker_fingerprint,
            r.recall_k,
            r.top_k,
            ranking.POLICY,
            ranking.BODY_LIMIT,
            ranking.WIRE_LIMIT,
            ranking.PER_DOCUMENT,
        ]
    )
    _require(r.fingerprint == fingerprint)
    pos = sum(bool(t.groups) for t in r.trials)
    neg = len(r.trials) - pos
    _require(
        pos >= 3
        and neg >= 2
        and len(r.trials) == len(r.replay)
        and len({t.id.casefold() for t in r.trials}) == len(r.trials)
    )
    _require(
        len(r.grid) == 101
        and all(
            pt.percent == i and pt.positives_passed <= pos and pt.negatives_passed <= neg
            for i, pt in enumerate(r.grid)
        )
    )
    passing = [
        pt.percent for pt in r.grid if (pt.positives_passed, pt.negatives_passed) == (pos, neg)
    ]
    _require(bool(passing) and bc.choose(passing) == r.choice)
    for row, replay in zip(r.trials, r.replay, strict=True):
        scores = {h.chunk_id: h.rerank_score for h in row.ranked}
        _require(len(scores) == len(row.ranked) == min(m.chunks, r.recall_k))
        _require(row.selected == replay and len(set(replay)) == len(replay) <= r.top_k)
        _require(all(scores.get(k, -1) >= r.choice.percent / 100 for k in replay))
        _require(
            all(set(g).intersection(replay) for g in row.groups)
            and bool(row.groups) == bool(replay)
        )


def _encode(r: ReleaseReport) -> tuple[bytes, bytes]:
    return r.model_dump_json().encode("utf-8"), r.agent().model_dump_json().encode("utf-8")


def _folder(catalog: IndexCatalog, ref: IndexReference, name: str) -> Path:
    _require(bool(re.fullmatch("[0-9a-f]{32}", ref.build_id)))
    key = f"{catalog.base}/reports/releases/{ref.build_id}/{name}"
    return catalog.storage.resolve_path(key)


def _bytes(path: Path, limit: int) -> bytes:
    _require(path.is_file() and path.stat().st_nlink == 1)
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    _require(0 < len(data) <= limit)
    return data


def _read(catalog: IndexCatalog, ref: IndexReference, name: str, cid: str) -> ReleaseReport:
    try:
        _, m = catalog.read(ref.build_id, ref)
        folder = _folder(catalog, ref, name)
        _require({p.name for p in folder.iterdir()} == {_REPORT, _AGENT})

        def read(name: str, limit: int) -> bytes:
            path = catalog.storage.resolve_path(
                (folder / name).relative_to(catalog.storage.root).as_posix()
            )
            return _bytes(path, limit)

        data = read(_REPORT, _SIZE)
        agent = read(_AGENT, 4096)
        r = ReleaseReport.model_validate_json(data)
        _require((data, agent) == _encode(r) and r.calibration_id == cid)
        _validate(r, ref, m)
        return r
    except (OSError, ValueError):
        raise RetrievalError("无法复核校准包", code="CALIBRATION_RELEASE_INVALID") from None


def read_release(
    catalog: IndexCatalog,
    ref: IndexReference,
    calibration_id: str,
    *,
    questions_sha256: str | None = None,
) -> ReleaseReport:
    """供下一阶段按指针中的完整身份读取，包括已激活或回滚目标。"""
    _require(bool(re.fullmatch("[0-9a-f]{64}", calibration_id)))
    report = _read(catalog, ref, calibration_id, calibration_id)
    _require(questions_sha256 is None or report.questions_sha256 == questions_sha256)
    return report


def _write(path: Path, data: bytes) -> None:
    with open(path, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def publish(
    catalog: IndexCatalog,
    report: ReleaseReport,
    *,
    guard: Callable[[Path], None],
    verify: Callable[[], None],
) -> bool:
    """调用方持有同一 writer 锁。返回 True 表示复用了已核验的相同包。"""
    catalog._held()
    ref = report.index
    _, m = pin_candidate(catalog, ref.build_id, ref)
    _validate(report, ref, m)
    cid = report.calibration_id
    final = _folder(catalog, ref, cid)
    name = "pending-" + uuid4().hex
    stage = _folder(catalog, ref, name)
    for folder in (final, stage):
        for leaf in (_REPORT, _AGENT):
            guard(folder / leaf)
    if final.exists():
        _require(read_release(catalog, ref, cid) == report)
        verify()
        catalog._held()
        return True
    data, agent = _encode(report)
    _require(len(data) <= _SIZE and len(agent) <= 4096)
    stage.mkdir(parents=True, mode=0o700)
    try:
        _write(stage / _REPORT, data)
        _write(stage / _AGENT, agent)
        _require(_read(catalog, ref, name, cid) == report)
        verify()
        for attempt in range(4):
            catalog._held()
            pin_candidate(catalog, ref.build_id, ref)
            _require(not _folder(catalog, ref, cid).exists())
            try:
                stage.rename(final)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                sleep(0.05 * (attempt + 1))
            except OSError:
                if not stage.exists() or final.exists():
                    raise RetrievalError(
                        "请核对本地校准包", code="CALIBRATION_WRITE_UNKNOWN"
                    ) from None
                raise
        try:
            _require(read_release(catalog, ref, cid) == report)
        except Exception:
            raise RetrievalError("请核对本地校准包", code="CALIBRATION_WRITE_UNKNOWN") from None
        return False
    finally:
        if stage.exists():
            with suppress(OSError):
                (stage / _REPORT).unlink(missing_ok=True)
                (stage / _AGENT).unlink(missing_ok=True)
                stage.rmdir()
