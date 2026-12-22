"""仅回放 D01–D08。记录按输入版本分开，固定集没有写入阈值的接口。"""

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from uuid import uuid4

from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.retrieval import ranking
from knowledge_base_agent.retrieval.evaluation import DEV, Gold, Report, check, coverage, keys
from knowledge_base_agent.retrieval.models import SearchCalibration, SearchDiagnostic
from knowledge_base_agent.retrieval.token_budget import digest


def choose(grid: Sequence[Sequence[int]]) -> int:
    check(
        len(grid) == 101
        and all(len(row) == 2 and all(type(v) is int and 0 <= v <= 4 for v in row) for row in grid),
        "CALIBRATION_MISMATCH",
    )
    valid = [i for i, (p, n) in enumerate(grid) if p >= 3 and n >= 3]
    check(bool(valid), "UNCALIBRATED")
    return max(valid, key=lambda i: (grid[i][0], grid[i][1], -i))


def calibrate(
    gold: Sequence[Gold], runs: Mapping[str, SearchDiagnostic], identity: Report
) -> Report:
    ids = [g.question.id for g in gold]
    check(
        ids == [f"D{i:02}" for i in range(1, 9)]
        and set(runs) == set(ids)
        and all(g.question.split == "dev" for g in gold)
        and [len(g.groups) for g in gold] == [1] * 4 + [0] * 4
        and identity["dev"] == DEV,
        "EVAL_DEV_ONLY",
    )
    check(
        all(
            d.fingerprint == identity["fingerprint"] and d.build_id == identity["build_id"]
            for d in runs.values()
        ),
        "CALIBRATION_MISMATCH",
    )
    grid = []
    for i in range(101):
        positive = negative = 0
        for g in gold:
            selected = keys(ranking.select(runs[g.question.id].ranked, 5, minimum=i / 100))
            if g.groups:
                positive += coverage(g.groups, selected) == len(g.groups)
            else:
                negative += not selected
        grid.append([positive, negative])
    winner = choose(grid)
    return {
        "identity": identity,
        "grid": grid,
        "min_score": winner / 100,
        "positive": grid[winner][0],
        "negative": grid[winner][1],
    }


def validated(record: Report, identity: Report, configured: float | None) -> SearchCalibration:
    if configured is None:
        raise RetrievalError("缺少校准阈值", code="UNCALIBRATED")
    try:
        check(record["identity"] == identity and identity["dev"] == DEV, "CALIBRATION_MISMATCH")
        grid = record["grid"]
        check(isinstance(grid, list), "CALIBRATION_MISMATCH")
        i = choose(grid)
        check(
            type(record["min_score"]) is float
            and configured == record["min_score"] == i / 100
            and grid[i] == [record["positive"], record["negative"]],
            "CALIBRATION_MISMATCH",
        )
        return SearchCalibration(fingerprint=identity["fingerprint"], min_score=configured)
    except (TypeError, KeyError, ValueError):
        raise RetrievalError("校准记录损坏", code="CALIBRATION_MISMATCH") from None


def persist(path: Path, payload: Report) -> None:
    """以独占创建的临时文件和同目录硬链接发布，已有记录永不覆盖。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(uuid4().hex + ".tmp")
    created = False
    raw = json.dumps(
        {"payload": payload, "sha256": digest(payload)},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()
    try:
        with tmp.open("xb") as stream:
            created = True
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)
    except FileExistsError:
        raise RetrievalError("已有同名报告", code="EVAL_REPORT_EXISTS") from None
    except OSError:
        raise RetrievalError("报告发布失败", code="EVAL_WRITE_FAILED") from None
    finally:
        if created:
            tmp.unlink(missing_ok=True)


def read_report(path: Path) -> Report:
    try:
        with path.open("rb") as stream:
            raw = stream.read(4_000_001)
        check(len(raw) <= 4_000_000, "EVAL_REPORT_INVALID")
        envelope = json.loads(raw)
        value = envelope["payload"]
        if isinstance(value, dict) and digest(value) == envelope["sha256"]:
            return value
    except FileNotFoundError:
        raise RetrievalError("尚无匹配报告", code="EVAL_REPORT_MISSING") from None
    except (OSError, KeyError, ValueError, TypeError, RecursionError):
        pass
    raise RetrievalError("报告损坏", code="EVAL_REPORT_INVALID")
