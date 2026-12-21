"""5B 环境检查和本地模型探针。只有 --probe-milvus 允许写入独立临时集合。"""

import argparse
import json
import logging
import math
import os
import re
from collections.abc import Callable, Sequence
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import monotonic, sleep
from typing import Any, NoReturn
from urllib.parse import urlsplit
from uuid import uuid4

from knowledge_base_agent.config.settings import PROJECT_ROOT, Settings, load_settings
from knowledge_base_agent.core.exceptions import ConfigurationError, RetrievalError
from knowledge_base_agent.documents.repository import create_mongo_client
from knowledge_base_agent.integrations.milvus.schema import (
    DIMENSION,
    INDEX_NAME,
    METRIC,
    PRIMARY,
    SCALARS,
    VECTOR,
    build_indexes,
    build_schema,
)
from knowledge_base_agent.retrieval.config import EMBEDDER, RERANKER, inspect_model

Report = dict[str, Any]
_RPC = 10
_INDEX_WAIT = 60
_WAIT = 60
_PREFIX = "kba_probe_"


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(
            2, "Choose exactly one of --check, --probe-models or --probe-milvus. See --help.\n"
        )


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise RetrievalError("检索环境验收失败", code=code)


def _package(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "missing"


def _mongo(settings: Settings) -> Report:
    name = settings.mongo.database
    _require(bool(settings.mongo.uri.get_secret_value().strip()), "MONGO_URI_MISSING")
    _require(bool(name.strip()), "MONGO_DATABASE_MISSING")
    with create_mongo_client(settings.mongo) as client:
        reply = client[name].command("ping")
        _require(reply.get("ok") == 1, "MONGO_PING_FAILED")
    return {"database": name if re.fullmatch(r"[\w.-]{1,63}", name) else "<configured>"}


def _device(settings: Settings) -> Report:
    import torch

    choice = settings.retrieval.device
    cuda = torch.cuda.is_available()
    _require(choice != "cuda:0" or cuda, "CUDA_UNAVAILABLE")
    return {"requested": choice, "selected": "cuda:0" if cuda and choice != "cpu" else "cpu"}


def _check_one(operation: Callable[[], Report], fallback: str) -> Report:
    try:
        return {"ok": True, **operation()}
    except RetrievalError as exc:
        return {"ok": False, "error_code": exc.code}
    except Exception:
        return {"ok": False, "error_code": fallback}


def _connect(settings: Settings) -> Any:
    from pymilvus import MilvusClient

    config = settings.milvus
    # 避免误把空 URI 连接到 localhost，或将本地文件路径解释成 Milvus Lite。
    uri = config.uri.strip()
    try:
        target = urlsplit(uri)
        valid = bool(
            target.scheme in {"http", "https"}
            and target.hostname
            and target.port
            and target.username is None
            and target.path in {"", "/"}
            and not target.query
            and not target.fragment
        )
    except ValueError:
        valid = False
    _require(valid, "MILVUS_URI_INVALID")
    return MilvusClient(
        uri=uri, token=config.token.get_secret_value(), db_name="default", timeout=_RPC
    )


def _rows(build: str) -> list[Report]:
    """外用户与错误批次的相似度更高，过滤任一维度失效都会被发现。"""
    samples = (
        ("a", build, 0.8, 0.6),
        ("a", build, 0.6, 0.8),
        ("b", build, 1.0, 0.0),
        ("a", uuid4().hex, 1.0, 0.0),
    )
    return [
        {
            PRIMARY: f"{i + 1:064x}",
            "user_key": user * 64,
            "build_id": batch,
            "document_id": str(uuid4()),
            "attempt_count": 1,
            "content_sha256": "c" * 64,
            "chunk_sha256": "d" * 64,
            "chunk_no": i,
            "start_char": i * 10,
            "end_char": i * 10 + 10,
            VECTOR: [x, y] + [0.0] * (DIMENSION - 2),
        }
        for i, (user, batch, x, y) in enumerate(samples)
    ]


def _wait_index(client: Any, name: str) -> None:
    """主动轮询描述，避免 SDK 默认等待路径额外依赖 AllocTimestamp。"""
    end = monotonic() + _INDEX_WAIT
    while (left := end - monotonic()) > 0:
        info = client.describe_index(
            collection_name=name, index_name=INDEX_NAME, timeout=min(left, _RPC)
        )
        if info:
            _require(info.get("state") != "Failed", "MILVUS_INDEX_FAILED")
            if info.get("state") == "Finished":
                _require(
                    info.get("field_name") == VECTOR
                    and info.get("index_name") == INDEX_NAME
                    and info.get("index_type") == "FLAT"
                    and info.get("metric_type") == METRIC,
                    "MILVUS_INDEX_MISMATCH",
                )
                return
        sleep(min(0.5, left))
    raise RetrievalError("等待索引就绪超时", code="MILVUS_INDEX_TIMEOUT")


def _wait_loaded(client: Any, name: str) -> None:
    from pymilvus.client.types import LoadState

    end = monotonic() + _WAIT
    while (left := end - monotonic()) > 0:
        state = client.get_load_state(collection_name=name, timeout=min(left, _RPC))["state"]
        if state == LoadState.Loaded:
            return
        sleep(min(0.5, left))
    raise RetrievalError("等待集合加载超时", code="MILVUS_LOAD_TIMEOUT")


def _verify_reads(client: Any, name: str, rows: list[Report], info: Report) -> None:
    info["step"] = "get"
    common = {"collection_name": name, "timeout": _RPC, "consistency_level": "Strong"}
    expected = {row[PRIMARY]: {key: row[key] for key in SCALARS} for row in rows}
    found = client.get(ids=list(expected), output_fields=list(SCALARS), **common)
    actual = {row[PRIMARY]: {key: row[key] for key in SCALARS} for row in found}
    _require(len(found) == len(rows) and actual == expected, "MILVUS_READBACK_MISMATCH")
    info["step"] = "count"
    count = client.query(filter="", output_fields=["count(*)"], **common)
    _require(len(count) == 1 and count[0]["count(*)"] == len(rows), "MILVUS_COUNT_MISMATCH")
    info["row_count"] = len(rows)
    info["step"] = "search"
    user = rows[0]["user_key"]
    build = rows[0]["build_id"]
    result = client.search(
        data=[[1.0] + [0.0] * (DIMENSION - 1)],
        anns_field=VECTOR,
        filter=f'user_key == "{user}" and build_id == "{build}"',
        output_fields=["user_key", "build_id"],
        search_params={"metric_type": METRIC, "params": {}},
        limit=len(rows),
        **common,
    )
    _require(len(result) == 1 and len(result[0]) == 2, "MILVUS_FILTER_MISMATCH")
    for hit, want in zip(result[0], rows[:2], strict=True):
        entity = hit["entity"]
        _require(
            entity["user_key"] == user and entity["build_id"] == build,
            "MILVUS_FILTER_MISMATCH",
        )
        _require(
            hit.get(PRIMARY, hit.get("id")) == want[PRIMARY]
            and math.isclose(float(hit["distance"]), want[VECTOR][0], abs_tol=1e-4),
            "MILVUS_RANK_MISMATCH",
        )
    info.update(filtered_hits=2, consistency="Strong", metric=METRIC, dimension=DIMENSION)


def _owned_id(client: Any, name: str, marker: str) -> int:
    details = client.describe_collection(collection_name=name, timeout=_RPC)
    identifier = details.get("collection_id")
    if (
        not re.fullmatch(r"kba_probe_[0-9a-f]{32}", name)
        or details.get("collection_name") != name
        or details.get("description") != marker
        or type(identifier) is not int
        or identifier <= 0
    ):
        raise RetrievalError("无法确认临时集合归属", code="MILVUS_OWNER_UNKNOWN")
    return identifier


def _write_probe(client: Any, protected: str, info: Report) -> None:
    """只处理本次随机集合。创建、归属或清理结果不明确时保留名称供人工核对。"""
    name = _PREFIX + uuid4().hex
    marker = "stage5b:" + uuid4().hex
    info.update(step="preflight", collection=name, cleanup="not_created")
    _require(name != protected.strip(), "MILVUS_PROTECTED_COLLECTION")
    _require(not client.has_collection(collection_name=name, timeout=_RPC), "MILVUS_NAME_COLLISION")
    info["step"] = "schema"
    schema = build_schema(marker)
    indexes = build_indexes()
    rows = _rows(uuid4().hex)
    info.update(step="create", cleanup="unknown")
    client.create_collection(
        collection_name=name, schema=schema, consistency_level="Strong", timeout=_RPC
    )
    info["step"] = "ownership"
    identifier = _owned_id(client, name, marker)
    try:
        info["step"] = "index"
        client.create_index(
            collection_name=name, index_params=indexes, timeout=_INDEX_WAIT, sync=False
        )
        info["step"] = "wait_index"
        _wait_index(client, name)
        info["index"] = "FLAT"
        info["step"] = "insert"
        written = client.insert(collection_name=name, data=rows, timeout=_RPC)
        _require(
            written["insert_count"] == len(rows)
            and set(written["ids"]) == {row[PRIMARY] for row in rows},
            "MILVUS_INSERT_MISMATCH",
        )
        info["step"] = "flush"
        client.flush(collection_name=name, timeout=_WAIT)
        info["step"] = "load"
        client.load_collection(collection_name=name, timeout=_WAIT)
        info["step"] = "wait_loaded"
        _wait_loaded(client, name)
        _verify_reads(client, name, rows, info)
        info["step"] = "cleanup"
    finally:
        try:
            _require(_owned_id(client, name, marker) == identifier, "MILVUS_OWNER_CHANGED")
            client.drop_collection(collection_name=name, timeout=_RPC)
            _require(
                not client.has_collection(collection_name=name, timeout=_RPC),
                "MILVUS_DROP_UNCONFIRMED",
            )
            info["cleanup"] = "removed"
        except Exception as exc:
            info["cleanup_diagnostic"] = _diagnostic(exc)
            info["cleanup"] = "unconfirmed"
            info["cleanup_error"] = "MILVUS_CLEANUP_UNCONFIRMED"
    _require(info["cleanup"] == "removed", "MILVUS_CLEANUP_UNCONFIRMED")


def _diagnostic(error: Exception) -> Report:
    """仅保留已知驱动类型和整数状态码，禁止透传 message、details 或请求参数。"""
    kind = type(error).__name__
    if kind not in {
        "MilvusException",
        "MilvusUnavailableException",
        "MilvusTimeoutError",
        "ConnectError",
        "ConnectionConfigException",
        "ParamError",
        "DataNotMatchException",
        "TimeoutError",
        "PermissionError",
        "ImportError",
        "ModuleNotFoundError",
        "_InactiveRpcError",
        "_MultiThreadedRendezvous",
        "TypeError",
        "KeyError",
        "ValueError",
        "AttributeError",
        "ConnectionError",
    }:
        kind = "OtherError"
    extra: Report = {"driver_error": kind}
    code = getattr(error, "code", None)
    if isinstance(code, int) and not isinstance(code, bool):
        extra["driver_code"] = int(code)
    return extra


def _milvus(settings: Settings, write: bool) -> Report:
    info: Report = {"ok": False, "step": "connect", "database": "default"}
    client = None
    try:
        client = _connect(settings)
        info["step"] = "version"
        server = str(client.get_server_version(timeout=_RPC)).strip().removeprefix("pkg/")
        _require(
            bool(re.fullmatch(r"v?\d+\.\d+\.\d+(?:[-+][\w.-]+)?", server)), "MILVUS_VERSION_INVALID"
        )
        info["server_version"] = server
        info["target_match"] = server.removeprefix("v") == "2.5.5"
        info["step"] = "list"
        info["collection_count"] = len(client.list_collections(timeout=_RPC))
        if write:
            _write_probe(client, settings.milvus.collection, info)
        info.update(step="done", ok=True)
    except KeyboardInterrupt:
        info["error_code"] = "INTERRUPTED"
    except RetrievalError as exc:
        info["error_code"] = exc.code
    except Exception as exc:
        info["error_code"] = "MILVUS_OPERATION_FAILED"
        info.update(_diagnostic(exc))
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                info["close_error"] = "MILVUS_CLOSE_FAILED"
                info.setdefault("error_code", "MILVUS_CLOSE_FAILED")
                info["ok"] = False
    return info


def run(settings: Settings, *, probe: bool, root: Path = PROJECT_ROOT) -> Report:
    """只读检查逐项收集诊断。写探针完全不依赖模型和 MongoDB 服务。"""
    report: Report = {
        "mode": "probe-milvus" if probe else "check",
        "pymilvus": _package("pymilvus"),
    }
    checks: dict[str, Report] = {"milvus": _milvus(settings, probe)}
    if not probe and checks["milvus"].get("error_code") != "INTERRUPTED":
        cfg = settings.retrieval
        report.update(
            flagembedding=_package("FlagEmbedding"),
            threshold_configured=cfg.min_score is not None,
        )
        checks["mongodb"] = _check_one(lambda: _mongo(settings), "MONGO_CHECK_FAILED")
        checks["device"] = _check_one(lambda: _device(settings), "DEVICE_CHECK_FAILED")
        for key, path, spec in (
            ("BGE_M3", cfg.bge_m3, EMBEDDER),
            ("BGE_RERANKER", cfg.bge_reranker, RERANKER),
        ):
            item = _check_one(
                partial(inspect_model, path, spec, root),
                "MODEL_CHECK_FAILED",
            )
            checks[key] = {"expected": spec.model_id, **item}
    report["checks"] = checks
    report["ok"] = all(item["ok"] for item in checks.values()) and (
        probe or report.get("flagembedding") != "missing"
    )
    return report


def _probe_models(settings: Settings, root: Path = PROJECT_ROOT) -> Report:
    """只测本地推理。计时含 CPU 回读，不计进程启动和配置解析。"""
    from knowledge_base_agent.integrations.bge import BGEEmbedder, BGEReranker, BGERuntime

    cfg = settings.retrieval
    started = monotonic()
    elapsed: dict[str, float] = {}
    report: Report = {
        "mode": "probe-models",
        "ok": False,
        "requested": cfg.device,
        "embed_batch": cfg.embed_batch,
        "rerank_batch": cfg.rerank_batch,
        "flagembedding": _package("FlagEmbedding"),
        "torch": _package("torch"),
        "tokenizers": _package("tokenizers"),
        "timing_ms": elapsed,
    }
    query = "夜间巡检从几点开始？"
    passages = ["夜间巡检从晚上二十二点开始，每两小时一次。", "苹果和香蕉都属于水果。"]

    def timed(name: str, call: Callable[[], Any]) -> Any:
        report["step"] = name
        before = monotonic()
        try:
            return call()
        finally:
            elapsed[name] = round((monotonic() - before) * 1000, 3)

    try:
        with BGERuntime(cfg, root=root) as runtime:
            device = timed("device", lambda: runtime.device)
            report.update(device=device, precision="fp32" if device == "cpu" else "fp16")
            report["settings_fingerprint"] = timed("tokenizers", lambda: runtime.budget.fingerprint)
            embedder = BGEEmbedder(runtime)
            reranker = BGEReranker(runtime)
            report["embedder"] = timed("embed_load", lambda: runtime.load(EMBEDDER))
            vecs = timed("embed_documents", lambda: embedder.embed_documents(passages))
            q = timed("embed_query", lambda: embedder.embed_query(query))
            report["step"] = "verify_vectors"
            rows = [*vecs, q]
            norms = [math.hypot(*row) for row in rows]
            _require(
                len(rows) == 3
                and all(len(row) == DIMENSION for row in rows)
                and all(math.isclose(n, 1.0, abs_tol=1e-5) for n in norms),
                "EMBED_OUTPUT_INVALID",
            )
            report.update(
                shape=[len(vecs), DIMENSION],
                query_dim=len(q),
                norms=norms,
                cosine=[sum(a * b for a, b in zip(q, row, strict=True)) for row in vecs],
            )
            report["reranker"] = timed("rerank_load", lambda: runtime.load(RERANKER))
            scores = timed("rerank", lambda: reranker.score(query, passages))
            report.update(step="verify_ranking", positive=scores[0], negative=scores[1])
            _require(scores[0] > scores[1], "RERANK_ORDER_INVALID")
            report["step"] = "close"
        report.update(ok=True, step="done")
    except RetrievalError as exc:
        report["error_code"] = exc.code
    except KeyboardInterrupt:
        report["error_code"] = "INTERRUPTED"
    except Exception:
        report["error_code"] = "MODEL_PROBE_FAILED"
    finally:
        elapsed["total"] = round((monotonic() - started) * 1000, 3)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = _Parser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="Read-only environment check.")
    modes.add_argument(
        "--probe-milvus",
        action="store_true",
        help="Create, test and drop one new, isolated temporary collection.",
    )
    modes.add_argument(
        "--probe-models",
        action="store_true",
        help="Run local BGE inference without database access.",
    )
    args = parser.parse_args(argv)
    previous = logging.root.manager.disable
    report: Report
    try:
        # 第三方驱动可能在错误信息中输出 URI，不透传其日志或异常文本。
        logging.disable(logging.CRITICAL)
        with open(os.devnull, "w", encoding="utf-8") as sink:
            with redirect_stdout(sink), redirect_stderr(sink):
                settings = load_settings()
                if args.probe_models:
                    report = _probe_models(settings)
                else:
                    report = run(settings, probe=args.probe_milvus)
    except KeyboardInterrupt:
        report = {"ok": False, "error_code": "INTERRUPTED"}
    except (ConfigurationError, OSError, UnicodeError):
        report = {"ok": False, "error_code": "CONFIGURATION_ERROR"}
    except Exception:
        report = {"ok": False, "error_code": "RETRIEVAL_CHECK_FAILED"}
    finally:
        logging.disable(previous)
    print(json.dumps(report, ensure_ascii=True, allow_nan=False))
    milvus = report.get("checks", {}).get("milvus", {})
    if "INTERRUPTED" in (report.get("error_code"), milvus.get("error_code")):
        return 130
    if milvus.get("cleanup") in ("unknown", "unconfirmed"):
        return 4
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
