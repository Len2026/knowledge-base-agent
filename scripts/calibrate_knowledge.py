"""7.1c 个人库候选诊断与校准。题集和文件名清单只在当前用户的私有目录中流转。"""

import argparse
import json
import logging
import os
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from contextlib import ExitStack, nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, NoReturn

from knowledge_base_agent.bootstrap.knowledge_profile import (
    business_storage,
    index_database,
    index_scope,
)
from knowledge_base_agent.config.settings import PROJECT_ROOT, Settings, load_settings
from knowledge_base_agent.core.exceptions import AppError, RetrievalError
from knowledge_base_agent.documents.repository import MongoDocumentRepository, create_mongo_client
from knowledge_base_agent.integrations.bge import BGEEmbedder, BGEReranker, BGERuntime
from knowledge_base_agent.integrations.milvus.store import MilvusIndexStore, connect
from knowledge_base_agent.retrieval import business_calibration as bc
from knowledge_base_agent.retrieval import release
from knowledge_base_agent.retrieval.chunking import DocumentChunker
from knowledge_base_agent.retrieval.config import RERANKER, inspect_model
from knowledge_base_agent.retrieval.document_source import LocalDocumentSource
from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
from knowledge_base_agent.retrieval.index_service import current_recipe
from knowledge_base_agent.retrieval.models import SearchDiagnostic
from knowledge_base_agent.retrieval.search_service import SearchService, pin_candidate
from knowledge_base_agent.retrieval.token_budget import TokenBudget, digest
from scripts.index_documents import _prepare_encoder, _verify_inventory

_LIMIT = 2 * 1024 * 1024
_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}\.json")
Report = dict[str, Any]


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(2, "Invalid calibration arguments. See --help.\n")


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--profile", choices=("business",), required=True)
    parser.add_argument("--build-id", required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    for action in ("inventory", "locate", "check", "diagnose", "calibrate", "verify-active"):
        modes.add_argument("--" + action, dest="mode", action="store_const", const=action)
    parser.add_argument("--confirm-business", action="store_true", help="仅确认写本地候选校准包")
    parser.add_argument("--calibration-id", help="仅活动版本复测使用，指定预期校准 ID")
    parser.add_argument("--questions", help="私有目录下的草稿或已冻结 JSON 文件名")
    parser.add_argument("--output", help="inventory / locate 必填，diagnose 可选，禁止覆盖")
    raw = list(sys.argv[1:] if argv is None else argv)
    opts = [s.partition("=")[0] for s in raw if s.startswith("--")]
    args = parser.parse_args(raw)
    if (
        len(opts) != len(set(opts))
        or not re.fullmatch(r"[0-9a-f]{32}", args.build_id)
        or (args.mode != "inventory") != (args.questions is not None)
        or (args.mode == "calibrate") != args.confirm_business
        or (args.mode == "verify-active") != (args.calibration_id is not None)
        or (
            args.calibration_id is not None
            and not re.fullmatch("[0-9a-f]{64}", args.calibration_id)
        )
        or (
            args.mode != "diagnose"
            and (args.mode in {"inventory", "locate"}) != (args.output is not None)
        )
        or any(
            name is not None and not _NAME.fullmatch(name) for name in (args.questions, args.output)
        )
    ):
        parser.error("invalid")
    return args


def _path(catalog: IndexCatalog, bid: str, name: str) -> Path:
    key = f"{catalog.base}/private/{bid}/{name}"
    path = catalog.storage.resolve_path(key)
    _guard(path)
    return path


def _guard(path: Path) -> None:
    root = next((p for p in path.parents if (p / ".git").exists()), None)
    if path.is_relative_to(PROJECT_ROOT):
        root = PROJECT_ROOT
    if root is not None:
        result = subprocess.run(
            ["git", "check-ignore", "-q", "--", path.relative_to(root).as_posix()],
            cwd=root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        if result.returncode != 0:
            raise RetrievalError("私人文件必须被 Git 忽略", code="PRIVATE_PATH_UNSAFE")


def _read(path: Path) -> bytes:
    if not path.is_file() or path.stat().st_nlink != 1:
        raise RetrievalError("私人文件不存在或链接不安全", code="PRIVATE_INPUT_INVALID")
    with path.open("rb") as stream:
        raw = stream.read(_LIMIT + 1)
    if not 0 < len(raw) <= _LIMIT:
        raise RetrievalError("题集大小不合法", code="PRIVATE_INPUT_INVALID")
    return raw


def _save(path: Path, data: Report) -> None:
    raw = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    if len(raw) > _LIMIT:
        raise RetrievalError("私人输出过大", code="PRIVATE_OUTPUT_TOO_LARGE")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        with open(path, "xb", opener=_private_opener) as stream:
            stream.write(raw)
    except FileExistsError:
        raise RetrievalError("禁止覆盖", code="PRIVATE_OUTPUT_EXISTS") from None


def _private_opener(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


def _diagnose(
    cfg: Settings,
    candidate: bc.Candidate,
    prepared: bc.Prepared,
    *,
    calibrating: bool,
    verify: Callable[[], None],
    trace: Report | None,
) -> Report:
    settings = cfg.retrieval
    if (settings.recall_k, settings.top_k) != (20, 5):
        raise RetrievalError("诊断需要标准检索配置", code="CALIBRATION_SETTINGS_INVALID")
    with ExitStack() as stack:
        runtime = stack.enter_context(BGERuntime(settings, root=PROJECT_ROOT))
        if runtime.device != "cpu":
            raise RetrievalError("个人库校准仅使用 CPU", code="CALIBRATION_SETTINGS_INVALID")
        recipe = candidate.manifest.recipe
        if current_recipe(runtime) != recipe:
            raise RetrievalError("候选配方已变", code="INDEX_RECIPE_CHANGED")
        _prepare_encoder(runtime, recipe)
        rank = runtime.load(RERANKER)
        fingerprint = digest([rank, runtime.device, "sigmoid-v1"])

        def verify_models() -> None:
            info = inspect_model(settings.bge_reranker, RERANKER, PROJECT_ROOT)
            if current_recipe(runtime) != recipe or any(rank.get(k) != v for k, v in info.items()):
                raise RetrievalError("诊断期间模型已变", code="INDEX_RECIPE_CHANGED")

        remote = connect(cfg.milvus, database=index_database("business"))
        stack.callback(remote.close)
        store = MilvusIndexStore(remote, candidate.catalog.scope, cfg.milvus.collection)
        service = SearchService(
            candidate.source,
            DocumentChunker(runtime.budget),
            BGEEmbedder(runtime),
            BGEReranker(runtime),
            store,
            candidate.catalog,
            settings=settings,
            recipe=recipe,
            reranker_fingerprint=fingerprint,
        )

        def run() -> tuple[SearchDiagnostic, ...]:
            data = bc.diagnose(candidate, prepared, service, verify_models)
            store.ensure_loaded(candidate.manifest.target, candidate.manifest.collection_id)
            return data

        if not calibrating:
            results = run()
            if trace is not None:
                trace.update(
                    fingerprint=results[0].fingerprint,
                    trials=[t.model_dump(mode="json") for t in bc.trials(prepared, results, 0)],
                )
            return {"fingerprint": results[0].fingerprint, "results": bc.summary(prepared, results)}

        result = bc.calibrate(prepared, run)
        package = release.make_report(prepared, candidate.manifest, result, fingerprint)

        def before_write() -> None:
            verify_models()
            store.ensure_loaded(candidate.manifest.target, candidate.manifest.collection_id)
            verify()

        reused = release.publish(candidate.catalog, package, guard=_guard, verify=before_write)
        choice = result.choice
        return {
            "calibration_id": package.calibration_id,
            "min_score": choice.percent / 100,
            "interval": [choice.low / 100, choice.high / 100],
            "boundary_sensitive": choice.low == choice.high,
            "replayed": True,
            "reused": reused,
            "fingerprint": result.fingerprint,
            "grid_points": len(result.grid),
            "requires_review": True,
        }


def _verify_active(cfg: Settings, args: argparse.Namespace, catalog: IndexCatalog) -> Report:
    """只读正式检索复测，禁止用候选路径、服务端 LLM 或临时阈值代替。"""
    from knowledge_base_agent.bootstrap.retrieval_agent import open_search_service
    from knowledge_base_agent.retrieval.evaluation import coverage, keys

    pointer = catalog.active()
    if (
        pointer is None
        or pointer.schema_version != 2
        or pointer.current.build_id != args.build_id
        or pointer.current_calibration_id != args.calibration_id
    ):
        raise RetrievalError("活动发布不匹配", code="INDEX_ACTIVE_CHANGED")
    ref, m = catalog.read(args.build_id, pointer.current)
    path = _path(catalog, ref.build_id, args.questions)
    raw = _read(path)
    data = bc.parse_questions(raw, draft=False)
    if not isinstance(data, bc.FrozenSet):
        raise bc.QuestionError("QUESTIONS_INVALID")
    package = release.read_release(
        catalog, ref, args.calibration_id, questions_sha256=data.questions_sha256
    )
    if cfg.retrieval.min_score != package.agent().min_score:
        raise RetrievalError("阈值不匹配", code="CALIBRATION_MISMATCH")
    pos = neg = 0
    with open_search_service(
        cfg,
        catalog,
        database=index_database("business"),
        calibration=package.agent(),
        pointer=pointer,
    ) as service:
        candidate = bc.Candidate(ref, m, catalog, service.source)
        candidate.inventory()
        prepared = bc.prepare(data, candidate, service.chunker.budget)
        if len(package.replay) != len(data.questions):
            raise bc.QuestionError("CALIBRATION_REPLAY_MISMATCH")
        for n, (q, groups, expected) in enumerate(
            zip(data.questions, prepared.groups, package.replay, strict=True), 1
        ):
            result = service.search(q.query)
            ids = keys(result.hits)
            if (
                result.build_id != ref.build_id
                or ids != expected
                or (coverage(groups, ids) != len(groups) if groups else bool(ids))
            ):
                raise bc.QuestionError("CALIBRATION_REPLAY_MISMATCH", n)
            if groups:
                pos += 1
            else:
                neg += 1
        candidate.inventory()
        service._pin()
    if catalog.active() != pointer or _read(_path(catalog, ref.build_id, args.questions)) != raw:
        raise RetrievalError("复测期间版本变化", code="INDEX_ACTIVE_CHANGED")
    return {
        "build_id": ref.build_id,
        "generation": pointer.generation,
        "calibration_id": args.calibration_id,
        "min_score": package.agent().min_score,
        "questions_sha256": data.questions_sha256,
        "positives_passed": pos,
        "negatives_passed": neg,
        "documents": m.documents,
        "chunks": m.chunks,
    }


def _run(cfg: Settings, args: argparse.Namespace) -> Report:
    storage = business_storage(cfg)
    catalog = IndexCatalog(storage, index_scope(cfg, storage))
    if args.mode == "verify-active":
        return _verify_active(cfg, args, catalog)
    with catalog.writer() if args.mode == "calibrate" else nullcontext():
        return _execute(cfg, args, catalog)


def _execute(cfg: Settings, args: argparse.Namespace, catalog: IndexCatalog) -> Report:
    storage = catalog.storage
    ref, m = pin_candidate(catalog, args.build_id)
    output = _path(catalog, ref.build_id, args.output) if args.output else None
    if output is not None and output.exists():
        raise RetrievalError("输出已存在", code="PRIVATE_OUTPUT_EXISTS")
    file = _path(catalog, ref.build_id, args.questions) if args.questions else None
    raw = _read(file) if file else None
    data = bc.parse_questions(raw, draft=args.mode == "locate") if raw is not None else None
    report: Report = {
        "build_id": ref.build_id,
        "manifest_sha256": ref.manifest_sha256,
        "snapshot_sha256": m.snapshot.fingerprint,
        "documents": m.documents,
        "chunks": m.chunks,
    }
    if args.mode in ("check", "calibrate"):
        active = catalog.active()
        report.update(
            profile="business",
            mongo_database=cfg.mongo.database,
            milvus_database=index_database("business"),
            prefix=catalog.scope.prefix,
            environment=catalog.scope.environment[:12],
            user_key=catalog.scope.user_key[:12],
            current=active.current.build_id if active else None,
            previous=active.previous.build_id if active and active.previous else None,
            generation=m.base_generation,
        )
    artifact: Report | None = None
    with create_mongo_client(cfg.mongo) as client:
        user = cfg.app.default_user_id
        repo = MongoDocumentRepository(client, cfg.mongo.database, user_id=user)
        source = LocalDocumentSource(repo, storage, user_id=user)
        candidate = bc.Candidate(ref, m, catalog, source)
        _verify_inventory(cfg, client, m.snapshot)
        candidate.verify()
        inventory = candidate.inventory()
        if data is None:
            artifact = {**report, "items": inventory}
        else:
            budget = TokenBudget.from_local(cfg.retrieval, project_root=PROJECT_ROOT)
            prepared = bc.prepare(data, candidate, budget)
            frozen = prepared.frozen
            positive = sum(isinstance(q, bc.Positive) for q in frozen.questions)
            report.update(
                questions_sha256=frozen.questions_sha256,
                positives=positive,
                negatives=len(frozen.questions) - positive,
            )
            if args.mode == "locate":
                artifact = frozen.model_dump(mode="json")
            elif args.mode in ("diagnose", "calibrate"):

                def verify() -> None:
                    _verify_inventory(cfg, client, m.snapshot)
                    candidate.verify()
                    if _read(_path(catalog, ref.build_id, args.questions)) != raw:
                        raise RetrievalError("题集已变", code="QUESTIONS_STALE")

                if output is not None:
                    artifact = dict(report)
                report.update(
                    _diagnose(
                        cfg,
                        candidate,
                        prepared,
                        calibrating=args.mode == "calibrate",
                        verify=verify,
                        trace=artifact,
                    )
                )
                if args.mode == "calibrate":
                    return report
        _verify_inventory(cfg, client, m.snapshot)
        candidate.verify()
    if file is not None and _read(_path(catalog, ref.build_id, args.questions)) != raw:
        raise RetrievalError("题集已变", code="QUESTIONS_STALE")
    pin_candidate(catalog, ref.build_id, ref)
    if output is not None and artifact is not None:
        _save(_path(catalog, ref.build_id, args.output), artifact)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    before = logging.root.manager.disable
    report: Report = {"mode": args.mode, "ok": False}
    code = 0
    try:
        logging.disable(logging.CRITICAL)
        with (
            open(os.devnull, "w", encoding="utf-8") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            result = _run(load_settings(), args)
        report.update(result, ok=True)
    except KeyboardInterrupt:
        report["error_code"] = "INTERRUPTED"
        code = 130
    except AppError as exc:
        report["error_code"] = exc.code
        if isinstance(exc, bc.QuestionError) and exc.number is not None:
            report["question_number"] = exc.number
        code = 3 if isinstance(exc, RetrievalError) else 1
        if exc.code == "CALIBRATION_WRITE_UNKNOWN":
            code = 4
    except Exception:
        report["error_code"] = "CALIBRATION_OPERATION_FAILED"
        code = 1
    finally:
        logging.disable(before)
    print(json.dumps(report, ensure_ascii=True, allow_nan=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
