"""业务知识库与隔离验收的边界。API 与 CLI 共享索引身份和校准档读取。"""

import hashlib
import os
import stat
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit

from knowledge_base_agent.config.settings import PROJECT_ROOT, Settings
from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.documents.storage import LocalStorage
from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
from knowledge_base_agent.retrieval.models import ActiveIndex, IndexScope, SearchCalibration
from knowledge_base_agent.retrieval.release import read_release
from knowledge_base_agent.retrieval.token_budget import digest

ACCEPT_DB = "knowledge_base_agent_stage5b_accept"
ACCEPT_MILVUS_DB = "kba_stage5b_accept"
ACCEPT_DIR = "data/stage5b_accept"
ACCEPT_PREFIX = "kba_5b_accept"
ACCEPT_USER = "stage5b_accept_user"
CHAT_ACCEPT_DB = "knowledge_base_agent_stage6_accept"
BUSINESS_MILVUS_DB = "default"
_RESERVED_DB = {ACCEPT_DB, "knowledge_base_agent_stage5b_eval", CHAT_ACCEPT_DB}


def index_database(profile: str) -> str:
    """仅允许两个索引档位。评测库由独立入口管理。"""
    if profile == "business":
        return BUSINESS_MILVUS_DB
    if profile == "acceptance":
        return ACCEPT_MILVUS_DB
    raise RetrievalError("未知索引档位", code="INDEX_PROFILE_MISMATCH")


def _reserved_uri(cfg: Settings) -> bool:
    # 显式选择业务库时，也拒绝 URI 中残留的隔离库和认证库。
    try:
        uri = urlsplit(cfg.mongo.uri.get_secret_value().strip())
        names = [unquote(uri.path).strip("/").split(".", 1)[0]]
        names.extend(v for k, v in parse_qsl(uri.query) if k.casefold() == "authsource")
        milvus = urlsplit(cfg.milvus.uri.strip())
        return any(name.strip().casefold() in _RESERVED_DB for name in names) or bool(
            milvus.path not in {"", "/"} or milvus.query or milvus.fragment
        )
    except ValueError:
        return True


def _linked_root(path: Path) -> bool:
    # LocalStorage 解析根目录之后才逐级检查子路径。先检查未解析的 DATA_DIR。
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            return True
    return False


def business_storage(cfg: Settings) -> LocalStorage:
    """在业务入口打开 Mongo、建索引或加载模型之前拒绝混用隔离配置。"""
    if (
        cfg.mongo.database.strip().casefold() in _RESERVED_DB
        or _reserved_uri(cfg)
        or cfg.retrieval.collection_prefix.casefold() in {ACCEPT_PREFIX, "kba_5b_eval"}
        or cfg.app.default_user_id.strip().casefold()
        in {ACCEPT_USER, "stage5b_eval_user", "stage5b_eval_sentinel"}
        or _linked_root(PROJECT_ROOT / cfg.app.data_dir)
    ):
        raise RetrievalError("业务与隔离配置混用", code="INDEX_PROFILE_MISMATCH")
    storage = LocalStorage(cfg.app.data_dir, cfg.document.max_file_bytes, project_root=PROJECT_ROOT)
    isolated = {(PROJECT_ROOT / folder).resolve() for folder in (ACCEPT_DIR, "data/stage5b_eval")}
    if any(storage.root.is_relative_to(path) for path in isolated):
        raise RetrievalError("业务目录与隔离目录混用", code="INDEX_PROFILE_MISMATCH")
    return storage


def index_scope(settings: Settings, storage: LocalStorage) -> IndexScope:
    user = settings.app.default_user_id
    # 不将 URI 或密钥写入清单。Mongo 只取集群地址，排除认证信息及连接参数。
    cluster = settings.mongo.uri.get_secret_value().split("://", 1)[-1].rsplit("@", 1)[-1]
    return IndexScope(
        user_key=hashlib.sha256(user.encode("utf-8")).hexdigest(),
        prefix=settings.retrieval.collection_prefix,
        environment=digest(
            [
                cluster.split("/", 1)[0].split("?", 1)[0].lower(),
                settings.mongo.database,
                os.path.normcase(str(storage.root)),
                settings.milvus.uri.strip().rstrip("/"),
                index_database(
                    "acceptance" if settings.mongo.database == ACCEPT_DB else "business"
                ),
            ]
        ),
    )


def read_calibration(
    catalog: IndexCatalog, *, pointer: ActiveIndex | None = None
) -> SearchCalibration:
    """校准和索引共享同一个快照。V2 缺件、损坏或换代时不允许退回全局文件。"""
    active = catalog.active()
    if pointer is not None and active != pointer:
        raise RetrievalError("活动版本已变化", code="INDEX_ACTIVE_CHANGED")
    if active is None:
        raise RetrievalError("尚未发布索引", code="INDEX_NOT_READY")
    if active.schema_version == 2:
        cid = active.current_calibration_id
        if not cid:
            raise RetrievalError("缺少校准包", code="CALIBRATION_MISMATCH")
        item = read_release(catalog, active.current, cid).agent()
    else:
        item = _legacy_calibration(catalog)
    if catalog.active() != active:
        raise RetrievalError("活动版本已变化", code="INDEX_ACTIVE_CHANGED")
    return item


def _legacy_calibration(catalog: IndexCatalog) -> SearchCalibration:
    path = catalog.storage.resolve_path(f"{catalog.base}/reports/agent-calibration.json")
    try:
        with path.open("rb") as stream:
            raw = stream.read(4097)
        if len(raw) > 4096:
            raise ValueError
        item = SearchCalibration.model_validate_json(raw)
        if raw != item.model_dump_json().encode("utf-8"):
            raise ValueError
        return item
    except FileNotFoundError:
        raise RetrievalError("尚未校准", code="UNCALIBRATED") from None
    except (OSError, ValueError):
        raise RetrievalError("校准记录异常", code="CALIBRATION_MISMATCH") from None
