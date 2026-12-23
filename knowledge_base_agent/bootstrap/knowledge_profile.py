"""业务知识库与隔离验收的边界。API 与 CLI 共享索引身份和校准档读取。"""

import hashlib
import os

from knowledge_base_agent.config.settings import PROJECT_ROOT, Settings
from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.documents.storage import LocalStorage
from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
from knowledge_base_agent.retrieval.models import IndexScope, SearchCalibration
from knowledge_base_agent.retrieval.token_budget import digest

ACCEPT_DB = "knowledge_base_agent_stage5b_accept"
ACCEPT_MILVUS_DB = "kba_stage5b_accept"
ACCEPT_DIR = "data/stage5b_accept"
ACCEPT_PREFIX = "kba_5b_accept"
ACCEPT_USER = "stage5b_accept_user"
CHAT_ACCEPT_DB = "knowledge_base_agent_stage6_accept"


def business_storage(cfg: Settings) -> LocalStorage:
    """在业务入口打开 Mongo、建索引或加载模型之前拒绝混用隔离配置。"""
    storage = LocalStorage(cfg.app.data_dir, cfg.document.max_file_bytes, project_root=PROJECT_ROOT)
    isolated = {(PROJECT_ROOT / folder).resolve() for folder in (ACCEPT_DIR, "data/stage5b_eval")}
    if (
        cfg.mongo.database.strip().casefold()
        in {ACCEPT_DB, "knowledge_base_agent_stage5b_eval", CHAT_ACCEPT_DB}
        or cfg.retrieval.collection_prefix.casefold() in {ACCEPT_PREFIX, "kba_5b_eval"}
        or cfg.app.default_user_id.strip().casefold()
        in {ACCEPT_USER, "stage5b_eval_user", "stage5b_eval_sentinel"}
        or any(storage.root.is_relative_to(path) for path in isolated)
    ):
        raise RetrievalError("业务与隔离配置混用", code="INDEX_PROFILE_MISMATCH")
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
                ACCEPT_MILVUS_DB if settings.mongo.database == ACCEPT_DB else "default",
            ]
        ),
    )


def read_calibration(catalog: IndexCatalog) -> SearchCalibration:
    """只读取 5B.8 通过复核后在当前用户目录发布的最小校准记录。"""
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
