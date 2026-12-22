"""5B.5 只创建全新集合。没有修改已有行、删除、释放或重命名接口。"""

import hashlib
import math
import struct
from collections.abc import Iterable, Sequence
from itertools import islice
from queue import Empty, Queue
from threading import Thread
from time import monotonic, sleep
from typing import Any
from urllib.parse import urlsplit

from knowledge_base_agent.config.settings import MilvusSettings
from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.integrations.milvus.schema import (
    DIMENSION,
    INDEX_NAME,
    INTEGERS,
    METRIC,
    PRIMARY,
    SCALARS,
    STRINGS,
    VECTOR,
    build_indexes,
    build_schema,
)
from knowledge_base_agent.retrieval.models import ChunkMetadata, IndexScope, PhysicalIndex
from knowledge_base_agent.retrieval.token_budget import digest

RPC = 10
WAIT = 60
BATCH = 256
SCHEMA_HASH = digest(
    [
        1,
        STRINGS,
        INTEGERS,
        PRIMARY,
        VECTOR,
        DIMENSION,
        INDEX_NAME,
        "FLAT",
        METRIC,
        False,
        False,
        "Strong",
    ]
)
Row = dict[str, Any]


def _require(ok: bool, code: str) -> None:
    if not ok:
        raise RetrievalError("向量索引检查失败", code=code)


def connect(settings: MilvusSettings, *, database: str) -> Any:
    from pymilvus import MilvusClient

    _require(
        bool(database) and database.isascii() and database.replace("_", "").isalnum(),
        "MILVUS_DATABASE_INVALID",
    )
    uri = settings.uri.strip()
    try:
        u = urlsplit(uri)
        valid = bool(
            u.scheme in {"http", "https"}
            and u.hostname
            and u.port
            and u.username is None
            and not u.query
            and not u.fragment
            and u.path in {"", "/"}
        )
    except ValueError:
        valid = False
    _require(valid, "MILVUS_URI_INVALID")
    return MilvusClient(
        uri=uri,
        token=settings.token.get_secret_value(),
        db_name=database,
        timeout=RPC,
        grpc_options={"grpc.enable_retries": 0},
    )


def scalars(target: PhysicalIndex, meta: ChunkMetadata) -> Row:
    return {
        **meta.model_dump(include=set(SCALARS) - {"build_id", "user_key"}),
        "user_key": target.scope.user_key,
        "build_id": target.build_id,
    }


def _vector(values: Sequence[float]) -> list[float]:
    row = [float(v) for v in values]
    _require(
        len(row) == DIMENSION and math.isclose(math.hypot(*row), 1.0, abs_tol=1e-4),
        "INDEX_VECTOR_INVALID",
    )
    return row


def _insert_once(client: Any, name: str, rows: list[Row]) -> Row:
    """3.0.4 有数值 timeout 时按时间重试，故写请求设零次重试并独立限制等待。"""
    result: Queue[Row | None] = Queue(maxsize=1)

    def send() -> None:
        try:
            reply = client.insert(
                collection_name=name,
                data=rows,
                timeout=None,
                retry_times=0,
                retry_on_rate_limit=False,
            )
        except Exception:
            reply = None
        result.put(reply)

    Thread(target=send, name="milvus-insert", daemon=True).start()
    try:
        reply = result.get(timeout=RPC)
    except Empty:
        reply = None
    if not isinstance(reply, dict):
        raise RetrievalError("写入结果未知，放弃本构建", code="INDEX_INSERT_UNKNOWN")
    return reply


def _check_schema(details: Row) -> None:
    from pymilvus import DataType

    fields = details.get("fields", [])
    expected = {name: (DataType.VARCHAR, size) for name, size in STRINGS}
    expected.update({key: (DataType.INT64, 0) for key in INTEGERS})
    expected[VECTOR] = (DataType.FLOAT_VECTOR, DIMENSION)
    code = "INDEX_SCHEMA_MISMATCH"
    _require(
        details.get("auto_id") is False
        and details.get("enable_dynamic_field") is False
        and details.get("consistency_level_name") == "Strong"
        and len(fields) == len(expected)
        and {f["name"] for f in fields} == set(expected),
        code,
    )
    for f in fields:
        name = f["name"]
        kind, size = expected[name]
        key = "dim" if name == VECTOR else "max_length"
        _require(
            f["type"] == kind
            and not f.get("auto_id")
            and not f.get("nullable")
            and bool(f.get("is_primary")) == (name == PRIMARY)
            and (not size or str(f["params"].get(key)) == str(size)),
            code,
        )


class MilvusIndexStore:
    """创建时绑定集合 ID。禁止用已有的构建清单取得写权限。"""

    def __init__(self, client: Any, scope: IndexScope, protected: str = "knowledge_chunks"):
        self.client = client
        self.scope = scope
        self.protected = {"knowledge_chunks", protected.strip()}
        self._writer: tuple[PhysicalIndex, int] | None = None
        self._ids: set[str] = set()

    def _name(self, target: PhysicalIndex) -> str:
        checked = PhysicalIndex.model_validate(target.model_dump())
        _require(
            checked.scope == self.scope and checked.collection not in self.protected,
            "INDEX_SCOPE_MISMATCH",
        )
        return checked.collection

    def _identify(self, target: PhysicalIndex, expected: int | None = None) -> int:
        name = self._name(target)
        data = self.client.describe_collection(collection_name=name, timeout=RPC)
        key = data.get("collection_id")
        if (
            type(key) is not int
            or key <= 0
            or data.get("collection_name") != name
            or data.get("description") != target.marker
            or (expected is not None and key != expected)
        ):
            raise RetrievalError("无法核对集合归属", code="INDEX_OWNER_MISMATCH")
        _check_schema(data)
        return key

    def _ready_index(self, name: str) -> None:
        deadline = monotonic() + WAIT
        while (left := deadline - monotonic()) > 0:
            state = self.client.describe_index(
                collection_name=name, index_name=INDEX_NAME, timeout=min(RPC, left)
            )
            if state and state.get("state") == "Finished":
                _require(
                    state.get("index_type") == "FLAT"
                    and state.get("index_name") == INDEX_NAME
                    and state.get("field_name") == VECTOR
                    and state.get("metric_type") == METRIC,
                    "INDEX_SCHEMA_MISMATCH",
                )
                return
            _require(not state or state.get("state") != "Failed", "INDEX_CREATE_FAILED")
            sleep(min(0.5, left))
        raise RetrievalError("索引等待超时", code="INDEX_TIMEOUT")

    def create(self, target: PhysicalIndex) -> int:
        name = self._name(target)
        _require(
            self._writer is None
            and self.client.has_collection(collection_name=name, timeout=RPC) is False,
            "INDEX_COLLISION",
        )
        self.client.create_collection(
            collection_name=name,
            schema=build_schema(target.marker),
            consistency_level="Strong",
            timeout=RPC,
        )
        key = self._identify(target)
        self.client.create_index(
            collection_name=name, index_params=build_indexes(), timeout=WAIT, sync=False
        )
        self._ready_index(name)
        self._writer = (target, key)
        self._ids.clear()
        return key

    def abandon(self, target: PhysicalIndex) -> None:
        """仅撤销进程内写权限。遗留集合交由人工核对。"""
        if self._writer and self._writer[0] == target:
            self._writer = None
            self._ids.clear()

    def _owned(self, target: PhysicalIndex) -> int:
        if not self._writer or self._writer[0] != target:
            raise RetrievalError("没有当前新集合的写权限", code="INDEX_NOT_OWNER")
        return self._identify(target, self._writer[1])

    def insert(self, target: PhysicalIndex, rows: list[Row]) -> None:
        key = self._owned(target)
        # 先撤销写权限。超时、中断或回执不完整后本实例也不能重放。
        self._writer = None
        code = "INDEX_BATCH_INVALID"
        _require(0 < len(rows) <= BATCH, code)
        ids = {r[PRIMARY] for r in rows}
        _require(len(ids) == len(rows) and not self._ids.intersection(ids), code)
        for row in rows:
            _require(
                set(row) == {*SCALARS, VECTOR}
                and row["user_key"] == target.scope.user_key
                and row["build_id"] == target.build_id
                and all(
                    isinstance(row[k], str) and row[k].isascii() and len(row[k]) == n
                    for k, n in STRINGS
                )
                and all(type(row[k]) is int and 0 <= row[k] < 2**63 for k in INTEGERS),
                code,
            )
            _vector(row[VECTOR])
        receipt = _insert_once(self.client, target.collection, rows)
        _require(
            receipt.get("insert_count") == len(rows)
            and len(receipt.get("ids", [])) == len(ids)
            and set(receipt["ids"]) == ids,
            "INDEX_INSERT_MISMATCH",
        )
        self._ids.update(ids)
        self._writer = (target, key)

    def finish(self, target: PhysicalIndex) -> None:
        self._owned(target)
        self._writer = None
        _require(bool(self._ids), "INDEX_EMPTY")
        self.client.flush(collection_name=target.collection, timeout=WAIT)
        self._ids.clear()

    def ensure_loaded(self, target: PhysicalIndex, collection_id: int) -> None:
        from pymilvus.client.types import LoadState

        self._identify(target, collection_id)
        name = target.collection
        self._ready_index(name)
        if (
            self.client.get_load_state(collection_name=name, timeout=RPC)["state"]
            == LoadState.Loaded
        ):
            return
        self.client.load_collection(collection_name=name, timeout=WAIT)
        deadline = monotonic() + WAIT
        while (left := deadline - monotonic()) > 0:
            state = self.client.get_load_state(collection_name=name, timeout=min(RPC, left))
            if state["state"] == LoadState.Loaded:
                return
            sleep(min(0.5, left))
        raise RetrievalError("加载超时", code="INDEX_TIMEOUT")

    def search(self, target: PhysicalIndex, vector: Sequence[float], limit: int) -> list[Row]:
        name = self._name(target)
        _require(1 <= limit <= 100, "INDEX_LIMIT_INVALID")
        expr = f'user_key == "{target.scope.user_key}" and build_id == "{target.build_id}"'
        hits = self.client.search(
            collection_name=name,
            data=[_vector(vector)],
            anns_field=VECTOR,
            filter=expr,
            output_fields=list(SCALARS),
            search_params={"metric_type": METRIC, "params": {}},
            consistency_level="Strong",
            timeout=RPC,
            limit=limit,
        )
        _require(len(hits) == 1 and len(hits[0]) <= limit, "INDEX_SEARCH_INVALID")
        result: list[Row] = []
        for hit in hits[0]:
            row = dict(hit["entity"])
            pk = hit.get(PRIMARY, hit.get("id"))
            _require(
                row.get("user_key") == target.scope.user_key
                and row.get("build_id") == target.build_id
                and pk
                and row.get(PRIMARY, pk) == pk
                and math.isfinite(hit["distance"]),
                "INDEX_SEARCH_INVALID",
            )
            result.append({**row, PRIMARY: pk, "distance": float(hit["distance"])})
        return result

    def verify(
        self,
        target: PhysicalIndex,
        collection_id: int,
        expected: Iterable[ChunkMetadata],
        count: int,
        vectors_sha256: str | None,
        sample: Sequence[float] | None = None,
    ) -> str:
        self.ensure_loaded(target, collection_id)
        common = dict(collection_name=target.collection, timeout=RPC, consistency_level="Strong")
        numbers = self.client.query(filter="", output_fields=["count(*)"], **common)
        _require(
            count > 0 and len(numbers) == 1 and numbers[0]["count(*)"] == count,
            "INDEX_COUNT_MISMATCH",
        )
        remaining = iter(expected)
        seen: set[str] = set()
        vector_hash = hashlib.sha256()
        while batch := list(islice(remaining, BATCH)):
            keys = [m.chunk_id for m in batch]
            found = self.client.get(ids=keys, output_fields=[*SCALARS, VECTOR], **common)
            rows = {row[PRIMARY]: row for row in found}
            _require(
                len(rows) == len(found) == len(keys)
                and set(rows) == set(keys)
                and not seen.intersection(keys),
                "INDEX_READBACK_MISMATCH",
            )
            for m in batch:
                row = rows[m.chunk_id]
                _require(
                    {k: row[k] for k in SCALARS} == scalars(target, m), "INDEX_READBACK_MISMATCH"
                )
                vector = _vector(row[VECTOR])
                if not seen:
                    if sample is None:
                        sample = vector
                    _require(math.dist(vector, sample) < 1e-4, "INDEX_VECTOR_MISMATCH")
                vector_hash.update(struct.pack(f"<{DIMENSION}f", *vector))
                seen.add(m.chunk_id)
        checksum = vector_hash.hexdigest()
        _require(
            sample is not None
            and len(seen) == count
            and (vectors_sha256 is None or checksum == vectors_sha256),
            "INDEX_READBACK_MISMATCH",
        )
        assert sample is not None
        hits = self.search(target, sample, 1)
        _require(
            len(hits) == 1
            and hits[0][PRIMARY] in seen
            and math.isclose(hits[0]["distance"], 1.0, abs_tol=1e-4),
            "INDEX_SELF_SEARCH_FAILED",
        )
        self._identify(target, collection_id)
        return checksum
