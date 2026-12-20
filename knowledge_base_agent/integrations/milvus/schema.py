"""5B.1 实测与 5B.5 正式建库共用的 Milvus V1 定义。"""

from typing import Any

DIMENSION = 1024
METRIC = "COSINE"
INDEX_NAME = "idx_embedding_flat_cosine"
VECTOR = "embedding"
PRIMARY = "chunk_id"
STRINGS = (
    (PRIMARY, 64),
    ("user_key", 64),
    ("build_id", 32),
    ("document_id", 36),
    ("content_sha256", 64),
    ("chunk_sha256", 64),
)
INTEGERS = ("attempt_count", "chunk_no", "start_char", "end_char")
SCALARS = tuple(name for name, _ in STRINGS) + INTEGERS


def build_schema(description: str = "") -> Any:
    """构造 SDK Schema 对象。此操作不建立连接。"""
    from pymilvus import DataType, MilvusClient

    schema = MilvusClient.create_schema(
        auto_id=False, enable_dynamic_field=False, description=description
    )
    for name, length in STRINGS:
        schema.add_field(name, DataType.VARCHAR, max_length=length, is_primary=name == PRIMARY)
    for name in INTEGERS:
        schema.add_field(name, DataType.INT64)
    schema.add_field(VECTOR, DataType.FLOAT_VECTOR, dim=DIMENSION)
    schema.verify()
    return schema


def build_indexes() -> Any:
    from pymilvus import MilvusClient

    indexes = MilvusClient.prepare_index_params()
    indexes.add_index(
        field_name=VECTOR, index_name=INDEX_NAME, index_type="FLAT", metric_type=METRIC, params={}
    )
    return indexes
