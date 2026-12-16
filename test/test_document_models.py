"""文档领域模型及 Manifest V1 离线测试。"""

from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from knowledge_base_agent.documents.models import (
    AssetMetadata,
    ContentFormat,
    DocumentArtifact,
    DocumentManifest,
    DocumentRecord,
    DocumentStatus,
    DocumentType,
    ImportOutcome,
    ImportResult,
    MinerUTaskMetadata,
    OptionalArtifacts,
    ParserType,
    attempt_key,
    original_key,
)

DOCUMENT_ID = "7a11e084-3c49-42ed-8ca8-af72d0328cf8"
ATTEMPT_ID = "9ed92efd-145d-4d7d-8866-0b59c2fcd291"
FILE_HASH = "a" * 64
CONTENT_HASH = "b" * 64
NOW = datetime(2026, 12, 15, 9, tzinfo=UTC)


def pending_data() -> dict[str, object]:
    return {
        "document_id": DOCUMENT_ID,
        "user_id": "default_user",
        "file_name": "知识库.md",
        "file_type": "md",
        "file_size_bytes": 100,
        "file_sha256": FILE_HASH,
        "parser": "markdown",
        "created_at": NOW,
        "updated_at": NOW,
    }


def processing_data() -> dict[str, object]:
    return {
        **pending_data(),
        "status": "PROCESSING",
        "attempt_count": 1,
        "attempt_id": ATTEMPT_ID,
        "started_at": NOW,
    }


def artifact_data() -> dict[str, object]:
    prefix = attempt_key(DOCUMENT_ID, 1)
    return {
        "schema_version": 1,
        "manifest_path": f"{prefix}/manifest.json",
        "content_path": f"{prefix}/content.md",
        "content_sha256": CONTENT_HASH,
        "char_count": 20,
    }


def manifest_data() -> dict[str, object]:
    return {
        "schema_version": 1,
        "document_id": DOCUMENT_ID,
        "user_id": "default_user",
        "attempt_count": 1,
        "source": {
            "file_name": "知识库.md",
            "file_type": "md",
            "file_size_bytes": 100,
            "file_sha256": FILE_HASH,
            "original_path": original_key(DOCUMENT_ID, DocumentType.MD),
        },
        "parser": {"name": "markdown"},
        "content": {"format": "markdown", "sha256": CONTENT_HASH, "char_count": 20},
        "created_at": NOW,
    }


def test_document_status_values() -> None:
    """AM01：状态取值固定；PENDING 为初始状态。"""
    assert {status.value for status in DocumentStatus} == {
        "PENDING",
        "PROCESSING",
        "COMPLETED",
        "FAILED",
    }
    record = DocumentRecord.model_validate(pending_data())
    assert record.status == DocumentStatus.PENDING
    assert record.attempt_count == 0
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate({**pending_data(), "status": "INDEXED"})


def test_document_type_and_parser_mapping() -> None:
    """AM02：三种输入类型与解析器的对应关系。"""
    for file_type, parser in (("md", "markdown"), ("txt", "text"), ("pdf", "mineru")):
        record = DocumentRecord.model_validate(
            {
                **pending_data(),
                "file_name": f"source.{file_type}",
                "file_type": file_type,
                "parser": parser,
            }
        )
        assert record.file_type.value == file_type
        assert record.parser.value == parser
    for change in ({"file_type": "docx"}, {"parser": "text"}):
        with pytest.raises(ValidationError):
            DocumentRecord.model_validate({**pending_data(), **change})


def test_document_uuid_and_mongo_alias() -> None:
    """AM03：UUID4 字符串及 MongoDB _id 映射。"""
    record = DocumentRecord.model_validate(pending_data())
    bson_data = record.model_dump(mode="python", by_alias=True)
    assert bson_data["_id"] == DOCUMENT_ID
    assert "document_id" not in bson_data
    assert DocumentRecord.model_validate(bson_data) == record
    for invalid in ("invalid", DOCUMENT_ID.upper(), "7a11e084-3c49-12ed-8ca8-af72d0328cf8"):
        with pytest.raises(ValidationError):
            DocumentRecord.model_validate({**pending_data(), "document_id": invalid})


def test_document_sha256_validation() -> None:
    """AM04：严格验证文件及正文的 SHA-256 和计数。"""
    for invalid in ("a" * 63, "g" * 64, "A" * 64, 123):
        with pytest.raises(ValidationError):
            DocumentRecord.model_validate({**pending_data(), "file_sha256": invalid})
        with pytest.raises(ValidationError):
            DocumentArtifact.model_validate({**artifact_data(), "content_sha256": invalid})
    for invalid_size in (0, -1, True, "100"):
        with pytest.raises(ValidationError):
            DocumentRecord.model_validate({**pending_data(), "file_size_bytes": invalid_size})


def test_document_datetime_requires_timezone_and_normalizes_utc() -> None:
    """AM05：时区归一化、BSON Python 模式及时间顺序。"""
    local_time = NOW.astimezone(timezone(timedelta(hours=8)))
    record = DocumentRecord.model_validate(
        {**pending_data(), "created_at": local_time, "updated_at": local_time}
    )
    assert record.created_at == NOW
    assert record.created_at.tzinfo is UTC
    assert isinstance(record.model_dump(mode="python")["created_at"], datetime)
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate({**pending_data(), "created_at": NOW.replace(tzinfo=None)})
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate({**pending_data(), "updated_at": NOW - timedelta(seconds=1)})


def test_document_record_status_invariants() -> None:
    """AM06：四种状态的字段组合与完成产物约束。"""
    processing = processing_data()
    failed = {
        **processing,
        "status": "FAILED",
        "error": {"code": "DOCUMENT_EMPTY", "message": "empty"},
        "failed_at": NOW,
    }
    completed = {
        **processing,
        "status": "COMPLETED",
        "original_path": original_key(DOCUMENT_ID, DocumentType.MD),
        "artifact": artifact_data(),
        "completed_at": NOW,
    }
    assert DocumentRecord.model_validate(processing).status == DocumentStatus.PROCESSING
    assert DocumentRecord.model_validate(failed).status == DocumentStatus.FAILED
    assert DocumentRecord.model_validate(completed).status == DocumentStatus.COMPLETED
    invalid_records = (
        {**pending_data(), "attempt_count": 1},
        {**processing, "attempt_id": None},
        {**processing, "artifact": artifact_data()},
        {**failed, "error": None},
        {**completed, "artifact": None},
        {**completed, "original_path": None},
        {**completed, "attempt_count": 2},
        {**completed, "error": failed["error"]},
    )
    for data in invalid_records:
        with pytest.raises(ValidationError):
            DocumentRecord.model_validate(data)


def test_document_manifest_v1_round_trip() -> None:
    """AM07：Manifest V1 序列化与版本验证。"""
    manifest = DocumentManifest.model_validate(manifest_data())
    assert manifest.schema_version == 1
    assert manifest.optional_artifacts == OptionalArtifacts()
    assert manifest.assets == []
    assert DocumentManifest.model_validate_json(manifest.model_dump_json()) == manifest
    for invalid in (0, 2, True, "1"):
        with pytest.raises(ValidationError):
            DocumentManifest.model_validate({**manifest_data(), "schema_version": invalid})
    with pytest.raises(ValidationError):
        DocumentManifest.model_validate({**manifest_data(), "indexed": True})
    missing_version = manifest_data()
    del missing_version["schema_version"]
    with pytest.raises(ValidationError):
        DocumentManifest.model_validate(missing_version)


def test_document_artifact_path_validation() -> None:
    """AM08：跨平台逻辑路径、Windows 保留名与原始文件名限制。"""
    for invalid in (
        "../content.md",
        "/data/content.md",
        "C:/data/content.md",
        "//server/share/file",
        "images\\a.png",
        "images/CON.png",
        "images/a.png:stream",
        "images/a. ",
        "images//a.png",
    ):
        with pytest.raises(ValidationError):
            DocumentArtifact.model_validate({**artifact_data(), "content_path": invalid})
    assert AssetMetadata(path="images/图.png", sha256=FILE_HASH, size_bytes=1).size_bytes == 1
    with pytest.raises(ValidationError):
        AssetMetadata(path="other/图.png", sha256=FILE_HASH, size_bytes=1)
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate({**pending_data(), "file_name": "dir/source.md"})


def test_document_manifest_content_formats() -> None:
    """AM09：TXT 不冒充 Markdown；PDF 的可选产物元数据必须完整。"""
    data = manifest_data()
    source = {
        "file_name": "source.txt",
        "file_type": "txt",
        "file_size_bytes": 100,
        "file_sha256": FILE_HASH,
        "original_path": original_key(DOCUMENT_ID, DocumentType.TXT),
    }
    txt = {
        **data,
        "source": source,
        "parser": {"name": "text"},
        "content": {"format": "plain_text", "sha256": CONTENT_HASH, "char_count": 20},
    }
    assert DocumentManifest.model_validate(txt).content.format == ContentFormat.PLAIN_TEXT
    with pytest.raises(ValidationError):
        DocumentManifest.model_validate({**txt, "content": data["content"]})
    with pytest.raises(ValidationError):
        OptionalArtifacts(content_list_path="content_list.json")
    pdf = {
        **data,
        "source": {
            **source,
            "file_name": "source.pdf",
            "file_type": "pdf",
            "original_path": original_key(DOCUMENT_ID, DocumentType.PDF),
        },
        "parser": {"name": "mineru", "model_version": "vlm", "language": "ch"},
        "optional_artifacts": {
            "content_list_path": "content_list.json",
            "content_list_sha256": FILE_HASH,
            "content_list_size_bytes": 10,
        },
        "assets": [{"path": "images/a.png", "sha256": FILE_HASH, "size_bytes": 1}],
    }
    assert DocumentManifest.model_validate(pdf).parser.name == ParserType.MINERU
    with pytest.raises(ValidationError):
        DocumentManifest.model_validate({**pdf, "parser": {"name": "mineru"}})
    duplicate_assets = [
        {"path": "images/a.png", "sha256": FILE_HASH, "size_bytes": 1},
        {"path": "images/A.png", "sha256": FILE_HASH, "size_bytes": 1},
    ]
    with pytest.raises(ValidationError):
        DocumentManifest.model_validate({**pdf, "assets": duplicate_assets})
    with pytest.raises(ValidationError):
        MinerUTaskMetadata.model_validate({"batch_id": "batch", "data_id": "data", "token": "x"})


def test_document_import_result_semantics() -> None:
    """AM10：成功、重复跳过、前置失败和提交不确定的结果语义。"""
    success = {
        "outcome": "IMPORTED",
        "document_id": DOCUMENT_ID,
        "file_name": "知识库.md",
        "status": "COMPLETED",
        "attempt_count": 1,
        "parser": "markdown",
        "artifact_path": f"{attempt_key(DOCUMENT_ID, 1)}/manifest.json",
        "message": "ready",
    }
    assert ImportResult.model_validate(success).outcome == ImportOutcome.IMPORTED
    assert ImportResult.model_validate({**success, "outcome": "SKIPPED_DUPLICATE"}).status == (
        DocumentStatus.COMPLETED
    )
    failure = ImportResult(
        outcome=ImportOutcome.FAILED, error_code="DOCUMENT_EMPTY", message="empty"
    )
    assert failure.document_id is None and failure.status is None
    uncertain = ImportResult(
        outcome=ImportOutcome.FAILED,
        document_id=DOCUMENT_ID,
        error_code="MONGO_STATE_UNKNOWN",
        message="unknown",
    )
    assert uncertain.status is None and uncertain.artifact_path is None
    for invalid in (
        {**success, "status": "PROCESSING"},
        {**success, "artifact_path": None},
        {**success, "outcome": "FAILED", "error_code": "DOCUMENT_EMPTY"},
    ):
        with pytest.raises(ValidationError):
            ImportResult.model_validate(invalid)
