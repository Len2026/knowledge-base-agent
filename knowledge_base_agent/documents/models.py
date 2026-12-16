"""文档领域模型及阶段 5A/5B 的 Manifest V1 契约。"""

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)


def _non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("字符串不能为空白")
    return value


def _file_name(value: str) -> str:
    if value in {".", ".."} or any(char in value for char in ("/", "\\", ":", "\x00")):
        raise ValueError("原文件名必须为单一文件名")
    return value


def _relative_path(value: str) -> str:
    """只接受跨平台相对逻辑路径，不执行文件系统访问。"""
    invalid_chars = '<>:"\\|?*'
    reserved_names = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    reserved_names.update(
        f"{prefix}{digit}" for prefix in ("COM", "LPT") for digit in "123456789¹²³"
    )
    for part in value.split("/"):
        if (
            not part
            or part in {".", ".."}
            or part.endswith((" ", "."))
            or any(char in invalid_chars or ord(char) < 32 for char in part)
            or part.split(".", 1)[0].rstrip(" ").upper() in reserved_names
        ):
            raise ValueError("逻辑路径必须是安全的相对 POSIX 路径")
    return value


def _utc_datetime(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("时间必须包含时区")
    return value.astimezone(UTC)


NonBlank = Annotated[str, StringConstraints(strict=True, min_length=1), AfterValidator(_non_blank)]
FileName = Annotated[NonBlank, AfterValidator(_file_name)]
RelativePath = Annotated[NonBlank, AfterValidator(_relative_path)]
UUID4String = Annotated[
    str,
    StringConstraints(
        strict=True,
        pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
    ),
]
SHA256 = Annotated[str, StringConstraints(strict=True, pattern=r"^[0-9a-f]{64}$")]
PositiveInt = Annotated[int, Field(strict=True, gt=0)]
NonNegativeInt = Annotated[int, Field(strict=True, ge=0)]
VersionOne = Annotated[int, Field(strict=True, ge=1, le=1)]
UTCDateTime = Annotated[datetime, AfterValidator(_utc_datetime)]


class DocumentType(StrEnum):
    MD = "md"
    TXT = "txt"
    PDF = "pdf"


class DocumentStatus(StrEnum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class ParserType(StrEnum):
    MARKDOWN = "markdown"
    TEXT = "text"
    MINERU = "mineru"


class ContentFormat(StrEnum):
    MARKDOWN = "markdown"
    PLAIN_TEXT = "plain_text"


class ImportOutcome(StrEnum):
    IMPORTED = "IMPORTED"
    SKIPPED_DUPLICATE = "SKIPPED_DUPLICATE"
    FAILED = "FAILED"


_PARSER_BY_TYPE = {
    DocumentType.MD: ParserType.MARKDOWN,
    DocumentType.TXT: ParserType.TEXT,
    DocumentType.PDF: ParserType.MINERU,
}
_FORMAT_BY_PARSER = {
    ParserType.MARKDOWN: ContentFormat.MARKDOWN,
    ParserType.TEXT: ContentFormat.PLAIN_TEXT,
    ParserType.MINERU: ContentFormat.MARKDOWN,
}


class DocumentModel(BaseModel):
    """文档模型拒绝未知字段，不在验证阶段执行 I/O。"""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
        hide_input_in_errors=True,
    )


class SourceIdentity(DocumentModel):
    file_name: FileName
    file_type: DocumentType
    file_size_bytes: PositiveInt
    file_sha256: SHA256


class SourceSnapshot(SourceIdentity):
    """临时文件快照，仅在运行时使用，不写入 MongoDB。"""

    snapshot_path: Path


class SourceMetadata(SourceIdentity):
    original_path: RelativePath


class ParseContext(DocumentModel):
    document_id: UUID4String
    user_id: NonBlank
    file_type: DocumentType
    attempt_count: PositiveInt
    attempt_id: UUID4String


class ParserMetadata(DocumentModel):
    name: ParserType
    contract_version: VersionOne = 1
    model_version: NonBlank | None = None
    language: NonBlank | None = None

    @model_validator(mode="after")
    def validate_parser_metadata(self) -> Self:
        if self.name == ParserType.MINERU:
            if self.model_version is None or self.language is None:
                raise ValueError("MinerU 必须记录模型版本和语言")
        elif self.model_version is not None or self.language is not None:
            raise ValueError("本地文本解析器不应记录 MinerU 模型配置")
        return self


class ContentMetadata(DocumentModel):
    path: Literal["content.md"] = "content.md"
    format: ContentFormat
    encoding: Literal["utf-8"] = "utf-8"
    sha256: SHA256
    char_count: PositiveInt
    page_count: PositiveInt | None = None


class OptionalArtifacts(DocumentModel):
    """可选 JSON 文件存在时，必须同时记录路径、哈希和字节数。"""

    content_list_path: Literal["content_list.json"] | None = None
    content_list_sha256: SHA256 | None = None
    content_list_size_bytes: PositiveInt | None = None
    layout_path: Literal["layout.json"] | None = None
    layout_sha256: SHA256 | None = None
    layout_size_bytes: PositiveInt | None = None

    @model_validator(mode="after")
    def validate_complete_metadata(self) -> Self:
        for group in (
            (self.content_list_path, self.content_list_sha256, self.content_list_size_bytes),
            (self.layout_path, self.layout_sha256, self.layout_size_bytes),
        ):
            if any(value is not None for value in group) and any(value is None for value in group):
                raise ValueError("可选产物的路径、哈希和字节数必须同时存在或同时缺失")
        return self


class AssetMetadata(DocumentModel):
    path: RelativePath
    sha256: SHA256
    size_bytes: PositiveInt

    @model_validator(mode="after")
    def validate_asset_path(self) -> Self:
        if not self.path.startswith("images/"):
            raise ValueError("图片产物必须位于 images/ 目录")
        return self


class ParsedDocument(DocumentModel):
    """解析器的输出元数据；正文及附件已经写入调用者指定的暂存目录。"""

    parser: ParserMetadata
    content: ContentMetadata
    optional_artifacts: OptionalArtifacts = Field(default_factory=OptionalArtifacts)
    assets: list[AssetMetadata] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_parsed_document(self) -> Self:
        if self.content.format != _FORMAT_BY_PARSER[self.parser.name]:
            raise ValueError("解析器与正文格式不匹配")
        if self.parser.name != ParserType.MINERU:
            if self.content.page_count is not None or self.assets:
                raise ValueError("本地文本解析不生成页码或图片产物")
            if self.optional_artifacts != OptionalArtifacts():
                raise ValueError("本地文本解析不生成 MinerU JSON 产物")
        paths = [asset.path.casefold() for asset in self.assets]
        if len(paths) != len(set(paths)):
            raise ValueError("图片产物路径重复")
        return self


def original_key(document_id: str, file_type: DocumentType) -> str:
    """原文件的 DATA_DIR 相对键。参数应来自已验证的领域模型。"""
    return f"documents/{document_id}/original/source.{file_type.value}"


def attempt_key(document_id: str, attempt_count: int) -> str:
    """本次执行产物目录的 DATA_DIR 相对键。"""
    return f"documents/{document_id}/attempts/{attempt_count}"


class DocumentManifest(ParsedDocument):
    """Manifest V1：5B 消费的标准化解析产物元数据。"""

    schema_version: VersionOne
    document_id: UUID4String
    user_id: NonBlank
    attempt_count: PositiveInt
    source: SourceMetadata
    created_at: UTCDateTime

    @model_validator(mode="after")
    def validate_manifest(self) -> Self:
        if self.parser.name != _PARSER_BY_TYPE[self.source.file_type]:
            raise ValueError("源文件类型与解析器不匹配")
        if self.source.original_path != original_key(self.document_id, self.source.file_type):
            raise ValueError("原文件路径与文档身份不匹配")
        return self


class DocumentArtifact(DocumentModel):
    """MongoDB 中的已发布产物摘要，不包含完整正文。"""

    schema_version: VersionOne
    manifest_path: RelativePath
    content_path: RelativePath
    content_sha256: SHA256
    char_count: PositiveInt
    page_count: PositiveInt | None = None


class DocumentErrorInfo(DocumentModel):
    code: NonBlank
    message: NonBlank


class MinerUTaskMetadata(DocumentModel):
    """只保存远程任务身份，不保存 Token 或签名 URL。"""

    batch_id: NonBlank
    data_id: NonBlank


class DocumentRecord(SourceIdentity):
    """文档业务记录；COMPLETED 仅表示 5A 导入产物已就绪。"""

    document_id: UUID4String = Field(alias="_id")
    user_id: NonBlank
    original_path: RelativePath | None = None
    status: DocumentStatus = DocumentStatus.PENDING
    parser: ParserType
    attempt_count: NonNegativeInt = 0
    attempt_id: UUID4String | None = None
    artifact: DocumentArtifact | None = None
    mineru: MinerUTaskMetadata | None = None
    error: DocumentErrorInfo | None = None
    created_at: UTCDateTime
    updated_at: UTCDateTime
    started_at: UTCDateTime | None = None
    completed_at: UTCDateTime | None = None
    failed_at: UTCDateTime | None = None

    @model_validator(mode="after")
    def validate_record(self) -> Self:
        if self.parser != _PARSER_BY_TYPE[self.file_type]:
            raise ValueError("文档类型与解析器不匹配")
        if self.original_path is not None and self.original_path != original_key(
            self.document_id, self.file_type
        ):
            raise ValueError("原文件路径与文档身份不匹配")
        if self.mineru is not None and self.file_type != DocumentType.PDF:
            raise ValueError("只有 PDF 文档可以保存 MinerU 任务元数据")
        if self.updated_at < self.created_at:
            raise ValueError("更新时间不能早于创建时间")
        if self.status == DocumentStatus.PENDING:
            if self.attempt_count != 0 or any(
                value is not None
                for value in (
                    self.attempt_id,
                    self.started_at,
                    self.original_path,
                    self.artifact,
                    self.error,
                    self.mineru,
                    self.completed_at,
                    self.failed_at,
                )
            ):
                raise ValueError("PENDING 文档尚未开始执行")
            return self
        if self.attempt_count < 1 or self.attempt_id is None or self.started_at is None:
            raise ValueError("非 PENDING 文档必须具有执行身份及开始时间")
        if not self.created_at <= self.started_at <= self.updated_at:
            raise ValueError("开始时间必须位于创建时间与更新时间之间")
        if self.status == DocumentStatus.COMPLETED:
            if self.original_path is None or self.artifact is None or self.completed_at is None:
                raise ValueError("COMPLETED 文档必须具有原文件、产物及完成时间")
            if self.error is not None or self.failed_at is not None:
                raise ValueError("COMPLETED 文档不得保留失败信息")
            if not self.started_at <= self.completed_at <= self.updated_at:
                raise ValueError("完成时间不合法")
            prefix = attempt_key(self.document_id, self.attempt_count)
            if (
                self.artifact.manifest_path != f"{prefix}/manifest.json"
                or self.artifact.content_path != f"{prefix}/content.md"
            ):
                raise ValueError("产物路径必须属于当前 attempt")
            if self.file_type != DocumentType.PDF and self.artifact.page_count is not None:
                raise ValueError("文本产物没有 PDF 页码")
        else:
            if self.artifact is not None or self.completed_at is not None:
                raise ValueError("未完成文档不能发布有效产物摘要")
            if self.status == DocumentStatus.FAILED:
                if self.error is None or self.failed_at is None:
                    raise ValueError("FAILED 文档必须包含错误及失败时间")
                if not self.started_at <= self.failed_at <= self.updated_at:
                    raise ValueError("失败时间不合法")
            elif self.error is not None or self.failed_at is not None:
                raise ValueError("PROCESSING 文档不得保留失败信息")
        return self


class ImportResult(DocumentModel):
    """CLI 业务结果；不确定的持久化状态用 status=null 表示。"""

    outcome: ImportOutcome
    document_id: UUID4String | None = None
    file_name: FileName | None = None
    status: DocumentStatus | None = None
    attempt_count: NonNegativeInt | None = None
    parser: ParserType | None = None
    artifact_path: RelativePath | None = None
    error_code: NonBlank | None = None
    message: NonBlank

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        if self.outcome == ImportOutcome.FAILED:
            if self.error_code is None or self.artifact_path is not None:
                raise ValueError("失败结果必须包含错误码，不得宣告产物可用")
            if self.status is not None and self.document_id is None:
                raise ValueError("已知文档状态必须具有文档 ID")
            return self
        if (
            self.document_id is None
            or self.file_name is None
            or self.status != DocumentStatus.COMPLETED
            or self.attempt_count is None
            or self.attempt_count < 1
            or self.parser is None
            or self.artifact_path is None
            or self.error_code is not None
        ):
            raise ValueError("成功或重复跳过结果必须指向已完成的导入产物")
        expected_path = f"{attempt_key(self.document_id, self.attempt_count)}/manifest.json"
        if self.artifact_path != expected_path:
            raise ValueError("结果产物路径与文档身份不匹配")
        return self
