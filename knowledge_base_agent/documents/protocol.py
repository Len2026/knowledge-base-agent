"""文档导入的同步依赖接口；实现分别在 5A.2–5A.5 完成。"""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Protocol

from knowledge_base_agent.documents.models import (
    DocumentArtifact,
    DocumentErrorInfo,
    DocumentManifest,
    DocumentRecord,
    DocumentStatus,
    DocumentType,
    MinerUTaskMetadata,
    ParseContext,
    ParsedDocument,
    SourceSnapshot,
)

MinerUTaskObserver = Callable[[MinerUTaskMetadata], None]


class DocumentParser(Protocol):
    """只负责解析和暂存产物，不直接访问 Repository。"""

    def parse(
        self,
        original_file: Path,
        context: ParseContext,
        output_dir: Path,
        *,
        on_mineru_task: MinerUTaskObserver | None = None,
    ) -> ParsedDocument:
        """返回已写入 output_dir 的产物元数据。"""
        ...


class DocumentStorage(Protocol):
    """文件存储边界；返回的逻辑路径均相对于 DATA_DIR。"""

    def snapshot(self, input_file: Path, operation_id: str) -> SourceSnapshot:
        """校验输入并创建临时字节快照，计算指纹。"""
        ...

    def publish_original(self, snapshot: SourceSnapshot, document_id: str) -> str:
        """发布或验证不可变原文件，返回逻辑路径。"""
        ...

    def prepare_attempt(self, operation_id: str) -> Path:
        """创建本次解析使用的暂存目录。"""
        ...

    def write_manifest(self, staging_dir: Path, manifest: DocumentManifest) -> None:
        """写入 Manifest V1。"""
        ...

    def publish_attempt(self, operation_id: str, document_id: str, attempt_count: int) -> str:
        """验证并发布完整 attempt 目录，返回 manifest 逻辑路径。"""
        ...

    def validate_artifacts(
        self,
        original_path: str,
        artifact: DocumentArtifact,
    ) -> DocumentManifest:
        """读取产物并核对声明的路径、内容和哈希。"""
        ...

    def resolve_path(self, relative_path: str) -> Path:
        """安全解析逻辑路径。"""
        ...

    def cleanup(self, operation_id: str) -> None:
        """清理本次操作的临时文件，不删除已发布目录。"""
        ...


class DocumentRepository(Protocol):
    """业务仓储；所有条件写入均须原子执行。"""

    def ensure_indexes(self) -> None: ...

    def create_pending(self, record: DocumentRecord) -> DocumentRecord:
        """插入 PENDING；指纹唯一键竞争时返回已有记录。"""
        ...

    def get_by_id(self, document_id: str) -> DocumentRecord | None: ...

    def find_by_fingerprint(
        self,
        user_id: str,
        file_type: DocumentType,
        file_sha256: str,
    ) -> DocumentRecord | None: ...

    def claim_processing(
        self,
        document_id: str,
        expected_status: DocumentStatus,
        attempt_id: str,
        started_at: datetime,
    ) -> DocumentRecord | None:
        """只接受 PENDING/FAILED；原子增加 attempt_count，冲突返回 None。"""
        ...

    def set_original_path(
        self,
        document_id: str,
        attempt_id: str,
        original_path: str,
        updated_at: datetime,
    ) -> DocumentRecord | None: ...

    def set_mineru_metadata(
        self,
        document_id: str,
        attempt_id: str,
        metadata: MinerUTaskMetadata,
        updated_at: datetime,
    ) -> DocumentRecord | None: ...

    def mark_completed(
        self,
        document_id: str,
        attempt_id: str,
        artifact: DocumentArtifact,
        completed_at: datetime,
    ) -> DocumentRecord | None: ...

    def mark_failed(
        self,
        document_id: str,
        attempt_id: str,
        error: DocumentErrorInfo,
        failed_at: datetime,
    ) -> DocumentRecord | None: ...

    def recover_processing(
        self,
        document_id: str,
        attempt_id: str,
        failed_at: datetime,
    ) -> DocumentRecord | None:
        """人工确认旧进程停止后，按原 attempt_id 将 PROCESSING 标记为 FAILED。"""
        ...
