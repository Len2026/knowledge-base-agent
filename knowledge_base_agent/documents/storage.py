"""本地文档存储：快照、不可变原件、独立 attempt 与产物校验。"""

import hashlib
import logging
import shutil
import stat
from pathlib import Path
from typing import BinaryIO

from pydantic import TypeAdapter, ValidationError

from knowledge_base_agent.config.settings import PROJECT_ROOT
from knowledge_base_agent.core.exceptions import DocumentError, StorageError
from knowledge_base_agent.documents.models import (
    DocumentArtifact,
    DocumentManifest,
    DocumentType,
    RelativePath,
    SourceSnapshot,
    UUID4String,
    attempt_key,
    original_key,
)

logger = logging.getLogger(__name__)
_CHUNK_SIZE = 1024 * 1024
_PATH: TypeAdapter[str] = TypeAdapter(RelativePath)
_UUID: TypeAdapter[str] = TypeAdapter(UUID4String)


def _path_error() -> StorageError:
    return StorageError("非法或不安全的存储路径", code="STORAGE_PATH_ERROR")


def _artifact_error() -> DocumentError:
    return DocumentError("导入产物缺失或完整性校验失败", code="DOCUMENT_ARTIFACT_INVALID")


def _kind(path: Path) -> int | None:
    """不跟随 symlink；Windows junction 等 reparse point 也拒绝。"""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _path_error() from exc
    if stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise _path_error()
    return stat.S_IFMT(info.st_mode)


def _read_chunk(file: BinaryIO) -> bytes:
    try:
        return file.read(_CHUNK_SIZE)
    except OSError as exc:
        raise StorageError("无法读取文件", code="STORAGE_READ_ERROR") from exc


def _measure(path: Path) -> tuple[int, str]:
    if _kind(path) != stat.S_IFREG:
        raise _artifact_error()
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as file:
        while chunk := file.read(_CHUNK_SIZE):
            count += len(chunk)
            digest.update(chunk)
    return count, digest.hexdigest()


class LocalStorage:
    """DATA_DIR 为受信任的本地根；不防御有本机写权限的恶意并发进程。"""

    def __init__(
        self,
        data_dir: Path,
        max_file_bytes: int = 52_428_800,
        *,
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        if type(max_file_bytes) is not int or max_file_bytes <= 0:
            raise ValueError("max_file_bytes 必须为正整数")
        try:
            root = data_dir if data_dir.is_absolute() else project_root / data_dir
            self.root = root.resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise _path_error() from exc
        self.max_file_bytes = max_file_bytes

    @staticmethod
    def _id(value: str) -> str:
        try:
            return _UUID.validate_python(value)
        except ValidationError as exc:
            raise _path_error() from exc

    def resolve_path(self, relative_path: str) -> Path:
        """逻辑路径只接受 POSIX 分隔符；逐级拒绝链接和非目录祖先。"""
        try:
            key = _PATH.validate_python(relative_path)
            current = self.root
            if _kind(current) not in (None, stat.S_IFDIR):
                raise _path_error()
            parts = key.split("/")
            for index, part in enumerate(parts):
                current = current / part
                kind = _kind(current)
                if index < len(parts) - 1 and kind not in (None, stat.S_IFDIR):
                    raise _path_error()
                if kind not in (None, stat.S_IFDIR, stat.S_IFREG):
                    raise _path_error()
            return current
        except (OSError, ValueError) as exc:
            raise _path_error() from exc

    def _operation(self, operation_id: str) -> Path:
        return self.resolve_path(f"tmp/{self._id(operation_id)}")

    def _staging(self, operation_id: str) -> Path:
        return self.resolve_path(f"tmp/{self._id(operation_id)}/attempt")

    def _require_staging(self, staging_dir: Path) -> Path:
        try:
            parts = staging_dir.relative_to(self.root).parts
        except ValueError as exc:
            raise _path_error() from exc
        if len(parts) != 3 or parts[0] != "tmp" or parts[2] != "attempt":
            raise _path_error()
        path = self._staging(parts[1])
        if _kind(path) != stat.S_IFDIR:
            raise _path_error()
        return path

    def snapshot(self, input_file: Path, operation_id: str) -> SourceSnapshot:
        operation = self._operation(operation_id)
        try:
            info = input_file.lstat()
        except FileNotFoundError as exc:
            raise DocumentError("输入文件不存在", code="DOCUMENT_NOT_FOUND") from exc
        except OSError as exc:
            raise StorageError("无法读取输入文件", code="STORAGE_READ_ERROR") from exc
        if not stat.S_ISREG(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise DocumentError("输入必须为普通文件", code="DOCUMENT_NOT_REGULAR_FILE")
        try:
            file_type = DocumentType(input_file.suffix.lower().removeprefix("."))
        except ValueError as exc:
            raise DocumentError("不支持的文档类型", code="DOCUMENT_UNSUPPORTED_TYPE") from exc
        if info.st_size > self.max_file_bytes:
            raise DocumentError("文件超过大小限制", code="DOCUMENT_TOO_LARGE")
        try:
            operation.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            raise StorageError("无法创建操作临时目录", code="STORAGE_WRITE_ERROR") from exc
        destination = operation / "source.snapshot"
        try:
            size, digest, header = self._copy_input(input_file, destination)
            if not size:
                raise DocumentError("输入文件为空", code="DOCUMENT_EMPTY")
            if file_type == DocumentType.PDF and not header.startswith(b"%PDF-"):
                raise DocumentError("PDF 文件头不合法", code="DOCUMENT_INVALID_PDF")
            try:
                return SourceSnapshot(
                    file_name=input_file.name,
                    file_type=file_type,
                    file_size_bytes=size,
                    file_sha256=digest,
                    snapshot_path=destination,
                )
            except ValidationError as exc:
                raise _path_error() from exc
        except BaseException:
            # 只清理本次成功创建的目录，绝不清理其他执行者的目录。
            try:
                self.cleanup(operation_id)
            except StorageError:
                logger.warning("Snapshot cleanup failed: code=STORAGE_WRITE_ERROR")
            raise

    def _copy_input(self, source: Path, destination: Path) -> tuple[int, str, bytes]:
        digest = hashlib.sha256()
        size = 0
        header = b""
        try:
            reader = source.open("rb")
        except OSError as exc:
            raise StorageError("无法打开输入文件", code="STORAGE_READ_ERROR") from exc
        with reader:
            try:
                with destination.open("xb") as writer:
                    while chunk := _read_chunk(reader):
                        if not size:
                            header = chunk[:5]
                        size += len(chunk)
                        if size > self.max_file_bytes:
                            raise DocumentError("文件超过大小限制", code="DOCUMENT_TOO_LARGE")
                        writer.write(chunk)
                        digest.update(chunk)
            except OSError as exc:
                raise StorageError("无法写入临时快照", code="STORAGE_WRITE_ERROR") from exc
        return size, digest.hexdigest(), header

    def publish_original(self, snapshot: SourceSnapshot, document_id: str) -> str:
        document_id = self._id(document_id)
        key = original_key(document_id, snapshot.file_type)
        target = self.resolve_path(key)
        try:
            parts = snapshot.snapshot_path.relative_to(self.root).parts
            if len(parts) != 3 or parts[0] != "tmp" or parts[2] != "source.snapshot":
                raise _path_error()
            operation = self._operation(parts[1])
            source = self.resolve_path(f"tmp/{parts[1]}/source.snapshot")
            expected = (snapshot.file_size_bytes, snapshot.file_sha256)
            if _measure(source) != expected:
                raise _artifact_error()
            if _kind(target.parent) is not None:
                if _measure(target) != expected:
                    raise _artifact_error()
                return key
            # 在同一 DATA_DIR 下先复制，再整目录 rename；不共享可写 inode。
            candidate = operation / "original-candidate"
            candidate.mkdir(exist_ok=False)
            copy = candidate / target.name
            shutil.copyfile(source, copy)
            if _measure(copy) != expected:
                raise _artifact_error()
            target.parent.parent.mkdir(parents=True, exist_ok=True)
            try:
                candidate.rename(target.parent)
            except OSError:
                # 并发发布时只接受字节完全一致的原件，不覆盖已有文件。
                if _kind(target.parent) is None or _measure(target) != expected:
                    raise
            return key
        except ValueError as exc:
            raise _path_error() from exc
        except OSError as exc:
            raise StorageError("无法发布原文件", code="STORAGE_WRITE_ERROR") from exc

    def prepare_attempt(self, operation_id: str) -> Path:
        operation = self._operation(operation_id)
        staging = self._staging(operation_id)
        if _kind(operation) != stat.S_IFDIR:
            raise _path_error()
        try:
            staging.mkdir(exist_ok=False)
        except OSError as exc:
            raise StorageError("无法创建解析暂存目录", code="STORAGE_WRITE_ERROR") from exc
        return staging

    def write_manifest(self, staging_dir: Path, manifest: DocumentManifest) -> None:
        staging = self._require_staging(staging_dir)
        # frozen 不代表深层列表不可变；再次验证实际序列化内容。
        try:
            checked = DocumentManifest.model_validate(manifest.model_dump(mode="python"))
        except ValidationError as exc:
            raise _artifact_error() from exc
        target = staging / "manifest.json"
        if _kind(target) is not None:
            raise StorageError("Manifest 已存在", code="STORAGE_WRITE_ERROR")
        try:
            with target.open("xb") as file:
                file.write((checked.model_dump_json(indent=2) + "\n").encode("utf-8"))
        except OSError as exc:
            raise StorageError("无法写入 Manifest", code="STORAGE_WRITE_ERROR") from exc

    def _verify_bundle(self, directory: Path) -> DocumentManifest:
        """核对源文件、正文与所有声明文件；不依赖 DB 状态。"""
        try:
            manifest_file = directory / "manifest.json"
            if _kind(directory) != stat.S_IFDIR or _kind(manifest_file) != stat.S_IFREG:
                raise _artifact_error()
            manifest = DocumentManifest.model_validate_json(manifest_file.read_bytes())
            source = self.resolve_path(manifest.source.original_path)
            if _measure(source) != (manifest.source.file_size_bytes, manifest.source.file_sha256):
                raise _artifact_error()
            expected_paths = {"manifest.json", "content.md"}
            content_file = directory / "content.md"
            if _kind(content_file) != stat.S_IFREG:
                raise _artifact_error()
            raw = content_file.read_bytes()
            text = raw.decode("utf-8")
            if (
                not text.strip()
                or text.startswith("\ufeff")
                or "\r" in text
                or hashlib.sha256(raw).hexdigest() != manifest.content.sha256
                or len(text) != manifest.content.char_count
            ):
                raise _artifact_error()
            optional = manifest.optional_artifacts
            for key, size, digest in (
                (
                    optional.content_list_path,
                    optional.content_list_size_bytes,
                    optional.content_list_sha256,
                ),
                (optional.layout_path, optional.layout_size_bytes, optional.layout_sha256),
            ):
                if key is not None:
                    expected_paths.add(key)
                    if _measure(directory / key) != (size, digest):
                        raise _artifact_error()
            for asset in manifest.assets:
                expected_paths.add(asset.path)
            # 先逐级遍历，防止图片路径中间的目录为链接。
            if self._bundle_files(directory) != expected_paths:
                raise _artifact_error()
            for asset in manifest.assets:
                if _measure(directory / asset.path) != (asset.size_bytes, asset.sha256):
                    raise _artifact_error()
            return manifest
        except (OSError, ValueError, StorageError) as exc:
            raise _artifact_error() from exc

    def _bundle_files(self, directory: Path) -> set[str]:
        files: set[str] = set()
        folded_paths: set[str] = set()
        pending = [directory]
        while pending:
            current = pending.pop()
            for path in current.iterdir():
                kind = _kind(path)
                key = path.relative_to(directory).as_posix()
                _PATH.validate_python(key)
                folded = key.casefold()
                if folded in folded_paths:
                    raise _artifact_error()
                folded_paths.add(folded)
                if kind == stat.S_IFDIR:
                    pending.append(path)
                elif kind == stat.S_IFREG:
                    files.add(key)
                else:
                    raise _artifact_error()
        return files

    def publish_attempt(self, operation_id: str, document_id: str, attempt_count: int) -> str:
        document_id = self._id(document_id)
        if type(attempt_count) is not int or attempt_count < 1:
            raise _path_error()
        staging = self._staging(operation_id)
        key = attempt_key(document_id, attempt_count)
        target = self.resolve_path(key)
        manifest = self._verify_bundle(staging)
        if manifest.document_id != document_id or manifest.attempt_count != attempt_count:
            raise _artifact_error()
        try:
            if _kind(target) is not None:
                raise StorageError("Attempt 目录已存在", code="STORAGE_WRITE_ERROR")
            target.parent.mkdir(parents=True, exist_ok=True)
            staging.rename(target)
        except OSError as exc:
            raise StorageError("无法发布解析产物", code="STORAGE_WRITE_ERROR") from exc
        return f"{key}/manifest.json"

    def validate_artifacts(
        self,
        original_path: str,
        artifact: DocumentArtifact,
    ) -> DocumentManifest:
        try:
            manifest_path = self.resolve_path(artifact.manifest_path)
            if manifest_path.name != "manifest.json":
                raise _artifact_error()
            manifest = self._verify_bundle(manifest_path.parent)
            prefix = attempt_key(manifest.document_id, manifest.attempt_count)
            if (
                original_path != manifest.source.original_path
                or artifact.manifest_path != f"{prefix}/manifest.json"
                or artifact.content_path != f"{prefix}/content.md"
                or artifact.schema_version != manifest.schema_version
                or artifact.content_sha256 != manifest.content.sha256
                or artifact.char_count != manifest.content.char_count
                or artifact.page_count != manifest.content.page_count
            ):
                raise _artifact_error()
            return manifest
        except StorageError as exc:
            raise _artifact_error() from exc

    def cleanup(self, operation_id: str) -> None:
        operation = self._operation(operation_id)
        try:
            kind = _kind(operation)
            if kind is None:
                return
            if kind != stat.S_IFDIR:
                raise _path_error()
            shutil.rmtree(operation)
        except OSError as exc:
            raise StorageError("无法清理操作临时目录", code="STORAGE_WRITE_ERROR") from exc
