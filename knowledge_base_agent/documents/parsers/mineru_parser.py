"""PDF 解析与 MinerU ZIP 规范化。只写入 5A.2 创建的本次空暂存目录。"""

import hashlib
import json
import stat
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import BinaryIO, cast
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from pydantic import TypeAdapter

from knowledge_base_agent.config.settings import MinerUSettings
from knowledge_base_agent.core.exceptions import DocumentError, MinerUError, StorageError
from knowledge_base_agent.documents.models import (
    AssetMetadata,
    ContentFormat,
    ContentMetadata,
    DocumentType,
    MinerUTaskMetadata,
    OptionalArtifacts,
    ParseContext,
    ParsedDocument,
    ParserMetadata,
    ParserType,
    RelativePath,
)
from knowledge_base_agent.documents.protocol import MinerUTaskObserver
from knowledge_base_agent.integrations.mineru.client import MinerUClient

_PATH: TypeAdapter[str] = TypeAdapter(RelativePath)
_CHUNK = 64 * 1024


def _invalid() -> MinerUError:
    return MinerUError("MinerU 压缩包或解析产物不合法", code="MINERU_ARCHIVE_INVALID")


def _check_paths(source: Path, output: Path, context: ParseContext) -> None:
    if context.file_type != DocumentType.PDF or source.suffix.lower() != ".pdf":
        raise DocumentError("MinerU 解析器只支持 PDF", code="DOCUMENT_UNSUPPORTED_TYPE")
    try:
        for path, kind in ((source, stat.S_IFREG), (output, stat.S_IFDIR)):
            info = path.lstat()
            if stat.S_IFMT(info.st_mode) != kind or (
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                raise StorageError("PDF 或暂存目录路径不安全", code="STORAGE_PATH_ERROR")
        if any(output.iterdir()):
            raise StorageError("解析暂存目录必须为空", code="STORAGE_PATH_ERROR")
    except OSError as exc:
        raise StorageError("无法检查 PDF 或暂存目录", code="STORAGE_PATH_ERROR") from exc


def _inspect(archive: ZipFile, settings: MinerUSettings) -> tuple[list[ZipInfo], str]:
    """所有条目都参与检查，包括不会输出的模型文件、目录和其他附带文件。"""
    entries = archive.infolist()
    if len(entries) > settings.max_zip_entries:
        raise _invalid()
    seen: set[str] = set()
    # 同一父目录的同名子项必须使用一致的大小写和类型，包含隐式创建的目录。
    nodes: dict[tuple[int, str], tuple[int, str, bool]] = {}
    roots: list[str] = []
    total = 0
    for entry in entries:
        total += entry.file_size
        if total > settings.max_extracted_bytes or entry.flag_bits & 1:
            raise _invalid()
        if entry.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
            raise _invalid()
        # Windows 上 ZipInfo.filename 可能已转换反斜杠，NUL 也会被截断。
        if entry.orig_filename != entry.filename:
            raise _invalid()
        name = entry.filename.removesuffix("/")
        _PATH.validate_python(name)
        key = name.casefold()
        kind = stat.S_IFMT(entry.external_attr >> 16)
        expected = stat.S_IFDIR if entry.is_dir() else stat.S_IFREG
        if key in seen or kind not in (0, expected) or entry.external_attr & 0x400:
            raise _invalid()
        seen.add(key)
        parent = 0
        parts = name.split("/")
        for i, part in enumerate(parts):
            is_dir = i < len(parts) - 1 or entry.is_dir()
            parent, original, directory = nodes.setdefault(
                (parent, part.casefold()), (len(nodes) + 1, part, is_dir)
            )
            if original != part or directory != is_dir:
                raise _invalid()
        if entry.is_dir():
            if entry.file_size:
                raise _invalid()
            continue
        if name.rsplit("/", 1)[-1] == "full.md":
            roots.append(name.removesuffix("full.md"))
    if len(roots) != 1:
        raise _invalid()
    return entries, roots[0]


def _destination(name: str, root: str) -> str | None:
    if not name.startswith(root):
        return None
    relative = name[len(root) :]
    if relative == "full.md":
        return "content.md"
    if relative == "layout.json" or relative.startswith("images/"):
        return relative
    if "/" not in relative and (
        relative == "content_list.json" or relative.endswith("_content_list.json")
    ):
        return "content_list.json"
    return None


def _unpack(archive: ZipFile, work: Path, settings: MinerUSettings) -> list[AssetMetadata]:
    entries, root = _inspect(archive, settings)
    assets: list[AssetMetadata] = []
    selected: set[str] = set()
    total = 0
    for entry in entries:
        if entry.is_dir():
            continue
        name = _destination(entry.filename, root)
        if name is not None:
            if name in selected or not entry.file_size:
                raise _invalid()
            selected.add(name)
            (work / name).parent.mkdir(parents=True, exist_ok=True)
        size = 0
        digest = hashlib.sha256()
        with archive.open(entry) as reader:
            writer = (work / name).open("xb") if name is not None else None
            try:
                # 读到 EOF 以验证 CRC。未入选的文件也计入解压预算，但不写盘。
                while chunk := reader.read(_CHUNK):
                    total += len(chunk)
                    size += len(chunk)
                    if total > settings.max_extracted_bytes:
                        raise _invalid()
                    if writer is not None:
                        writer.write(chunk)
                        digest.update(chunk)
            finally:
                if writer is not None:
                    writer.close()
        if size != entry.file_size:
            raise _invalid()
        if name is not None and name.startswith("images/"):
            assets.append(AssetMetadata(path=name, sha256=digest.hexdigest(), size_bytes=size))
    return sorted(assets, key=lambda item: item.path)


def _reject_constant(_: str) -> None:
    raise _invalid()


def _optional(work: Path) -> tuple[OptionalArtifacts, int | None]:
    """仅接受可验证的连续页序号，缺失时不由内容块数量推算页数。"""
    fields: dict[str, object] = {}
    pages = None
    for key in ("content_list", "layout"):
        path = work / f"{key}.json"
        if not path.exists():
            continue
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"), parse_constant=_reject_constant)
        if key == "content_list":
            if not isinstance(data, list):
                raise _invalid()
        else:
            if not isinstance(data, dict):
                raise _invalid()
            rows = data.get("pdf_info")
            if (
                isinstance(rows, list)
                and rows
                and all(
                    isinstance(row, dict)
                    and type(row.get("page_idx")) is int
                    and row["page_idx"] == i
                    for i, row in enumerate(rows)
                )
            ):
                pages = len(rows)
        fields[f"{key}_path"] = path.name
        fields[f"{key}_size_bytes"] = len(raw)
        fields[f"{key}_sha256"] = hashlib.sha256(raw).hexdigest()
    return OptionalArtifacts.model_validate(fields), pages


def _normalize(work: Path, assets: list[AssetMetadata], settings: MinerUSettings) -> ParsedDocument:
    path = work / "content.md"
    text = (
        path.read_bytes().decode("utf-8").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    )
    if not text.strip() or "\x00" in text:
        raise _invalid()
    raw = text.encode("utf-8")
    path.write_bytes(raw)
    optional, pages = _optional(work)
    return ParsedDocument(
        parser=ParserMetadata(
            name=ParserType.MINERU, model_version=settings.model_version, language=settings.language
        ),
        content=ContentMetadata(
            format=ContentFormat.MARKDOWN,
            sha256=hashlib.sha256(raw).hexdigest(),
            char_count=len(text),
            page_count=pages,
        ),
        optional_artifacts=optional,
        assets=assets,
    )


def _extract(source: BinaryIO, work: Path, settings: MinerUSettings) -> ParsedDocument:
    try:
        with ZipFile(source) as archive:
            assets = _unpack(archive, work, settings)
        return _normalize(work, assets, settings)
    except (BadZipFile, EOFError, RuntimeError, ValueError, zlib.error):
        raise _invalid() from None


class MinerUParser:
    """接收入口持有的同步客户端，绝不自行修改文档状态或发布 Manifest。"""

    def __init__(self, client: MinerUClient) -> None:
        self._client = client

    def parse(
        self,
        original_file: Path,
        context: ParseContext,
        output_dir: Path,
        *,
        on_mineru_task: MinerUTaskObserver | None = None,
    ) -> ParsedDocument:
        _check_paths(original_file, output_dir, context)
        data_id = f"{context.document_id}-{context.attempt_count}"
        try:
            pdf = original_file.open("rb")
        except OSError as exc:
            raise StorageError("无法打开 PDF 原件", code="STORAGE_READ_ERROR") from exc
        with pdf:
            try:
                if pdf.read(5) != b"%PDF-":
                    raise DocumentError("PDF 文件头不合法", code="DOCUMENT_INVALID_PDF")
                size = pdf.seek(0, 2)
                pdf.seek(0)
            except OSError as exc:
                raise StorageError("无法读取 PDF 原件", code="STORAGE_READ_ERROR") from exc
            batch = self._client.request_upload(data_id)
            if on_mineru_task is not None:
                # 等上层完成身份持久化。观察者抛错必须原样传播，不继续 PUT。
                on_mineru_task(MinerUTaskMetadata(batch_id=batch.batch_id, data_id=data_id))
            try:
                self._client.upload_pdf(batch.file_urls[0], pdf, size)
            except OSError as exc:
                raise StorageError("上传时无法读取 PDF", code="STORAGE_READ_ERROR") from exc
        result_url = self._client.wait_for_result(batch.batch_id, data_id)
        try:
            # 使用同一文件句柄回卷，兼容 Windows 临时文件的共享限制。
            with TemporaryDirectory(dir=output_dir) as tmp:
                work = Path(tmp)
                with TemporaryFile(mode="w+b", dir=output_dir) as archive_file:
                    archive = cast(BinaryIO, archive_file)
                    self._client.download_zip(result_url, archive)
                    parsed = _extract(archive, work, self._client.settings)
                # 在本次独占的空暂存目录内交付产物。最终发布仍由 LocalStorage 负责。
                for child in sorted(work.iterdir()):
                    dest = output_dir / child.name
                    if dest.exists() or dest.is_symlink():
                        raise StorageError("暂存产物已存在", code="STORAGE_WRITE_ERROR")
                    child.rename(dest)
                return parsed
        except OSError as exc:
            raise StorageError("无法读写 PDF 暂存产物", code="STORAGE_WRITE_ERROR") from exc
