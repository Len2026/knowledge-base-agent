"""本地 Markdown / TXT 解析；不调用模型、不下载附件。"""

import hashlib
import stat
from pathlib import Path

from knowledge_base_agent.core.exceptions import DocumentError, StorageError
from knowledge_base_agent.documents.models import (
    ContentFormat,
    ContentMetadata,
    DocumentType,
    ParseContext,
    ParsedDocument,
    ParserMetadata,
    ParserType,
)
from knowledge_base_agent.documents.protocol import MinerUTaskObserver


class TextParser:
    """按 ParseContext 选择格式，保留原始文本结构。"""

    def parse(
        self,
        original_file: Path,
        context: ParseContext,
        output_dir: Path,
        *,
        on_mineru_task: MinerUTaskObserver | None = None,
    ) -> ParsedDocument:
        if context.file_type == DocumentType.MD:
            parser, content_format = ParserType.MARKDOWN, ContentFormat.MARKDOWN
        elif context.file_type == DocumentType.TXT:
            parser, content_format = ParserType.TEXT, ContentFormat.PLAIN_TEXT
        else:
            raise DocumentError("本地文本解析器不支持该类型", code="DOCUMENT_UNSUPPORTED_TYPE")
        if original_file.suffix.lower() != f".{context.file_type.value}":
            raise DocumentError("文件后缀与解析上下文不一致", code="DOCUMENT_UNSUPPORTED_TYPE")
        try:
            info = original_file.lstat()
            if not stat.S_ISREG(info.st_mode) or (
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                raise StorageError("原文件路径不安全", code="STORAGE_PATH_ERROR")
            raw = original_file.read_bytes()
        except OSError as exc:
            raise StorageError("无法读取原始文本", code="STORAGE_READ_ERROR") from exc
        try:
            text = raw.decode("utf-8").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError as exc:
            raise DocumentError("文本不是合法 UTF-8", code="DOCUMENT_ENCODING_ERROR") from exc
        if not text.strip():
            raise DocumentError("文本内容为空", code="DOCUMENT_EMPTY")
        # 只移除文件起始 BOM；不 strip 正文，不改写标题或代码。
        payload = text.encode("utf-8")
        try:
            info = output_dir.lstat()
            if not stat.S_ISDIR(info.st_mode) or (
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                raise StorageError("解析暂存目录不安全", code="STORAGE_PATH_ERROR")
            with (output_dir / "content.md").open("xb") as file:
                file.write(payload)
        except OSError as exc:
            raise StorageError("无法写入标准化正文", code="STORAGE_WRITE_ERROR") from exc
        return ParsedDocument(
            parser=ParserMetadata(name=parser),
            content=ContentMetadata(
                format=content_format,
                sha256=hashlib.sha256(payload).hexdigest(),
                char_count=len(text),
            ),
        )
