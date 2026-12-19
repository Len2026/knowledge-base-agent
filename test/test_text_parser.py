"""AT01–AT10：本地文本解析测试，不依赖外部服务。"""

import hashlib
from pathlib import Path
from uuid import uuid4

import pytest

from knowledge_base_agent.core.exceptions import DocumentError, StorageError
from knowledge_base_agent.documents.models import (
    ContentFormat,
    DocumentType,
    OptionalArtifacts,
    ParseContext,
    ParserType,
)
from knowledge_base_agent.documents.parsers.text_parser import TextParser
from knowledge_base_agent.documents.protocol import DocumentParser


def _context(file_type: DocumentType = DocumentType.MD) -> ParseContext:
    return ParseContext(
        document_id=str(uuid4()),
        user_id="default_user",
        file_type=file_type,
        attempt_count=1,
        attempt_id=str(uuid4()),
    )


def _paths(tmp_path: Path, raw: bytes, name: str = "source.md") -> tuple[Path, Path]:
    source = tmp_path / name
    source.write_bytes(raw)
    output = tmp_path / "attempt"
    output.mkdir(exist_ok=True)
    return source, output


def test_text_parser_markdown(tmp_path: Path) -> None:
    """AT01：中文 Markdown 正文、哈希、字符数和原文件不变。"""
    text = "# 知识库\n正文内容\n"
    source, output = _paths(tmp_path, text.encode())
    parser: DocumentParser = TextParser()
    parsed = parser.parse(source, _context(), output)
    assert parsed.parser.name == ParserType.MARKDOWN
    assert parsed.content.format == ContentFormat.MARKDOWN
    assert parsed.content.sha256 == hashlib.sha256(text.encode()).hexdigest()
    assert parsed.content.char_count == len(text)
    assert (output / "content.md").read_bytes() == source.read_bytes()


def test_text_parser_txt(tmp_path: Path) -> None:
    """AT02：TXT 统一输出 content.md，不添加 Markdown 标题。"""
    raw = "一行普通文本\n# 不是标题".encode()
    source, output = _paths(tmp_path, raw, "source.txt")
    parsed = TextParser().parse(source, _context(DocumentType.TXT), output)
    assert parsed.parser.name == ParserType.TEXT
    assert (output / "content.md").read_bytes() == raw


def test_text_parser_removes_utf8_bom(tmp_path: Path) -> None:
    """AT03：只移除文件开始的 UTF-8 BOM。"""
    raw = b"\xef\xbb\xbf" + "内容\ufeff末尾".encode()
    source, output = _paths(tmp_path, raw)
    TextParser().parse(source, _context(), output)
    assert (output / "content.md").read_bytes() == "内容\ufeff末尾".encode()
    assert source.read_bytes() == raw
    (output / "content.md").unlink()
    source.write_bytes(b"\xef\xbb\xbf" * 2 + b"text")
    TextParser().parse(source, _context(), output)
    assert (output / "content.md").read_bytes() == b"text"


def test_text_parser_normalizes_line_endings(tmp_path: Path) -> None:
    """AT04：CRLF、CR 转 LF，保留首尾空格与空行。"""
    source, output = _paths(tmp_path, b"  A\r\nB\rC\n\n ")
    result = TextParser().parse(source, _context(), output)
    expected = b"  A\nB\nC\n\n "
    assert (output / "content.md").read_bytes() == expected
    assert result.content.sha256 == hashlib.sha256(expected).hexdigest()


def test_text_parser_preserves_markdown_structure(tmp_path: Path) -> None:
    """AT05：Front Matter、表格、代码、标题、链接与图片引用不改写。"""
    raw = (
        "---\ntitle: 测试\n---\n# Heading\n\n| A | B |\n|---|---|\n| 1 | 2 |\n"
        "```python\n    print('x')\n```\n![图](https://example.invalid/image.png)\n"
    ).encode()
    source, output = _paths(tmp_path, raw)
    result = TextParser().parse(source, _context(), output)
    assert (output / "content.md").read_bytes() == raw
    assert list(output.iterdir()) == [output / "content.md"]
    assert not result.assets


def test_text_parser_rejects_empty_input(tmp_path: Path) -> None:
    """AT06：空文件失败，不生成正文。"""
    source, output = _paths(tmp_path, b"")
    with pytest.raises(DocumentError) as exc:
        TextParser().parse(source, _context(), output)
    assert exc.value.code == "DOCUMENT_EMPTY"
    assert not (output / "content.md").exists()


def test_text_parser_rejects_blank_input(tmp_path: Path) -> None:
    """AT07：仅空白或 BOM 的文档失败。"""
    for raw in (b" \r\n\t", b"\xef\xbb\xbf", "\u3000\n".encode()):
        source, output = _paths(tmp_path, raw)
        with pytest.raises(DocumentError) as exc:
            TextParser().parse(source, _context(), output)
        assert exc.value.code == "DOCUMENT_EMPTY"
        assert not (output / "content.md").exists()


def test_text_parser_rejects_non_utf8(tmp_path: Path) -> None:
    """AT08：不自动回退 GBK 或替换非法字符。"""
    source, output = _paths(tmp_path, b"\xff\xfe\xff")
    with pytest.raises(DocumentError) as exc:
        TextParser().parse(source, _context(), output)
    assert exc.value.code == "DOCUMENT_ENCODING_ERROR"
    assert not (output / "content.md").exists()


def test_text_parser_accepts_case_insensitive_suffix(tmp_path: Path) -> None:
    """AT09：大写后缀有效；PDF 与不匹配上下文拒绝。"""
    source, output = _paths(tmp_path, b"text", "source.TXT")
    TextParser().parse(source, _context(DocumentType.TXT), output)
    for file_type in (DocumentType.MD, DocumentType.PDF):
        with pytest.raises(DocumentError) as exc:
            TextParser().parse(source, _context(file_type), output)
        assert exc.value.code == "DOCUMENT_UNSUPPORTED_TYPE"


def test_text_parser_metadata_and_no_overwrite(tmp_path: Path) -> None:
    """AT10：TXT 元数据、无附件/远程回调、禁止覆盖及读写错误。"""
    source, output = _paths(tmp_path, b"# plain", "source.txt")
    context = _context(DocumentType.TXT)

    def forbidden_callback(*args: object) -> None:
        pytest.fail("文本解析不得触发 MinerU 回调")

    result = TextParser().parse(source, context, output, on_mineru_task=forbidden_callback)
    assert result.content.format == ContentFormat.PLAIN_TEXT
    assert result.content.page_count is None
    assert result.parser.model_version is None
    assert result.parser.language is None
    assert result.optional_artifacts == OptionalArtifacts()
    assert result.assets == []
    with pytest.raises(StorageError) as exc:
        TextParser().parse(source, context, output)
    assert exc.value.code == "STORAGE_WRITE_ERROR"
    assert (output / "content.md").read_bytes() == b"# plain"
    source.unlink()
    with pytest.raises(StorageError) as exc:
        TextParser().parse(source, context, output)
    assert exc.value.code == "STORAGE_READ_ERROR"
