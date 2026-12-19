"""MP01–MP08：内存 ZIP、真实 PDF 解析器及 LocalStorage，零外部请求。"""

import hashlib
import json
import stat
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import httpx
import pytest

from knowledge_base_agent.config.settings import MinerUSettings
from knowledge_base_agent.core.exceptions import (
    DocumentError,
    MinerUError,
    RepositoryError,
    StorageError,
)
from knowledge_base_agent.documents.models import (
    ContentFormat,
    DocumentArtifact,
    DocumentManifest,
    DocumentType,
    MinerUTaskMetadata,
    OptionalArtifacts,
    ParseContext,
    ParsedDocument,
    ParserType,
    SourceMetadata,
    attempt_key,
)
from knowledge_base_agent.documents.parsers.mineru_parser import MinerUParser
from knowledge_base_agent.documents.protocol import DocumentParser
from knowledge_base_agent.documents.storage import LocalStorage
from knowledge_base_agent.integrations.mineru.client import MinerUClient

PDF = b"%PDF-1.7\nmock-pdf-bytes\n%%EOF"
UPLOAD = "https://mineru.oss-cn-shanghai.aliyuncs.com/api-upload/a?sig=upload-secret"
DOWNLOAD = "https://cdn-mineru.openxlab.org.cn/pdf/a.zip?sig=download-secret"
CTX = ParseContext(
    document_id="7a11e084-3c49-42ed-8ca8-af72d0328cf8",
    user_id="default_user",
    file_type=DocumentType.PDF,
    attempt_count=2,
    attempt_id="9ed92efd-145d-4d7d-8866-0b59c2fcd291",
)
DATA = f"{CTX.document_id}-2"


def _zip(*members: tuple[str | ZipInfo, bytes], stored: bool = False) -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_STORED if stored else ZIP_DEFLATED) as archive:
        for name, raw in members:
            archive.writestr(name, raw)
    return buffer.getvalue()


def _client(raw: bytes, events: list[str], **changes: object) -> MinerUClient:
    def handler(request: httpx.Request) -> httpx.Response:
        events.append(request.method)
        if request.method == "POST":
            assert json.loads(request.content)["files"][0]["data_id"] == DATA
            return httpx.Response(
                200, json={"code": 0, "data": {"batch_id": "batch-2", "file_urls": [UPLOAD]}}
            )
        if request.method == "PUT":
            assert request.content == PDF
            return httpx.Response(200)
        if request.url.host == "mineru.net":
            result = {"state": "done", "data_id": DATA, "full_zip_url": DOWNLOAD}
            return httpx.Response(
                200, json={"code": 0, "data": {"batch_id": "batch-2", "extract_result": [result]}}
            )
        assert str(request.url) == DOWNLOAD
        return httpx.Response(200, content=raw)

    return MinerUClient(
        MinerUSettings.model_validate({"api_token": "offline-token", **changes}),
        transport=httpx.MockTransport(handler),
    )


def _run(folder: Path, raw: bytes, **changes: object) -> ParsedDocument:
    source = folder / "source.PDF"
    source.write_bytes(PDF)
    out = folder / "out"
    out.mkdir(exist_ok=True)
    with _client(raw, [], **changes) as client:
        return MinerUParser(client).parse(source, CTX, out)


def _reject(folder: Path, raw: bytes, **changes: object) -> None:
    with pytest.raises(MinerUError) as exc:
        _run(folder, raw, **changes)
    assert exc.value.code == "MINERU_ARCHIVE_INVALID"
    assert list((folder / "out").iterdir()) == []


class TestArtifacts:
    def test_complete_bundle(self, tmp_path: Path) -> None:
        """MP01：完整 PDF 产物进入 Manifest V1，通过真实 5A.2 发布及哈希复核。"""
        markdown = "# 标题\n\n![图](images/图.png)\n"
        listing = b'[{"type":"text","page_idx":0}]'
        layout = b'{"pdf_info":[{"page_idx":0},{"page_idx":1}]}'
        image = b"\x89PNG\r\n\x1a\nsample"
        raw = _zip(
            ("full.md", b"\xef\xbb\xbf" + markdown.replace("\n", "\r\n").encode()),
            ("example_content_list.json", listing),
            ("layout.json", layout),
            ("images/", b""),
            ("images/图.png", image),
            ("images/sub/a.jpg", b"abc"),
            ("example_model.json", b"{}"),
            ("unused.pdf", b"skip"),
        )
        source = tmp_path / "用户文档.pdf"
        source.write_bytes(PDF)
        storage = LocalStorage(tmp_path / "data")
        op = str(uuid4())
        snap = storage.snapshot(source, op)
        key = storage.publish_original(snap, CTX.document_id)
        out = storage.prepare_attempt(op)
        events: list[str] = []

        def observe(metadata: MinerUTaskMetadata) -> None:
            events.append("observe")
            assert metadata.model_dump() == {"batch_id": "batch-2", "data_id": DATA}

        with _client(raw, events) as client:
            parser: DocumentParser = MinerUParser(client)
            parsed = parser.parse(storage.resolve_path(key), CTX, out, on_mineru_task=observe)
        assert events == ["POST", "observe", "PUT", "GET", "GET"]
        assert parsed.parser.name == ParserType.MINERU
        assert parsed.parser.model_version == "vlm" and parsed.parser.language == "ch"
        assert parsed.content.format == ContentFormat.MARKDOWN and parsed.content.page_count == 2
        assert (out / "content.md").read_bytes() == markdown.encode()
        assert parsed.content.char_count == len(markdown)
        assert parsed.content.sha256 == hashlib.sha256(markdown.encode()).hexdigest()
        assert (out / "content_list.json").read_bytes() == listing
        assert (out / "layout.json").read_bytes() == layout
        assert parsed.optional_artifacts.content_list_size_bytes == len(listing)
        assert parsed.optional_artifacts.layout_sha256 == hashlib.sha256(layout).hexdigest()
        assert [a.path for a in parsed.assets] == ["images/sub/a.jpg", "images/图.png"]
        assert parsed.assets[1].sha256 == hashlib.sha256(image).hexdigest()
        assert {p.name for p in out.iterdir()} == {
            "content.md",
            "content_list.json",
            "layout.json",
            "images",
        }
        manifest = DocumentManifest(
            schema_version=1,
            document_id=CTX.document_id,
            user_id=CTX.user_id,
            attempt_count=CTX.attempt_count,
            created_at=datetime.now(UTC),
            source=SourceMetadata(
                file_name=snap.file_name,
                file_type=snap.file_type,
                file_sha256=snap.file_sha256,
                file_size_bytes=snap.file_size_bytes,
                original_path=key,
            ),
            parser=parsed.parser,
            content=parsed.content,
            optional_artifacts=parsed.optional_artifacts,
            assets=parsed.assets,
        )
        storage.write_manifest(out, manifest)
        manifest_path = storage.publish_attempt(op, CTX.document_id, CTX.attempt_count)
        artifact = DocumentArtifact(
            schema_version=1,
            manifest_path=manifest_path,
            content_path=f"{attempt_key(CTX.document_id, CTX.attempt_count)}/content.md",
            content_sha256=parsed.content.sha256,
            char_count=parsed.content.char_count,
            page_count=2,
        )
        storage.cleanup(op)
        assert storage.validate_artifacts(key, artifact) == manifest

    def test_minimal_bundle_and_observer(self, tmp_path: Path) -> None:
        """MP02：最小正文、观察者失败即停、输入检查和保护已存在的产物。"""
        raw = _zip(("full.md", b"body\r"))
        source = tmp_path / "input.pdf"
        out = tmp_path / "out"
        out.mkdir()
        events: list[str] = []
        failure = RepositoryError("observer failed", code="MONGO_STATE_UNKNOWN")

        def stop(_: MinerUTaskMetadata) -> None:
            raise failure

        with _client(raw, events) as client:
            parser = MinerUParser(client)
            source.write_bytes(b"not PDF")
            with pytest.raises(DocumentError) as invalid:
                parser.parse(source, CTX, out)
            assert invalid.value.code == "DOCUMENT_INVALID_PDF"
            with pytest.raises(DocumentError):
                parser.parse(tmp_path / "bad.txt", CTX, out)
            assert not events
            source.write_bytes(PDF)
            with pytest.raises(RepositoryError) as exc:
                parser.parse(source, CTX, out, on_mineru_task=stop)
            assert exc.value is failure and events == ["POST"] and not list(out.iterdir())
            parsed = parser.parse(source, CTX, out)
            assert parsed.content.page_count is None and not parsed.assets
            assert parsed.optional_artifacts == OptionalArtifacts()
            assert [p.name for p in out.iterdir()] == ["content.md"]
            with pytest.raises(StorageError):
                parser.parse(source, CTX, out)
            assert (out / "content.md").read_bytes() == b"body\n"
            assert events == ["POST", "POST", "PUT", "GET", "GET"]

    def test_missing_or_invalid_markdown(self, tmp_path: Path) -> None:
        """MP03：不猜测其他 Markdown，拒绝空白、非法编码和二进制正文。"""
        _reject(tmp_path, _zip(("other.md", b"not full"), ("layout.json", b"{}")))
        for value in (b"", b" \r\n", b"\xff", b"a\x00b"):
            _reject(tmp_path, _zip(("full.md", value)))

    def test_nested_and_ambiguous(self, tmp_path: Path) -> None:
        """MP04：仅使用唯一正文所在目录，拒绝多个候选和重复目标。"""
        _reject(tmp_path, _zip(("full.md", b"one"), ("dir/full.md", b"two")))
        _reject(
            tmp_path,
            _zip(
                ("full.md", b"ok"), ("a_content_list.json", b"[]"), ("b_content_list.json", b"[]")
            ),
        )
        parsed = _run(
            tmp_path,
            _zip(
                ("a/b/full.md", b"ok"),
                ("a/b/images/file.png", b"img"),
                ("a/b/content_list.json", b"[]"),
                ("a/b/layout.json", b'{"pdf_info":[{"page_idx":5}]}'),
                ("other/images/missed.jpg", b"skip"),
                ("layout.json", b"{}"),
            ),
        )
        assert [a.path for a in parsed.assets] == ["images/file.png"]
        assert parsed.optional_artifacts.content_list_path == "content_list.json"
        assert parsed.content.page_count is None
        assert (tmp_path / "out" / "images" / "file.png").read_bytes() == b"img"


class TestArchive:
    def test_traversal(self, tmp_path: Path) -> None:
        """MP05：未选中的条目也不得包含绝对路径、父目录及空路径段。"""
        for name in ("../outside", "/root/x", "dir/../../x", "images/../x", "x//y", "./file"):
            _reject(tmp_path, _zip(("full.md", b"ok"), (name, b"bad")))
        assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "source.PDF"]

    def test_windows_paths(self, tmp_path: Path) -> None:
        """MP06：跨平台拒绝盘符、UNC、ADS、设备名、尾点尾空格和不区分大小写的碰撞。"""
        for name in (
            "C:/file",
            r"\\server\share\a",
            r"images\evil",
            "images/a.jpg:payload",
            "images/CON.png",
            "dir/LPT1.txt",
            "file.",
            "images/file ",
            "NUL",
            "images/a?b",
        ):
            raw = _zip(("full.md", b"ok"), (name, b"bad"))
            if "\\" in name:
                # Windows 的 zipfile 会把成员名里的反斜杠改成正斜杠，
                # 等长替换回反斜杠，构造真实的恶意成员名
                raw = raw.replace(name.replace("\\", "/").encode(), name.encode())
            _reject(tmp_path, raw)
        _reject(tmp_path, _zip(("full.md", b"ok"), ("images/A.png", b"1"), ("images/a.png", b"2")))
        _reject(tmp_path, _zip(("full.md", b"ok"), ("images/A/x", b"1"), ("images/a/y", b"2")))
        _reject(tmp_path, _zip(("full.md", b"ok"), ("images/a", b"1"), ("images/a/file", b"2")))

    def test_archive_limits(self, tmp_path: Path) -> None:
        """MP07：下载大小、总解压量和条目数分别生效，忽略文件也要计数。"""
        raw = _zip(("full.md", b"abcd"), ("other.bin", b"x" * 1000))
        with pytest.raises(MinerUError) as exc:
            _run(tmp_path, raw, max_zip_bytes=len(raw) - 1)
        assert exc.value.code == "MINERU_DOWNLOAD_ERROR"
        assert not list((tmp_path / "out").iterdir())
        _reject(tmp_path, raw, max_extracted_bytes=1003)
        _reject(tmp_path, raw, max_zip_entries=1)
        parsed = _run(
            tmp_path, raw, max_zip_bytes=len(raw), max_extracted_bytes=1004, max_zip_entries=2
        )
        assert parsed.content.char_count == 4

    def test_bad_members_and_crc(self, tmp_path: Path) -> None:
        """MP08：坏 ZIP、CRC、符号链接、非法 JSON 和空资源不会留下半成品。"""
        _reject(tmp_path, b"not-a-zip")
        raw = _zip(("full.md", b"abcd"), ("unused", b"xyz123"), stored=True)
        _reject(tmp_path, raw.replace(b"xyz123", b"zyx321"))
        link = ZipInfo("images/link")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        for entry in (
            (link, b"../../evil"),
            ("layout.json", b"{"),
            ("content_list.json", b"{}"),
            ("layout.json", b'{"score":NaN}'),
            ("images/empty.png", b""),
        ):
            _reject(tmp_path, _zip(("full.md", b"ok"), entry))
