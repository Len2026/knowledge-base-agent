"""AS01–AS14：本地存储专项，所有文件均位于 pytest 临时目录。"""

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from knowledge_base_agent.core.exceptions import DocumentError, StorageError
from knowledge_base_agent.documents.models import (
    AssetMetadata,
    ContentFormat,
    ContentMetadata,
    DocumentArtifact,
    DocumentManifest,
    DocumentType,
    OptionalArtifacts,
    ParseContext,
    ParserMetadata,
    ParserType,
    SourceMetadata,
    SourceSnapshot,
    attempt_key,
)
from knowledge_base_agent.documents.parsers.text_parser import TextParser
from knowledge_base_agent.documents.protocol import DocumentStorage
from knowledge_base_agent.documents.storage import LocalStorage


def _id() -> str:
    return str(uuid4())


def _input(tmp_path: Path, name: str = "知识.md", raw: bytes = b"# Test\r\nText") -> Path:
    path = tmp_path / name
    path.write_bytes(raw)
    return path


def _snapshot(storage: LocalStorage, tmp_path: Path) -> tuple[str, SourceSnapshot]:
    op = _id()
    return op, storage.snapshot(_input(tmp_path), op)


def _bundle(
    storage: LocalStorage,
    tmp_path: Path,
    *,
    document_id: str | None = None,
    attempt: int = 1,
) -> tuple[str, DocumentManifest, DocumentArtifact]:
    op, snapshot = _snapshot(storage, tmp_path)
    doc = document_id or _id()
    source = storage.publish_original(snapshot, doc)
    staging = storage.prepare_attempt(op)
    parsed = TextParser().parse(
        storage.resolve_path(source),
        ParseContext(
            document_id=doc,
            user_id="default_user",
            file_type=DocumentType.MD,
            attempt_count=attempt,
            attempt_id=_id(),
        ),
        staging,
    )
    manifest = DocumentManifest(
        schema_version=1,
        document_id=doc,
        user_id="default_user",
        attempt_count=attempt,
        source=SourceMetadata(
            file_name=snapshot.file_name,
            file_type=snapshot.file_type,
            file_size_bytes=snapshot.file_size_bytes,
            file_sha256=snapshot.file_sha256,
            original_path=source,
        ),
        created_at=datetime.now(UTC),
        parser=parsed.parser,
        content=parsed.content,
    )
    storage.write_manifest(staging, manifest)
    prefix = attempt_key(doc, attempt)
    artifact = DocumentArtifact(
        schema_version=1,
        manifest_path=f"{prefix}/manifest.json",
        content_path=f"{prefix}/content.md",
        content_sha256=manifest.content.sha256,
        char_count=manifest.content.char_count,
        page_count=None,
    )
    return op, manifest, artifact


def test_storage_resolves_root_relative_to_project(tmp_path: Path) -> None:
    """AS01：相对 DATA_DIR 以项目根为基准，构造时不创建目录。"""
    storage = LocalStorage(Path("data"), project_root=tmp_path)
    contract: DocumentStorage = storage
    assert contract.resolve_path("documents/sample") == tmp_path / "data/documents/sample"
    assert not storage.root.exists()
    absolute = LocalStorage(tmp_path / "absolute", project_root=tmp_path / "other")
    assert absolute.root == tmp_path / "absolute"


def test_storage_handles_unicode_and_spaces(tmp_path: Path) -> None:
    """AS02：中文和空格路径、原文件名与原始字节。"""
    storage = LocalStorage(tmp_path / "数据 目录")
    source = _input(tmp_path, "知识 笔记.MD", "中文\r\n".encode())
    snap = storage.snapshot(source, _id())
    assert snap.file_name == source.name
    assert snap.file_type == DocumentType.MD
    assert snap.snapshot_path.read_bytes() == source.read_bytes()


def test_storage_rejects_links_and_non_directory_ancestors(tmp_path: Path) -> None:
    """AS03：拒绝非目录祖先；能创建链接的平台额外检查链接。"""
    storage = LocalStorage(tmp_path / "data")
    storage.root.mkdir()
    (storage.root / "regular").write_bytes(b"x")
    with pytest.raises(StorageError, match="不安全"):
        storage.resolve_path("regular/child")
    outside = tmp_path / "outside"
    outside.mkdir()
    link = storage.root / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        # Windows 无开发者模式或相应权限时不创建 symlink。
        assert not link.exists()
    else:
        with pytest.raises(StorageError) as exc:
            storage.resolve_path("link/child")
        assert exc.value.code == "STORAGE_PATH_ERROR"
        assert list(outside.iterdir()) == []


def test_storage_rejects_traversal(tmp_path: Path) -> None:
    """AS04：逻辑路径和 operation/document ID 均不可逃逸。"""
    storage = LocalStorage(tmp_path / "data")
    for key in ("../outside", "a/../b", "a//b", "a/./b", "", "a/.."):
        with pytest.raises(StorageError) as exc:
            storage.resolve_path(key)
        assert exc.value.code == "STORAGE_PATH_ERROR"
    with pytest.raises(StorageError):
        storage.snapshot(_input(tmp_path), "../outside")
    with pytest.raises(StorageError):
        storage.cleanup("../outside")
    assert not storage.root.exists()


def test_storage_rejects_windows_unsafe_paths(tmp_path: Path) -> None:
    """AS05：Windows 盘符、UNC、ADS、保留设备名等。"""
    storage = LocalStorage(tmp_path / "data")
    for key in (
        "C:/file",
        r"C:\file",
        r"\\server\share\file",
        "/absolute",
        "a/CON.txt",
        "a/name:stream",
        "a/trailing.",
        "a/trailing ",
        "a/COM1",
        "a/LPT².txt",
    ):
        with pytest.raises(StorageError) as exc:
            storage.resolve_path(key)
        assert exc.value.code == "STORAGE_PATH_ERROR"


def test_storage_snapshot_validates_input(tmp_path: Path) -> None:
    """AS06：不存在、非文件、不支持类型、空文件及 PDF 文件头。"""
    storage = LocalStorage(tmp_path / "data")
    inputs = (
        (tmp_path / "missing.md", "DOCUMENT_NOT_FOUND"),
        (tmp_path, "DOCUMENT_NOT_REGULAR_FILE"),
        (_input(tmp_path, "unsupported.docx"), "DOCUMENT_UNSUPPORTED_TYPE"),
        (_input(tmp_path, "empty.md", b""), "DOCUMENT_EMPTY"),
        (_input(tmp_path, "bad.pdf", b"not a PDF"), "DOCUMENT_INVALID_PDF"),
    )
    for path, code in inputs:
        op = _id()
        with pytest.raises(DocumentError) as exc:
            storage.snapshot(path, op)
        assert exc.value.code == code
        assert not storage.resolve_path(f"tmp/{op}").exists()
    valid = _input(tmp_path, "valid.PDF", b"%PDF-1.7\nfixture")
    assert storage.snapshot(valid, _id()).file_type == DocumentType.PDF


def test_storage_snapshot_hash_matches_copied_bytes(tmp_path: Path) -> None:
    """AS07：多块读取、原始字节指纹、输入变更不影响快照。"""
    storage = LocalStorage(tmp_path / "data")
    raw = b"abc\r\n" * 250_000
    path = _input(tmp_path, raw=raw)
    snap = storage.snapshot(path, _id())
    path.write_bytes(b"changed")
    assert snap.file_sha256 == hashlib.sha256(raw).hexdigest()
    assert snap.file_size_bytes == len(raw)
    assert snap.snapshot_path.read_bytes() == raw


def test_storage_publishes_immutable_original(tmp_path: Path) -> None:
    """AS08：相同指纹复用；损坏原件及损坏快照不可覆盖。"""
    storage = LocalStorage(tmp_path / "data")
    op, snap = _snapshot(storage, tmp_path)
    doc = _id()
    key = storage.publish_original(snap, doc)
    original = storage.resolve_path(key)
    assert key == f"documents/{doc}/original/source.md"
    assert original.read_bytes() == snap.snapshot_path.read_bytes()
    assert storage.publish_original(snap, doc) == key
    snap.snapshot_path.write_bytes(b"changed")
    assert original.read_bytes() != b"changed"
    with pytest.raises(DocumentError):
        storage.publish_original(snap, doc)
    _, fresh = _snapshot(storage, tmp_path)
    original.write_bytes(b"corrupted")
    with pytest.raises(DocumentError) as exc:
        storage.publish_original(fresh, doc)
    assert exc.value.code == "DOCUMENT_ARTIFACT_INVALID"
    assert original.read_bytes() == b"corrupted"
    storage.cleanup(op)
    assert original.exists()


def test_storage_enforces_size_limit(tmp_path: Path) -> None:
    """AS09：允许刚好达到限制；拒绝超过限制的输入。"""
    storage = LocalStorage(tmp_path / "data", max_file_bytes=4)
    assert storage.snapshot(_input(tmp_path, raw=b"1234"), _id()).file_size_bytes == 4
    op = _id()
    with pytest.raises(DocumentError) as exc:
        storage.snapshot(_input(tmp_path, raw=b"12345"), op)
    assert exc.value.code == "DOCUMENT_TOO_LARGE"
    assert not storage.resolve_path(f"tmp/{op}").exists()


def test_storage_publishes_verified_attempt(tmp_path: Path) -> None:
    """AS10：先校验完整暂存目录，再发布并返回 manifest 键。"""
    storage = LocalStorage(tmp_path / "data")
    op, manifest, artifact = _bundle(storage, tmp_path)
    assert not storage.resolve_path(artifact.manifest_path).exists()
    key = storage.publish_attempt(op, manifest.document_id, manifest.attempt_count)
    assert key == artifact.manifest_path
    assert storage.validate_artifacts(manifest.source.original_path, artifact) == manifest
    assert not storage.resolve_path(f"tmp/{op}/attempt").exists()


def test_storage_attempts_are_independent_and_not_overwritten(tmp_path: Path) -> None:
    """AS11：attempt 1/2 独立；禁止覆盖已发布目录。"""
    storage = LocalStorage(tmp_path / "data")
    op1, m1, a1 = _bundle(storage, tmp_path)
    storage.publish_attempt(op1, m1.document_id, 1)
    op2, m2, a2 = _bundle(storage, tmp_path, document_id=m1.document_id, attempt=2)
    storage.publish_attempt(op2, m2.document_id, 2)
    assert a1.manifest_path != a2.manifest_path
    assert storage.validate_artifacts(m1.source.original_path, a1) == m1
    assert storage.validate_artifacts(m2.source.original_path, a2) == m2
    op3, m3, _ = _bundle(storage, tmp_path, document_id=m1.document_id)
    with pytest.raises(StorageError) as exc:
        storage.publish_attempt(op3, m3.document_id, 1)
    assert exc.value.code == "STORAGE_WRITE_ERROR"
    assert storage.validate_artifacts(m1.source.original_path, a1) == m1


def test_storage_publish_failure_leaves_staging_unpublished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AS12：模拟 rename 写入失败，不出现已发布的半成品。"""
    storage = LocalStorage(tmp_path / "data")
    op, manifest, artifact = _bundle(storage, tmp_path)

    def fail_rename(self: Path, target: Path) -> Path:
        raise OSError("simulated rename failure")

    monkeypatch.setattr(Path, "rename", fail_rename)
    with pytest.raises(StorageError) as exc:
        storage.publish_attempt(op, manifest.document_id, 1)
    assert exc.value.code == "STORAGE_WRITE_ERROR"
    assert not storage.resolve_path(artifact.manifest_path).exists()
    assert storage.resolve_path(f"tmp/{op}/attempt/manifest.json").is_file()


def test_storage_cleanup_is_scoped_and_idempotent(tmp_path: Path) -> None:
    """AS13：只清理当前 operation，不删除其他操作或已发布文件。"""
    storage = LocalStorage(tmp_path / "data")
    op, manifest, artifact = _bundle(storage, tmp_path)
    storage.publish_attempt(op, manifest.document_id, 1)
    other, snap = _snapshot(storage, tmp_path)
    with pytest.raises(StorageError):
        storage.snapshot(_input(tmp_path), other)
    storage.cleanup(op)
    storage.cleanup(op)
    assert not storage.resolve_path(f"tmp/{op}").exists()
    assert snap.snapshot_path.is_file()
    assert storage.validate_artifacts(manifest.source.original_path, artifact) == manifest


def test_storage_detects_invalid_artifacts(tmp_path: Path) -> None:
    """AS14：正文、原件、manifest、DB 摘要、PDF 可选附件的完整性。"""
    storage = LocalStorage(tmp_path / "data")
    op, manifest, artifact = _bundle(storage, tmp_path)
    staging = storage.resolve_path(f"tmp/{op}/attempt")
    content = staging / "content.md"
    raw = content.read_bytes()
    content.write_bytes(b"tampered")
    with pytest.raises(DocumentError) as exc:
        storage.publish_attempt(op, manifest.document_id, 1)
    assert exc.value.code == "DOCUMENT_ARTIFACT_INVALID"
    content.write_bytes(raw)
    (staging / "unexpected.txt").write_text("extra", encoding="utf-8")
    with pytest.raises(DocumentError):
        storage.publish_attempt(op, manifest.document_id, 1)
    (staging / "unexpected.txt").unlink()
    storage.publish_attempt(op, manifest.document_id, 1)
    original = storage.resolve_path(manifest.source.original_path)
    original_raw = original.read_bytes()
    original.write_bytes(b"tampered original")
    with pytest.raises(DocumentError):
        storage.validate_artifacts(manifest.source.original_path, artifact)
    original.write_bytes(original_raw)
    with pytest.raises(DocumentError):
        storage.validate_artifacts(
            manifest.source.original_path,
            artifact.model_copy(update={"char_count": artifact.char_count + 1}),
        )
    manifest_file = storage.resolve_path(artifact.manifest_path)
    manifest_file.write_bytes(b"invalid json")
    with pytest.raises(DocumentError):
        storage.validate_artifacts(manifest.source.original_path, artifact)

    # 无需真实 PDF 解析，手工生成 MinerU 约定产物以测试通用存储边界。
    pdf_op = _id()
    pdf = storage.snapshot(_input(tmp_path, "example.pdf", b"%PDF-1.7\nfixture"), pdf_op)
    doc = _id()
    source_key = storage.publish_original(pdf, doc)
    output = storage.prepare_attempt(pdf_op)
    (output / "content.md").write_bytes(b"PDF")
    (output / "content_list.json").write_bytes(b"[]")
    (output / "images").mkdir()
    (output / "images/pic.jpg").write_bytes(b"image")
    pdf_manifest = DocumentManifest(
        schema_version=1,
        document_id=doc,
        user_id="default_user",
        attempt_count=1,
        source=SourceMetadata(
            file_name=pdf.file_name,
            file_type=pdf.file_type,
            file_size_bytes=pdf.file_size_bytes,
            file_sha256=pdf.file_sha256,
            original_path=source_key,
        ),
        created_at=datetime.now(UTC),
        parser=ParserMetadata(name=ParserType.MINERU, model_version="vlm", language="ch"),
        content=ContentMetadata(
            format=ContentFormat.MARKDOWN,
            sha256=hashlib.sha256(b"PDF").hexdigest(),
            char_count=3,
        ),
        optional_artifacts=OptionalArtifacts(
            content_list_path="content_list.json",
            content_list_size_bytes=2,
            content_list_sha256=hashlib.sha256(b"[]").hexdigest(),
        ),
        assets=[
            AssetMetadata(
                path="images/pic.jpg",
                size_bytes=5,
                sha256=hashlib.sha256(b"image").hexdigest(),
            )
        ],
    )
    storage.write_manifest(output, pdf_manifest)
    (output / "content_list.json").write_bytes(b"{}")
    with pytest.raises(DocumentError):
        storage.publish_attempt(pdf_op, doc, 1)
    (output / "content_list.json").write_bytes(b"[]")
    (output / "images/pic.jpg").unlink()
    with pytest.raises(DocumentError):
        storage.publish_attempt(pdf_op, doc, 1)
    (output / "images/pic.jpg").write_bytes(b"image")
    assert storage.publish_attempt(pdf_op, doc, 1) == f"documents/{doc}/attempts/1/manifest.json"
