"""只保留索引元数据。单机独占写锁及同目录原子指针。"""

import hashlib
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from time import sleep
from typing import Any, TypeVar
from uuid import uuid4

from pydantic import BaseModel

from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.documents.storage import LocalStorage
from knowledge_base_agent.retrieval.models import (
    ActiveIndex,
    DocumentIndex,
    IndexManifest,
    IndexReference,
    IndexScope,
    PhysicalIndex,
)

_M = TypeVar("_M", bound=BaseModel)
_ID = re.compile("[0-9a-f]{32}")


def _require(ok: bool, code: str = "INDEX_CATALOG_INVALID") -> None:
    if not ok:
        raise RetrievalError("无法确认本地索引状态", code=code)


def _raw(value: BaseModel) -> bytes:
    return value.model_dump_json().encode("utf-8")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read(path: Path, model: type[_M], checksum: str | None = None) -> _M:
    try:
        raw = path.read_bytes()
        if checksum is not None:
            _require(_sha(raw) == checksum)
        value = model.model_validate_json(raw)
        _require(raw == _raw(value))
        return value
    except (OSError, ValueError):
        raise RetrievalError("本地索引文件异常", code="INDEX_CATALOG_INVALID") from None


def _exclusive(path: Path, raw: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def _atomic(path: Path, raw: bytes) -> None:
    # Windows 上目标可能被读者短暂占用。所有句柄关闭后才 replace。
    tmp = path.with_name(uuid4().hex + ".tmp")
    _exclusive(tmp, raw)
    try:
        for attempt in range(4):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 3:
                    raise
                sleep(0.05 * (attempt + 1))
    finally:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)


class IndexCatalog:
    def __init__(self, storage: LocalStorage, scope: IndexScope):
        self.storage = storage
        self.scope = scope
        self.base = f"retrieval/{scope.user_key[:12]}"
        self._lock: bytes | None = None

    def _path(self, key: str) -> Path:
        return self.storage.resolve_path(f"{self.base}/{key}")

    def _build(self, build_id: str, name: str) -> Path:
        _require(bool(_ID.fullmatch(build_id)), "INDEX_ID_INVALID")
        return self._path(f"builds/{build_id}/{name}")

    def _identity(self) -> None:
        path = self._path("scope.json")
        if path.exists():
            _require(_read(path, IndexScope) == self.scope, "INDEX_SCOPE_MISMATCH")
        else:
            _require(
                not self._path("builds").exists() and not self._path("active.json").exists(),
                "INDEX_SCOPE_MISMATCH",
            )

    def _held(self) -> None:
        _require(
            self._lock is not None and self._path("build.lock").read_bytes() == self._lock,
            "INDEX_LOCK_LOST",
        )

    @contextmanager
    def writer(self) -> Iterator[None]:
        lock = self._path("build.lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        token = json.dumps(
            {"run_id": uuid4().hex, "pid": os.getpid(), "started": datetime.now(UTC).isoformat()}
        ).encode()
        try:
            _exclusive(lock, token)
        except FileExistsError:
            raise RetrievalError("已有构建锁，禁止抢占", code="INDEX_LOCKED") from None
        self._lock = token
        try:
            self._identity()
            scope_file = self._path("scope.json")
            if not scope_file.exists():
                _exclusive(scope_file, _raw(self.scope))
            yield
        finally:
            self._lock = None
            with suppress(OSError):
                if lock.read_bytes() == token:
                    lock.unlink()

    def active(self) -> ActiveIndex | None:
        self._identity()
        path = self._path("active.json")
        if not path.exists():
            return None
        pointer = _read(path, ActiveIndex)
        _require(pointer.scope == self.scope, "INDEX_SCOPE_MISMATCH")
        return pointer

    def begin(self, target: PhysicalIndex) -> None:
        self._held()
        _require(target.scope == self.scope, "INDEX_SCOPE_MISMATCH")
        path = self._build(target.build_id, "manifest.json")
        try:
            path.parent.mkdir(parents=True)
        except FileExistsError:
            raise RetrievalError("版本已存在", code="INDEX_COLLISION") from None
        self.progress(target, "BUILDING")
        self._build(target.build_id, "docs").mkdir()

    def progress(self, target: PhysicalIndex, state: str) -> None:
        self._held()
        path = self._build(target.build_id, "manifest.json")
        _require(target.scope == self.scope and state in {"BUILDING", "FAILED"})
        if state == "BUILDING":
            _require(not path.exists())
        else:
            _require(json.loads(path.read_bytes())["state"] == "BUILDING")
        _atomic(
            path,
            json.dumps(
                {"state": state, "target": target.model_dump(), "collection": target.collection}
            ).encode(),
        )

    def write_doc(self, target: PhysicalIndex, doc: DocumentIndex) -> str:
        self._held()
        _require(target.scope == self.scope and doc.entry.user_key == self.scope.user_key)
        path = self._build(target.build_id, f"docs/{doc.entry.document_id}.json")
        raw = _raw(doc)
        _exclusive(path, raw)
        return _sha(raw)

    def read_part(self, target: PhysicalIndex, document_id: str, checksum: str) -> DocumentIndex:
        _require(target.scope == self.scope, "INDEX_SCOPE_MISMATCH")
        _require(bool(re.fullmatch("[0-9a-f-]{36}", document_id)))
        path = self._build(target.build_id, f"docs/{document_id}.json")
        doc = _read(path, DocumentIndex, checksum)
        _require(doc.entry.document_id == document_id and doc.entry.user_key == self.scope.user_key)
        return doc

    def read_doc(self, manifest: IndexManifest, i: int) -> DocumentIndex:
        _require(manifest.target.scope == self.scope, "INDEX_SCOPE_MISMATCH")
        entry = manifest.snapshot.entries[i]
        doc = self.read_part(manifest.target, entry.document_id, manifest.doc_hashes[i])
        _require(
            doc.entry == entry
            and all(
                m.settings_fingerprint == manifest.recipe.settings_fingerprint for m in doc.chunks
            )
        )
        return doc

    def ready(self, manifest: IndexManifest) -> IndexReference:
        self._held()
        bid = manifest.target.build_id
        path = self._build(bid, "manifest.json")
        previous = json.loads(path.read_bytes())
        _require(
            manifest.target.scope == self.scope
            and previous["state"] == "BUILDING"
            and previous["target"] == manifest.target.model_dump()
        )
        raw = _raw(manifest)
        ref = IndexReference(build_id=bid, manifest_sha256=_sha(raw))
        _exclusive(self._build(bid, "ready.json"), _raw(ref))
        _atomic(path, raw)
        return ref

    def read(
        self, build_id: str, pinned: IndexReference | None = None
    ) -> tuple[IndexReference, IndexManifest]:
        self._identity()
        receipt = self._build(build_id, "ready.json")
        _require(receipt.is_file(), "INDEX_NOT_READY")
        ref = _read(receipt, IndexReference)
        _require(ref.build_id == build_id and (pinned is None or ref == pinned))
        manifest = _read(self._build(build_id, "manifest.json"), IndexManifest, ref.manifest_sha256)
        _require(
            manifest.target.build_id == build_id and manifest.target.scope == self.scope,
            "INDEX_SCOPE_MISMATCH",
        )
        return ref, manifest

    def switch(
        self, old: ActiveIndex | None, ref: IndexReference, *, calibration_id: str | None = None
    ) -> ActiveIndex:
        self._held()
        self.read(ref.build_id, ref)
        _require(self.active() == old, "INDEX_STALE_BASE")
        version = 2 if calibration_id is not None else 1
        _require(old is None or old.schema_version == version, "INDEX_MIGRATION_REQUIRED")
        if calibration_id is not None:
            # 延迟导入以保持发布包读取器和底层目录的依赖单向初始化。
            from knowledge_base_agent.retrieval.release import read_release

            read_release(self, ref, calibration_id)
            if old and old.current_calibration_id:
                read_release(self, old.current, old.current_calibration_id)
            self._held()
            _require(self.active() == old, "INDEX_STALE_BASE")
        pointer = ActiveIndex(
            schema_version=version,
            current_calibration_id=calibration_id,
            previous_calibration_id=old.current_calibration_id if old else None,
            scope=self.scope,
            generation=uuid4().hex,
            current=ref,
            previous=old.current if old else None,
        )
        try:
            _atomic(self._path("active.json"), _raw(pointer))
            _require(self.active() == pointer, "INDEX_PUBLISH_UNKNOWN")
        except (OSError, RetrievalError, KeyboardInterrupt):
            try:
                actual = self.active()
            except Exception:
                raise RetrievalError("请重新核对活动版本", code="INDEX_PUBLISH_UNKNOWN") from None
            if actual == pointer:
                return pointer
            code = "INDEX_PUBLISH_FAILED" if actual == old else "INDEX_PUBLISH_UNKNOWN"
            raise RetrievalError("指针切换未确认", code=code) from None

        return pointer

    def status(self) -> dict[str, Any]:
        pointer = self.active()
        current = pointer.current.build_id if pointer else None
        previous = pointer.previous.build_id if pointer and pointer.previous else None
        versions = []
        directory = self._path("builds")
        if directory.exists():
            for child in sorted(directory.iterdir()):
                bid = child.name
                if not _ID.fullmatch(bid):
                    continue
                state = "INCOMPLETE"
                size = None
                try:
                    path = self._build(bid, "manifest.json")
                    data = json.loads(path.read_bytes())
                    if data["state"] == "READY":
                        pin = pointer.current if pointer and current == bid else None
                        if pointer and previous == bid:
                            pin = pointer.previous
                        _, meta = self.read(bid, pin)
                        state = "READY"
                        size = meta.chunks * 4096
                    elif data["state"] in ("BUILDING", "FAILED"):
                        state = data["state"]
                except (OSError, KeyError, ValueError, TypeError, RetrievalError):
                    if bid == current:
                        raise RetrievalError("活动清单损坏", code="INDEX_CATALOG_INVALID") from None
                versions.append(
                    {
                        "build_id": bid,
                        "state": state,
                        "vector_bytes": size,
                        "unreferenced": bid not in (current, previous),
                    }
                )
        if pointer:
            self.read(pointer.current.build_id, pointer.current)
        return {
            "outcome": "ACTIVE" if pointer else "NO_ACTIVE",
            "build_id": current,
            "previous": previous,
            "locked": self._path("build.lock").exists(),
            "versions": versions,
        }
