"""只允许服务端生成的作用域、文件名和线程身份。"""

import hashlib
import json
import os
import re
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from knowledge_base_agent.config.settings import Settings
from knowledge_base_agent.core.exceptions import AppError

DATABASE = "graph-v1.sqlite3"
LOCK = DATABASE + ".lock"
SUFFIXES = ("", "-wal", "-shm", "-journal", ".lock")


class Unavailable(AppError):
    def __init__(self) -> None:
        super().__init__("图检查点不可用", code="CHECKPOINT_UNAVAILABLE")


def require(condition: bool) -> None:
    if not condition:
        raise Unavailable()


def _uuid(value: str) -> str:
    try:
        require(type(value) is str and str(UUID(value, version=4)) == value)
    except ValueError:
        raise Unavailable() from None
    return value


@dataclass(frozen=True, slots=True, repr=False)
class Scope:
    root: Path
    environment: str
    user_key: str
    run: str | None = None

    def __post_init__(self) -> None:
        require(self.root.is_absolute() and ".." not in self.root.parts)
        require(not str(self.root).startswith(("//", "\\\\")))
        if sys.platform == "win32":
            import ctypes

            require(ctypes.windll.kernel32.GetDriveTypeW(self.root.anchor) == 3)
            require(all(":" not in p and p.rstrip(" .") == p for p in self.root.parts[1:]))
        for value in (self.environment, self.user_key):
            require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None)
        if self.run is not None:
            _uuid(self.run)

    @classmethod
    def business(cls, settings: Settings) -> "Scope":
        from knowledge_base_agent.bootstrap.knowledge_profile import business_storage, index_scope

        storage = business_storage(settings)
        key = index_scope(settings, storage)
        return cls(storage.root, key.environment, key.user_key)

    @classmethod
    def acceptance(cls, root: Path, database: str, run: str) -> "Scope":
        from knowledge_base_agent.bootstrap.knowledge_profile import CHAT_ACCEPT_DB

        require(database == CHAT_ACCEPT_DB)
        return cls(root, "0" * 64, hashlib.sha256(_uuid(run).encode()).hexdigest(), run)

    @property
    def path(self) -> Path:
        folder = self.root / "checkpoints"
        if self.run is not None:
            return folder / "acceptance" / self.run / DATABASE
        return folder / "business" / self.environment / self.user_key / DATABASE

    def thread(self, session: str, request: str) -> str:
        key = [
            "kba-chat-checkpoint-v1",
            "business" if self.run is None else "acceptance",
            self.environment,
            self.user_key,
            _uuid(session),
            _uuid(request),
        ]
        raw = json.dumps(key, separators=(",", ":")).encode("utf-8")
        return "kba73v1-" + hashlib.sha256(raw).hexdigest()


def _private(path: Path) -> None:
    if sys.platform != "win32":
        path.chmod(0o700)
        return
    # 只处理本应用的私有叶目录。保护 DACL，子文件继承当前进程用户的完整访问权。
    import ctypes as ct
    from ctypes import wintypes as wt

    api = ct.windll.advapi32
    kernel = ct.windll.kernel32
    token = wt.HANDLE()
    require(bool(api.OpenProcessToken(wt.HANDLE(-1), 8, ct.byref(token))))
    try:
        size = wt.DWORD()
        api.GetTokenInformation(token, 1, None, 0, ct.byref(size))
        buf = ct.create_string_buffer(size.value)
        require(bool(api.GetTokenInformation(token, 1, buf, size, ct.byref(size))))
        sid = wt.LPWSTR()
        require(bool(api.ConvertSidToStringSidW(ct.c_void_p.from_buffer(buf), ct.byref(sid))))
        try:
            rule = f"D:P(A;OICI;FA;;;{sid.value})"
        finally:
            kernel.LocalFree(sid)
        descriptor = ct.c_void_p()
        require(
            bool(
                api.ConvertStringSecurityDescriptorToSecurityDescriptorW(
                    rule, 1, ct.byref(descriptor), None
                )
            )
        )
        try:
            require(bool(api.SetFileSecurityW(str(path), 0x80000004, descriptor)))
        finally:
            kernel.LocalFree(descriptor)
    finally:
        kernel.CloseHandle(token)


def _stat(path: Path) -> os.stat_result:
    info = path.lstat()
    require(not (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT))
    require(not stat.S_ISLNK(info.st_mode))
    return info


def inspect_files(scope: Scope, *, create: bool = False) -> int:
    folder = scope.path.parent
    for part in (*reversed(folder.parents), folder):
        try:
            info = _stat(part)
        except FileNotFoundError:
            if not create:
                raise Unavailable() from None
            part.mkdir(mode=0o700, exist_ok=True)
            info = _stat(part)
        require(stat.S_ISDIR(info.st_mode))
    if create:
        _private(folder)
    size = 0
    names = {DATABASE + suffix for suffix in SUFFIXES}
    for p in folder.iterdir():
        require(p.name in names)
        info = _stat(p)
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
        if p.name == LOCK:
            require(info.st_size == 0)
        elif not scope.path.exists():
            raise Unavailable()
        size += info.st_size
    return size
