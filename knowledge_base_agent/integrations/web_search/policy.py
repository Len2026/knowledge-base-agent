"""校验将要外发的完整问题，筛选可作为证据的网页片段。"""

import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit, urlunsplit

from knowledge_base_agent.core.exceptions import ToolError

_SENSITIVE = re.compile(
    r"(?i)(?:\b(?:sk|tvly)-[\w-]{8,}|\bbearer\s+\S+|"
    r"\b(?:api[ _-]?key|access[ _-]?token|token|password|secret|sig(?:nature)?"
    r"|x-amz-signature|x-goog-signature|auth(?:orization)?|credential)\s*[:=]|"
    r"file:|[a-z]:[\\/](?!/)|\\\\|(?:^|[\s(])(?:[/~]|\.\.?[/\\])\S+|"
    r"https?://[^/?#\s]*@)"
)
_DOMAIN = re.compile(r"(?=.{1,253}\Z)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}")
_LOCAL = (".local", ".localhost", ".internal", ".lan", ".home", ".arpa", ".onion", ".localdomain")


def _sensitive(value: str) -> bool:
    for _ in range(3):
        value = unicodedata.normalize("NFKC", value)
        if _control(value):
            return True
        if _SENSITIVE.search(value):
            return True
        decoded = unquote(value, errors="strict")
        if decoded == value:
            return False
        value = decoded
    return True


def _control(value: str) -> bool:
    return any(unicodedata.category(c) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for c in value)


def check_query(value: str) -> None:
    """只接受已预览、已规范化的文本，传输时不再截断或改写。"""
    try:
        if (
            type(value) is str
            and 1 <= len(value) <= 256
            and value == value.strip()
            and not _control(value)
            and not _sensitive(value)
        ):
            return
    except UnicodeError:
        pass
    raise ToolError("请检查网页问题内容", code="VALIDATION_ERROR")


def _url(value: str) -> str:
    if (
        len(value) > 2048
        or not value.isascii()
        or "\\" in value
        or any(c.isspace() for c in value)
        or _control(value)
        or re.search(r"%(?![\da-fA-F]{2})", value)
    ):
        raise ValueError
    parts = urlsplit(value)
    host = parts.hostname or ""
    if (
        parts.scheme != "https"
        or not _DOMAIN.fullmatch(host)
        or host.endswith(_LOCAL)
        or parts.netloc.lower() not in {host, host + ":443"}
        or _sensitive(value)
        or _control(unquote(value, errors="strict"))
        or "\\" in unquote(value)
    ):
        raise ValueError
    canonical = urlunsplit(("https", host, parts.path or "/", parts.query, ""))
    if len(canonical) > 2048:
        raise ValueError
    return canonical


def _plain(text: str, limit: int) -> str:
    if any(unicodedata.category(c) == "Cs" for c in text):
        raise ValueError
    value = " ".join("".join(" " if _control(c) else c for c in text).split())
    if not value or _sensitive(value):
        raise ValueError
    result = value[:limit].rstrip()
    if _sensitive(result):
        raise ValueError
    return result


@dataclass(frozen=True, slots=True, repr=False)
class Candidate:
    title: str
    url: str
    excerpt: str

    @classmethod
    def parse(cls, title: object, url: object, content: object) -> "Candidate | None":
        if type(title) is not str or type(url) is not str or type(content) is not str:
            return None
        try:
            return cls(_plain(title, 160), _url(url), _plain(content, 240))
        except ValueError:
            return None
