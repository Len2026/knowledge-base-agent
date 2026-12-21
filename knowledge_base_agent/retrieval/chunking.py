"""结构化切片 V1。始终在规范正文上移动字符游标，不通过 decode 或反查定位。"""

import hashlib
import re
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass

from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.documents.models import ContentFormat
from knowledge_base_agent.retrieval.models import Chunk, ChunkMetadata, HeadingSpan, SourceDocument
from knowledge_base_agent.retrieval.token_budget import VERSION, TokenBudget, digest

_ATX = re.compile(r" {0,3}(#{1,6})(?=[ \t]|$)")
_FENCE = re.compile(r"[ \t]*(?:(?:[-+*]|\d{1,9}[.)])[ \t]+)?(`{3,}|~{3,})(.*)")
_ITEM = re.compile(r"[ \t]*(?:[-+*]|\d{1,9}[.)])[ \t]+")
_SENTENCE = re.compile(r"""[。！？!?；;]+[”’」』）"']*|[.]+(?=\s|$)""")
_RULE = re.compile(r":?-{3,}:?")
_TITLES = tuple[HeadingSpan, ...]


@dataclass(frozen=True, slots=True)
class _Block:
    start: int
    end: int
    kind: str
    titles: _TITLES


def _table_rule(line: str) -> bool:
    cells = line.strip().strip("|").split("|")
    return "|" in line and all(_RULE.fullmatch(cell.strip()) for cell in cells)


def _blocks(text: str, starts: list[int], markdown: bool) -> Iterator[_Block]:
    """按 LF 行扫描。优先消费完整围栏，再处理标题、表格、列表及段落。"""

    def line(i: int) -> str:
        end = starts[i + 1] - 1 if i + 1 < len(starts) else len(text)
        return text[starts[i] : end]

    def table(i: int, value: str) -> bool:
        return "|" in value and i + 1 < len(starts) and _table_rule(line(i + 1))

    titles: _TITLES = ()
    i = 0
    while i < len(starts):
        value = line(i)
        if not value.strip():
            i += 1
            continue
        start = starts[i]
        fence = _FENCE.fullmatch(value) if markdown else None
        title = _ATX.match(value) if markdown else None
        if fence and not (fence[1][0] == "`" and "`" in fence[2]):
            kind = "code"
            marker = fence[1]
            i += 1
            while i < len(starts):
                candidate = line(i).strip(" \t")
                i += 1
                if len(candidate) >= len(marker) and not candidate.strip(marker[0]):
                    break
        elif title:
            kind = "heading"
            level = len(title[1])
            heading = HeadingSpan(level=level, start_char=start, end_char=start + len(value))
            titles = tuple(h for h in titles if h.level < level) + (heading,)
            i += 1
        elif markdown and table(i, value):
            kind = "table"
            i += 2
            while i < len(starts) and "|" in (row := line(i)):
                if _ATX.match(row) or _FENCE.fullmatch(row):
                    break
                i += 1
        else:
            kind = "list" if markdown and _ITEM.match(value) else "paragraph"
            i += 1
            while i < len(starts):
                row = line(i)
                if not row.strip():
                    break
                if markdown:
                    if _ATX.match(row) or _FENCE.fullmatch(row) or table(i, row):
                        break
                    if kind == "list" and not (_ITEM.match(row) or row.startswith((" ", "\t"))):
                        break
                    if kind != "list" and _ITEM.match(row):
                        break
                i += 1
        end = starts[i] - 1 if i < len(starts) else len(text)
        yield _Block(start, end, kind, titles)


def _fail() -> RetrievalError:
    return RetrievalError("切片无法安全前进或覆盖原文", code="CHUNK_BOUNDARY_ERROR")


def _fit_prefix(piece: str, budget: TokenBudget) -> int:
    """优先取 fast tokenizer 的目标偏移。归一化可能产生重叠或重复 offset。"""
    cfg = budget.settings
    offsets = budget.embed.offsets(piece)
    if any(not 0 <= a <= b <= len(piece) for a, b in offsets):
        raise _fail()
    cut = offsets[cfg.target - 1][1] if len(offsets) >= cfg.target else len(piece)
    if cut and budget.fits_body(piece[:cut]):
        return cut
    # 分词数未必单调。只接受实际重算通过的边界，必要时退回字符级。
    lo, hi = 0, cut or len(piece)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if budget.fits_body(piece[:mid]):
            lo = mid
        else:
            hi = mid - 1
    if not lo:
        raise _fail()
    return lo


def _cut(piece: str, kind: str, budget: TokenBudget) -> tuple[int, bool]:
    """返回局部结束位置和是否允许窗口重叠。结构块只在单行也过长时硬切。"""
    end = _fit_prefix(piece, budget)
    if kind == "paragraph":
        matches = [m for m in _SENTENCE.finditer(piece, 0, end + 1) if m.end() <= end]
        if matches:
            sentence = matches[-1].end()
            if budget.embed.count(piece[:sentence]) >= budget.settings.minimum and budget.fits_body(
                piece[:sentence]
            ):
                return sentence, False
    row_end = piece.rfind("\n", 0, end + 1)
    if row_end > 0 and budget.fits_body(piece[:row_end]):
        return row_end, False
    if kind in {"code", "table", "list"}:
        next_end = piece.find("\n", end)
        if next_end > 0 and budget.fits_body(piece[:next_end]):
            return next_end, False
    return end, True


def _next_start(piece: str, budget: TokenBudget) -> int:
    """只重叠已切出的同一长块。按两套分词器重验后缀。"""
    maximum = budget.settings.overlap
    if maximum:
        for start, _ in budget.embed.offsets(piece)[-maximum:]:
            if 0 < start < len(piece) and budget.width(piece[start:]) <= maximum:
                return start
    return len(piece)


def _windows(text: str, block: _Block, budget: TokenBudget) -> Iterator[_Block]:
    start = previous = block.start
    while start < block.end:
        # 长单行按有界前瞻处理，避免每个窗口都编码全部剩余正文。
        stop = min(start + 4096, block.end)
        while stop < block.end and budget.fits_body(text[start:stop]):
            stop = min(block.end, start + 2 * (stop - start))
        piece = text[start:stop]
        if stop == block.end and budget.fits_body(piece):
            end, hard = stop, False
        else:
            size, hard = _cut(piece, block.kind, budget)
            end = start + size
        if end <= previous:
            if start < previous:
                start = previous
                continue
            raise _fail()
        body = text[start:end]
        if body.strip() and text[previous:end].strip():
            yield _Block(start, end, block.kind, block.titles)
        previous = end
        if end == block.end:
            break
        if hard and body.strip():
            start += _next_start(body, budget)
        else:
            start = end + int(text[end] == "\n")


def _pack(text: str, blocks: Iterator[_Block], budget: TokenBudget) -> Iterator[_Block]:
    """按标题分节。保留短尾和连续标题，长块独立处理。"""
    pending: _Block | None = None
    cfg = budget.settings
    for block in blocks:
        body = text[block.start : block.end]
        if pending and pending.titles == block.titles:
            joined = text[pending.start : block.end]
            if (
                len(joined) <= 8192
                and budget.fits_body(joined)
                and (
                    budget.embed.count(joined) <= cfg.target
                    or budget.embed.count(body) < cfg.minimum
                    or budget.embed.count(text[pending.start : pending.end]) < cfg.minimum
                )
            ):
                pending = _Block(pending.start, block.end, "group", block.titles)
                continue
        if pending:
            yield pending
            pending = None
        if len(body) <= 4096 and budget.fits_body(body):
            pending = block
        else:
            yield from _windows(text, block, budget)
    if pending:
        yield pending


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _identity(doc: SourceDocument, fingerprint: str, start: int, end: int) -> str:
    e = doc.entry
    return digest(
        [
            e.user_key,
            e.document_id,
            e.attempt_count,
            e.content_sha256,
            VERSION,
            fingerprint,
            start,
            end,
        ]
    )


def restore_text(document: SourceDocument, meta: ChunkMetadata) -> str:
    """从 5B.2 刚回查的文档提取证据。外层负责核对活动构建与源清单。"""
    e = document.entry
    a, b = meta.start_char, meta.end_char
    text = document.text[a:b]
    if (
        not 0 <= a < b <= len(document.text)
        or meta.document_id != e.document_id
        or meta.attempt_count != e.attempt_count
        or meta.content_sha256 != e.content_sha256
        or meta.chunk_id != _identity(document, meta.settings_fingerprint, a, b)
        or meta.chunk_sha256 != _sha(text)
        or meta.start_line != 1 + document.text.count("\n", 0, a)
        or meta.end_line != meta.start_line + text.count("\n", 0, len(text) - 1)
    ):
        raise RetrievalError("片段与原文不匹配", code="CHUNK_MISMATCH")
    return text


class DocumentChunker:
    """单文档无状态切片。每次调用重新建立行索引和标题栈。"""

    def __init__(self, budget: TokenBudget) -> None:
        self.budget = budget
        self.fingerprint = budget.fingerprint

    def restore(self, document: SourceDocument, meta: ChunkMetadata) -> Chunk:
        """对已核验构建中的元数据重建同一模型输入，避免为单个候选重切全文。"""
        body = restore_text(document, meta)
        for h in meta.headings:
            a, b = h.start_char, h.end_char
            match = _ATX.match(document.text, a, b)
            if (
                document.content_format != ContentFormat.MARKDOWN
                or b > len(document.text)
                or (a and document.text[a - 1] != "\n")
                or (b < len(document.text) and document.text[b] != "\n")
                or "\n" in document.text[a:b]
                or match is None
                or len(match[1]) != h.level
            ):
                raise RetrievalError("标题区间不合法", code="CHUNK_MISMATCH")
        if self.fingerprint != meta.settings_fingerprint:
            raise RetrievalError("切片参数或分词器已变化", code="CHUNK_MISMATCH")
        context = tuple(h for h in meta.headings if h.end_char <= meta.start_char)
        passage = self.budget.passage(document.text, context, body)
        if _sha(passage) != meta.passage_sha256:
            raise RetrievalError("片段前缀不一致", code="CHUNK_MISMATCH")
        return Chunk(meta, body, passage)

    def split(self, document: SourceDocument) -> tuple[Chunk, ...]:
        text = document.text
        if (
            not text.strip()
            or text.startswith("\ufeff")
            or "\r" in text
            or _sha(text) != document.entry.content_sha256
        ):
            raise RetrievalError("正文不符合已验证快照", code="CHUNK_SOURCE_INVALID")
        starts = [0] + [m.end() for m in re.finditer("\n", text)]
        blocks = _blocks(text, starts, document.content_format == ContentFormat.MARKDOWN)
        chunks: list[Chunk] = []
        previous = 0
        for part in _pack(text, blocks, self.budget):
            a, b = part.start, part.end
            if (
                not 0 <= a < b <= len(text)
                or b <= previous
                or text[previous:a].strip()
                or (chunks and a <= chunks[-1].metadata.start_char)
            ):
                raise _fail()
            if a < previous and (
                part.titles != chunks[-1].metadata.headings
                or self.budget.width(text[a:previous]) > self.budget.settings.overlap
            ):
                raise _fail()
            body = text[a:b]
            # 本片自带的标题不重复添加到前缀。
            context = tuple(h for h in part.titles if h.end_char <= a)
            passage = self.budget.passage(text, context, body)
            meta = ChunkMetadata(
                chunk_id=_identity(document, self.fingerprint, a, b),
                chunk_no=len(chunks),
                document_id=document.entry.document_id,
                attempt_count=document.entry.attempt_count,
                content_sha256=document.entry.content_sha256,
                chunk_sha256=_sha(body),
                passage_sha256=_sha(passage),
                settings_fingerprint=self.fingerprint,
                start_char=a,
                end_char=b,
                start_line=bisect_right(starts, a),
                end_line=bisect_right(starts, b - 1),
                headings=part.titles,
                body_tokens=self.budget.embed.count(body),
                rerank_body_tokens=self.budget.rerank.count(body),
                passage_tokens=self.budget.embed.count(passage),
                rerank_tokens=self.budget.rerank.count(passage),
                input_tokens=self.budget.embed.count(passage, special=True),
            )
            chunks.append(Chunk(meta, body, passage))
            previous = b
        if not chunks or text[previous:].strip():
            raise _fail()
        return tuple(chunks)
