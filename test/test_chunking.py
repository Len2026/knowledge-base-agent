"""5B.3。分词器用可复算的协议替身，路径测试额外使用本地微型 fast tokenizer。"""

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path, PureWindowsPath

import pytest
from pydantic import ValidationError

from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.documents.models import ContentFormat, DocumentType, ParserType
from knowledge_base_agent.retrieval.chunking import DocumentChunker, restore_text
from knowledge_base_agent.retrieval.config import EMBEDDER, RERANKER, ModelSpec, RetrievalSettings
from knowledge_base_agent.retrieval.models import (
    Chunk,
    ChunkMetadata,
    ChunkSettings,
    SourceDocument,
    SourceEntry,
)
from knowledge_base_agent.retrieval.token_budget import VERSION, LocalTokenizer, TokenBudget

_DOC = "11111111-2222-4444-8abc-0123456789ab"


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _doc(
    text: str,
    kind: DocumentType = DocumentType.MD,
    *,
    doc: str = _DOC,
    user: str = "user",
    attempt: int = 1,
) -> SourceDocument:
    entry = SourceEntry(
        user_key=_sha(user),
        document_id=doc,
        attempt_count=attempt,
        attempt_id="33333333-1111-4444-9999-000000000000",
        file_sha256=_sha("original"),
        content_sha256=_sha(text),
        manifest_path=f"documents/{doc}/attempts/{attempt}/manifest.json",
        manifest_sha256=_sha("manifest"),
    )
    return SourceDocument(
        entry=entry,
        file_name=f"知识 库.{kind.value}",
        file_type=kind,
        parser={
            DocumentType.MD: ParserType.MARKDOWN,
            DocumentType.TXT: ParserType.TEXT,
            DocumentType.PDF: ParserType.MINERU,
        }[kind],
        content_format=ContentFormat.PLAIN_TEXT
        if kind == DocumentType.TXT
        else ContentFormat.MARKDOWN,
        page_count=2 if kind == DocumentType.PDF else None,
        text=text,
        validation_ms=0.0,
    )


@dataclass(frozen=True)
class _Tokens:
    """默认每字符一个 token。可模拟重复 offset、不同词表、特殊符号开销。"""

    scale: int = 1
    extra: int = 0
    tag: str = "v1"

    @property
    def fingerprint(self) -> str:
        return _sha(f"{self.scale}-{self.extra}-{self.tag}")

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [(i, i + 1) for i in range(len(text)) for _ in range(self.scale)]

    def count(self, text: str, *, special: bool = False, pair: str | None = None) -> int:
        n = (len(text) + len(pair or "")) * self.scale
        if not special:
            return n
        return n + (2 if pair is None else self.pair_overhead() + self.extra)

    def pair_overhead(self) -> int:
        return 4


def _chunker(
    *, cfg: ChunkSettings = ChunkSettings(), embed: _Tokens = _Tokens(), rerank: _Tokens = _Tokens()
) -> DocumentChunker:
    return DocumentChunker(TokenBudget(embed, rerank, cfg))


def _checked(doc: SourceDocument, worker: DocumentChunker | None = None) -> tuple[Chunk, ...]:
    engine = worker or _chunker()
    parts = engine.split(doc)
    assert parts
    prev = 0
    budget = engine.budget
    cfg = budget.settings
    for i, part in enumerate(parts):
        m = part.metadata
        a, b = m.start_char, m.end_char
        assert engine.restore(doc, ChunkMetadata.model_validate_json(m.model_dump_json())) == part
        assert m.chunk_no == i and 0 <= a < b <= len(doc.text)
        assert b > prev and not doc.text[prev:a].strip()
        assert not i or a > parts[i - 1].metadata.start_char
        if a < prev:
            assert m.headings == parts[i - 1].metadata.headings
            assert budget.width(doc.text[a:prev]) <= cfg.overlap
        assert part.text.strip() and part.text == doc.text[a:b] == restore_text(doc, m)
        assert m.chunk_sha256 == _sha(part.text) and part.passage.endswith(part.text)
        assert m.start_line == doc.text[:a].count("\n") + 1
        assert m.end_line == doc.text[: b - 1].count("\n") + 1
        assert m.body_tokens == budget.embed.count(part.text) <= cfg.maximum
        assert m.rerank_body_tokens == budget.rerank.count(part.text) <= cfg.maximum
        assert m.passage_tokens == budget.embed.count(part.passage) <= cfg.passage
        assert m.rerank_tokens == budget.rerank.count(part.passage) <= cfg.passage
        assert m.input_tokens == budget.embed.count(part.passage, special=True) <= cfg.model_input
        assert budget.width(part.passage[: -len(part.text)]) <= cfg.heading
        assert budget.check_pair("问", part.passage) <= cfg.model_input
        prev = b
    assert not doc.text[prev:].strip()
    return parts


def _labels(doc: SourceDocument, chunk: Chunk) -> list[str]:
    return [doc.text[h.start_char : h.end_char] for h in chunk.metadata.headings]


class TestA:
    def test_markdown_sections(self) -> None:
        d = _doc("引言\n# 标题 A\n正文一\n\n正文二\n# 标题 B\nB")
        a, b, c = _checked(d)
        assert [p.text for p in (a, b, c)] == ["引言", "# 标题 A\n正文一\n\n正文二", "# 标题 B\nB"]
        assert _labels(d, b) == ["# 标题 A"]
        assert b.passage == b.text

    def test_plain_text_is_literal(self) -> None:
        raw = "# 我是文本\n\n## 不是小节\n- a\n```\n# literal"
        (part,) = _checked(_doc(raw, DocumentType.TXT))
        assert not part.metadata.headings and part.passage == raw

    def test_pdf_uses_markdown(self) -> None:
        d = _doc("# 第一章\n介绍\n## 摘要\n资料", DocumentType.PDF)
        a, b = _checked(d)
        assert _labels(d, b) == ["# 第一章", "## 摘要"]
        assert b.passage == "# 第一章\n" + b.text
        assert a.metadata.end_line == 2 and "page" not in b.metadata.model_dump()

    def test_heading_stack_and_skipped_levels(self) -> None:
        d = _doc("# a\n## b\n### c\n#### d\n##### e\n###### f\n### g\n## h\n###### i\n# z")
        parts = _checked(d)
        assert len(parts) == 10
        assert [h.level for h in parts[5].metadata.headings] == [1, 2, 3, 4, 5, 6]
        assert _labels(d, parts[6]) == ["# a", "## b", "### g"]
        assert _labels(d, parts[8]) == ["# a", "## h", "###### i"]
        assert _labels(d, parts[-1]) == ["# z"]

    def test_atx_and_consecutive_headings(self) -> None:
        d = _doc("####### literal\n#literal\n    # indented\n   # valid\n##\n# last")
        parts = _checked(d)
        assert len(parts) == 4 and not parts[0].metadata.headings
        assert _labels(d, parts[2]) == ["   # valid", "##"]
        assert parts[-1].text == "# last"

    def test_short_tail_and_short_document(self) -> None:
        assert _checked(_doc("短"))[0].text == "短"
        (p,) = _checked(_doc("a" * 315 + "\n\n" + "b" * 60))
        assert p.metadata.body_tokens == 377
        assert len(_checked(_doc("a" * 315 + "\n\n" + "b" * 70))) == 2
        assert len(_checked(_doc("a" * 270 + "\n\n" + "b" * 90))) == 2


class TestB:
    def test_list_items_and_nested_rows(self) -> None:
        rows = [f"{i}. item {i}\n  - child {i}\n    详情" for i in range(70)]
        parts = _checked(_doc("\n".join(rows)))
        assert len(parts) > 3
        assert "\n".join(p.text for p in parts) == "\n".join(rows)

    def test_fenced_hashes_and_longer_closer(self) -> None:
        d = _doc("# outside\n````py\n# comment\n```\n## also code\n`````\n## section\nok")
        p, q = _checked(d)
        assert "## also code" in p.text
        assert _labels(d, q) == ["# outside", "## section"]

    def test_tilde_and_unclosed_fence(self) -> None:
        d = _doc("# top\n~~~md\n## example\n```\n~~~\n## child\n```\n# never closes\n")
        p, q = _checked(d)
        assert "## example" in p.text and "# never" in q.text
        assert _labels(d, q) == ["# top", "## child"]

    def test_code_prefers_whole_lines(self) -> None:
        code = "```python\n" + "\n".join(f"print({i})  # keep me" for i in range(70)) + "\n```"
        parts = _checked(_doc(code))
        assert len(parts) > 3 and "\n".join(p.text for p in parts) == code
        assert all(not p.metadata.headings for p in parts)

    def test_table_rows_and_overlong_cell(self) -> None:
        table = "|a|b|\n|:---|---:|\n" + "\n".join(f"|{i}|{'值' * 35}|" for i in range(40))
        parts = _checked(_doc(table))
        assert len(parts) > 3 and "\n".join(p.text for p in parts) == table
        big = _checked(_doc(table + "\n|x|" + "值" * 1150 + "|\n# Next"))
        assert big[-1].text == "# Next"
        assert any(p.metadata.start_char < q.metadata.end_char for q, p in zip(big, big[1:]))

    def test_nested_blocks_and_links(self) -> None:
        d = _doc(
            "# parent\n## child\n- note\n  ```md\n  # fake\n  ```\n"
            "- ~~~python\n  # not a heading\n  ~~~\n"
            "![未下载](images/图.png) [link](https://example.invalid)\n### end\nok"
        )
        a, b, c = _checked(d)
        assert "图.png" in b.text and "https://example.invalid" in b.text
        assert _labels(d, c) == ["# parent", "## child", "### end"]
        assert a.text == "# parent"


def _mini(folder: Path, spec: ModelSpec) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    folder.mkdir(parents=True)
    t = Tokenizer(
        models.WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "word": 3}, unk_token="[UNK]")
    )
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    t.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] [SEP] $B [SEP]",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    t.enable_truncation(max_length=8)
    t.enable_padding(length=8)
    (folder / "tokenizer.json").write_bytes(t.to_str().encode())
    (folder / "tokenizer_config.json").write_bytes(b'{"model_max_length":8192}')
    config = {
        "architectures": [spec.architecture],
        "model_type": "xlm-roberta",
        "hidden_size": 1024,
        "max_position_embeddings": 8194,
        "num_hidden_layers": 24,
        "vocab_size": 250002,
    }
    (folder / "config.json").write_bytes(json.dumps(config).encode())


class TestC:
    def test_long_no_punctuation_and_overlap(self) -> None:
        parts = _checked(_doc("汉" * 12000))
        assert parts[0].metadata.body_tokens == 320
        assert len(parts) > 40
        assert all(
            a.metadata.end_char - b.metadata.start_char == 48 for a, b in zip(parts, parts[1:])
        )
        separate = _checked(_doc("汉" * 1200), _chunker(cfg=ChunkSettings(overlap=0)))
        assert "".join(p.text for p in separate) == "汉" * 1200

    def test_sentence_and_newline_boundaries(self) -> None:
        for mark in ("。", "！", "？", "! ", ". "):
            first = "句" * 245 + mark
            parts = _checked(_doc(first + "后" * 250))
            assert parts[0].text.rstrip() == first.rstrip()
        parts = _checked(_doc("a" * 200 + "\n" + "b" * 210))
        assert [len(p.text) for p in parts] == [200, 210]

    def test_hard_limit_and_independent_tokenizers(self) -> None:
        assert len(_checked(_doc("a" * 384))) == 1
        assert len(_checked(_doc("a" * 385))) == 2
        parts = _checked(_doc("x" * 701), _chunker(rerank=_Tokens(scale=3)))
        assert len(parts) >= 6 and all(len(p.text) <= 128 for p in parts)
        pieces = _checked(_doc("📚" * 620), _chunker(embed=_Tokens(scale=3)))
        assert pieces[0].metadata.body_tokens <= 320 + 2

    def test_long_heading_prefix_and_priority(self) -> None:
        doc = _doc("# root\n## " + "很长" * 410 + "\n" + "a" * 330 + "\n\n" + "b" * 310)
        parts = _checked(doc)
        assert "很长" * 10 in parts[1].text
        assert parts[-1].passage.startswith("## ")
        assert "root" not in parts[-1].passage and len(parts[-1].text) == 310
        assert _labels(doc, parts[-1])[-1] == "## " + "很长" * 410
        no_prefix = _checked(doc, _chunker(cfg=ChunkSettings(heading=0)))
        assert all(p.passage == p.text for p in no_prefix)

    def test_query_pair_and_special_tokens(self) -> None:
        budget = _chunker().budget
        assert budget.check_pair(" 问 ", "a" * 416) == 421
        assert budget.check_query("q" * 80) == "q" * 80
        for q in ("q" * 81, "", " ", "a\x00b"):
            with pytest.raises(RetrievalError):
                budget.check_query(q)
        with pytest.raises(RetrievalError):
            _chunker(rerank=_Tokens(scale=2)).budget.check_query("q" * 41)
        with pytest.raises(RetrievalError) as exc:
            _chunker(rerank=_Tokens(extra=13)).budget.check_pair("q" * 80, "p" * 416)
        assert exc.value.code == "PAIR_TOO_LONG"
        with pytest.raises(RetrievalError):
            budget.check_pair("q", "p" * 417)
        cfg = ChunkSettings(model_input=430)
        part = _checked(_doc("x" * 380), _chunker(cfg=cfg))[0]
        assert part.metadata.rerank_tokens <= 346

    def test_impossible_limits_and_malformed_offsets(self) -> None:
        for opts in (
            {"target": 1},
            {"maximum": 385},
            {"overlap": 49},
            {"heading": 33},
            {"query": 81},
            {"passage": 417},
            {"model_input": 513},
        ):
            with pytest.raises(ValidationError):
                ChunkSettings.model_validate(opts)

        class Broken(_Tokens):
            def offsets(self, text: str) -> list[tuple[int, int]]:
                return [(0, len(text) + 1)] * 400

        with pytest.raises(RetrievalError, match="前进"):
            _chunker(embed=Broken()).split(_doc("a" * 450))
        with pytest.raises(RetrievalError, match="前进"):
            _chunker(rerank=_Tokens(scale=500)).split(_doc("a"))

    def test_local_fast_files_and_windows_paths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = tmp_path / "中文 路径"
        first = base / "bge-m3"
        second = base / "bge-reranker-v2-m3"
        _mini(first, EMBEDDER)
        _mini(second, RERANKER)
        cfg = RetrievalSettings(bge_m3=first.relative_to(tmp_path), bge_reranker=second)
        monkeypatch.chdir(first)
        budget = TokenBudget.from_local(cfg, project_root=tmp_path)
        assert budget.embed.count("word " * 550) == 550
        assert budget.embed.offsets("中 📚 word") == [(0, 1), (2, 3), (4, 8)]
        assert budget.check_pair("word", "word word") == 7
        parts = _checked(_doc("word " * 510), DocumentChunker(budget))
        assert len(parts) == 2
        path = PureWindowsPath("E:/AI/本地 模型") / "bge-m3"
        assert path.drive == "E:" and path.as_posix() == "E:/AI/本地 模型/bge-m3"
        for bad in (Path("E:relative"), Path("bad:ads"), Path("bad\npath")):
            with pytest.raises(RetrievalError) as exc:
                LocalTokenizer.load(bad, EMBEDDER, tmp_path)
            assert exc.value.code == "MODEL_PATH_INVALID"
        with pytest.raises(RetrievalError) as other:
            LocalTokenizer.load(first, RERANKER, tmp_path)
        assert other.value.code == "MODEL_ID_MISMATCH"
        (second / "tokenizer_config.json").write_bytes(b'{"revision":"new"}')
        assert TokenBudget.from_local(cfg, project_root=tmp_path).fingerprint != budget.fingerprint
        (first / "tokenizer.json").write_bytes(b"invalid-private-data")
        with pytest.raises(RetrievalError) as exc:
            TokenBudget.from_local(cfg, project_root=tmp_path)
        assert exc.value.code == "TOKENIZER_INVALID" and "private" not in str(exc.value)


class TestD:
    def test_canonical_id_and_determinism(self) -> None:
        doc = _doc("# 题\n正文\n\n" + "abc " * 500)
        parts = _checked(doc)
        assert parts == _chunker().split(doc)
        m = parts[0].metadata
        inputs = [
            doc.entry.user_key,
            _DOC,
            1,
            doc.entry.content_sha256,
            VERSION,
            m.settings_fingerprint,
            m.start_char,
            m.end_char,
        ]
        assert m.chunk_id == _sha(json.dumps(inputs, ensure_ascii=False, separators=(",", ":")))
        encoded = m.model_dump_json()
        assert "正文" not in encoded and "知识 库" not in encoded
        assert ChunkMetadata.model_validate_json(encoded) == m

    def test_identity_changes_and_no_cross_document_state(self) -> None:
        engine = _chunker()
        raw = "# 题\n段落"
        ids = {
            engine.split(doc)[0].metadata.chunk_id
            for doc in (
                _doc(raw),
                _doc(raw, attempt=2),
                _doc(raw, user="other"),
                _doc(raw + "新"),
                _doc(raw, doc="12345678-1234-4444-8888-aabbccddeeff"),
            )
        }
        ids.add(_chunker(cfg=ChunkSettings(target=319)).split(_doc(raw))[0].metadata.chunk_id)
        ids.add(_chunker(embed=_Tokens(tag="b")).split(_doc(raw))[0].metadata.chunk_id)
        ids.add(_chunker(rerank=_Tokens(tag="c")).split(_doc(raw))[0].metadata.chunk_id)
        assert len(ids) == 8
        (p,) = _checked(_doc("无标题"), engine)
        assert not p.metadata.headings and p.metadata.chunk_no == p.metadata.start_char == 0

    def test_unicode_offsets_and_repeated_text(self) -> None:
        raw = "\n\n# 标题 📚\n" + "e\u0301中文👨‍👩‍👧 " * 75
        doc = _doc(raw)
        parts = _checked(doc)
        assert parts[0].metadata.start_char == 2 and parts[0].metadata.start_line == 3
        assert parts[-1].metadata.end_line == 4
        repeated = _checked(_doc(("p" * 300 + "\n\n") * 4))
        assert len({p.metadata.chunk_id for p in repeated}) == 4
        assert len({p.metadata.chunk_sha256 for p in repeated}) == 1
        assert [p.metadata.start_char for p in repeated] == [0, 302, 604, 906]

    def test_corruption_and_line_numbers(self) -> None:
        doc = _doc("首行\n\n# 开始\n正文\n\n# 结束\n尾行\n")
        a, b, c = _checked(doc)
        assert [(p.metadata.start_line, p.metadata.end_line) for p in (a, b, c)] == [
            (1, 1),
            (3, 4),
            (6, 7),
        ]
        for changes in (
            {"chunk_sha256": "0" * 64},
            {"start_line": 1},
            {"end_char": 999},
            {"chunk_id": "0" * 64},
            {"attempt_count": 2},
        ):
            with pytest.raises(RetrievalError) as error:
                restore_text(doc, b.metadata.model_copy(update=changes))
            assert error.value.code == "CHUNK_MISMATCH"
        with pytest.raises(RetrievalError, match="前缀"):
            _chunker().restore(doc, b.metadata.model_copy(update={"passage_sha256": "f" * 64}))
        with pytest.raises(RetrievalError, match="分词器"):
            _chunker(embed=_Tokens(tag="changed")).restore(doc, b.metadata)
        for bad in (_doc(" \n"), _doc("x\r\n"), _doc("\ufeffx"), replace(doc, text="changed")):
            with pytest.raises(RetrievalError) as error:
                _chunker().split(bad)
            assert error.value.code == "CHUNK_SOURCE_INVALID"

    def test_coverage_mixed_and_boundaries(self) -> None:
        raw = (
            "\n\n# 标题\n"
            + "长" * 948
            + "\n\n- a\n- b\n\n"
            + "~~~\n"
            + "# x\n" * 220
            + "~~~\n\n## 次级\n\n尾"
            + " " * 4600
            + "字\n"
        ) * 3
        parts = _checked(_doc(raw))
        covered: set[int] = set()
        for p in parts:
            m = p.metadata
            covered.update(range(m.start_char, m.end_char))
            assert "\n# 标题" not in p.text
        assert all(i in covered or c.isspace() for i, c in enumerate(raw))
