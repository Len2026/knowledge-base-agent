"""7.1a 回归。真实 Rust 分词与 CPU 张量，合成词表、网络和文档。"""

from typing import Any
from unittest.mock import Mock

import pytest
import test_business_index as business
from test_business_index import lab as lab
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers, processors

from knowledge_base_agent.integrations.bge import runtime as rt
from knowledge_base_agent.retrieval.token_budget import LocalTokenizer


def _backend(*, wrapper: bool = False) -> Tokenizer:
    # 复现 XLM-R 包装器的 WhitespaceSplit 与本地 Metaspace 的差异。
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "▁a": 4, "▁b": 5, "▁": 6}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.normalizer = normalizers.Replace(Regex(r"\s+"), " ")
    meta = pre_tokenizers.Metaspace()
    tok.pre_tokenizer = (
        pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), meta]) if wrapper else meta
    )
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> </s> $B </s>",
        special_tokens=[("<s>", 0), ("</s>", 2)],
    )
    tok.add_special_tokens(["<pad>"])
    return tok


def _engine() -> rt._Engine:
    return rt._Engine(Mock(), LocalTokenizer(_backend(), "a" * 64), 1)


def test_trailing_whitespace_reproduces_old_mismatch_and_keeps_budget_ids() -> None:
    import torch

    engine = _engine()
    tok = engine.tokenizer
    old = _backend(wrapper=True)
    texts = ["a\nb\n", "a b ", "a b\t", "a b\r\n", "a b"]
    lengths = [tok.count(t, special=True) for t in texts]
    assert lengths == [5, 5, 5, 5, 4]
    assert [len(old.encode(t)) for t in texts] == [4] * 5
    engine.model.return_value = {"dense_vecs": torch.ones((5, 1024))}
    rt._forward(engine, "cpu", texts, None, lengths)
    batch = engine.model.call_args.args[0]
    assert batch["input_ids"].tolist() == [[0, 4, 5, 6, 2]] * 4 + [[0, 4, 5, 2, 1]]
    assert batch["attention_mask"].sum(1).tolist() == lengths
    assert batch["input_ids"].dtype == batch["attention_mask"].dtype == torch.long


def test_query_passage_pair_uses_pair_template_and_preserves_order() -> None:
    engine = _engine()
    texts = ["b", "b\n"]
    lengths = [engine.tokenizer.count("a", pair=t, special=True) for t in texts]
    result = rt._inputs(engine, texts, "a", lengths)
    assert result["input_ids"].tolist() == [[0, 4, 2, 2, 5, 2, 1], [0, 4, 2, 2, 5, 6, 2]]
    assert result["attention_mask"].tolist() == [[1] * 6 + [0], [1] * 7]


def test_literal_pad_is_valid_content_and_right_padding_is_masked() -> None:
    engine = _engine()
    result = rt._inputs(engine, ["<pad>", "a b"], None, [3, 4])
    assert result["input_ids"][0].tolist() == [0, 1, 2, 1]
    assert result["attention_mask"][0].tolist() == [1, 1, 1, 0]


def test_no_length_tolerance_or_truncation() -> None:
    engine = _engine()
    assert rt._inputs(engine, [" ".join(["a"] * 510)], None, [512])["input_ids"].shape == (1, 512)
    for text, lengths, stage in (
        ("a\n", [3], "length"),
        ("a", [4], "length"),
        ("a", [], "length"),
        (" ".join(["a"] * 511), [513], "width"),
    ):
        with pytest.raises(rt.TokenMismatch) as error:
            rt._forward(engine, "cpu", [text], None, lengths)
        assert error.value.stage == stage and error.value.code == "MODEL_TOKEN_MISMATCH"
    engine.model.assert_not_called()


def test_vocabulary_must_match_ids_and_pad() -> None:
    tok = _engine().tokenizer
    vocab = _backend(wrapper=True).get_vocab()
    assert tok.matches_vocabulary(vocab, 1)
    assert not tok.matches_vocabulary(vocab, 2)
    vocab["▁a"], vocab["▁b"] = vocab["▁b"], vocab["▁a"]
    assert not tok.matches_vocabulary(vocab, 1)


def test_two_mismatch_stages_preserve_failed_attempts_and_retry_new_id(
    lab: business._Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = business._build(lab.token())
    lab.runtime.load.side_effect = rt.TokenMismatch("fingerprint")
    first = lab.run(args, 1)
    assert first["error_code"] == "MODEL_TOKEN_MISMATCH"
    assert first["token_mismatch_stage"] == "fingerprint"
    assert len(lab.remote.rows) == 1
    lab.runtime.load.side_effect = None

    def fail(*args: Any) -> None:
        raise rt.TokenMismatch("length")

    with monkeypatch.context() as patch:
        patch.setattr(lab.encoder, "embed_documents", fail)
        second = lab.run(args, 1)
    assert second["token_mismatch_stage"] == "length"
    assert second["collection"] in lab.remote.rows and not lab.remote.batches
    assert lab.catalog.active() is None
    success = lab.run(args)
    assert success["outcome"] == "READY" and not success["reused"]
    status = lab.run(["--status"])
    assert status["outcome"] == "NO_ACTIVE" and not status["locked"]
    assert len(status["versions"]) == 3
    assert {v["build_id"]: v["state"] for v in status["versions"]} == {
        first["build_id"]: "FAILED",
        second["build_id"]: "FAILED",
        success["build_id"]: "READY",
    }
    assert second["collection"] in lab.remote.rows and len(lab.remote.rows) == 3
