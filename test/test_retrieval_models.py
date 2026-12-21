"""5B.4 本地模型适配器。只用临时分词文件、伪权重和可控前向。"""

import hashlib
import json
import math
import os
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from knowledge_base_agent.config.settings import PROJECT_ROOT, Settings
from knowledge_base_agent.core.exceptions import RetrievalError
from knowledge_base_agent.integrations.bge import BGEEmbedder, BGEReranker, BGERuntime
from knowledge_base_agent.integrations.bge import runtime as rt
from knowledge_base_agent.retrieval.config import (
    EMBEDDER,
    RERANKER,
    ModelSpec,
    RetrievalSettings,
    inspect_model,
)
from scripts import check_retrieval_env as cli

_SECRET = "private-do-not-print"
_WEIGHT = b"only for offline tests"


def _files(path: Path, spec: ModelSpec) -> None:
    path.mkdir(parents=True)
    config = {
        "architectures": [spec.architecture],
        "model_type": "xlm-roberta",
        "hidden_size": 1024,
        "max_position_embeddings": 8194,
        "vocab_size": 250002,
        "num_hidden_layers": 24,
    }
    backend = Tokenizer(models.WordLevel({"unk": 0, "start": 1, "end": 2}, unk_token="unk"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(
        single="start $A end",
        pair="start $A end end $B end",
        special_tokens=[("start", 1), ("end", 2)],
    )
    (path / "config.json").write_bytes(json.dumps(config).encode())
    (path / "tokenizer.json").write_bytes(backend.to_str().encode())
    (path / "tokenizer_config.json").write_bytes(b'{"revision":"one"}')
    (path / spec.weight).write_bytes(_WEIGHT)


def _inspect(path: Path, spec: ModelSpec, root: Path) -> dict[str, object]:
    test_spec = replace(spec, sha256=hashlib.sha256(_WEIGHT).hexdigest())
    return inspect_model(path, test_spec, root)


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RetrievalSettings:
    a = tmp_path / "本地 模型" / "bge-m3"
    b = tmp_path / "本地 模型" / "bge-reranker-v2-m3"
    _files(a, EMBEDDER)
    _files(b, RERANKER)
    monkeypatch.setattr(rt, "inspect_model", _inspect)
    return RetrievalSettings(bge_m3=a, bge_reranker=b, device="cpu", embed_batch=2, rerank_batch=2)


@dataclass
class _Run:
    runtime: BGERuntime
    embed: BGEEmbedder
    rank: BGEReranker
    create: MagicMock
    forward: MagicMock


@pytest.fixture
def run(config: RetrievalSettings, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Run]:
    create = MagicMock(side_effect=lambda spec, folder, device: spec)
    forward = MagicMock()
    monkeypatch.setattr(rt, "_create", create)
    monkeypatch.setattr(rt, "_forward", forward)
    with BGERuntime(config) as runtime:
        yield _Run(runtime, BGEEmbedder(runtime), BGEReranker(runtime), create, forward)


def _row(index: int = 0, value: float = 2.0) -> list[float]:
    row = [0.0] * 1024
    row[index] = value
    return row


class TestA:
    def test_dense_float32_norm(self, run: _Run) -> None:
        run.forward.return_value = [[3.0, 4.0] + [0.0] * 1022, _row(7)]
        a, b = run.embed.embed_documents(["中文", "a b"])
        assert len(a) == len(b) == 1024 and a.itemsize == b.itemsize == 4
        assert a.typecode == "f" and list(a[:2]) == pytest.approx([0.6, 0.8])
        assert math.hypot(*a) == pytest.approx(1) and b[7] == 1
        run.forward.assert_called_once_with(EMBEDDER, "cpu", ["中文", "a b"], None, [3, 4])

    def test_batches_keep_order(self, run: _Run) -> None:
        run.forward.side_effect = [[_row(0), _row(1)], [_row(2), _row(3)], [_row(4)]]
        texts = list("一二三四五")
        rows = run.embed.embed_documents(texts)
        assert [row.index(1.0) for row in rows] == list(range(5))
        assert [c.args[2] for c in run.forward.call_args_list] == [texts[:2], texts[2:4], texts[4:]]
        run.create.assert_called_once()

    def test_query_shares_weights_without_instruction(self, run: _Run) -> None:
        run.forward.return_value = [_row()]
        assert run.embed.embed_query("  hello  ") == run.embed.embed_documents(["hello"])[0]
        assert all(c.args[2] == ["hello"] for c in run.forward.call_args_list)
        assert run.create.call_count == 1
        assert run.runtime.load(EMBEDDER)["model_id"] == "BAAI/bge-m3"

    def test_preflight_before_loading(self, run: _Run) -> None:
        for bad in ([], [" "], ["ok", "ok", "x " * 417], "not a batch"):
            with pytest.raises(RetrievalError):
                run.embed.embed_documents(bad)
        for q in ("", "x " * 81, "x" * 257, "a\x00b"):
            with pytest.raises(RetrievalError):
                run.embed.embed_query(q)
        run.create.assert_not_called()
        run.forward.assert_not_called()

    def test_invalid_shapes(self, run: _Run) -> None:
        for invalid in (None, [], _row(), [_row(), _row()], [[1] * 1023], [[1] * 1025]):
            run.forward.return_value = invalid
            with pytest.raises(RetrievalError) as err:
                run.embed.embed_documents(["x"])
            assert err.value.code == "EMBED_OUTPUT_INVALID"

    def test_invalid_numbers_and_late_failure(self, run: _Run) -> None:
        for value in (0.0, math.nan, math.inf, -math.inf, True, "1"):
            run.forward.return_value = [[value] * 1024]
            with pytest.raises(RetrievalError) as err:
                run.embed.embed_query("x")
            assert err.value.code == "EMBED_OUTPUT_INVALID"
        run.forward.side_effect = [[_row(), _row()], RuntimeError(_SECRET)]
        with pytest.raises(RetrievalError) as err:
            run.embed.embed_documents(["x", "y", "z"])
        assert err.value.code == "MODEL_INFERENCE_FAILED" and _SECRET not in str(err.value)


class TestB:
    def test_scalar_and_list(self, run: _Run) -> None:
        for value in (0.625, [0.625], (0.625,)):
            run.forward.return_value = value
            assert run.rank.score("q", ["p"]) == [0.625]
        run.create.assert_called_once()
        assert run.create.call_args.args[0] is RERANKER

    def test_pair_batches_no_sort_or_dedup(self, run: _Run) -> None:
        run.forward.side_effect = [[0.0, 0.9], [0.0, 0.7], 1.0]
        texts = ["a", "b c", "a", "d", "e"]
        assert run.rank.score(" q ", texts) == [0.0, 0.9, 0.0, 0.7, 1.0]
        calls = run.forward.call_args_list
        assert [c.args[2] for c in calls] == [texts[:2], texts[2:4], texts[4:]]
        assert all(c.args[3] == "q" and c.args[0] is RERANKER for c in calls)
        assert calls[0].args[4] == [6, 7]

    def test_pair_limits_before_forward(self, run: _Run) -> None:
        for q, docs in (("q", []), ("", ["d"]), ("x " * 81, ["d"]), ("q", ["a", "b", "x " * 417])):
            with pytest.raises(RetrievalError):
                run.rank.score(q, docs)
        run.create.assert_not_called()
        run.forward.return_value = 0.8
        run.rank.score("q " * 80, ["p " * 416])
        assert run.forward.call_args.args[4] == [500]

    def test_bad_count_or_range(self, run: _Run) -> None:
        for scores in (
            None,
            0.7,
            [],
            [1],
            [1, 0, 1],
            [1, -0.1],
            [1, 1.1],
            [math.nan, 1],
            [math.inf, 0],
            [False, 1],
            [[0.5], 0],
            ["0.5", 1],
        ):
            run.forward.return_value = scores
            with pytest.raises(RetrievalError) as exc:
                run.rank.score("q", ["a", "b"])
            assert exc.value.code == "RERANK_OUTPUT_INVALID"

    def test_load_and_inference_errors(self, run: _Run) -> None:
        run.create.side_effect = OSError(_SECRET)
        with pytest.raises(RetrievalError) as exc:
            run.rank.score("q", ["a"])
        assert exc.value.code == "MODEL_LOAD_FAILED" and _SECRET not in str(exc.value)
        run.create.side_effect = None
        run.forward.side_effect = RuntimeError(_SECRET)
        with pytest.raises(RetrievalError) as exc:
            run.rank.score("q", ["a"])
        assert exc.value.code == "MODEL_INFERENCE_FAILED" and _SECRET not in str(exc.value)
        run.forward.assert_called_once()


class TestC:
    def test_lazy_identity_reuse_and_close(
        self, run: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        program = """
import sys
sys.path.insert(0, sys.argv[1])
import knowledge_base_agent.integrations.bge
assert not {'torch', 'FlagEmbedding', 'transformers'} & sys.modules.keys()
"""
        subprocess.run(
            [sys.executable, "-B", "-I", "-c", program, str(PROJECT_ROOT)],
            cwd=PROJECT_ROOT,
            check=True,
            timeout=45,
        )
        run.create.assert_not_called()
        cfg = run.runtime.settings
        assert cfg.bge_m3 is not None and cfg.bge_reranker is not None
        monkeypatch.chdir(cfg.bge_m3)
        with run.runtime as current:
            info = current.load(EMBEDDER)
            info.clear()
            assert current.load(EMBEDDER)["weight_sha256"] == hashlib.sha256(_WEIGHT).hexdigest()
            assert run.create.call_args.args[1] == cfg.bge_m3.resolve()
            (cfg.bge_reranker / "tokenizer_config.json").write_bytes(b'{"revision":"two"}')
            with pytest.raises(RetrievalError) as exc:
                current.load(RERANKER)
            assert exc.value.code == "MODEL_TOKEN_MISMATCH"
            (cfg.bge_reranker / RERANKER.weight).write_bytes(b"wrong")
            with pytest.raises(RetrievalError) as exc:
                current.load(RERANKER)
            assert exc.value.code == "MODEL_WEIGHT_UNVERIFIED"
        run.create.assert_called_once()
        run.runtime.close()
        assert not run.runtime._engines and run.runtime._budget is None
        with pytest.raises(RetrievalError) as exc:
            run.embed.embed_query("x")
        assert exc.value.code == "MODEL_CLOSED"

    def test_device_and_oom(self, run: _Run, monkeypatch: pytest.MonkeyPatch) -> None:
        import torch

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert rt.select_device("auto") == "cpu"
        with pytest.raises(RetrievalError) as exc:
            rt.select_device("cuda:0")
        assert exc.value.code == "CUDA_UNAVAILABLE"
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        assert rt.select_device("auto") == "cuda:0" and rt.select_device("cpu") == "cpu"
        cleanup = MagicMock()
        monkeypatch.setattr(rt, "_release", cleanup)
        cfg = run.runtime.settings.model_copy(update={"device": "auto", "embed_batch": 4})
        oom = RuntimeError("CUDA out of memory")
        with BGERuntime(cfg) as shared:
            run.forward.side_effect = [oom, [_row(0), _row(1)], [_row(2), _row(3)]]
            result = BGEEmbedder(shared).embed_documents(list("abcd"))
            assert [a.index(1.0) for a in result] == list(range(4))
            assert [len(c.args[2]) for c in run.forward.call_args_list] == [4, 2, 2]
            run.forward.side_effect = oom
            with pytest.raises(RetrievalError) as exc:
                BGEReranker(shared).score("q", ["1", "2"])
            assert exc.value.code == "MODEL_OOM"
            assert [len(c.args[2]) for c in run.forward.call_args_list[-2:]] == [2, 1]
            assert all(c.args[1] == "cuda:0" for c in run.forward.call_args_list)
        assert cleanup.call_count == 3

    def test_offline_probe_and_timing(
        self,
        config: RetrievalSettings,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        import torch

        class Inputs(dict[str, torch.Tensor]):
            def to(self, device: str) -> "Inputs":
                assert device == "cpu"
                return self

        class Engine:
            reverse = False
            mismatch = False

            def __init__(self, path: str, **options: Any) -> None:
                assert os.environ["HF_HUB_OFFLINE"] == "1" and Path(path).is_absolute()
                assert options["devices"] == ["cpu"] and options["trust_remote_code"] is False
                assert options["use_fp16"] is False
                self.target_devices = options["devices"]
                self.model = self
                self.rank = Path(path) == config.bge_reranker
                if self.rank:
                    assert options["normalize"] is True
                else:
                    assert options["return_dense"] and not options["return_sparse"]
                    assert not options["return_colbert_vecs"]
                print(_SECRET)

            def float(self) -> "Engine":
                return self

            def to(self, device: str) -> "Engine":
                assert device == "cpu"
                return self

            def eval(self) -> "Engine":
                return self

            def parameters(self) -> Iterator[torch.Tensor]:
                yield torch.ones(1, device="cpu", dtype=torch.float32)

            def tokenizer(self, items: list[str], *args: Any, **kwargs: Any) -> Inputs:
                assert kwargs["truncation"] is False and len(args) == int(self.rank)
                width = (6 if self.rank else 3) + int(self.mismatch)
                mask = torch.ones((len(items), width), dtype=torch.long)
                return Inputs(input_ids=mask, attention_mask=mask)

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                assert torch.is_inference_mode_enabled()
                if self.rank:
                    logits = torch.tensor([[2.0], [-2.0]])
                    return SimpleNamespace(logits=logits.flip(0) if self.reverse else logits)
                assert kwargs["return_dense"] and not kwargs["return_sparse"]
                return {"dense_vecs": torch.ones((len(args[0]["input_ids"]), 1024))}

        monkeypatch.setitem(
            sys.modules,
            "FlagEmbedding",
            SimpleNamespace(BGEM3FlagModel=Engine, FlagReranker=Engine),
        )
        monkeypatch.setenv("HF_HUB_OFFLINE", "0")
        monkeypatch.setattr(cli, "load_settings", lambda: Settings(retrieval=config))
        for name in ("_mongo", "_milvus"):
            monkeypatch.setattr(cli, name, MagicMock(side_effect=AssertionError("database")))
        assert cli.main(["--probe-models"]) == 0
        out, err = capsys.readouterr()
        assert not err and len(out.splitlines()) == 1 and _SECRET not in out
        report = json.loads(out)
        assert report["ok"] and report["shape"] == [2, 1024] and report["query_dim"] == 1024
        assert report["precision"] == "fp32" and report["device"] == "cpu"
        assert report["positive"] == pytest.approx(0.880797) and report["negative"] < 0.2
        times = report["timing_ms"]
        assert {
            "embed_load",
            "embed_documents",
            "embed_query",
            "rerank_load",
            "rerank",
        } <= times.keys()
        assert all(0 <= ms <= times["total"] for ms in times.values())
        assert os.environ["HF_HUB_OFFLINE"] == "0"
        Engine.reverse = True
        assert cli.main(["--probe-models"]) == 1
        assert json.loads(capsys.readouterr().out)["error_code"] == "RERANK_ORDER_INVALID"
        Engine.mismatch = True
        assert cli.main(["--probe-models"]) == 1
        assert json.loads(capsys.readouterr().out)["error_code"] == "MODEL_TOKEN_MISMATCH"
        with pytest.raises(SystemExit) as exc:
            cli.main(["--probe-models", "--probe-milvus"])
        assert exc.value.code == 2
