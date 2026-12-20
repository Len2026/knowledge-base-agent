"""5B.1 离线验收。使用真实 PyMilvus Schema，替换客户端，不加载任何模型。"""

import hashlib
import json
import logging
import re
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, create_autospec

import pytest
from pymilvus import MilvusClient
from pymilvus.client.types import LoadState

from knowledge_base_agent.config import settings
from knowledge_base_agent.core.exceptions import AppError, ConfigurationError, RetrievalError
from knowledge_base_agent.integrations.milvus.schema import SCALARS
from knowledge_base_agent.retrieval.config import (
    EMBEDDER,
    RERANKER,
    ModelSpec,
    inspect_model,
    model_root,
)
from scripts import check_retrieval_env as cli

_SECRET = "never-echo-credentials"
_PROBE = "--probe-milvus"


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 清除 conftest.py 加载的真实配置，CLI 与配置测试只读取临时 .env。
    template = settings.PROJECT_ROOT / ".env.example"
    for line in template.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.startswith("#"):
            monkeypatch.delenv(line.partition("=")[0], raising=False)
    monkeypatch.setattr(settings, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cli, "_connect", MagicMock(side_effect=AssertionError("real Milvus")))
    monkeypatch.setattr(cli, "_mongo", MagicMock(side_effect=AssertionError("real MongoDB")))
    monkeypatch.setattr(cli, "_device", MagicMock(side_effect=AssertionError("real torch")))


def _model(folder: Path, spec: ModelSpec, *, positions: int = 8194) -> ModelSpec:
    folder.mkdir()
    meta = {
        "_name_or_path": "BAAI/bge-m3",
        "architectures": [spec.architecture],
        "model_type": "xlm-roberta",
        "hidden_size": 1024,
        "max_position_embeddings": positions,
        "vocab_size": 250002,
        "num_hidden_layers": 24,
    }
    (folder / "config.json").write_text(json.dumps(meta), encoding="utf-8")
    (folder / "tokenizer.json").write_bytes(b'{"model":{"type":"Unigram"}}')
    (folder / "tokenizer_config.json").write_bytes(b'{"model_max_length":8192}')
    raw = b"small fake weight for unit tests"
    (folder / spec.weight).write_bytes(raw)
    return replace(spec, sha256=hashlib.sha256(raw).hexdigest())


def _run(capture: pytest.CaptureFixture[str], *args: str, rc: int = 0) -> dict[str, Any]:
    old = logging.root.manager.disable
    actual = cli.main(list(args))
    out, err = capture.readouterr()
    assert logging.root.manager.disable == old
    assert _SECRET not in out + err
    assert len(out.splitlines()) == 1 and err == ""
    data: dict[str, Any] = json.loads(out)
    assert actual == rc and data["ok"] == (rc == 0), data
    return data


def _client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """核验真实 SDK 调用签名。由替身保存每次写入并模拟按分数返回。"""
    client: MagicMock = create_autospec(MilvusClient, instance=True, spec_set=True)
    client.get_server_version.return_value = "v2.5.5"
    client.list_collections.return_value = ["knowledge_chunks", _SECRET]
    client.has_collection.return_value = False
    client.describe_index.return_value = {
        "index_name": "idx_embedding_flat_cosine",
        "field_name": "embedding",
        "index_type": "FLAT",
        "metric_type": "COSINE",
        "state": "Finished",
    }
    client.get_load_state.return_value = {"state": LoadState.Loaded}

    def describe(**kwargs: Any) -> dict[str, Any]:
        created = client.create_collection.call_args.kwargs
        return {
            "description": created["schema"].description,
            "collection_name": created["collection_name"],
            "collection_id": 42,
        }

    def insert(*, data: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        client.get.return_value = [{k: row[k] for k in SCALARS} for row in reversed(data)]
        client.query.return_value = [{"count(*)": len(data)}]
        return {"insert_count": len(data), "ids": [row["chunk_id"] for row in data]}

    def search(**kwargs: Any) -> list[list[dict[str, Any]]]:
        rows = client.insert.call_args.kwargs["data"]
        matching = [
            row
            for row in rows
            if f'user_key == "{row["user_key"]}"' in kwargs["filter"]
            and f'build_id == "{row["build_id"]}"' in kwargs["filter"]
        ]
        ranked = sorted(matching, key=lambda row: row["embedding"][0], reverse=True)
        return [
            [
                {
                    "chunk_id": row["chunk_id"],
                    "entity": {key: row[key] for key in kwargs["output_fields"]},
                    "distance": row["embedding"][0],
                }
                for row in ranked
            ]
        ]

    client.describe_collection.side_effect = describe
    client.insert.side_effect = insert
    client.search.side_effect = search
    monkeypatch.setattr(cli, "_connect", lambda cfg: client)
    return client


class TestA:
    def test_defaults_and_optional_paths(self, tmp_path: Path) -> None:
        (tmp_path / ".env").write_text(
            "BGE_M3=\nBGE_RERANKER=\nRETRIEVAL_MIN_SCORE=\n", encoding="utf-8"
        )
        cfg = settings.load_settings()
        r = cfg.retrieval
        assert r.bge_m3 is r.bge_reranker is r.min_score is None
        assert r.collection_prefix == "kba_5b_v1" and r.device == "auto"
        assert (r.embed_batch, r.rerank_batch, r.recall_k, r.top_k) == (8, 4, 20, 5)
        assert cfg.milvus.collection == "knowledge_chunks"
        assert cfg.llm.provider == "deepseek" and cfg.deepseek.model == "deepseek-flash"

    def test_file_and_environment(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        (tmp_path / ".env").write_text(
            "BGE_M3=本地 模型/bge-m3\nBGE_RERANKER=wrong\nRETRIEVAL_MIN_SCORE=0\n"
            "RETRIEVAL_COLLECTION_PREFIX=demo_1\nRETRIEVAL_DEVICE=cpu\n"
            "RETRIEVAL_EMBED_BATCH=3\nRETRIEVAL_RERANK_BATCH=2\n"
            "RETRIEVAL_RECALL_K=7\nRETRIEVAL_TOP_K=1\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("BGE_RERANKER", "E:/AI/models/bge-reranker-v2-m3")
        r = settings.load_settings().retrieval
        assert r.bge_m3 == Path("本地 模型/bge-m3")
        assert r.bge_reranker == Path("E:/AI/models/bge-reranker-v2-m3")
        assert r.device == "cpu" and r.collection_prefix == "demo_1" and r.min_score == 0
        assert (r.embed_batch, r.rerank_batch, r.recall_k, r.top_k) == (3, 2, 7, 1)
        monkeypatch.setenv("RETRIEVAL_MIN_SCORE", "1")
        assert settings.load_settings().retrieval.min_score == 1

    def test_windows_paths(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        target = tmp_path / "中文 路径"
        target.mkdir()
        monkeypatch.chdir(target)
        assert model_root(Path(target.name), tmp_path) == target.resolve()
        assert model_root(target, tmp_path) == target.resolve()
        for bad in (r"E:relative", r"file.txt:ads", "bad\npath", "bad\x00path"):
            with pytest.raises(RetrievalError) as error:
                model_root(Path(bad), tmp_path)
            assert error.value.code == "MODEL_PATH_INVALID"

    def test_ranges_and_prefix(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for key, values in {
            "TOP_K": ["0", "6"],
            "RECALL_K": ["4", "101"],
            "EMBED_BATCH": ["0"],
            "RERANK_BATCH": ["-1"],
            "MIN_SCORE": ["-0.1", "1.1", "NaN", "inf"],
            "COLLECTION_PREFIX": ["9name", "bad-name", "a" * 49, "a/b"],
        }.items():
            for value in values:
                with monkeypatch.context() as scope:
                    scope.setenv("RETRIEVAL_" + key, value)
                    with pytest.raises(ConfigurationError):
                        settings.load_settings()

    def test_device_and_error_contract(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for device in ("cpu", "auto", "cuda:0"):
            monkeypatch.setenv("RETRIEVAL_DEVICE", device)
            assert settings.load_settings().retrieval.device == device
        monkeypatch.setenv("RETRIEVAL_DEVICE", "cuda:99")
        with pytest.raises(ConfigurationError):
            settings.load_settings()
        error = RetrievalError("safe")
        assert isinstance(error, AppError) and error.code == "RETRIEVAL_ERROR"


class TestB:
    def test_model_identity_and_digest(self, tmp_path: Path) -> None:
        for name, spec in (("向量 模型", EMBEDDER), ("重排 模型", RERANKER)):
            folder = tmp_path / name
            test_spec = _model(folder, spec)
            result = inspect_model(Path(name), test_spec, tmp_path)
            assert result["weight_sha256"] == test_spec.sha256
            assert str(tmp_path) not in str(result)
            with pytest.raises(RetrievalError) as error:
                inspect_model(folder, spec, tmp_path)
            assert error.value.code == "MODEL_WEIGHT_UNVERIFIED"
            (folder / spec.weight).unlink()
            with pytest.raises(RetrievalError) as error:
                inspect_model(folder, spec, tmp_path)
            assert error.value.code == "MODEL_WEIGHT_MISSING"
        # 给 large 改文件夹名仍不能冒充 v2-m3。
        wrong = tmp_path / "bge-reranker-v2-m3"
        _model(wrong, RERANKER, positions=514)
        with pytest.raises(RetrievalError) as error:
            inspect_model(wrong, RERANKER, tmp_path)
        assert error.value.code == "MODEL_ID_MISMATCH"

    def test_read_only_missing_and_ready(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        client = _client(monkeypatch)
        monkeypatch.setattr(cli, "_mongo", lambda cfg: {"database": "test"})
        monkeypatch.setattr(cli, "_device", lambda cfg: {"selected": "cpu"})
        for key, spec, folder in (
            ("BGE_M3", EMBEDDER, "embed"),
            ("BGE_RERANKER", RERANKER, "rank"),
        ):
            monkeypatch.setenv(key, str(tmp_path / folder))
            if spec is EMBEDDER:
                monkeypatch.setattr(cli, "EMBEDDER", _model(tmp_path / folder, spec))
        missing = _run(capsys, "--check", rc=1)["checks"]
        assert missing["BGE_M3"]["ok"] and missing["milvus"]["ok"]
        assert missing["BGE_RERANKER"]["error_code"] == "MODEL_MISSING"
        monkeypatch.setattr(cli, "RERANKER", _model(tmp_path / "rank", RERANKER))
        ready = _run(capsys, "--check")
        assert ready["checks"]["BGE_RERANKER"]["expected"] == "BAAI/bge-reranker-v2-m3"
        assert ready["threshold_configured"] is False
        client.create_collection.assert_not_called()
        client.drop_collection.assert_not_called()
        assert client.close.call_count == 2

    def test_safe_errors_and_arguments(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        for args in ([], ["--check", _PROBE], ["--probe"], [_SECRET]):
            with pytest.raises(SystemExit) as error:
                cli.main(args)
            assert error.value.code == 2 and _SECRET not in capsys.readouterr().err
        monkeypatch.setenv("MILVUS_TOKEN", _SECRET)
        monkeypatch.setenv("MONGODB_URI", "mongodb://user:" + _SECRET + "@localhost")
        client = _client(monkeypatch)

        def fail(**kwargs: Any) -> None:
            logging.error(_SECRET)
            print(_SECRET)
            raise RuntimeError(_SECRET)

        client.get_server_version.side_effect = fail
        summary = _run(capsys, "--check", rc=1)["checks"]
        assert summary["milvus"]["step"] == "version" and not summary["mongodb"]["ok"]
        assert summary["BGE_RERANKER"]["error_code"] == "MODEL_NOT_CONFIGURED"
        client.close.assert_called_once()
        monkeypatch.setenv("RETRIEVAL_DEVICE", _SECRET)
        assert _run(capsys, "--check", rc=1)["error_code"] == "CONFIGURATION_ERROR"


class TestC:
    def test_probe_contract_and_isolation(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        import pymilvus

        client = _client(monkeypatch)
        report = _run(capsys, _PROBE)
        info = report["checks"]["milvus"]
        assert set(report["checks"]) == {"milvus"}
        assert report["pymilvus"] == pymilvus.__version__
        assert info["target_match"] and info["server_version"] == "v2.5.5"
        name = info["collection"]
        assert re.fullmatch("kba_probe_[a-f0-9]{32}", name)
        create = client.create_collection.call_args.kwargs
        assert create["consistency_level"] == "Strong"
        schema = create["schema"].to_dict()
        fields = {f["name"]: f for f in schema["fields"]}
        assert not schema["auto_id"] and not schema["enable_dynamic_field"]
        assert len(fields) == 11 and fields["chunk_id"]["is_primary"]
        assert fields["chunk_id"]["params"]["max_length"] == 64
        assert fields["embedding"]["params"]["dim"] == 1024
        index = next(iter(client.create_index.call_args.kwargs["index_params"]))
        assert index.field_name == "embedding"
        assert index.get_index_configs() == {"metric_type": "COSINE", "index_type": "FLAT"}
        rows = client.insert.call_args.kwargs["data"]
        assert len(rows) == 4 and all(len(row["embedding"]) == 1024 for row in rows)
        assert rows[2]["user_key"] != rows[0]["user_key"]
        assert rows[3]["build_id"] != rows[0]["build_id"]
        assert rows[2]["embedding"][0] > rows[0]["embedding"][0]
        for operation in (client.get, client.query, client.search):
            assert operation.call_args.kwargs["consistency_level"] == "Strong"
        assert info["row_count"] == 4 and info["filtered_hits"] == 2
        assert info["cleanup"] == "removed"
        assert client.create_index.call_args.kwargs["sync"] is False
        client.describe_index.assert_called_once()
        client.flush.assert_called_once()
        client.load_collection.assert_called_once()
        client.drop_collection.assert_called_once()
        client.close.assert_called_once()
        for call in client.method_calls:
            if "collection_name" in call.kwargs:
                assert call.kwargs["collection_name"] == name and call.kwargs["timeout"] > 0

    def test_unknown_or_existing_collection_is_never_dropped(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        client = _client(monkeypatch)
        client.has_collection.return_value = True
        result = _run(capsys, _PROBE, rc=1)["checks"]["milvus"]
        assert result["error_code"] == "MILVUS_NAME_COLLISION"
        client.create_collection.assert_not_called()
        client.drop_collection.assert_not_called()
        client = _client(monkeypatch)
        client.create_collection.side_effect = TimeoutError(_SECRET)
        result = _run(capsys, _PROBE, rc=4)["checks"]["milvus"]
        assert result["step"] == "create" and result["cleanup"] == "unknown"
        assert result["driver_error"] == "TimeoutError"
        client.drop_collection.assert_not_called()
        client = _client(monkeypatch)
        client.describe_collection.side_effect = [{"description": "someone else"}]
        result = _run(capsys, _PROBE, rc=4)["checks"]["milvus"]
        assert result["error_code"] == "MILVUS_OWNER_UNKNOWN"
        client.insert.assert_not_called()
        client.drop_collection.assert_not_called()

    def test_failures_and_interrupt_cleanup(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        for op in ("create_index", "insert", "flush", "load_collection", "get", "query", "search"):
            client = _client(monkeypatch)
            getattr(client, op).side_effect = TimeoutError(_SECRET)
            result = _run(capsys, _PROBE, rc=1)["checks"]["milvus"]
            assert result["cleanup"] == "removed"
            client.drop_collection.assert_called_once()
            client.close.assert_called_once()
        client = _client(monkeypatch)
        client.insert.side_effect = KeyboardInterrupt
        result = _run(capsys, _PROBE, rc=130)["checks"]["milvus"]
        assert result["error_code"] == "INTERRUPTED" and result["cleanup"] == "removed"
        client = _client(monkeypatch)
        client.search.side_effect = None
        client.search.return_value = [[]]
        result = _run(capsys, _PROBE, rc=1)["checks"]["milvus"]
        assert result["error_code"] == "MILVUS_FILTER_MISMATCH"

    def test_load_timeout_and_cleanup_uncertainty(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        client = _client(monkeypatch)
        client.drop_collection.side_effect = TimeoutError(_SECRET)
        result = _run(capsys, _PROBE, rc=4)["checks"]["milvus"]
        assert result["cleanup"] == "unconfirmed"
        assert result["error_code"] == "MILVUS_CLEANUP_UNCONFIRMED"
        client = _client(monkeypatch)
        original = client.describe_collection.side_effect
        calls = 0

        def replaced(**kwargs: Any) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            row: dict[str, Any] = original(**kwargs)
            row["collection_id"] = calls
            return row

        client.describe_collection.side_effect = replaced
        result = _run(capsys, _PROBE, rc=4)["checks"]["milvus"]
        assert result["cleanup"] == "unconfirmed"
        client.drop_collection.assert_not_called()
        client = _client(monkeypatch)
        client.describe_index.return_value["metric_type"] = "L2"
        result = _run(capsys, _PROBE, rc=1)["checks"]["milvus"]
        assert result["error_code"] == "MILVUS_INDEX_MISMATCH"
        client.drop_collection.assert_called_once()
        client = _client(monkeypatch)
        monkeypatch.setattr(cli, "_WAIT", 0.0)
        result = _run(capsys, _PROBE, rc=1)["checks"]["milvus"]
        assert result["error_code"] == "MILVUS_LOAD_TIMEOUT"
        client.drop_collection.assert_called_once()
