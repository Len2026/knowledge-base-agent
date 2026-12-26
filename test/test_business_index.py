"""7.1a：CLI 到真实切片、清单与落盘。隔离数据库传输和本地模型。"""

import json
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest
import test_retrieval_index as idx
import test_retrieval_source as src

from knowledge_base_agent.bootstrap import knowledge_profile as profile
from knowledge_base_agent.config.settings import AppSettings, MongoSettings, Settings
from knowledge_base_agent.retrieval.config import RetrievalSettings
from knowledge_base_agent.retrieval.index_catalog import IndexCatalog
from scripts import index_documents as cli

Row = dict[str, Any]
_SHA = "a" * 64


def _build(token: str = _SHA, count: int = 1) -> list[str]:
    return [
        "--profile",
        "business",
        "--build",
        "--confirm-business",
        "--expect-plan",
        token,
        "--expect-documents",
        str(count),
    ]


class _Remote(idx._Remote):
    def __init__(self) -> None:
        super().__init__()
        self.closes = 0

    def close(self) -> None:
        self.closes += 1


class _Lab:
    def __init__(
        self, root: Path, patch: pytest.MonkeyPatch, capture: pytest.CaptureFixture[str]
    ) -> None:
        self.capture = capture
        self.lib = src._Library(root)
        self.lib.add()
        self.cfg = Settings(
            app=AppSettings(default_user_id=src._USER, data_dir=self.lib.storage.root),
            mongo=MongoSettings.model_validate(
                {"database": "personal", "uri": "mongodb://u:secret@host.invalid:27017"}
            ),
        )
        self.catalog = IndexCatalog(
            self.lib.storage, profile.index_scope(self.cfg, self.lib.storage)
        )
        self.client = MagicMock()
        self.client.__enter__.return_value = self.client
        self.client.get_database.return_value.get_collection.return_value = self.lib.collection
        listing = self.client.__getitem__.return_value.__getitem__.return_value
        listing.find.side_effect = lambda *a, **kw: self.lib.page(self.lib.rows)
        self.mongo = Mock(return_value=self.client)
        self.remote = _Remote()
        self.connect = Mock(return_value=self.remote)
        case = idx._Case(root / "预算")
        self.encoder = case.encoder
        self.runtime = MagicMock()
        self.runtime.__enter__.return_value = self.runtime
        self.runtime.budget = case.worker.budget
        self.runtime.load.return_value = case.recipe.model_dump()
        self.factory = Mock(return_value=self.runtime)
        for module in (cli, profile):
            patch.setattr(module, "PROJECT_ROOT", root)
        patch.setattr(cli, "load_settings", lambda: self.cfg)
        patch.setattr(cli, "create_mongo_client", self.mongo)
        patch.setattr(cli, "connect", self.connect)
        patch.setattr(cli, "BGERuntime", self.factory)
        patch.setattr(cli, "BGEEmbedder", lambda runtime: self.encoder)
        patch.setattr(cli, "current_recipe", lambda runtime: case.recipe)
        patch.setattr(cli.TokenBudget, "from_local", lambda *a, **kw: case.worker.budget)

    def run(self, args: list[str], code: int = 0) -> Row:
        actual = cli.main(args)
        output = self.capture.readouterr()
        assert not output.err
        report: Row = json.loads(output.out)
        for private in ("secret", "host.invalid", src._USER, "资料 1", "中文 数据", "相同段落"):
            assert private not in json.dumps(report, ensure_ascii=False)
        assert actual == code, report
        assert report["ok"] == (code == 0)
        return report

    def token(self) -> str:
        return str(self.run(["--plan"])["plan_digest"])

    def disconnected(self) -> None:
        self.mongo.assert_not_called()
        self.connect.assert_not_called()
        self.factory.assert_not_called()


@pytest.fixture
def lab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> _Lab:
    return _Lab(tmp_path, monkeypatch, capsys)


class TestGuards:
    def test_missing_confirmations_and_closed_writes(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = Mock(side_effect=AssertionError("禁止读取配置"))
        monkeypatch.setattr(cli, "load_settings", config)
        args = _build()
        for values in (
            ["--build"],
            args[2:],
            args[:3] + args[4:],
            args[:4] + args[6:],
            args[:-2],
            [*args, "--force-rebuild"],
            ["--activate", "a" * 32],
            ["--rollback"],
        ):
            assert lab.run(values, 3)["error_code"] == "INDEX_BUSINESS_READ_ONLY"
        config.assert_not_called()
        lab.disconnected()

    def test_invalid_and_duplicate_options(self, lab: _Lab) -> None:
        for values in (
            _build("../bad"),
            _build(count=0),
            _build(count=-1),
            [*_build(), "--profile=acceptance"],
            [*_build(), "--confirm-business"],
            [*_build(), "--expect-plan=" + _SHA],
            [*_build(), "--build"],
            ["--profile", "acceptance", "--build", "--confirm-business"],
            ["--status", "--expect-documents", "1"],
            ["--profile", "eval", "--build"],
            ["--build", "--database", "default"],
        ):
            with pytest.raises(SystemExit) as exc:
                cli.main(values)
            assert exc.value.code == 2
            assert "../bad" not in lab.capture.readouterr().err
        lab.disconnected()

    def test_reserved_targets_and_mixed_profiles(self, lab: _Lab) -> None:
        original = lab.cfg
        assert (
            lab.run(["--profile", "acceptance", "--build"], 3)["error_code"]
            == "INDEX_PROFILE_MISMATCH"
        )
        for database in (
            cli.ACCEPT_DB.upper(),
            profile.CHAT_ACCEPT_DB,
            "knowledge_base_agent_stage5b_eval",
        ):
            lab.cfg = Settings(mongo=MongoSettings(database=database))
            assert lab.run(_build(), 3)["error_code"] == "INDEX_PROFILE_MISMATCH"
        for change in (
            {"app": AppSettings(default_user_id=cli.ACCEPT_USER.upper())},
            {"app": AppSettings(data_dir=Path(cli.ACCEPT_DIR) / "child")},
            {"app": AppSettings(data_dir=Path("data/stage5b_eval"))},
            {"retrieval": RetrievalSettings(collection_prefix="KBA_5B_ACCEPT")},
            {"retrieval": RetrievalSettings(collection_prefix="kba_5b_eval")},
            {"mongo": MongoSettings.model_validate({"uri": "mongodb://x/" + cli.ACCEPT_DB})},
            {
                "mongo": MongoSettings.model_validate(
                    {"uri": "mongodb://x/?authSource=" + cli.ACCEPT_DB}
                )
            },
            {
                "milvus": original.milvus.model_copy(
                    update={"uri": "http://localhost:19530/kba_stage5b_accept"}
                )
            },
        ):
            lab.cfg = original.model_copy(update=change)
            assert lab.run(_build(), 3)["error_code"] == "INDEX_PROFILE_MISMATCH"
        lab.disconnected()

    def test_reparse_point_rejected_before_io(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = Path.lstat

        def redirected(path: Path) -> Any:
            if path == lab.lib.storage.root:
                return SimpleNamespace(
                    st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT
                )
            return real(path)

        monkeypatch.setattr(Path, "lstat", redirected)
        assert lab.run(_build(), 3)["error_code"] == "INDEX_PROFILE_MISMATCH"
        lab.disconnected()

    def test_acceptance_keeps_explicit_route(self, lab: _Lab) -> None:
        lab.cfg = Settings(
            app=AppSettings(default_user_id=cli.ACCEPT_USER, data_dir=Path(cli.ACCEPT_DIR)),
            mongo=MongoSettings(database=cli.ACCEPT_DB),
            retrieval=RetrievalSettings(collection_prefix=cli.ACCEPT_PREFIX),
        )
        result = lab.run(["--profile", "acceptance", "--rollback"], 3)
        assert result["error_code"] == "INDEX_NO_PREVIOUS"
        lab.connect.assert_called_once_with(lab.cfg.milvus, database="kba_stage5b_accept")
        lab.client.get_database.assert_called_once_with(cli.ACCEPT_DB)
        assert lab.remote.closes == 1 and not lab.remote.batches


class TestBusiness:
    def test_read_only_plan_and_status(self, lab: _Lab) -> None:
        status = lab.run(["--status"])
        assert status["generation"] is None and not status["versions"]
        lab.disconnected()
        plan = lab.run(["--plan"])
        assert plan["documents"] == 1 and plan["chunks"] > 0
        assert plan["mongo_database"] == "personal" and plan["milvus_database"] == "default"
        assert plan["plan_digest"] == lab.token() and len(plan["plan_digest"]) == 64
        assert not (lab.lib.storage.root / "retrieval").exists()
        lab.connect.assert_not_called()
        lab.factory.assert_not_called()

    def test_incomplete_inventory_has_no_digest(self, lab: _Lab) -> None:
        token = lab.token()
        row, _ = lab.lib.add(2)
        for state in ("PENDING", "FAILED", "PROCESSING", "UNKNOWN"):
            row["status"] = state
            plan = lab.run(["--plan"], 3)
            assert "plan_digest" not in plan
            assert plan["invalid"] == 1 if state == "UNKNOWN" else plan["excluded"][state] == 1
            assert lab.run(_build(token), 3)["error_code"] == plan["error_code"]
        lab.factory.assert_not_called()
        lab.connect.assert_not_called()

    def test_count_snapshot_and_scope_bound_before_milvus(self, lab: _Lab) -> None:
        token = lab.token()
        assert lab.run(_build(token, 2), 3)["error_code"] == "INDEX_PLAN_MISMATCH"
        original = lab.cfg
        lab.cfg = original.model_copy(update={"mongo": MongoSettings(database="other")})
        assert token != lab.token()
        assert lab.run(_build(token), 3)["error_code"] == "INDEX_PLAN_MISMATCH"
        lab.cfg = original
        lab.lib.add(2)
        lab.lib.rows.pop(0)
        assert lab.run(_build(token), 3)["error_code"] == "INDEX_PLAN_MISMATCH"
        lab.connect.assert_not_called()
        lab.factory.assert_not_called()
        assert not (lab.lib.storage.root / "retrieval").exists()

    def test_ten_documents_ready_replay_and_no_switch(self, lab: _Lab) -> None:
        for number in range(2, 11):
            lab.lib.add(number)
        args = _build(lab.token(), 10)
        ready = lab.run(args)
        assert ready["documents"] == 10 and not ready["reused"]
        assert ready["outcome"] == "READY" and ready["generation"] is None
        lab.connect.assert_called_once_with(lab.cfg.milvus, database="default")
        assert all(c.args == ("personal",) for c in lab.client.get_database.call_args_list)
        status = lab.run(["--status"])
        assert status["outcome"] == "NO_ACTIVE" and not status["locked"]
        assert status["versions"][0]["build_id"] == ready["build_id"]
        calls = lab.encoder.calls
        replay = lab.run(args)
        assert replay["reused"] and replay["build_id"] == ready["build_id"]
        assert lab.encoder.calls == calls and lab.remote.closes == 2
        lab.remote.details[ready["collection"]]["collection_id"] += 1
        assert lab.run(args, 1)["error_code"] == "INDEX_OWNER_MISMATCH"
        manifest = lab.lib.storage.resolve_path(
            f"{lab.catalog.base}/builds/{ready['build_id']}/manifest.json"
        )
        manifest.write_bytes(manifest.read_bytes() + b" ")
        assert lab.run(args, 1)["error_code"] == "INDEX_CATALOG_INVALID"
        assert lab.encoder.calls == calls
        assert len(lab.remote.rows) == 2 and lab.remote.rows["knowledge_chunks"] == [
            {"old": "untouched"}
        ]
        assert lab.catalog.active() is None

    def test_generation_and_unchanged_active(self, lab: _Lab) -> None:
        args = _build(lab.token())
        first = lab.run(args)
        # 仅在临时合成目录模拟既有版本。业务命令仍禁止激活。
        with lab.catalog.writer():
            ref, _ = lab.catalog.read(first["build_id"])
            lab.catalog.switch(None, ref)
        before = lab.catalog.active()
        assert before is not None
        assert lab.run(args, 3)["error_code"] == "INDEX_PLAN_MISMATCH"
        current = lab.run(_build(lab.token()))
        assert current["outcome"] == "UNCHANGED" and current["generation"] == before.generation
        lab.lib.add(2)
        new = lab.run(_build(lab.token(), 2))
        assert new["outcome"] == "READY" and new["build_id"] != first["build_id"]
        assert lab.catalog.active() == before

    def test_lock_and_inventory_race(self, lab: _Lab) -> None:
        args = _build(lab.token())
        with lab.catalog.writer():
            assert lab.run(args, 3)["error_code"] == "INDEX_LOCKED"

        def changed(*a: Any, **kw: Any) -> _Remote:
            row, _ = lab.lib.add(2)
            row["status"] = "PROCESSING"
            return lab.remote

        lab.connect.side_effect = changed
        assert lab.run(args, 3)["error_code"] == "INDEX_PLAN_MISMATCH"
        assert not lab.catalog.status()["versions"] and not lab.remote.batches
        assert not lab.catalog.status()["locked"]
        lab.lib.rows.pop()

        def replaced(*a: Any, **kw: Any) -> _Remote:
            lab.lib.add(3)
            lab.lib.rows.pop(0)
            return lab.remote

        lab.connect.side_effect = replaced
        assert lab.run(args, 3)["error_code"] == "INDEX_PLAN_MISMATCH"
        assert not lab.catalog.status()["versions"] and not lab.remote.batches

    def test_recipe_change_and_late_drift_fail_closed(
        self, lab: _Lab, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        args = _build(lab.token())
        identity = lab.runtime.load.return_value
        lab.runtime.load.return_value = {**identity, "weight_sha256": "0" * 64}
        assert lab.run(args, 3)["error_code"] == "INDEX_RECIPE_CHANGED"
        assert len(lab.remote.rows) == 1
        lab.runtime.load.return_value = identity
        flush = lab.remote.flush

        def changed(*a: Any, **kw: Any) -> None:
            flush(*a, **kw)
            row, _ = lab.lib.add(2)
            row["status"] = "FAILED"

        monkeypatch.setattr(lab.remote, "flush", changed)
        assert lab.run(args, 3)["error_code"] == "INDEX_PLAN_MISMATCH"
        status = lab.catalog.status()
        assert [v["state"] for v in status["versions"]] == ["FAILED", "FAILED"]
        assert not status["locked"] and lab.catalog.active() is None
        assert len(lab.remote.batches) == 1 and lab.remote.closes == 2
