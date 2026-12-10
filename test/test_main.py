"""应用启动入口测试。"""

import logging
from pathlib import Path

import pytest

import main as app_main
from knowledge_base_agent.config.settings import (
    AppSettings,
    Settings,
)
from knowledge_base_agent.core.exceptions import ConfigurationError

pytestmark = pytest.mark.usefixtures("restore_logger")


def test_get_app_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证从 pyproject.toml 读取版本。"""

    project_file = tmp_path / "pyproject.toml"

    project_file.write_text(
        '[project]\nversion = "0.1.0"\n',
        encoding="utf-8",
    )

    monkeypatch.setattr(app_main, "PROJECT_ROOT", tmp_path)

    assert app_main.get_app_version() == "0.1.0"


def test_main_success(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证应用正常初始化。"""

    monkeypatch.setattr(app_main, "get_settings", lambda: Settings())
    monkeypatch.setattr(app_main, "get_app_version", lambda: "0.1.0")

    exit_code = app_main.main()
    output = capsys.readouterr().err

    assert exit_code == 0
    assert "Knowledge Agent starting" in output
    assert "Bootstrap completed" in output
    assert "Version: 0.1.0" in output


def test_main_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证配置异常时应用返回非零退出状态。"""

    def invalid_settings() -> Settings:
        raise ConfigurationError("测试配置错误")

    monkeypatch.setattr(app_main, "get_settings", invalid_settings)

    exit_code = app_main.main()
    output = capsys.readouterr().err

    assert exit_code == 1
    assert "Application startup failed" in output
    assert "CONFIGURATION_ERROR" in output
    assert "Bootstrap completed" not in output


def test_main_respects_log_level(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证应用使用配置指定的日志级别。"""

    settings = Settings(
        app=AppSettings(log_level="WARNING"),
    )

    monkeypatch.setattr(app_main, "get_settings", lambda: settings)
    monkeypatch.setattr(app_main, "get_app_version", lambda: "0.1.0")

    exit_code = app_main.main()
    output = capsys.readouterr().err

    assert exit_code == 0
    assert "Bootstrap completed" not in output

    logger = logging.getLogger("knowledge_base_agent")
    assert logger.level == logging.WARNING


def test_main_does_not_log_secrets(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证启动日志不会直接输出配置中的密钥。"""

    settings = Settings.model_validate(
        {
            "deepseek": {
                "api_key": "test-secret-key",
            },
            "mongo": {
                "uri": "mongodb://user:test-password@localhost:27017",
            },
        }
    )

    monkeypatch.setattr(app_main, "get_settings", lambda: settings)
    monkeypatch.setattr(app_main, "get_app_version", lambda: "0.1.0")

    exit_code = app_main.main()
    output = capsys.readouterr().err

    assert exit_code == 0
    assert "test-secret-key" not in output
    assert "test-password" not in output


def test_missing_project_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证项目配置文件缺失。"""

    monkeypatch.setattr(app_main, "PROJECT_ROOT", tmp_path)

    with pytest.raises(ConfigurationError) as exc_info:
        app_main.get_app_version()

    assert exc_info.value.code == "INVALID_APP_VERSION"
    assert isinstance(exc_info.value.__cause__, FileNotFoundError)


@pytest.mark.parametrize(
    "content",
    [
        "[project",
        "[project]\n",
        "[project]\nversion = 123\n",
        '[project]\nversion = ""\n',
        '[project]\nversion = "   "\n',
    ],
)
def test_invalid_version_config(
    content: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证非法项目版本配置。"""

    project_file = tmp_path / "pyproject.toml"
    project_file.write_text(content, encoding="utf-8")

    monkeypatch.setattr(app_main, "PROJECT_ROOT", tmp_path)

    with pytest.raises(ConfigurationError) as exc_info:
        app_main.get_app_version()

    assert exc_info.value.code == "INVALID_APP_VERSION"
