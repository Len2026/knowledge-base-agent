"""Knowledge Agent 应用启动入口。"""

import logging
import tomllib
from pathlib import Path

from knowledge_base_agent.config.settings import get_settings
from knowledge_base_agent.core.exceptions import ConfigurationError
from knowledge_base_agent.core.logging import setup_logging

logger = logging.getLogger("knowledge_base_agent.main")

PROJECT_ROOT = Path(__file__).resolve().parent


def get_app_version() -> str:
    """从项目配置文件读取应用版本。"""

    try:
        with (PROJECT_ROOT / "pyproject.toml").open("rb") as file:
            data = tomllib.load(file)

        version = data["project"]["version"]

    except (OSError, tomllib.TOMLDecodeError, KeyError, TypeError) as exc:
        raise ConfigurationError(
            message="无法读取项目版本配置",
            code="INVALID_APP_VERSION",
        ) from exc

    if not isinstance(version, str) or not version.strip():
        raise ConfigurationError(
            message="项目版本号配置不合法",
            code="INVALID_APP_VERSION",
        )

    return version


def main() -> int:
    """初始化应用并返回程序退出状态。"""

    # 首先建立基础日志能力，确保配置加载失败时也能记录日志。
    setup_logging("INFO")

    try:
        settings = get_settings()
        version = get_app_version()

        # 使用配置文件指定的正式日志级别。
        setup_logging(settings.app.log_level)

        logger.info("Knowledge Agent starting")
        logger.info("Application: %s", settings.app.name)
        logger.info("Version: %s", version)
        logger.info("Environment: %s", settings.app.env)
        logger.info("LLM provider: %s", settings.llm.provider)
        logger.info("Application configuration loaded")
        logger.info("Bootstrap completed")

    except ConfigurationError as exc:
        logger.error("Application startup failed [%s]", exc.code)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
