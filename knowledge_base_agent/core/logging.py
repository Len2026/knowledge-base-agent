"""应用统一日志配置。"""

import logging

from knowledge_base_agent.core.exceptions import ConfigurationError

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

VALID_LOG_LEVELS = {
    "DEBUG",
    "INFO",
    "WARNING",
    "ERROR",
    "CRITICAL",
}


def setup_logging(level: str = "INFO") -> None:
    """初始化应用日志配置。"""

    normalized_level = level.upper()

    if normalized_level not in VALID_LOG_LEVELS:
        raise ConfigurationError(
            message="不支持的日志级别",
            code="INVALID_LOG_LEVEL",
        )

    app_logger = logging.getLogger("knowledge_base_agent")
    app_logger.setLevel(normalized_level)

    # 应用日志由自己的 Handler 处理，避免向根 Logger 重复传播。
    app_logger.propagate = False

    # 重复初始化时移除旧 Handler，避免日志重复输出。
    for handler in app_logger.handlers[:]:
        app_logger.removeHandler(handler)
        handler.close()

    handler = logging.StreamHandler()
    handler.setLevel(normalized_level)

    formatter = logging.Formatter(
        fmt=LOG_FORMAT,
        datefmt=DATE_FORMAT,
    )

    handler.setFormatter(formatter)
    app_logger.addHandler(handler)
