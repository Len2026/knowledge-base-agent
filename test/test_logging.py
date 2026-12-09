"""统一日志模块测试。"""

import logging
from collections.abc import Iterator

import pytest

from knowledge_base_agent.core.exceptions import ConfigurationError
from knowledge_base_agent.core.logging import setup_logging


@pytest.fixture(autouse=True)
def restore_logger() -> Iterator[None]:
    """测试结束后恢复应用 Logger 原有状态。"""

    logger = logging.getLogger("knowledge_base_agent")

    original_level = logger.level
    original_propagate = logger.propagate
    original_handlers = logger.handlers[:]

    # 暂时分离原有 Handler，避免测试初始化时关闭它们。
    for handler in original_handlers:
        logger.removeHandler(handler)

    yield

    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()

    for handler in original_handlers:
        logger.addHandler(handler)

    logger.setLevel(original_level)
    logger.propagate = original_propagate


def test_setup_logging() -> None:
    """验证日志初始化。"""

    setup_logging("INFO")

    logger = logging.getLogger("knowledge_base_agent")

    assert logger.level == logging.INFO
    assert len(logger.handlers) == 1
    assert logger.propagate is False


def test_log_level_filter(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证日志级别过滤。"""

    setup_logging("INFO")

    logger = logging.getLogger("knowledge_base_agent.test")

    logger.debug("debug message")
    logger.info("info message")

    output = capsys.readouterr().err

    assert "debug message" not in output
    assert "info message" in output


def test_log_format(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证日志输出格式。"""

    setup_logging("INFO")

    logger = logging.getLogger("knowledge_base_agent.test")
    logger.info("format test")

    output = capsys.readouterr().err

    assert " | INFO | " in output
    assert "knowledge_base_agent.test" in output
    assert "format test" in output


def test_repeated_setup(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证重复初始化不会重复输出。"""

    setup_logging("INFO")
    setup_logging("INFO")
    setup_logging("INFO")

    logger = logging.getLogger("knowledge_base_agent")
    assert len(logger.handlers) == 1

    logger.info("single message")

    output = capsys.readouterr().err

    assert output.count("single message") == 1


def test_change_log_level() -> None:
    """验证重新初始化可以更新日志级别。"""

    setup_logging("INFO")
    setup_logging("DEBUG")

    logger = logging.getLogger("knowledge_base_agent")

    assert logger.level == logging.DEBUG
    assert len(logger.handlers) == 1


def test_invalid_log_level() -> None:
    """验证非法日志级别。"""

    with pytest.raises(ConfigurationError) as exc_info:
        setup_logging("UNKNOWN")

    assert exc_info.value.code == "INVALID_LOG_LEVEL"


def test_lowercase_log_level() -> None:
    """验证小写日志级别可以被正常处理。"""

    setup_logging("debug")

    logger = logging.getLogger("knowledge_base_agent")

    assert logger.level == logging.DEBUG
