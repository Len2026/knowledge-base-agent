"""pytest 公共测试配置与 Fixture。"""

import logging
from collections.abc import Iterator

import pytest
from dotenv import load_dotenv

load_dotenv()


@pytest.fixture
def restore_logger() -> Iterator[None]:
    """测试结束后恢复应用 Logger 原有状态。"""

    logger = logging.getLogger("knowledge_base_agent")

    original_level = logger.level
    original_propagate = logger.propagate
    original_handlers = logger.handlers[:]

    for handler in original_handlers:
        logger.removeHandler(handler)

    try:
        yield
    finally:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()

        for handler in original_handlers:
            logger.addHandler(handler)

        logger.setLevel(original_level)
        logger.propagate = original_propagate
