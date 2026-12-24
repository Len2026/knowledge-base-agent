"""会话与 Agent 历史共用的纯文本约束。这里不依赖持久化或文档模块。"""

from typing import Annotated, Final

from pydantic import AfterValidator, StringConstraints

MAX_QUERY_CHARS: Final = 2_000
MAX_HISTORY_TURNS: Final = 6
MAX_HISTORY_CHARS: Final = 6_000


def _validate_text(value: str) -> str:
    if not value.strip():
        raise ValueError("字符串不能为空白")
    if "\x00" in value:
        raise ValueError("正文不能包含 NUL")
    return value


Text = Annotated[str, StringConstraints(strict=True, min_length=1), AfterValidator(_validate_text)]
