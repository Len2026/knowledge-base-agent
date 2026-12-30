"""单个响应的 SSE 编码。无网络、数据库或计时器，调用方串行驱动。"""

import json
import re
from collections.abc import Iterator
from enum import Enum, auto
from typing import Final, TypedDict

from knowledge_base_agent.agent.citations import scan_citations
from knowledge_base_agent.agent.prompts import INSUFFICIENT
from knowledge_base_agent.agent.web import WEB_INSUFFICIENT
from knowledge_base_agent.api.errors import project_error
from knowledge_base_agent.api.schemas import ChatOut
from knowledge_base_agent.api.stream_schemas import (
    DELTA_CHARS,
    CompletedData,
    DeltaData,
    ErrorData,
    EventData,
    StartData,
    ToolEndData,
    ToolOutcome,
    ToolStartData,
)
from knowledge_base_agent.conversations.models import CompletedTurn
from knowledge_base_agent.conversations.service import ChatResult
from knowledge_base_agent.core.exceptions import AgentError

MEDIA_TYPE: Final = "text/event-stream; charset=utf-8"
HEARTBEAT: Final = b": ping\n\n"
_NAMES: Final[dict[type[EventData], bytes]] = {
    StartData: b"start",
    ToolStartData: b"tool_start",
    ToolEndData: b"tool_end",
    DeltaData: b"delta",
    CompletedData: b"completed",
    ErrorData: b"error",
}
_MARKER = re.compile(r"\[S[1-5]\]")


class StreamProtocolError(ValueError):
    """协议状态或快照不一致，不携带用户输入。"""


class _Phase(Enum):
    NEW = auto()
    STARTED = auto()
    SEARCHING = auto()
    HITS = auto()
    EMPTY = auto()
    CLOSED = auto()


class _Header(TypedDict):
    session_id: str
    request_id: str
    seq: int


def _frame(data: EventData, *, web: bool = False) -> bytes:
    # 固定 event 行。JSON 处理 CR/LF，额外兼容使用 splitlines 的读取器。
    if web:
        # 先经原事件模型校验，单独投影固定的网页协议标识，禁止从上游取工具名。
        fields = data.model_dump(mode="json")
        fields["v"] = 2
        if isinstance(data, ToolStartData):
            fields["name"] = "web_search"
        encoded = json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
    else:
        encoded = data.model_dump_json()
    payload = (
        encoded.replace("\x85", "\\u0085").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    )
    return b"event: " + _NAMES[type(data)] + b"\ndata: " + payload.encode("utf-8") + b"\n\n"


def _parts(answer: str) -> Iterator[str]:
    start = 0
    while start < len(answer):
        end = min(start + DELTA_CHARS, len(answer))
        # 四码点的标记只有在边界前 1、2、3 位开始才会被截断。
        if end < len(answer):
            marker = _MARKER.search(answer, end - 3, end + 3)
            if marker is not None:
                end = marker.start()
        yield answer[start:end]
        start = end


class StreamFrames:
    """每条连接独立使用。仅 complete 可生成正文，调用后立即封口。"""

    def __init__(
        self,
        session_id: str,
        request_id: str,
        turn_no: int,
        *,
        replayed: bool,
        require_search: bool = True,
        web: bool = False,
    ) -> None:
        if type(require_search) is not bool:
            raise StreamProtocolError("检索策略无效")
        self._first = StartData(
            session_id=session_id, request_id=request_id, turn_no=turn_no, replayed=replayed
        )
        self._required = require_search or web
        self._web = web
        self._phase = _Phase.NEW
        self._next = 2

    def _header(self, seq: int) -> _Header:
        return {
            "session_id": self._first.session_id,
            "request_id": self._first.request_id,
            "seq": seq,
        }

    def _expect(self, *phases: _Phase) -> None:
        if self._phase not in phases:
            raise StreamProtocolError("事件顺序无效")

    def _encode(self, data: EventData) -> bytes:
        return _frame(data, web=True) if self._web else _frame(data)

    def start(self) -> bytes:
        self._expect(_Phase.NEW)
        frame = self._encode(self._first)
        self._phase = _Phase.STARTED
        return frame

    def tool_start(self) -> bytes:
        self._expect(_Phase.STARTED)
        if self._first.replayed:
            raise StreamProtocolError("回放不能执行工具")
        frame = self._encode(ToolStartData(**self._header(self._next)))
        self._phase = _Phase.SEARCHING
        self._next += 1
        return frame

    def tool_end(self, outcome: ToolOutcome) -> bytes:
        self._expect(_Phase.SEARCHING)
        data = ToolEndData(**self._header(self._next), outcome=outcome)
        frame = self._encode(data)
        self._phase = _Phase.HITS if data.outcome == "hits" else _Phase.EMPTY
        self._next += 1
        return frame

    def error(self, exc: Exception) -> bytes:
        """仅用于已开流的业务错误。复用 JSON 接口的异常类型、错误码及文案白名单。"""
        self._expect(_Phase.STARTED, _Phase.SEARCHING, _Phase.HITS, _Phase.EMPTY)
        if self._first.replayed:
            raise StreamProtocolError("不能改变已完成的回放结果")
        status, detail = project_error(exc, self._first.request_id)
        frame = self._encode(
            ErrorData(**self._header(self._next), http_status=status, error=detail)
        )
        self._phase = _Phase.CLOSED
        return frame

    def _snapshot(self, result: ChatResult) -> ChatOut:
        if (
            type(result) is not ChatResult
            or type(result.turn) is not CompletedTurn
            or result.replayed is not self._first.replayed
        ):
            raise StreamProtocolError("完成结果与回放标志不符")
        turn = CompletedTurn.model_validate(result.turn)
        if (
            turn.session_id != self._first.session_id
            or turn.request_id != self._first.request_id
            or turn.turn_no != self._first.turn_no
        ):
            raise StreamProtocolError("完成结果与本次请求不符")
        if (turn.scope == "web") != self._web:
            raise StreamProtocolError("会话范围不一致")
        output = ChatOut.from_turn(turn)
        if result.replayed:
            return output

        # Agent 已核验可信证据；这里仅核对通知与完成快照，不能替代引用校验。
        if self._phase is _Phase.STARTED:
            if self._required or output.sources:
                raise StreamProtocolError("缺少检索事件")
        elif output.answer == (WEB_INSUFFICIENT if self._web else INSUFFICIENT):
            if output.sources:
                raise StreamProtocolError("拒答不能携带来源")
        elif self._phase is _Phase.EMPTY or not output.sources:
            raise StreamProtocolError("检索结果与回答不符")
        try:
            refs, has_text = scan_citations(output.answer)
        except AgentError:
            raise StreamProtocolError("回答引用无效") from None
        if refs and not has_text:
            raise StreamProtocolError("引用缺少正文")
        if refs != tuple(source.ref for source in output.sources):
            raise StreamProtocolError("回答与来源快照不一致")
        return output

    def complete(self, result: ChatResult) -> Iterator[bytes]:
        """只接受服务已确认的结果。先编码终帧，按需生成增量，不保存分片列表。"""
        self._expect(_Phase.STARTED, _Phase.HITS, _Phase.EMPTY)
        # 已进入提交后的交付阶段。投影或编码失败时只能断流并重查。
        try:
            output = self._snapshot(result)
        finally:
            self._phase = _Phase.CLOSED
        count = 0 if result.replayed else sum(1 for _ in _parts(output.answer))
        data = CompletedData(**self._header(self._next + count), result=output)
        return self._deliver(output.answer, self._encode(data))

    def _deliver(self, answer: str, terminal: bytes) -> Iterator[bytes]:
        if not self._first.replayed:
            for seq, text in enumerate(_parts(answer), self._next):
                yield self._encode(DeltaData(**self._header(seq), text=text))
        yield terminal
