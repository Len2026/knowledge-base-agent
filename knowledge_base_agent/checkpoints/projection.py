"""只投影根图的结构。引用仅在一次执行内有效，不对业务对象调用序列化器。"""

import json
import re
import secrets
import sys
from copy import deepcopy
from dataclasses import fields, is_dataclass
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import ChannelVersions, Checkpoint, CheckpointMetadata
from pydantic import BaseModel

from .scope import Unavailable, require

MAX_REFS = 128
MAX_BYTES = 16 << 20
IDENTITY = {"session_id", "request_id", "user_id"}
COUNTS = {"llm_calls": 2, "tool_calls": 1}
STATE = IDENTITY | {"messages", *COUNTS}
BRANCH = {"branch:to:agent", "branch:to:tools"}
CHANNELS = STATE | BRANCH | {"__start__"}
NODES = {"agent", "tools", "__start__", "__input__"}
PATHS = {f"~__pregel_pull, {node}" for node in NODES - {"__input__"}}
_FIELDS = {
    "v",
    "id",
    "ts",
    "channel_values",
    "channel_versions",
    "versions_seen",
    "updated_channels",
}
_TAG = "kba73-json"
_UUID = re.compile("[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")
_REF = re.compile("r[0-9a-f]{48}")


def identifier(value: Any) -> str:
    require(type(value) is str and _UUID.fullmatch(value) is not None)
    return str(value)


def _number(value: Any, top: int) -> None:
    require(type(value) is int and 0 <= value <= top)


def _versions(mapping: Any) -> None:
    require(type(mapping) is dict and mapping.keys() <= CHANNELS)
    for k, v in mapping.items():
        require(type(k) is str)
        _number(v, 16)


def _structure(cp: dict[str, Any]) -> None:
    require(type(cp) is dict and set(cp) == _FIELDS and all(type(k) is str for k in cp))
    require(type(cp["v"]) is int and cp["v"] == 4)
    identifier(cp["id"])
    ts = cp["ts"]
    require(type(ts) is str and len(ts) <= 32)
    stamp = datetime.fromisoformat(ts)
    require(stamp.tzinfo == UTC and stamp.isoformat() == ts)
    _versions(cp["channel_versions"])
    seen = cp["versions_seen"]
    require(type(seen) is dict and seen.keys() <= NODES)
    for name, versions in seen.items():
        require(type(name) is str)
        _versions(versions)
    updated = cp["updated_channels"]
    require(type(updated) is list and len(updated) <= len(CHANNELS))
    require(all(type(name) is str and name in CHANNELS for name in updated))
    values = cp["channel_values"]
    require(type(values) is dict and values.keys() <= cp["channel_versions"].keys())
    require(all(type(name) is str for name in values))


def metadata(data: CheckpointMetadata) -> CheckpointMetadata:
    require(type(data) is dict and set(data) == {"source", "step", "parents"})
    step = data["step"]
    require(type(step) is int and -1 <= step <= 3)
    require(type(data["parents"]) is dict and not data["parents"])
    source = data["source"]
    require(type(source) is str and source == ("input" if step == -1 else "loop"))
    return {"step": step, "source": source, "parents": {}}


def _atom(value: Any) -> None:
    if value is None:
        return
    if type(value) is int:
        _number(value, 2)
    else:
        require(type(value) is str and _REF.fullmatch(value) is not None)


class BoundaryJSON:
    """唯一编码，拒绝扩展类型、重复键、未知字段及非规范 JSON。"""

    def dumps_typed(self, obj: Any) -> tuple[str, bytes]:
        if type(obj) is dict:
            _structure(obj)
            for name, v in obj["channel_values"].items():
                if name in COUNTS:
                    _number(v, COUNTS[name])
                elif name in BRANCH:
                    require(v is None)
                else:
                    require(type(v) is str)
                    _atom(v)
        else:
            _atom(obj)
        data = json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False).encode(
            "ascii"
        )
        require(len(data) <= 8192)
        return _TAG, data

    def loads_typed(self, data: tuple[str, bytes]) -> Any:
        tag, raw = data
        require(tag == _TAG and type(raw) is bytes and 0 < len(raw) <= 8192)
        value = json.loads(raw.decode("ascii"))
        require(self.dumps_typed(value) == data)
        return value


def _size(value: Any, seen: set[int], depth: int = 0) -> int:
    """按对象图计算缓存占用，包含消息元数据、slots 证据以及异常参数。"""
    require(depth <= 32 and len(seen) <= 100000)
    if id(value) in seen:
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    parts: tuple[Any, ...]
    if isinstance(value, BaseModel):
        parts = (
            vars(value),
            value.__pydantic_extra__,
            value.__pydantic_private__,
            value.__pydantic_fields_set__,
        )
    elif is_dataclass(value) and not isinstance(value, type):
        parts = tuple(getattr(value, f.name) for f in fields(value))
    elif isinstance(value, BaseException):
        parts = (value.args, vars(value))
    elif type(value) is dict:
        parts = (*value.keys(), *value.values())
    elif type(value) in (list, tuple, set, frozenset):
        parts = tuple(value)
    elif value is None or type(value) in (int, str, bool, float, bytes):
        return size
    else:
        raise Unavailable()
    return size + sum(_size(v, seen, depth + 1) for v in parts)


class Vault:
    """绑定轮次及写入位置。保留隔离副本，恢复时再复制，不改写 LangGraph 的运行态。"""

    def __init__(self) -> None:
        self.objects: dict[str, tuple[tuple[Any, ...], Any]] = {}
        self.size = 0

    def clear(self) -> None:
        self.objects.clear()
        self.size = 0

    def project(self, location: tuple[Any, ...], name: str, value: Any) -> Any:
        require(type(name) is str)
        if name in BRANCH:
            require(value is None)
            return None
        if name in COUNTS:
            _number(value, COUNTS[name])
            return value
        if name == "__start__":
            require(type(value) is dict and set(value) == STATE)
            for k in IDENTITY:
                require(type(value[k]) is str and bool(value[k]))
            for k in COUNTS:
                _number(value[k], 0)
        if name in ("messages", "__start__"):
            items = value if name == "messages" else value["messages"]
            require(type(items) is list and 1 <= len(items) <= 17)
            require(
                all(type(m) in (AIMessage, HumanMessage, SystemMessage, ToolMessage) for m in items)
            )
        elif name in IDENTITY:
            require(type(value) is str and bool(value))
        elif name == "__error__":
            require(isinstance(value, BaseException))
        else:
            raise Unavailable()
        require(len(self.objects) < MAX_REFS)
        self.size += _size(value, set())
        require(self.size <= MAX_BYTES)
        key = "r" + secrets.token_hex(24)
        require(key not in self.objects)
        self.objects[key] = (location + (name,), deepcopy(value))
        return key

    def restore(self, location: tuple[Any, ...], name: str, value: Any) -> Any:
        if name in BRANCH or name in COUNTS:
            return self.project(location, name, value)
        require(type(value) is str and value in self.objects)
        position, obj = self.objects[value]
        require(position == location + (name,))
        return deepcopy(obj)

    def snapshot(self, cp: Checkpoint, versions: ChannelVersions) -> Checkpoint:
        _structure(dict(cp))
        _versions(versions)
        require(all(cp["channel_versions"].get(k) == v for k, v in versions.items()))
        values = {k: self.project((cp["id"],), k, v) for k, v in cp["channel_values"].items()}
        return {**cp, "channel_values": values}
