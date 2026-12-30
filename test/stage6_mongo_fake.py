"""仅实现会话仓储使用的 Mongo 子集。唯一性来自实际 IndexModel 定义。"""

from collections.abc import Callable, Iterator
from datetime import UTC
from operator import itemgetter
from typing import Any, Self, cast

from bson import BSON
from bson.codec_options import CodecOptions
from pymongo import IndexModel, MongoClient, ReadPreference, WriteConcern
from pymongo.errors import DuplicateKeyError
from pymongo.results import UpdateResult

Row = dict[str, Any]
_CODEC: CodecOptions[Row] = CodecOptions(tz_aware=True, tzinfo=UTC)


def _copy(row: Row) -> Row:
    return BSON.encode(row).decode(codec_options=_CODEC)


def _matches(row: Row, query: Row) -> bool:
    for key, expected in query.items():
        actual = row.get(key)
        if key == "$or":
            if not any(_matches(row, branch) for branch in expected):
                return False
        elif isinstance(expected, dict):
            if set(expected) == {"$exists"}:
                if (key in row) != expected["$exists"]:
                    return False
            elif set(expected) == {"$lt"}:
                if not actual < expected["$lt"]:
                    return False
            elif set(expected) == {"$gt"}:
                if not actual > expected["$gt"]:
                    return False
            else:
                raise AssertionError("不支持的查询运算符")
        elif actual != expected:
            return False
    return True


class Cursor:
    def __init__(self, rows: list[Row]) -> None:
        self.rows = rows
        self.closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.closed = True

    def __iter__(self) -> Iterator[Row]:
        assert not self.closed
        return iter(self.rows)


class Collection:
    def __init__(self) -> None:
        self.codec_options = _CODEC
        self.write_concern = WriteConcern()
        self.rows: dict[str, Row] = {}
        self.indexes: dict[str, Row] = {}
        self.cursors: list[Cursor] = []
        self.before_insert: Callable[[], None] | None = None
        self.before_replace: Callable[[], None] | None = None
        self.after_write: Callable[[], None] | None = None

    def create_indexes(self, indexes: list[IndexModel]) -> None:
        for index in indexes:
            spec = dict(index.document)
            self.indexes[spec["name"]] = spec

    def _check(self, data: Row, *, replacing: bool = False) -> None:
        if not replacing and data["_id"] in self.rows:
            raise DuplicateKeyError("_id")
        for spec in self.indexes.values():
            partial = spec.get("partialFilterExpression", {})
            if not spec.get("unique") or not _matches(data, partial):
                continue
            for row in self.rows.values():
                if replacing and data["_id"] == row["_id"]:
                    continue
                if _matches(row, partial) and all(row[k] == data[k] for k in spec["key"]):
                    raise DuplicateKeyError(spec["name"])

    def _commit(self, data: Row) -> None:
        self.rows[data["_id"]] = _copy(data)
        hook, self.after_write = self.after_write, None
        if hook:
            hook()

    def insert_one(self, data: Row) -> None:
        hook, self.before_insert = self.before_insert, None
        if hook:
            hook()
        self._check(data)
        self._commit(data)

    def replace_one(self, query: Row, data: Row, *, upsert: bool, collation: Row) -> UpdateResult:
        assert upsert is False and collation == {"locale": "simple"}
        hook, self.before_replace = self.before_replace, None
        if hook:
            hook()
        old = self.rows.get(query["_id"])
        matched = old is not None and _matches(old, query)
        if matched:
            assert data["_id"] == query["_id"]
            self._check(data, replacing=True)
            self._commit(data)
        return UpdateResult({"n": int(matched), "nModified": int(matched)}, True)

    def find(
        self, query: Row, *, sort: list[tuple[str, int]] | None, limit: int, collation: Row
    ) -> Cursor:
        assert "user_id" in query and limit > 0 and collation == {"locale": "simple"}
        rows = [row for row in self.rows.values() if _matches(row, query)]
        for key, direction in reversed(sort or []):
            rows.sort(key=itemgetter(key), reverse=direction == -1)
        cursor = Cursor([_copy(row) for row in rows[:limit]])
        self.cursors.append(cursor)
        return cursor

    def find_one(
        self, query: Row, *, sort: list[tuple[str, int]] | None, collation: Row
    ) -> Row | None:
        with self.find(query, sort=sort, limit=1, collation=collation) as cursor:
            return next(iter(cursor), None)


class OfflineMongo:
    """仓储构造只允许取得两个集合，任何文档库访问都会使测试失败。"""

    def __init__(self) -> None:
        self.sessions = Collection()
        self.turns = Collection()
        self.client = cast(MongoClient[Row], self)

    def get_database(self, name: str) -> Self:
        assert name == "offline"
        return self

    def get_collection(self, name: str, *, read_preference: object) -> Collection:
        assert read_preference == ReadPreference.PRIMARY
        return {"sessions": self.sessions, "chat_turns": self.turns}[name]
