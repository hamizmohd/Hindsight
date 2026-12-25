"""Decides what each column holds: whole numbers, numbers or text.

One look at the first rows is not enough. A column can hold numbers for a million rows and then a
word, so the kind follows from every value.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from enum import IntEnum
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from ..errors import ContractError

# "007" and "1e400" stay text: turning them into numbers would change what they say.
WHOLE = r"^-?(0|[1-9][0-9]{0,17})$"
DECIMAL = r"^-?(0|[1-9][0-9]*)?(\.[0-9]+)?([eE][+-]?[0-9]{1,2})?$"
STARTS = r"^-?\.?[0-9]"  # the pattern above also allows an empty number
EXACT = 2**53  # larger whole numbers change when stored as decimals


class Kind(IntEnum):
    EMPTY = 0
    WHOLE = 1
    NUMBER = 2
    TEXT = 3


NAMES = {Kind.WHOLE: "whole", Kind.NUMBER: "number", Kind.TEXT: "text", Kind.EMPTY: "empty"}
ARROW = {
    Kind.EMPTY: pa.string(),
    Kind.WHOLE: pa.int64(),
    Kind.NUMBER: pa.float64(),
    Kind.TEXT: pa.string(),
}


def _every(mask: pa.Array) -> bool:
    return bool(pc.all(mask, skip_nulls=True).as_py())


def _kind(column: pa.ChunkedArray, name: str) -> Kind:
    kind = column.type
    if column.null_count == len(column):
        return Kind.EMPTY
    if pa.types.is_dictionary(kind):
        kind = kind.value_type
        column = column.cast(kind)
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        if _every(pc.match_substring_regex(column, WHOLE)):
            return Kind.WHOLE
        looks = pc.and_(
            pc.match_substring_regex(column, DECIMAL), pc.match_substring_regex(column, STARTS)
        )
        return Kind.NUMBER if _every(looks) else Kind.TEXT
    if pa.types.is_boolean(kind) or (pa.types.is_integer(kind) and kind != pa.uint64()):
        return Kind.WHOLE
    if pa.types.is_floating(kind):
        return Kind.NUMBER
    if pa.types.is_decimal(kind) or kind == pa.uint64():
        return Kind.NUMBER
    if pa.types.is_temporal(kind):
        return Kind.TEXT
    raise ContractError(f"Column '{name}' holds {kind}, which cannot become a number or text")


class Kinds:
    """Learns the kind of every column from a whole stream, then converts the stream to it."""

    def __init__(self, text: Sequence[str] = ()):
        self._found: dict[str, Kind] = {}
        self._large: set[str] = set()
        self._text = set(text)

    def add(self, table: pa.Table) -> None:
        for name in table.column_names:
            column = table.column(name)
            kind = Kind.TEXT if name in self._text else _kind(column, name)
            self._found[name] = max(kind, self._found.get(name, Kind.EMPTY))
            if kind is Kind.WHOLE:
                span = pc.min_max(column.cast(pa.int64())).as_py()
                if max(-span["min"], span["max"]) > EXACT:
                    self._large.add(name)

    @property
    def found(self) -> dict[str, Kind]:
        # An id such as 9007199254740993 next to a decimal has no exact number to become.
        return {
            n: Kind.TEXT if k is Kind.NUMBER and n in self._large else k
            for n, k in self._found.items()
        }

    @property
    def schema(self) -> pa.Schema:
        return pa.schema([(n, ARROW[k]) for n, k in self.found.items()])

    def convert(self, table: pa.Table) -> pa.Table:
        """The same rows with every known column, in one fixed order and type."""
        arrays = []
        for name, kind in self.found.items():
            if name in table.column_names:
                column = table.column(name)
                if pa.types.is_boolean(column.type) and kind is not Kind.TEXT:
                    column = column.cast(pa.int64())
                arrays.append(column.cast(ARROW[kind]))
            else:
                arrays.append(pa.chunked_array([pa.nulls(table.num_rows, ARROW[kind])]))
        return pa.table(arrays, schema=self.schema)


def _array(values: Sequence[Any]) -> pa.Array:
    """One column of Python values. Mixed values become text, never an error."""
    present = [v for v in values if v is not None]
    if all(isinstance(v, int) for v in present):  # bool is an int
        try:
            return pa.array([None if v is None else int(v) for v in values], pa.int64())
        except OverflowError:
            pass
    elif all(isinstance(v, int | float) for v in present) and all(
        isinstance(v, float) or abs(v) <= EXACT for v in present
    ):
        return pa.array([None if v is None else float(v) for v in values], pa.float64())
    return pa.array(
        [v if v is None or isinstance(v, str) else json.dumps(v) for v in values], pa.string()
    )


def table_of(rows: Sequence[Mapping[str, Any]]) -> pa.Table:
    """Rows that may have different fields, as one table. A missing field is an empty value."""
    names = dict.fromkeys(name for row in rows for name in row)
    return pa.table({n: _array([row.get(n) for row in rows]) for n in names})
