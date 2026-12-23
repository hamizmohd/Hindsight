"""Says what a log holds, so that a person can decide how to turn it into numbers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from ..errors import ContractError
from .columns import NAMES, Kind, Kinds
from .convert import parts
from .read import Reading, format_of, tables_of
from .shape import MAX_VALUES, NO, YES

EXAMPLES = 3
SHOWN = 60  # characters of one example


class _Column:
    """What a person needs to see of one column."""

    def __init__(self) -> None:
        self.values: set[str] = set()
        self.examples: list[str] = []
        self.missing = 0
        self.words = True  # only yes and no, in some spelling
        self.chance = True  # only numbers from 0 to 1

    def add(self, column: pa.ChunkedArray) -> None:
        self.missing += column.null_count
        column = column.drop_null()
        if not len(column):
            return
        text = column.cast(pa.string())
        if len(self.values) <= MAX_VALUES or self.words:
            found = pc.unique(text).to_pylist()
            self.words = self.words and all(v.strip().lower() in YES + NO for v in found)
            for value in found[: MAX_VALUES + 1]:
                if len(self.examples) < EXAMPLES and value not in self.values:
                    self.examples.append(value[:SHOWN])
                self.values.add(value)
        if self.chance:
            try:
                span = pc.min_max(text.cast(pa.float64())).as_py()
                self.chance = 0 <= span["min"] <= span["max"] <= 1
            except pa.ArrowInvalid:
                self.chance = False


def _groups(columns: dict[str, _Column]) -> list[str]:
    """Names such as `p` in p.a and p.b, whose parts could be the probabilities of the actions."""
    inside: dict[str, list[_Column]] = {}
    for name, column in columns.items():
        prefix, dot, action = name.rpartition(".")
        if prefix and dot and action:
            inside.setdefault(prefix, []).append(column)
    return [n for n, found in inside.items() if len(found) > 1 and all(c.chance for c in found)]


def inspect(files: Sequence[Path], how: Reading) -> dict[str, Any]:
    if how.table is None:
        for path in files:
            if format_of(path) == "sqlite" and len(tables := tables_of(path, how)) > 1:
                return {"tables": tables}
    kinds, columns, rows = Kinds(), dict[str, _Column](), 0
    for table in parts(files, how):
        kinds.add(table)
        for name in table.column_names:
            seen = columns.get(name)
            if seen is None:
                seen = columns[name] = _Column()
                seen.missing = rows  # it was absent from everything before
            seen.add(table[name])
        rows += table.num_rows
        for name in columns.keys() - set(table.column_names):
            columns[name].missing += table.num_rows
    if not rows:
        raise ContractError("There are no rows in this file")
    found = kinds.found
    return {
        "tables": [],
        "rows": rows,
        "skipped": dict(how.skipped),
        "damaged": how.damaged,
        "probabilities": _groups(columns),
        "columns": [
            {
                "name": name,
                "kind": NAMES[found[name]],
                "examples": c.examples,
                "missing": c.missing,
                "values": len(c.values) if len(c.values) <= MAX_VALUES else None,
                "chance": found[name] in (Kind.WHOLE, Kind.NUMBER) and c.chance,
                "yes_no": found[name] is Kind.TEXT and c.words,
            }
            for name, c in columns.items()
        ],
    }
