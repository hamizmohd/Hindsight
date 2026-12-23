"""Changes columns on the way through: names, probabilities, yes/no, and text as numbers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import pyarrow as pa
import pyarrow.compute as pc

from ..data import PROB_PREFIX
from ..errors import ContractError

MAX_VALUES = 50  # of one text column that becomes numbers
YES, NO = ("yes", "true", "y", "t", "1", "1.0"), ("no", "false", "n", "f", "0", "0.0")


@dataclass(frozen=True)
class Recipe:
    rename: Mapping[str, str] = field(default_factory=dict)  # old name -> new name
    probabilities: str | None = None  # "p" turns p.a and p.b into p_a and p_b
    yes_no: Sequence[str] = ()
    one_hot: Sequence[str] = ()  # text becomes one 0/1 column per value
    only: Sequence[str] = ()  # keep these, and the probabilities
    drop: Sequence[str] = ()  # leave these out first, so that their names are free again


class Shaper:
    """Applies a recipe to a stream. `learn` has to see all of it before `apply`."""

    def __init__(self, recipe: Recipe):
        self.recipe = recipe
        self.values: dict[str, set[str]] = {n: set() for n in recipe.one_hot}
        self._seen: set[str] = set()
        self._dropped: set[str] = set()

    def _start(self, table: pa.Table) -> pa.Table:
        r = self.recipe
        unwanted = [n for n in r.drop if n in table.column_names]
        self._dropped.update(unwanted)
        table = table.drop_columns(unwanted)
        inside = f"{r.probabilities}." if r.probabilities else None
        names = []
        for name in table.column_names:
            if inside and name.startswith(inside):
                name = PROB_PREFIX + name[len(inside) :]
            names.append(r.rename.get(name, name))
        twice = {n for n in names if names.count(n) > 1}
        if twice:
            raise ContractError(f"Two columns would both be called '{min(twice)}'")
        table = table.rename_columns(names)
        for name in r.yes_no:
            if name in names:
                table = table.set_column(names.index(name), name, _one_or_zero(table[name], name))
        return table

    def learn(self, table: pa.Table) -> pa.Table:
        table = self._start(table)
        self._seen.update(table.column_names)
        for name, found in self.values.items():
            if name in table.column_names:
                column = table[name].cast(pa.string())
                found.update(v for v in pc.unique(column).to_pylist() if v is not None)
                if len(found) > MAX_VALUES:
                    raise ContractError(
                        f"Column '{name}' has over {MAX_VALUES} different values, too many to "
                        "turn into numbers. Group them first"
                    )
        return self._finish(table)

    def apply(self, table: pa.Table) -> pa.Table:
        return self._finish(self._start(table))

    def check(self) -> None:
        """After learning: a misspelt column must not pass silently."""
        r = self.recipe
        for name in r.drop:
            if name not in self._dropped:
                raise ContractError(f"There is no column '{name}'")
        for name in (*r.rename.values(), *r.yes_no, *r.one_hot, *r.only):
            if name not in self._seen:
                raise ContractError(f"There is no column '{_before(name, r.rename)}'")
        if r.probabilities and not any(n.startswith(PROB_PREFIX) for n in self._seen):
            raise ContractError(f"There are no probabilities inside '{r.probabilities}'")

    def _finish(self, table: pa.Table) -> pa.Table:
        made = set()
        for name, found in self.values.items():
            if name not in table.column_names:
                continue
            column = table[name].cast(pa.string())
            for value in sorted(found):
                flag = pc.fill_null(pc.equal(column, value), False).cast(pa.int64())
                table = table.append_column(f"{name}={value}", flag)
                made.add(f"{name}={value}")
        r = self.recipe
        if r.probabilities:  # an action the model did not list has no chance of being chosen
            for i, name in enumerate(table.column_names):
                if name.startswith(PROB_PREFIX):
                    column = table[name]
                    if pa.types.is_null(column.type):
                        column = column.cast(pa.int64())
                    zero = "0" if pa.types.is_string(column.type) else 0
                    table = table.set_column(i, name, pc.fill_null(column, zero))
        if r.only:
            keep = [
                n
                for n in table.column_names
                if n in r.only or n in made or (r.probabilities and n.startswith(PROB_PREFIX))
            ]
            table = table.select(keep)
        return table


def _before(name: str, rename: Mapping[str, str]) -> str:
    return next((old for old, new in rename.items() if new == name), name)


def _one_or_zero(column: pa.ChunkedArray, name: str) -> pa.ChunkedArray:
    if pa.types.is_boolean(column.type):
        return column.cast(pa.int64())
    words = pc.utf8_lower(pc.utf8_trim_whitespace(column.cast(pa.string())))
    yes, no = (pc.is_in(words, value_set=pa.array(v)) for v in (YES, NO))
    other = pc.and_(pc.is_valid(words), pc.invert(pc.or_(yes, no)))
    if pc.any(other).as_py():
        value = words.filter(other)[0].as_py()
        raise ContractError(f"Column '{name}' must hold yes or no, but contains '{value[:60]}'")
    return pc.if_else(pc.is_valid(words), yes.cast(pa.int64()), pa.scalar(None, pa.int64()))
