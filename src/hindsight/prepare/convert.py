"""Any log in, one clean CSV or Parquet file out.

The input is read at least twice: to learn what every column holds, then to write. Only one part is
in memory at a time, unless the rows have to be sorted.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from ..errors import ContractError
from .columns import NAMES, Kinds
from .read import Reading, files_of, format_of, read
from .shape import Recipe, Shaper
from .vowpal import is_vowpal, read_vowpal

OUTPUTS = (".parquet", ".csv")
MAX_COLUMNS = 2000  # where a limit is set


@dataclass(frozen=True)
class Summary:
    rows: int
    files: int
    columns: dict[str, str]  # name -> "whole", "number", "text" or "empty"
    skipped: dict[str, int]  # reason -> lines


def parts(files: Sequence[Path], how: Reading) -> Iterator[pa.Table]:
    size = 0
    for path in files:
        vowpal = format_of(path) == "json" and is_vowpal(path, how)
        for table in (read_vowpal if vowpal else read)(path, how):
            size += table.nbytes
            if how.limit is not None and (size > how.limit or table.num_columns > MAX_COLUMNS):
                raise ContractError("This log is too large to prepare here. Use 'hindsight import'")
            yield table


def check_output(out: Path, inputs: Sequence[Path], force: bool) -> None:
    if out.suffix.lower() not in OUTPUTS:
        raise ContractError(f"{out.name}: the result must end in .parquet or .csv")
    if any(out.exists() and p.exists() and out.samefile(p) for p in inputs):
        raise ContractError(f"{out.name} is also an input, and would be overwritten")
    if out.exists() and not force:
        raise ContractError(f"{out.name} already exists. Use --force to replace it")


def write(out: Path, schema: pa.Schema, tables: Iterator[pa.Table]) -> int:
    """Write next to the target, then swap, so a failure leaves no half file behind."""
    out.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=out.parent, prefix=f".{out.stem}-", suffix=out.suffix)
    os.close(handle)
    rows = 0
    try:
        make: Any = pq.ParquetWriter if out.suffix.lower() == ".parquet" else pacsv.CSVWriter
        with pa.OSFile(name, "wb") as sink, make(sink, schema) as writer:
            for table in tables:
                writer.write_table(table)
                rows += table.num_rows
        os.replace(name, out)
    except BaseException:
        with suppress(OSError):
            os.unlink(name)
        raise
    return rows


def _sorted(tables: Iterator[pa.Table], column: str) -> Iterator[pa.Table]:
    whole = pa.concat_tables(list(tables))
    if column not in whole.column_names:
        raise ContractError(f"There is no column '{column}' to sort by")
    if whole[column].null_count:
        raise ContractError(f"Column '{column}' has missing values, so it gives no order")
    # Rows with the same value keep the order of the file.
    whole = whole.append_column("", pa.array(range(whole.num_rows), pa.int64()))
    order = pc.sort_indices(whole, sort_keys=[(column, "ascending"), ("", "ascending")])
    yield whole.drop_columns([""]).take(order)


def convert(
    sources: Sequence[Path],
    out: Path,
    recipe: Recipe | None = None,
    *,
    how: Reading | None = None,
    text: Sequence[str] = (),
    sort: str | None = None,
    force: bool = False,
) -> Summary:
    recipe, how = recipe or Recipe(), how or Reading()
    files = files_of(sources)
    check_output(out, files, force)
    shaper, kinds = Shaper(recipe), Kinds(text)
    raw: Kinds | None = None
    if recipe.one_hot:
        # A value must be spelt the same in every part, so the kinds are settled first.
        raw = Kinds()
        for table in parts(files, how):
            raw.add(table)

    def tables() -> Iterator[pa.Table]:
        for table in parts(files, how):
            yield raw.convert(table) if raw else table

    rows = 0
    how.skipped.clear()
    for table in tables():
        kinds.add(shaper.learn(table))
        rows += table.num_rows
    skipped = dict(how.skipped)
    if not rows:
        raise ContractError("There are no rows to convert")
    shaper.check()
    missing = [n for n in text if n not in kinds.found]
    if missing:
        raise ContractError(f"There is no column '{missing[0]}'")
    made = (kinds.convert(shaper.apply(t)) for t in tables())
    written = write(out, kinds.schema, _sorted(made, sort) if sort else made)
    if written != rows:
        raise ContractError("The input changed while it was read. Convert a copy of it")
    return Summary(rows, len(files), {n: NAMES[k] for n, k in kinds.found.items()}, skipped)
