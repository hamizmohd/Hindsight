"""Puts a candidate file in the order of the log, because the gate compares them row by row."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

from ..errors import ContractError
from .columns import Kinds
from .convert import check_output, parts, write
from .read import Reading


@dataclass(frozen=True)
class Aligned:
    rows: int
    moved: int  # rows that were in another place
    extra: int  # decisions that are not in the log


def _ids(files: Sequence[Path], column: str) -> pa.Array:
    found = []
    for table in parts(files, Reading()):
        if column not in table.column_names:
            raise ContractError(f"{files[0].name} has no column '{column}'")
        found.append(table[column].cast(pa.string()).combine_chunks())
    ids = pa.chunked_array(found, pa.string()).combine_chunks()
    if ids.null_count:
        raise ContractError(f"{files[0].name}: column '{column}' has missing values")
    if len(pc.unique(ids)) != len(ids):
        raise ContractError(f"{files[0].name}: column '{column}' contains an id twice")
    return ids


def align(
    logs: Path, candidate: Path, out: Path, column: str = "decision_id", force: bool = False
) -> Aligned:
    """Never fills a gap: a decision that the candidate did not judge is an error."""
    check_output(out, [logs, candidate], force)
    wanted, given = _ids([logs], column), _ids([candidate], column)
    where = pc.index_in(wanted, value_set=given)
    if where.null_count:
        first = wanted.filter(where.is_null())[0].as_py()
        raise ContractError(
            f"{candidate.name} lacks {where.null_count:,} of the log's {len(wanted):,} decisions, "
            f"for example '{first[:60]}'"
        )
    kinds = Kinds([column])
    tables = []
    for table in parts([candidate], Reading()):
        kinds.add(table)
        tables.append(table)
    whole = pa.concat_tables([kinds.convert(t) for t in tables])
    write(out, kinds.schema, iter([whole.take(where)]))
    here = pa.array(range(len(wanted)), pa.int32())
    moved = len(wanted) - int(pc.sum(pc.equal(where, here)).as_py() or 0)
    return Aligned(len(wanted), moved, len(given) - len(wanted))
