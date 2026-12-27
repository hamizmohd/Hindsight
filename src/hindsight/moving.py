"""Copy all of Hindsight's data to another database, whole or not at all.

The copy keeps every number, so the audit chain stays the same down to its last hash. Before it is
saved, it is read back and compared with the original.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import closing
from itertools import islice
from pathlib import Path
from typing import Any

from .database import VERSION, Database, Engine, by_seq, engine_of
from .errors import ContractError
from .store import Conflict, NotFound, canonical, check

# A table comes after those it refers to. Tables without a `seq` say how to put them in order:
# where the order of insertion counts, by it.
TABLES: dict[str, str | None] = {
    "projects": "slug",
    "keys": "rowid",
    "people": "rowid",
    "sessions": "id",
    "events": None,
    "evaluations": None,
    "approvals": "rowid",
    "policies": "rowid",
    "rollouts": None,
    "rollout_history": None,
    "observations": "rollout_id, key",
    "router_reports": "rollout_id, router",
    "fallbacks": "rollout_id, stage",
    "derived_logs": "fingerprint",
    "alert_position": "id",
    "rechecks": None,
    "recheck_batches": "recheck_id, batch",
}


def _size(table: str) -> int:
    return 50 if table == "evaluations" else 1000  # reports are large


def _rows(db: Database, table: str) -> Iterator[dict[str, Any]]:
    select, order = f"SELECT * FROM {table}", TABLES[table]  # noqa: S608 - names from above
    found = (
        by_seq(db, select, _size(table))
        if order is None
        else db.execute(f"{select} ORDER BY {order}")
    )
    for row in found:
        values = dict(row)
        values.pop("rowid", None)  # only PostgreSQL shows it, and numbers the copy itself
        yield values


def _transfer(old: Database, new: Database, table: str) -> tuple[int, str]:
    """Returns how many rows there were, and a digest of all their values."""
    count, digest = 0, hashlib.sha256()
    rows, size = _rows(old, table), _size(table)
    while some := list(islice(rows, size)):
        names = list(some[0])
        marks = ", ".join("?" * len(names))
        new.executemany(
            f"INSERT INTO {table} ({', '.join(names)}) VALUES ({marks})",  # noqa: S608
            [tuple(row.values()) for row in some],
        )
        for row in some:
            digest.update(canonical(row).encode())
        count += len(some)
    return count, digest.hexdigest()


def _digest(db: Database, table: str) -> tuple[int, str]:
    count, digest = 0, hashlib.sha256()
    for row in _rows(db, table):
        digest.update(canonical(row).encode())
        count += 1
    return count, digest.hexdigest()


def _ready(source: Engine, target: Engine) -> None:
    if not source.exists():
        raise NotFound(f"No Hindsight data at {source.name}")
    with source.reading() as db:
        version = source.version(db)
    if version == 0:
        raise NotFound(f"No Hindsight data at {source.name}")
    if version > VERSION:
        raise ContractError(f"{source.name} was written by a newer Hindsight. Upgrade this one.")
    if version < VERSION:
        raise ContractError(
            f"{source.name} is from an older Hindsight. Copy the file as a backup, then run "
            "'hindsight audit verify --db' on it once. That brings it up to date."
        )
    target.prepare()
    with target.reading() as db:
        if target.version(db):
            raise Conflict(f"{target.name} already holds Hindsight data. Choose an empty place.")


def copy(source: Path | str, target: Path | str) -> dict[str, int]:
    """Returns the number of rows in each table. The source is only read."""
    old, new = engine_of(source), engine_of(target)
    try:
        _ready(old, new)
        # A server that is still running would go on writing to the original.
        with closing(old.claim_server()), closing(new.claim_server()):
            return _copy(old, new)
    finally:
        old.close()
        new.close()


def _copy(old: Engine, new: Engine) -> dict[str, int]:
    counts = {}
    with old.reading() as source, new.writing() as target:
        before = check(old, source)
        if not before["ok"]:
            raise ContractError(
                f"The original is not intact, so it was not copied. {before['message']}"
            )
        if new.version(target):
            raise Conflict(f"{new.name} already holds Hindsight data. Choose an empty place.")
        for statement in new.statements(0):
            target.execute(statement)
        given = {table: _transfer(source, target, table) for table in TABLES}
        new.continue_numbers(target)
        new.set_version(target)
        for table, seen in given.items():
            if _digest(target, table) != seen:
                raise ContractError(f"The copy of '{table}' differs. Nothing was saved.")
            counts[table] = seen[0]
        after = check(new, target)
        if not after["ok"] or after["head"] != before["head"]:
            raise ContractError(f"The copy is not intact. Nothing was saved. {after['message']}")
    return counts
