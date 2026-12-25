"""Reads logs in the formats people really have, one part at a time."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from ..errors import ContractError
from .columns import table_of

PART = 20_000  # rows held at once
LINE = 64 << 20  # bytes of one line
SEPARATORS = {",": "commas", ";": "semicolons", "\t": "tabs", "|": "bars"}
FORMATS = {
    ".csv": "csv",
    ".tsv": "csv",
    ".txt": "csv",
    ".parquet": "parquet",
    ".json": "json",
    ".jsonl": "json",
    ".ndjson": "json",
    ".log": "json",
    ".db": "sqlite",
    ".sqlite": "sqlite",
    ".sqlite3": "sqlite",
}
PACKED = {".gz", ".bz2", ".zst"}


@dataclass
class Reading:
    """How to read, and what was left out on the way. Nothing is dropped without being counted."""

    encoding: str = "utf-8"
    table: str | None = None  # SQLite
    skip_bad: bool = False
    skipped: Counter[str] = field(default_factory=Counter)
    damaged: int = 0  # of the lines left out, those that could not be read
    views: bool = True  # a view runs code from the file, so not in a file from somebody else
    limit: int | None = None  # bytes once unpacked: a small file can hold a huge one

    def bad(self, path: Path, line: int, why: str) -> None:
        if not self.skip_bad:
            raise ContractError(f"{path.name}, line {line}: {why}")
        self.skipped[why] += 1
        self.damaged += 1


def format_of(path: Path) -> str:
    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] in PACKED:
        suffixes.pop()
        if suffixes and FORMATS.get(suffixes[-1]) in {"parquet", "sqlite"}:
            raise ContractError(f"{path.name}: unpack this file first")
    found = FORMATS.get(suffixes[-1]) if suffixes else None
    if found is None:
        raise ContractError(
            f"{path.name}: use CSV, TSV, JSON lines, Parquet or SQLite, with the usual file ending"
        )
    return found


def files_of(sources: Sequence[Path]) -> list[Path]:
    """Every file named, and every readable file of every folder named, in name order."""
    out: list[Path] = []
    for source in sources:
        if source.is_dir():
            inside = sorted(p for p in source.iterdir() if p.is_file() and _known(p))
            if not inside:
                raise ContractError(f"{source.name}: this folder has no file that can be read")
            out += inside
        elif source.is_file():
            out.append(source)
        else:
            raise ContractError(f"{source} does not exist")
    return out


def _known(path: Path) -> bool:
    try:
        return bool(format_of(path)) and not path.name.startswith(".")
    except ContractError:
        return False


def _separator(header: str) -> str:
    quoted, counts = False, dict.fromkeys(SEPARATORS, 0)
    for char in header:
        if char == '"':
            quoted = not quoted
        elif char in counts and not quoted:
            counts[char] += 1
    return max(counts, key=lambda s: counts[s])


def _csv(path: Path, how: Reading) -> Iterator[pa.Table]:
    with pa.input_stream(path, compression="detect") as stream:
        head = stream.read(1 << 16)
    try:
        header = head.decode(how.encoding, errors="ignore").splitlines()[0]
    except (LookupError, IndexError) as exc:
        reason = "is empty" if isinstance(exc, IndexError) else f"unknown encoding {how.encoding}"
        raise ContractError(f"{path.name}: {reason}") from exc
    parse = pacsv.ParseOptions(delimiter=_separator(header), newlines_in_values=True)
    read = pacsv.ReadOptions(encoding=how.encoding, block_size=4 << 20)

    def open_with(convert: pacsv.ConvertOptions | None) -> Any:
        stream = pa.input_stream(path, compression="detect")
        return pacsv.open_csv(
            stream, read_options=read, parse_options=parse, convert_options=convert
        )

    with open_with(None) as reader:
        names = reader.schema.names
    if len(set(names)) != len(names):
        raise ContractError(f"{path.name}: a column name appears twice")
    # Everything arrives as text, so that no value is changed before its column is understood.
    as_text = pacsv.ConvertOptions(
        column_types={n: pa.string() for n in names}, strings_can_be_null=True, null_values=[""]
    )
    with open_with(as_text) as reader:
        for batch in reader:
            yield pa.table(batch)


def _parquet(path: Path, how: Reading) -> Iterator[pa.Table]:
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=PART):
            yield pa.table(batch)


def flat(value: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """{"user": {"age": 3}} becomes {"user.age": 3}."""
    out: dict[str, Any] = {}
    for key, inner in value.items():
        if isinstance(inner, Mapping):
            out.update(flat(inner, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = inner
    return out


def json_objects(path: Path, how: Reading) -> Iterator[tuple[int, dict[str, Any]]]:
    """Every line of a JSON lines file with its number."""
    with pa.input_stream(path, compression="detect") as stream:
        for number, line in enumerate(_lines(stream), 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line.decode(how.encoding))
            except (ValueError, RecursionError):
                how.bad(path, number, "this line is not complete JSON")
                continue
            if not isinstance(value, dict):
                how.bad(path, number, "each line must be one JSON object")
                continue
            yield number, value


def _lines(stream: Any) -> Iterator[bytes]:
    rest = b""
    while block := stream.read(1 << 20):
        *whole, rest = (rest + block).split(b"\n")
        yield from whole
        if len(rest) > LINE:
            raise ContractError(f"A line is longer than {LINE >> 20} MB. Write one record per line")
    if rest:
        yield rest


def _json(path: Path, how: Reading) -> Iterator[pa.Table]:
    rows = (flat(value) for _, value in json_objects(path, how))
    while part := list(islice(rows, PART)):
        yield table_of(part)


def _tables(db: sqlite3.Connection, how: Reading) -> list[str]:
    query = "SELECT name, type FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
    kinds = {"table", "view"} if how.views else {"table"}
    return sorted(name for name, kind in db.execute(query) if kind in kinds)


def tables_of(path: Path, how: Reading) -> list[str]:
    """What a SQLite file offers to read."""
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            return _tables(db, how)
    except sqlite3.Error as exc:
        raise ContractError(f"Cannot read {path.name}: {exc}") from exc


def _sqlite(path: Path, how: Reading) -> Iterator[pa.Table]:
    # Read-only, so that a log in use by a live service is safe.
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        tables = _tables(db, how)
        table = how.table or (tables[0] if len(tables) == 1 else None)
        if not tables:
            raise ContractError(f"{path.name} holds no table")
        if table is None or table not in tables:
            choices = ", ".join(tables[:20])
            raise ContractError(f"{path.name}: name one table with --table: {choices}")
        quoted = '"' + table.replace('"', '""') + '"'
        cursor = db.execute(f"SELECT * FROM {quoted}")  # noqa: S608 - a known name, quoted
        names = [c[0] for c in cursor.description]
        while rows := cursor.fetchmany(PART):
            if any(isinstance(v, bytes) for row in rows for v in row):
                raise ContractError(f"{path.name}: table {table} holds binary data")
            yield table_of([dict(zip(names, row, strict=True)) for row in rows])


READERS: dict[str, Callable[[Path, Reading], Iterator[pa.Table]]] = {
    "csv": _csv,
    "parquet": _parquet,
    "json": _json,
    "sqlite": _sqlite,
}


def read(path: Path, how: Reading) -> Iterator[pa.Table]:
    """The rows of one file, in order."""
    try:
        yield from READERS[format_of(path)](path, how)
    except (pa.ArrowException, sqlite3.Error, OSError, UnicodeError) as exc:
        if "invalid UTF8" in str(exc):
            raise ContractError(f"{path.name} is not UTF-8 text. Give its encoding") from exc
        raise ContractError(f"Cannot read {path.name}: {exc}") from exc
