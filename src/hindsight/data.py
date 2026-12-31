"""Streaming, validated access to logged decisions and candidate probabilities."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .config import CROSS, ReleasePolicy
from .errors import ContractError

Float = npt.NDArray[np.float64]
Int = npt.NDArray[np.int64]
Hash = npt.NDArray[np.uint64]
PROB_PREFIX = "p_"
MAX_ACTIONS = 1000
MAX_ROWS = 50_000_000
MAX_CELLS = 8_000_000  # rows x actions x metrics held at once (64 MB)
MAX_SEGMENT_VALUES = 100_000  # distinct values per segment column; more is an identifier
MISSING = "(missing)"
MAX_TEXT = 1000  # bytes in one id, action or segment value


@dataclass(frozen=True)
class Batch:
    features: Float  # n x d, without intercept
    action: Int  # n, index into actions
    propensity: Float  # n, probability the logging policy gave the taken action
    outcomes: Float  # n x metrics, raw units
    candidate: Float  # n x K, candidate policy's probability for every action
    unit: Hash  # n, stable hash of the independent unit (a user, or the decision itself)
    segments: Int | None = None  # n x segment columns, codes into segment_values
    # Per column, the names behind the codes. It may grow from batch to batch, but a code never
    # changes its meaning.
    segment_values: tuple[Sequence[str], ...] = ()
    split_id: Hash | None = None  # stable decision IDs for replication without clusters


class Source(Protocol):
    """A re-iterable stream. The engine makes two passes and never holds all rows."""

    @property
    def actions(self) -> tuple[str, ...]: ...

    @property
    def clustered(self) -> bool: ...

    def batches(self) -> Iterator[Batch]: ...


def hash_ints(values: npt.NDArray[Any]) -> Hash:
    """SplitMix64: a fast, stable integer hash."""
    x = values.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    out: Hash = x ^ (x >> np.uint64(31))
    return out


def hash_strings(values: pa.Array) -> Hash:
    encoded = values.dictionary_encode()
    hashed = np.fromiter(
        (
            int.from_bytes(hashlib.blake2b(str(v).encode(), digest_size=8).digest(), "little")
            for v in encoded.dictionary.to_pylist()
        ),
        dtype=np.uint64,
        count=len(encoded.dictionary),
    )
    out: Hash = hashed[encoded.indices.to_numpy()]
    return out


@dataclass(frozen=True)
class ArraySource:
    """In-memory source, used by simulations and tests."""

    data: Batch
    clustered: bool = False
    batch_rows: int = 16_384

    @property
    def actions(self) -> tuple[str, ...]:
        return tuple(str(i) for i in range(self.data.candidate.shape[1]))

    def batches(self) -> Iterator[Batch]:
        d = self.data
        for start in range(0, len(d.action), self.batch_rows):
            s = slice(start, start + self.batch_rows)
            yield Batch(
                d.features[s],
                d.action[s],
                d.propensity[s],
                d.outcomes[s],
                d.candidate[s],
                d.unit[s],
                None if d.segments is None else d.segments[s],
                d.segment_values,
                None if d.split_id is None else d.split_id[s],
            )


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _columns_of(path: Path) -> list[str]:
    try:
        if path.suffix.lower() == ".parquet":
            names = list(pq.read_schema(path).names)
        elif path.suffix.lower() == ".csv":
            with pacsv.open_csv(path) as reader:
                names = list(reader.schema.names)
        else:
            raise ContractError(
                f"{path.name}: use a .csv or .parquet file. 'hindsight import' reads JSON lines, "
                "SQLite and others"
            )
    except (pa.ArrowException, OSError) as exc:
        raise ContractError(f"Cannot read {path.name}: {exc}") from exc
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ContractError(f"{path.name}: duplicate columns {duplicates[:5]}")
    return names


def _missing(what: str, missing: Sequence[str], present: Sequence[str]) -> ContractError:
    """Say what is absent and what is there, because the cause is usually a different spelling."""
    text = f"{what} is missing columns: {', '.join(missing)}."
    if len(present) == 1 and ";" in present[0]:
        return ContractError(f"{text} It uses semicolons; save it as a CSV with commas.")
    close = {n: get_close_matches(n, present, 1, 0.75) for n in missing}
    hints = [f"'{found[0]}' for '{n}'" for n, found in close.items() if found]
    if hints:
        text += f" Did you mean {', '.join(hints)}?"
    shown = ", ".join(n[:60] for n in present[:12])
    return ContractError(f"{text} Found: {shown}{', …' if len(present) > 12 else ''}")


def _refuse_long(column: pa.Array, name: str, path: Path) -> None:
    values = column.dictionary if pa.types.is_dictionary(column.type) else column
    if pa.types.is_binary(values.type) or pa.types.is_large_binary(values.type):
        raise ContractError(f"{path.name}: column '{name}' holds raw bytes. Store it as text.")
    if (pa.types.is_string(values.type) or pa.types.is_large_string(values.type)) and len(values):
        longest = pc.max(pc.binary_length(values)).as_py() or 0
        if longest > MAX_TEXT:
            raise ContractError(f"{path.name}: column '{name}' has text over {MAX_TEXT} bytes")


def _read(path: Path, types: dict[str, pa.DataType]) -> Iterator[pa.RecordBatch]:
    """Yield record batches holding exactly the requested columns, cast to fixed types."""
    names = list(types)
    schema = pa.schema(list(types.items()))
    try:
        if path.suffix.lower() == ".parquet":
            text = [n for n in names if pa.types.is_string(types[n])]
            stored = {f.name: f.type for f in pq.read_schema(path)}
            plain = []
            for n in text:
                kind = stored.get(n, pa.null())
                _refuse_long(pa.nulls(0, kind), n, path)  # raw bytes
                if pa.types.is_string(kind) or pa.types.is_large_string(kind):
                    plain.append(n)
            # Dictionaries stay small in memory even if a tiny file repeats a huge text.
            with pq.ParquetFile(path, read_dictionary=plain) as parquet:
                if parquet.metadata.num_rows > MAX_ROWS:
                    raise ContractError(f"{path.name} has more than {MAX_ROWS:,} rows")
                for batch in parquet.iter_batches(batch_size=16_384, columns=names):
                    for n in text:
                        _refuse_long(batch.column(n), n, path)
                    arrays = [pc.cast(batch.column(n), types[n]) for n in names]
                    yield pa.record_batch(arrays, schema=schema)
        else:
            options = pacsv.ConvertOptions(
                column_types=types,
                include_columns=names,
                strings_can_be_null=True,
                null_values=[""],  # the default list also swallows text such as "NA" (Namibia)
            )
            read = pacsv.ReadOptions(block_size=4 << 20)
            with pacsv.open_csv(path, read_options=read, convert_options=options) as reader:
                rows = 0
                for batch in reader:
                    rows += batch.num_rows
                    if rows > MAX_ROWS:
                        raise ContractError(f"{path.name} has more than {MAX_ROWS:,} rows")
                    for n in names:
                        if pa.types.is_string(types[n]):
                            _refuse_long(batch.column(n), n, path)
                    yield batch
    except (pa.ArrowException, OSError) as exc:
        wrong = _CONVERSION.search(str(exc))
        if wrong:
            raise ContractError(
                f"{path.name}: this column must hold numbers, but contains '{wrong['value'][:60]}' "
                f"({str(exc)[:80].split(':')[0]}). Write yes/no as 1/0 and decimals with a point"
            ) from exc
        raise ContractError(f"Cannot read {path.name}: {exc}") from exc


# Arrow: "In CSV column #3: CSV conversion error to double: invalid value 'false'"
_CONVERSION = re.compile(r"conversion error to double: invalid value '(?P<value>.*?)'", re.S)


def log_fingerprint(path: Path, policy: ReleasePolicy) -> str:
    """Identify a log by its decisions, not its bytes.

    Converting CSV to Parquet, reordering rows, adding a column or refreshing late outcomes must
    not reset the candidate budget. Someone determined still can, for example by dropping rows.
    """
    c = policy.columns
    types = {c.id: pa.string(), c.action: pa.string(), c.propensity: pa.float64()}
    return fingerprint_rows(path, types, "log")


def _text_hashes(column: pa.Array) -> Hash:
    """A 64-bit hash per string (tabulation over byte and position), without Python loops."""
    column = column.cast(pa.large_string())
    offsets = np.frombuffer(column.buffers()[1], np.int64)[column.offset :][: len(column) + 1]
    first, last = int(offsets[0]), int(offsets[-1])
    data = column.buffers()[2]
    raw = np.frombuffer(data, np.uint8)[first:last] if data and last > first else _NO_BYTES
    lengths = np.diff(offsets)
    position = np.arange(last - first, dtype=np.int64) - np.repeat(offsets[:-1] - first, lengths)
    sums = np.zeros(last - first + 1, np.uint64)
    np.cumsum(hash_ints(position * 256 + raw), out=sums[1:])
    hashes = hash_ints(sums[offsets[1:] - first] - sums[offsets[:-1] - first] + _u64(lengths))
    if column.null_count:
        hashes[column.is_null().to_numpy(zero_copy_only=False)] = np.uint64(1)
    return hashes


def _u64(values: npt.NDArray[Any]) -> Hash:
    out: Hash = values.astype(np.uint64)
    return out


_NO_BYTES = np.zeros(0, np.uint8)


def fingerprint_rows(path: Path, types: dict[str, pa.DataType], kind: str) -> str:
    """The same rows in any order, in CSV or Parquet, give the same result."""
    rows, sums = 0, [0, 0]
    for whole in _read(path, types):
        for start in range(0, whole.num_rows, 4096):  # bounds memory for long texts
            batch = whole.slice(start, 4096)
            row = np.zeros(batch.num_rows, np.uint64)
            for column in batch.columns:
                if pa.types.is_string(column.type):
                    part = _text_hashes(column)
                else:
                    numbers = column.fill_null(np.nan).to_numpy(zero_copy_only=False) + 0.0
                    # Files may store 32-bit numbers, so more precision would tell copies apart.
                    single = numbers.astype(np.float32).astype(np.float64)
                    part = hash_ints(single.view(np.uint64))
                row = hash_ints(row * np.uint64(3) + part)
            rows += len(row)
            for k, extra in enumerate((0x5BD1E995, 0x27D4EB2F)):
                sums[k] = (sums[k] + int(hash_ints(row ^ np.uint64(extra)).sum())) % 2**64
    return hashlib.sha256(f"v2 {kind} {rows} {sums[0]} {sums[1]}".encode()).hexdigest()


def _join_batches(parts: list[pa.RecordBatch]) -> pa.RecordBatch:
    """Combine nonempty slices from one stream, including on PyArrow 15."""
    if len(parts) == 1:
        return parts[0]
    # Require one result so a split at an Arrow buffer limit cannot lose rows.
    (combined,) = pa.Table.from_batches(parts).combine_chunks().to_batches()
    return combined


def _slices(batches: Iterator[pa.RecordBatch], rows: int) -> Iterator[pa.RecordBatch]:
    """Re-cut a stream into batches of exactly `rows` rows (the last may be shorter)."""
    pending: list[pa.RecordBatch] = []
    count = 0
    for batch in batches:
        while batch.num_rows:
            piece = batch.slice(0, rows - count)
            pending.append(piece)
            count += piece.num_rows
            batch = batch.slice(piece.num_rows)
            if count == rows:
                yield _join_batches(pending)
                pending, count = [], 0
    if pending:
        yield _join_batches(pending)


class FileSource:
    """Joins a decision log with a candidate file, holding only decision ids in memory.

    Both files must list the same decision ids in the same order. That is checked, never assumed.
    """

    def __init__(self, logs: Path, candidate: Path, policy: ReleasePolicy, rows: int = 16_384):
        self._logs, self._candidate, self._policy = logs, candidate, policy
        self._validated = False
        c = policy.columns
        self._metrics = [m.name for m in policy.metrics]
        present = _columns_of(logs)
        needed = [c.id, c.action, c.propensity, *self._metrics, *c.features]
        if c.cluster and c.cluster not in needed:
            needed.append(c.cluster)
        missing = [n for n in needed if n not in present]
        if missing:
            raise _missing("Decision log", missing, present)
        groups = list(policy.segments.columns)
        missing = [n for n in groups if n not in present]
        if missing:
            raise _missing("Decision log", missing, present)
        needed += [n for n in groups if n not in needed]
        # Codes are assigned on first sight and kept, so both passes agree.
        groupings = policy.segments.groupings
        self._codes: list[dict[str, int]] = [{} for _ in groupings]
        self._names: tuple[list[str], ...] = tuple([] for _ in groupings)
        text = {c.id, c.action, c.cluster, *groups}
        self._log_types = {n: pa.string() if n in text else pa.float64() for n in needed}
        if c.cluster in {c.propensity, *self._metrics, *c.features}:
            raise ContractError("The cluster column cannot also be a metric, feature or propensity")

        names = _columns_of(candidate)
        if c.id not in names:
            raise _missing("Candidate file", [c.id], names)
        probs = [n for n in names if n.startswith(PROB_PREFIX) and n != c.id]
        if not 2 <= len(probs) <= MAX_ACTIONS:
            raise ContractError(
                f"Candidate file needs 2 to {MAX_ACTIONS} probability columns named "
                f"'{PROB_PREFIX}<action>', such as p_a and p_b; found {len(probs)} in: "
                f"{', '.join(n[:60] for n in names[:12])}"
            )
        self._probs = probs
        self._rows = max(1, min(rows, MAX_CELLS // (len(probs) * len(self._metrics))))
        self._cand_types = {c.id: pa.string(), **{n: pa.float64() for n in probs}}
        self._actions = tuple(n[len(PROB_PREFIX) :] for n in probs)

    @property
    def actions(self) -> tuple[str, ...]:
        return self._actions

    @property
    def clustered(self) -> bool:
        return self._policy.columns.cluster is not None

    def _numeric(self, batch: pa.RecordBatch, names: list[str], start: int) -> Float:
        out = np.empty((batch.num_rows, len(names)))
        for j, name in enumerate(names):
            out[:, j] = batch.column(name).to_numpy(zero_copy_only=False)
        bad = ~np.isfinite(out)
        if bad.any():
            row, col = np.argwhere(bad)[0]
            raise ContractError(
                f"Column '{names[col]}' has a missing or non-finite value at row {start + row + 1}"
            )
        return out

    def _segments(self, batch: pa.RecordBatch) -> Int | None:
        columns = self._policy.segments.columns
        if not columns:
            return None
        crossed = self._policy.segments.crossed
        out = np.empty((batch.num_rows, len(columns) + len(crossed)), np.int64)
        for j, name in enumerate(columns):
            encoded = batch.column(name).dictionary_encode(null_encoding="encode")
            codes, names = self._codes[j], self._names[j]
            mapped = []
            for value in encoded.dictionary.to_pylist():
                label = MISSING if value is None or value == "" else value
                if value in {MISSING, "(other)"}:
                    raise ContractError(
                        f"Segment '{name}' uses reserved label {value!r}. Rename it."
                    )
                if crossed and CROSS.strip() in label:
                    raise ContractError(
                        f"Rename values with a multiplication sign in '{name}' before crossing"
                    )
                if label not in codes:
                    if len(names) >= MAX_SEGMENT_VALUES:
                        raise ContractError(
                            f"Segment column '{name}' has over {MAX_SEGMENT_VALUES:,} distinct "
                            "values. It looks like an identifier; segment by a coarser column"
                        )
                    codes[label] = len(names)
                    names.append(label)
                mapped.append(codes[label])
            out[:, j] = np.asarray(mapped, np.int64)[encoded.indices.to_numpy()]
        for j, (a, b) in enumerate(crossed, len(columns)):
            codes, names = self._codes[j], self._names[j]
            both = out[:, a] * MAX_SEGMENT_VALUES + out[:, b]
            found, where = np.unique(both, return_inverse=True)
            mapped = []
            for value in found.tolist():
                first, second = divmod(value, MAX_SEGMENT_VALUES)
                key = f"{first} {second}"  # labels could contain the separator, codes cannot
                if key not in codes:
                    if len(names) >= MAX_SEGMENT_VALUES:
                        raise ContractError(
                            f"Segment columns '{columns[a]}' and '{columns[b]}' have over "
                            f"{MAX_SEGMENT_VALUES:,} combinations; use coarser columns"
                        )
                    codes[key] = len(names)
                    names.append(f"{self._names[a][first]}{CROSS}{self._names[b][second]}")
                mapped.append(codes[key])
            out[:, j] = np.asarray(mapped, np.int64)[where]
        return out

    def batches(self) -> Iterator[Batch]:
        c = self._policy.columns
        logs = _slices(_read(self._logs, self._log_types), self._rows)
        cands = _slices(_read(self._candidate, self._cand_types), self._rows)
        lookup = pa.array(self._actions, pa.string())
        ids: list[pa.Array] = []
        start = 0
        while True:
            log, cand = next(logs, None), next(cands, None)
            if log is None and cand is None:
                break
            if log is None or cand is None or log.num_rows != cand.num_rows:
                raise ContractError(
                    "Decision log and candidate file have different row counts. If the candidate "
                    "file has more, 'hindsight align' can pick the right ones"
                )
            id_l, id_c = log.column(c.id), cand.column(c.id)
            if id_l.null_count or id_c.null_count:
                raise ContractError(f"Column '{c.id}' has missing values")
            same = pc.equal(id_l, id_c).to_numpy(zero_copy_only=False)
            if not same.all():
                at = int(np.argmin(same))
                raise ContractError(
                    f"Decision ids differ at row {start + at + 1}: the log has "
                    f"'{str(id_l[at])[:60]}', the candidate file '{str(id_c[at])[:60]}'. "
                    "Both files must list the same decisions in the same order; "
                    "'hindsight align' puts them in order"
                )
            if not self._validated:
                if start + log.num_rows > MAX_ROWS:
                    raise ContractError(f"Decision log has more than {MAX_ROWS:,} rows")
                # Catching repeats here stops a tiny compressed file from filling memory.
                if len(pc.unique(id_l)) != log.num_rows:
                    raise ContractError(f"Column '{c.id}' contains duplicate decision ids")
                ids.append(id_l)

            action = pc.index_in(log.column(c.action), value_set=lookup)
            if action.null_count:
                row = int(np.argmax(action.is_null().to_numpy(zero_copy_only=False)))
                raise ContractError(
                    f"Logged action {log.column(c.action)[row].as_py()!r} at row {start + row + 1} "
                    f"has no '{PROB_PREFIX}<action>' column in the candidate file"
                )
            propensity = self._numeric(log, [c.propensity], start)[:, 0]
            wrong = (propensity <= 0) | (propensity > 1)
            if wrong.any():
                raise ContractError(
                    f"Propensity at row {start + int(np.argmax(wrong)) + 1} is outside (0, 1]"
                )
            probs = self._numeric(cand, self._probs, start)
            wrong = (probs < 0).any(axis=1) | (np.abs(probs.sum(axis=1) - 1) > 1e-3)
            if wrong.any():
                raise ContractError(
                    f"Candidate probabilities at row {start + int(np.argmax(wrong)) + 1} "
                    "must be non-negative and sum to 1"
                )
            if c.cluster:
                units = log.column(c.cluster)
                if units.null_count:
                    raise ContractError(f"Column '{c.cluster}' has missing values")
                unit = hash_strings(units)
            else:
                unit = hash_ints(np.arange(start, start + log.num_rows))
            yield Batch(
                features=self._numeric(log, list(c.features), start),
                action=action.to_numpy(zero_copy_only=False).astype(np.int64),
                propensity=propensity,
                outcomes=self._numeric(log, self._metrics, start),
                candidate=probs / probs.sum(axis=1, keepdims=True),  # undo rounding
                unit=unit,
                segments=self._segments(log),
                segment_values=self._names,
                split_id=hash_strings(log.column(c.id))
                if not c.cluster and self._policy.statistics.replicate
                else None,
            )
            start += log.num_rows
        if start == 0:
            raise ContractError("Decision log is empty")
        if not self._validated:
            if len(pc.unique(pa.chunked_array(ids))) != start:
                raise ContractError(f"Column '{c.id}' contains duplicate decision ids")
            self._validated = True
