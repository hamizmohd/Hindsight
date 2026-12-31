"""Where the data lives. The rest of Hindsight writes SQL that every engine here understands.

An engine opens connections, takes the write lock, and knows its own tables and their version.
"""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any, Protocol

from .errors import ContractError

VERSION = 14
# Seconds to wait for a file that another program has locked. The reporters wait 10 for an answer.
PATIENCE = 7.0


class DatabaseInUse(RuntimeError):
    pass


class DatabaseUnavailable(RuntimeError):
    pass


class DatabaseLocked(DatabaseUnavailable):
    pass


class Row(Protocol):
    """Values by name or position. Like sqlite3.Row, iterating gives the values."""

    def keys(self) -> Iterable[str]: ...
    def __getitem__(self, key: Any, /) -> Any: ...
    def __iter__(self) -> Iterator[Any]: ...


class Result(Protocol):
    @property
    def rowcount(self) -> int: ...
    def fetchone(self) -> Any: ...
    def fetchall(self) -> list[Any]: ...
    def __iter__(self) -> Iterator[Any]: ...


class Database(Protocol):
    """A connection inside a transaction. Parameters are always written as `?`."""

    def execute(self, sql: str, args: Sequence[Any] = (), /) -> Result: ...
    def executemany(self, sql: str, rows: Sequence[Sequence[Any]], /) -> Any: ...


class Lock(Protocol):
    def close(self) -> None: ...


class Presence(Protocol):
    """One running server. What it holds is let go when its process ends, however it ends."""

    id: str

    def keep(self) -> None:
        """Call often: takes again what a lost connection has let go."""

    def hold(self, name: str) -> None:
        """Show the other servers that this one is at work on `name`."""

    def let_go(self, name: str) -> None: ...

    def alive(self, db: Database, name: str) -> bool:
        """Whether any server holds `name`."""

    def leads(self, duty: str) -> bool:
        """Whether this server is the one that does this duty. It stays so until it stops."""

    def close(self) -> None: ...


class Engine(Protocol):
    name: str  # for messages, without any password

    def exists(self) -> bool:
        """Whether Hindsight has used this place before. Changes nothing."""

    def prepare(self) -> None:
        """Once, before anything else."""

    def queue(self, turn: threading.Lock) -> AbstractContextManager[None]:
        """Wait for the other threads of this program that want to write."""

    def writing(self, began: float | None = None) -> AbstractContextManager[Database]:
        """One change, saved as a whole or not at all, while nobody else writes. What was waited
        since `began` counts as a part of the patience."""

    def reading(self) -> AbstractContextManager[Database]:
        """One consistent snapshot across several queries."""

    def version(self, db: Database) -> int:
        """0 for an empty database."""

    def set_version(self, db: Database) -> None: ...

    def holds_data(self, db: Database) -> bool:
        """Whether an older version has left tables here."""

    def statements(self, version: int) -> tuple[str, ...]:
        """What brings the tables of this version up to date."""

    def highest_event(self, db: Database) -> int:
        """The highest event number ever used, which exposes a trail whose end was cut off."""

    def continue_numbers(self, db: Database) -> None:
        """After rows were copied with their numbers, new ones must follow the highest."""

    def claim_server(self) -> Lock:
        """Allow no server while this is held. Raises DatabaseInUse if one is running."""

    def join(self) -> Presence:
        """Start as a server. Raises DatabaseInUse if there may not be another one."""

    def close(self) -> None:
        """Let go of connections kept for later. Whatever comes next opens new ones."""


def engine_of(target: Path | str) -> Engine:
    if not is_address(target):
        return Sqlite(Path(target))
    try:
        from .postgres import Postgres
    except ImportError as exc:
        raise ContractError(
            "PostgreSQL needs its driver: pip install 'hindsight-gate[postgres]'"
        ) from exc
    return Postgres(str(target))


def is_address(target: Path | str) -> bool:
    return isinstance(target, str) and target.startswith(("postgresql://", "postgres://"))


def by_seq(db: Database, select: str, size: int = 200) -> Iterator[Any]:
    """All rows of a table with a `seq`, in order, without holding them all in memory."""
    last = -(2**62)
    while rows := db.execute(
        f"{select} WHERE seq > ? ORDER BY seq LIMIT ?", (last, size)
    ).fetchall():
        yield from rows
        last = rows[-1]["seq"]


_TABLES = (
    """CREATE TABLE IF NOT EXISTS evaluations (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  id TEXT NOT NULL UNIQUE,
  created_at TEXT NOT NULL,
  origin TEXT NOT NULL,
  name TEXT NOT NULL,
  logs_sha256 TEXT NOT NULL,
  logs_fingerprint TEXT NOT NULL,
  candidate_sha256 TEXT NOT NULL,
  policy_toml TEXT NOT NULL,
  rules_id TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('running', 'done', 'failed')),
  verdict TEXT,
  error TEXT,
  report TEXT
)""",
    "CREATE INDEX IF NOT EXISTS by_logs ON evaluations (logs_fingerprint, candidate_sha256)",
)

# Applied once, on top of the v1 tables above, for new and old files alike.
_V2 = (
    "ALTER TABLE evaluations ADD COLUMN project TEXT NOT NULL DEFAULT 'default'",
    "ALTER TABLE evaluations ADD COLUMN actor TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE evaluations ADD COLUMN primary_metric TEXT",
    "CREATE INDEX by_project ON evaluations (project, seq)",
    "CREATE TABLE projects (slug TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL)",
    """CREATE TABLE keys (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL UNIQUE,
  role TEXT NOT NULL CHECK (role IN ('viewer', 'submitter', 'admin')),
  secret_sha256 TEXT NOT NULL,
  created_at TEXT NOT NULL,
  revoked_at TEXT
)""",
    """CREATE TABLE events (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  at TEXT NOT NULL,
  actor TEXT NOT NULL,
  action TEXT NOT NULL,
  subject TEXT NOT NULL,
  detail TEXT NOT NULL,
  hash TEXT NOT NULL
)""",
    "CREATE TRIGGER events_no_update BEFORE UPDATE ON events "
    "BEGIN SELECT RAISE(ABORT, 'events are append-only'); END",
    "CREATE TRIGGER events_no_delete BEFORE DELETE ON events "
    "BEGIN SELECT RAISE(ABORT, 'events are append-only'); END",
    """CREATE TABLE rollouts (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  id TEXT NOT NULL UNIQUE,
  evaluation_id TEXT NOT NULL UNIQUE REFERENCES evaluations (id),
  project TEXT NOT NULL,
  name TEXT NOT NULL,
  state TEXT NOT NULL CHECK (state IN ('running', 'rolled_back', 'completed', 'aborted')),
  stage INTEGER NOT NULL,
  plan TEXT NOT NULL,
  metrics TEXT NOT NULL,
  decision TEXT,
  totals TEXT NOT NULL,
  updated_at TEXT NOT NULL
)""",
    """CREATE TABLE rollout_history (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  rollout_id TEXT NOT NULL,
  at TEXT NOT NULL,
  stage INTEGER NOT NULL,
  share REAL NOT NULL,
  decision TEXT NOT NULL
)""",
    "CREATE INDEX history_by_rollout ON rollout_history (rollout_id, seq)",
    """CREATE TABLE observations (
  rollout_id TEXT NOT NULL,
  key TEXT NOT NULL,
  body_sha256 TEXT NOT NULL,
  at TEXT NOT NULL,
  PRIMARY KEY (rollout_id, key)
)""",
)

_V3 = (
    "CREATE INDEX events_by_subject ON events (subject, action)",
    "CREATE INDEX by_first_use ON evaluations (logs_fingerprint, seq, status, rules_id)",
    "CREATE INDEX by_candidate ON evaluations (logs_fingerprint, candidate_sha256, status, seq)",
    "CREATE INDEX by_verdict ON evaluations (project, verdict)",
    "CREATE INDEX unfinished ON evaluations (created_at) WHERE status = 'running'",
    "DROP INDEX by_logs",
)

# A log cut from another one shares its budget and rules.
_V4 = ("CREATE TABLE derived_logs (fingerprint TEXT PRIMARY KEY, parent TEXT NOT NULL)",)

# The last event sent as an alert. Bookkeeping, not history, so it is outside the audit trail.
_V5 = ("CREATE TABLE alert_position (id INTEGER PRIMARY KEY CHECK (id = 1), seq INTEGER NOT NULL)",)

_V6 = ("ALTER TABLE evaluations ADD COLUMN signature TEXT",)

# How many other people must approve a model before its rollout, and who did.
_V7 = (
    "ALTER TABLE projects ADD COLUMN approvals_needed INTEGER NOT NULL DEFAULT 0",
    """CREATE TABLE approvals (
  evaluation_id TEXT NOT NULL REFERENCES evaluations (id),
  actor TEXT NOT NULL,
  at TEXT NOT NULL,
  PRIMARY KEY (evaluation_id, actor)
)""",
)

# Release policies by name. A version is never changed or removed, only followed by another.
_V8 = (
    """CREATE TABLE policies (
  project TEXT NOT NULL REFERENCES projects (slug),
  name TEXT NOT NULL,
  version INTEGER NOT NULL,
  policy_toml TEXT NOT NULL,
  rules_id TEXT NOT NULL,
  note TEXT NOT NULL,
  actor TEXT NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY (project, name, version)
)""",
)

# A role for routers, which report but change nothing, and the last report of each router. Reports
# come every few seconds, so they are status, not history. What follows from them is an event.
_V9 = (
    """CREATE TABLE new_keys (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL UNIQUE,
  role TEXT NOT NULL CHECK (role IN ('viewer', 'router', 'submitter', 'admin')),
  secret_sha256 TEXT NOT NULL,
  created_at TEXT NOT NULL,
  revoked_at TEXT
)""",
    "INSERT INTO new_keys (id, name, role, secret_sha256, created_at, revoked_at) "
    "SELECT id, name, role, secret_sha256, created_at, revoked_at FROM keys ORDER BY rowid",
    "DROP TABLE keys",
    "ALTER TABLE new_keys RENAME TO keys",
    """CREATE TABLE router_reports (
  rollout_id TEXT NOT NULL REFERENCES rollouts (id),
  router TEXT NOT NULL,
  name TEXT NOT NULL,
  at TEXT NOT NULL,
  state TEXT NOT NULL,
  share REAL NOT NULL,
  candidate INTEGER NOT NULL,
  control INTEGER NOT NULL,
  without_id INTEGER NOT NULL,
  max_age REAL NOT NULL,
  told INTEGER NOT NULL,
  PRIMARY KEY (rollout_id, router)
)""",
)

# A finished rollout may be watched against users who keep the old model: whether it is, the totals
# of each period, and what they say.
_V10 = (
    "ALTER TABLE rollouts ADD COLUMN watching INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE rollouts ADD COLUMN periods TEXT NOT NULL DEFAULT '[]'",
    "ALTER TABLE rollouts ADD COLUMN health TEXT",
)

# Judging the same model again on newer logs. `recheck_batches` remembers which files were dealt
# with, so that the server need not read them again. It is bookkeeping, outside the audit trail.
_V11 = (
    "ALTER TABLE evaluations ADD COLUMN recheck_id TEXT",
    "ALTER TABLE evaluations ADD COLUMN batch TEXT",
    "ALTER TABLE evaluations ADD COLUMN look INTEGER",
    "CREATE INDEX by_recheck ON evaluations (recheck_id, seq) WHERE recheck_id IS NOT NULL",
    """CREATE TABLE rechecks (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  id TEXT NOT NULL UNIQUE,
  evaluation_id TEXT NOT NULL REFERENCES evaluations (id),
  project TEXT NOT NULL,
  name TEXT NOT NULL,
  folder TEXT,
  every_days INTEGER NOT NULL,
  actor TEXT NOT NULL,
  created_at TEXT NOT NULL,
  late INTEGER NOT NULL DEFAULT 0,
  stopped_at TEXT
)""",
    "CREATE INDEX rechecks_by_evaluation ON rechecks (evaluation_id)",
    """CREATE TABLE recheck_batches (
  recheck_id TEXT NOT NULL REFERENCES rechecks (id),
  batch TEXT NOT NULL,
  signature TEXT NOT NULL,
  error TEXT,
  at TEXT NOT NULL,
  PRIMARY KEY (recheck_id, batch)
)""",
)

# People who sign in through a company account.
_V12 = (
    """CREATE TABLE people (
  id TEXT PRIMARY KEY,
  issuer TEXT NOT NULL,
  subject TEXT NOT NULL,
  name TEXT NOT NULL UNIQUE,
  created_at TEXT NOT NULL,
  blocked_at TEXT,
  UNIQUE (issuer, subject)
)""",
    """CREATE TABLE sessions (
  id TEXT PRIMARY KEY,
  person_id TEXT NOT NULL REFERENCES people (id),
  role TEXT NOT NULL CHECK (role IN ('viewer', 'submitter', 'admin')),
  secret_sha256 TEXT NOT NULL UNIQUE,
  created_at TEXT NOT NULL,
  expires_at TEXT NOT NULL
)""",
)

# How often the new model could not be reached, per step of a rollout, added up over its routers.
# `recent_...` fade with time. A router that cannot tell leaves NULL, which is unknown, not zero.
_V13 = (
    "ALTER TABLE router_reports ADD COLUMN fallbacks INTEGER",
    "ALTER TABLE router_reports ADD COLUMN pending INTEGER NOT NULL DEFAULT 0",
    # What the router still has to say before the rollout may go on. See `following.ask`.
    "ALTER TABLE router_reports ADD COLUMN due INTEGER",
    # Moments of a rollout to judge from again, so that harm that begins late is not averaged away.
    "ALTER TABLE rollouts ADD COLUMN starts TEXT NOT NULL DEFAULT '[]'",
    """CREATE TABLE fallbacks (
  rollout_id TEXT NOT NULL REFERENCES rollouts (id),
  stage INTEGER NOT NULL,
  requests INTEGER NOT NULL,
  answered INTEGER NOT NULL,
  unmeasured INTEGER NOT NULL,
  recent_requests REAL NOT NULL,
  recent_answered REAL NOT NULL,
  at TEXT NOT NULL,
  warned INTEGER NOT NULL,
  PRIMARY KEY (rollout_id, stage)
)""",
)

# Whether a key belongs to a person, how bold the rollouts of a project may be, and what a check of
# the fallbacks needs. Nobody knows whose an older key is, until an admin says so.
_V14 = (
    "ALTER TABLE keys ADD COLUMN kind TEXT NOT NULL DEFAULT 'unknown' "
    "CHECK (kind IN ('person', 'service', 'unknown'))",
    "UPDATE keys SET kind = 'service' WHERE role = 'router'",
    "ALTER TABLE projects ADD COLUMN rollout_bounds TEXT",
    "ALTER TABLE approvals ADD COLUMN bounds TEXT",
    "ALTER TABLE fallbacks ADD COLUMN seal TEXT",
)


class _OnlyServer:
    """The OS drops the lock even if the process crashes."""

    def __init__(self, lock: sqlite3.Connection):
        self.id = uuid.uuid4().hex
        self._lock, self._held = lock, {self.id}

    def keep(self) -> None:
        """The OS holds it for as long as the process lives."""

    def hold(self, name: str) -> None:
        self._held.add(name)

    def let_go(self, name: str) -> None:
        self._held.discard(name)

    def alive(self, db: Database, name: str) -> bool:
        return name in self._held

    def leads(self, duty: str) -> bool:
        return True

    def close(self) -> None:
        self._lock.close()


_LOCKED = (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


class Sqlite:
    """One file. Nothing to install, and enough for a team on one server."""

    def __init__(self, path: Path):
        self.path, self.name = path, str(path)

    def prepare(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect(0) as db:
            # Changing the journal mode ignores the busy timeout, so a CLI and a server that start
            # together on a new file need an explicit retry.
            until = time.monotonic() + PATIENCE
            while True:
                try:
                    db.execute("PRAGMA journal_mode = WAL")
                    return
                except sqlite3.OperationalError:
                    if time.monotonic() >= until:
                        raise
                    time.sleep(0.05)

    @contextmanager
    def _connect(
        self, patience: float | None = None, *, read_only: bool = False
    ) -> Iterator[sqlite3.Connection]:
        wait = PATIENCE if patience is None else patience
        target = self.path.absolute().as_uri() + "?mode=ro" if read_only else self.path
        db = sqlite3.connect(target, uri=read_only, timeout=wait, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            yield db
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", 0) & 0xFF not in _LOCKED:
                raise
            raise self._locked() from exc
        finally:
            db.close()  # closing rolls back anything left uncommitted

    def _locked(self) -> DatabaseLocked:
        return DatabaseLocked(
            f"{self.name} is locked by another program, such as a backup. Nothing was saved. "
            "Try again shortly."
        )

    @contextmanager
    def queue(self, turn: threading.Lock) -> Iterator[None]:
        if not turn.acquire(timeout=PATIENCE):
            raise self._locked()
        try:
            yield
        finally:
            turn.release()

    @contextmanager
    def writing(self, began: float | None = None) -> Iterator[Database]:
        waited = time.monotonic() - began if began is not None else 0.0
        with self._connect(max(PATIENCE - waited, 0.0)) as db:
            db.execute("BEGIN IMMEDIATE")  # takes the write lock before anything is read
            yield db
            db.execute("COMMIT")

    @contextmanager
    def reading(self) -> Iterator[Database]:
        with self._connect() as db:
            db.execute("BEGIN")
            yield db

    def exists(self) -> bool:
        # Store initializes new files. Audit and copy must recognize the database first,
        # including the original evaluations table from before we set user_version.
        if not self.path.is_file():
            return False
        try:
            with self._connect(read_only=True) as db:
                if not db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='evaluations'"
                ).fetchone():
                    return False
                columns = {row["name"] for row in db.execute("PRAGMA table_info(evaluations)")}
                return {
                    "seq",
                    "id",
                    "created_at",
                    "origin",
                    "name",
                    "logs_sha256",
                    "logs_fingerprint",
                    "candidate_sha256",
                    "policy_toml",
                    "rules_id",
                    "status",
                    "verdict",
                    "error",
                    "report",
                } <= columns
        except sqlite3.DatabaseError as exc:
            raise DatabaseUnavailable(
                f"Cannot read {self.name}. Check the SQLite file and its permissions."
            ) from exc

    def close(self) -> None:
        """Nothing stays open between transactions."""

    def version(self, db: Database) -> int:
        return int(db.execute("PRAGMA user_version").fetchone()[0])

    def set_version(self, db: Database) -> None:
        db.execute(f"PRAGMA user_version = {VERSION}")

    def holds_data(self, db: Database) -> bool:
        found = db.execute("SELECT 1 FROM sqlite_master WHERE name = 'evaluations'")
        return found.fetchone() is not None

    def statements(self, version: int) -> tuple[str, ...]:
        steps = (
            (2, (*_TABLES, *_V2)),
            (3, _V3),
            (4, _V4),
            (5, _V5),
            (6, _V6),
            (7, _V7),
            (8, _V8),
            (9, _V9),
            (10, _V10),
            (11, _V11),
            (12, _V12),
            (13, _V13),
            (14, _V14),
        )
        return tuple(s for made, step in steps if version < made for s in step)

    def highest_event(self, db: Database) -> int:
        # AUTOINCREMENT remembers it, also after rows were deleted.
        used = db.execute("SELECT seq FROM sqlite_sequence WHERE name = 'events'").fetchone()
        return int(used[0]) if used else 0

    def continue_numbers(self, db: Database) -> None:
        """AUTOINCREMENT does so by itself."""

    def join(self) -> _OnlyServer:
        """A file has one server."""
        return self.claim_server()

    def claim_server(self) -> _OnlyServer:
        lock = sqlite3.connect(
            self.path.with_name(self.path.name + "-server"),
            timeout=0,
            isolation_level=None,
            check_same_thread=False,
        )
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            lock.close()
            raise DatabaseInUse(f"Another Hindsight server is already using {self.path}") from exc
        return _OnlyServer(lock)
