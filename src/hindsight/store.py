"""SQLite storage: evaluations, projects, keys, rollouts and a hash-chained audit trail.

Every logical change is one BEGIN IMMEDIATE transaction that includes its audit event, so the
trail can never disagree with the data, whether the CLI or the server made the change.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .audit import primary_of, state_problem, text_digest
from .errors import ContractError

VERSION = 11
ABANDONED = timedelta(days=1)  # no evaluation runs this long, so its process is gone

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
MAX_APPROVALS = 5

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

SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
KEY_NAME = re.compile(r"[^\x00-\x1f\x7f]{1,100}")
RESERVED_NAMES = frozenset({"local", "bootstrap", "cli", "system"})
_GENESIS = ""


class DatabaseInUse(RuntimeError):
    pass


class NotFound(ContractError):
    pass


class Conflict(ContractError):
    pass


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def canonical(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _chain(previous: str, event: dict[str, Any]) -> str:
    return hashlib.sha256((previous + canonical(event)).encode()).hexdigest()


def add_event(
    db: sqlite3.Connection, actor: str, action: str, subject: str, detail: dict[str, Any]
) -> None:
    """Call only inside the write transaction that makes the change being recorded."""
    last = db.execute("SELECT seq, hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
    event = {
        "seq": last["seq"] + 1 if last else 1,
        "at": now(),
        "actor": actor,
        "action": action,
        "subject": subject,
        "detail": detail,
    }
    db.execute(
        "INSERT INTO events (seq, at, actor, action, subject, detail, hash) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            event["seq"],
            event["at"],
            actor,
            action,
            subject,
            canonical(detail),
            _chain(last["hash"] if last else _GENESIS, event),
        ),
    )


class Store:
    def __init__(self, path: Path):
        self.path = path
        self._writing = threading.Lock()
        self._verifying = threading.Lock()
        self._verified: tuple[float, dict[str, Any]] | None = None
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            self._enable_wal(db)
        self._migrate()

    @staticmethod
    def _enable_wal(db: sqlite3.Connection) -> None:
        # Changing the journal mode ignores the busy timeout, so a CLI and a server that start
        # together on a new file need an explicit retry.
        for attempt in range(100):
            try:
                db.execute("PRAGMA journal_mode = WAL")
                return
            except sqlite3.OperationalError:
                if attempt == 99:
                    raise
                time.sleep(0.05)

    def _migrate(self) -> None:
        for attempt in range(40):
            with self.read() as db:
                version = db.execute("PRAGMA user_version").fetchone()[0]
                old_file = (
                    version < VERSION
                    and db.execute(
                        "SELECT 1 FROM sqlite_master WHERE name = 'evaluations'"
                    ).fetchone()
                )
            if version == VERSION:
                return
            if not old_file:
                self._upgrade()
                return
            # An older server that is still running would keep writing rows in the old format. The
            # lock may also belong to a process that is upgrading, so wait a little and look again.
            try:
                lock = self.claim_server()
            except DatabaseInUse:
                if attempt == 39:
                    raise
                time.sleep(0.1)
                continue
            try:
                self._upgrade()
            finally:
                lock.close()
            return

    def _upgrade(self) -> None:
        with self.write() as db:  # re-check: another process may have migrated meanwhile
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == VERSION:
                return
            if version > VERSION:
                raise ContractError(
                    f"{self.path} was written by a newer Hindsight. Upgrade this installation."
                )
            if version < 2:
                self._to_v2(db)
            for statement in (
                *(_V3 if version < 3 else ()),
                *(_V4 if version < 4 else ()),
                *(_V5 if version < 5 else ()),
                *(_V6 if version < 6 else ()),
                *(_V7 if version < 7 else ()),
                *(_V8 if version < 8 else ()),
                *(_V9 if version < 9 else ()),
                *(_V10 if version < 10 else ()),
                *_V11,
            ):
                db.execute(statement)
            if version >= 2:  # _to_v2 has just written them otherwise
                self._summarise(db)
            db.execute(f"PRAGMA user_version = {VERSION}")

    @staticmethod
    def _to_v2(db: sqlite3.Connection) -> None:
        for statement in (*_TABLES, *_V2):
            db.execute(statement)
        db.execute(
            "INSERT INTO projects (slug, name, created_at) VALUES ('default', 'Default', ?)",
            (now(),),
        )
        runs = Store._summarise(db)
        if runs:
            last = db.execute("SELECT MAX(seq) FROM evaluations").fetchone()[0]
            detail = {"evaluations": runs, "last_seq": last}
            add_event(db, "system", "database.migrated", "database", detail)

    @staticmethod
    def _summarise(db: sqlite3.Connection) -> int:
        """Save every report's main result in the current format. Returns how many runs exist."""
        ids = [r["id"] for r in db.execute("SELECT id FROM evaluations")]
        for run in ids:  # one report in memory at a time
            row = db.execute("SELECT report FROM evaluations WHERE id = ?", (run,)).fetchone()
            try:
                primary = primary_of(json.loads(row["report"])) if row["report"] else None
            except (ValueError, TypeError, AttributeError):
                continue  # an unreadable old report must not lock everyone out of the rest
            db.execute("UPDATE evaluations SET primary_metric = ? WHERE id = ?", (primary, run))
        return len(ids)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            yield db
        finally:
            db.close()  # closing rolls back anything left uncommitted

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        """One atomic change. The write lock is taken first, so what is read stays true."""
        # Threads queue here in turn. SQLite's own waiting is a sleep that can starve a writer.
        with self._writing, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.execute("COMMIT")

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        """A consistent snapshot across several queries."""
        with self._connect() as db:
            db.execute("BEGIN")
            yield db

    # Evaluations

    def begin(
        self,
        *,
        origin: str,
        name: str,
        logs_sha: str,
        fingerprint: str,
        candidate_sha: str,
        policy_toml: str,
        rules: str,
        project: str = "default",
        actor: str = "cli",
        place: Callable[[sqlite3.Connection, str, str], dict[str, Any]] | None = None,
    ) -> tuple[str, int, bool, dict[str, Any]]:
        """Record a run. `place` may give it a place in a series, or refuse it.

        Returns its id, how many other candidates used this log first, and whether the log has
        only ever been judged under these same rules. Both count across all projects. Last comes its
        place in the series, if any.
        """
        run = uuid.uuid4().hex
        with self.write() as db:  # two simultaneous runs cannot claim the same slot
            if not db.execute("SELECT 1 FROM projects WHERE slug = ?", (project,)).fetchone():
                raise NotFound(f"No project '{project}'. Create it first or use 'default'.")
            self._fail_abandoned(db)
            fingerprint = self._origin(db, fingerprint)
            db.execute(
                "INSERT INTO evaluations (id, created_at, origin, name, logs_sha256, "
                "logs_fingerprint, candidate_sha256, policy_toml, rules_id, status, project, "
                "actor) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?, ?)",
                (
                    run,
                    now(),
                    origin,
                    name,
                    logs_sha,
                    fingerprint,
                    candidate_sha,
                    policy_toml,
                    rules,
                    project,
                    actor,
                ),
            )
            series = place(db, run, fingerprint) if place else {}
            previous = db.execute(
                """
                WITH first AS (
                  SELECT candidate_sha256 AS c, MIN(seq) AS s FROM evaluations
                  WHERE logs_fingerprint = ? AND status != 'failed' GROUP BY candidate_sha256
                )
                SELECT COUNT(*) FROM first WHERE s < (SELECT s FROM first WHERE c = ?)
                """,
                (fingerprint, candidate_sha),
            ).fetchone()[0]
            first_rules = db.execute(
                "SELECT rules_id FROM evaluations WHERE logs_fingerprint = ? "
                "AND status != 'failed' ORDER BY seq LIMIT 1",
                (fingerprint,),
            ).fetchone()[0]
            add_event(
                db,
                actor,
                "evaluation.started",
                run,
                {
                    "name": name,
                    "project": project,
                    "origin": origin,
                    "logs_sha256": logs_sha,
                    "logs_fingerprint": fingerprint,
                    "policy_sha256": text_digest(policy_toml),
                    "candidate_sha256": candidate_sha,
                    "rules_id": rules,
                    **series,
                },
            )
        return run, int(previous), first_rules == rules, series

    def finish(
        self, run: str, report: dict[str, Any], signature: dict[str, str] | None = None
    ) -> None:
        text = json.dumps(report, allow_nan=False)
        seal = canonical(signature) if signature else None
        with self.write() as db:
            row = db.execute(
                "SELECT actor FROM evaluations WHERE id = ? AND status = 'running'", (run,)
            ).fetchone()
            if not row:  # never let a caller act on a verdict that was not recorded
                raise ContractError("This run was closed before it finished. Submit it again.")
            db.execute(
                "UPDATE evaluations SET status = 'done', verdict = ?, report = ?, "
                "primary_metric = ?, signature = ? WHERE id = ?",
                (report["verdict"], text, primary_of(report), seal, run),
            )
            add_event(
                db,
                row["actor"],
                "evaluation.finished",
                run,
                {
                    "verdict": report["verdict"],
                    "report_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    **({"signature_sha256": text_digest(seal)} if seal else {}),
                },
            )

    @staticmethod
    def _fail(db: sqlite3.Connection, run: str, error: str, again: bool = False) -> None:
        """`again` means that the files are not to blame, so the server may read them once more."""
        row = db.execute(
            "SELECT actor FROM evaluations WHERE id = ? AND status = 'running'", (run,)
        ).fetchone()
        if row:
            db.execute(
                "UPDATE evaluations SET status = 'failed', error = ? WHERE id = ?", (error, run)
            )
            add_event(db, row["actor"], "evaluation.failed", run, {"error": error})
            if again:
                db.execute(
                    "DELETE FROM recheck_batches WHERE (recheck_id, batch) IN "
                    "(SELECT recheck_id, batch FROM evaluations WHERE id = ?)",
                    (run,),
                )

    @staticmethod
    def _origin(db: sqlite3.Connection, fingerprint: str) -> str:
        row = db.execute(
            "SELECT parent FROM derived_logs WHERE fingerprint = ?", (fingerprint,)
        ).fetchone()
        return str(row["parent"]) if row else fingerprint

    def derive(self, fingerprint: str, parent: str, actor: str) -> None:
        """Remember that one log was cut from another, however it is judged later."""
        with self.write() as db:
            parent = self._origin(db, parent)
            if fingerprint == parent or self._origin(db, fingerprint) == parent:
                return
            db.execute("INSERT OR REPLACE INTO derived_logs VALUES (?, ?)", (fingerprint, parent))
            add_event(db, actor, "log.derived", fingerprint, {"parent": parent})

    def _fail_abandoned(self, db: sqlite3.Connection) -> None:
        """A killed command cannot clean up, and its run would keep a slot in the budget."""
        oldest = (datetime.now(UTC) - ABANDONED).isoformat(timespec="seconds")
        rows = db.execute(
            "SELECT id FROM evaluations WHERE status = 'running' AND created_at < ?", (oldest,)
        ).fetchall()
        for row in rows:
            self._fail(db, row["id"], "This run never finished. Submit it again.", True)

    def fail(self, run: str, error: str, again: bool = False) -> None:
        with self.write() as db:
            self._fail(db, run, error, again)

    def fail_interrupted(self) -> None:
        """Call only after claim_server: every unfinished server run belongs to a dead process."""
        with self.write() as db:
            rows = db.execute(
                "SELECT id FROM evaluations WHERE status = 'running' AND origin IN ('api', 'demo')"
            ).fetchall()
            for row in rows:
                self._fail(
                    db,
                    row["id"],
                    "The server stopped during this evaluation. Submit it again.",
                    True,
                )

    def claim_server(self) -> sqlite3.Connection:
        """Allow one server per database. The OS drops the lock even if the process crashes."""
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
        return lock

    def get(self, run: str) -> dict[str, Any] | None:
        with self.read() as db:
            row = db.execute(
                "SELECT e.*, r.id AS rollout_id FROM evaluations e "
                "LEFT JOIN rollouts r ON r.evaluation_id = e.id WHERE e.id = ?",
                (run,),
            ).fetchone()
        if row is None:
            return None
        item = dict(row)
        del item["primary_metric"]
        item["report"] = json.loads(item["report"]) if item["report"] else None
        item["signature"] = json.loads(item["signature"]) if item["signature"] else None
        return item

    def recent(
        self,
        limit: int = 50,
        *,
        project: str | None = None,
        verdict: str | None = None,
        q: str | None = None,
        before: int | None = None,
    ) -> list[dict[str, Any]]:
        where, args = ["1"], list[Any]()
        for clause, value in (
            ("project = ?", project),
            ("verdict = ?", verdict),
            ("seq < ?", before),
        ):
            if value is not None:
                where.append(clause)
                args.append(value)
        if q:
            escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            where.append("(name LIKE ? ESCAPE '\\' OR id LIKE ? ESCAPE '\\')")
            args += [f"%{escaped}%", f"{escaped}%"]
        with self.read() as db:
            rows = db.execute(
                "SELECT id, seq, created_at, origin, project, name, status, verdict, actor, "  # noqa: S608
                f"primary_metric FROM evaluations WHERE {' AND '.join(where)} "  # fixed clauses
                "ORDER BY seq DESC LIMIT ?",
                (*args, limit),
            ).fetchall()
        items = []
        for row in rows:
            item = dict(row)
            text = item.pop("primary_metric")
            item["primary"] = json.loads(text) if text else None
            items.append(item)
        return items

    # Projects

    def projects(self) -> list[dict[str, Any]]:
        with self.read() as db:
            rows = db.execute(
                "SELECT p.slug, p.name, p.created_at, p.approvals_needed, "
                "COUNT(e.id) AS evaluations, "
                "COUNT(CASE WHEN e.verdict = 'approve' THEN 1 END) AS approved, "
                "COUNT(CASE WHEN e.verdict = 'block' THEN 1 END) AS blocked, "
                "COUNT(CASE WHEN e.verdict = 'insufficient_evidence' THEN 1 END) AS refused "
                "FROM projects p LEFT JOIN evaluations e ON e.project = p.slug "
                "GROUP BY p.slug ORDER BY p.slug != 'default', p.slug"
            ).fetchall()
        return [dict(r) for r in rows]

    def add_project(self, slug: str, name: str, actor: str) -> dict[str, Any]:
        name = name.strip()
        if not SLUG.fullmatch(slug):
            raise ContractError("A project slug uses a-z, 0-9 and '-', at most 63 characters")
        if not KEY_NAME.fullmatch(name):
            raise ContractError("A project name needs 1 to 100 printable characters")
        created = now()
        with self.write() as db:
            if db.execute("SELECT 1 FROM projects WHERE slug = ?", (slug,)).fetchone():
                raise Conflict(f"Project '{slug}' already exists. Choose another slug.")
            db.execute(
                "INSERT INTO projects (slug, name, created_at) VALUES (?, ?, ?)",
                (slug, name, created),
            )
            add_event(db, actor, "project.created", slug, {"name": name})
        counts = dict.fromkeys(
            ("evaluations", "approved", "blocked", "refused", "approvals_needed"), 0
        )
        return {"slug": slug, "name": name, "created_at": created, **counts}

    def set_approvals(self, slug: str, needed: int, actor: str) -> None:
        """How many people besides the submitter must approve a model of this project."""
        if not 0 <= needed <= MAX_APPROVALS:
            raise ContractError(f"Approvals needed must be from 0 to {MAX_APPROVALS}")
        with self.write() as db:
            row = db.execute(
                "SELECT approvals_needed FROM projects WHERE slug = ?", (slug,)
            ).fetchone()
            if not row:
                raise NotFound(f"No project '{slug}'")
            if row["approvals_needed"] == needed:
                return
            people = db.execute(
                "SELECT COUNT(*) FROM keys WHERE role IN ('submitter', 'admin') "
                "AND revoked_at IS NULL"
            ).fetchone()[0]
            if needed and people <= needed:  # nobody could ever start a rollout
                raise Conflict(
                    f"This needs at least {needed + 1} access keys with the submitter or admin "
                    f"role, one for each person. There are {people}. Create them first."
                )
            db.execute("UPDATE projects SET approvals_needed = ? WHERE slug = ?", (needed, slug))
            detail = {"approvals_needed": needed, "before": row["approvals_needed"]}
            add_event(db, actor, "project.approvals_changed", slug, detail)

    # Keys

    def add_key(
        self, key_id: str, name: str, role: str, secret_sha256: str, actor: str
    ) -> dict[str, str | None]:
        name = name.strip()
        if not KEY_NAME.fullmatch(name) or name.lower() in RESERVED_NAMES:
            raise ContractError(
                "A key name needs 1 to 100 printable characters and cannot be "
                + ", ".join(sorted(RESERVED_NAMES))
            )
        if role not in ("viewer", "router", "submitter", "admin"):
            raise ContractError("Role must be viewer, submitter or admin")
        created = now()
        with self.write() as db:
            # Revoked names stay taken, so a name in the audit trail always means one key.
            if db.execute("SELECT 1 FROM keys WHERE name = ?", (name,)).fetchone():
                raise Conflict(f"A key named '{name}' already exists. Choose another name.")
            db.execute(
                "INSERT INTO keys (id, name, role, secret_sha256, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (key_id, name, role, secret_sha256, created),
            )
            add_event(db, actor, "key.created", key_id, {"name": name, "role": role})
        return {
            "id": key_id,
            "name": name,
            "role": role,
            "created_at": created,
            "revoked_at": None,
        }

    def list_keys(self) -> list[dict[str, Any]]:
        with self.read() as db:
            rows = db.execute(
                "SELECT id, name, role, created_at, revoked_at FROM keys ORDER BY rowid"
            ).fetchall()
        return [dict(r) for r in rows]

    def active_key(self, key_id: str) -> dict[str, Any] | None:
        with self.read() as db:
            row = db.execute(
                "SELECT name, role, secret_sha256 FROM keys WHERE id = ? AND revoked_at IS NULL",
                (key_id,),
            ).fetchone()
        return dict(row) if row else None

    def revoke_key(self, key_id: str, actor: str, bootstrap: bool) -> None:
        """``bootstrap`` says whether HINDSIGHT_TOKEN can still administer without any key."""
        with self.write() as db:
            row = db.execute("SELECT * FROM keys WHERE id = ?", (key_id,)).fetchone()
            if not row:
                raise NotFound("No such key. List keys to find its id.")
            if row["revoked_at"]:
                raise Conflict("This key is already revoked")
            if row["role"] == "admin" and not bootstrap:
                others = db.execute(
                    "SELECT COUNT(*) FROM keys WHERE role = 'admin' AND revoked_at IS NULL "
                    "AND id != ?",
                    (key_id,),
                ).fetchone()[0]
                if not others:
                    raise Conflict(
                        "This is the last admin key. Create another admin key first, or set "
                        "HINDSIGHT_TOKEN."
                    )
            db.execute("UPDATE keys SET revoked_at = ? WHERE id = ?", (now(), key_id))
            add_event(db, actor, "key.revoked", key_id, {"name": row["name"], "role": row["role"]})

    # Alerts

    def alert_position(self) -> int:
        """Where sending stopped. A server that never sent alerts starts from now."""
        with self.write() as db:
            row = db.execute("SELECT seq FROM alert_position").fetchone()
            if row:
                return int(row["seq"])
            newest = int(db.execute("SELECT COALESCE(MAX(seq), 0) FROM events").fetchone()[0])
            db.execute("INSERT INTO alert_position (id, seq) VALUES (1, ?)", (newest,))
            return newest

    def save_alert_position(self, seq: int) -> None:
        with self.write() as db:
            db.execute("UPDATE alert_position SET seq = ? WHERE id = 1", (seq,))

    def alert_events(
        self, after: int, actions: tuple[str, ...], limit: int = 50
    ) -> tuple[list[dict[str, Any]], int]:
        """The next events to send, and the newest event that has been looked at."""
        marks = ", ".join("?" * len(actions))
        with self.read() as db:
            newest = int(db.execute("SELECT COALESCE(MAX(seq), 0) FROM events").fetchone()[0])
            rows = db.execute(
                "SELECT e.seq, e.at, e.action, e.subject, e.detail, "  # noqa: S608 - only marks
                "COALESCE(v.name, r.name, c.name) AS name, "
                "COALESCE(v.project, r.project, c.project) AS project, v.look, "
                "COALESCE(v.origin, o.origin) AS origin FROM events e "
                "LEFT JOIN evaluations v ON v.id = e.subject "
                "LEFT JOIN rollouts r ON r.id = e.subject "
                "LEFT JOIN rechecks c ON c.id = e.subject "
                "LEFT JOIN evaluations o ON o.id = COALESCE(r.evaluation_id, c.evaluation_id) "
                f"WHERE e.seq > ? AND e.action IN ({marks}) ORDER BY e.seq LIMIT ?",
                (after, *actions, limit),
            ).fetchall()
        items = []
        for row in rows:
            item = dict(row)
            try:
                item["detail"] = json.loads(item["detail"])
            except (ValueError, TypeError):
                item["detail"] = {}
            items.append(item)
        return items, (items[-1]["seq"] if len(items) == limit else newest)

    # Audit trail

    def events(self, limit: int = 100, before: int | None = None) -> list[dict[str, Any]]:
        with self.read() as db:
            rows = db.execute(
                "SELECT seq, at, actor, action, subject, detail, hash FROM events "
                "WHERE ? IS NULL OR seq < ? ORDER BY seq DESC LIMIT ?",
                (before, before, limit),
            ).fetchall()
        items = []
        for row in rows:
            item = dict(row)
            try:
                item["detail"] = json.loads(item["detail"])
            except (ValueError, TypeError):
                item["detail"] = {"unreadable": True}  # verify names the broken row
            items.append(item)
        return items

    def verify(self, max_age: float = 0) -> dict[str, Any]:
        """Check everything, or reuse a result at most `max_age` seconds old.

        The check reads the whole history, so many open dashboards must not each start one.
        """
        with self._verifying:
            if self._verified and time.monotonic() - self._verified[0] < max_age:
                return self._verified[1]
            result = self.verify_events()
            self._verified = time.monotonic(), result
            return result

    def verify_events(self) -> dict[str, Any]:
        """Recompute the chain. Edits and gaps show; a consistent rewrite of the file does not."""
        previous, expected, broken = _GENESIS, 1, None
        with self.read() as db:
            for row in db.execute("SELECT * FROM events ORDER BY seq"):
                try:
                    event = {k: row[k] for k in ("seq", "at", "actor", "action", "subject")}
                    event["detail"] = json.loads(row["detail"])
                    intact = row["seq"] == expected and _chain(previous, event) == row["hash"]
                except (ValueError, TypeError):
                    intact = False
                if not intact:
                    broken = expected if row["seq"] > expected else row["seq"]
                    break
                previous, expected = row["hash"], expected + 1
            if broken is None:
                # AUTOINCREMENT remembers the highest number used, which exposes a cut-off tail.
                used = db.execute(
                    "SELECT seq FROM sqlite_sequence WHERE name = 'events'"
                ).fetchone()
                if used and used[0] >= expected:
                    broken = expected
            altered = None
            if broken is None:
                try:
                    altered = state_problem(db)
                except (ValueError, TypeError, KeyError, IndexError):
                    altered = "Some saved data can no longer be read"
        return {
            "ok": broken is None and altered is None,
            "checked": expected - 1,
            "first_broken": broken,
            "head": previous or None,
            "message": (
                f"{altered}. The events are intact, but the saved data does not match them."
                if altered
                else f"All {expected - 1} events are intact and match the saved data. "
                "This detects edits and deletions, not a full rewrite of the database file."
                if broken is None
                else f"The audit trail is broken at event {broken}: it was edited or removed."
            ),
        }
