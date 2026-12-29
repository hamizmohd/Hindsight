"""Storage: evaluations, projects, keys, rollouts and a hash-chained audit trail.

Every logical change is one transaction, one after another, that includes its audit event, so the
trail can never disagree with the data, whether the CLI or the server made the change.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from . import bounds
from .audit import fallback_seal, primary_of, seal_older, state_problem, text_digest
from .database import (
    VERSION,
    Database,
    DatabaseInUse,
    Engine,
    Lock,
    Presence,
    Row,
    by_seq,
    engine_of,
)
from .errors import ContractError

SERVED = ("api", "demo")  # origins of the runs that a server judges
ABANDONED = timedelta(days=1)  # no evaluation runs this long, so its process is gone

MAX_APPROVALS = 5

SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
KEY_NAME = re.compile(r"[^\x00-\x1f\x7f]{1,100}")
RESERVED_NAMES = frozenset({"local", "bootstrap", "cli", "system"})
_GENESIS = ""
_WHOSE = {"person": "person", "service": "program"}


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


def _check_kind(kind: str) -> None:
    if kind not in _WHOSE:
        raise ContractError("A key is for a person or service. Say 'person' or 'service'.")


def add_event(db: Database, actor: str, action: str, subject: str, detail: dict[str, Any]) -> None:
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


def check(engine: Engine, db: Database) -> dict[str, Any]:
    """Recompute the chain. Edits and gaps show; a consistent rewrite of the file does not."""
    previous, expected, broken = _GENESIS, 1, None
    for row in by_seq(db, "SELECT * FROM events", 1000):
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
    if broken is None and engine.highest_event(db) >= expected:
        broken = expected  # the end was cut off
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


class Store:
    def __init__(self, target: Path | str):
        """A file, or the address of a PostgreSQL database."""
        self.target, self.engine = target, engine_of(target)
        self.server: Presence | None = None
        self._writing = threading.Lock()
        self._verifying = threading.Lock()
        self._verified: tuple[float, dict[str, Any]] | None = None
        self.engine.prepare()
        self._migrate()

    def close(self) -> None:
        self.engine.close()

    def _migrate(self) -> None:
        for attempt in range(40):
            with self.read() as db:
                version = self.engine.version(db)
                old = version < VERSION and self.engine.holds_data(db)
            if version == VERSION:
                return
            if not old:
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
            version = self.engine.version(db)
            if version == VERSION:
                return
            if version > VERSION:
                raise ContractError(
                    f"{self.engine.name} was written by a newer Hindsight. "
                    "Upgrade this installation."
                )
            for statement in self.engine.statements(version):
                db.execute(statement)
            for row in db.execute("SELECT * FROM fallbacks WHERE seal IS NULL").fetchall():
                db.execute(
                    "UPDATE fallbacks SET seal = ? WHERE rollout_id = ? AND stage = ?",
                    (fallback_seal(row), row["rollout_id"], row["stage"]),
                )
            runs = self._summarise(db)
            if version < 2:
                db.execute(
                    "INSERT INTO projects (slug, name, created_at) "
                    "VALUES ('default', 'Default', ?)",
                    (now(),),
                )
                if runs:
                    last = db.execute("SELECT MAX(seq) FROM evaluations").fetchone()[0]
                    detail = {"evaluations": runs, "last_seq": last}
                    add_event(db, "system", "database.migrated", "database", detail)
            if version < 14 and (sealed := seal_older(db)):
                add_event(db, "system", "database.sealed", "database", sealed)
            self.engine.set_version(db)

    @staticmethod
    def _summarise(db: Database) -> int:
        """Save every report's main result in the current format. Returns how many runs exist."""
        ids = [r["id"] for r in db.execute("SELECT id FROM evaluations").fetchall()]
        for run in ids:  # one report in memory at a time
            row = db.execute("SELECT report FROM evaluations WHERE id = ?", (run,)).fetchone()
            try:
                primary = primary_of(json.loads(row["report"])) if row["report"] else None
            except (ValueError, TypeError, AttributeError):
                continue  # an unreadable old report must not lock everyone out of the rest
            db.execute("UPDATE evaluations SET primary_metric = ? WHERE id = ?", (primary, run))
        return len(ids)

    @contextmanager
    def write(self) -> Iterator[Database]:
        """One atomic change. The write lock is taken first, so what is read stays true."""
        # Threads queue here in turn. SQLite's own waiting is a sleep that can starve a writer.
        began = time.monotonic()
        with self.engine.queue(self._writing), self.engine.writing(began) as db:
            yield db

    @contextmanager
    def read(self) -> Iterator[Database]:
        """A consistent snapshot across several queries."""
        with self.engine.reading() as db:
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
        place: Callable[[Database, str, str], dict[str, Any]] | None = None,
    ) -> tuple[str, int, bool, dict[str, Any]]:
        """Record a run. `place` may give it a place in a series, or refuse it.

        Returns its id, how many other candidates used this log first, and whether the log has
        only ever been judged under these same rules. Both count across all projects. Last comes its
        place in the series, if any.
        """
        run = uuid.uuid4().hex
        # Two simultaneous runs cannot claim the same slot.
        with self._at_work(run, origin), self.write() as db:
            if not db.execute("SELECT 1 FROM projects WHERE slug = ?", (project,)).fetchone():
                raise NotFound(f"No project '{project}'. Create it first or use 'default'.")
            self._fail_abandoned(db)
            fingerprint, created = self._origin(db, fingerprint), now()
            db.execute(
                "INSERT INTO evaluations (id, created_at, origin, name, logs_sha256, "
                "logs_fingerprint, candidate_sha256, policy_toml, rules_id, status, project, "
                "actor) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?, ?)",
                (
                    run,
                    created,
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
                    "created_at": created,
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
        self._let_go(run)

    @staticmethod
    def _fail(db: Database, run: str, error: str, again: bool = False) -> None:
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
    def _origin(db: Database, fingerprint: str) -> str:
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
            db.execute(
                "INSERT INTO derived_logs (fingerprint, parent) VALUES (?, ?) "
                "ON CONFLICT (fingerprint) DO UPDATE SET parent = excluded.parent",
                (fingerprint, parent),
            )
            add_event(db, actor, "log.derived", fingerprint, {"parent": parent})

    def _fail_abandoned(self, db: Database) -> None:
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
        self._let_go(run)

    # Servers

    def claim_server(self) -> Lock:
        """Allow no server while this is held."""
        return self.engine.claim_server()

    def join(self) -> Presence:
        """Start as a server. Several may share a PostgreSQL database, but not a file."""
        self.server = self.engine.join()
        return self.server

    @contextmanager
    def _at_work(self, run: str, origin: str) -> Iterator[None]:
        """Other servers must be able to tell that this run is in good hands before they see it."""
        if self.server is None or origin not in SERVED:
            yield
            return
        try:
            self.server.hold(run)
            yield
        except BaseException:
            self.server.let_go(run)
            raise

    def _let_go(self, run: str) -> None:
        if self.server:
            self.server.let_go(run)

    def fail_interrupted(self) -> None:
        """Close the runs of servers that are gone. Call `join` first."""
        if self.server is None:
            raise RuntimeError("Only a server can tell which runs were interrupted")
        find = "SELECT id FROM evaluations WHERE status = 'running' AND origin IN (?, ?)"
        with self.read() as db:
            if all(self.server.alive(db, r["id"]) for r in db.execute(find, SERVED).fetchall()):
                return
        with self.write() as db:
            for row in db.execute(find, SERVED).fetchall():
                if self.server.alive(db, row["id"]):
                    continue
                self._fail(
                    db,
                    row["id"],
                    "The server stopped during this evaluation. Submit it again.",
                    True,
                )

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
        where, args = ["1 = 1"], list[Any]()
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
            where.append("(LOWER(name) LIKE LOWER(?) ESCAPE '\\' OR id LIKE LOWER(?) ESCAPE '\\')")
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
                "p.rollout_bounds, "
                "COUNT(e.id) AS evaluations, "
                "COUNT(CASE WHEN e.verdict = 'approve' THEN 1 END) AS approved, "
                "COUNT(CASE WHEN e.verdict = 'block' THEN 1 END) AS blocked, "
                "COUNT(CASE WHEN e.verdict = 'insufficient_evidence' THEN 1 END) AS refused "
                "FROM projects p LEFT JOIN evaluations e ON e.project = p.slug "
                "GROUP BY p.slug ORDER BY p.slug != 'default', p.slug"
            ).fetchall()
        return [{**dict(r), "rollout_bounds": self._shown(r)} for r in rows]

    @staticmethod
    def _shown(row: Row) -> dict[str, Any] | None:
        found = bounds.in_force(row["rollout_bounds"], row["approvals_needed"])
        return found.to_dict() if found else None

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
        return {"slug": slug, "name": name, "created_at": created, "rollout_bounds": None, **counts}

    def set_approvals(self, slug: str, needed: int, actor: str) -> None:
        """How many people besides the submitter must approve a model of this project."""
        self.set_rules(slug, actor, approvals=needed)

    def set_bounds(self, slug: str, wanted: bounds.Bounds | None, actor: str) -> None:
        """How bold the plan of a rollout may be. None goes back to the default."""
        self.set_rules(slug, actor, limits=wanted.to_dict() if wanted else None, reset=not wanted)

    def set_rules(
        self,
        slug: str,
        actor: str,
        *,
        approvals: int | None = None,
        limits: Mapping[str, Any] | None = None,
        reset: bool = False,
    ) -> None:
        """Change either or both. If one is refused or the file is locked, neither is saved.

        Bounds that `limits` leaves out stay as they are. `reset` goes back to the default.
        """
        with self.write() as db:
            if approvals is not None:
                self._set_approvals(db, slug, approvals, actor)
            if limits is not None or reset:
                now_allowed = {} if reset else (bounds.of(db, slug) or bounds.SAFE).to_dict()
                wanted = None if reset else bounds.Bounds(**{**now_allowed, **(limits or {})})
                self._set_bounds(db, slug, wanted, actor)

    @staticmethod
    def _set_approvals(db: Database, slug: str, needed: int, actor: str) -> None:
        if not 0 <= needed <= MAX_APPROVALS:
            raise ContractError(f"Approvals needed must be from 0 to {MAX_APPROVALS}")
        row = db.execute("SELECT approvals_needed FROM projects WHERE slug = ?", (slug,)).fetchone()
        if not row:
            raise NotFound(f"No project '{slug}'")
        if row["approvals_needed"] == needed:
            return
        people = db.execute(
            "SELECT (SELECT COUNT(*) FROM keys WHERE role IN ('submitter', 'admin') "
            "AND kind = 'person' AND revoked_at IS NULL) "
            "+ (SELECT COUNT(*) FROM people WHERE blocked_at IS NULL)"
        ).fetchone()[0]
        if needed and people <= needed:  # nobody could ever start a rollout
            raise Conflict(
                f"This needs at least {needed + 1} access keys of persons with the submitter "
                "or admin role, or people who have signed in with a company account. "
                f"There are {people}."
            )
        db.execute("UPDATE projects SET approvals_needed = ? WHERE slug = ?", (needed, slug))
        detail = {"approvals_needed": needed, "before": row["approvals_needed"]}
        add_event(db, actor, "project.approvals_changed", slug, detail)

    @staticmethod
    def _set_bounds(db: Database, slug: str, wanted: bounds.Bounds | None, actor: str) -> None:
        text = canonical(wanted.to_dict()) if wanted else None
        row = db.execute("SELECT rollout_bounds FROM projects WHERE slug = ?", (slug,)).fetchone()
        if not row:
            raise NotFound(f"No project '{slug}'")
        before = row["rollout_bounds"]
        if before == text:
            return
        db.execute("UPDATE projects SET rollout_bounds = ? WHERE slug = ?", (text, slug))
        detail = {
            "bounds": wanted.to_dict() if wanted else None,
            "before": json.loads(before) if before else None,
        }
        add_event(db, actor, "project.bounds_changed", slug, detail)

    # Keys

    def add_key(
        self,
        key_id: str,
        name: str,
        role: str,
        secret_sha256: str,
        actor: str,
        kind: str = "service",
    ) -> dict[str, str | None]:
        name = name.strip()
        if not KEY_NAME.fullmatch(name) or name.lower() in RESERVED_NAMES:
            raise ContractError(
                "A key name needs 1 to 100 printable characters and cannot be "
                + ", ".join(sorted(RESERVED_NAMES))
            )
        if role not in ("viewer", "router", "submitter", "admin"):
            raise ContractError("Role must be viewer, router, submitter or admin")
        _check_kind(kind)
        if role == "router" and kind != "service":
            raise ContractError("A key with the router role belongs to a program, not a person")
        created = now()
        with self.write() as db:
            # Revoked names stay taken, so a name in the audit trail always means one key.
            if db.execute("SELECT 1 FROM keys WHERE name = ?", (name,)).fetchone():
                raise Conflict(f"A key named '{name}' already exists. Choose another name.")
            if db.execute("SELECT 1 FROM people WHERE name = ?", (name,)).fetchone():
                raise Conflict(f"'{name}' signs in with a company account. Choose another name.")
            db.execute(
                "INSERT INTO keys (id, name, role, secret_sha256, created_at, kind) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (key_id, name, role, secret_sha256, created, kind),
            )
            # The secret is stored as a digest. The trail gets a digest of that, to notice a change.
            mark = text_digest(secret_sha256)
            detail = {"name": name, "role": role, "kind": kind, "secret_mark": mark}
            add_event(db, actor, "key.created", key_id, detail)
        return {
            "id": key_id,
            "name": name,
            "role": role,
            "kind": kind,
            "created_at": created,
            "revoked_at": None,
        }

    def set_kind(self, key_id: str, kind: str, actor: str) -> None:
        """Say whose an older key is. Once only: what it submitted would change its meaning."""
        _check_kind(kind)
        with self.write() as db:
            row = db.execute("SELECT * FROM keys WHERE id = ?", (key_id,)).fetchone()
            if not row:
                raise NotFound("No such key. List keys to find its id.")
            if row["kind"] == kind:
                return
            if row["kind"] != "unknown":
                raise Conflict(
                    f"This key was made for a {_WHOSE[row['kind']]}, and that cannot change. "
                    "Create a new key instead."
                )
            db.execute("UPDATE keys SET kind = ? WHERE id = ?", (kind, key_id))
            add_event(db, actor, "key.kind_set", key_id, {"name": row["name"], "kind": kind})

    def list_keys(self) -> list[dict[str, Any]]:
        with self.read() as db:
            rows = db.execute(
                "SELECT id, name, role, kind, created_at, revoked_at FROM keys ORDER BY rowid"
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
        with self.read() as db:
            row = db.execute("SELECT seq FROM alert_position").fetchone()
        if row:
            return int(row["seq"])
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
                "WHERE seq < ? ORDER BY seq DESC LIMIT ?",
                (2**62 if before is None else before, limit),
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
        with self.read() as db:
            return check(self.engine, db)
