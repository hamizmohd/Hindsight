"""People who sign in through a company account, and their sessions.

One account keeps one name for good, whatever it is called at the company later. Otherwise a person
could change their name there and approve their own model. A name is never given to a second one.
"""

from __future__ import annotations

import hashlib
import secrets
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from .audit import account_mark, text_digest
from .auth import Principal
from .database import Database
from .errors import ContractError
from .sso import Identity
from .store import RESERVED_NAMES, Conflict, NotFound, Store, add_event, now


def _digest(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


def _free_name(db: Database, wanted: str) -> str:
    """The name, or 'name (2)' if a key or another account has it."""
    number, name = 1, wanted
    while (
        name.lower() in RESERVED_NAMES
        or db.execute("SELECT 1 FROM keys WHERE name = ?", (name,)).fetchone()
        or db.execute("SELECT 1 FROM people WHERE name = ?", (name,)).fetchone()
    ):
        number += 1
        name = f"{wanted} ({number})"
    return name


def sign_in(store: Store, who: Identity, hours: float) -> str:
    """Returns the secret of a new session. Only its digest is saved."""
    secret, session = secrets.token_urlsafe(32), uuid.uuid4().hex
    ends = (datetime.now(UTC) + timedelta(hours=hours)).isoformat(timespec="seconds")
    with store.write() as db:
        db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now(),))
        row = db.execute(
            "SELECT * FROM people WHERE issuer = ? AND subject = ?", (who.issuer, who.subject)
        ).fetchone()
        if row and row["blocked_at"]:
            raise ContractError("Your account was blocked in Hindsight. Ask your administrator.")
        if row:
            person, name = row["id"], row["name"]
        else:
            person, name = uuid.uuid4().hex, _free_name(db, who.name)
            db.execute(
                "INSERT INTO people (id, issuer, subject, name, created_at) VALUES (?, ?, ?, ?, ?)",
                (person, who.issuer, who.subject, name, now()),
            )
            detail = {"name": name, "account": account_mark(who.issuer, who.subject)}
            add_event(db, name, "person.added", person, detail)
        db.execute(
            "INSERT INTO sessions (id, person_id, role, secret_sha256, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (session, person, who.role, _digest(secret), now(), ends),
        )
        add_event(
            db,
            name,
            "session.started",
            session,
            {
                "person": person,
                "role": who.role,
                "expires_at": ends,
                "secret_mark": text_digest(_digest(secret)),
            },
        )
    return secret


def principal(store: Store, secret: str) -> Principal | None:
    """Read on every request, so ending a session or blocking a person works at once."""
    with store.read() as db:
        row = db.execute(
            "SELECT s.id, s.role, p.name FROM sessions s JOIN people p ON p.id = s.person_id "
            "WHERE s.secret_sha256 = ? AND s.expires_at > ? AND p.blocked_at IS NULL",
            (_digest(secret), now()),
        ).fetchone()
    return Principal(row["name"], row["role"], row["id"]) if row else None


def sign_out(store: Store, session: str, actor: str) -> None:
    with store.write() as db:
        if db.execute("DELETE FROM sessions WHERE id = ?", (session,)).rowcount:
            add_event(db, actor, "session.ended", session, {})


def listed(store: Store) -> list[dict[str, Any]]:
    with store.read() as db:
        rows = db.execute(
            "SELECT p.id, p.name, p.created_at, p.blocked_at, "
            "(SELECT COUNT(*) FROM sessions s WHERE s.person_id = p.id AND s.expires_at > ?) "
            "AS sessions, (SELECT s.role FROM sessions s WHERE s.person_id = p.id "
            "AND s.expires_at > ? ORDER BY s.created_at DESC, s.id LIMIT 1) AS role "
            "FROM people p ORDER BY p.name",
            (now(), now()),
        ).fetchall()
    return [dict(r) for r in rows]


def set_blocked(store: Store, person: str, blocked: bool, actor: str) -> None:
    """Blocking ends every session. The name stays taken, so the history keeps its meaning."""
    with store.write() as db:
        row = db.execute("SELECT * FROM people WHERE id = ?", (person,)).fetchone()
        if row is None:
            raise NotFound("No such person. List people to find the id.")
        if (row["blocked_at"] is not None) == blocked:
            raise Conflict(f"{row['name']} is {'already' if blocked else 'not'} blocked")
        if blocked and row["name"] == actor:
            raise Conflict("You cannot block yourself")
        at = now() if blocked else None
        db.execute("UPDATE people SET blocked_at = ? WHERE id = ?", (at, person))
        if blocked:
            db.execute("DELETE FROM sessions WHERE person_id = ?", (person,))
        action = "person.blocked" if blocked else "person.allowed"
        add_event(db, actor, action, person, {"name": row["name"]})
