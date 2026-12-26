"""Release policies kept under a name, as numbered versions that never change.

An evaluation is not tied to a version when it starts. It is matched afterwards by its rules, so a
policy file from a repository and the same rules saved here count as the same version.
"""

from __future__ import annotations

import hashlib
from typing import Any

from .changes import changes
from .config import parse_policy, rules_id
from .database import Database, Row
from .errors import ContractError
from .store import SLUG, Conflict, NotFound, Store, add_event, now

MAX_TEXT = 64 * 1024
MAX_NOTE = 200
_SELECT = (
    "SELECT project, name, version, policy_toml, rules_id, note, actor, created_at FROM policies "
    "WHERE project = ? AND name = ? "
)


def between(old: str, new: str) -> list[dict[str, str]]:
    return [c._asdict() for c in changes(parse_policy(old), parse_policy(new))]


def _newest(db: Database, project: str, name: str) -> Row | None:
    row: Row | None = db.execute(
        _SELECT + "ORDER BY version DESC LIMIT 1",
        (project, name),
    ).fetchone()
    return row


def save(
    store: Store, project: str, name: str, text: str, actor: str, note: str = ""
) -> dict[str, Any]:
    """Add the next version. The same rules twice in a row are refused, as nothing changed."""
    note = note.strip()
    if not SLUG.fullmatch(name):
        raise ContractError("A policy name uses a-z, 0-9 and '-', at most 63 characters")
    if len(note) > MAX_NOTE or not note.isprintable():
        raise ContractError(f"A note is one line of at most {MAX_NOTE} characters")
    if len(text.encode()) > MAX_TEXT:
        raise ContractError("The policy is too large")
    rules = rules_id(parse_policy(text))
    with store.write() as db:
        if not db.execute("SELECT 1 FROM projects WHERE slug = ?", (project,)).fetchone():
            raise NotFound(f"No project '{project}'")
        last = _newest(db, project, name)
        if last and last["rules_id"] == rules:
            raise Conflict(f"These are the rules of version {last['version']}. Nothing changed.")
        version = last["version"] + 1 if last else 1
        db.execute(
            "INSERT INTO policies (project, name, version, policy_toml, rules_id, note, actor, "
            "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (project, name, version, text, rules, note, actor, now()),
        )
        detail = {
            "version": version,
            "rules_id": rules,
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "note": note,
        }
        add_event(db, actor, "policy.saved", f"{project}/{name}", detail)
    return {
        "project": project,
        "name": name,
        "version": version,
        "changes": between(last["policy_toml"], text) if last else [],
    }


def listed(store: Store, project: str | None = None) -> list[dict[str, Any]]:
    """The newest version of every policy."""
    with store.read() as db:
        rows = db.execute(
            "SELECT project, name, version, note, actor, created_at FROM policies p "
            "WHERE project = COALESCE(?, project) AND version = (SELECT MAX(version) "
            "FROM policies n WHERE n.project = p.project AND n.name = p.name) "
            "ORDER BY project, name",
            (project,),
        ).fetchall()
    return [dict(r) for r in rows]


def history(store: Store, project: str, name: str) -> list[dict[str, Any]]:
    """Every version, newest first, each with what changed since the one before."""
    with store.read() as db:
        rows = db.execute(
            _SELECT + "ORDER BY version",
            (project, name),
        ).fetchall()
    if not rows:
        raise NotFound(f"No policy '{name}' in project '{project}'")
    before = [None, *rows[:-1]]
    return [
        {**dict(row), "changes": between(old["policy_toml"], row["policy_toml"]) if old else []}
        for old, row in zip(before, rows, strict=True)
    ][::-1]


def get(store: Store, project: str, name: str, version: int | None = None) -> dict[str, Any]:
    """One version, or the newest."""
    with store.read() as db:
        row = _newest(db, project, name)
        if row is None:
            raise NotFound(f"No policy '{name}' in project '{project}'")
        if version is not None and version != row["version"]:
            row = db.execute(
                _SELECT + "AND version = ?",
                (project, name, version),
            ).fetchone()
            if row is None:
                raise NotFound(f"Policy '{name}' has no version {version}")
        return dict(row)


def compare(store: Store, project: str, name: str, old: int, new: int) -> list[dict[str, str]]:
    first, second = (get(store, project, name, v)["policy_toml"] for v in (old, new))
    return between(first, second)


def matching(store: Store, run: str) -> dict[str, Any] | None:
    """The newest saved version, in the same project, with the rules of this evaluation."""
    with store.read() as db:
        row = db.execute(
            "SELECT p.project, p.name, p.version, (SELECT MAX(version) FROM policies n "
            "WHERE n.project = p.project AND n.name = p.name) AS newest "
            "FROM evaluations e JOIN policies p "
            "ON p.project = e.project AND p.rules_id = e.rules_id "
            "WHERE e.id = ? ORDER BY p.created_at DESC, p.rowid DESC LIMIT 1",
            (run,),
        ).fetchone()
    return dict(row) if row else None
