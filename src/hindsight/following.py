"""Did the traffic really move? Routers say what they do, and this judges what they say.

It covers routers that report, and nothing else. Traffic that reaches a model by another way
stays invisible, so no message here may claim more than "every router that reports".
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from .database import Database, Row
from .store import Conflict, Store, add_event, now

STOPPED = ("rolled_back", "aborted")
MAX_ROUTERS = 500  # of one rollout
RECENT = timedelta(days=1)  # older stops are no longer watched
FORGET = 3600  # seconds after a router of a running rollout fell silent
PATIENCE = 3  # answers that may get lost before a router counts as ignoring them


@dataclass(frozen=True)
class Report:
    router: str  # a random name of one running router
    state: str
    share: float
    candidate: int  # requests since it applied this state and share
    control: int
    without_id: int
    max_age: float
    name: str | None = None
    leaving: bool = False


def _time(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _word(
    report: Row, row: Row, share: float, clock: datetime, awake: datetime | None
) -> str | None:
    """What a router is doing, or None if it was gone before the rollout stopped.

    Nobody could report before the server was `awake`, so that time is not held against a router.
    """
    patience = timedelta(seconds=report["max_age"])
    heard = _time(report["at"])
    if row["state"] not in STOPPED:
        if report["state"] == row["state"] == "completed" and report["share"] == share == 1:
            return "following"  # it needs no more answers
        if clock - heard > patience + timedelta(seconds=5):
            return "silent"
        return "following" if report["share"] == share else "changing"
    stopped = _time(row["updated_at"])
    # Without news a router falls back to the current model, but a finished rollout it keeps.
    if heard < stopped - patience and report["state"] != "completed":
        return None
    if report["state"] in STOPPED and not report["candidate"] and not report["share"]:
        return "stopped"
    if report["told"] >= PATIENCE:
        return "ignoring"
    # Reports may cross with the stop, so the wait starts at whichever came later.
    return "silent" if clock - max(stopped, heard, awake or heard) > patience else "waiting"


def routers(
    db: Database, row: Row, share: float, awake: datetime | None = None
) -> list[dict[str, Any]]:
    clock = datetime.now(UTC)
    out = []
    for r in db.execute(
        "SELECT * FROM router_reports WHERE rollout_id = ? ORDER BY name, router", (row["id"],)
    ):
        word = _word(r, row, share, clock, awake)
        if word is None:
            continue
        out.append(
            {
                "name": r["name"],
                "status": word,
                **{k: r[k] for k in ("router", "at", "share", "candidate", "control")},
                "without_id": r["without_id"],
            }
        )
    return out


def _recorded(db: Database, rollout_id: str, action: str) -> bool:
    found = db.execute(
        "SELECT 1 FROM events WHERE subject = ? AND action = ?", (rollout_id, action)
    )
    return found.fetchone() is not None


def _conclude(db: Database, row: Row, awake: datetime | None = None) -> None:
    """Record, once each, that a stop was followed or that it may not have been."""
    if row["state"] not in STOPPED:
        return
    seen = routers(db, row, 0.0, awake)
    words = [r["status"] for r in seen]
    if words and set(words) == {"stopped"}:
        if not _recorded(db, row["id"], "rollout.router_followed"):
            detail = {"routers": len(seen), "requests": sum(r["control"] for r in seen)}
            add_event(db, "system", "rollout.router_followed", row["id"], detail)
        return
    ignoring, silent = words.count("ignoring"), words.count("silent")
    if (ignoring or silent) and not _recorded(db, row["id"], "rollout.router_problem"):
        reasons = [
            f"{_routers(ignoring)} still sent traffic after being told to stop."
            if ignoring
            else "",
            f"{_routers(silent)} went silent before confirming the stop." if silent else "",
        ]
        detail = {"reason": " ".join(r for r in reasons if r)}
        add_event(db, "system", "rollout.router_problem", row["id"], detail)


def _routers(n: int) -> str:
    return "1 router" if n == 1 else f"{n} routers"


def _forget(db: Database, rollout_id: str) -> None:
    clock = datetime.now(UTC)
    rows = db.execute(
        "SELECT router, at, max_age FROM router_reports WHERE rollout_id = ?", (rollout_id,)
    ).fetchall()
    for r in rows:
        if (clock - datetime.fromisoformat(r["at"])).total_seconds() > r["max_age"] + FORGET:
            db.execute(
                "DELETE FROM router_reports WHERE rollout_id = ? AND router = ?",
                (rollout_id, r["router"]),
            )


def note(db: Database, row: Row, report: Report, actor: str) -> None:
    """Save the newest report of a router, inside the caller's transaction."""
    key = (row["id"], report.router)
    ended = row["state"] in STOPPED
    if report.leaving and not (ended and report.state in STOPPED):
        db.execute("DELETE FROM router_reports WHERE rollout_id = ? AND router = ?", key)
        _conclude(db, row)
        return
    old = db.execute(
        "SELECT told FROM router_reports WHERE rollout_id = ? AND router = ?", key
    ).fetchone()
    if old is None:
        if not ended:  # after a stop, a router that vanished must stay in view
            _forget(db, row["id"])
        count = db.execute(
            "SELECT COUNT(*) FROM router_reports WHERE rollout_id = ?", (row["id"],)
        ).fetchone()[0]
        if count >= MAX_ROUTERS:
            raise Conflict(f"This rollout already has {MAX_ROUTERS} routers")
    told = old["told"] if old else 0
    db.execute(
        "INSERT INTO router_reports (rollout_id, router, name, at, state, share, "
        "candidate, control, without_id, max_age, told) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (rollout_id, router) DO UPDATE SET name = excluded.name, at = excluded.at, "
        "state = excluded.state, share = excluded.share, candidate = excluded.candidate, "
        "control = excluded.control, without_id = excluded.without_id, "
        "max_age = excluded.max_age, told = excluded.told",
        (
            *key,
            report.name or actor,
            now(),
            report.state,
            report.share,
            report.candidate,
            report.control,
            report.without_id,
            report.max_age,
            told,
        ),
    )
    _conclude(db, row)
    if ended:  # the answer to this report carries the stop
        db.execute(
            "UPDATE router_reports SET told = told + 1 WHERE rollout_id = ? AND router = ?", key
        )


def watch(store: Store, awake: datetime | None = None) -> None:
    """Notice routers that went silent. Nothing else would, because silence sends no request."""
    since = (datetime.now(UTC) - RECENT).isoformat(timespec="seconds")
    find = (
        "SELECT * FROM rollouts r WHERE state IN ('rolled_back', 'aborted') AND updated_at > ? "
        "AND EXISTS (SELECT 1 FROM router_reports WHERE rollout_id = r.id) AND NOT EXISTS "
        "(SELECT 1 FROM events WHERE subject = r.id AND action = 'rollout.router_problem')"
    )
    with store.read() as db:
        late = [
            row["id"]
            for row in db.execute(find, (since,)).fetchall()
            if any(r["status"] == "silent" for r in routers(db, row, 0.0, awake))
        ]
    for rollout_id in late:
        with store.write() as db:
            row = db.execute("SELECT * FROM rollouts WHERE id = ?", (rollout_id,)).fetchone()
            _conclude(db, row, awake)
