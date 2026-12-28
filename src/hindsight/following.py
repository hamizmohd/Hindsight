"""Did the traffic really move? Routers say what they do, and this judges what they say.

It covers routers that report, and nothing else. Traffic that reaches a model by another way
stays invisible, so no message here may claim more than "every router that reports".

Whether the new model could be reached is known a moment after a request was sent there, and
routers report only every few seconds. Results may come sooner, and a completed rollout is final.
So when results would let a rollout go further, `ask` notes that every router has to report once
more, and to know by then what became of all requests that it had sent. `unheard` counts those
that have not.
Nobody waits for routers that cannot tell, that fell silent, or that do not exist.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from datetime import UTC, datetime, timedelta
from typing import Any

from .audit import counted, fallback_seal
from .database import Database, Row
from .rollout import Fallbacks, RolloutPlan
from .store import Conflict, Store, add_event, now

STOPPED = ("rolled_back", "aborted")
MAX_ROUTERS = 500  # of one rollout
RECENT = timedelta(days=1)  # older stops are no longer watched
FORGET = 3600  # seconds after a router of a running rollout fell silent
FADES = 600.0  # seconds after which a request counts half in the recent share of fallbacks
CALM = 10  # fallbacks in a step before anyone is alerted, as the first few prove little
ASKED = -1  # as `due`: has not reported since it was asked. From 0: outcomes it must know first
LONGEST = 120.0  # seconds to wait for a router that reports, but never what it was asked for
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
    fallbacks: int | None = None  # to the new model but answered by the current one; None: unknown
    pending: int = 0  # to the new model, and not known yet whether they reached it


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
                **{k: r[k] for k in ("without_id", "fallbacks", "pending")},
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


def fallback_limit(row: Row) -> float:
    """Rollouts from before 2.9 have none in their plan, so they get the usual one."""
    plan = json.loads(row["plan"])
    return float(plan.get("max_fallback_share", RolloutPlan.max_fallback_share))


def _sums(db: Database, rollout_id: str, stage: int) -> Row | None:
    found: Row | None = db.execute(
        "SELECT * FROM fallbacks WHERE rollout_id = ? AND stage = ?", (rollout_id, stage)
    ).fetchone()
    return found


def unmeasured(db: Database, rollout_id: str, stage: int) -> int:
    """Requests to the new model in this step, from routers that cannot tell if it was reached."""
    row = _sums(db, rollout_id, stage)
    return int(row["unmeasured"]) if row else 0


def fallbacks(db: Database, rollout_id: str, stage: int) -> Fallbacks | None:
    """What the routers that can tell saw in this step, or None if nothing is known."""
    row = _sums(db, rollout_id, stage)
    if row is None or not row["requests"]:
        return None
    recent = _share(row["recent_answered"], row["recent_requests"])
    return Fallbacks(row["requests"], row["answered"], recent)


def recorded(db: Database, rollout_id: str, stage: int) -> dict[str, dict[str, int]]:
    """For the audit trail, with every decision that they went into."""
    row = _sums(db, rollout_id, stage)
    return {"fallbacks": counted(row)} if row else {}


def _known(report: Report) -> tuple[int, int, int]:
    """Requests to the new model with a known outcome, fallbacks among them, and unmeasured ones."""
    if report.fallbacks is None:
        return 0, 0, report.candidate
    known = max(report.candidate - report.pending, 0)
    return known, min(report.fallbacks, known), 0


def _share(answered: float, requests: float) -> float:
    """A request may be counted a moment before its fallback, and have faded by then."""
    return min(answered / requests, 1.0) if requests > 0 else 0.0


def _about(report: Row | Report, row: Row) -> bool:
    """Whether a report describes the step that the rollout is in."""
    said = report if isinstance(report, Report) else Report(**_fields(report))
    share = json.loads(row["plan"])["stages"][row["stage"]]
    return said.state == "running" and math.isclose(said.share, share, rel_tol=1e-9)


def _fields(row: Row) -> dict[str, Any]:
    return {f.name: row[f.name] for f in fields(Report) if f.name != "leaving"}


def ask(db: Database, row: Row) -> str:
    """Begin to wait for the routers. Returns the time."""
    for r in db.execute(
        "SELECT * FROM router_reports WHERE rollout_id = ?", (row["id"],)
    ).fetchall():
        cannot_tell = _about(r, row) and r["candidate"] and r["fallbacks"] is None
        db.execute(
            "UPDATE router_reports SET due = ? WHERE rollout_id = ? AND router = ?",
            (None if cannot_tell else ASKED, row["id"], r["router"]),
        )
    return datetime.now(UTC).isoformat()


def unheard(db: Database, row: Row, since: str) -> int:
    """How many routers the rollout still waits for."""
    clock = datetime.now(UTC)
    if (clock - _time(since)).total_seconds() > LONGEST:
        return 0
    share = json.loads(row["plan"])["stages"][row["stage"]]
    asked = db.execute(
        "SELECT * FROM router_reports WHERE rollout_id = ? AND due IS NOT NULL", (row["id"],)
    )
    return sum(_word(r, row, share, clock, None) != "silent" for r in asked)


def _due(row: Row, report: Report, old: Row | None) -> int | None:
    """What this router still owes after this report, or None."""
    if old is None or old["due"] is None or row["state"] != "running":
        return None
    due = int(old["due"])
    if not _about(report, row):
        return due
    if not report.candidate or report.fallbacks is None:
        return None  # it sent nothing there, or cannot tell
    if due == ASKED or report.candidate < due:  # or it began to count anew
        due = report.candidate
    return None if report.candidate - report.pending >= due else due


def _add_fallbacks(db: Database, row: Row, report: Report, old: Row | None) -> None:
    """Add what is new in this report. The sums outlive the router, which may restart any time."""
    stages = json.loads(row["plan"])["stages"]
    at = [i for i, share in enumerate(stages) if math.isclose(share, report.share, rel_tol=1e-9)]
    if report.state != "running" or not at:
        return
    requests, answered, mute = _known(report)
    if old and (old["state"], old["share"]) == (report.state, report.share):
        if report.candidate < old["candidate"]:
            return  # sent before the last one. Who begins to count anew has said "unknown" first
        seen = _known(Report(**_fields(old)))
        requests, answered, mute = (
            max(new - was, 0) for new, was in zip((requests, answered, mute), seen, strict=True)
        )
    if not requests and not answered and not mute:
        return
    clock, key = datetime.now(UTC), (row["id"], at[0])
    sums = _sums(db, *key)
    total, recent, warned = (requests, answered), (float(requests), float(answered)), 0
    if sums:
        keep = 0.5 ** (max((clock - _time(sums["at"])).total_seconds(), 0.0) / FADES)
        total = sums["requests"] + requests, sums["answered"] + answered
        recent = (
            sums["recent_requests"] * keep + requests,
            sums["recent_answered"] * keep + answered,
        )
        mute, warned = mute + sums["unmeasured"], sums["warned"]
    now_seen, limit = Fallbacks(*total, _share(recent[1], recent[0])), fallback_limit(row)
    problem = now_seen.problem(limit)
    if (
        problem
        and not warned
        and total[1] >= CALM
        and (row["state"], row["stage"]) == ("running", at[0])
    ):
        reason = f"{problem[0].upper()}{problem[1:]}"
        add_event(db, "system", "rollout.unreachable", row["id"], {"reason": reason})
        warned = 1
    elif not now_seen.problem(limit / 2):  # well below, so that hovering does not alert each time
        warned = 0
    values = dict(
        zip(
            ("rollout_id", "stage", "requests", "answered", "unmeasured", "recent_requests",
             "recent_answered", "at", "warned"),
            (*key, *total, mute, *recent, clock.isoformat(), warned),
            strict=True,
        )
    )  # fmt: skip
    db.execute(
        "INSERT INTO fallbacks (rollout_id, stage, requests, answered, unmeasured, "
        "recent_requests, recent_answered, at, warned, seal) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (rollout_id, stage) DO UPDATE SET requests = excluded.requests, answered = "
        "excluded.answered, unmeasured = excluded.unmeasured, "
        "recent_requests = excluded.recent_requests, "
        "recent_answered = excluded.recent_answered, at = excluded.at, warned = excluded.warned, "
        "seal = excluded.seal",
        (*values.values(), fallback_seal(values)),
    )


def note(db: Database, row: Row, report: Report, actor: str) -> None:
    """Save the newest report of a router, inside the caller's transaction."""
    key = (row["id"], report.router)
    ended = row["state"] in STOPPED
    old = db.execute(
        "SELECT * FROM router_reports WHERE rollout_id = ? AND router = ?", key
    ).fetchone()
    _add_fallbacks(db, row, report, old)
    if report.leaving and not (ended and report.state in STOPPED):
        db.execute("DELETE FROM router_reports WHERE rollout_id = ? AND router = ?", key)
        _conclude(db, row)
        return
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
        "candidate, control, without_id, max_age, told, fallbacks, pending, due) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (rollout_id, router) DO UPDATE SET name = excluded.name, at = excluded.at, "
        "state = excluded.state, share = excluded.share, candidate = excluded.candidate, "
        "control = excluded.control, without_id = excluded.without_id, "
        "max_age = excluded.max_age, told = excluded.told, fallbacks = excluded.fallbacks, "
        "pending = excluded.pending, due = excluded.due",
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
            report.fallbacks,
            report.pending,
            _due(row, report, old),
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
