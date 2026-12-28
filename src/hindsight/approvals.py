"""Other people must agree before a model goes live, if its project asks for it.

The number is a setting of the project that only admins change. In the release policy it would be up
to the person who submits the model.

An approval counts only if it says who gave it. That needs a personal access key or a company
account: `local`, `cli` and the shared token are open to several people. For the same reason, a
model submitted under one of those names needs one approval more, since one of the approvers may
have submitted it.

A re-check has two submitters: who submitted the model at first, and who sent the newer log together
with the model's probabilities. Often that is a job with a key of its own.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from .audit import finished_event, migrated_rows, verdict_problem
from .database import Database, Row
from .store import RESERVED_NAMES, Conflict, NotFound, Store, add_event, now

WAITING = timedelta(days=30)  # older ones are no longer brought to anyone's attention


def _submitters(db: Database, evaluation: Row) -> set[str] | None:
    """The names that cannot approve this. None if one of them does not say who it was."""
    names = {evaluation["actor"]}
    if evaluation["recheck_id"]:
        first = db.execute(
            "SELECT e.actor FROM evaluations e JOIN rechecks c ON c.evaluation_id = e.id "
            "WHERE c.id = ?",
            (evaluation["recheck_id"],),
        ).fetchone()
        names.add(first["actor"] if first else None)
    return None if any(not n or n in RESERVED_NAMES for n in names) else names


def standing(db: Database, evaluation: Row) -> dict[str, Any]:
    """How many approvals this evaluation needs, and who gave one."""
    needed = db.execute(
        "SELECT approvals_needed FROM projects WHERE slug = ?", (evaluation["project"],)
    ).fetchone()[0]
    if evaluation["origin"] == "demo":  # set by the server only; simulated data moves no traffic
        needed = 0
    submitters = _submitters(db, evaluation)
    unknown = submitters is None
    given = db.execute(
        "SELECT a.actor, a.at FROM approvals a WHERE a.evaluation_id = ? AND a.actor IN "
        "(SELECT name FROM keys WHERE revoked_at IS NULL "
        "UNION SELECT name FROM people WHERE blocked_at IS NULL) ORDER BY a.at, a.rowid",
        (evaluation["id"],),
    ).fetchall()
    given = [r for r in given if r["actor"] not in (submitters or ())]
    total = needed + unknown if needed else 0
    return {
        "needed": total,
        "submitter_unknown": bool(needed and unknown),
        "given": [{"by": r["actor"], "at": r["at"]} for r in given],
        "ready": len(given) >= total,
    }


def _refusal(db: Database, evaluation: Row, state: dict[str, Any], actor: str) -> str | None:
    """Why this person cannot approve, or None."""
    if not state["needed"]:
        return "This project does not ask for approvals"
    if actor in RESERVED_NAMES:
        return (
            "Approve with your own access key or company account, so that the record says who did"
        )
    if actor in (_submitters(db, evaluation) or ()):
        return "You submitted this model, so other people must approve it"
    if any(g["by"] == actor for g in state["given"]):
        return "You already approved this"
    return None


def _open(db: Database, run: str) -> Row:
    """An evaluation that can still gain or lose approvals."""
    row: Row | None = db.execute("SELECT * FROM evaluations WHERE id = ?", (run,)).fetchone()
    if row is None:
        raise NotFound("No such evaluation")
    if row["status"] != "done" or row["verdict"] != "approve":
        raise Conflict("Only a model that passed can be approved for a rollout")
    if db.execute("SELECT 1 FROM rollouts WHERE evaluation_id = ?", (run,)).fetchone():
        raise Conflict("The rollout of this model has already started")
    recorded = finished_event(db, run)
    problem = verdict_problem(row, recorded)
    if problem and (recorded or row["seq"] > migrated_rows(db)):
        raise Conflict(f"This evaluation {problem}. Evaluate the candidate again.")
    return row


def view(store: Store, run: str, actor: str) -> dict[str, Any] | None:
    """What the report page shows. None when there is nothing to approve."""
    with store.read() as db:
        try:
            row = _open(db, run)
        except (Conflict, NotFound):
            return None
        state = standing(db, row)
        if not state["needed"]:
            return None
        return {
            **state,
            "refusal": _refusal(db, row, state, actor),
            "mine": any(g["by"] == actor for g in state["given"]),
        }


def approve(store: Store, run: str, actor: str) -> dict[str, Any]:
    with store.write() as db:
        row = _open(db, run)
        if refusal := _refusal(db, row, standing(db, row), actor):
            raise Conflict(refusal)
        db.execute("INSERT INTO approvals VALUES (?, ?, ?)", (run, actor, now()))
        add_event(db, actor, "release.approved", run, {"report_of": row["name"]})
        return standing(db, row)


def withdraw(store: Store, run: str, actor: str) -> dict[str, Any]:
    with store.write() as db:
        row = _open(db, run)
        gone = db.execute(
            "DELETE FROM approvals WHERE evaluation_id = ? AND actor = ?", (run, actor)
        )
        if not gone.rowcount:
            raise Conflict("You have not approved this")
        add_event(db, actor, "release.withdrawn", run, {"report_of": row["name"]})
        return standing(db, row)


def waiting(store: Store, actor: str, limit: int = 50) -> list[dict[str, Any]]:
    """Models that passed and still need approvals, newest first."""
    since = (datetime.now(UTC) - WAITING).isoformat(timespec="seconds")
    with store.read() as db:
        rows = db.execute(
            "SELECT e.* FROM evaluations e JOIN projects p ON p.slug = e.project "
            "LEFT JOIN rollouts r ON r.evaluation_id = e.id "
            "WHERE p.approvals_needed > 0 AND e.verdict = 'approve' AND e.origin != 'demo' "
            "AND r.id IS NULL AND e.created_at >= ? "
            # A re-check that confirms an approval asks nobody to approve again.
            "AND NOT EXISTS (SELECT 1 FROM evaluations s WHERE s.verdict = 'approve' "
            "AND s.seq < e.seq AND (s.recheck_id = e.recheck_id OR s.id = "
            "(SELECT evaluation_id FROM rechecks WHERE id = e.recheck_id))) "
            "ORDER BY e.seq DESC LIMIT ?",
            (since, limit),
        ).fetchall()
        found = []
        for row in rows:
            state = standing(db, row)
            if not state["ready"]:
                item = {k: row[k] for k in ("id", "name", "project", "actor", "created_at")}
                found.append({**item, **state, "refusal": _refusal(db, row, state, actor)})
        return found


def require(db: Database, evaluation: Row) -> list[str]:
    """Refuse a rollout that lacks approvals. Returns who approved, for the record."""
    state = standing(db, evaluation)
    given = [g["by"] for g in state["given"]]
    if not state["ready"]:
        why = (
            " One more than usual, because it is not known who submitted it."
            if state["submitter_unknown"]
            else ""
        )
        raise Conflict(
            f"This model has {len(given)} of the {state['needed']} approvals it needs.{why}"
        )
    return given if state["needed"] else []
