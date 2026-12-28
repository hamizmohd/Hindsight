"""Everything that is known about one model: verdicts, rollouts, and how its rules changed.

A model is what a team calls by one name in one project. The name comes from the policy file.
"""

from __future__ import annotations

import json
from itertools import pairwise
from typing import Any

from . import rechecks, service
from .database import Database, Row
from .errors import ContractError
from .policies import between
from .store import NotFound, Store

MOST = 200  # evaluations, newest first
EVENTS = (
    "evaluation.finished",
    "evaluation.failed",
    "release.approved",
    "release.withdrawn",
    "rollout.started",
    "rollout.advanced",
    "rollout.split_mismatch",
    "rollout.unreachable",
    "rollout.rolled_back",
    "rollout.completed",
    "rollout.aborted",
    "rollout.aged",
    "rollout.watch_mismatch",
    "rollout.watch_ended",
    "rollout.router_checked",
    "rollout.router_followed",
    "rollout.router_problem",
    "recheck.started",
    "recheck.late",
    "recheck.refused",
    "recheck.stopped",
)
DETAILS = ("verdict", "share", "reason")  # what a timeline needs of an event


def _rules(rows: list[Row]) -> list[dict[str, Any]]:
    """Each time this model was judged by other rules than the time before, newest first."""
    found = []
    for old, new in pairwise(rows):
        if old["rules_id"] == new["rules_id"]:
            continue
        try:
            what = between(old["policy_toml"], new["policy_toml"])
        except ContractError:  # rules of a much older version
            what = []
        found.append(
            {"id": new["id"], "at": new["created_at"], "by": new["actor"], "changes": what}
        )
    return found[::-1]


def _timeline(db: Database, subjects: list[str]) -> list[dict[str, Any]]:
    marks, actions = ",".join("?" * len(subjects)), ",".join("?" * len(EVENTS))
    events = db.execute(
        f"SELECT seq, at, actor, action, subject, detail FROM events "  # noqa: S608 - only marks
        f"WHERE subject IN ({marks}) AND action IN ({actions}) ORDER BY seq DESC LIMIT 500",
        (*subjects, *EVENTS),
    ).fetchall()
    return [
        {
            **{k: e[k] for k in ("seq", "at", "actor", "action", "subject")},
            "detail": {k: v for k, v in json.loads(e["detail"]).items() if k in DETAILS},
        }
        for e in events
    ]


def story(store: Store, project: str, name: str) -> dict[str, Any]:
    with store.read() as db:
        rows = db.execute(
            "SELECT id, seq, created_at, origin, project, name, status, verdict, actor, rules_id, "
            "policy_toml, primary_metric, look FROM evaluations WHERE project = ? AND name = ? "
            "ORDER BY seq DESC LIMIT ?",
            (project, name, MOST),
        ).fetchall()
        if not rows:
            raise NotFound(f"No model '{name}' in project '{project}'")
        total, first = db.execute(
            "SELECT COUNT(*), MIN(created_at) FROM evaluations WHERE project = ? AND name = ?",
            (project, name),
        ).fetchone()
        runs = [r["id"] for r in rows]
        rollouts = service.rollouts_of(db, runs)
        series = rechecks.of_model(db, project, name)
        newest = db.execute("SELECT * FROM evaluations WHERE id = ?", (runs[0],)).fetchone()
        return {
            "project": project,
            "name": name,
            "total": total,
            "since": first,
            "evaluations": [
                {
                    **{k: r[k] for k in r.keys() if k not in ("policy_toml", "primary_metric")},  # noqa: SIM118 - a Row yields values
                    "primary": json.loads(r["primary_metric"]) if r["primary_metric"] else None,
                }
                for r in rows
            ],
            "rollouts": rollouts,
            "rechecks": series,
            # An approval at the top of the page must not hide that it cannot be used.
            "blocked_by": (
                rechecks.newer_block(db, newest) if newest["verdict"] == "approve" else None
            ),
            "rules": _rules(rows[::-1]),
            "timeline": _timeline(db, runs + [r["id"] for r in rollouts + series]),
        }
