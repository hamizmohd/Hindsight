"""Does the saved state still say what the audit trail recorded?

The hash chain protects the events only. Without this, editing a verdict or a rollout in its own
table would leave the chain intact.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from . import aging
from .database import Database, Row, by_seq
from .rollout import RolloutPlan

ENDINGS = {
    "rollout.completed": "completed",
    "rollout.rolled_back": "rolled_back",
    "rollout.aborted": "aborted",
}


def verdict_problem(row: Row, finished: dict[str, Any] | None) -> str | None:
    """Compare an evaluation with its 'evaluation.finished' event."""
    if finished is None:
        if row["verdict"]:
            return "has a verdict that was never recorded"
        return "was closed without a record" if row["status"] == "done" else None
    if row["verdict"] != finished.get("verdict") or row["status"] != "done":
        return "shows a different verdict from the one recorded"
    digest = hashlib.sha256((row["report"] or "").encode()).hexdigest()
    if digest != finished.get("report_sha256"):
        return "has an altered report"
    seal = text_digest(row["signature"]) if row["signature"] else None
    return None if seal == finished.get("signature_sha256") else "has an altered signature"


def scales_of(report: dict[str, Any]) -> dict[str, str]:
    """Which metrics are 0 or 1 for every decision, so that people can read them as percentages.

    For such a metric, and hardly any other, the count of its rarer value follows from its mean.
    """
    seen = report.get("diagnostics", {})
    n, events = seen.get("decisions"), seen.get("events") or []
    scales = {}
    for metric, rarer in zip(report.get("metrics", []), events, strict=False):
        mean = metric.get("logged_mean")
        if n and mean is not None and 0 <= mean <= 1:
            ones = n * mean
            if abs(min(ones, n - ones) - rarer) <= 1e-6 * n:
                scales[metric["name"]] = "rate"
    return scales


def primary_of(report: dict[str, Any]) -> str | None:
    """The main result, saved apart so that lists need not read whole reports."""
    for m in report.get("metrics", []):
        if m.get("role") == "primary":
            effect = m.get("dr", {})
            return json.dumps(
                {
                    "name": m.get("name"),
                    **{k: effect.get(k) for k in ("estimate", "low", "high")},
                    "min_improvement": m.get("min_improvement"),
                    "direction": m.get("direction"),
                    "scale": scales_of(report).get(m.get("name")),
                },
                allow_nan=False,
            )
    return None


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def decision_digest(stage: int, share: float, decision: str) -> str:
    return text_digest(json.dumps([stage, share, decision]))


def finished_event(db: Database, run: str) -> dict[str, Any] | None:
    row = db.execute(
        "SELECT detail FROM events WHERE subject = ? AND action = 'evaluation.finished'", (run,)
    ).fetchone()
    return json.loads(row["detail"]) if row else None


_COUNTED = ("requests", "answered", "unmeasured")
_FALLBACKS = ("rollout_id", "stage", *_COUNTED, "recent_requests", "recent_answered", "at")


def fallback_seal(row: Row | dict[str, Any]) -> str:
    """Reports of routers are no events, as they come every few seconds. This shows whether their
    sums were edited. See also `counted`."""
    return text_digest(json.dumps([row[k] for k in (*_FALLBACKS, "warned")]))


def counted(row: Row) -> dict[str, int]:
    """What an event says of the fallbacks so far. They only grow, so there can never be less."""
    return {k: int(row[k]) for k in _COUNTED}


def _times(db: Database, last: int) -> str:
    """One digest of when all evaluations up to this number began."""
    digest = hashlib.sha256()
    for row in by_seq(db, "SELECT seq, id, created_at FROM evaluations", 1000):
        if row["seq"] <= last:
            digest.update(json.dumps([row["id"], row["created_at"]]).encode())
    return digest.hexdigest()


def _bodies(observations: list[tuple[str, str]]) -> str:
    """One digest of what a rollout was told, for reports whose events do not say it."""
    return text_digest(json.dumps(sorted(observations)))


def seal_older(db: Database) -> dict[str, Any] | None:
    """What events did not say before 2.10, as the upgrade finds it. None for a new database."""
    keys = {r["id"]: text_digest(r["secret_sha256"]) for r in db.execute("SELECT * FROM keys")}
    last = db.execute("SELECT MAX(seq) FROM evaluations").fetchone()[0]
    if not keys and last is None and not db.execute("SELECT 1 FROM sessions").fetchone():
        return None
    fallbacks = [
        {"rollout": r["rollout_id"], "stage": r["stage"], **counted(r)}
        for r in db.execute("SELECT * FROM fallbacks ORDER BY rollout_id, stage")
    ]
    last = last or 0
    marks = "SELECT id, secret_sha256 FROM sessions"
    seen: dict[str, list[tuple[str, str]]] = {}
    for o in db.execute("SELECT rollout_id, key, body_sha256 FROM observations"):
        seen.setdefault(o["rollout_id"], []).append((o["key"], o["body_sha256"]))
    return {
        "secret_marks": keys,
        "session_marks": {r["id"]: text_digest(r["secret_sha256"]) for r in db.execute(marks)},
        "observations": {rollout: _bodies(kept) for rollout, kept in seen.items()},
        "last_seq": last,
        "times_sha256": _times(db, last),
        "fallbacks": fallbacks,
    }


def migrated_rows(db: Database) -> int:
    """Evaluations up to this number came from version 1, which kept no events."""
    row = db.execute(
        "SELECT detail FROM events WHERE action = 'database.migrated' ORDER BY seq LIMIT 1"
    ).fetchone()
    if not row:
        return 0
    detail = json.loads(row["detail"])
    return int(detail.get("last_seq", detail["evaluations"]))


class _Rollout:
    """The state and totals that the recorded events lead to, built one event at a time."""

    def __init__(self, start: dict[str, Any], metrics: list[Any]):
        self.start, self.state = start, "running"
        self.limits = start.get("metrics", metrics)
        zero = [0.0] * len(self.limits)
        arm = {"count": 0, "total": zero, "total_squares": zero}
        self.seals: list[str | None] = []  # None: recorded before decisions were sealed
        self.starts: str | None = None  # None: from before 2.9, which kept none
        self.watching, self.periods, self.health = False, [], None  # type: ignore[var-annotated]
        self.fallbacks: dict[int, dict[str, int]] = {}  # by step
        self.observed: dict[str, str | None] = {}  # what was reported, by key
        self.stages = [{"share": start["plan"]["stages"][0], "candidate": arm, "control": arm}]

    def add(self, action: str, detail: dict[str, Any]) -> None:
        last = self.stages[-1]
        if action in ("rollout.observed", "rollout.advanced", "rollout.confirmed"):
            self.seals.append(detail.get("decision_sha256"))
            self.starts = detail.get("starts_sha256")
            if "fallbacks" in detail:
                step = len(self.stages) - (action != "rollout.advanced")  # those of the new step
                self.fallbacks[step] = detail["fallbacks"]
        if action in ("rollout.observed", "rollout.watched") and detail["source"] == "reported":
            self.observed[detail["key"]] = detail.get("body_sha256")  # None: from before 2.10
        if action == "rollout.observed":
            for name in ("candidate", "control"):
                old, new = last[name], detail[name]
                last[name] = {
                    "count": old["count"] + new["count"],
                    **{
                        f: [a + b for a, b in zip(old[f], new[f], strict=True)]
                        for f in ("total", "total_squares")
                    },
                }
        elif action == "rollout.advanced":
            self.stages.append({**last, "share": detail["share"]})
        elif action in ENDINGS:
            self.state = ENDINGS[action]
            self.watching = self.state == "completed" and self.start["plan"].get("holdback", 0) > 0
        elif action == "rollout.watched":
            plan = RolloutPlan(min_units_per_stage=self.start["plan"]["min_units_per_stage"])
            self.periods = aging.add(self.periods, detail, aging.period_units(plan))
            self.health = detail["health_sha256"]
        elif action == "rollout.watch_ended":
            self.watching = False


def _decision_problem(db: Database, row: Row, seals: list[str | None]) -> str | None:
    last, count = None, 0
    for h in db.execute(
        "SELECT stage, share, decision FROM rollout_history WHERE rollout_id = ? ORDER BY seq",
        (row["id"],),
    ):
        if count >= len(seals):
            return "has a history entry that was never recorded"
        if seals[count] not in (None, decision_digest(h["stage"], h["share"], h["decision"])):
            return "has an altered decision history"
        last, count = h["decision"], count + 1
    if count != len(seals):
        return "has missing history entries"
    return None if last == row["decision"] else "shows a different decision from its history"


def _reports_problem(db: Database, row: Row, seen: _Rollout, sealed: str | None) -> str | None:
    """Router reports and observation keys, which keep a retry from counting twice."""
    left = dict(seen.fallbacks)
    for f in db.execute("SELECT * FROM fallbacks WHERE rollout_id = ?", (row["id"],)):
        least = left.pop(f["stage"], {})
        if f["seal"] != fallback_seal(f) or any(f[k] < n for k, n in least.items()):
            return "has altered numbers of fallbacks"
    if left:
        return "has lost its numbers of fallbacks"
    keys, older = dict(seen.observed), []
    for o in db.execute(
        "SELECT key, body_sha256 FROM observations WHERE rollout_id = ?", (row["id"],)
    ):
        if o["key"] not in keys:
            return "has an observation key that was never recorded"
        recorded = keys.pop(o["key"])
        if recorded is None:
            older.append((o["key"], o["body_sha256"]))
        elif recorded != o["body_sha256"]:
            return "has an altered observation key"
    if keys:
        return "has lost an observation key, so the same results could be counted twice"
    if older and _bodies(older) != sealed:
        return "has an altered observation key from before version 2.10"
    return None


def account_mark(issuer: str, subject: str) -> str:
    """Tells accounts apart in the audit trail, without naming them there."""
    return text_digest(json.dumps([issuer, subject]))


def state_problem(db: Database) -> str | None:
    """The first difference between the tables and the events, in words, or None."""
    old = migrated_rows(db)
    recorded: dict[str, dict[str, Any]] = {}
    begun: dict[str, dict[str, Any]] = {}
    failed, created, revoked, projects, derived = set(), {}, set(), {}, {}
    needed: dict[str, int] = {}
    approved: dict[tuple[str, str], Any] = {}
    allowed: dict[str, Any] = {}
    kinds: dict[str, str] = {}
    sealed: dict[str, Any] = {}
    runs: dict[str, tuple[str, str]] = {}
    policies: dict[tuple[str, int], tuple[str, ...]] = {}
    people: dict[str, dict[str, Any]] = {}
    sessions: dict[str, dict[str, Any]] = {}
    rollouts: dict[str, _Rollout] = {}
    series: dict[str, dict[str, Any]] = {}
    saved = {r["id"]: r["metrics"] for r in db.execute("SELECT id, metrics FROM rollouts")}
    for e in by_seq(db, "SELECT seq, actor, action, subject, detail FROM events", 1000):
        action, subject, detail = e["action"], e["subject"], json.loads(e["detail"])
        if action == "evaluation.started":
            begun[subject] = {**detail, "actor": e["actor"]}
            if "recheck_id" in detail:
                series[detail["recheck_id"]]["late"] = False
        elif action == "recheck.started":
            series[subject] = {**detail, "actor": e["actor"], "late": False, "stopped": False}
        elif action == "recheck.late":
            series[subject]["late"] = True
        elif action == "recheck.stopped":
            series[subject]["stopped"] = True
        elif action == "project.created":
            projects[subject] = detail["name"]
        elif action == "project.approvals_changed":
            needed[subject] = detail["approvals_needed"]
        elif action == "project.bounds_changed":
            allowed[subject] = detail["bounds"]
        elif action == "database.sealed":
            sealed = detail
            for f in detail["fallbacks"]:
                rollouts[f["rollout"]].fallbacks[f["stage"]] = {k: f[k] for k in _COUNTED}
        elif action == "policy.saved":
            fields = (detail["rules_id"], detail["sha256"], detail["note"], e["actor"])
            policies[subject, detail["version"]] = fields
        elif action == "release.approved":
            approved[subject, e["actor"]] = detail.get("bounds")
        elif action == "release.withdrawn":
            approved.pop((subject, e["actor"]), None)
        elif action == "log.derived":
            derived[subject] = detail["parent"]
        elif action == "evaluation.finished":
            recorded[subject] = detail
        elif action == "evaluation.failed":
            failed.add(subject)
        elif action == "key.created":
            created[subject] = (detail["name"], detail["role"], detail.get("secret_mark"))
            older = "service" if detail["role"] == "router" else "unknown"
            kinds[subject] = detail.get("kind", older)
        elif action == "key.kind_set":
            kinds[subject] = detail["kind"]
        elif action == "key.revoked":
            revoked.add(subject)
        elif action == "person.added":
            people[subject] = {**detail, "blocked": False}
        elif action in ("person.blocked", "person.allowed"):
            people[subject]["blocked"] = action == "person.blocked"
            sessions = {k: v for k, v in sessions.items() if v["person"] != subject}
        elif action == "session.started":
            sessions[subject] = detail
        elif action == "session.ended":
            sessions.pop(subject, None)
        elif action.startswith("rollout."):
            if action == "rollout.started":
                rollouts[subject] = _Rollout(detail, json.loads(saved.get(subject, "[]")))
            else:
                rollouts[subject].add(action, detail)

    for row in by_seq(db, "SELECT * FROM evaluations", 50):
        where = f"Evaluation {row['id']}"
        runs[row["id"]] = row["name"], row["project"]
        if row["id"] not in begun:
            if row["seq"] > old:
                return f"{where} was never recorded"
            continue
        start = begun.pop(row["id"])
        now = {**dict(row), "policy_sha256": text_digest(row["policy_toml"])}
        if row["recheck_id"] and "recheck_id" not in start:
            return f"{where} became a re-check without a record"
        if changed := [k for k, v in start.items() if now.get(k) != v]:
            return f"{where} has an altered {changed[0]}"
        if row["id"] in failed and row["status"] != "failed":
            return f"{where} failed, but no longer says so"
        if row["status"] == "failed" and row["id"] not in failed:
            return f"{where} was closed without a record"
        if problem := verdict_problem(row, recorded.get(row["id"])):
            return f"{where} {problem}"
        if row["report"] and row["primary_metric"] != primary_of(json.loads(row["report"])):
            return f"{where} shows a different main result from its report"
    if begun:
        return f"Evaluation {min(begun)} was removed"
    if sealed and _times(db, sealed["last_seq"]) != sealed["times_sha256"]:
        return "An evaluation from before version 2.10 shows another time than it did then"

    for row in db.execute("SELECT slug, name FROM projects WHERE slug != 'default'"):
        if projects.pop(row["slug"], None) != row["name"]:
            return f"Project {row['slug']} differs from its record"
    if projects:
        return f"Project {min(projects)} was removed"

    for row in db.execute("SELECT slug, approvals_needed, rollout_bounds FROM projects"):
        if json.loads(row["rollout_bounds"] or "null") != allowed.get(row["slug"]):
            return f"Project {row['slug']} has other bounds for rollouts than recorded"
        if row["approvals_needed"] != needed.get(row["slug"], 0):
            return f"Project {row['slug']} asks for a different number of approvals than recorded"
    given = {
        (r["evaluation_id"], r["actor"]): json.loads(r["bounds"] or "null")
        for r in db.execute("SELECT evaluation_id, actor, bounds FROM approvals")
    }
    if approved != given:
        return "An approval was added or removed without a record"

    for row in db.execute("SELECT * FROM policies"):
        text = hashlib.sha256(row["policy_toml"].encode()).hexdigest()
        key = (f"{row['project']}/{row['name']}", row["version"])
        if policies.pop(key, None) != (row["rules_id"], text, row["note"], row["actor"]):
            return f"Policy {key[0]}, version {key[1]}, differs from its record"
    if policies:
        gone = min(policies)
        return f"Policy {gone[0]}, version {gone[1]}, was removed"

    for row in db.execute("SELECT * FROM rechecks"):
        names = ("evaluation_id", "project", "name", "folder", "every_days", "actor")
        kept = {k: row[k] for k in names}
        kept |= {"late": bool(row["late"]), "stopped": row["stopped_at"] is not None}
        if series.pop(row["id"], None) != kept:
            return f"Re-check {row['id']} differs from its record"
    if series:
        return f"Re-check {min(series)} was removed"

    if derived != {r["fingerprint"]: r["parent"] for r in db.execute("SELECT * FROM derived_logs")}:
        return "The record of which logs were cut from others was altered"

    for row in db.execute("SELECT * FROM keys"):
        name, role, mark = created.pop(row["id"], (None, None, None))
        if (name, role) != (row["name"], row["role"]) or kinds[row["id"]] != row["kind"]:
            return f"Key {row['id']} differs from its record"
        mark = mark or sealed.get("secret_marks", {}).get(row["id"])
        if mark != text_digest(row["secret_sha256"]):
            return f"Key {row['id']} has another secret than the one it was made with"
        if (row["revoked_at"] is not None) != (row["id"] in revoked):
            return f"Key {row['id']} was revoked or restored without a record"
    if created:
        return f"Key {min(created)} was removed"

    for row in db.execute("SELECT * FROM people"):
        account = account_mark(row["issuer"], row["subject"])
        kept = {"name": row["name"], "account": account, "blocked": row["blocked_at"] is not None}
        if people.pop(row["id"], None) != kept:
            return f"The account of {row['name']} differs from its record"
    if people:
        return f"The account of {min(p['name'] for p in people.values())} was removed"
    for row in db.execute("SELECT * FROM sessions"):  # those that ran out are deleted silently
        kept = {"person": row["person_id"], "role": row["role"], "expires_at": row["expires_at"]}
        was = {"secret_mark": sealed.get("session_marks", {}).get(row["id"])}
        was |= sessions.get(row["id"], {})
        if was != {**kept, "secret_mark": text_digest(row["secret_sha256"])}:
            return f"Session {row['id']} differs from its record"

    for row in db.execute(
        "SELECT id, evaluation_id, name, project, state, stage, plan, metrics, totals, decision, "
        "watching, periods, health, starts FROM rollouts"
    ):
        where, seen = f"Rollout {row['id']}", rollouts.pop(row["id"], None)
        if seen is None:
            return f"{where} was never recorded"
        if seen.start["evaluation_id"] != row["evaluation_id"] or seen.start["plan"] != json.loads(
            row["plan"]
        ):
            return f"{where} has a different plan from the one recorded"
        if runs.get(row["evaluation_id"]) != (row["name"], row["project"]):
            return f"{where} has another name or project than its evaluation"
        if seen.limits != json.loads(row["metrics"]):
            return f"{where} has different limits from those recorded"
        if (row["state"], row["stage"]) != (seen.state, len(seen.stages) - 1):
            return f"{where} is not in the state its events lead to"
        if json.loads(row["totals"]) != seen.stages:
            return f"{where} has totals that differ from its observations"
        if (text_digest(row["starts"]) if row["starts"] != "[]" or seen.starts else None) != (
            seen.starts
        ):
            return f"{where} has altered starting points, which are used to find late harm"
        if bool(row["watching"]) != seen.watching:
            return f"{where} is watched, or no longer watched, without a record"
        if json.loads(row["periods"]) != seen.periods:
            return f"{where} has later totals that differ from its observations"
        if (text_digest(row["health"]) if row["health"] else None) != seen.health:
            return f"{where} has an altered judgement of how the model does now"
        if problem := _reports_problem(
            db, row, seen, sealed.get("observations", {}).get(row["id"])
        ):
            return f"{where} {problem}"
        if problem := _decision_problem(db, row, seen.seals):
            return f"{where} {problem}"
    if rollouts:
        return f"Rollout {min(rollouts)} was removed"
    return None
