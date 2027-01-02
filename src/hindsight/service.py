"""Audited evaluations and rollouts, shared by the CLI and the API."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

from . import aging, approvals, exposure, following, rechecks, signing, slates
from .audit import (
    decision_digest,
    finished_event,
    migrated_rows,
    scales_of,
    text_digest,
    verdict_problem,
)
from .compare import MAX_CANDIDATES, Comparison, compare
from .config import CROSS, ReleasePolicy, parse_policy, rules_id
from .continuous import evaluate_continuous
from .data import FileSource, file_sha256, log_fingerprint
from .database import Database, DatabaseLocked, Row
from .drift import check_recent, compare_contexts
from .errors import ContractError
from .following import STOPPED
from .gate import APPROVAL_SCREEN, MIN_EFFECTIVE_UNITS, PASSED, PASSED_WITH_GAPS, Report, evaluate
from .improve import improve
from .limits import never_missed, never_missed_in, refusal
from .rollout import (
    MIN_ARM_UNITS,
    Action,
    ArmTotals,
    Decision,
    LiveMetric,
    RolloutPlan,
    StageTotals,
    Start,
    decide,
    late_units,
    still_kept,
)
from .segments import MIN_BUCKETS, MIN_EFFECTIVE_SAMPLE
from .store import Conflict, NotFound, Store, add_event, canonical, now

log = logging.getLogger("hindsight")
MAX_HISTORY = 200  # decisions returned with a rollout, newest kept
MAX_STAGES = 20
ARMS = ("candidate", "control")


@dataclass(frozen=True)
class Job:
    run: str
    logs: Path
    candidate: Path
    policy: ReleasePolicy
    previous_candidates: int
    same_rules: bool
    recent: Path | None = None  # contexts the live system meets now
    look: int | None = None  # which re-check of a series this is, from 0

    @property
    def rules(self) -> ReleasePolicy:
        """The policy, with the part of the allowed error that this verdict may spend."""
        return rechecks.judged_by(self.policy, self.look)


def prepare(
    store: Store,
    logs: Path,
    candidate: Path,
    policy_toml: str,
    origin: str,
    *,
    project: str = "default",
    actor: str = "cli",
    recent: Path | None = None,
    parent: Path | None = None,
    batch: rechecks.Batch | None = None,
) -> Job:
    """`parent` is the log that `logs` was taken from: its budget and rules apply. `batch` says
    which series of re-checks this log belongs to."""
    policy = parse_policy(policy_toml)
    if key := signing.configured_key():
        signing.public_key(key)  # now, because a run that fails later has cost the user's time
    kind = policy.choice.kind if policy.choice else "action"
    if recent is not None and kind != "action":
        raise ContractError("A recent traffic file needs a policy with features")
    if kind == "action":
        FileSource(logs, candidate, policy)  # reject unusable files before recording a run
    if batch is None:  # the rules of a series are fixed, see judge_job
        _refuse_pointless(logs, policy)
    if recent is not None:
        check_recent(logs, recent, policy)
    identify = slates.log_fingerprint if kind == "list" else log_fingerprint
    fingerprint = identify(logs, policy)
    if parent is not None:
        store.derive(fingerprint, identify(parent, policy), actor)
    run, previous, same_rules, series = store.begin(
        origin=origin,
        name=policy.name,
        logs_sha=file_sha256(logs),
        fingerprint=fingerprint,
        candidate_sha=file_sha256(candidate),
        policy_toml=policy_toml,
        rules=rules_id(policy),
        project=project,
        actor=actor,
        place=(lambda db, run, log: rechecks.claim(db, run, batch, log)) if batch else None,
    )
    return Job(run, logs, candidate, policy, previous, same_rules, recent, series.get("look"))


def _verdict(job: Job) -> Report:
    shift = compare_contexts(job.logs, job.recent, job.policy) if job.recent else None
    source = FileSource(job.logs, job.candidate, job.policy)
    return evaluate(source, job.rules, job.previous_candidates, job.same_rules, recent=shift)


def _inputs(job: Job) -> dict[str, Any]:
    """What else the verdict depended on, so that it can be recomputed from the files alone."""
    return {
        "previous_candidates": job.previous_candidates,
        "same_rules": job.same_rules,
        "recent_sha256": file_sha256(job.recent) if job.recent else None,
        **({"recheck": job.look} if job.look is not None else {}),
    }


def _refuse_pointless(logs: Path, policy: ReleasePolicy) -> None:
    """Before a run is recorded, because the first run fixes the rules of a log."""
    if found := never_missed(logs, policy):
        raise ContractError(refusal(found))


def judge_job(job: Job) -> dict[str, Any]:
    """The full report. Reads files, writes nothing."""
    report = _report(job)
    # A series keeps its rules, and what they still protect may block. But passing a limit that
    # nothing could miss is no approval.
    passed_again = job.look is not None and report["verdict"] == "approve"
    if passed_again and (found := never_missed(job.logs, job.policy)):
        report["verdict"] = "insufficient_evidence"
        report.pop("approval_screen", None)
        report["summary"] = (
            f"{refusal(found)} A re-check keeps the rules it began with, so this one cannot "
            "approve. Start a new evaluation with a limit that can be missed."
            + report["summary"].removeprefix(PASSED).removeprefix(PASSED_WITH_GAPS)
        )
    return {**report, "inputs": _inputs(job)}


def _report(job: Job) -> dict[str, Any]:
    choice = job.policy.choice
    if choice is None:
        return _verdict(job).to_dict()
    given = (job.logs, job.candidate, job.rules, job.previous_candidates, job.same_rules)
    if choice.kind == "list":
        return slates.evaluate_slates(*given, outcomes=choice.outcomes)
    return evaluate_continuous(*given, bounds=choice.bounds)


@contextmanager
def _recorded(store: Store, job: Job) -> Iterator[None]:
    """However judging fails, the run must not stay open."""
    try:
        yield
    except ContractError as exc:
        store.fail(job.run, str(exc))
        raise
    except BaseException as exc:
        why = "Internal error. See the server log."
        if isinstance(exc, DatabaseLocked):
            why = "The database was locked, so the result could not be saved. Submit it again."
        try:
            store.fail(job.run, why, isinstance(exc, DatabaseLocked))
        except Exception:  # keep the first error; the run is failed later as abandoned
            log.exception("Could not mark run %s as failed", job.run)
        raise


SAVING = 4  # attempts to save a verdict while another program has locked the file


def _finish(store: Store, job: Job, report: dict[str, Any]) -> None:
    """Record the verdict, signed if a key is set. A verdict that should be signed but cannot be is
    not recorded at all: an unsigned one would look like a forgery."""
    key = signing.configured_key()
    for left in reversed(range(SAVING)):
        try:
            item = store.get(job.run) if key else None
            signature = signing.sign(item, report, key) if item and key else None
            return store.finish(job.run, report, signature)
        except DatabaseLocked:  # the work of minutes is worth more than one attempt
            if not left:
                raise
            log.warning("The database is locked. Trying again to save run %s", job.run)


def execute(store: Store, job: Job) -> dict[str, Any]:
    with _recorded(store, job):
        report = judge_job(job)
        _finish(store, job, report)
    return report


def suggest(
    store: Store,
    logs: Path,
    live: Path,
    policy_toml: str,
    out_dir: Path,
    *,
    project: str = "default",
    actor: str = "cli",
) -> dict[str, Any]:
    """Learn a policy on part of the log; judge and record it on the part it never saw."""
    policy = parse_policy(policy_toml)
    if policy.choice is not None:
        raise ContractError("Suggestions work for single actions only")
    _refuse_pointless(logs, policy)  # learning takes a while

    def judge(heldout: Path, candidate: Path) -> dict[str, Any]:
        job = prepare(
            store,
            heldout,
            candidate,
            policy_toml,
            "improve",
            project=project,
            actor=actor,
            parent=logs,
        )
        return execute(store, job) | {"run": job.run}

    return improve(logs, live, policy, out_dir, judge=judge)


def compare_candidates(
    store: Store,
    logs: Path,
    candidates: Mapping[str, Path],
    policy_toml: str,
    *,
    project: str = "default",
    actor: str = "cli",
) -> Comparison:
    """Judge and record each candidate, then compare them pair by pair."""
    if not 2 <= len(candidates) <= MAX_CANDIDATES:
        raise ContractError(f"Compare 2 to {MAX_CANDIDATES} candidates at a time")
    policy = parse_policy(policy_toml)
    if policy.choice is not None:
        raise ContractError("Comparing candidates works for single actions only")
    budget = policy.statistics.candidate_budget
    if len(candidates) > budget:
        raise ContractError(
            f"This compares {len(candidates)} candidates but candidate_budget is {budget}. "
            "Raise it before the log is first used, so the error rate covers all of them."
        )
    # Check every file first, so a bad one cannot leave a half-finished comparison behind.
    for path in candidates.values():
        FileSource(logs, path, policy)
    judged = []
    for name, path in candidates.items():
        job = prepare(store, logs, path, policy_toml, "cli", project=project, actor=actor)
        with _recorded(store, job):
            report = _verdict(job)
            _finish(store, job, {**report.to_dict(), "inputs": _inputs(job)})
        judged.append((name, report))
    return compare(judged)


# Rollouts. Each change reads, decides and writes inside one transaction, so an observation can
# never be judged against a stage that another process is changing.


def _parse_plan(given: Mapping[str, Any] | None) -> RolloutPlan:
    values = dict(given or {})
    values.pop("decisions_per_unit", None)  # converts the limits; decide() never sees it
    unknown = sorted(set(values) - {f.name for f in fields(RolloutPlan)})
    if unknown:
        raise ContractError(f"Unknown plan settings: {', '.join(unknown)}")
    if "stages" in values:
        if not isinstance(values["stages"], list | tuple) or len(values["stages"]) > MAX_STAGES:
            raise ContractError(f"Plan stages must be a list of at most {MAX_STAGES} shares")
        values["stages"] = tuple(values["stages"])
    return RolloutPlan(**values)


def _row(db: Database, rollout_id: str) -> Row:
    row: Row | None = db.execute(
        "SELECT r.*, e.origin FROM rollouts r JOIN evaluations e ON e.id = r.evaluation_id "
        "WHERE r.id = ?",
        (rollout_id,),
    ).fetchone()
    if row is None:
        raise NotFound("No such rollout")
    return row


def share_of(row: Row) -> float:
    """The share of users that should meet the new model now."""
    plan = json.loads(row["plan"])
    if row["state"] == "running":
        if row["decision"] and json.loads(row["decision"]).get("paused"):
            return 0.0
        return float(plan["stages"][row["stage"]])
    if row["state"] == "completed":
        return 1.0 - plan["holdback"] if row["watching"] else 1.0
    return 0.0


def _report_stage(row: Row) -> int | None:
    """Watching counts as one more stage, so that late results of the last one are refused."""
    if row["watching"]:
        return len(json.loads(row["plan"])["stages"])
    return int(row["stage"]) if row["state"] == "running" else None


def _period_units(plan: Mapping[str, Any]) -> int:
    return aging.period_units(_parse_plan(plan))


def _view(db: Database, row: Row, history: bool = True) -> dict[str, Any]:
    plan = json.loads(row["plan"])
    state = row["state"]
    share = share_of(row)
    periods = json.loads(row["periods"])
    full = bool(periods) and min(periods[-1][a]["count"] for a in ARMS) >= _period_units(plan)
    view = {
        **{k: row[k] for k in ("id", "evaluation_id", "project", "name", "state", "stage")},
        "plan": plan,
        "metrics": json.loads(row["metrics"]),
        "decision": json.loads(row["decision"]) if row["decision"] else None,
        "decision_counts": True,
        "traffic_share": share,
        "updated_at": row["updated_at"],
        "simulatable": row["origin"] == "demo" and bool(state == "running" or row["watching"]),
        "watching": bool(row["watching"]),
        "health": json.loads(row["health"]) if row["health"] else None,
        # What a reporter needs: the stage to send results for, and when to count users anew.
        "report_stage": _report_stage(row),
        "period": len(periods) - (0 if full or not periods else 1) if row["watching"] else None,
    }
    view["routers"] = following.routers(db, row, share)
    seen, limit = following.fallbacks(db, row["id"], row["stage"]), following.fallback_limit(row)
    problem = seen.problem(limit) if seen and state == "running" else None
    view["fallbacks"] = {
        "limit": limit,
        "requests": seen.requests if seen else 0,
        "answered": seen.answered if seen else None,  # None: nothing is known
        "unmeasured": following.unmeasured(db, row["id"], row["stage"]),
        "recent": seen.recent if seen else None,
        "too_high": bool(problem),
    }
    if problem and view["decision"] and view["decision"]["action"] == "advance":
        # It was given before the new model went away. The next results will change it for good.
        view["decision"] = {**view["decision"], "action": "hold", "reason": f"Hold: {problem}"}
    if state in STOPPED:
        checked = db.execute(  # a person's word goes before that of the routers
            "SELECT actor, at, action FROM events WHERE subject = ? AND action IN "
            "('rollout.router_checked', 'rollout.router_followed') ORDER BY action LIMIT 1",
            (row["id"],),
        ).fetchone()
        automatic = checked and checked["action"] == "rollout.router_followed"
        if automatic and any(r["status"] != "stopped" for r in view["routers"]):
            checked = None  # a router that was cut off came back and has not stopped
        view["router_checked"] = checked and {
            "by": checked["actor"],
            "at": checked["at"],
            "automatic": automatic,
        }
    if history:
        rows = db.execute(
            "SELECT at, stage, share, decision FROM rollout_history WHERE rollout_id = ? "
            "ORDER BY seq DESC LIMIT ?",
            (row["id"], MAX_HISTORY),
        ).fetchall()
        view["history"] = [
            {**dict(h), "decision": json.loads(h["decision"])} for h in reversed(rows)
        ]
        # Totals run on from stage to stage, but each stage needs its own units.
        now, *before = reversed(json.loads(row["totals"]))
        view["units"] = {
            name: now[name]["count"] - (before[0][name]["count"] if before else 0) for name in ARMS
        }
        saved = db.execute(
            "SELECT report FROM evaluations WHERE id = ?", (row["evaluation_id"],)
        ).fetchone()
        report = json.loads(saved["report"] or "{}")
        view["periods"] = [{a: p[a]["count"] for a in ARMS} for p in periods]
        view["period_units"] = _period_units(plan)
        view["scales"] = scales_of(report)
        roles = {m["name"]: m["role"] for m in report.get("metrics", [])}
        view["metrics"] = [{**m, "role": roles.get(m["name"])} for m in view["metrics"]]
        view["unit"] = report.get("policy", {}).get("columns", {}).get("cluster")
        if state == "aborted":
            event = db.execute(
                "SELECT actor, detail FROM events WHERE subject = ? AND action = 'rollout.aborted'",
                (row["id"],),
            ).fetchone()
            if event:
                reason = json.loads(event["detail"]).get("reason")
                view["aborted"] = {"by": event["actor"], "reason": reason}
    return view


def rollout_view(store: Store, rollout_id: str) -> dict[str, Any]:
    with store.read() as db:
        return _view(db, _row(db, rollout_id))


def list_rollouts(
    store: Store,
    project: str | None = None,
    limit: int = 100,
    offset: int = 0,
    state: str | None = None,
) -> list[dict[str, Any]]:
    with store.read() as db:
        ids = db.execute(
            "SELECT id FROM rollouts WHERE project = COALESCE(?, project) "
            "AND state = COALESCE(?, state) ORDER BY seq DESC LIMIT ? OFFSET ?",
            (project, state, limit, offset),
        ).fetchall()
        return [_view(db, _row(db, r["id"]), history=False) for r in ids]


def rollouts_of(db: Database, runs: list[str]) -> list[dict[str, Any]]:
    """The rollouts of these evaluations, newest first."""
    marks = ",".join("?" * len(runs))
    ids = db.execute(
        f"SELECT id FROM rollouts WHERE evaluation_id IN ({marks}) ORDER BY seq DESC",  # noqa: S608
        runs,
    ).fetchall()
    return [_view(db, _row(db, r["id"]), history=False) for r in ids]


def _logged_per_unit(report: Mapping[str, Any]) -> float:
    if not report["policy"]["columns"].get("cluster"):
        return 1.0
    seen = report["diagnostics"]
    return max(1.0, float(seen["decisions"] / max(seen["independent_units"], 1)))


def _events_per_unit(factor: float, report: Mapping[str, Any]) -> float:
    """How often a yes/no result can happen to one of the busier units. An average would hide what
    a few users with very many decisions can do."""
    logged = _logged_per_unit(report)
    busy = float(report["diagnostics"].get("busy_unit") or logged)  # None before 2.10
    if not report["policy"]["columns"].get("cluster") or busy < 1.3 * logged:  # that much is luck
        busy = logged
    return max(factor, busy, busy * factor / logged) * _results_per_decision(report)


def _results_per_decision(report: Mapping[str, Any]) -> float:
    """In a ranked list, every position can have a result of its own."""
    return float(report["diagnostics"].get("results_per_decision") or 1.0)


def _decisions_per_unit(plan: Mapping[str, Any] | None, report: Mapping[str, Any]) -> float:
    """Release limits are per decision, but live results are totals per unit, such as a user.

    A user who meets 5 decisions gains 5 times as much, so comparing one with the other would
    pass a model that misses its target.
    """
    given = (plan or {}).get("decisions_per_unit")
    logged = _logged_per_unit(report)
    if given is None:
        if not any(m["min_improvement"] for m in report["metrics"]):
            # 0 is 0 in any unit. But a user who fails 20 times must be expected, and without a
            # column for users the log cannot tell how many decisions one has.
            if (
                report["policy"]["columns"].get("cluster")
                or "rate" not in scales_of(dict(report)).values()
            ):
                return 1.0
            raise ContractError(
                "This log has no column for users, so the plan needs decisions_per_unit: how many "
                "decisions one unit, such as a user, will meet. Say 1 if each has only one."
            )
        raise ContractError(
            "This policy has limits per decision, so the plan needs decisions_per_unit: how many "
            f"decisions one unit, such as a user, will meet. In the log it was {logged:.3g}."
        )
    # Every reported unit made at least one decision. Far above the log, a limit means nothing.
    most = 4 * logged
    if isinstance(given, bool) or not isinstance(given, int | float) or not 1 <= given <= most:
        raise ContractError(
            f"decisions_per_unit must be from 1 to {most:.3g}, four times what the log shows. If "
            "users really decide more often, set columns.cluster and evaluate a newer log."
        )
    return float(given)


def _check_prior_approval(report: Mapping[str, Any]) -> None:
    """Require the evidence used by the current approval checks."""
    if report.get("approval_screen") == APPROVAL_SCREEN:
        policy = report["policy"]
        cluster = policy["columns"].get("cluster")
        if cluster is not None and not cluster.strip():
            raise Conflict("A blank customer column is unsafe. Evaluate again with customer IDs.")
        if cluster and policy.get("statistics", {}).get("replicate"):
            confirmed = [
                c["passed"]
                for c in report.get("checks", ())
                if c["name"] == "Clustered IPS confirmation"
            ]
            if not confirmed or len(confirmed) != len(report["metrics"]) or not all(confirmed):
                raise Conflict("This replicated approval needs a fresh clustered IPS check.")
        segments = policy.get("segments", {})
        for group in report.get("segments", ()):
            if segments.get("pairs"):
                single = group["column"] in segments["columns"]
                if any(
                    label.count(CROSS.strip()) != (0 if single else 1)
                    for label in (group["column"], group["value"])
                    if label != "(other)"
                ):
                    raise Conflict("Ambiguous crossed groups. Rename labels and evaluate again.")
            if (
                group.get("occupied_buckets", 0) < MIN_BUCKETS
                or group.get("effective_sample", 0) < MIN_EFFECTIVE_SAMPLE
            ) and any(
                m["limit"] is not None and m["outcome"] == "not_judged" for m in group["metrics"]
            ):
                raise Conflict(
                    "This approval lacks evidence of independent group coverage. "
                    "Evaluate again with fresh data."
                )
        return
    seen = report["diagnostics"]
    busy = seen.get("busy_unit")
    clustered = report["policy"]["columns"].get("cluster")
    if clustered and busy and seen["decisions"] / busy < MIN_EFFECTIVE_UNITS:
        raise Conflict("Traffic was too concentrated. Evaluate again with more customers.")
    if report.get("warnings"):
        raise Conflict(
            "This approval predates the checks for rarely logged amounts. Evaluate again."
        )
    raise Conflict(
        "This approval uses a different uncertainty calculation. Evaluate again on fresh data."
    )


def start_rollout(
    store: Store, evaluation_id: str, plan: Mapping[str, Any] | None, actor: str
) -> dict[str, Any]:
    parsed = _parse_plan(plan)
    rollout_id = uuid.uuid4().hex
    with store.write() as db:
        evaluation = db.execute(
            "SELECT * FROM evaluations WHERE id = ?", (evaluation_id,)
        ).fetchone()
        if evaluation is None:
            raise NotFound("No such evaluation")
        if evaluation["status"] != "done" or evaluation["verdict"] != "approve":
            raise Conflict("Only an approved evaluation can be rolled out")
        recorded = finished_event(db, evaluation_id)
        problem = verdict_problem(evaluation, recorded)
        if problem and (recorded or evaluation["seq"] > migrated_rows(db)):
            raise Conflict(f"This evaluation {problem}. Evaluate the candidate again.")
        if db.execute(
            "SELECT 1 FROM rollouts WHERE evaluation_id = ?", (evaluation_id,)
        ).fetchone():
            raise Conflict("This evaluation already has a rollout. Each approval is used once.")
        if newer := rechecks.newer_block(db, evaluation):
            raise Conflict(
                f"A newer log says no: the re-check '{newer['batch']}' blocked this model. "
                "Evaluate a better model on decisions that it did not learn from, or wait for a "
                "re-check that approves it."
            )
        if rechecks.live_harm(db, evaluation):
            raise Conflict(
                "This model was rolled back on live traffic after this log was first judged. "
                "Evaluate it on a newer log, or evaluate a better model on decisions that it "
                "did not learn from."
            )
        approvers = approvals.require(db, evaluation, parsed)
        report = json.loads(evaluation["report"])
        _check_prior_approval(report)
        scales = scales_of(report)
        if found := never_missed_in(report, scales):  # approved before 2.9.0
            raise Conflict(f"{refusal(found)} Evaluate the model again with another limit.")
        factor = _decisions_per_unit(plan, report)
        said = factor if (plan or {}).get("decisions_per_unit") is not None else None
        events = _events_per_unit(factor, report)
        # Whoever approved saw limits per decision. Naming more decisions than the log shows would
        # allow each user a larger loss than was agreed, and naming fewer would ask for less gain.
        logged = _logged_per_unit(report)
        loss, gain = (min(factor, logged), max(factor, logged)) if approvers else (factor, factor)
        if gain > 1.1 * factor and any(m["min_improvement"] > 0 for m in report["metrics"]):
            raise Conflict(
                "This model was approved because of a gain per decision, and in the log a user "
                f"made {logged:.3g} decisions. With decisions_per_unit of {factor:g}, less gain "
                "would be asked for than was approved. Follow each user for as long as in the log."
            )
        # From the saved report only, so a client can say what a unit is but not set the limits.
        metrics = [
            {
                "name": m["name"],
                "direction": m["direction"],
                "min_improvement": m["min_improvement"]
                * (loss if m["min_improvement"] < 0 else gain),
                "min_improvement_per_decision": m["min_improvement"],
                # A yes/no outcome can happen at most once per decision, or position of a list.
                **(
                    {
                        "events_per_unit": events,
                        "usual_events": max(factor, logged) * _results_per_decision(report),
                        "once": said == 1 and events < 1.5,
                    }
                    if scales.get(m["name"]) == "rate"
                    else {}
                ),
            }
            for m in report["metrics"]
        ]
        settings = {**asdict(parsed), "decisions_per_unit": said}
        zero = {
            "count": 0,
            "total": [0.0] * len(metrics),
            "total_squares": [0.0] * len(metrics),
        }
        stages = [{"share": parsed.stages[0], "candidate": zero, "control": zero}]
        db.execute(
            "INSERT INTO rollouts (id, evaluation_id, project, name, state, stage, plan, metrics, "
            "totals, updated_at) VALUES (?, ?, ?, ?, 'running', 0, ?, ?, ?, ?)",
            (
                rollout_id,
                evaluation_id,
                evaluation["project"],
                evaluation["name"],
                canonical(settings),
                canonical(metrics),
                canonical(stages),
                now(),
            ),
        )
        add_event(
            db,
            actor,
            "rollout.started",
            rollout_id,
            {
                "evaluation_id": evaluation_id,
                "plan": settings,
                "metrics": metrics,
                **({"approved_by": approvers} if approvers else {}),
            },
        )
        return _view(db, _row(db, rollout_id))


def _arm(value: Mapping[str, Any], metrics: int, name: str) -> dict[str, Any]:
    try:
        count, total, squares = value["count"], value["total"], value["total_squares"]
        if not isinstance(count, int) or isinstance(count, bool) or not 0 <= count <= 10**12:
            raise ContractError(f"{name}: count must be a whole number from 0 to 10^12")
        sums = {
            "total": [float(v) for v in total],
            "total_squares": [float(v) for v in squares],
        }
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ContractError(f"{name}: needs count, total and total_squares") from exc
    for field in ("total", "total_squares"):
        values = sums[field]
        if len(values) != metrics or not all(math.isfinite(v) for v in values):
            raise ContractError(f"{name}: {field} needs one finite number per metric ({metrics})")
    # decide() sees only running totals, where an impossible increment can hide.
    for total, squares in zip(sums["total"], sums["total_squares"], strict=True):
        if squares < 0 or (
            (total != 0 or squares != 0)
            if count == 0
            else total * total > count * squares * (1 + 1e-9)
        ):
            raise ContractError(
                f"{name}: impossible sums. total_squares is the sum of each unit's outcome "
                "squared, so total squared cannot exceed count times total_squares"
            )
    return {"count": count, **sums, **exposure.validate(value, sums, name)}


def _possible(row: Row, increment: Mapping[str, Mapping[str, Any]]) -> None:
    """Refuse sums of yes/no results that no group of users can have."""
    for j, metric in enumerate(json.loads(row["metrics"])):
        if metric.get("events_per_unit") is None:
            continue
        for name in ARMS:
            arm = increment[name]
            n, total, squares = arm["count"], arm["total"][j], arm["total_squares"][j]
            whole = total >= 0 and not total % 1 and not squares % 1
            # A user with k events adds k to the one and k^2 to the other, which differ by an even
            # number. All events with one user is the largest that squares can be.
            odd = squares < 2**53 and (squares - total) % 2
            if whole and total <= squares <= total * total and not odd:
                continue
            raise ContractError(
                f"{name}: {n} users cannot have a total of {total:g} and total_squares of "
                f"{squares:g} for {metric['name']}, whose results are yes/no. They are counted for "
                "each user: total is the sum of these numbers, and total_squares that of their "
                "squares."
            )


def _plausible(row: Row, increment: Mapping[str, Any], together: Mapping[str, Any]) -> None:
    """Refuse far more yes/no results than the plan expects, also in many small reports.

    A plan for one decision per user still allows twice as many: some users always come back.
    A new model under which users fail again and again is judged and not refused, as that is the
    harm to look for. A report that is fine by itself is never refused for what others sent.
    """
    for j, metric in enumerate(json.loads(row["metrics"])):
        if "once" not in metric:  # not yes/no, or from before 2.10, when the plan did not matter
            continue
        times = 2 if metric["once"] else 4
        most = times * metric["usual_events"]
        for name in ARMS:
            if (name, metric["direction"]) == ("candidate", "decrease"):
                continue
            if increment[name]["total"][j] <= most * increment[name]["count"]:
                continue
            for part in (increment, together):  # a few users prove nothing by themselves
                n, total = part[name]["count"], part[name]["total"][j]
                if n < MIN_ARM_UNITS or total <= most * n:
                    continue
                raise ContractError(
                    f"{name}: {total:g} yes/no results of {metric['name']} from {n} users is more "
                    f"than {'twice' if times == 2 else 'four times'} what the plan says one user "
                    "can have. Check the numbers. If they are right, stop this rollout: it was "
                    "planned with the wrong decisions_per_unit."
                )


def _both(saved: Mapping[str, Any]) -> tuple[ArmTotals, ArmTotals]:
    candidate, control = (
        ArmTotals(a["count"], tuple(a["total"]), tuple(a["total_squares"]))
        for a in (saved[name] for name in ARMS)
    )
    return candidate, control


def _totals(stage: Mapping[str, Any]) -> StageTotals:
    return StageTotals(stage["share"], *_both(stage))


def _add_start(
    starts: list[dict[str, Any]], stages: list[dict[str, Any]], plan: RolloutPlan
) -> list[dict[str, Any]]:
    """Results may also be judged from here on, once enough came since the last such moment."""
    now, last = stages[-1], starts[-1] if starts else None
    added = min(now[a]["count"] - (last[a]["count"] if last else 0) for a in ARMS)
    if added < late_units(plan):
        return starts
    number = last["number"] + 1 if last else 1
    kept = [s for s in starts if still_kept(s["number"], number)]
    new = {"number": number, "stage": len(stages) - 1, **{a: now[a] for a in ARMS}}
    return [*kept, new]


def _last_decision(db: Database, row: Row) -> dict[str, Any]:
    """The saved decision, refused if it is not the one the audit trail recorded."""
    if not row["decision"]:
        return {}
    last = db.execute(
        "SELECT detail FROM events WHERE subject = ? "
        "AND action IN ('rollout.observed', 'rollout.advanced', 'rollout.confirmed') "
        "ORDER BY seq DESC LIMIT 1",
        (row["id"],),
    ).fetchone()
    recorded = json.loads(last["detail"]).get("decision_sha256") if last else None
    share = json.loads(row["plan"])["stages"][row["stage"]]
    if recorded and recorded != decision_digest(row["stage"], share, row["decision"]):
        raise Conflict("The saved decision differs from the audit trail. Run the audit check.")
    decision: dict[str, Any] = json.loads(row["decision"])
    return decision


def _live(row: Row) -> list[LiveMetric]:
    return [
        LiveMetric(
            m["name"],
            1.0 if m["direction"] == "increase" else -1.0,
            m["min_improvement"],
            m.get("events_per_unit"),
        )
        for m in json.loads(row["metrics"])
    ]


def _limits(row: Row, factor: float | None) -> list[float]:
    return [
        m.get("min_improvement_per_decision", m["min_improvement"] / (factor or 1))
        for m in json.loads(row["metrics"])
    ]


def _judge(
    db: Database,
    row: Row,
    stages: list[dict[str, Any]],
    starts: list[dict[str, Any]],
    actor: str,
    action: str,
    detail: dict[str, Any],
) -> None:
    """Decide on the new totals and save everything, inside the caller's transaction.

    `action` and `detail` describe what changed; the event also seals the resulting decision.
    """
    plan = _parse_plan(json.loads(row["plan"]))
    seen = following.fallbacks(db, row["id"], len(stages) - 1)
    later = [Start(s["number"], s["stage"], *_both(s)) for s in starts]
    factor = json.loads(row["plan"]).get("decisions_per_unit")
    metrics = _live(row)
    history = [_totals(s) for s in stages]
    decision = decide(plan, metrics, history, seen, later, dual=factor != 1)
    limits = _limits(row, factor)
    decision = exposure.guard(decision, plan, metrics, stages, factor, limits, starts)
    if factor != 1 and decision.action != Action.ROLLBACK and not decision.paused:
        original = decide(plan, metrics, history, seen, later)
        if original.action == Action.ROLLBACK:
            # Even a signal between the single and joint test cutoffs must stop traffic.
            decision = replace(
                decision,
                action=Action.HOLD,
                paused=True,
                reason="Paused: per-user harm signal. Investigate before restarting.",
            )
    earlier = _last_decision(db, row)
    if earlier.get("paused") and decision.action != Action.ROLLBACK:
        decision = replace(decision, action=Action.HOLD, paused=True, reason=earlier["reason"])
    if (
        earlier.get("split_mismatch")
        and not decision.paused
        and decision.action is not Action.ROLLBACK
    ):
        # Clean data added later would hide the alarm, but the bad units stay in the totals.
        decision = replace(
            decision,
            action=Action.HOLD,
            reason="Hold: the traffic split was wrong earlier in this rollout, and those units are "
            "still in the totals. Abort it, fix the router or logging, and start again.",
        )
    if earlier.get("split_mismatch"):
        decision = replace(decision, split_mismatch=True)
    if decision.action in (Action.ADVANCE, Action.COMPLETE):
        decision = _once_heard(db, row, decision, earlier)
    state = {Action.ROLLBACK: "rolled_back", Action.COMPLETE: "completed"}.get(
        decision.action, "running"
    )
    text, at, stage = canonical(decision.to_dict()), now(), len(stages) - 1
    seal = decision_digest(stage, stages[-1]["share"], text)
    kept = canonical(starts)
    seals = {"decision_sha256": seal, "starts_sha256": text_digest(kept)}
    known = following.recorded(db, row["id"], stage)
    add_event(db, actor, action, row["id"], {**detail, **known, **seals})
    db.execute(
        "UPDATE rollouts SET state = ?, stage = ?, decision = ?, totals = ?, updated_at = ?, "
        "watching = ?, starts = ? WHERE id = ?",
        (
            state,
            stage,
            text,
            canonical(stages),
            at,
            int(state == "completed" and plan.holdback > 0),
            kept,
            row["id"],
        ),
    )
    db.execute(
        "INSERT INTO rollout_history (rollout_id, at, stage, share, decision) "
        "VALUES (?, ?, ?, ?, ?)",
        (row["id"], at, stage, stages[-1]["share"], text),
    )
    if decision.split_mismatch and not earlier.get("split_mismatch"):
        add_event(db, actor, "rollout.split_mismatch", row["id"], {"reason": decision.reason})
    if state != "running":
        add_event(db, actor, f"rollout.{state}", row["id"], {"reason": decision.reason})


def _once_heard(db: Database, row: Row, decision: Decision, earlier: dict[str, Any]) -> Decision:
    """Hold until the routers know whether the requests behind these results were reached."""
    before = earlier if earlier.get("stage") == decision.stage else {}
    if before.get("action") == decision.action.value:
        return decision  # they were heard then, and what they say now is in `decide` already
    since = before.get("waiting") or following.ask(db, row)
    if not (left := following.unheard(db, row, since)):
        return decision
    who = "a router says" if left == 1 else f"{left} routers say"
    reason = (
        f"Hold: the results are good enough. This goes on by itself once {who} "
        "whether the new model could be reached. That usually takes a few seconds."
    )
    return replace(decision, action=Action.HOLD, reason=reason, waiting=since)


def _go_on(db: Database, row: Row) -> None:
    """Judge again without new results, if the last router that was waited for has reported."""
    if row["state"] != "running" or not row["decision"]:
        return
    since = json.loads(row["decision"]).get("waiting")
    if not since or following.unheard(db, row, since):
        return
    try:
        _last_decision(db, row)
    except Conflict as exc:  # altered data. The router must still hear what to do
        log.warning("Rollout %s stays where it is: %s", row["id"], exc)
        return
    stages, starts = json.loads(row["totals"]), json.loads(row["starts"])
    _judge(db, row, stages, starts, "system", "rollout.confirmed", {})


def _running(row: Row) -> None:
    if row["state"] != "running":
        raise Conflict(f"This rollout is {row['state'].replace('_', ' ')}; that is final")


def _watch(
    db: Database,
    row: Row,
    increment: Mapping[str, Mapping[str, Any]],
    key: str,
    actor: str,
    source: str,
    digest: str | None = None,
) -> None:
    """Add results that came after the end, and say whether the model has aged."""
    plan = _parse_plan(json.loads(row["plan"]))
    periods = aging.add(json.loads(row["periods"]), increment, aging.period_units(plan))
    totals = [_totals({"share": 0, **p}) for p in periods]
    judged = [aging.Period(t.candidate, t.control) for t in totals]
    factor = json.loads(row["plan"]).get("decisions_per_unit")
    health = aging.watch(
        plan,
        _live(row),
        judged,
        plan.holdback,
        observed=periods,
        factor=factor,
        limits=_limits(row, factor),
    )
    text = canonical(health.to_dict())
    before = json.loads(row["health"])["word"] if row["health"] else None
    if source == "reported":
        _plausible(row, increment, periods[-1])
    detail = {"key": key, "period": len(periods) - 1, "source": source, **increment}
    detail |= {"body_sha256": digest} if digest else {}
    add_event(
        db, actor, "rollout.watched", row["id"], {**detail, "health_sha256": text_digest(text)}
    )
    db.execute(
        "UPDATE rollouts SET periods = ?, health = ?, updated_at = ? WHERE id = ?",
        (canonical(periods), text, now(), row["id"]),
    )
    news = {"aged": "rollout.aged", "mismatch": "rollout.watch_mismatch"}.get(health.word)
    if news and health.word != before:
        add_event(db, actor, news, row["id"], {"reason": health.reason})


def _add_increment(
    db: Database,
    row: Row,
    increment: Mapping[str, Mapping[str, Any]],
    key: str,
    actor: str,
    source: str,
    digest: str | None = None,
) -> None:
    stages = json.loads(row["totals"])
    current = stages[-1]
    for name in ARMS:
        old, new = current[name], increment[name]
        current[name] = exposure.add(old, new)
    if source == "reported":
        _plausible(row, increment, current)
    detail = {"key": key, "stage": len(stages) - 1, "source": source, **increment}
    detail |= {"body_sha256": digest} if digest else {}
    starts = _add_start(json.loads(row["starts"]), stages, _parse_plan(json.loads(row["plan"])))
    _judge(db, row, stages, starts, actor, "rollout.observed", detail)


def observe(
    store: Store,
    rollout_id: str,
    key: str,
    candidate: Mapping[str, Any],
    control: Mapping[str, Any],
    actor: str,
    stage: int | None = None,
) -> dict[str, Any]:
    """Add one increment to the current stage. Repeating a key with the same body is harmless."""
    if not isinstance(key, str) or not 1 <= len(key) <= 200:
        raise ContractError("An observation needs a key of 1 to 200 characters")
    with store.write() as db:
        row = _row(db, rollout_id)
        metrics = len(json.loads(row["metrics"]))
        increment = {
            "candidate": _arm(candidate, metrics, "candidate"),
            "control": _arm(control, metrics, "control"),
        }
        body = canonical({**increment, "stage": stage})
        digest = hashlib.sha256(body.encode()).hexdigest()
        seen = db.execute(
            "SELECT body_sha256 FROM observations WHERE rollout_id = ? AND key = ?",
            (rollout_id, key),
        ).fetchone()
        if seen:  # checked before the state: a retry must succeed even after the rollout ended
            if seen["body_sha256"] != digest:
                raise Conflict(
                    "This key was already used with different numbers. Use a new key for new data."
                )
            return _view(db, row)
        _possible(row, increment)
        if row["watching"]:
            # A missing stage could hide users that were split at the last share of the rollout.
            if stage != _report_stage(row):
                raise Conflict(
                    "This rollout has finished and is now watched. Send results of users who were "
                    f"routed since then, with stage {_report_stage(row)}"
                )
        else:
            _running(row)
            if stage is not None and stage != row["stage"]:
                raise Conflict(f"The rollout is at stage {row['stage']}, not {stage}")
        db.execute("INSERT INTO observations VALUES (?, ?, ?, ?)", (rollout_id, key, digest, now()))
        save = _watch if row["watching"] else _add_increment
        save(db, row, increment, key, actor, "reported", digest)
        return _view(db, _row(db, rollout_id))


def advance(store: Store, rollout_id: str, actor: str) -> dict[str, Any]:
    with store.write() as db:
        row = _row(db, rollout_id)
        _running(row)
        decision = _last_decision(db, row)
        shares = json.loads(row["plan"])["stages"]
        if not decision or decision["action"] != "advance" or row["stage"] + 1 >= len(shares):
            raise Conflict("The latest decision is not 'advance'. Send more observations first.")
        seen = following.fallbacks(db, rollout_id, row["stage"])
        if problem := seen and seen.problem(following.fallback_limit(row)):
            raise Conflict(f"Not now: {problem}")
        stages = json.loads(row["totals"])
        # Snapshots are cumulative, so the new stage starts as a copy of the last one.
        stages.append({**stages[-1], "share": shares[len(stages)]})
        detail = {"share": stages[-1]["share"]}
        _judge(db, row, stages, json.loads(row["starts"]), actor, "rollout.advanced", detail)
        return _view(db, _row(db, rollout_id))


def abort(store: Store, rollout_id: str, reason: str, actor: str) -> dict[str, Any]:
    reason = reason.strip()
    if not 1 <= len(reason) <= 500:
        raise ContractError("Give a reason of 1 to 500 characters")
    with store.write() as db:
        row = _row(db, rollout_id)
        if not row["watching"]:
            _running(row)
        db.execute(
            "UPDATE rollouts SET state = 'aborted', watching = 0, updated_at = ? WHERE id = ?",
            (now(), rollout_id),
        )
        add_event(db, actor, "rollout.aborted", rollout_id, {"reason": reason})
        return _view(db, _row(db, rollout_id))


def end_watch(store: Store, rollout_id: str, actor: str) -> dict[str, Any]:
    """Give the new model to everyone, also to those who were held back. This cannot be undone."""
    with store.write() as db:
        if not _row(db, rollout_id)["watching"]:
            raise Conflict("Nobody is held back in this rollout")
        db.execute(
            "UPDATE rollouts SET watching = 0, updated_at = ? WHERE id = ?", (now(), rollout_id)
        )
        add_event(db, actor, "rollout.watch_ended", rollout_id, {})
        return _view(db, _row(db, rollout_id))


def router_checked(store: Store, rollout_id: str, actor: str) -> dict[str, Any]:
    """Record that a person confirmed a stopped model gets no traffic, which we cannot see."""
    with store.write() as db:
        row = _row(db, rollout_id)
        if row["state"] not in STOPPED:
            raise Conflict("Only a stopped rollout needs its router checked")
        if not _view(db, row, history=False)["router_checked"]:
            add_event(db, actor, "rollout.router_checked", rollout_id, {})
        return _view(db, row)


def report_router(
    store: Store, rollout_id: str, report: following.Report, actor: str
) -> dict[str, Any]:
    """Note what a router did, and answer with what it should do."""
    with store.write() as db:
        row = _row(db, rollout_id)
        following.note(db, row, report, actor)
        _go_on(db, row)
        view = _view(db, _row(db, rollout_id), history=False)
        return {k: view[k] for k in ("id", "state", "stage", "traffic_share")}


def simulate_traffic(store: Store, rollout_id: str, effect: str, actor: str) -> dict[str, Any]:
    """Invent one increment so a demo rollout can be watched. Never touches real evaluations."""
    if effect not in ("good", "harmful"):
        raise ContractError("effect must be 'good' or 'harmful'")
    rng = np.random.default_rng()
    with store.write() as db:
        row = _row(db, rollout_id)
        if row["origin"] != "demo":
            raise Conflict("Only rollouts of demo evaluations can be simulated")
        if not row["watching"]:
            _running(row)
        plan = json.loads(row["plan"])
        share = share_of(row)
        if not share:
            raise Conflict("Paused rollouts need a new evaluation")
        report = json.loads(
            db.execute(
                "SELECT report FROM evaluations WHERE id = ?", (row["evaluation_id"],)
            ).fetchone()["report"]
        )
        limits = {m["name"]: m["min_improvement"] for m in json.loads(row["metrics"])}
        # Enough candidate units to clear a stage in one step, split the way a router would.
        wanted = min(max(2 * plan["min_units_per_stage"], 1000), 1_000_000)
        units = round(wanted / (1 - share if row["watching"] else share))
        treated = int(rng.binomial(units, share))
        counts = {"candidate": treated, "control": units - treated}
        increment: dict[str, dict[str, Any]] = {
            name: {"count": n, "total": [], "total_squares": []} for name, n in counts.items()
        }
        rates = scales_of(report)
        for m in report["metrics"]:
            logged, yes_no = float(m["logged_mean"]), m["name"] in rates
            base = min(max(logged, 0.02), 0.98) if yes_no else logged
            spread = math.sqrt(base * (1 - base)) if yes_no else abs(base) or 1.0
            limit = float(limits[m["name"]])
            gain = (
                max(limit, 0.0) + 0.15 * spread
                if effect == "good"
                else min(limit, 0.0) - 0.25 * spread
            )
            sign = 1.0 if m["direction"] == "increase" else -1.0
            for name, n in counts.items():
                rate = base + (sign * gain if name == "candidate" else 0.0)
                if not yes_no:  # amounts such as costs: normal around their mean
                    seen = rng.normal(rate, spread, 10_000)  # a sample stands for all units
                    increment[name]["total"].append(float(seen.mean() * n))
                    increment[name]["total_squares"].append(float((seen**2).mean() * n))
                    continue
                hits = float(rng.binomial(n, min(max(rate, 0.001), 0.999)))
                increment[name]["total"].append(hits)
                increment[name]["total_squares"].append(hits)  # outcomes are 0 or 1
        # The demo simulates fixed exposure per unit. Carry those counts through
        # exactly the same reconciliation and audit path as real observations.
        each = max(1, round(plan.get("decisions_per_unit") or 1))
        for arm in increment.values():
            n = arm["count"]
            arm.update(
                assigned=n,
                decisions=n * each,
                reported=n * each,
                decision_squares=n * each**2,
                decision_products=[each * v for v in arm["total"]],
            )
        save = _watch if row["watching"] else _add_increment
        save(db, row, increment, f"simulated-{uuid.uuid4().hex}", actor, effect)
        return _view(db, _row(db, rollout_id))
