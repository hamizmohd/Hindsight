"""Random histories of one model, compared with the written rules on what may start a rollout.

`allowed` states the rules of docs/DESIGN.md and docs/INTEGRATION.md again, as plainly as possible
and without the database. The program must agree with it after every step.
"""

import random
from dataclasses import dataclass

import pytest
from test_rollout_api import METRICS, arm

from hindsight import rechecks, service
from hindsight.store import Conflict, Store

PLAN = {"stages": [0.5], "min_units_per_stage": 100, "decisions_per_unit": 1}
GOOD, SAME = arm(3000, converted=0.4, complained=0.001), arm(3000)
HARM = arm(3000, complained=0.4)
VERDICTS = ("approve", "approve", "block", "insufficient_evidence")


@dataclass
class Judged:
    at: int  # which step it was
    log: str
    file: str  # the bytes of the candidate file
    verdict: str
    series: str | None
    id: str


@dataclass
class Series:
    id: str
    first: str  # the evaluation that it repeats


def judge(store, log, file, verdict, series=None, name=""):
    batch = rechecks.Batch(series, name) if series else None
    run = store.begin(
        origin="api",
        name="Offer model",
        logs_sha=log,
        fingerprint=log,
        candidate_sha=file,
        policy_toml='name = "x"',
        rules="r",
        place=(lambda db, run, log: rechecks.claim(db, run, batch, log)) if batch else None,
    )[0]
    metrics = [
        {
            "name": n,
            "role": role,
            "direction": direction,
            "min_improvement": limit,
            "logged_mean": mean,
            "outcome": "pass",
            "dr": {"estimate": 0.01, "low": 0.005, "high": 0.015},
        }
        for n, role, direction, limit, mean in METRICS
    ]
    report = {"verdict": verdict, "name": "Offer model", "metrics": metrics, "approval_screen": 3}
    report["policy"] = {"columns": {"cluster": None}}
    report["diagnostics"] = {"decisions": 5000, "independent_units": 1000}
    store.finish(run, report)
    return run


def same_model(run, judged, series):
    """Linked by a series, or the same log with the same bytes; and so on from there."""
    found, size = {run.id}, 0
    while len(found) != size:
        size = len(found)
        pairs = {(j.log, j.file) for j in judged if j.id in found}
        joined = {s.id for s in series if s.first in found}
        joined |= {j.series for j in judged if j.id in found and j.series}
        found |= {j.id for j in judged if (j.log, j.file) in pairs or j.series in joined}
        found |= {s.first for s in series if s.id in joined}
    return [j for j in judged if j.id in found]


def allowed(run, judged, series, harmed):
    """Why this approval may not start a rollout: 'harm', 'block' or both. Empty if it may."""
    model = same_model(run, judged, series)

    def known(log):  # a log is as old as its first evaluation, whoever was judged on it
        return min(j.at for j in judged if j.log == log)

    why = set()
    if any(h.id in {j.id for j in model} and at > known(run.log) for h, at in harmed):
        why.add("harm")
    approvals = [run] + [j for j in model if j.series and j.verdict == "approve"]
    for block in (j for j in model if j.series and j.verdict == "block"):
        blocked = min(j.at for j in model if j.log == block.log)
        if not any(known(a.log) > blocked for a in approvals):
            why.add("block")
    return why


def live(store, seed, steps=30):
    """One history. Returns how many approvals were allowed and refused along the way."""
    rng = random.Random(seed)  # noqa: S311
    judged, series, harmed, running, used, seen = [], [], [], [], set(), [0, 0]
    active, told = None, []

    def check(run):
        want = allowed(run, judged, series, harmed)
        about = rechecks.about(store, run.id)
        got = {w for w, k in (("harm", "rolled_back"), ("block", "blocked_by")) if about[k]}
        assert got == want, (seed, run, *told)
        return want

    for at in range(steps):
        step = rng.choices(
            ("hand", "other", "again", "restart", "stop", "start", "end"), (3, 2, 7, 3, 1, 6, 4)
        )[0]
        log = f"log-{rng.randint(1, 2 + at // 4)}"  # mostly new ones as time goes on
        file, verdict = f"{log}.{rng.choice(('csv', 'csv', 'parquet'))}", rng.choice(VERDICTS)
        told.append((at, step, log, file, verdict))
        if step == "hand":
            judged.append(Judged(at, log, file, verdict, None, judge(store, log, file, verdict)))
        elif step == "other":  # another model on the same log
            file = f"other-{file}"
            judged.append(Judged(at, log, file, verdict, None, judge(store, log, file, verdict)))
        elif step == "again" and active:
            try:
                run = judge(store, log, file, verdict, active.id, str(at))
            except Conflict:  # a log counts once in a series
                continue
            judged.append(Judged(at, log, file, verdict, active.id, run))
        elif step in ("stop", "restart") and active:
            rechecks.stop(store, active.id, "ana")
            active = None
        if step == "restart":
            if first := [j for j in judged if not j.series and "other" not in j.file]:
                run = rng.choice(first).id
                active = Series(rechecks.start(store, run, "ana")["id"], run)
                series.append(active)
        elif step == "start":
            if ready := [j for j in judged if j.verdict == "approve" and j.id not in used]:
                run = rng.choice(ready)
                why = check(run)
                seen[bool(why)] += 1
                if why:
                    with pytest.raises(Conflict):
                        service.start_rollout(store, run.id, PLAN, "ana")
                else:
                    used.add(run.id)
                    rollout = service.start_rollout(store, run.id, PLAN, "ana")["id"]
                    running.append((run, rollout))
        elif step == "end" and running:
            run, rollout = running.pop(rng.randrange(len(running)))
            how = rng.choice(("harm", "harm", "done", "person"))
            told.append((how, run.id))
            if how == "person":
                service.abort(store, rollout, "the router was wrong", "ana")
            else:
                results = (HARM if how == "harm" else GOOD), SAME
                state = service.observe(store, rollout, "k", *results, "ana")["state"]
                assert state == {"harm": "rolled_back", "done": "completed"}[how]
                if how == "harm":
                    harmed.append((run, at))
    for run in judged:
        check(run)
    assert store.verify_events()["ok"], store.verify_events()["message"]
    return seen


@pytest.mark.parametrize("seed", range(12))
def test_what_may_start_a_rollout(tmp_path, seed):
    live(Store(tmp_path / "a.db"), seed)
