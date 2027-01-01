"""Synthetic independent challenges for six release failures, with paired controls.

Run in a 2.10.2 environment with --legacy --json baseline.json, then in the
current checkout with --reference baseline.json --json validation.json.
Use a different --seed for development. The default stream is reserved.
"""

import argparse
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from saving import code, save
from scipy.stats import binomtest

from hindsight.config import Columns, Metric, ReleasePolicy, Statistics
from hindsight.data import ArraySource, Batch, hash_ints
from hindsight.gate import evaluate
from hindsight.rollout import ArmTotals, LiveMetric, RolloutPlan, StageTotals, decide

OFFLINE = (
    "1 renewal",
    "2 rare action",
    "3 five customers",
    "1 sparse safe",
    "2 sparse safe",
    "3 sparse safe",
    "ordinary benefit",
    "clustered benefit",
)
LIVE = (
    "4 heavy harm",
    "4 heavy benefit",
    "4 equal harm",
    "4 equal benefit",
    "5 wrong factor",
    "5 correct factor",
    "5 benefit",
    "6 missing",
    "6 reported",
    "6 safe",
)


def offline(name, rng):
    # Randomize once per independent unit. The rare context is visible as
    # a binary feature, with no explicit group limit or protected label.
    clustered = name.startswith(("3", "clustered"))
    units, repeats = (400, 100) if clustered else (50_000, 1)
    ids = np.arange(units).repeat(repeats)
    rare = np.arange(units) < (5 if clustered else 500)
    q = np.full(units, 0.25 if clustered else 0.5)
    if name.startswith("1"):
        q[rare] = 0.02
        old = np.where(rare, 0.98, 0.003)
        new = np.where(rare, 0.85, 0.003)
        sign = 1
    elif name.startswith(("2", "3")):
        if not clustered:
            q[rare] = 0.002
        old = np.full(units, 0.002)
        new = np.where(rare, 0.5 if clustered else 0.30, 0.002)
        sign = -1
    else:
        old, new = np.full(units, 0.2), np.full(units, 0.24)
        sign = 1
    limit = 0.0 if "benefit" in name else float(np.mean(sign * (new - old) * (1 - q)))
    if "safe" in name:
        new = old
    truth = float(np.mean(sign * (new - old) * (1 - q)))
    action = rng.binomial(1, q)
    y = rng.binomial(1, np.where(action, new, old)[ids])
    batch = Batch(
        rare[ids, None].astype(float),
        action[ids],
        np.where(action, q, 1 - q)[ids],
        y[:, None].astype(float),
        np.tile([0.0, 1.0], (len(ids), 1)),
        hash_ints(ids),
    )
    policy = ReleasePolicy(
        name="challenge",
        columns=Columns(cluster="user" if clustered else None),
        statistics=Statistics(candidate_budget=1),
        metrics=(
            Metric(
                name="y",
                role="primary",
                direction="increase" if sign > 0 else "decrease",
                min_improvement=limit,
            ),
        ),
    )
    report = evaluate(ArraySource(batch, clustered=clustered), policy)
    return report.verdict.value, truth, limit


def arm(rng, rate, users, load, missing, heavy):
    d = np.full(users, load, dtype=np.int64)
    if heavy:
        active = rng.random(users) < 0.001
        d[active] = rng.integers(120, 401, active.sum())
    y = rng.binomial(d, rate).astype(np.int64)
    reported = int(d.sum())
    if missing:
        reported -= int(y.sum())
        y.fill(0)
    return dict(
        count=users,
        total=[float(y.sum())],
        total_squares=[float(y @ y)],
        assigned=users,
        decisions=int(d.sum()),
        decision_squares=int(d @ d),
        decision_products=[float(d @ y)],
        reported=reported,
    )


def live(name, rng, legacy):
    heavy = "heavy" in name
    if name.startswith("4"):
        a, b, sign = (0.726 if "benefit" in name else 0.674), 0.7, 1
        factor, events = (4.256, 21) if heavy else (4, 4)
        users, load = 100_000, 4
    elif name.startswith("5"):
        a, b, sign = (0.15 if "benefit" in name else 0.05), 0.1, 1
        factor = events = 10 if "wrong" in name else 1
        users, load = 20_000, 1
    else:
        a, b, sign = (0.0 if "safe" in name else 0.03), 0.0, -1
        factor = events = 1
        users, load = 20_000, 1
    candidate = arm(rng, a, users, load, "missing" in name, heavy)
    control = arm(rng, b, users, load, False, heavy)
    plan = RolloutPlan(stages=(0.5,))
    metrics = [LiveMetric("y", sign, -0.01 * factor, events)]

    def totals(row):
        # In the legacy missing-results case even the user count was censored.
        count = row["reported"] if legacy and "missing" in name else row["count"]
        return ArmTotals(count, tuple(row["total"]), tuple(row["total_squares"]))

    stage = StageTotals(0.5, totals(candidate), totals(control))
    result = decide(plan, metrics, [stage], **({} if legacy else {"dual": factor != 1}))
    if not legacy:
        from hindsight.exposure import guard
        from hindsight.service import _arm

        current = dict(
            share=0.5,
            candidate=_arm(candidate, 1, "candidate"),
            control=_arm(control, 1, "control"),
        )
        result = guard(result, plan, metrics, [current], factor)
    return result.action.value, sign * (a - b), -0.01


def trial(job):
    name, seed, i, legacy = job
    # Matched controls use identical streams for changed reporting or plan
    # metadata. All replicates within a scenario have independent streams.
    family = {"5 correct factor": "5 wrong factor", "6 reported": "6 missing"}.get(name, name)
    rng = np.random.default_rng([seed, (*OFFLINE, *LIVE).index(family), i])
    return offline(name, rng) if name in OFFLINE else live(name, rng, legacy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=85319462)
    parser.add_argument("--offline", type=int, default=256)
    parser.add_argument("--live", type=int, default=128)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if min(args.offline, args.live, args.workers) < 1 or args.seed < 0:
        parser.error("positive sample sizes and workers, nonnegative seed required")
    if args.reference and args.legacy:
        parser.error("supply --reference only for the new gate")
    settings = dict(
        seed=args.seed,
        offline=args.offline,
        live=args.live,
        numpy=np.__version__,
        generator=hashlib.sha256(Path(__file__).read_text(encoding="utf8").encode()).hexdigest(),
    )
    baseline = {}
    if args.reference:
        ref = json.loads(args.reference.read_text(encoding="utf8"))
        if not ref["legacy"] or any(ref[k] != v for k, v in settings.items()):
            parser.error("baseline source, seeds, sample sizes and numpy version must match")
        baseline = ref["results"]
        settings.update(legacy_version=ref["version"], legacy_code=ref["code"])
    fingerprint = code()
    rows = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for name in (*OFFLINE, *LIVE):
            n = args.offline if name in OFFLINE else args.live
            jobs = ((name, args.seed, i, args.legacy) for i in range(n))
            runs = list(pool.map(trial, jobs, chunksize=4))
            counts = Counter(r[0] for r in runs)
            _, truth, limit = runs[0]
            target = "approve" if name in OFFLINE else ("rollback" if truth < limit else "complete")
            ci = binomtest(counts[target], n).proportion_ci(method="wilson")
            row = dict(
                effect=round(truth, 10),
                limit=round(limit, 10),
                counts=counts,
                target=target,
                wilson95=[round(ci.low, 5), round(ci.high, 5)],
            )
            if baseline:
                row["legacy_counts"] = baseline[name]["counts"]
            rows[name] = row
            print(name, counts, flush=True)
    if code() != fingerprint:
        raise RuntimeError("Source changed during the run")
    save(
        args.json,
        Path(__file__).name,
        rows,
        **settings,
        legacy=args.legacy,
        provenance="Synthetic AI-assisted validation",
    )


if __name__ == "__main__":
    main()
