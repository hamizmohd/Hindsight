"""Synthetic AI-assisted calibration of stress targets and predeclared evidence screens.

Run python benchmarks/statistical_validation.py --trials 256 --workers 3
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from saving import save
from scipy.stats import binomtest
from stress import CASES, UP, Customers, Single, money, yes

from hindsight.data import ArraySource
from hindsight.gate import evaluate

# A missing limit sets the null boundary exactly at the population effect.
CASES_TO_RUN = {
    "higher costs": (CASES["unseen, larger costs with the new action"], None),
    "60 costs": (CASES["unseen, wider costs, 60 seen"], None),
    "360 costs": (CASES["unseen, wider costs, 360 seen"], None),
    "rare revenue": (CASES["unseen, wider revenue"], None),
    "short shop": (CASES["unseen, shop, costs 4 times larger, short log"], None),
    "small shift": (CASES["unseen, larger costs, part moves"], None),
    "dominant": (CASES["large customers, three of 16% who gain or lose 10 points"], None),
    "balanced": (Customers(0, rate=0.5, effect=0.1), None),
    "benefit": (Single(10000, 0.5, yes(0.2), yes(0.24), UP), 0.0),
    "harm": (Single(10000, 0.5, yes(0.2), yes(0.16), UP), 0.0),
    "rare saving": (Single(20000, 0.1, money(0.05, 0.5), money(0.02, 0.5)), 0.0),
    "common saving": (Single(10000, 0.5, money(0.3, 0.5), money(0.2, 0.5)), 0.0),
}


def one(job):
    name, seed = job
    world, limit = CASES_TO_RUN[name]
    batch, policy = world.data(seed)
    clustered = isinstance(world, Customers)
    if limit is not None:
        metric = policy.metrics[0].model_copy(update={"min_improvement": limit})
        policy = policy.model_copy(update={"metrics": (metric,)})
    report = evaluate(ArraySource(batch, clustered=clustered), policy)
    est = report.estimates
    metric = est.metrics[0]
    dr = metric.dr
    truth = world.truth
    w = batch.candidate[np.arange(world.n), batch.action] / batch.propensity
    direct_ips = policy.metrics[0].sign * np.mean((w - 1) * batch.outcomes[:, 0])
    if not np.isclose(direct_ips, metric.ips.estimate, rtol=1e-10, atol=1e-12):
        raise ValueError("IPS mismatch")
    approve, block = report.verdict == "approve", report.verdict == "block"
    ok = all(c.passed for c in report.checks)
    # One metric, no groups or drift. Only the old Customers limit differed.
    old = 0.0 if clustered else policy.metrics[0].min_improvement
    withheld = bool(est.warnings) or (clustered and world.n / est.diagnostics.busy_unit < 30)
    return {
        "mean_distinct_users": len(np.unique(batch.unit)) if clustered else world.n,
        "estimate": dr.estimate,
        "ips": direct_ips,
        "snips": metric.snips.estimate,
        "mean_low": dr.low,
        "mean_high": dr.high,
        "coverage": dr.low <= truth <= dr.high,
        "old_approve": ok and dr.low > old,
        "old_block": ok and dr.high < old,
        "approve": approve,
        "block": block,
        "refuse": not (approve or block),
        "withheld": withheld,
        "screen_approve": approve and not withheld,
        "screen_block": block and not withheld,
        "screen_refuse": withheld or not (approve or block),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--seed", type=int, default=71000000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if min(args.trials, args.workers) < 1 or args.seed < 0:
        parser.error("Use positive trial and worker counts and a nonnegative seed")
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for name, (world, limit) in CASES_TO_RUN.items():
            start = time.perf_counter()
            jobs = [(name, args.seed + i) for i in range(args.trials)]
            runs = list(pool.map(one, jobs, chunksize=4))
            row = dict(
                case=name,
                decisions=world.n,
                truth=world.truth,
                limit=world.truth if limit is None else limit,
                seconds=round(time.perf_counter() - start, 2),
            )
            for key in runs[0]:
                vals = [r[key] for r in runs]
                row[key] = float(np.mean(vals))
                if isinstance(vals[0], (bool, np.bool_)):
                    bounds = binomtest(int(sum(vals)), len(vals)).proportion_ci(method="wilson")
                    row[key + "_95"] = [float(bounds.low), float(bounds.high)]
            print(
                name,
                *(
                    round(row[k], 4)
                    for k in ("approve", "block", "coverage", "withheld", "seconds")
                ),
                flush=True,
            )
            rows.append(row)
    save(
        args.json,
        "statistical_validation.py",
        rows,
        trials=args.trials,
        seed=args.seed,
        workers=args.workers,
        provenance="Synthetic AI-assisted validation",
        alpha=0.05,
        candidate_budget=1,
    )


if __name__ == "__main__":
    main()
