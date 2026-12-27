"""Can rare failures slip through a release verdict?

python benchmarks/rare_harm.py --trials 1000

The old system rarely took one action and the candidate always takes it, so few of its failures are
in the log. First the candidate sits exactly on its limit, where at most 5% may be approved. Then
one small group is clearly harmed while the average hardly moves.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from saving import save

from hindsight.config import Metric, ReleasePolicy, Segments, Statistics
from hindsight.data import ArraySource, Batch, Float, hash_ints
from hindsight.gate import evaluate

# decisions, how often the new action was logged, failures today, added by the candidate
LIMITS = (
    (10_000, 0.06, 0.003, 0.01),
    (3_000, 0.2, 0.01, 0.01),
    (20_000, 0.05, 0.003, 0.005),
    (12_000, 0.05, 0.002, 0.02),
)
# decisions, share of the group, how often the new action was logged, failures today and then
GROUPS = ((20_000, 0.04, 0.2, 0.001, 0.12), (20_000, 0.1, 0.1, 0.001, 0.08))


def verdict(job: tuple[int, int, int, float, float, float, float, float | None]) -> str:
    seed, budget, n, share, today, then, limit, group = job
    rng = np.random.default_rng(seed)
    action = (rng.random(n) < share).astype(int)
    small = rng.random(n) < (group or 0)
    new = np.where(small, then, today) if group else np.full(n, then)
    failed: Float = (rng.random(n) < np.where(action == 1, new, today)).astype(float)
    policy = ReleasePolicy(
        name="rare",
        metrics=(
            Metric(name="converted", role="primary", min_improvement=-1.0),
            Metric(
                name="failed",
                role="guardrail",
                direction="decrease",
                min_improvement=limit,
                segment_min_improvement=limit if group else None,
            ),
        ),
        segments=Segments(columns=("group",) if group else ()),
        statistics=Statistics(candidate_budget=budget),
    )
    data = Batch(
        rng.normal(size=(n, 2)),
        action,
        np.where(action == 1, share, 1 - share),
        np.column_stack([rng.random(n) < 0.2, failed]).astype(float),
        np.tile([0.0, 1.0], (n, 1)),
        hash_ints(np.arange(n)),
        small.astype(np.int64).reshape(-1, 1) if group else None,
        (("large", "small"),) if group else (),
    )
    return evaluate(ArraySource(data), policy).verdict.value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget", type=int, default=1, help="candidates one log may judge")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="save the results here")
    args = parser.parse_args()
    started, rows = time.perf_counter(), []
    with ProcessPoolExecutor(args.workers) as pool:

        def share(word: str, *world: float | None) -> float:
            jobs = [(args.seed + i, args.budget, *world) for i in range(args.trials)]
            return sum(v == word for v in pool.map(verdict, jobs, chunksize=20)) / args.trials

        print("Exactly at its limit, the hardest case: approved wrongly (at most 5% allowed)")
        for n, logged, today, more in LIMITS:
            # The verdict compares with the whole log, where some already met the new action.
            rate = share("approve", n, logged, today, today + more, -more * (1 - logged), None)
            rows.append({"decisions": n, "today": today, "new": today + more, "approved": rate})
            print(f"  {n:>6,} decisions, failures {today:.1%} -> {today + more:.1%}: {rate:.1%}")
        print("\nOne small group clearly harmed, limit 2 points: blocked")
        for n, group, logged, today, then in GROUPS:
            rate = share("block", n, logged, today, then, -0.02, group)
            rows.append({"group": round(n * group), "today": today, "new": then, "blocked": rate})
            print(f"  {n * group:>6,.0f} of {n:,}, failures {today:.1%} -> {then:.0%}: {rate:.1%}")
    settings = {"trials": args.trials, "seed": args.seed, "candidate_budget": args.budget}
    save(args.json, "rare_harm.py", rows, **settings)
    print(f"\n{time.perf_counter() - started:.0f} s, {args.workers} processes")


if __name__ == "__main__":
    main()
