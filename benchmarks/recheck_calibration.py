"""How often does judging a model again and again go wrong, and how fast is a decline found?

python benchmarks/recheck_calibration.py --series 400

Every log is a new simulated one, judged twice: under the rules of its re-check, and with the full
allowed error, as if nobody counted. The verdict on the main metric follows from the range.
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

from hindsight.config import Metric, ReleasePolicy, Statistics
from hindsight.data import ArraySource
from hindsight.gate import evaluate
from hindsight.rechecks import judged_by
from hindsight.simulate import simulate, true_uplift

N, LOOKS, ALPHA, CHANGE = 10_000, 24, 0.05, 12
WORLD = {"candidate_sharpness": 2.0, "decisions_per_unit": 3}
POLICY = ReleasePolicy(
    name="calibration",
    metrics=(Metric(name="y", role="primary", min_improvement=0.0),
             Metric(name="c", role="guardrail", direction="decrease", min_improvement=-0.5)),
    statistics=Statistics(alpha=ALPHA, candidate_budget=1),
)  # fmt: skip


def trial(job: tuple[int, int]) -> tuple[tuple[float, float], tuple[float, float], float]:
    """The range under the rules of this re-check, the range with the full error, and its error."""
    seed, look = job
    log = ArraySource(simulate(N, seed, **WORLD).data, clustered=True)
    ours, usual = (
        evaluate(log, policy).estimates.metrics[0].dr
        for policy in (judged_by(POLICY, look), POLICY)
    )
    return (ours.low, ours.high), (usual.low, usual.high), usual.se


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--series", type=int, default=400)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=50_000)
    p.add_argument("--json", type=Path, help="save the results here")
    a = p.parse_args()
    began, truth = time.time(), true_uplift(**WORLD)[0]
    jobs = [(a.seed + i, i % LOOKS) for i in range(a.series * LOOKS)]
    with ProcessPoolExecutor(a.workers) as pool:
        out = list(pool.map(trial, jobs, chunksize=40))
    # How far each end lies from the truth. The model is at its limit when that limit is the truth:
    # it is approved when the low end is above 0, and blocked when the high end is below 0.
    ours, usual = (np.array([row[i] for row in out]).reshape(-1, LOOKS, 2) - truth for i in (0, 1))
    typical = float(np.median([row[2] for row in out]))
    print(f"{a.series} models, {LOOKS} re-checks each, {N:,} decisions per log, alpha {ALPHA:.0%}")
    print(f"typical standard error {100 * typical:.2f} points\n")
    print("Exactly at its limit          re-checks here   full error each time")
    rows: list[dict[str, object]] = []
    for what, wrong in (
        ("ever wrongly approved", [(r[..., 0] > 0).any(axis=1).mean() for r in (ours, usual)]),
        ("ever wrongly blocked", [(r[..., 1] < 0).any(axis=1).mean() for r in (ours, usual)]),
    ):
        rows.append({"what": what, "here": float(wrong[0]), "full_error": float(wrong[1])})
        print(f"  {what:<27} {wrong[0]:>12.1%} {wrong[1]:>20.1%}")

    print(f"\n1 point better until re-check {CHANGE}, then worse by")
    for gap in (0.0025, 0.005, 0.01):
        now = np.where(np.arange(LOOKS) < CHANGE, 0.01, -gap)
        blocked = ours[..., 1] + now < 0
        late = blocked[:, CHANGE:]
        found = late.any(axis=1)
        delay = float(np.median(late.argmax(axis=1)[found]) + 1) if found.any() else None
        early = float(blocked[:, :CHANGE].any(axis=1).mean())
        rows.append(
            {
                "worse_by": gap,
                "blocked": float(found.mean()),
                "after_logs": delay,
                "too_early": early,
            }
        )
        print(
            f"  {100 * gap:.2f} points: blocked {found.mean():.1%}, median after {delay} "
            f"logs, too early {early:.1%}"
        )
    save(a.json, "recheck_calibration.py", rows, series=a.series, looks=LOOKS, seed=a.seed)
    print(f"\n{time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
