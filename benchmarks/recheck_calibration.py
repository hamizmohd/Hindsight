"""How often does judging a model again and again go wrong, and how fast is a decline found?

python benchmarks/recheck_calibration.py --series 400

Every log is a new simulated one. A verdict on the main metric follows from the estimate, its
standard error and the error the re-check may spend, so one evaluation per log answers all
questions below.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from hindsight.config import Metric, ReleasePolicy, Statistics
from hindsight.data import ArraySource
from hindsight.gate import evaluate
from hindsight.quantiles import t_ppf
from hindsight.rechecks import share
from hindsight.simulate import simulate, true_uplift

N, LOOKS, ALPHA, CHANGE = 10_000, 24, 0.05, 12
WORLD = {"candidate_sharpness": 2.0, "decisions_per_unit": 3}
POLICY = ReleasePolicy(
    name="calibration",
    metrics=(Metric(name="y", role="primary", min_improvement=0.0),
             Metric(name="c", role="guardrail", direction="decrease", min_improvement=-0.5)),
    statistics=Statistics(alpha=ALPHA, candidate_budget=1),
)  # fmt: skip


def trial(seed: int) -> tuple[float, float, float]:
    report = evaluate(ArraySource(simulate(N, seed, **WORLD).data, clustered=True), POLICY)
    dr = report.estimates.metrics[0].dr
    return dr.estimate, dr.se, dr.low


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--series", type=int, default=400)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    began, truth = time.time(), true_uplift(**WORLD)[0]
    with ProcessPoolExecutor(a.workers) as pool:
        out = np.array(
            list(pool.map(trial, range(50_000, 50_000 + a.series * LOOKS), chunksize=40))
        )
    df = POLICY.statistics.buckets - 1
    usual = t_ppf(1 - ALPHA, df)
    # This script recomputes intervals, so it must agree with the engine's own.
    if not np.allclose(out[:, 0] - usual * out[:, 1], out[:, 2]):
        raise SystemExit("The engine makes its interval in another way now. Change this script.")
    error = (out[:, 0] - truth).reshape(-1, LOOKS)
    se = out[:, 1].reshape(-1, LOOKS)
    ours = np.array([t_ppf(1 - ALPHA * share(k), df) for k in range(LOOKS)])
    print(f"{a.series} models, {LOOKS} re-checks each, {N:,} decisions per log, alpha {ALPHA:.0%}")
    print(f"typical standard error {100 * np.median(se):.2f} points\n")
    print("Exactly at its limit          re-checks here   full error each time")
    for what, sign in (("ever wrongly approved", 1), ("ever wrongly blocked", -1)):
        rates = [(sign * error > c * se).any(axis=1).mean() for c in (ours, usual)]
        print(f"  {what:<27} {rates[0]:>12.1%} {rates[1]:>20.1%}")
    print(f"\n1 point better until re-check {CHANGE}, then worse by")
    for gap in (0.0025, 0.005, 0.01):
        now = np.where(np.arange(LOOKS) < CHANGE, 0.01, -gap)
        blocked = error + now < -ours * se
        late = blocked[:, CHANGE:]
        found = late.any(axis=1)
        delay = np.median(late.argmax(axis=1)[found]) + 1 if found.any() else float("nan")
        print(f"  {100 * gap:.2f} points: blocked {found.mean():.1%}, median after {delay:.0f} "
              f"logs, too early {blocked[:, :CHANGE].any(axis=1).mean():.1%}")  # fmt: skip
    print(f"\n{time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
