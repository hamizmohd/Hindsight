"""Does the gate keep its statistical promises? Repeated trials in worlds with known truth.

python benchmarks/calibration.py --trials 400
python benchmarks/calibration.py --trials 2000 --budget 3  # the default of a policy
"""

from __future__ import annotations

import argparse
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from saving import save

from hindsight.config import Metric, ReleasePolicy, Statistics
from hindsight.data import ArraySource
from hindsight.gate import evaluate
from hindsight.simulate import simulate, true_uplift

N = 10_000
# name -> simulation arguments, whether the requirement is set exactly at the truth
SCENARIOS: dict[str, tuple[dict, bool]] = {
    "borderline": ({"candidate_sharpness": 2.0}, True),
    "borderline, 10 decisions per user": (
        {"candidate_sharpness": 2.0, "decisions_per_unit": 10},
        True,
    ),
    "borderline, weak overlap": (
        {"candidate_sharpness": 4.0, "logging_sharpness": -2.0, "logging_explore": 0.15},
        True,
    ),
    "clearly better": ({"candidate_sharpness": 3.0}, False),
    "clearly worse": ({"candidate_sharpness": -2.0}, False),
    "no overlap": (
        {"candidate_sharpness": 12.0, "logging_sharpness": -12.0, "logging_explore": 0.005},
        False,
    ),
    "wrong propensities": ({"candidate_sharpness": 3.0, "propensity_error": 1.0}, False),
}


def trial(job: tuple[str, int, float, int]) -> tuple[str, bool, bool, float, float]:
    name, seed, truth, budget = job
    args, at_boundary = SCENARIOS[name]
    policy = ReleasePolicy(
        name="calibration",
        metrics=(
            Metric(name="y", role="primary", min_improvement=truth if at_boundary else 0.0),
            Metric(name="c", role="guardrail", direction="decrease", min_improvement=-0.5),
        ),
        statistics=Statistics(alpha=0.05, candidate_budget=budget),
    )
    report = evaluate(ArraySource(simulate(N, seed, **args).data, clustered=True), policy)
    dr = report.estimates.metrics[0].dr
    trusted = all(c.passed for c in report.checks)
    return report.verdict.value, trusted, dr.low <= truth <= dr.high, dr.estimate - truth, dr.se


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=400)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--budget", type=int, default=1, help="candidates one log may judge")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--json", type=Path, help="save the results here")
    a = p.parse_args()
    start, rows = time.time(), []
    with ProcessPoolExecutor(a.workers) as pool:
        for name, (args, _) in SCENARIOS.items():
            truth = true_uplift(**args)[0]
            jobs = [(name, a.seed + i, truth, a.budget) for i in range(a.trials)]
            out = list(pool.map(trial, jobs, chunksize=10))
            n = len(out)
            rate = {v: sum(o[0] == v for o in out) / n for v in ("approve", "block")}
            errors = [o[3] for o in out]
            bias = sum(errors) / n
            sd = math.sqrt(sum((e - bias) ** 2 for e in errors) / (n - 1))
            rows.append(
                {
                    "scenario": name,
                    "true_effect": truth,
                    "approve": rate["approve"],
                    "block": rate["block"],
                    "refuse": 1 - sum(rate.values()),
                    "evidence_ok": sum(o[1] for o in out) / n,
                    "range_held_truth": sum(o[2] for o in out) / n,
                    "bias": bias,
                    "sd": sd,
                    "mean_se": sum(o[4] for o in out) / n,
                }
            )
    save(a.json, "calibration.py", rows, trials=a.trials, seed=a.seed, candidate_budget=a.budget)
    print(f"{a.trials} trials x {N:,} decisions, budget {a.budget}, {time.time() - start:.0f}s")
    print(
        f"{'scenario':<36}{'truth':>8}{'approve':>9}{'block':>8}{'refuse':>8}{'checks ok':>11}"
        f"{'cover':>8}{'bias':>9}{'sd':>8}{'se':>8}"
    )
    for r in rows:
        print(
            f"{r['scenario']:<36}{r['true_effect']:>+8.4f}{r['approve']:>9.1%}{r['block']:>8.1%}"
            f"{r['refuse']:>8.1%}{r['evidence_ok']:>11.1%}{r['range_held_truth']:>8.1%}"
            f"{r['bias']:>+9.4f}{r['sd']:>8.4f}{r['mean_se']:>8.4f}"
        )


if __name__ == "__main__":
    main()
