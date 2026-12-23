"""How good is each opinion? Error, bias and coverage on data with a known answer.

    python benchmarks/opinions_calibration.py

About a minute with three processes.
"""

from __future__ import annotations

import argparse
import math
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from hindsight.config import Metric, ReleasePolicy, Statistics
from hindsight.data import ArraySource, Batch
from hindsight.engine import estimate
from hindsight.simulate import simulate

N = 6000
POLICY = ReleasePolicy(
    name="b",
    metrics=(Metric(name="y", role="primary", min_improvement=0.0),),
    statistics=Statistics(candidate_budget=1),
)
WORLDS: dict[str, dict[str, float]] = {
    "good overlap": {"candidate_sharpness": 2.0},
    "weak overlap": {
        "candidate_sharpness": 4.0,
        "logging_sharpness": -2.0,
        "logging_explore": 0.05,
    },
    "wrong probabilities": {"candidate_sharpness": 2.0, "propensity_error": 1.0},
}


def trial(job: tuple[int, str]) -> tuple[bool, list[tuple[str, float, bool | None]]]:
    seed, world = job
    sim = simulate(N, seed, **WORLDS[world])  # type: ignore[arg-type]
    truth = sim.true_uplift[0]
    data = Batch(**{**vars(sim.data), "outcomes": sim.data.outcomes[:, :1]})
    found = estimate(ArraySource(data), POLICY).opinions
    if found is None:
        raise RuntimeError("the engine always returns opinions for single choices")
    rows = [
        (
            o.method,
            o.estimate - truth,
            None if o.low is None or o.high is None else o.low <= truth <= o.high,
        )
        for o in found.opinions
    ]
    return found.agree, rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=400)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    print(f"{a.trials} trials per world, {N:,} decisions, 90% intervals")
    print(f"{'world':<22}{'method':<16}{'bias':>9}{'RMSE':>9}{'coverage':>10}")
    with ProcessPoolExecutor(a.workers) as pool:
        for world in WORLDS:
            jobs = [(9000 + i, world) for i in range(a.trials)]
            runs = list(pool.map(trial, jobs, chunksize=5))
            by_method = defaultdict(list)
            for _, rows in runs:
                for method, *rest in rows:
                    by_method[method].append(rest)
            for method, values in by_method.items():
                error, held = zip(*values, strict=True)
                k = len(values)
                print(
                    f"{world:<22}{method:<16}{sum(error) / k:>+9.4f}"
                    f"{math.sqrt(sum(e * e for e in error) / k):>9.4f}"
                    + ("no range" if None in held else f"{sum(held) / k:.1%}").rjust(10)
                )
            differ = sum(not agree for agree, _ in runs) / len(runs)
            print(f"{world:<22}called different in {differ:.1%} of the trials", flush=True)


if __name__ == "__main__":
    main()
