"""Hindsight against the textbook way to do this: standard estimators with a row bootstrap.

IPS, self-normalised IPS and doubly robust estimates are written out below in a few lines each,
with the usual percentile bootstrap over rows. That interval is right when decisions are
independent. Real logs hold many decisions per user, and then it is too narrow.
The baselines are our own code, not any particular library. All ranges here are for the candidate's
result itself. The range the gate judges, for the improvement, is made the same way but is wider
where luck could hide rare harm (skew.py).

    python benchmarks/textbook_comparison.py
"""

from __future__ import annotations

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from saving import save
from scipy import stats

from hindsight.config import Metric, ReleasePolicy, Statistics
from hindsight.data import ArraySource, Batch
from hindsight.engine import estimate
from hindsight.simulate import World, simulate

N = 6000
WORLDS = {"independent decisions": 1, "10 decisions per user": 10, "30 decisions per user": 30}
NAMES = ("Hindsight", "IPS, rows", "SNIPS, rows", "DR, rows")
POLICY = ReleasePolicy(
    name="b",
    metrics=(Metric(name="y", role="primary", min_improvement=0.0),),
    statistics=Statistics(candidate_budget=1),
)


def true_value() -> float:
    world, rng = World.create(), np.random.default_rng(12345)
    x = rng.normal(size=(1_000_000, 4))
    return float((world.policy(x, 2.0, 0.05) * world.conversion(x)).sum(axis=1).mean())


def hindsight(batch: Batch) -> tuple[float, float, float]:
    only = Batch(**{**vars(batch), "outcomes": batch.outcomes[:, :1]})
    sums = estimate(ArraySource(only, clustered=True), POLICY).sums
    if sums is None:
        raise RuntimeError("the engine always returns sums")
    total, n = sums.doubly_robust[:, 0], sums.count
    value, g = float(total.sum() / n.sum()), len(n)
    left = (total.sum() - total) / (n.sum() - n)
    se = math.sqrt((g - 1) / g * float(((left - left.mean()) ** 2).sum()))
    half = float(stats.t.ppf(0.95, g - 1)) * se
    return value, value - half, value + half


def reward_model(batch: Batch, y: np.ndarray) -> np.ndarray:
    """Two-fold linear regression per action; users never sit on both sides."""
    k = batch.candidate.shape[1]
    x = np.column_stack([np.ones(len(y)), batch.features])
    fold, q = (batch.unit % np.uint64(2)).astype(int), np.zeros((len(y), k))
    for f in (0, 1):
        for a in range(k):
            train = (fold != f) & (batch.action == a)
            q[fold == f, a] = x[fold == f] @ np.linalg.lstsq(x[train], y[train], rcond=None)[0]
    return q


def trial(job: tuple[int, int]) -> list[tuple[float, float, float]]:
    seed, per_user = job
    batch = simulate(N, seed, candidate_sharpness=2.0, decisions_per_unit=per_user).data
    y, rows = batch.outcomes[:, 0], np.arange(N)
    w = batch.candidate[rows, batch.action] / batch.propensity
    q = reward_model(batch, y)
    direct = (batch.candidate * q).sum(axis=1)
    dr = direct + w * (y - q[rows, batch.action])

    counts = np.random.default_rng(seed).multinomial(N, np.full(N, 1 / N), size=1000).astype(float)
    draws = (
        (w * y, counts @ (w * y) / N),
        (w * y / w.mean(), counts @ (w * y) / (counts @ w)),
        (dr, counts @ dr / N),
    )
    out = [hindsight(batch)]
    for terms, boot in draws:
        low, high = np.percentile(boot, [5, 95])
        out.append((float(terms.mean()), float(low), float(high)))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=400)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seed", type=int, default=5000)
    p.add_argument("--json", type=Path, help="save the results here")
    a = p.parse_args()
    truth, rows = true_value(), []
    print(f"{a.trials} trials per row, {N:,} decisions, true value {truth:.4f}, 90% intervals")
    print(f"{'data':<24}{'method':<14}{'bias':>9}{'RMSE':>9}{'coverage':>10}{'width':>9}")
    with ProcessPoolExecutor(a.workers) as pool:
        for world, per_user in WORLDS.items():
            jobs = [(a.seed + i, per_user) for i in range(a.trials)]
            runs = np.array(list(pool.map(trial, jobs, chunksize=5)))
            for i, name in enumerate(NAMES):
                v, low, high = runs[:, i].T
                row = {
                    "bias": float(v.mean() - truth),
                    "rmse": math.sqrt(((v - truth) ** 2).mean()),
                    "coverage": float(np.mean((low <= truth) & (truth <= high))),
                    "width": float((high - low).mean()),
                }
                rows.append({"data": world, "method": name, **row})
                print(
                    f"{world:<24}{name:<14}{row['bias']:>+9.4f}{row['rmse']:>9.4f}"
                    f"{row['coverage']:>10.1%}{row['width']:>9.4f}",
                    flush=True,
                )
    save(a.json, "textbook_comparison.py", rows, trials=a.trials, seed=a.seed)


if __name__ == "__main__":
    main()
