"""Calibration of drift.py by simulation: false alarms, detection, clustered users.

    OPENBLAS_NUM_THREADS=1 python benchmarks/drift_calibration.py

Under a minute with two processes.
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pyarrow as pa

from hindsight.data import hash_ints
from hindsight.drift import ContextBatch, TemporalDrift, compare_streams
from hindsight.simulate import World, simulate

TIME_ROWS, TIME_RUNS = 40_000, 200
LOG_ROWS, RECENT_ROWS, CONTEXT_RUNS = 10_000, 10_000, 50
POOL = 100_000


def pool(sharpness: float) -> tuple[np.ndarray, np.ndarray]:
    """Weights and DR differences for conversions, with the true reward model as q."""
    world = World.create()
    sim = simulate(POOL, 5, candidate_sharpness=sharpness, world=world).data
    x = sim.features
    q = world.conversion(x)
    rows = np.arange(POOL)
    w = sim.candidate[rows, sim.action] / sim.propensity
    taken = q[rows, sim.action]
    y = sim.outcomes[:, 0]
    # Difference from what the logging policy would expect, as the engine computes it.
    diff = (sim.candidate * q).sum(axis=1) + w * (y - taken) - y
    return w, diff


# name, sharpness of the newest quarter (None: unchanged), ramp, decisions per user
TIME_CASES = (
    ("no change", None, False, 1),
    ("small: newest 25% keeps 75%", 2.0, False, 1),
    ("medium: newest 25% keeps 10%", 0.6, False, 1),
    ("large: newest 25% reversed", -2.0, False, 1),
    ("gradual fade to zero", 0.6, True, 1),
    ("no change, 40 rows/user", None, False, 40),
    ("same, users ignored (wrong)", None, False, -40),
    ("gain gone, 40 rows/user", 0.6, False, 40),
)


def time_case(case: tuple[str, float | None, bool, int]) -> str:
    name, after, ramp, per_user = case
    base_w, base = pool(3.0)
    late_w, late = pool(after) if after is not None else (base_w, base)
    rng = np.random.default_rng(11)
    users = TIME_ROWS // abs(per_user)
    counts = {"stable": 0, "varies": 0, "faded": 0, "gone": 0, "not_judged": 0}
    for _ in range(TIME_RUNS):
        pick = rng.integers(POOL, size=TIME_ROWS)
        if ramp:
            share = np.linspace(0, 1, TIME_ROWS)
        else:
            share = (np.arange(TIME_ROWS) >= 0.75 * TIME_ROWS).astype(float)
        new = (rng.random(TIME_ROWS) < share) & (after is not None)
        w = np.where(new, late_w[pick], base_w[pick])
        diff = np.where(new, late[pick], base[pick])
        if per_user == 1:
            unit = np.arange(TIME_ROWS)
        else:
            # Users come and go: each is active around one period and has their own effect.
            position = np.arange(TIME_ROWS) / TIME_ROWS * users
            jittered = position + rng.normal(0, users / 20, TIME_ROWS)
            unit = np.clip(jittered, 0, users - 1).astype(int)
            diff = diff + rng.normal(0, 0.15, users)[unit]
        ids = unit if per_user > 0 else np.arange(TIME_ROWS)
        bucket = (hash_ints(ids) % np.uint64(200)).astype(np.int64)
        acc = TemporalDrift(["converted"], [1.0], [0.0])
        for s in range(0, TIME_ROWS, 16_384):
            acc.add(bucket[s : s + 16_384], w[s : s + 16_384], diff[s : s + 16_384, None])
        counts[acc.result().status] += 1
    r = {k: v / TIME_RUNS for k, v in counts.items()}
    return (
        f"| {name} | {r['faded'] + r['gone']:.1%} | {r['gone']:.1%} | {r['faded']:.1%} "
        f"| {r['varies']:.1%} |"
    )


# name, mean shift of x0, share of mobile, share of an unseen value, correlation, rows per user
CONTEXT_CASES = (
    ("no drift", 0.0, 0.5, 0.0, 0.0, 1),
    ("negligible: mean +0.03 sd", 0.03, 0.5, 0.0, 0.0, 1),
    ("small: mean +0.15 sd", 0.15, 0.5, 0.0, 0.0, 1),
    ("medium: mean +0.20 sd", 0.20, 0.5, 0.0, 0.0, 1),
    ("large: mean +0.50 sd", 0.50, 0.5, 0.0, 0.0, 1),
    ("device mix 50% to 75%", 0.0, 0.75, 0.0, 0.0, 1),
    ("device mix 50% to 90%", 0.0, 0.9, 0.0, 0.0, 1),
    ("unseen device 3%", 0.0, 0.5, 0.03, 0.0, 1),
    ("unseen device 10%", 0.0, 0.5, 0.10, 0.0, 1),
    ("correlation 0 to 0.4", 0.0, 0.5, 0.0, 0.4, 1),
    ("no drift, 20 rows/user", 0.0, 0.5, 0.0, 0.0, 20),
    ("same, users ignored (wrong)", 0.0, 0.5, 0.0, 0.0, -20),
    ("mean +0.50 sd, 20 rows/user", 0.50, 0.5, 0.0, 0.0, 20),
)


def contexts(
    rng: np.random.Generator,
    n: int,
    first_user: int,
    shift: float,
    mobile: float,
    unseen: float,
    rho: float,
    per_user: int,
) -> ContextBatch:
    size = abs(per_user)
    users = n // size
    who = np.repeat(np.arange(users), size)
    x = rng.normal(size=(users, 4))
    x[:, 1] = rho * x[:, 0] + np.sqrt(1 - rho**2) * x[:, 1]
    x[:, 0] += shift
    draw = rng.random(users)
    device = np.where(rng.random(users) < mobile, "mobile", "desktop")
    device = np.where(draw < unseen, "watch", device)
    x = x[who]
    if size > 1:
        x = 0.9 * x + np.sqrt(0.19) * rng.normal(size=x.shape)
    ids = first_user + (who if per_user > 0 else np.arange(n))
    return ContextBatch(x, (pa.array(device[who]),), hash_ints(ids))


def context_case(case: tuple[str, float, float, float, float, int]) -> str:
    name, shift, mobile, unseen, rho, per_user = case
    rng = np.random.default_rng(23)
    moderate = major = significant = 0
    for _ in range(CONTEXT_RUNS):
        log = contexts(rng, LOG_ROWS, 0, 0.0, 0.5, 0.0, 0.0, per_user)
        recent = contexts(rng, RECENT_ROWS, 10**7, shift, mobile, unseen, rho, per_user)
        result = compare_streams(
            lambda log=log: [log], [recent], ["x0", "x1", "x2", "x3"], ["device"]
        )
        moderate += result.level in ("moderate", "major")
        major += result.level == "major"
        significant += result.overall is not None and result.overall.p_value < 0.05
    return (
        f"| {name} | {moderate / CONTEXT_RUNS:.0%} | {major / CONTEXT_RUNS:.0%} "
        f"| {significant / CONTEXT_RUNS:.0%} |"
    )


def main() -> None:
    began = time.perf_counter()
    with ProcessPoolExecutor(max_workers=2) as workers:
        over_time = workers.map(time_case, TIME_CASES)
        shifted = workers.map(context_case, CONTEXT_CASES)
        print(f"Change over time: {TIME_ROWS:,} decisions, {TIME_RUNS} runs per row\n")
        print("| case | flagged (faded or gone) | gone | faded | varies only |")
        print("|---|---|---|---|---|")
        print("\n".join(over_time))
        print(
            f"\nRecent contexts: log {LOG_ROWS:,}, recent {RECENT_ROWS:,}, "
            f"{CONTEXT_RUNS} runs per row\n"
        )
        print("| case | moderate or worse | major | joint test p<0.05 |")
        print("|---|---|---|---|")
        print("\n".join(shifted))
    print(f"\n{time.perf_counter() - began:.0f} s")


if __name__ == "__main__":
    main()
