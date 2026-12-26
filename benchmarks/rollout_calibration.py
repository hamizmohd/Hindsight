"""Does the rollout gate keep its promises while being checked after every batch of traffic?

python benchmarks/rollout_calibration.py --trials 2000

Each trial is one rollout through shares 1%, 5%, 25%, 50%. A batch of units arrives, the gate
looks, and the stage advances depending on what it saw (quickly if the estimate looks good), so
the data-dependent staging the method must survive is really exercised. The sequences and the
ratio check are the functions ``decide`` itself uses.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.stats import norm

from hindsight import rollout as ro

PLAN = ro.RolloutPlan()
BATCH = 1000  # units per look, both arms together
LOOKS = 200
STAGE_LOOKS = 60  # a stage with a poor-looking estimate waits this long before advancing


@dataclass(frozen=True)
class World:
    rates: tuple[float, ...] = (0.05,)  # control conversion rate per metric
    effects: tuple[float, ...] = (0.0,)  # candidate minus control; the limit is 0
    drift: bool = False  # baseline differs by stage, to provoke Simpson's paradox
    lost: float = 0.0  # fraction of candidate units silently dropped


@dataclass(frozen=True)
class Result:
    rollback: float  # fraction ever rolled back
    naive_rollback: float  # repeated one-sided t-tests on the same stratified estimate
    complete: float
    naive_complete: float
    median_units: float  # units seen when rolled back, over detected trials
    alarm: float  # ratio check at the plan's level
    loose_alarm: float  # ratio check at 0.05
    alarm_units: float  # median units to the plan-level alarm


def run(world: World, trials: int, seed: int) -> Result:
    rng = np.random.default_rng(seed)
    stages, m = len(PLAN.stages), len(world.rates)
    shares = np.array(PLAN.stages)
    r = ro._tuning(PLAN)
    counts = np.zeros((2, trials, stages))
    sums = np.zeros((2, m, trials, stages))  # 0/1 outcomes: squares equal sums
    stage, waited = np.zeros(trials, dtype=int), np.zeros(trials, dtype=int)
    rows = np.arange(trials)
    z_fail, z_pass = norm.isf(PLAN.alpha / m), norm.isf(PLAN.alpha)
    # units at which each event first happened; 0 means never
    first = {k: np.zeros(trials) for k in ("rb", "nrb", "ok", "nok", "srm", "loose")}
    for look in range(1, LOOKS + 1):
        share = shares[stage]
        cand = rng.binomial(BATCH, share)
        arms = (rng.binomial(cand, 1 - world.lost), BATCH - cand)
        base = 1 + (0.6 * stage if world.drift else 0.0)
        for a, n in enumerate(arms):
            counts[a, rows, stage] += n
            for j, (rate, effect) in enumerate(zip(world.rates, world.effects, strict=True)):
                sums[a, j, rows, stage] += rng.binomial(n, rate * base + (effect if a == 0 else 0))

        fail, passed = np.zeros(trials, bool), np.ones(trials, bool)
        naive_fail, naive_pass = np.zeros(trials, bool), np.ones(trials, bool)
        lead = np.zeros(trials)
        both = (counts > 0).all(axis=0)
        units = np.minimum(*(counts * both).sum(axis=-1)) >= ro.MIN_ARM_UNITS
        for j in range(m):
            alphas = (PLAN.alpha, PLAN.alpha / m)
            est, low, high, ready = ro._sequence(counts, sums[:, j], sums[:, j], r, alphas)
            # The half widths give back the standard error, so both methods share it.
            w = (counts[0] * counts[1] / np.maximum(counts.sum(axis=0), 1)).sum(axis=-1)
            w = np.maximum(w, 1e-9)
            se = (est - low) / np.sqrt((1 + r / w) * np.log((1 + w / r) / (2 * PLAN.alpha) ** 2))
            with np.errstate(invalid="ignore"):
                fail |= units & (high < 0)  # as in judge_metrics
                passed &= ready & (low > 0)
                naive_fail |= ready & (est + z_fail * se < 0)
                naive_pass &= ready & (est - z_pass * se > 0)
            if j == 0:
                lead = np.nan_to_num(est)

        evidence = ro._split_log_evidence(counts, shares)  # unreached stages contribute 0
        now = counts[0, rows, stage], counts[1, rows, stage]
        full = (np.minimum(*now) >= PLAN.min_units_per_stage) & (stage == stages - 1)
        seen = {
            "rb": fail,
            "nrb": naive_fail,
            "ok": passed & full & ~fail,
            "nok": naive_pass & full & ~naive_fail,
            "srm": evidence >= -np.log(PLAN.max_split_imbalance_p),
            "loose": evidence >= -np.log(0.05),
        }
        for key, hit in seen.items():
            first[key][hit & (first[key] == 0)] = look * BATCH
        waited += 1
        enough = np.minimum(*now) >= PLAN.min_units_per_stage
        move = enough & (stage < stages - 1) & ((lead > 0) | (waited >= STAGE_LOOKS))
        stage[move] += 1
        waited[move] = 0

    def rate(key: str) -> float:
        return float((first[key] > 0).mean())

    def median(key: str) -> float:
        hit = first[key][first[key] > 0]
        return float(np.median(hit)) if len(hit) else float("nan")

    return Result(
        rate("rb"),
        rate("nrb"),
        rate("ok"),
        rate("nok"),
        median("rb"),
        rate("srm"),
        rate("loose"),
        median("srm"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    started = time.perf_counter()
    print(
        f"{args.trials} rollouts per row, {LOOKS} looks of {BATCH} units, alpha={PLAN.alpha}, "
        "limit 0, conversion 5% unless stated\n"
    )
    print("No real difference (truth exactly at the limit, the hardest case)")
    print(f"{'world':34}{'false rollback':>22}{'false completion':>24}")
    print(f"{'':34}{'sequence':>11}{'t-tests':>11}{'sequence':>13}{'t-tests':>11}")
    nulls = {
        "one metric": World(),
        "two metrics": World((0.05, 0.2), (0.0, 0.0)),
        "rare events (0.5%)": World((0.005,)),
        "very rare events (0.1%)": World((0.001,)),
        "nearly always (99.9%)": World((0.999,)),
        "baseline drifts between stages": World(drift=True),
    }
    for i, (name, world) in enumerate(nulls.items()):
        x = run(world, args.trials, args.seed + i)
        print(
            f"{name:34}{x.rollback:>11.3f}{x.naive_rollback:>11.3f}"
            f"{x.complete:>13.3f}{x.naive_complete:>11.3f}"
        )
    print("\nReal harm")
    print(f"{'world':34}{'detected':>11}{'median units to rollback':>28}")
    for i, (name, world) in enumerate(
        (
            ("5% -> 3% conversion", World(effects=(-0.02,))),
            ("5% -> 4%", World(effects=(-0.01,))),
            ("5% -> 4.5%", World(effects=(-0.005,))),
            ("99.9% -> 97% delivered", World((0.999,), (-0.029,))),
            ("99.9% -> 90%", World((0.999,), (-0.099,))),
        )
    ):
        x = run(world, args.trials, args.seed + 10 + i)
        print(f"{name:34}{x.rollback:>11.3f}{x.median_units:>28,.0f}")
    print("\nReal gain")
    x = run(World(effects=(0.01,)), args.trials, args.seed + 20)
    print(f"{'5% -> 6%: completed':34}{x.complete:>11.3f}")
    print("\nSample ratio check")
    print(f"{'world':34}{'alarm at 1e-4':>15}{'alarm at 0.05':>15}{'median units (1e-4)':>22}")
    for i, (name, lost) in enumerate(
        (("split correct (false alarms)", 0.0), ("10% of candidate units lost", 0.1))
    ):
        x = run(World(lost=lost), args.trials, args.seed + 30 + i)
        units = f"{x.alarm_units:,.0f}" if x.alarm else "-"
        print(f"{name:34}{x.alarm:>15.4f}{x.loose_alarm:>15.4f}{units:>22}")
    print(f"\n{time.perf_counter() - started:.0f} s, 1 process")


if __name__ == "__main__":
    main()
