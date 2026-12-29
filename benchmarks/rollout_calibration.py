"""Does the rollout gate keep its promises while being checked after every batch of traffic?

python benchmarks/rollout_calibration.py --trials 2000

Each trial is one rollout through shares 1%, 5%, 25%, 50%. A batch of units arrives, the gate
looks, and the stage advances depending on what it saw (quickly if the estimate looks good), so
the data-dependent staging the method must survive is really exercised. The sequences and the
ratio check are the functions ``decide`` itself uses, and so are the rules for late harm. "One
average" is the rule up to 2.8, which judged only all results since the start together.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from saving import save
from scipy.stats import norm

from hindsight import rollout as ro

PLAN = ro.RolloutPlan()
BATCH = 1000  # units per look, both arms together
LOOKS = 200
STAGE_LOOKS = 60  # a stage with a poor-looking estimate waits this long before advancing
SLOTS = 24  # later starting points kept at once; the run stops if they do not suffice


@dataclass(frozen=True)
class World:
    rates: tuple[float, ...] = (0.05,)  # control conversion rate per metric
    effects: tuple[float, ...] = (0.0,)  # candidate minus control
    limit: float = 0.0
    late: float = 0.0  # added to the effect of the first metric once ...
    late_after: int = 0  # ... the candidate has had this many units
    drift: bool = False  # baseline differs by stage, to provoke Simpson's paradox
    lost: float = 0.0  # fraction of candidate units silently dropped


@dataclass(frozen=True)
class Result:
    rollback: float  # fraction ever rolled back. With late harm: of those still running then
    average_rollback: float  # the same if only one average over everything were judged
    naive_rollback: float  # repeated one-sided t-tests on the same stratified estimate
    complete: float
    naive_complete: float
    median_units: float  # units from the start of the harm to the rollback, over detected trials
    average_units: float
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
    # Later starting points: what was seen before each, and its number, 0 for a free place.
    counts0 = np.zeros((2, trials, SLOTS, stages))
    sums0 = np.zeros((2, m, trials, SLOTS, stages))
    number, newest = np.zeros((trials, SLOTS), dtype=int), np.zeros(trials, dtype=int)
    at_newest = np.zeros((2, trials))
    late_alphas = np.array([0.5] + [ro.late_alpha(PLAN.alpha / m, k) for k in range(1, LOOKS + 1)])
    late_r = np.array([r] + [ro._tuning(PLAN, a) for a in late_alphas[1:]])
    numbers = range(LOOKS + 1)
    kept = np.array([[0 < k <= n and ro.still_kept(k, n) for k in numbers] for n in numbers])
    began = np.zeros(trials)  # units seen when late harm began
    z_fail, z_pass = norm.isf(PLAN.alpha / m), norm.isf(PLAN.alpha)
    # units at which each event first happened; 0 means never
    first = {k: np.zeros(trials) for k in ("rb", "avg", "nrb", "ok", "nok", "srm", "loose")}
    for look in range(1, LOOKS + 1):
        share = shares[stage]
        cand = rng.binomial(BATCH, share)
        arms = (rng.binomial(cand, 1 - world.lost), BATCH - cand)
        base = 1 + (0.6 * stage if world.drift else 0.0)
        harmed = counts[0].sum(axis=1) >= world.late_after if world.late else np.zeros(trials, bool)
        began[harmed & (began == 0)] = (look - 1) * BATCH
        for a, n in enumerate(arms):
            counts[a, rows, stage] += n
            for j, (rate, effect) in enumerate(zip(world.rates, world.effects, strict=True)):
                change = effect + (world.late * harmed if j == 0 else 0)
                sums[a, j, rows, stage] += rng.binomial(n, rate * base + (change if a == 0 else 0))

        seen_by_arm = counts.sum(axis=-1)
        set_now = np.flatnonzero((seen_by_arm - at_newest).min(axis=0) >= ro.late_units(PLAN))
        newest[set_now] += 1
        number[set_now] *= kept[newest[set_now][:, None], number[set_now]]
        place = np.argmin(number[set_now], axis=1)
        if number[set_now, place].any():
            raise SystemExit("Raise SLOTS")
        number[set_now, place] = newest[set_now]
        counts0[:, set_now, place] = counts[:, set_now]
        sums0[:, :, set_now, place] = sums[:, :, set_now]
        at_newest[:, set_now] = seen_by_arm[:, set_now]
        since = counts[:, :, None] - counts0
        in_use = (since > 0).all(axis=0)
        told = (number > 0) & ((since * in_use).sum(axis=-1).min(axis=0) >= ro.late_units(PLAN))

        fail, passed = np.zeros(trials, bool), np.ones(trials, bool)
        average_fail = np.zeros(trials, bool)
        naive_fail, naive_pass = np.zeros(trials, bool), np.ones(trials, bool)
        lead = np.zeros(trials)
        both = (counts > 0).all(axis=0)
        units = np.minimum(*(counts * both).sum(axis=-1)) >= ro.MIN_ARM_UNITS
        for j in range(m):
            both_sums = sums[:, j], sums[:, j]
            whole = PLAN.alpha, ro.whole_alpha(PLAN.alpha) / m
            est, low, high, ready = ro._sequence(counts, *both_sums, r, whole)
            average = ro._sequence(counts, *both_sums, r, (PLAN.alpha, PLAN.alpha / m))[2]
            x = sums[:, j][:, :, None] - sums0[:, j]
            a = late_alphas[number]
            newest_high = ro._sequence(since, x, x, late_r[number], (a, a))[2]
            # The half widths give back the standard error, so both methods share it.
            w = (counts[0] * counts[1] / np.maximum(counts.sum(axis=0), 1)).sum(axis=-1)
            w = np.maximum(w, 1e-9)
            se = (est - low) / np.sqrt((1 + r / w) * np.log((1 + w / r) / (2 * PLAN.alpha) ** 2))
            with np.errstate(invalid="ignore"):
                fail |= units & (high < world.limit)  # as in judge_metrics
                fail |= (told & (newest_high < world.limit)).any(axis=1)  # as in _late_harm
                average_fail |= units & (average < world.limit)
                passed &= ready & (low > world.limit)
                naive_fail |= ready & (est + z_fail * se < world.limit)
                naive_pass &= ready & (est - z_pass * se > world.limit)
            if j == 0:
                lead = np.nan_to_num(est)

        evidence = ro._split_log_evidence(counts, shares)  # unreached stages contribute 0
        now = counts[0, rows, stage], counts[1, rows, stage]
        full = (np.minimum(*now) >= PLAN.min_units_per_stage) & (stage == stages - 1)
        seen = {
            "rb": fail,
            "avg": average_fail,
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
        at_risk = ((first[key] == 0) | (first[key] > began)) & ((began > 0) | (not world.late))
        return float((first[key][at_risk] > 0).mean()) if at_risk.any() else float("nan")

    def median(key: str) -> float:
        hit = (first[key] > began) & ((began > 0) | (not world.late))
        return float(np.median((first[key] - began)[hit])) if hit.any() else float("nan")

    return Result(
        rate("rb"),
        rate("avg"),
        rate("nrb"),
        rate("ok"),
        rate("nok"),
        median("rb"),
        median("avg"),
        rate("srm"),
        rate("loose"),
        median("srm"),
    )


NULLS = {
    "one metric": World(),
    "two metrics": World((0.05, 0.2), (0.0, 0.0)),
    "rare events (0.5%)": World((0.005,)),
    "very rare events (0.1%)": World((0.001,)),
    "nearly always (99.9%)": World((0.999,)),
    "baseline drifts between stages": World(drift=True),
}
HARMS = {
    "5% -> 3% conversion": World(effects=(-0.02,)),
    "5% -> 4%": World(effects=(-0.01,)),
    "5% -> 4.5%": World(effects=(-0.005,)),
    "99.9% -> 97% delivered": World((0.999,), (-0.029,)),
    "99.9% -> 90%": World((0.999,), (-0.099,)),
}
LATE = {
    "5% -> 3%, after 20,000": World(late=-0.02, late_after=20_000),
    "5% -> 4%, after 20,000": World(late=-0.01, late_after=20_000),
    "5% -> 3%, after 50,000": World(late=-0.02, late_after=50_000),
    "6% -> 4%, after 20,000": World(effects=(0.01,), late=-0.02, late_after=20_000),
    "errors 2% -> 6%, 1.5 allowed": World((0.98,), limit=-0.015, late=-0.04, late_after=20_000),
}
GAIN = {"5% -> 6%: completed": World(effects=(0.01,))}
SPLITS = {"split correct (false alarms)": World(), "10% of candidate units lost": World(lost=0.1)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--json", type=Path, help="save the results here")
    args = parser.parse_args()
    started = time.perf_counter()
    print(
        f"{args.trials} rollouts per row, {LOOKS} looks of {BATCH} units, alpha={PLAN.alpha}, "
        "limit 0, conversion 5% unless stated\n"
    )
    groups = ((NULLS, 0), (HARMS, 10), (GAIN, 20), (SPLITS, 30), (LATE, 40))
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {
            name: pool.submit(run, world, args.trials, args.seed + first + i)
            for group, first in groups
            for i, (name, world) in enumerate(group.items())
        }
        done = {name: job.result() for name, job in jobs.items()}
    rows = [{"world": name, **asdict(result)} for name, result in done.items()]
    save(args.json, Path(__file__).name, rows, trials=args.trials, seed=args.seed)
    print("No real difference (truth exactly at the limit, the hardest case)")
    print(f"{'world':34}{'false rollback':>37}{'false completion':>24}")
    print(
        f"{'':34}{'Hindsight':>11}{'one average':>15}{'t-tests':>11}{'sequence':>13}{'t-tests':>11}"
    )
    for name in NULLS:
        x = done[name]
        print(
            f"{name:34}{x.rollback:>11.3f}{x.average_rollback:>15.3f}{x.naive_rollback:>11.3f}"
            f"{x.complete:>13.3f}{x.naive_complete:>11.3f}"
        )
    for title, group in (
        ("Real harm from the start", HARMS),
        ("Harm that begins after so many units of the candidate", LATE),
    ):
        print(f"\n{title}")
        print(f"{'world':34}{'detected':>26}{'median units to rollback':>28}")
        print(f"{'':34}{'Hindsight':>11}{'one average':>15}{'Hindsight':>13}{'one average':>15}")
        for name in group:
            x = done[name]
            print(
                f"{name:34}{x.rollback:>11.3f}{x.average_rollback:>15.3f}"
                f"{x.median_units:>13,.0f}{x.average_units:>15,.0f}"
            )
    print("\nReal gain")
    for name in GAIN:
        print(f"{name:34}{done[name].complete:>11.3f}")
    print("\nSample ratio check")
    print(f"{'world':34}{'alarm at 1e-4':>15}{'alarm at 0.05':>15}{'median units (1e-4)':>22}")
    for name in SPLITS:
        x = done[name]
        units = f"{x.alarm_units:,.0f}" if x.alarm else "-"
        print(f"{name:34}{x.alarm:>15.4f}{x.loose_alarm:>15.4f}{units:>22}")
    print(f"\n{time.perf_counter() - started:.0f} s, {args.workers} processes")


if __name__ == "__main__":
    main()
