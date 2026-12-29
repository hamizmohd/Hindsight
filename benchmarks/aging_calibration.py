"""Does watching a finished rollout keep its promises over two years?

python benchmarks/aging_calibration.py --trials 4000

Each trial is one model, watched for 24 periods and looked at eight times in each. The holdback
is 5%. The model starts better than the old one or exactly at its limit, and may decline later.
With returning users the very same people make up every period, and half of them never convert,
so luck in who was held back lasts for ever. The test is the function that ``aging`` itself uses.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from saving import save
from scipy.stats import norm

from hindsight import aging
from hindsight import rollout as ro

PLAN = ro.RolloutPlan()
HOLDBACK = 0.05
PERIODS, LOOKS = 24, 8
BATCH = 5_000  # units per look, both arms together
RATE = 0.2


@dataclass(frozen=True)
class World:
    before: float = 0.0  # effect on conversion until period `since`; the limit is 0
    after: float = 0.0
    since: int = 0
    returning: bool = False


@dataclass(frozen=True)
class Result:
    aged: float  # fraction called aged at any look of any period
    early: float  # fraction called aged before the decline began
    delay: float  # median periods from the decline to the word
    t_tests: float  # the same looks with ordinary tests
    average: float  # one confidence sequence over all periods together
    average_delay: float


def run(world: World, trials: int, seed: int) -> Result:
    rng = np.random.default_rng(seed)
    first = {k: np.full(trials, np.inf) for k in ("aged", "t", "average")}
    everything = np.zeros((2, 2, trials, 1))  # units and conversions, arm, trial, stage
    held = rng.binomial(BATCH, HOLDBACK, (LOOKS, trials))
    people = np.stack([BATCH - held, held], axis=1)  # look, arm, trial
    active = rng.binomial(people, 0.5)
    r_all = aging._tuning(PLAN, HOLDBACK, PLAN.alpha)
    for k in range(PERIODS):
        effect = world.after if k >= world.since else world.before
        alpha = aging.spend(PLAN.alpha, k)
        r = aging._tuning(PLAN, HOLDBACK, alpha)
        now = np.zeros((2, 2, trials, 1))
        for look in range(LOOKS):
            if world.returning:
                n, able, scale = people[look], active[look], 2.0
            else:
                old = rng.binomial(BATCH, HOLDBACK, trials)
                n = np.stack([BATCH - old, old])
                able, scale = n, 1.0
            rates = np.array([RATE + effect, RATE])[:, None] * scale
            batch = np.stack([n, rng.binomial(able, rates)])[..., None]
            now += batch
            everything += batch
            at = k + (look + 1) / LOOKS
            est, low, high, ready = ro._sequence(now[0], now[1], now[1], r, (alpha, alpha))
            w = (now[0].prod(axis=0) / now[0].sum(axis=0))[:, 0]
            se = (est - low) / np.sqrt((1 + r / w) * np.log((1 + w / r) / (2 * alpha) ** 2))
            _, _, whole, _ = ro._sequence(
                everything[0], everything[1], everything[1], r_all, (PLAN.alpha, PLAN.alpha)
            )
            # Harm needs only enough units, as in judge_metrics.
            hits = {
                "aged": (now[0].min(axis=0)[:, 0] >= ro.MIN_ARM_UNITS) & (high < 0),
                "t": ready & (est + norm.isf(PLAN.alpha) * se < 0),
                "average": (everything[0].min(axis=0)[:, 0] >= ro.MIN_ARM_UNITS) & (whole < 0),
            }
            for name, hit in hits.items():
                first[name][hit & np.isinf(first[name])] = at

    def delay(name: str) -> float:
        late = first[name][np.isfinite(first[name]) & (first[name] > world.since)]
        return float(np.median(late) - world.since) if len(late) else float("nan")

    def share(name: str) -> float:
        return float(np.isfinite(first[name]).mean())

    early = float((first["aged"] <= world.since).mean())
    return Result(
        share("aged"), early, delay("aged"), share("t"), share("average"), delay("average")
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--json", type=Path, help="save the results here")
    args = parser.parse_args()
    started, saved = time.perf_counter(), []
    print(
        f"{args.trials} models per row, {PERIODS} periods of {LOOKS * BATCH:,} units, "
        f"{HOLDBACK:.0%} held back, conversion {RATE:.0%}, alpha={PLAN.alpha}\n"
    )
    print("The model stays exactly at its limit, the hardest case")
    print(f"{'world':36}{'falsely called aged':>22}{'t-tests at every look':>24}")
    for i, (name, world) in enumerate(
        (("new users", World()), ("the same users in every period", World(returning=True)))
    ):
        x = run(world, args.trials, args.seed + i)
        saved.append({"world": name, **asdict(x)})
        print(f"{name:36}{x.aged:>22.3f}{x.t_tests:>24.3f}")
    print("\nThe model was 3 points better and then declines")
    print(
        f"{'':36}{'called aged':>13}{'median delay':>14}"
        f"{'one long average':>20}{'delay':>8}{'early':>9}"
    )
    rows = (
        ("to 5 points worse, in period 4", World(0.03, -0.05, 3)),
        ("to 5 points worse, in period 13", World(0.03, -0.05, 12)),
        ("to 3 points worse, in period 4", World(0.03, -0.03, 3)),
        ("to 3 points worse, in period 13", World(0.03, -0.03, 12)),
        ("to 1 point worse, in period 4", World(0.03, -0.01, 3)),
        ("the same as row 2, same users", World(0.03, -0.05, 12, True)),
    )
    for i, (name, world) in enumerate(rows):
        x = run(world, args.trials, args.seed + 10 + i)
        saved.append({"world": name, **asdict(x)})
        print(
            f"{name:36}{x.aged:>13.3f}{x.delay:>14.2f}{x.average:>20.3f}{x.average_delay:>8.2f}{x.early:>9.3f}"
        )
    save(args.json, Path(__file__).name, saved, trials=args.trials, seed=args.seed)
    print(
        "\nDelays are in periods. Early: called aged before the decline. "
        f"{time.perf_counter() - started:.0f} s, 1 process"
    )


if __name__ == "__main__":
    main()
