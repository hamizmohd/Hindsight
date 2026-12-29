"""Does a rollout complete too early if some users fail again and again with the new model?

python benchmarks/rollout_repeats.py --trials 3000 --json benchmarks/results/rollout-repeats.json

A user who meets 20 decisions can fail 20 times, and while the rollout is small nobody may have met
such a user yet. The same holds for one whose successes all vanish, and for the few users who decide
far more often than the others. Every rollout goes through ``decide``: 1,000 users arrive, it
looks, and the share of the new model grows when it says so. The first cases are exactly at their
limit, so every completion is wrong. The others are sound models, and show how much longer they
have to wait.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from numpy.typing import NDArray
from saving import save

from hindsight.rollout import Action, ArmTotals, LiveMetric, RolloutPlan, StageTotals, decide

PLAN = RolloutPlan()
SHORT, SHORTEST = RolloutPlan(stages=(0.01, 0.05, 0.25)), RolloutPlan(stages=(0.01, 0.05))
BATCH = 1000  # users per look, both arms together
LOOKS = 150
CHUNK = 25  # rollouts per job


@dataclass(frozen=True)
class World:
    decisions: int  # that one user meets
    harmed: float = 0.0  # share of the new model's users who fail again and again
    times: int = 0  # how often those fail
    once: float = 0.0  # share of all users who fail once, whichever model they have
    each: float = 0.0  # chance of a failure in every decision, whichever model
    room: float = 0.0  # how far the limit is beyond the truth, per user
    rises: bool = False  # successes are counted: whoever fails lacks one
    busy: float = 0.0  # share of users who have many decisions, while the others have one
    many: int = 0  # how many those have. The users who fail again and again are among them
    plan: RolloutPlan = PLAN

    @property
    def most(self) -> float:
        """What a log says of the busy users, see `busy` in skew.py."""
        if not self.busy:
            return float(self.decisions)
        size, square = 1 + self.busy * (self.many - 1), 1 + self.busy * (self.many**2 - 1)
        return square / size

    def users(self, rng: np.random.Generator, n: int, new: bool) -> NDArray[np.float64]:
        """Users, failures and their squares."""
        once = rng.binomial(n, self.once)
        often = rng.binomial(n, self.harmed) if new else 0
        total, square = once + often * self.times, once + often * self.times**2
        if self.each:
            size = self.decisions
            if self.busy:
                size = np.where(rng.random(n) < self.busy, self.many, self.decisions)
            how_many = np.bincount(rng.binomial(size, self.each, n))
            values = np.arange(len(how_many))
            total += int(how_many @ values)
            square += int(how_many @ values**2)
        if self.rises:  # from the number of failures to that of successes
            square = n * self.decisions**2 - 2 * self.decisions * total + square
            total = n * self.decisions - total
        return np.array([n, total, square], dtype=float)


AT_LIMIT = {
    "1 user in 300 fails 20 of 20 times": World(20, 1 / 300, 20, 0.004),
    "1 user in 1,000 fails 20 of 20 times": World(20, 0.001, 20, 0.004),
    "1 user in 3,000 fails 20 of 20 times": World(20, 1 / 3000, 20, 0.004),
    "1 user in 1,000 fails 10 of 20 times": World(20, 0.001, 10, 0.004),
    "1 user in 1,000 fails 5 of 5 times": World(5, 0.001, 5, 0.004),
    "1 user in 1,000 fails 3 of 3 times": World(3, 0.001, 3, 0.004),
    "1 user in 1,000 fails 2 of 2 times": World(2, 0.001, 2, 0.004),
    "1 user in 1,000 fails 100 of 100 times": World(100, 0.001, 100, 0.004),
    "1 user in 1,000 fails 40 times, 20 on average": World(20, 0.001, 40, 0.004),
    "1 user in 1,000 fails 20 times, 5% of all once": World(20, 0.001, 20, 0.05),
    "one decision per user, 1 user in 1,000 fails": World(1, 0.001, 1, 0.004),
    "lists of 10, 1 user in 1,000 fails at every position": World(10, 0.001, 10, 0.004),
    "1 user in 1,000 loses 20 of 20 successes": World(20, 0.001, 20, 0.004, rises=True),
    "the same, last step 25%": World(20, 0.001, 20, 0.004, rises=True, plan=SHORT),
    "the same, last step 5%": World(20, 0.001, 20, 0.004, rises=True, plan=SHORTEST),
    "1 user in 3,000 loses 20 of 20, last step 5%": World(
        20, 1 / 3000, 20, 0.004, rises=True, plan=SHORTEST
    ),
    "5% have 20 decisions, 1 user in 1,000 fails always": World(
        1, 0.001, 20, 0.004, busy=0.05, many=20
    ),
    "2% have 50 decisions, 1 user in 1,000 fails always": World(
        1, 0.001, 50, 0.004, busy=0.02, many=50
    ),
    "1% have 200 decisions, 1 user in 1,000 fails always": World(
        1, 0.001, 200, 0.004, busy=0.01, many=200
    ),
}
SOUND = {
    "one decision, 1% fail, limit 0.5 points": World(1, each=0.01, room=0.005),
    "3 decisions, 5% fail, limit 1 point": World(3, each=0.05, room=0.03),
    "5 decisions, 0.5% fail, limit 0.3 points": World(5, each=0.005, room=0.015),
    "20 decisions, 1% fail, limit 0.5 points": World(20, each=0.01, room=0.1),
    "3 decisions, 20% buy, limit 2 points": World(3, each=0.8, room=0.06, rises=True),
    "20 decisions, 99% succeed, limit 0.5 points": World(20, each=0.01, room=0.1, rises=True),
    "2% have 50 decisions, 1% fail, limit 0.5 points": World(
        1, each=0.01, room=0.0099, busy=0.02, many=50
    ),
}


def rollout(world: World, rng: np.random.Generator, looks: int = LOOKS) -> tuple[str, int]:
    """How it ended, and after how many looks."""
    limit = -world.harmed * world.times - world.room
    sign = 1.0 if world.rises else -1.0
    metric = (LiveMetric("result", sign, limit, world.most),)
    arms, history, stage = np.zeros((2, 3)), [], 0
    for look in range(looks):
        new = int(rng.binomial(BATCH, world.plan.stages[stage]))
        arms[0] += world.users(rng, new, new=True)
        arms[1] += world.users(rng, BATCH - new, new=False)
        totals = [ArmTotals(int(n), (t,), (s,)) for n, t, s in arms.tolist()]
        history = [*history[:stage], StageTotals(world.plan.stages[stage], *totals)]
        action = decide(world.plan, metric, history).action
        if action in (Action.COMPLETE, Action.ROLLBACK):
            return action.value, look + 1
        if action is Action.ADVANCE:
            stage += 1
    return "open", looks


def chunk(job: tuple[str, int, int]) -> list[tuple[str, int]]:
    name, seed, looks = job
    rng = np.random.default_rng(seed)
    return [rollout({**AT_LIMIT, **SOUND}[name], rng, looks) for _ in range(CHUNK)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--looks", type=int, default=LOOKS, help="how long a rollout may take")
    parser.add_argument("--only", default="", help="cases whose name contains this; '|' for or")
    parser.add_argument("--json", type=Path, help="save the results here")
    args = parser.parse_args()
    began, rows = time.perf_counter(), list[dict[str, Any]]()
    print(
        f"{args.trials} rollouts per case, {args.looks} looks of {BATCH:,} users, "
        f"alpha={PLAN.alpha}"
    )
    print(f"{'':50}{'completed':>10}{'rolled back':>13}{'median looks':>14}")
    with ProcessPoolExecutor(args.workers) as pool:
        for name in [n for n in {**AT_LIMIT, **SOUND} if any(p in n for p in args.only.split("|"))]:
            jobs = [(name, args.seed + i, args.looks) for i in range(args.trials // CHUNK)]
            ends = [end for part in pool.map(chunk, jobs) for end in part]
            looks = [n for how, n in ends if how == "complete"]
            rows.append(
                {
                    "case": name,
                    "sound": name in SOUND,
                    "completed": len(looks) / len(ends),
                    "rolled_back": sum(how == "rollback" for how, _ in ends) / len(ends),
                    "median_looks": float(np.median(looks)) if looks else None,
                }
            )
            row = rows[-1]
            wait = "-" if row["median_looks"] is None else f"{row['median_looks']:.0f}"
            print(
                f"{name:50}{row['completed']:>10.1%}{row['rolled_back']:>13.1%}{wait:>14}",
                flush=True,
            )
    about = {"trials": args.trials, "seed": args.seed, "looks": args.looks}
    save(args.json, "rollout_repeats.py", rows, **about)
    print(f"{time.perf_counter() - began:.0f} s, {args.workers} processes")


if __name__ == "__main__":
    main()
