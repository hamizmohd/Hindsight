"""Named groups that look worse than their limit: how much harm passes, and what caution costs.

    python benchmarks/group_rule.py --trials 3000

Harm to a small group is often not proven, so it does not block. An approval is withheld if such a
group looks worse than its limit by more than `SUSPECT` standard errors, see segments.py. Among
many sound groups some look worse by luck, so a stricter rule costs sound approvals. All rules here
judge the same logs. "never" is what versions up to 2.9.0 did.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from saving import save

from hindsight.config import Metric, ReleasePolicy, Segments, Statistics
from hindsight.data import ArraySource, Batch, hash_ints
from hindsight.gate import evaluate

RULES = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class Groups:
    """A yes/no result that should not fall. The size of the group in place r follows 1 / r."""

    groups: int
    n: int
    allowed: float  # loss in one group
    rate: float = 0.1
    logged: float = 0.3
    gain: float = 0.0  # of everybody
    lost: float = 0.0  # by the smallest group, instead
    moved: float = 1.0  # share of decisions that change

    def report(self, seed: int) -> tuple[bool, float]:
        """Whether nothing else stands in the way, and how far beyond its limit a group looks."""
        rng = np.random.default_rng(seed)
        size = 1 / np.arange(1, self.groups + 1)
        group = rng.choice(self.groups, self.n, p=size / size.sum())
        action = (rng.random(self.n) < self.logged).astype(np.int64)
        moves = rng.random(self.n) < self.moved
        # Divided so that the whole group gains or loses this much under the new model.
        effect = np.where(group == self.groups - 1, -self.lost, self.gain)
        effect = effect / (1 - self.logged) / self.moved
        won = rng.random(self.n) < self.rate + effect * (moves & (action == 1))
        logged = np.array([1 - self.logged, self.logged])
        batch = Batch(
            np.column_stack([moves, rng.normal(size=self.n)]).astype(float),
            action,
            logged[action],
            won.astype(float)[:, None],
            np.where(moves[:, None], [0.0, 1.0], logged),
            hash_ints(np.arange(self.n)),
            group[:, None],
            (tuple(f"g{i}" for i in range(self.groups)),),
        )
        limits = {"min_improvement": -0.02, "segment_min_improvement": -self.allowed}
        policy = ReleasePolicy(
            name="groups",
            metrics=(Metric(name="sold", role="primary", **limits),),
            statistics=Statistics(candidate_budget=3),
            segments=Segments(columns=("country",)),
        )
        report = evaluate(ArraySource(batch), policy)
        judged = [m for g in report.estimates.segments for m in g.metrics]
        free = (
            all(c.passed for c in report.checks)
            and all(o == "pass" for o in report.metric_outcomes)
            and all(m.outcome != "fail" for m in judged)
        )
        beyond = [
            (m.limit - m.estimate) / m.se
            for m in judged
            if m.outcome == "uncertain" and m.limit is not None and m.se
        ]
        return free, max(beyond, default=-np.inf)


SOUND = {
    "5 countries, 5 points allowed": Groups(5, 20_000, 0.05),
    "5 countries, 3 points allowed": Groups(5, 20_000, 0.03),
    "20 countries, 5 points allowed": Groups(20, 50_000, 0.05),
    "20 countries, 3 points allowed": Groups(20, 50_000, 0.03),
    "50 countries, 3 points allowed": Groups(50, 200_000, 0.03),
    "20 countries, 3 points, a fifth changes": Groups(20, 50_000, 0.03, moved=0.2),
    "20 countries, 3 points, 1 point better": Groups(20, 50_000, 0.03, gain=0.01),
}
HARMED = {
    "smallest of 5 loses 5 points, all that is allowed": Groups(5, 20_000, 0.05, 0.15, lost=0.05),
    "smallest of 5 loses 7 points, 5 allowed": Groups(5, 20_000, 0.05, 0.15, lost=0.07),
    "smallest of 5 loses 9 points, 5 allowed": Groups(5, 20_000, 0.05, 0.15, lost=0.09),
    "smallest of 5 loses 13 points, 5 allowed": Groups(5, 8_000, 0.05, 0.3, lost=0.13),
}


def one(job: tuple[str, int]) -> tuple[bool, float]:
    return {**SOUND, **HARMED}[job[0]].report(job[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="save the results here")
    args = parser.parse_args()
    began, rows = time.perf_counter(), []
    print(f"Approved, of {args.trials} logs per row. Withheld beyond this many standard errors:")
    print(f"{'':<52}{'never':>8}" + "".join(f"{r:>8.2f}" for r in RULES))
    with ProcessPoolExecutor(args.workers) as pool:
        for name in (*SOUND, *HARMED):
            jobs = [(name, args.seed + t) for t in range(args.trials)]
            free, beyond = map(np.array, zip(*pool.map(one, jobs, chunksize=5), strict=True))
            approved = [float((free & (beyond <= r)).mean()) for r in (np.inf, *RULES)]
            rows.append(
                {
                    "case": name,
                    "sound": name in SOUND,
                    "never": approved[0],
                    "approved": dict(zip(map(str, RULES), approved[1:], strict=True)),
                }
            )
            print(f"{name:<52}" + "".join(f"{a:>8.1%}" for a in approved), flush=True)
    save(args.json, "group_rule.py", rows, trials=args.trials, seed=args.seed)
    print(f"{time.perf_counter() - began:.0f} s, {args.workers} processes")


if __name__ == "__main__":
    main()
