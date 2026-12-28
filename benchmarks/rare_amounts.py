"""How often does the warning about few logged amounts appear, and does it miss a wrong verdict?

python benchmarks/rare_amounts.py --trials 100    # a quick look
python benchmarks/rare_amounts.py --trials 1000   # what docs/DESIGN.md quotes

Every candidate sits exactly on its limit, as in stress.py. So an approval is wrong, and so is a
block, and each may happen in at most 5% of the logs.
Three sets: the cases with costs or revenue of stress.py, the known bad patterns in longer logs, and
models that send only a part of the changed decisions to the rarely logged action.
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
from saving import save
from stress import ALPHA, CASES, UP, Shop, Single, metric, money, policy_for

from hindsight.config import ReleasePolicy
from hindsight.data import ArraySource, Batch, hash_ints
from hindsight.gate import evaluate


@dataclass(frozen=True)
class Part:
    """A share of the customers goes to a rare action, where costs vary more. The others go to a
    common action, which changes nothing."""

    share: float
    n: int = 40_000

    def data(self, seed: int) -> tuple[Batch, ReleasePolicy]:
        rng = np.random.default_rng(seed)
        n, logged = self.n, np.array([0.5, 0.4, 0.1])
        common, rare = money(0.05, 1.4), money(0.05, 1.8)
        action, luck = rng.choice(3, n, p=logged), rng.random(n)
        moved = rng.random(n) < self.share
        y = np.where(action == 2, rare.draw(rng, luck), common.draw(rng, luck))
        truth = -(self.share - logged[2]) * (rare.mean - common.mean)
        x = np.column_stack([rng.normal(size=n), moved]).astype(float)
        candidate = np.eye(3)[np.where(moved, 2, 1)]
        batch = Batch(x, action, logged[action], y[:, None], candidate, hash_ints(np.arange(n)))
        return batch, policy_for(metric("decrease", truth))


def is_yes_no(world: Any) -> bool:
    if isinstance(world, Shop):
        return not world.spread
    return not isinstance(world, Single) or {world.today.kind, world.then.kind} == {"yes/no"}


WORLDS: dict[tuple[str, str], Any] = {
    ("known" if name.startswith("unseen") else "sound", name): world
    for name, world in CASES.items()
    if not is_yes_no(world) and not world.groups  # groups are not judged at their limit
}
for amounts in (500, 1000, 2000):
    rows = max(20_000, amounts * 100 // 3)
    rate = amounts * 10 / rows
    WORLDS |= {
        ("longer", f"larger and wider costs, {amounts:,} seen"): Single(
            rows, 0.1, money(rate, 0.5), money(rate, 1.5)
        ),
        ("longer", f"wider costs, {amounts:,} seen"): Single(
            rows, 0.1, money(rate, 1.4), money(rate, 1.8)
        ),
        ("longer", f"wider revenue, {amounts:,} seen"): Single(
            rows, 0.1, money(rate, 1.4), money(rate, 2.0), UP
        ),
    }
for share in (0.03, 0.07, 0.15, 0.3, 0.6):
    # Of the decisions that change, 0.9 s move to the rare action and 0.6 (1 - s) to the common one.
    part = 0.9 * share / (0.9 * share + 0.6 * (1 - share))
    WORLDS["part", f"{part:.0%} of the changed decisions"] = Part(share)


def one(job: tuple[tuple[str, str], int]) -> tuple[bool, bool, bool, int]:
    """Was it approved, was it blocked, was there a warning, and how many amounts did it name?"""
    world = WORLDS[job[0]]
    batch, policy = world.data(job[1])
    clustered = getattr(world, "active", False) or getattr(world, "per_user", 1) > 1
    report = evaluate(ArraySource(batch, clustered=clustered), policy)
    warned = report.estimates.warnings or ()
    seen = sum(a.amounts for w in warned for a in w.actions)
    return report.verdict == "approve", report.verdict == "block", bool(warned), seen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="save the results here")
    args = parser.parse_args()
    print(f"{args.trials} logs per case. Silent: approved, or blocked, without a warning")
    began, results = time.perf_counter(), []
    with ProcessPoolExecutor(args.workers) as pool:
        for kind, name in WORLDS:
            jobs = [((kind, name), args.seed + i) for i in range(args.trials)]
            runs = np.array(list(pool.map(one, jobs, chunksize=max(args.trials // 100, 1))))
            wrong, warned = runs[:, :2] > 0, runs[:, 2] > 0
            silent = (wrong & ~warned[:, None]).mean(axis=0)
            row = {
                "set": kind,
                "case": name,
                "approved": float(wrong[:, 0].mean()),
                "blocked": float(wrong[:, 1].mean()),
                "warned": float(warned.mean()),
                "silent": float(silent.max()),
                "most_amounts": int(runs[:, 3].max()),
            }
            results.append(row)
            print(
                f"  {kind:<7}{name:<46}approved {row['approved']:5.1%}  blocked "
                f"{row['blocked']:5.1%}  warned {row['warned']:6.1%}  "
                f"silent {row['silent']:5.1%}  at most {row['most_amounts']:,} amounts named",
                flush=True,
            )
    for kind in ("known", "sound"):
        of = [r["warned"] for r in results if r["set"] == kind]
        print(f"{kind}: {len(of)} cases, warned in {np.mean(of):.1%} of their logs")
    save(args.json, "rare_amounts.py", results, trials=args.trials, seed=args.seed, alpha=ALPHA)
    print(f"{time.perf_counter() - began:.0f} s, {args.workers} processes")


if __name__ == "__main__":
    main()
