"""Calibration of ranked-list and number-choice verdicts in worlds where the truth is known.

    python benchmarks/choices_calibration.py --trials 200

"False approval" sets the requirement to the candidate's true improvement, so every approval there
is wrong: the rate should be at most alpha (5%). "Coverage" is how often the 90% interval holds the
truth. "Power" asks only that the candidate is not worse than today, when it is truly better.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from saving import save

from hindsight.config import Metric, ReleasePolicy, Statistics
from hindsight.continuous import NumberBatch, bandwidth_for, judge_numbers
from hindsight.data import Float, hash_ints
from hindsight.slates import SlateBatch, judge_slates

ITEMS, SHOWN, CONTEXTS = 5, 3, 8


def policy(requirement: float = 0.0) -> ReleasePolicy:
    return ReleasePolicy(
        name="bench",
        metrics=(Metric(name="converted", role="primary", min_improvement=requirement),),
        statistics=Statistics(candidate_budget=1),
    )


class Slates:
    """Every possible list is enumerated, so probabilities and the truth are exact.

    `kind`: "position" (a click depends on item and position only), "rivals" (a strong item higher
    up steals clicks, which breaks the item-position assumption) or "list" (one purchase per list
    that depends on the list as a whole). The old system draws without replacement.
    """

    def __init__(self, kind: str = "position", shift: float = 0.5, seed: int = 3):
        rng = np.random.default_rng(seed)
        self.kind = kind
        self.lists = np.array(list(itertools.permutations(range(ITEMS), SHOWN)))
        appeal = rng.uniform(0.05, 0.6, (CONTEXTS, ITEMS))
        scores = appeal * 2 + rng.normal(0, 0.4, appeal.shape)  # an imperfect old ranker
        self.old, self.old_step = self._ranker(scores)
        self.new, self.new_step = self._ranker(scores + shift * 6 * (appeal - 0.3))
        chance = appeal[:, self.lists] * np.array([1.0, 0.7, 0.5])  # context x list x position
        if kind == "rivals":
            above = np.cumsum(appeal[:, self.lists], axis=2) - appeal[:, self.lists]
            chance = chance * np.clip(1 - 1.2 * above, 0.05, 1)
        if kind == "list":
            # Buying needs one great item, and two good ones side by side add to it.
            shown = appeal[:, self.lists]
            whole = 0.5 * shown.max(axis=2) + 0.4 * shown[:, :, 0] * shown[:, :, 1]
            chance = np.repeat(whole[:, :, None], SHOWN, axis=2)
        self.chance = chance
        value = chance[:, :, 0] if kind == "list" else chance.sum(axis=2)
        self.truth = float(((self.new - self.old) * value).sum(axis=1).mean())

    def _ranker(self, scores: Float) -> tuple[Float, Float]:
        """Probability of each list, and of each of its items given the ones above."""
        odds = np.exp(scores)[:, self.lists]
        left = np.exp(scores).sum(axis=1)[:, None, None] - (np.cumsum(odds, axis=2) - odds)
        step = odds / left
        return step.prod(axis=2), step

    def _marginal(self, lists: Float) -> Float:
        """context x position x item: probability that the item lands at the position."""
        out = np.zeros((CONTEXTS, SHOWN, ITEMS))
        for p in range(SHOWN):
            for i in range(ITEMS):
                out[:, p, i] = lists[:, self.lists[:, p] == i].sum(axis=1)
        return out

    def batch(self, n: int, seed: int, probabilities: str = "") -> SlateBatch:
        """`probabilities`: "marginal" or "chain"; by default what the estimator asks for."""
        rng = np.random.default_rng(seed)
        x = rng.integers(CONTEXTS, size=n)
        cumulative = self.old.cumsum(axis=1)[x]
        drawn = np.minimum((cumulative < rng.random((n, 1))).sum(axis=1), len(self.lists) - 1)
        if (probabilities or ("chain" if self.kind == "list" else "marginal")) == "chain":
            p, q = self.old_step[x, drawn], self.new_step[x, drawn]
        else:
            items, slot = self.lists[drawn], np.arange(SHOWN)
            p = self._marginal(self.old)[x[:, None], slot, items]
            q = self._marginal(self.new)[x[:, None], slot, items]
        luck = rng.random((n, 1 if self.kind == "list" else SHOWN))
        outcomes = (luck < self.chance[x, drawn]).astype(float)
        return SlateBatch(
            q / p, outcomes[:, :, None], np.ones((n, SHOWN), bool), hash_ints(np.arange(n))
        )


def slates_run(
    world: Slates, n: int, seed: int, requirement: float, probabilities: str = ""
) -> dict[str, Any]:
    return judge_slates(
        [world.batch(n, seed, probabilities)],
        policy(requirement),
        outcomes="list" if world.kind == "list" else "position",
    )


@dataclass(frozen=True)
class Prices:
    """Choose a price in [0, 10]. Demand depends on the request and the price.

    `kind`: "inside" (candidate chooses mid-range), "edge" (always the lowest price), "jump"
    (demand drops from
    60% to 20% at 5.00, just below the candidate's price) or "gap" (the old system never
    charged above 6, the candidate charges 8).
    """

    kind: str = "inside"

    def chosen(self, x: Float) -> Float:
        fixed = {"edge": 0.0, "jump": 5.01, "gap": 8.0}
        if self.kind in fixed:
            return np.full(len(x), fixed[self.kind])
        return np.clip(4.5 + 1.2 * x, 0.5, 9.5)

    def chance(self, x: Float, a: Float) -> Float:
        if self.kind == "edge":
            out: Float = 0.1 + 0.6 * np.exp(-a / 2.5) + 0.03 * np.tanh(x)
            return out
        smooth: Float = 0.1 + 0.5 * np.exp(-((a - 5 - x) ** 2) / 8)
        if self.kind == "jump":
            smooth = np.where(a < 5.0, 0.6, 0.2)
        return smooth

    @property
    def top(self) -> float:
        return 6.0 if self.kind == "gap" else 10.0

    def truth(self) -> float:
        rng = np.random.default_rng(1)
        x = rng.normal(size=1_000_000)
        a = rng.uniform(0, self.top, len(x))
        return float(self.chance(x, self.chosen(x)).mean() - self.chance(x, a).mean())

    def batch(self, n: int, seed: int) -> NumberBatch:
        rng = np.random.default_rng(seed)
        x = rng.normal(size=n)
        a = rng.uniform(0, self.top, n)
        y = (rng.random(n) < self.chance(x, a)).astype(float)
        return NumberBatch(
            a, np.full(n, 1 / self.top), self.chosen(x), y[:, None], hash_ints(np.arange(n))
        )


def prices_run(world: Prices, n: int, seed: int, requirement: float) -> dict[str, Any]:
    batch = world.batch(n, seed)
    a = batch.action
    return judge_numbers(
        [batch],
        policy(requirement),
        bandwidth=bandwidth_for(float(a.std()), n),
        low=float(a.min()),
        high=max(float(a.max()), 8.0) if world.kind == "gap" else float(a.max()),
    )


@dataclass(frozen=True)
class Case:
    name: str
    family: str
    kind: str
    n: int
    probabilities: str = ""


CASES = (
    Case("lists, per position", "slates", "position", 8000),
    Case("lists, rivals (assumption broken)", "slates", "rivals", 8000),
    Case("lists, whole-list outcome", "slates", "list", 8000),
    Case("whole-list, marginal probs given", "slates", "list", 8000, "marginal"),
    Case("prices, mid-range", "prices", "inside", 20000),
    Case("prices, always the edge", "prices", "edge", 120000),
    Case("prices, jump at 5.00", "prices", "jump", 20000),
    Case("prices, never tried (gap)", "prices", "gap", 20000),
)


def approves_at_zero(report: dict[str, Any]) -> bool:
    """The verdict under "not worse than today", read off a report made for another requirement."""
    sound = all(c["passed"] or c["name"] == "Bandwidth does not decide" for c in report["checks"])
    alternatives = report["diagnostics"].get("bandwidth", {}).get("estimates", [])
    return (
        sound
        and report["metrics"][0]["dr"]["low"] > 0
        and all(e["metrics"][0]["estimate"] > 0 for e in alternatives)
    )


def run(job: tuple[Case, int, int]) -> dict[str, Any]:
    case, trials, first = job
    world: Any = Slates(case.kind) if case.family == "slates" else Prices(case.kind)
    truth = world.truth if case.family == "slates" else world.truth()

    def once(seed: int, requirement: float) -> dict[str, Any]:
        if case.family == "slates":
            return slates_run(world, case.n, seed, requirement, case.probabilities)
        return prices_run(world, case.n, seed, requirement)

    false = covered = refused = power = 0
    bias = 0.0
    for seed in range(first, first + trials):
        at_truth = once(seed, truth)
        effect = at_truth["metrics"][0]["dr"]
        false += at_truth["verdict"] == "approve"
        covered += effect["low"] <= truth <= effect["high"]
        bias += effect["estimate"] - truth
        refused += any(not c["passed"] for c in at_truth["checks"])
        power += approves_at_zero(at_truth)
    return {
        "case": case.name,
        "decisions": case.n,
        "true_gain": truth,
        "bias": bias / trials,
        "false_approval": false / trials,
        "range_held_truth": covered / trials,
        "power": power / trials if truth > 0.005 else None,
        "refused": refused / trials,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", default="", help="cases whose name contains this")
    parser.add_argument("--json", type=Path, help="save the results here")
    args = parser.parse_args()
    print(f"{args.trials} trials per row, alpha 0.05\n")
    print("| case | n | true gain | bias | false approval | coverage (90%) | power | refused |")
    print("|---|---|---|---|---|---|---|---|")
    rows = []
    cases = [case for case in CASES if args.only in case.name]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(run, [(case, args.trials, args.seed) for case in cases]):
            rows.append(r)
            better = "-" if r["power"] is None else f"{r['power']:.0%}"
            print(
                f"| {r['case']} | {r['decisions']:,} | {r['true_gain']:+.4f} | {r['bias']:+.4f} | "
                f"{r['false_approval']:.1%} | {r['range_held_truth']:.1%} | {better} | "
                f"{r['refused']:.1%} |",
                flush=True,
            )
    save(args.json, "choices_calibration.py", rows, trials=args.trials, seed=args.seed)


if __name__ == "__main__":
    main()
