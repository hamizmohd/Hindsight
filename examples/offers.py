"""The whole journey for an offer model, offline: explore, log, export, judge, roll out.

    python examples/offers.py                 # uses a temporary folder
    python examples/offers.py --out my-run    # keeps the files (use a new folder each time)

The shop and its customers are simulated; every `hindsight` call is the real one.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np

from hindsight.cli import main as hindsight
from hindsight.sdk import DecisionLogger, Explorer, assign, write_candidate

OFFERS = ("no_offer", "free_shipping", "discount", "bundle")
METRICS = ("converted", "complained")
DAY = 86_400.0

POLICY = """\
name = "Offer model v2"

[columns]
cluster = "user_id"
features = ["recency", "basket"]

[[metrics]]
name = "converted"
role = "primary"
min_improvement = 0.0

[[metrics]]
name = "complained"
role = "guardrail"
direction = "decrease"
min_improvement = -0.01
"""


class Shop:
    """The part you cannot see in real life: how customers react to each offer."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def visitor(self) -> dict[str, float | str]:
        return {
            "recency": float(self.rng.random()),
            "basket": float(self.rng.random()),
            "device": "mobile" if self.rng.random() < 0.6 else "desktop",
        }

    def react(self, visitor: dict[str, float | str], offer: str) -> dict[str, int]:
        best = new_model_favourite(visitor)
        p_buy = 0.08 + (0.10 if offer == best else 0.0) + (0.02 if offer != "no_offer" else 0.0)
        p_complain = 0.02 if offer == "discount" else 0.015
        return {
            "converted": int(self.rng.random() < p_buy),
            "complained": int(self.rng.random() < p_complain),
        }


def todays_scores(visitor: dict[str, float | str]) -> list[float]:
    """The model in production: a blunt rule that leans on free shipping."""
    return [0.0, 1.0, float(visitor["basket"]), 0.2]


def new_model_favourite(visitor: dict[str, float | str]) -> str:
    if float(visitor["basket"]) > 0.5:
        return "bundle" if float(visitor["recency"]) > 0.5 else "discount"
    return "free_shipping" if float(visitor["recency"]) > 0.5 else "no_offer"


def new_scores(visitor: dict[str, float | str]) -> list[float]:
    favourite = new_model_favourite(visitor)
    return [float(offer == favourite) for offer in OFFERS]


# One explorer per model. The new model keeps exploring too, so its successor can be judged.
today = Explorer(OFFERS, strategy="softmax", temperature=0.7, floor=0.05, seed=1)
new = Explorer(OFFERS, epsilon=0.1, floor=0.02, seed=2)


def serve(shop: Shop, folder: Path, decisions: int) -> None:
    """A month of live traffic. Note what is logged: the propensity `choose` returned."""
    start = time.time() - 30 * DAY
    with DecisionLogger(folder) as logger:
        for i in range(decisions):
            visitor = shop.visitor()
            choice = today.choose(todays_scores(visitor))
            at = start + i * 20 * DAY / decisions
            decision = logger.log_decision(
                choice.action,
                choice.propensity,
                visitor,
                unit=f"user-{int(shop.rng.integers(decisions // 2))}",
                at=at,
            )
            result = shop.react(visitor, choice.action)
            if any(result.values()):  # silence means it did not happen; export fills the zero
                logger.log_outcome(decision, result, at=at + 3600)


def offline_verdict(folder: Path) -> int:
    with DecisionLogger(folder / "events") as logger:
        report = logger.export(
            folder / "log.csv",
            metrics=METRICS,
            window=7 * DAY,
            missing=dict.fromkeys(METRICS, 0),
        )
    print(f"Exported {report.rows:,} decisions ({report.immature} too young to count).")
    write_candidate(
        report.path,
        folder / "candidate.csv",
        OFFERS,
        lambda visitor: new.probabilities(new_scores(visitor)),
        features=["recency", "basket"],
    )
    (folder / "policy.toml").write_text(POLICY, encoding="utf-8")
    # The same command a deployment pipeline runs; its exit code is the verdict.
    return hindsight(
        [
            "evaluate",
            *("--logs", str(report.path)),
            *("--candidate", str(folder / "candidate.csv")),
            *("--policy", str(folder / "policy.toml")),
            *("--db", str(folder / "hindsight.db")),
        ]
    )


def rollout(shop: Shop, users_per_look: int = 3000, looks: int = 16) -> str:
    """Route a growing share of new users to the new model and ask after every batch."""
    try:
        from hindsight.rollout import (
            Action,
            ArmTotals,
            LiveMetric,
            RolloutPlan,
            StageTotals,
            decide,
        )
    except ImportError:
        print("\nThis installation has no rollout module; stopping after the offline verdict.")
        return "unavailable"

    plan = RolloutPlan(stages=(0.05, 0.25, 0.5))
    metrics = [LiveMetric("converted", 1.0, 0.0), LiveMetric("complained", -1.0, -0.01)]
    counts = {"candidate": 0, "control": 0}
    totals = {arm: np.zeros(len(METRICS)) for arm in counts}

    def snapshot(share: float) -> StageTotals:
        def arm(name: str) -> ArmTotals:
            # one decision per user here and outcomes are 0 or 1, so the squares equal the sums
            values = tuple(totals[name].tolist())
            return ArmTotals(counts[name], values, values)

        return StageTotals(share, arm("candidate"), arm("control"))

    history: list[StageTotals] = []
    stage, user = 0, 0
    print("\nRollout (cumulative users per arm)")
    for _ in range(looks):
        share = plan.stages[stage]
        for _ in range(users_per_look):
            user += 1
            arm = assign(f"new-user-{user}", "offers-v2", share)
            visitor = shop.visitor()
            if arm == "candidate":
                choice = new.choose(new_scores(visitor))
            else:
                choice = today.choose(todays_scores(visitor))
            result = shop.react(visitor, choice.action)
            counts[arm] += 1
            totals[arm] += [result[m] for m in METRICS]
        history = [*history[:stage], snapshot(share)]
        decision = decide(plan, metrics, history)
        print(
            f"  {share:>4.0%}  candidate {counts['candidate']:>6,}  control "
            f"{counts['control']:>6,}  {decision.action.value}"
        )
        if decision.action in (Action.ROLLBACK, Action.COMPLETE):
            print(f"  {decision.reason}")
            return decision.action.value
        if decision.action is Action.ADVANCE:
            stage += 1
            history.append(snapshot(plan.stages[stage]))
    print("  Still undecided; a real rollout would keep collecting.")
    return "hold"


def run(folder: Path, decisions: int = 16_000) -> int:
    shop = Shop(seed=7)
    print(f"1. Serving {decisions:,} decisions with today's model, exploring and logging")
    serve(shop, folder / "events", decisions)
    print("2. Judging the new model from that log")
    verdict = offline_verdict(folder)
    if verdict != 0:
        print("\nNot approved, so nothing is rolled out.")
        return verdict
    print("\n3. Approved, so roll out gradually")
    rollout(shop)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hindsight end-to-end example")
    parser.add_argument("--out", type=Path, help="folder to keep the files in (must be new)")
    parser.add_argument("--decisions", type=int, default=16_000)
    args = parser.parse_args()
    if args.out:
        if args.out.exists() and any(args.out.iterdir()):
            parser.error(f"{args.out} is not empty; old decisions would be mixed with new ones")
        args.out.mkdir(parents=True, exist_ok=True)
        raise SystemExit(run(args.out, args.decisions))
    with tempfile.TemporaryDirectory() as temporary:
        code = run(Path(temporary), args.decisions)
    raise SystemExit(code)
