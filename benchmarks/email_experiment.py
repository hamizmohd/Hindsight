"""Second real-world check: predict targeting rules from a randomised email experiment.

64,000 customers were sent a men's email, a women's email or nothing, at random. Any targeting rule
can therefore be replayed. We predict each rule from half the customers, then compare with what the
other half really did when chance gave them the action the rule would have picked.
Data: Kevin Hillstrom's MineThatData challenge (2008), 4 MB, http://www.minethatdata.com

    python benchmarks/email_experiment.py hillstrom.csv
"""

from __future__ import annotations

import csv
import math
import sys

import numpy as np

from hindsight.config import Metric, ReleasePolicy, Statistics
from hindsight.data import ArraySource, Batch, hash_ints
from hindsight.gate import evaluate

ARMS = ("No E-Mail", "Mens E-Mail", "Womens E-Mail")
SPLITS = 25


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def col(name: str) -> np.ndarray:
        return np.array([float(r[name]) for r in rows])

    mens, womens = col("mens"), col("womens")
    recency, history, newbie = col("recency"), np.log(col("history")), col("newbie")
    x = np.column_stack([mens, womens, recency, history, newbie])
    action = np.array([ARMS.index(r["segment"]) for r in rows])
    visit = col("visit")
    n = len(rows)
    # Rules written from the column descriptions, before looking at any outcome.
    rules = {
        "Nobody gets an email": np.zeros(n, int),
        "Men's email to everyone": np.ones(n, int),
        "Women's email to everyone": np.full(n, 2),
        "Match past purchases": np.where(womens > mens, 2, 1),
        "Only recent customers": np.where(recency <= 6, 1, 0),
        "Deliberately mismatched": np.where(womens > mens, 1, 2),
    }
    policy = ReleasePolicy(
        name="email",
        metrics=(Metric(name="visit", role="primary", min_improvement=0.0),),
        statistics=Statistics(candidate_budget=1),
    )
    print(f"{SPLITS} random halves; visits per customer; today = random assignment")
    print(
        f"{'rule':<28}{'today':>8}{'predicted':>11}{'actual':>8}{'gap in SE':>11}"
        f"{'within 90%':>12}  verdicts"
    )
    everything = []
    for name, choice in rules.items():
        out = []
        for seed in range(SPLITS):
            half = np.random.default_rng(seed).random(n) < 0.5
            i = np.flatnonzero(half)
            batch = Batch(
                x[i],
                action[i],
                np.full(len(i), 1 / 3),
                visit[i][:, None],
                np.eye(3)[choice[i]],
                hash_ints(i),
            )
            report = evaluate(ArraySource(batch), policy)
            m = report.estimates.metrics[0]
            held = visit[~half & (action == choice)]
            z = (m.candidate_mean - held.mean()) / math.hypot(
                m.dr.se, held.std() / math.sqrt(len(held))
            )
            out.append((m.logged_mean, m.candidate_mean, held.mean(), z, report.verdict.value))
        z = np.array([o[3] for o in out])
        everything.extend(z)
        verdicts = [o[4] for o in out]
        counts = ", ".join(f"{v} {verdicts.count(v)}" for v in dict.fromkeys(verdicts))
        today, predicted, actual = (np.mean([o[k] for o in out]) for k in range(3))
        print(
            f"{name:<28}{today:>8.4f}{predicted:>11.4f}{actual:>8.4f}{z.mean():>+11.2f}"
            f"{np.mean(np.abs(z) < 1.645):>12.0%}  {counts}"
        )
    print(
        f"\nAll: gap spread {np.std(everything):.2f} standard errors; "
        f"{np.mean(np.abs(everything) < 1.645):.0%} within the 90% range"
    )


if __name__ == "__main__":
    main()
