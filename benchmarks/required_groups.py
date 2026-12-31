"""Paired opt-in group protection experiment, using synthetic independent decisions."""

from collections import Counter
from dataclasses import replace

import numpy as np
from saving import save

from hindsight.config import parse_policy
from hindsight.data import ArraySource
from hindsight.gate import evaluate
from hindsight.simulate import simulate, true_uplift

POLICY = """
name = "Required group study"
[[metrics]]
name = "converted"
role = "primary"
min_improvement = 0.0
segment_min_improvement = -0.02
[[metrics]]
name = "complained"
role = "guardrail"
direction = "decrease"
min_improvement = -0.02
[statistics]
candidate_budget = 1
[segments]
columns = ["tier"]
"""
RULE = 'required = [{column="tier", value="small", metrics=["converted"]}]'


def compare(n, seed, share, harmful):
    base = simulate(n, seed, candidate_sharpness=2.5).data
    selected = np.random.default_rng(seed + 100000).random(n) < share
    candidate = base.candidate
    if harmful:
        bad = simulate(n, seed, candidate_sharpness=-1.0).data.candidate
        candidate = np.where(selected[:, None], bad, candidate)
    data = replace(
        base,
        candidate=candidate,
        segments=selected[:, None].astype(np.int64),
        segment_values=(("large", "small"),),
    )
    reports = [evaluate(ArraySource(data), parse_policy(POLICY + r)) for r in ("", RULE)]
    if reports[0].estimates.metrics != reports[1].estimates.metrics:
        raise RuntimeError("Opting in changed overall estimates")
    return tuple(r.verdict.value for r in reports)


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--trials", type=int, default=64)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials must be positive")
    rows = []
    for share in (0.001, 0.005, 0.12):
        for harmful in (False, True):
            outcomes = Counter(
                compare(20000, 81000000 + i, share, harmful) for i in range(args.trials)
            )
            row = {
                "share": share,
                "small_group_effect": float(
                    true_uplift(candidate_sharpness=-1 if harmful else 2.5)[0]
                ),
                "default_to_required": {" -> ".join(k): v for k, v in outcomes.items()},
            }
            print(row, flush=True)
            rows.append(row)
    save(args.json, "required_groups.py", rows, trials=args.trials, seed=81000000, decisions=20000)


if __name__ == "__main__":
    main()
