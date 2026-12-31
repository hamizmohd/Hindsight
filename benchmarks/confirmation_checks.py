"""Paired synthetic checks of replicated cluster decisions and fresh quota samples."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from required_groups import POLICY
from saving import save
from scipy.stats import binomtest
from statistical_validation import CASES_TO_RUN

from hindsight.config import parse_policy
from hindsight.data import ArraySource
from hindsight.gate import evaluate
from hindsight.simulate import World, simulate

# Keep the original overall limits. Require both limits in every stratum.
QUOTAS = (
    POLICY.replace("segment_min_improvement = -0.02", "segment_min_improvement = 0.0").replace(
        'direction = "decrease"', 'direction = "decrease"\nsegment_min_improvement = -0.02'
    )
    + """
stratified = true
required = [
  {column="tier", value="small", metrics=["converted", "complained"]},
  {column="tier", value="large", metrics=["converted", "complained"]}
]
"""
)


def quota(seed, harmful, per_group=20000):
    # The tier is independent of features and potential outcomes in the original
    # study. Draw fresh rows directly from each conditional population.
    batch = simulate(2 * per_group, seed, candidate_sharpness=2.5).data
    small = np.arange(2 * per_group) % 2 == 1
    if harmful:
        batch.candidate[small] = World.create().policy(batch.features[small], -1.0, 0.05)
    return replace(
        batch, segments=small[:, None].astype(np.int64), segment_values=(("large", "small"),)
    )


def trial(job):
    case, seed, per_group = job
    if case.startswith("quota"):
        source = ArraySource(quota(seed, case == "quota harm", per_group))
        policy = parse_policy(QUOTAS)
    else:
        batch, policy = CASES_TO_RUN["balanced"][0].data(seed)
        if case in ("benefit", "loss"):
            # Keep the limit at zero. On action 1 replace 12% of binary
            # outcomes by a success or failure using independent random draws.
            # The population gain vs the logger is +/- 0.7 * 0.12 * 0.5.
            draw = np.random.default_rng([seed, 1]).random(len(batch.action))
            batch.outcomes[(batch.action == 1) & (draw < 0.12), 0] = float(case == "benefit")
        source = ArraySource(batch, clustered=True)
        stats = policy.statistics.model_copy(update={"replicate": True})
        policy = policy.model_copy(update={"statistics": stats})
    report = evaluate(source, policy)
    veto = any(c.name == "Clustered IPS confirmation" and not c.passed for c in report.checks)
    return report.verdict.value, veto


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--larger-study", action="store_true")
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    results = []
    per_group = 40000 if args.larger_study else 20000
    studies = [
        ("replay", 108000000, 256),
        ("quota benefit", 112000000, 128),
        ("quota harm", 112000000, 128),
        ("boundary", 111000000, 512),
        ("benefit", 113000000, 256),
        ("loss", 113000000, 256),
    ]
    if args.larger_study:
        studies = [("quota benefit", 114000000, 128), ("quota harm", 114000000, 128)]
    with ProcessPoolExecutor(args.workers) as pool:
        for case, seed, n in studies:
            decisions, veto = zip(
                *pool.map(trial, [(case, seed + i, per_group) for i in range(n)], chunksize=4),
                strict=True,
            )
            counts = Counter(decisions)
            row = dict(case=case, seed=seed, trials=n, ips_veto=sum(veto))
            for verdict in ("approve", "block", "insufficient_evidence"):
                row[verdict] = counts[verdict]
                row[verdict + "_95"] = list(
                    binomtest(counts[verdict], n).proportion_ci(method="wilson")
                )
            results.append(row)
            print(case, counts, sum(veto), flush=True)
    save(
        args.json,
        "confirmation_checks.py",
        results,
        per_group=per_group,
        clustered_rows=20000,
        customers=300,
        alpha=0.05,
        clustered_limit=0,
        clustered_truth={"boundary": 0, "benefit": 0.042, "loss": -0.042},
    )


if __name__ == "__main__":
    main()
