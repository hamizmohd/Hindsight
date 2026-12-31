"""Independent synthetic challenge. No production or customer data.

Run python benchmarks/independent_validation.py --json independent.json.
Each case has a distinct seed range. --smoke uses separate seeds and two trials.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
from saving import save
from scipy.stats import binomtest

from hindsight.config import parse_policy
from hindsight.data import ArraySource, Batch, hash_ints
from hindsight.gate import evaluate

POLICY = """
name = "Independent binary challenge"
[[metrics]]
name = "success"
role = "primary"
min_improvement = 0.0
"""
QUOTA = parse_policy(
    POLICY
    + """
segment_min_improvement = 0.0
[statistics]
candidate_budget = 1
[segments]
columns = ["tier"]
stratified = true
required = [
  {column="tier", value="reference", metrics=["success"]},
  {column="tier", value="target", metrics=["success"]}
]
"""
)
CLUSTER = parse_policy(
    POLICY
    + """
[statistics]
candidate_budget = 1
replicate = true
[columns]
cluster = "customer"
"""
)


@dataclass(frozen=True)
class Case:
    name: str
    baseline: float
    exploration: float
    effect: float
    quota: int = 0
    concentrated: bool = False


CASES = [
    Case("equal quotas", 0.50, 0.4, 0, 8000),
    Case("unequal quotas", 0.12, 0.1, 0, 1000),
    Case("local gain", 0.12, 0.1, 0.004, 8000),
    Case("local harm", 0.12, 0.1, -0.004, 8000),
    Case("clear gain", 0.50, 0.4, 0.09, 8000),
    Case("clear harm", 0.50, 0.4, -0.09, 8000),
    Case("masked harm", 0.12, 0.1, -0.09, 1000),
    Case("low support gain", 0.50, 0.02, 0.09, 1000),
    Case("low support harm", 0.50, 0.02, -0.09, 1000),
    Case("cluster boundary", 0.50, 0.4, 0),
    Case("cluster local gain", 0.12, 0.1, 0.004),
    Case("cluster local harm", 0.12, 0.1, -0.004),
    Case("cluster gain", 0.50, 0.4, 0.09),
    Case("cluster harm", 0.50, 0.4, -0.09),
    Case("concentrated boundary", 0.50, 0.4, 0, concentrated=True),
    Case("concentrated gain", 0.50, 0.4, 0.09, concentrated=True),
]


def sample(case: Case, seed: int) -> Batch:
    """The candidate always chooses action one. All variation precedes assignment."""
    rng = np.random.default_rng(seed)
    segments = None
    labels = ()
    if case.quota:
        n = 8000 + case.quota
        user = np.arange(n)
        target = rng.permutation(n) < case.quota
        segments = target.astype(np.int64)[:, None]
        labels = (("reference", "target"),)
        baseline = np.where(target, case.baseline, 0.3)
        effect = np.where(target, case.effect, 0.09)
        exploration = np.where(target, case.exploration, 0.4)
    else:
        n = 12000
        # 300 independent customers. The first three own half the decisions
        # under concentration. Size is independent of both random effects.
        user = rng.permutation(np.repeat(np.arange(300), 40))
        if case.concentrated:
            user = rng.permutation(np.r_[np.arange(n // 2) % 3, 3 + np.arange(n // 2) % 297])
        baseline = case.baseline + rng.choice([-0.04, 0.04], 300)[user]
        effect = case.effect + rng.choice([-0.04, 0.04], 300)[user]
        exploration = case.exploration
    x = rng.choice([-1.0, 1.0], n)
    probability = exploration * (1 + 0.2 * x)
    action = (rng.random(n) < probability).astype(np.int64)
    chance = baseline + 0.02 * x + action * effect
    if chance.min() < 0 or chance.max() > 1:
        raise ValueError("Clipping would invalidate the analytic target")
    return Batch(
        x[:, None],
        action,
        np.where(action, probability, 1 - probability),
        (rng.random(n) < chance).astype(float)[:, None],
        np.tile([0.0, 1.0], (n, 1)),
        hash_ints(user),
        segments,
        labels,
    )


def trial(job):
    case, seed = job
    data = sample(case, seed)
    report = evaluate(ArraySource(data, clustered=not case.quota), QUOTA if case.quota else CLUSTER)
    interval = report.estimates.metrics[0].dr
    vetoes = tuple(sorted({c.name for c in report.checks if not c.passed}))
    return report.verdict.value, interval.estimate, interval.low, interval.high, vetoes


def summarize(case, start, runs):
    # E[(1-p(X)) * effect] factorizes by randomization of X. The quota
    # decision requires BOTH groups to improve even when the sample gain is positive.
    target = (1 - case.exploration) * case.effect
    truth = (
        (8000 * 0.6 * 0.09 + case.quota * target) / (8000 + case.quota) if case.quota else target
    )
    counts = Counter(v for v, *_ in runs)
    row = dict(
        **asdict(case),
        seed=start,
        target_gain=target,
        sample_mix_gain=truth,
        mean_estimate=float(np.mean([r[1] for r in runs])),
        covered=sum(int(low <= truth <= high) for _, _, low, high, _ in runs),
        failed_checks=dict(Counter(name for *_, checks in runs for name in checks)),
    )
    for verdict in ("approve", "block", "insufficient_evidence"):
        count = counts[verdict]
        row[verdict] = count
        row[verdict + "_95"] = list(binomtest(count, len(runs)).proportion_ci(method="wilson"))
    row["false_approvals"] = counts["approve"] if target <= 0 else 0
    row["false_blocks"] = counts["block"] if target >= 0 else 0
    row["power"] = None if target == 0 else counts["approve" if target > 0 else "block"] / len(runs)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    trials = 2 if args.smoke else 128
    base = 121900000 if args.smoke else 121000000
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for index, case in enumerate(CASES):
            start = base + index * 10000
            runs = list(pool.map(trial, [(case, start + i) for i in range(trials)], chunksize=2))
            row = summarize(case, start, runs)
            results.append(row)
            print(case.name, row["approve"], row["block"], row["insufficient_evidence"], flush=True)
    save(
        args.json,
        "independent_validation.py",
        results,
        trials=trials,
        alpha=0.05,
        limit=0.0,
        reference_quota=8000,
        cluster_decisions=12000,
        customers=300,
        smoke=args.smoke,
        provenance="Synthetic independent challenge. No customer observations.",
    )


if __name__ == "__main__":
    main()
