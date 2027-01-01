"""Fresh randomized null effects with the same harms allowed as six_problems.

Run python benchmarks/sparse_recovery.py --json recovery.json. Independent
units increase by a fixed multiplier, keeping each arm's logging probability,
the vulnerable group's population share and the policy limits unchanged.
"""

import argparse
import os
from collections import Counter
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from saving import save

from hindsight.config import Columns, Metric, ReleasePolicy, Statistics
from hindsight.data import ArraySource, Batch, hash_ints
from hindsight.gate import evaluate


def trial(case, units, seed, limit):
    rng = np.random.default_rng(seed)
    sticky = case == "customers"
    rare = np.arange(units) < units // (80 if sticky else 100)
    chance = np.where(rare, 0.02 if case == "renewal" else 0.002, 0.5)
    if sticky:
        chance.fill(0.25)
    action = rng.binomial(1, chance)
    # Null treatment effect. Renewals are common only in the rare context.
    mean = np.where(rare, 0.98, 0.003) if case == "renewal" else np.full(units, 0.002)
    ids = np.arange(units).repeat(100 if sticky else 1)
    data = Batch(
        rare[ids, None].astype(float),
        action[ids],
        np.where(action, chance, 1 - chance)[ids],
        rng.binomial(1, mean[ids])[:, None].astype(float),
        np.tile([0.0, 1.0], (len(ids), 1)),
        hash_ints(ids),
    )
    metric = Metric(
        name="y",
        role="primary",
        direction="increase" if case == "renewal" else "decrease",
        min_improvement=limit,
    )
    policy = ReleasePolicy(
        name="Fresh evidence",
        metrics=(metric,),
        statistics=Statistics(candidate_budget=1),
        columns=Columns(cluster="user" if sticky else None),
    )
    return evaluate(ArraySource(data, clustered=sticky), policy).verdict.value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    rows = {}
    cases = [
        ("renewal", 400_000, -0.001274),
        ("rare action", 1_000_000, -0.00297404),
        ("customers", 4000, -0.00466875),
        ("rare action follow-up", 2_000_000, -0.00297404),
    ]
    for i, (name, units, limit) in enumerate(cases):
        start = 171_000_000 + i * 1000
        counts = Counter(trial(name, units, start + j, limit) for j in range(16))
        rows[name] = dict(units=units, seed=start, limit=limit, counts=counts)
        print(name, counts, flush=True)
    save(
        args.json,
        "sparse_recovery.py",
        rows,
        trials=16,
        alpha=0.05,
        provenance="Synthetic power controls",
    )
