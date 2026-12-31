"""Paired independent quota confirmation study on a fresh seed range."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from independent_validation import CASES, QUOTA, sample
from saving import save
from scipy.stats import binomtest

from hindsight.data import ArraySource
from hindsight.gate import evaluate


def experiment(index, trials):
    case = CASES[index]
    start = 122000000 + index * 10000
    stats = QUOTA.statistics.model_copy(update={"replicate": True})
    replicated = QUOTA.model_copy(update={"statistics": stats})
    pairs = Counter()
    for seed in range(start, start + trials):
        source = ArraySource(sample(case, seed))
        before = evaluate(source, QUOTA).verdict.value
        after = evaluate(source, replicated).verdict.value
        if after not in (before, "insufficient_evidence"):
            raise RuntimeError("Replication changed the direction of a decision")
        pairs[before, after] += 1
    rates = {}
    for side, mode in enumerate(("ordinary", "replicated")):
        rates[mode] = {}
        for verdict in ("approve", "block", "insufficient_evidence"):
            count = sum(n for pair, n in pairs.items() if pair[side] == verdict)
            rates[mode][verdict] = count
            rates[mode][verdict + "_95"] = list(
                binomtest(count, trials).proportion_ci(method="wilson")
            )
    return dict(case=case.name, seed=start, trials=trials, **rates)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for index, trials in [(0, 512), (1, 512), (4, 128), (5, 128)]:
        row = experiment(index, trials)
        print(row["case"], row["ordinary"]["approve"], row["replicated"]["approve"], flush=True)
        results.append(row)
    save(args.json, "quota_confirmation.py", results, alpha=0.05, limit=0.0)
