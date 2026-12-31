"""Compare paired verdicts on identical synthetic logs with and without replication."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from confirmation import WORLDS as RANDOMIZED
from confirmation import randomized
from saving import save
from scipy.stats import binomtest
from statistical_validation import CASES_TO_RUN
from stress import Customers, metric, policy_for

from hindsight.data import ArraySource
from hindsight.gate import evaluate

WORLDS = {("randomized harm" if key == "harm" else key): value for key, value in RANDOMIZED.items()}


def trial(job):
    name, seed, rows, multiplier = job
    if name in WORLDS:
        batch = randomized(WORLDS[name], seed, rows)
        policy = policy_for(metric("decrease", 0.0))
        truth = WORLDS[name].truth / 2
        clustered = False
    else:
        world, limit = CASES_TO_RUN[name]
        if multiplier != 1:
            world = replace(world, n=world.n * multiplier)
        batch, policy = world.data(seed)
        clustered = isinstance(world, Customers)
        truth = world.truth
        if limit is not None:
            target = policy.metrics[0].model_copy(update={"min_improvement": limit})
            policy = policy.model_copy(update={"metrics": (target,)})
    source = ArraySource(batch, clustered)
    before = evaluate(source, policy)
    stats = policy.statistics.model_copy(update={"replicate": True})
    after = evaluate(source, policy.model_copy(update={"statistics": stats}))
    interval = before.estimates.metrics[0].dr
    if after.estimates.metrics[0].dr != interval:
        raise ValueError("Replication changed the full interval")
    if after.verdict not in (before.verdict, "insufficient_evidence"):
        raise ValueError("Replication introduced a new decision")
    return before.verdict.value, after.verdict.value, interval.low <= truth <= interval.high


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=512)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--rows", type=int, default=100000, help="Randomized worlds only")
    parser.add_argument(
        "--multiplier", type=int, default=1, help="Fixed-size single-action power controls only"
    )
    parser.add_argument("--case", action="append", choices=[*CASES_TO_RUN, *WORLDS])
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if min(args.trials, args.workers, args.rows) < 1 or args.seed < 0:
        parser.error("Use positive counts and nonnegative seeds")
    if args.multiplier != 1 and (
        args.multiplier < 1
        or not args.case
        or not set(args.case) <= {"benefit", "harm", "rare saving", "common saving"}
    ):
        parser.error("Use a positive multiplier with the fixed-size power controls only")
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for name in args.case or [*CASES_TO_RUN, *WORLDS]:
            jobs = [(name, args.seed + i, args.rows, args.multiplier) for i in range(args.trials)]
            runs = list(pool.map(trial, jobs, chunksize=4))
            old, new, covered = zip(*runs, strict=True)
            row = dict(case=name, covered=int(sum(covered)))
            for verdict in ("approve", "block", "insufficient_evidence"):
                row["before_" + verdict] = old.count(verdict)
                count = new.count(verdict)
                row[verdict] = count
                row[verdict + "_95"] = list(
                    binomtest(count, args.trials).proportion_ci(method="wilson")
                )
            results.append(row)
            print(
                name,
                old.count("approve"),
                old.count("block"),
                new.count("approve"),
                new.count("block"),
                flush=True,
            )
            save(
                args.json,
                "replication.py",
                results,
                seed=args.seed,
                trials=args.trials,
                randomized_rows=args.rows,
                multiplier=args.multiplier,
            )


if __name__ == "__main__":
    main()
