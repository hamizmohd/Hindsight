"""Independent, fixed-size randomized confirmation for the sparse shift experiment."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
from saving import save
from statistical_validation import CASES_TO_RUN, one
from stress import Single, metric, policy_for

from hindsight.data import ArraySource, Batch, hash_ints
from hindsight.gate import evaluate

SAVING = CASES_TO_RUN["small shift saving"][0]
HARM = CASES_TO_RUN["small shift harm"][0]
WORLDS = {
    "saving": SAVING,
    "harm": HARM,
    "equal": replace(SAVING, then=SAVING.today),
    "wide equal": replace(HARM, today=HARM.then),
}


def randomized(world: Single, seed: int, rows: int) -> Batch:
    """Mix the two policies 50/50, logging the marginal action probability."""
    rng = np.random.default_rng(seed)
    moved = rng.random(rows) < world.moved
    candidate = np.where(moved, 1.0, world.logged)
    prob = (candidate + world.logged) / 2
    action = (rng.random(rows) < prob).astype(np.int64)
    luck = rng.random(rows)
    cost = np.where(moved & (action == 1), world.then.draw(rng, luck), world.today.draw(rng, luck))
    return Batch(
        np.column_stack((rng.normal(size=rows), moved)),
        action,
        np.where(action, prob, 1 - prob),
        cost[:, None],
        np.column_stack((1 - candidate, candidate)),
        hash_ints(np.arange(rows)),
    )


def run(job, *, replicate=False):
    name, original, fresh, rows = job
    world = WORLDS[name]
    # A zero improvement floor stays zero. The gain vs the mixture is half the
    # gain vs the incumbent, so double both endpoints to compare with truth.
    policy = policy_for(metric("decrease", 0.0))
    if replicate:
        stats = policy.statistics.model_copy(update={"replicate": True})
        policy = policy.model_copy(update={"statistics": stats})
    data = randomized(world, fresh, rows)
    report = evaluate(ArraySource(data), policy)
    interval = report.estimates.metrics[0].dr
    selected = False
    if name == "saving":
        selected = one(("small shift saving", original))["checkpoint_withheld"]
    return (
        report.verdict.value,
        bool(selected),
        bool(2 * interval.low <= world.truth <= 2 * interval.high),
        2 * interval.estimate,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=256)
    parser.add_argument("--original", type=int, default=94000000)
    parser.add_argument("--fresh", type=int, default=101000000)
    parser.add_argument("--rows", type=int, default=100000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--replicate", action="store_true")
    parser.add_argument("--case", action="append", choices=WORLDS)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if min(args.trials, args.rows, args.workers) < 1 or min(args.original, args.fresh) < 0:
        parser.error("Need positive counts and nonnegative seeds")
    if abs(args.original - args.fresh) < args.trials:
        parser.error("Confirmation seeds must be independent of the original logs")
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for name, world in WORLDS.items():
            if args.case and name not in args.case:
                continue
            jobs = [
                (name, args.original + i, args.fresh + i, args.rows) for i in range(args.trials)
            ]
            runs = list(pool.map(partial(run, replicate=args.replicate), jobs, chunksize=4))
            verdicts, selected, coverage, estimates = zip(*runs, strict=True)
            row = dict(
                case=name,
                truth=world.truth,
                mean=float(np.mean(estimates)),
                covered=sum(coverage),
                approve=verdicts.count("approve"),
                block=verdicts.count("block"),
                refuse=verdicts.count("insufficient_evidence"),
            )
            if name == "saving":
                row["previously_withheld"] = sum(selected)
                row["confirmed"] = sum(v == "approve" and s for v, s, _, _ in runs)
            print(row, flush=True)
            results.append(row)
    save(
        args.json,
        "confirmation.py",
        results,
        trials=args.trials,
        original=args.original,
        fresh=args.fresh,
        rows=args.rows,
        alpha=0.05,
        candidate_share=0.5,
        replicate=args.replicate,
        provenance="Synthetic randomized confirmation. No production traffic.",
    )


if __name__ == "__main__":
    main()
