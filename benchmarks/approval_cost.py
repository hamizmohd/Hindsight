"""What do more careful bounds cost? How often two versions of the code approve a sound model.

    PYTHONPATH=<older source>/src python benchmarks/approval_cost.py --json before.json
    python benchmarks/approval_cost.py --before before.json --json after.json

Every candidate here deserves approval, but the gate has to prove that from the log. `room` is how
far the true result is above the limit of the policy: with more room the proof is easier. The first
run finds the room at which that version approves 50%, 80%, 95% and 99% of the logs. The second run
tells how often its own version approves with the same room, on the same logs.
For `compare`, room is how much better one candidate has to be before it is named the winner.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from saving import save
from stress import CASES, UP, Corner, Customers, Lists, Pair, Shop, Single, money, yes

from hindsight.data import ArraySource
from hindsight.gate import evaluate

SHARES = (0.5, 0.8, 0.95, 0.99)
WORLDS: dict[str, Single | Corner | Customers | Pair | Lists | Shop] = {
    "conversions, 20%": Single(10_000, 0.3, yes(0.2), yes(0.2), UP),
    "conversions, 20%, 10 decisions per user": Single(
        10_000, 0.3, yes(0.2), yes(0.2), UP, per_user=10, alike=0.5
    ),
    "failures, 1%": Single(20_000, 0.1, yes(0.01), yes(0.01)),
    "failures, 0.3%": Single(20_000, 0.1, yes(0.003), yes(0.003)),
    "failures, 1%, only 10% of decisions change": Single(
        40_000, 0.05, yes(0.01), yes(0.01), moved=0.1
    ),
    "failures, 1%, 20 decisions per user": Single(
        40_000, 0.1, yes(0.01), yes(0.01), per_user=20, alike=0.9
    ),
    "cost, 30% of decisions, mild": Single(10_000, 0.1, money(0.3, 1.0), money(0.3, 1.0)),
    "cost, 5% of decisions, a few huge": Single(20_000, 0.1, money(0.05, 1.5), money(0.05, 1.5)),
    **{
        name: world
        for name, world in CASES.items()
        if isinstance(world, Shop) and not world.groups and world.larger == 1 and "rare" not in name
    },
    "ranked lists, failures, 1%": Lists(20_000, 0.1, yes(0.01), yes(0.01), changed=1),
    "compare, conversions, 20%": Pair(10_000, (0.06, 0.5), yes(0.2), UP),
    "compare, failures, 1%": Pair(20_000, (0.06, 0.5), yes(0.01)),
    **{
        name: world
        for name, world in CASES.items()
        if isinstance(world, Customers) or (isinstance(world, Corner) and not world.named)
    },
}


def room_needed(job: tuple[str, int, int]) -> float:
    """The least room with which this log leads to an approval; infinite if a check refuses it."""
    name, budget, seed = job
    world = WORLDS[name]
    if isinstance(world, Pair):  # comparing has no budget of its own
        result, sound = world.compared(seed)
        return -result.pairs[0].difference.low if sound else np.inf
    if isinstance(world, Lists):
        listed, _ = world.report(seed)
        sound = all(c["passed"] for c in listed["checks"])
        return -listed["metrics"][0]["dr"]["low"] if sound else np.inf
    if isinstance(world, Shop | Corner | Customers):
        clustered = isinstance(world, Customers) or (isinstance(world, Shop) and world.active)
        batch, policy = world.data(seed)
        chosen = policy.statistics.model_copy(update={"candidate_budget": budget})
        policy = policy.model_copy(update={"statistics": chosen})
    else:
        clustered = world.per_user > 1
        batch, policy = replace(world, budget=budget).data(seed)
    report = evaluate(ArraySource(batch, clustered=clustered), policy)
    sound = all(c.passed for c in report.checks)
    return world.truth - report.estimates.metrics[0].dr.low if sound else np.inf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget", type=int, default=1, help="candidates one log may judge")
    parser.add_argument("--seed", type=int, default=3_000_000)
    parser.add_argument("--only", default="", help="logs whose name contains this; '|' for or")
    parser.add_argument("--before", type=Path, help="results of the other version")
    parser.add_argument("--json", type=Path, help="save the results here")
    args = parser.parse_args()
    began, rows = time.perf_counter(), []
    settings = {"trials": args.trials, "seed": args.seed, "candidate_budget": args.budget}
    old = json.loads(args.before.read_text(encoding="utf-8")) if args.before else None
    if old and any(old[k] != v for k, v in settings.items()):
        raise SystemExit("The other version was measured with other settings.")
    print(f"{args.trials} logs per row, budget {args.budget}. Approved, where the first run has")
    print(f"{'':<44}" + "".join(f"{s:>8.0%}" for s in SHARES) + "   more room for 80%")
    rooms = {row["model"]: row["room"] for row in old["results"]} if old else {}
    names = [n for n in WORLDS if any(part in n for part in args.only.split("|"))]
    if missing := [n for n in names if old and n not in rooms]:
        names = [n for n in names if n in rooms]
        print("Left out, because the first run does not have them: " + ", ".join(missing))
    with ProcessPoolExecutor(args.workers) as pool:
        for name in names:
            if args.budget > 1 and isinstance(WORLDS[name], Pair | Lists):
                continue
            jobs = [(name, args.budget, args.seed + t) for t in range(args.trials)]
            needed = np.array(list(pool.map(room_needed, jobs, chunksize=5)))
            own = np.quantile(needed, SHARES, method="inverted_cdf")
            room = np.array(rooms[name]) if old else own
            approved = [float((needed <= r).mean()) for r in room]
            more = float(own[1] / room[1] - 1)
            rows.append(
                {"model": name, "room": own.tolist(), "approved": approved, "more_room": more}
            )
            print(f"{name:<44}" + "".join(f"{a:>8.1%}" for a in approved) + f"{more:>+12.0%}")
    save(args.json, "approval_cost.py", rows, **settings)
    print(f"{time.perf_counter() - began:.0f} s, {args.workers} processes")


if __name__ == "__main__":
    main()
