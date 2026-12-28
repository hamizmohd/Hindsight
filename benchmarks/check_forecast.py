"""Does `hindsight check` keep its word? It says which effect would pass in 80% of the logs.

python benchmarks/check_forecast.py --trials 1000
PYTHONPATH=<older source>/src python benchmarks/check_forecast.py --json before.json

Each log is checked first, as a user would do. Then candidates are judged on it that give a tenth,
half or all of the decisions to an action picked at random, the reference of the forecast. Each is
better than the policy demands by exactly the effect the check promised, so about 80% should pass.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from saving import save
from stress import Outcome, fortune, money, yes

from hindsight.config import Columns, Metric, ReleasePolicy, Statistics
from hindsight.data import ArraySource, Batch, hash_ints, hash_strings
from hindsight.engine import estimate
from hindsight.preflight import POWER, REFERENCE, check_log

SHARES = (0.1, REFERENCE, 1.0)


@dataclass(frozen=True)
class Log:
    result: Outcome  # the same whatever was chosen
    logged: float  # how often the rarer of two actions was taken
    per_user: int = 1
    alike: float = 0.0  # how far the decisions of one user share their luck
    n: int = 20_000

    def judged(self, seed: int, shares: tuple[float, ...] = SHARES) -> list[tuple[float, float]]:
        """For each share: the effect that the check promises, and the least one that passes."""
        rng = np.random.default_rng(seed)
        n = self.n
        user = np.arange(n) // self.per_user
        action = (rng.random(n) < self.logged).astype(np.int64)
        chances = np.array([1 - self.logged, self.logged])
        result = self.result.draw(rng, fortune(rng, user, self.alike))
        policy = ReleasePolicy(
            name="forecast",
            columns=Columns(cluster="user" if self.per_user > 1 else None),
            metrics=(Metric(name="m", role="primary", direction="decrease", min_improvement=-1e6),),
            statistics=Statistics(candidate_budget=1),
        )
        names = pa.array(user.astype(str))
        units = hash_strings(names) if self.per_user > 1 else hash_ints(user)
        with TemporaryDirectory() as folder:
            file = Path(folder) / "logs.parquet"
            columns = {
                "decision_id": np.arange(n).astype(str),
                "user": names,
                "action": np.array(["usual", "rare"])[action],
                "propensity": chances[action],
                "m": result,
            }
            pq.write_table(pa.table(columns), file, compression="none", use_dictionary=False)
            effects = check_log(file, policy)["metrics"][0]["detectable"]
        promised = {d["share"]: d["effect"] for d in effects}

        found = []
        for share in shares:
            changed = rng.random(n) < share
            candidate = np.where(changed[:, None], np.eye(2)[rng.integers(2, size=n)], chances)
            batch = Batch(
                np.zeros((n, 0)),
                action,
                chances[action],
                result[:, None],
                candidate,
                units,
            )
            source = ArraySource(batch, clustered=self.per_user > 1)
            # Nothing changes for users. So a limit passes if it lies below the lower bound.
            found.append((promised[share], -estimate(source, policy).metrics[0].dr.low))
        return found


LOGS = {
    "failures, 20%, action logged at 30%": Log(yes(0.2), 0.3),
    "failures, 2%, action logged at 30%": Log(yes(0.02), 0.3),
    "failures, 2%, action logged at 5%": Log(yes(0.02), 0.05),
    "failures, 0.5%, action logged at 10%": Log(yes(0.005), 0.1),
    "failures, 0.5%, action logged at 5%": Log(yes(0.005), 0.05),
    "cost, 30% of decisions, mild": Log(money(0.3, 1.0), 0.1),
    "cost, 5% of decisions, a few huge": Log(money(0.05, 1.5), 0.1),
    "failures, 20%, 20 decisions per user": Log(yes(0.2), 0.3, per_user=20, alike=0.9),
    "failures, 1%, 20 decisions per user": Log(yes(0.01), 0.1, per_user=20, alike=0.9),
    "cost, mild, 20 decisions per user": Log(money(0.3, 1.0), 0.1, per_user=20, alike=0.9),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="save the results here")
    args = parser.parse_args()
    began, rows = time.perf_counter(), []
    print(f"{args.trials} logs per row. The check promises that {POWER:.0%} pass, if a candidate")
    print(f"{'changes this share of the decisions':<40}" + "".join(f"{s:>8.0%}" for s in SHARES))
    with ProcessPoolExecutor(args.workers) as pool:
        for name, log in LOGS.items():
            seeds = range(args.seed, args.seed + args.trials)
            found = np.array(list(pool.map(log.judged, seeds, chunksize=5)))  # logs x shares x 2
            passed = (found[:, :, 1] < found[:, :, 0]).mean(axis=0)
            chance = 1.96 * np.sqrt(passed * (1 - passed) / args.trials)
            rows.append(
                {
                    "log": name,
                    "shares": SHARES,
                    "promised_effect": np.median(found[:, :, 0], axis=0).tolist(),
                    "passed": passed.tolist(),
                    "chance": chance.tolist(),  # 95% range, in both directions
                }
            )
            print(f"{name:<40}" + "".join(f"{p:>8.1%}" for p in passed), flush=True)
    settings = {"trials": args.trials, "seed": args.seed, "candidate_budget": 1}
    save(args.json, "check_forecast.py", rows, **settings)
    print(f"{time.perf_counter() - began:.0f} s, {args.workers} processes")


if __name__ == "__main__":
    main()
