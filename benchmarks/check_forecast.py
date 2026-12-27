"""Does `hindsight check` keep its word? It says which effect would pass in 80% of the logs.

python benchmarks/check_forecast.py --trials 1000
PYTHONPATH=<older source>/src python benchmarks/check_forecast.py --json before.json

Each log is checked first, as a user would do. Then a candidate is judged on it that gives half of
all decisions to an action picked at random, the reference of the forecast. The candidate is better
than the policy demands by exactly the effect the check promised, so about 80% should pass.
"""

from __future__ import annotations

import argparse
import math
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

from hindsight.config import Metric, ReleasePolicy, Statistics
from hindsight.data import ArraySource, Batch, hash_ints
from hindsight.engine import estimate
from hindsight.preflight import POWER, REFERENCE, check_log


@dataclass(frozen=True)
class Log:
    failures: float  # how often a decision fails, whatever was chosen
    logged: float  # how often the rarer of two actions was taken
    n: int = 20_000

    def judged(self, seed: int) -> tuple[float, float]:
        """The effect that the check promises for this log, and the least one that passes."""
        rng = np.random.default_rng(seed)
        n = self.n
        action = (rng.random(n) < self.logged).astype(np.int64)
        shares = np.array([1 - self.logged, self.logged])
        failed = (rng.random(n) < self.failures).astype(float)
        policy = ReleasePolicy(
            name="forecast",
            metrics=(
                Metric(name="failed", role="primary", direction="decrease", min_improvement=-1.0),
            ),
            statistics=Statistics(candidate_budget=1),
        )
        with TemporaryDirectory() as folder:
            file = Path(folder) / "logs.parquet"
            columns = {
                "decision_id": np.arange(n).astype(str),
                "action": np.array(["usual", "rare"])[action],
                "propensity": shares[action],
                "failed": failed,
            }
            pq.write_table(pa.table(columns), file)
            effects = check_log(file, policy)["metrics"][0]["detectable"]
        promised = next(d["effect"] for d in effects if d["share"] == REFERENCE)

        changed = rng.random(n) < REFERENCE
        candidate = np.where(changed[:, None], np.eye(2)[rng.integers(2, size=n)], shares)
        batch = Batch(
            np.zeros((n, 0)),
            action,
            shares[action],
            failed[:, None],
            candidate,
            hash_ints(np.arange(n)),
        )
        # Nothing changes for users. So a limit passes if it lies below the lower bound.
        return promised, -estimate(ArraySource(batch), policy).metrics[0].dr.low


LOGS = (Log(0.2, 0.3), Log(0.02, 0.3), Log(0.02, 0.05), Log(0.005, 0.1), Log(0.005, 0.05))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="save the results here")
    args = parser.parse_args()
    began, rows = time.perf_counter(), []
    print(f"{args.trials} logs per row. The check promises that {POWER:.0%} pass.")
    print(f"{'failures':>9}{'action logged':>15}{'promised effect':>17}{'passed':>9}")
    with ProcessPoolExecutor(args.workers) as pool:
        for log in LOGS:
            seeds = range(args.seed, args.seed + args.trials)
            found = np.array(list(pool.map(log.judged, seeds, chunksize=10)))
            passed = float((found[:, 1] < found[:, 0]).mean())
            chance = 1.96 * math.sqrt(passed * (1 - passed) / args.trials)
            effect = float(np.median(found[:, 0]))
            rows.append(
                {
                    "decisions": log.n,
                    "failures": log.failures,
                    "logged": log.logged,
                    "promised_effect": effect,
                    "passed": passed,
                    "chance": chance,
                }
            )
            print(
                f"{log.failures:>9.1%}{log.logged:>15.0%}{effect:>17.5f}{passed:>9.1%}"
                f" ± {100 * chance:.1f} points"
            )
    settings = {"trials": args.trials, "seed": args.seed, "candidate_budget": 1}
    save(args.json, "check_forecast.py", rows, **settings)
    print(f"{time.perf_counter() - began:.0f} s, {args.workers} processes")


if __name__ == "__main__":
    main()
