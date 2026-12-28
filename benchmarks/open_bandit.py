"""Real-world check: predict one live policy from the logs of another, then compare with reality.

ZOZOTOWN ran two policies side by side for a week, uniform random and Bernoulli Thompson sampling
(BTS), on three campaigns. That lets us predict each policy using only the other's log and then
look up what really happened. Data: https://research.zozo.com/data.html

    python benchmarks/open_bandit.py cache --zip open_bandit_dataset.zip --cache data/obd
    python benchmarks/open_bandit.py run --cache data/obd --json benchmarks/results/open-bandit.json
"""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
from saving import save

from hindsight.config import Evidence, Metric, ReleasePolicy, Statistics
from hindsight.data import Batch, hash_ints
from hindsight.gate import evaluate

CAMPAIGNS = ("men", "women", "all")
BUDGET = 1  # candidates that one log may judge
MINUTE = 60_000_000  # microseconds


def cache_one(job: tuple[str, str, str, str]) -> str:
    archive, folder, policy, campaign = job
    out = Path(folder) / f"{policy}-{campaign}.npz"
    if out.exists():
        return f"{out.name} exists"
    types = {
        "timestamp": pa.string(),
        "item_id": pa.int16(),
        "position": pa.int8(),
        "click": pa.int8(),
        "propensity_score": pa.float64(),
    }
    convert = pacsv.ConvertOptions(column_types=types, include_columns=list(types))
    parts: dict[str, list[np.ndarray]] = {k: [] for k in types}
    name = f"open_bandit_dataset/{policy}/{campaign}/{campaign}.csv"
    with zipfile.ZipFile(archive) as z, z.open(name) as f:
        reader = pacsv.open_csv(
            pa.PythonFile(f, "r"), pacsv.ReadOptions(block_size=8 << 20), convert_options=convert
        )
        for b in reader:
            # fixed-width UTC prefix, to the second
            stamp = pc.strptime(
                pc.utf8_slice_codeunits(b["timestamp"], 0, 19), "%Y-%m-%d %H:%M:%S", "us"
            )
            parts["timestamp"].append(stamp.cast(pa.int64()).to_numpy(zero_copy_only=False))
            for k in list(types)[1:]:
                parts[k].append(b[k].to_numpy(zero_copy_only=False))
    data = {k: np.concatenate(v) for k, v in parts.items()}
    order = np.argsort(data["timestamp"], kind="stable")
    np.savez(out, **{k: v[order] for k, v in data.items()})
    return f"{out.name}: {len(order):,} rows, click rate {data['click'].mean():.5f}"


@dataclass(frozen=True)
class BanditSource:
    """One policy's log, with the other policy as the candidate.

    BTS changed all week and ran as several versions at once, so its probabilities are rebuilt as
    each item's share of displays, per position, in the PREVIOUS hour. Using the same hour would
    look ahead: BTS learned from clicks as they arrived, so later displays reveal earlier clicks.
    """

    log: dict[str, np.ndarray]
    table: np.ndarray  # hour x position x item
    first_hour: int
    clustered: bool = True

    @property
    def actions(self) -> tuple[str, ...]:
        return tuple(str(i) for i in range(self.table.shape[2]))

    def batches(self) -> Iterator[Batch]:
        for start in range(0, len(self.log["click"]), 16_384):
            d = {k: v[start : start + 16_384] for k, v in self.log.items()}
            position = d["position"].astype(np.int64) - 1
            hour = d["timestamp"] // (60 * MINUTE) - self.first_hour
            yield Batch(
                features=np.eye(3)[position][:, 1:],
                action=d["item_id"].astype(np.int64),
                propensity=d["propensity_score"],
                outcomes=d["click"].astype(float)[:, None],
                candidate=self.table[hour, position],
                # Slots on one page, and visits close in time, are correlated: group by minute.
                unit=hash_ints(d["timestamp"] // MINUTE),
            )


def minute_se(log: dict[str, np.ndarray]) -> float:
    """Standard error of a click rate, treating each minute as one unit."""
    m = log["timestamp"] // MINUTE
    m = m - m.min()
    n, y = np.bincount(m), np.bincount(m, log["click"])
    return float(np.sqrt(((y - n * y.sum() / n.sum()) ** 2).sum()) / n.sum())


def run_one(job: tuple[str, str, str]) -> dict:
    folder, logged, campaign = job
    target = "bts" if logged == "random" else "random"
    log, other = (dict(np.load(Path(folder) / f"{x}-{campaign}.npz")) for x in (logged, target))
    items = int(max(log["item_id"].max(), other["item_id"].max())) + 1
    hours = [x["timestamp"] // (60 * MINUTE) for x in (log, other)]
    first = int(min(h.min() for h in hours))
    span = int(max(h.max() for h in hours)) - first + 1
    if target == "random":
        table = np.full((span, 3, items), 1 / items)
    else:
        cell = ((hours[1] - first) * 3 + other["position"] - 1) * items + other["item_id"]
        shown = np.bincount(cell, minlength=span * 3 * items).reshape(span, 3, items) + 1e-9
        table = shown / shown.sum(axis=2, keepdims=True)
        table = np.concatenate([table[:1], table[:-1]])  # see BanditSource
        keep = hours[0] > first  # the first hour has no past to learn from
        log = {k: v[keep] for k, v in log.items()}
        other = {k: v[hours[1] > first] for k, v in other.items()}
    policy = ReleasePolicy(
        name=f"{campaign}: {target} judged from {logged}",
        metrics=(Metric(name="click", role="primary", min_improvement=0.0),),
        statistics=Statistics(candidate_budget=BUDGET),
        evidence=Evidence(),
    )
    report = evaluate(BanditSource(log, table, first), policy)
    m, d = report.estimates.metrics[0], report.estimates.diagnostics
    before, actual = float(log["click"].mean()), float(other["click"].mean())
    actual_se = math.hypot(minute_se(log), minute_se(other))
    return {
        "campaign": campaign,
        "log": logged,
        "candidate": target,
        "decisions": d.decisions,
        "logged_rate": before,
        "predicted": m.candidate_mean,
        "actual": actual,
        "predicted_lift": m.dr.estimate,
        "low": m.dr.low,
        "high": m.dr.high,
        "actual_lift": actual - before,
        "actual_lift_se": actual_se,
        "gap_z": (m.candidate_mean - actual) / math.hypot(m.dr.se, minute_se(other)),
        "effective_sample": d.effective_sample,
        "verdict": report.verdict.value,
        "failed_checks": [f"{c.name}: {c.detail}" for c in report.checks if not c.passed],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["cache", "run"])
    p.add_argument("--zip")
    p.add_argument("--cache", default="data/obd")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--json", type=Path, help="save the results here")
    a = p.parse_args()
    if a.command == "cache":
        Path(a.cache).mkdir(parents=True, exist_ok=True)
        jobs = [(a.zip, a.cache, pol, c) for c in CAMPAIGNS for pol in ("random", "bts")]
        with ProcessPoolExecutor(a.workers) as pool:
            for line in pool.map(cache_one, jobs):
                print(line, flush=True)
        return
    jobs = [(a.cache, pol, c) for c in CAMPAIGNS for pol in ("random", "bts")]
    results = []
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(run_one, jobs):
            print(json.dumps(r, indent=1), flush=True)
            results.append(r)
    save(a.json, "open_bandit.py", results, candidate_budget=BUDGET)


if __name__ == "__main__":
    main()
