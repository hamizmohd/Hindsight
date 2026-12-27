"""Does `improve` keep its promises? Repeated runs in worlds where the truth is known.

python benchmarks/improve_calibration.py --trials 48  # default 16 takes about a minute
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from saving import save

from hindsight.config import Columns, Metric, ReleasePolicy, Statistics
from hindsight.data import FileSource
from hindsight.gate import evaluate
from hindsight.improve import improve, load_scorer
from hindsight.simulate import ACTIONS, FEATURES, World

N = 12_000
TRUTH_N = 40_000
NAMES = [f"x{i}" for i in range(FEATURES)]
LIMIT = -0.02  # most extra complaints per decision the guardrail tolerates
POLICY = ReleasePolicy(
    name="improve-calibration",
    columns=Columns(features=tuple(NAMES)),
    metrics=(
        Metric(name="y", role="primary", min_improvement=0.0),
        Metric(name="c", role="guardrail", direction="decrease", min_improvement=LIMIT),
    ),
    statistics=Statistics(alpha=0.05, candidate_budget=1),
)
# live sharpness, live exploration, shape of the truth, extra arguments to improve()
SCENARIOS: dict[str, tuple[float, float, str, dict]] = {
    "learnable": (0.6, 0.3, "linear", {}),
    "learnable, truth not linear": (0.6, 0.3, "curved", {}),
    "live already optimal": (30.0, 0.1, "linear", {}),
    "optimal, tiny data, no screen": (30.0, 0.1, "linear", {"screen_z": None, "learn_share": 0.1}),
    "nothing to gain, no screen": (0.6, 0.3, "flat", {"screen_z": None}),
}


def truth(world: World, shape: str, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Conversion and complaint probability of every action."""
    if shape == "flat":
        return np.full((len(x), ACTIONS), 0.2), np.full((len(x), ACTIONS), 0.05)
    seen = (x**2 - 1) / np.sqrt(2) if shape == "curved" else x
    return world.conversion(seen), world.complaint(x)


def live_policy(world: World, shape: str, x: np.ndarray, sharp: float, explore: float):
    seen = (x**2 - 1) / np.sqrt(2) if shape == "curved" and sharp > 10 else x
    return world.policy(seen, sharp, explore)


def write_log(folder: Path, seed: int, world: World, name: str) -> None:
    sharp, explore, shape, _ = SCENARIOS[name]
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(N, FEATURES))
    live = live_policy(world, shape, x, sharp, explore)
    action = np.minimum((live.cumsum(axis=1) < rng.random((N, 1))).sum(axis=1), ACTIONS - 1)
    rows = np.arange(N)
    conversion, complaint = truth(world, shape, x)
    ids = pa.array([f"d{i}" for i in range(N)])
    log = {
        "decision_id": ids,
        "action": pa.array(action.astype(str)),
        "propensity": live[rows, action],
        "y": (rng.random(N) < conversion[rows, action]).astype(float),
        "c": (rng.random(N) < complaint[rows, action]).astype(float),
        **{n: x[:, i] for i, n in enumerate(NAMES)},
    }
    pq.write_table(pa.table(log), folder / "log.parquet")
    probs = {f"p_{a}": live[:, a] for a in range(ACTIONS)}
    pq.write_table(pa.table({"decision_id": ids, **probs}), folder / "live.parquet")


def true_gain(artefact: Path, world: World, name: str) -> tuple[float, float]:
    """Exact-in-expectation improvement of the saved policy over live, on fresh contexts."""
    sharp, explore, shape, _ = SCENARIOS[name]
    x = np.random.default_rng(999).normal(size=(TRUTH_N, FEATURES))
    live = live_policy(world, shape, x, sharp, explore)
    saved = json.loads(artefact.read_text())
    z = np.hstack([np.ones((TRUTH_N, 1)), (x - saved["shift"]) / saved["scale"]])
    order = [int(a) for a in saved["actions"]]
    logits = z @ np.asarray(saved["weights"]).T
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    new = np.empty_like(live)
    new[:, order] = e / e.sum(axis=1, keepdims=True)
    new = (1 - saved["mix"]) * live + saved["mix"] * new
    conversion, complaint = truth(world, shape, x)
    change = new - live
    return (
        float((change * conversion).sum(axis=1).mean()),
        float(-(change * complaint).sum(axis=1).mean()),
    )


@cache
def possible_gain(name: str) -> float:
    world = World.create()
    sharp, explore, shape, _ = SCENARIOS[name]
    x = np.random.default_rng(999).normal(size=(TRUTH_N, FEATURES))
    conversion, _ = truth(world, shape, x)
    live = live_policy(world, shape, x, sharp, explore)
    return float((conversion.max(axis=1) - (live * conversion).sum(axis=1)).mean())


def trial(job: tuple[str, int]) -> tuple[str, bool, bool, float, bool, float]:
    """name, suggested, approved, true gain, truly worse, share of possible gain."""
    name, seed = job
    world = World.create()
    with tempfile.TemporaryDirectory(prefix="hs-improve-bench-") as tmp:
        folder = Path(tmp)
        write_log(folder, seed, world, name)
        result = improve(
            folder / "log.parquet",
            folder / "live.parquet",
            POLICY,
            folder / "out",
            seed=seed,
            **SCENARIOS[name][3],
        )
        if result["status"] != "suggested":
            return name, False, False, 0.0, False, 0.0
        gain, complaints = true_gain(Path(result["files"]["policy"]), world, name)
        best = possible_gain(name)
        # "Truly worse": fewer conversions, or more complaints than the policy tolerates.
        worse = gain < -1e-9 or complaints < LIMIT
        approved = result["report"]["verdict"] == "approve"
        return name, True, approved, gain, worse, gain / best if best > 1e-9 else 0.0


def rare_trial(seed: int) -> tuple[bool, bool, bool]:
    """Suggested, then approved and blocked with the suggestion exactly at its limit.

    One action converts better and fails more, both rarely, and is rarely taken today. `improve`
    learns from its half of the log. Then the held-out half is judged with the limit set to the
    failures that this very suggestion adds, so an approval is wrong, and so is a block.
    """
    n, share, fails = 2 * N, 0.06, np.array([0.003, 0.02])
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    converts = 0.1 + 0.1 / (1 + np.exp(-x[:, 0])) * np.array([[0.0], [1.0]])
    action = (rng.random(n) < share).astype(int)
    ids, live = pa.array([f"d{i}" for i in range(n)]), np.array([1 - share, share])
    log = {
        "decision_id": ids,
        "action": pa.array(action.astype(str)),
        "propensity": live[action],
        "y": (rng.random(n) < converts[action, np.arange(n)]).astype(float),
        "c": (rng.random(n) < fails[action]).astype(float),
        "x0": x[:, 0],
        "x1": x[:, 1],
    }

    def rules(limit: float) -> ReleasePolicy:
        failed = Metric(name="c", role="guardrail", direction="decrease", min_improvement=limit)
        return ReleasePolicy(
            name="improve-rare",
            columns=Columns(features=("x0", "x1")),
            metrics=(Metric(name="y", role="primary", min_improvement=-1.0), failed),
            statistics=Statistics(alpha=0.05, candidate_budget=1),
        )

    with tempfile.TemporaryDirectory(prefix="hs-improve-bench-") as tmp:
        folder = Path(tmp)
        pq.write_table(pa.table(log), folder / "log.parquet")
        today = {"decision_id": ids, "p_0": np.full(n, live[0]), "p_1": np.full(n, live[1])}
        pq.write_table(pa.table(today), folder / "live.parquet")
        files = folder / "log.parquet", folder / "live.parquet"
        result = improve(*files, rules(-0.1), folder / "out", seed=seed)
        if result["status"] != "suggested":
            return False, False, False
        saved = json.loads(Path(result["files"]["policy"]).read_text())
        fresh = np.random.default_rng(999).normal(size=(TRUTH_N, 2))
        z = np.hstack([np.ones((TRUTH_N, 1)), (fresh - saved["shift"]) / saved["scale"]])
        e = np.exp(z @ np.asarray(saved["weights"]).T)
        new = (e / e.sum(axis=1, keepdims=True))[:, saved["actions"].index("1")].mean()
        added = saved["mix"] * (new - share) * (fails[1] - fails[0])
        source = FileSource(
            Path(result["files"]["heldout_log"]), Path(result["files"]["candidate"]), rules(0.0)
        )
        verdict = evaluate(source, rules(-added)).verdict.value
        return True, verdict == "approve", verdict == "block"


def check_scorer() -> None:
    """The saved scorer must reproduce the candidate file the gate judged."""
    world = World.create()
    with tempfile.TemporaryDirectory(prefix="hs-improve-bench-") as tmp:
        folder = Path(tmp)
        write_log(folder, 1, world, "learnable")
        result = improve(folder / "log.parquet", folder / "live.parquet", POLICY, folder / "out")
        row = pq.read_table(result["files"]["heldout_log"]).slice(0, 1).to_pylist()[0]
        judged = pq.read_table(result["files"]["candidate"]).slice(0, 1).to_pylist()[0]

        def live(features):
            x = np.array([[features[n] for n in NAMES]])
            return {str(a): p for a, p in enumerate(world.policy(x, 0.6, 0.3)[0])}

        scored = load_scorer(Path(result["files"]["policy"]), live)(row)
        assert all(abs(scored[a] - judged[f"p_{a}"]) < 1e-9 for a in scored)  # noqa: S101


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=16, help="runs per scenario")
    parser.add_argument("--rare", type=int, default=0, help="runs with rare failures")
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 6))
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--json", type=Path, help="save the results here")
    args = parser.parse_args()
    started = time.time()
    check_scorer()
    jobs = [(name, args.seed + t) for name in SCENARIOS for t in range(args.trials)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(trial, jobs))
    print(f"{args.trials} runs per scenario, {N:,} decisions each, alpha 0.05\n")
    saved = []
    header = f"{'scenario':<31}{'suggested':>10}{'worse':>7}{'worse+approved':>16}"
    print(header + f"{'approved':>10}{'gain kept':>11}{'gain if approved':>18}")
    for name in SCENARIOS:
        rows = [r for r in results if r[0] == name]
        n = len(rows)
        suggested = sum(r[1] for r in rows) / n
        approved = [r for r in rows if r[2]]
        worse = sum(r[4] for r in rows)
        both = sum(r[4] and r[2] for r in rows)
        # Share of the oracle's gain actually shipped, counting every run that shipped nothing.
        kept = sum(r[5] for r in approved) / n
        each_text = f"{np.mean([r[3] for r in approved]):+.4f}" if approved else "-"
        best = possible_gain(name)
        kept_text = f"{kept:.0%}" if best > 1e-9 else "n/a"
        saved.append(
            {
                "scenario": name,
                "suggested": suggested,
                "worse": worse / n,
                "worse_and_approved": both / n,
                "approved": len(approved) / n,
                "gain_kept": kept if best > 1e-9 else None,
            }
        )
        print(
            f"{name:<31}{suggested:>10.0%}{worse:>7}{f'{both} ({both / n:.1%})':>16}"
            f"{len(approved) / n:>10.0%}{kept_text:>11}{each_text:>18}"
        )
    if args.rare:
        with ProcessPoolExecutor(args.workers) as pool:
            runs = list(pool.map(rare_trial, range(args.seed, args.seed + args.rare), chunksize=5))
        suggested, wrong, blocked = (sum(r[i] for r in runs) for i in range(3))
        rare = {"approved": wrong / suggested, "blocked": blocked / suggested}
        saved.append({"scenario": "rare failures, at its limit", "suggested": suggested, **rare})
        print(
            f"\nRare failures, {suggested} suggestions exactly at their limit: "
            f"approved {rare['approved']:.1%}, blocked {rare['blocked']:.1%} (at most 5% allowed)"
        )
    save(args.json, "improve_calibration.py", saved, trials=args.trials, seed=args.seed)
    print(f"\n{time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
