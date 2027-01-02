"""Independent synthetic challenges for multi-action overlap, time and integer exposure.

Run with --json baseline.json in the original package environment, then with
--reference baseline.json --json validation.json in the new build. Both use
the same synthetic samples. Reserve default seeds for the final evaluation.
"""

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from saving import code, save
from scipy.stats import binomtest

from hindsight import service
from hindsight.config import Metric, ReleasePolicy, Statistics
from hindsight.data import ArraySource, Batch, hash_ints
from hindsight.errors import ContractError
from hindsight.gate import APPROVAL_SCREEN, evaluate
from hindsight.store import Store

OFFLINE = [(str(k), case) for k in (3, 5) for case in ("harm", "boundary", "safe", "benefit")]
OFFLINE += [(str(k), "ternary " + case) for k in (3, 5) for case in ("harm", "benefit")]
LIVE = [(phase, case) for phase in ("late", "watch") for case in ("harm", "benefit")]


def multi(rng, k, case):
    """One percent of rows have one expected observation of the target action in total."""
    n = 50_000
    index = np.arange(n)
    rare = index < 500
    features = rare[:, None].astype(float)
    if case.startswith("ternary "):
        # Only the encoding changes. The rare group still has value 1.
        features[500::2] = 2.0
        case = case.removeprefix("ternary ")
    p = np.full(n, 1 / k)
    if case != "benefit":
        p[rare] = 0.002
    action = rng.integers(k - 1, size=n)
    target = rng.random(n) < p
    action[target] = k - 1
    prop = np.where(target, p, (1 - p) / (k - 1))
    if case == "benefit":
        rate = np.where(target, 0.05, 0.10)
        truth, limit = (1 - 1 / k) * 0.05, 0.0
    else:
        high = {"harm": 0.40, "boundary": 0.30, "safe": 0.002}[case]
        rate = np.where(rare & target, high, 0.002)
        truth = -0.01 * (1 - 0.002) * (high - 0.002)
        limit = -0.01 * (1 - 0.002) * (0.30 - 0.002)
    candidate = np.zeros((n, k))
    candidate[:, -1] = 1
    batch = Batch(
        features,
        action,
        prop,
        (rng.random(n) < rate)[:, None].astype(float),
        candidate,
        hash_ints(index),
    )
    metric = Metric(name="failure", role="primary", direction="decrease", min_improvement=limit)
    policy = ReleasePolicy(
        name="choice", statistics=Statistics(candidate_budget=1), metrics=(metric,)
    )
    report = evaluate(ArraySource(batch), policy)
    return report.verdict.value, truth, limit


def synthetic_approval(store):
    """Seed only the prerequisite decision. Evaluate all live reports through the service."""
    name = "Synthetic approval"
    run = store.begin(
        origin="api",
        name=name,
        logs_sha="synthetic",
        fingerprint="synthetic",
        candidate_sha="synthetic",
        policy_toml='name = "synthetic"',
        rules="synthetic",
    )[0]
    store.finish(
        run,
        dict(
            name=name,
            verdict="approve",
            approval_screen=APPROVAL_SCREEN,
            metrics=[
                dict(
                    name="success",
                    role="primary",
                    direction="increase",
                    logged_mean=0.55,
                    min_improvement=0.0,
                    outcome="pass",
                    dr=dict(low=0.1, estimate=0.15, high=0.2),
                )
            ],
            policy={"columns": {"cluster": "customer"}},
            diagnostics=dict(decisions=4000, independent_units=1000, events=[1800]),
        ),
    )
    return run


def arm(rng, n, d, p):
    successes = rng.binomial(d, p, n).astype(np.int64)
    total = int(successes.sum())
    return dict(
        count=n,
        assigned=n,
        decisions=n * d,
        reported=n * d,
        decision_squares=n * d * d,
        total=[total],
        total_squares=[int(successes @ successes)],
        decision_products=[d * total],
    )


def rollout(store, rng, phase, case):
    watch = phase == "watch"
    plan = dict(
        stages=[0.5] if watch else [0.2, 0.5], holdback=0.1 if watch else 0.0, decisions_per_unit=4
    )
    key = service.start_rollout(store, synthetic_approval(store), plan, "validator")["id"]
    first = service.observe(
        store,
        key,
        "first",
        arm(rng, 20_000, 4, 0.70 if watch else 0.85),
        arm(rng, 20_000 if watch else 80_000, 4, 0.55),
        "validator",
        0,
    )
    if watch and not first["watching"]:
        raise RuntimeError("Initial rollout failed to reach holdback")
    if not watch:
        if first["decision"]["action"] != "advance":
            raise RuntimeError("Initial rollout failed to reach late stage")
        service.advance(store, key, "validator")
    # Harm lowers success per decision while increasing successes per customer.
    p = 0.60 if case == "harm" else 0.80
    later = service.observe(
        store,
        key,
        "later",
        arm(rng, 90_000 if watch else 30_000, 5, p),
        arm(rng, 10_000 if watch else 30_000, 4, 0.70),
        "validator",
        1,
    )
    result = later["health"]["word"] if watch else later["decision"]["action"]
    return result, p - 0.70, 0.0


def trial(job):
    family, case, seed, i = job
    # Match binary and ternary logs exactly. Do not pool their results.
    stream = (OFFLINE + LIVE).index((family, case.removeprefix("ternary ")))
    rng = np.random.default_rng([seed, stream, i])
    if (family, case) in OFFLINE:
        return multi(rng, int(family), case)
    with tempfile.TemporaryDirectory() as directory:
        store = Store(Path(directory) / "validation.db")
        try:
            return rollout(store, rng, family, case)
        finally:
            store.close()


def integer_checks():
    # Minimum at fifty ones and fifty twos. A three replacing two twos
    # together with another one is a feasible, less balanced allocation.
    results = {}
    for q in (226, 248, 250, 252):
        value = dict(
            count=100,
            assigned=100,
            decisions=150,
            reported=150,
            decision_squares=q,
            total=[0],
            total_squares=[0],
            decision_products=[0],
        )
        try:
            service._arm(value, 1, "candidate")
        except ContractError:
            results[str(q)] = "rejected"
        else:
            results[str(q)] = "accepted"
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=814528103)
    parser.add_argument("--offline", type=int, default=128)
    parser.add_argument("--live", type=int, default=48)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if min(args.offline, args.live, args.workers) < 1 or args.seed < 0:
        parser.error("Use positive trial counts and workers and nonnegative seeds")
    settings = dict(
        seed=args.seed,
        offline=args.offline,
        live=args.live,
        numpy=np.__version__,
        generator=hashlib.sha256(Path(__file__).read_text(encoding="utf8").encode()).hexdigest(),
    )
    baseline = {}
    if args.reference:
        ref = json.loads(args.reference.read_text(encoding="utf8"))
        if any(ref[key] != value for key, value in settings.items()):
            parser.error("Baseline must use identical settings and generator")
        baseline = ref["results"]
        settings.update(reference_code=ref["code"], reference_version=ref["version"])
    fingerprint = code()
    results = {"integer exposure": dict(observed=integer_checks())}
    if baseline:
        results["integer exposure"]["reference"] = baseline["integer exposure"]["observed"]
    with ProcessPoolExecutor(args.workers) as pool:
        for family, case in OFFLINE + LIVE:
            n = args.offline if (family, case) in OFFLINE else args.live
            runs = list(
                pool.map(trial, ((family, case, args.seed, i) for i in range(n)), chunksize=4)
            )
            _, truth, limit = runs[0]
            counts = Counter(r[0] for r in runs)
            target = {
                "watch": "aged" if case == "harm" else "good",
                "late": "rollback" if case == "harm" else "complete",
            }.get(family, "approve")
            ci = binomtest(counts[target], n).proportion_ci(method="wilson")
            name = family + " " + case
            row = dict(
                effect=round(truth, 10),
                limit=round(limit, 10),
                counts=counts,
                target=target,
                wilson95=[round(ci.low, 5), round(ci.high, 5)],
            )
            if baseline:
                row["reference"] = baseline[name]["counts"]
            results[name] = row
            print(name, counts, flush=True)
    if code() != fingerprint:
        raise RuntimeError("Package changed during validation")
    save(
        args.json,
        Path(__file__).name,
        results,
        **settings,
        provenance="Synthetic AI-assisted validation",
    )


if __name__ == "__main__":
    main()
