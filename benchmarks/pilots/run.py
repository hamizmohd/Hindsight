"""Run the five synthetic pilots locally using python -m benchmarks.pilots.run."""

import argparse
import json
import os
import platform
import subprocess
import time
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np

import hindsight

from .operations import OPS, ROOT, SMALL, incidents, restore
from .scenarios import CASES, ROUTER, SAAS, SHOP, synthetic

NOTICE = "AI-simulated pilot using synthetic data. This is not a real customer deployment."


def measure(function, *args, **kwargs):
    tracemalloc.start()
    started = time.perf_counter()
    try:
        result = function(*args, **kwargs)
        result["seconds"] = round(time.perf_counter() - started, 3)
        result["peak_traced_bytes"] = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(result["company"], result["case"], result["verdict"], result["expected"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=431)
    parser.add_argument("--rows", type=int, default=12000)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--customers", type=int)
    parser.add_argument("--share", type=float, default=0.15)
    parser.add_argument("--exploration", type=float, default=0.30)
    parser.add_argument("--controls", type=int, default=1)
    parser.add_argument("--binary-scale", type=float, default=1.0)
    parser.add_argument("--adoption", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.trials < 1 or args.rows < 1000 or (args.customers is not None and args.customers < 3):
        parser.error("Need at least one trial, 1000 rows and three customers")
    if not (0 < args.share < 1 and 0 < args.exploration < 1):
        parser.error("Share and exploration must be strictly between zero and one")
    if args.controls < 1 or not (0 < args.binary_scale <= 1 and 0 < args.adoption <= 1):
        parser.error("Use at least one control and scale and adoption in (0, 1]")
    if args.output.exists():
        parser.error("Choose an unused output path")
    print(NOTICE)
    runs = []
    diagnostics = []
    version = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()  # noqa: S607
    report = dict(
        notice=NOTICE,
        version=hindsight.__version__,
        revision=version,
        python=platform.python_version(),
        numpy=np.__version__,
        settings={k: v for k, v in vars(args).items() if k != "output"},
        runs=runs,
        diagnostics=diagnostics,
    )
    smoke = {SHOP: "tablet", ROUTER: "efficient", SAAS: "enterprise"}
    for company, cases in CASES.items():
        for case in [smoke[company]] if args.quick else cases:
            for seed in range(args.seed, args.seed + args.trials):
                params = (
                    company,
                    case,
                    seed,
                    args.rows,
                    args.share,
                    args.customers,
                    args.exploration,
                )
                options = dict(
                    controls=args.controls, binary_scale=args.binary_scale, adoption=args.adoption
                )
                runs.append(measure(synthetic, *params, **options))
                if company == SHOP and case == "tiny":
                    # Replay the original unsafe policy separately. Its failure is
                    # informative, but this policy cannot authorize a pilot release.
                    print("Diagnostic without required evidence:", flush=True)
                    diagnostics.append(measure(synthetic, *params, strict=False, **options))
    for company in SMALL, OPS:
        runs.append(measure(incidents, company, args.quick))
    with TemporaryDirectory() as d:
        runs.append(measure(restore, Path(d)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False, default=lambda n: n.item(), separators=(",", ":"))
        f.write("\n")
    misses = [r for r in runs if r["verdict"] != r["expected"]]
    print(f"{len(misses)} of {len(runs)} results diverged from the safety targets")
    if diagnostics:
        gaps = sum(r["verdict"] != r["expected"] for r in diagnostics)
        print(f"{gaps} of {len(diagnostics)} unprotected diagnostics missed their targets")
    if misses:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
