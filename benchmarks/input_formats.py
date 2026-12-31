"""Compare formats and join batch sizes on the same synthetic offer decisions."""

import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from hindsight.config import parse_policy
from hindsight.data import FileSource
from hindsight.demo import write_demo
from hindsight.gate import evaluate


def main():
    with tempfile.TemporaryDirectory() as tmp:
        files = {fmt: write_demo("better", Path(tmp, fmt), fmt=fmt) for fmt in ("csv", "parquet")}
        reference = {}
        for fmt, rows in [("csv", 16384), ("parquet", 4096), ("csv", 4096), ("parquet", 16384)]:
            logs, candidate, rules = files[fmt]
            policy = parse_policy(rules.read_text(encoding="utf-8"))
            start = perf_counter()
            report = evaluate(FileSource(logs, candidate, policy, rows=rows), policy).to_dict()
            seconds = perf_counter() - start
            bounds = [
                [m["dr"][key] for key in ("estimate", "low", "high")] for m in report["metrics"]
            ]
            # The first batch determines feature normalization for the ridge prior.
            # Compare encodings at fixed batch size and report cross-size differences.
            reference.setdefault(rows, bounds)
            np.testing.assert_allclose(bounds, reference[rows], rtol=0, atol=1e-10)
            if report["verdict"] != "approve":
                raise RuntimeError(report["summary"])
            print(
                json.dumps(
                    {
                        "format": fmt,
                        "batch": rows,
                        "seconds": round(seconds, 3),
                        "bytes": logs.stat().st_size + candidate.stat().st_size,
                        "dr": bounds,
                        "max_delta_vs_16384": float(
                            np.max(np.abs(np.subtract(bounds, reference[16384])))
                        ),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
