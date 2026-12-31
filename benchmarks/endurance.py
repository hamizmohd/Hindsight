"""Repeat one synthetic evaluation in a single process. Run python benchmarks/endurance.py."""

import ctypes
import json
import os
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

if __name__ == "__main__":
    from hindsight.__main__ import configure_threads

    configure_threads()
    os.environ.pop("HINDSIGHT_SIGNING_KEY", None)

import numpy as np
from scale import peak_mb, write_large

from hindsight.service import execute, prepare
from hindsight.store import Store

ROWS, WARMUP, WINDOWS, BATCH = 10_000, 5, 8, 50


def memory() -> dict[str, float]:
    """Current working set, including native allocations, independent of the lifetime peak."""
    if sys.platform == "win32":

        class Counters(ctypes.Structure):
            _fields_ = [
                ("size", ctypes.c_uint32),
                ("faults", ctypes.c_uint32),
                ("peak", ctypes.c_size_t),
                ("current", ctypes.c_size_t),
                ("other", ctypes.c_size_t * 6),
                ("private", ctypes.c_size_t),
            ]

        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        handle = ctypes.c_void_p(kernel.GetCurrentProcess())
        info = Counters(size=ctypes.sizeof(Counters))
        if not ctypes.WinDLL("psapi").GetProcessMemoryInfo(handle, ctypes.byref(info), info.size):
            raise OSError("Could not sample process memory")
        return {
            "rss_mib": round(info.current / 2**20, 2),
            "private_commit_mib": round(info.private / 2**20, 2),
        }
    if sys.platform.startswith("linux"):
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return {"rss_mib": round(pages * os.sysconf("SC_PAGE_SIZE") / 2**20, 2)}
    raise RuntimeError("Working set sampling requires Windows or Linux")


def run(folder: Path, store: Store) -> dict:
    logs, candidate, policy = write_large(folder, ROWS)
    rules = policy.read_text(encoding="utf-8")

    def evaluate() -> dict:
        return execute(store, prepare(store, logs, candidate, rules, "cli"))

    reference = evaluate()
    for _ in range(WARMUP - 1):
        if evaluate() != reference:
            raise RuntimeError("Report changed during warmup")
    warm = memory()
    samples = []
    start, cpu = time.perf_counter(), time.process_time()
    for window in range(WINDOWS):
        timings = []
        for _ in range(BATCH):
            before = time.perf_counter()
            report = evaluate()
            timings.append((time.perf_counter() - before) * 1000)
            if report != reference:
                raise RuntimeError("Report changed under repeated evaluation")
        samples.append(
            {
                "runs": (window + 1) * BATCH,
                **memory(),
                "median_ms": round(float(np.median(timings)), 2),
                "p95_ms": round(float(np.percentile(timings, 95)), 2),
                "folder_bytes": sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),
            }
        )
        peak, private = peak_mb(), samples[-1].get("private_commit_mib")
        if peak > 350 or (private is not None and private > 350):
            raise MemoryError(
                f"350 MiB budget exceeded after {samples[-1]['runs']} measured runs. "
                f"Peak RSS {peak:.2f} MiB, private commit (MiB) {private}"
            )
    elapsed, used = time.perf_counter() - start, time.process_time() - cpu
    count = WINDOWS * BATCH
    audit = store.verify_events()
    if not audit["ok"] or len(store.recent(count + WARMUP)) != count + WARMUP:
        raise RuntimeError("Incomplete or inconsistent history")
    return {
        "openblas_threads": os.getenv("OPENBLAS_NUM_THREADS"),
        "openmp_threads": os.getenv("OMP_NUM_THREADS"),
        "rows_per_run": ROWS,
        "input_bytes": sum(p.stat().st_size for p in (logs, candidate, policy)),
        "report_bytes": len(json.dumps(reference).encode()),
        "verdict": reference["verdict"],
        "warmup_runs": WARMUP,
        "warm_memory": warm,
        "windows": samples,
        "peak_mib": round(peak_mb(), 2),
        "wall_s": round(elapsed, 3),
        "cpu_s": round(used, 3),
        "rows_per_s": round(ROWS * count / elapsed),
        "events_verified": audit["checked"],
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, closing(Store(Path(tmp, "s.db"))) as db:
        print(json.dumps(run(Path(tmp), db), indent=2))
