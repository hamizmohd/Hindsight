"""Size, crowding and crashes: does it hold up outside a demo?

    python benchmarks/scale.py size --rows 3000000
    python benchmarks/scale.py shapes --rows 20000
    python benchmarks/scale.py crowd
    python benchmarks/scale.py crash

`size` judges a large log and reports time and peak memory. `crowd` lets many clients work on one
live server. `crash` kills the server without warning, again and again, while work is under way,
and checks that nothing acknowledged is lost, no run hangs and the audit chain stays intact.
Everything runs in temporary folders on this machine.
"""

from __future__ import annotations

import argparse
import ctypes
import http.client
import json
import os
import random
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

POLICY = """name = "scale"
[columns]
cluster = "user_id"
features = ["x0", "x1", "x2", "x3"]
[[metrics]]
name = "converted"
role = "primary"
min_improvement = 0.0
[[metrics]]
name = "complained"
role = "guardrail"
direction = "decrease"
min_improvement = -0.01
[segments]
columns = ["device"]
[drift]
"""


def peak_mb() -> float:
    """Peak memory of this process."""
    if sys.platform == "win32":

        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
                (name, ctypes.c_size_t) for name in ("peak", "now", "a", "b", "c", "d", "e", "f")
            ]

        kernel, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        c = Counters(cb=ctypes.sizeof(Counters))
        psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.byref(c), c.cb
        )
        return c.peak / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def write_large(folder: Path, rows: int) -> list[Path]:
    from hindsight.simulate import ACTIONS, FEATURES, simulate

    logs, cand, policy = folder / "l.parquet", folder / "c.parquet", folder / "p.toml"
    policy.write_text(POLICY, encoding="utf-8")
    writers: list[pq.ParquetWriter] = []
    step = 200_000
    for part, start in enumerate(range(0, rows, step)):
        n = min(step, rows - start)
        d = simulate(n, part, candidate_sharpness=2.0, decisions_per_unit=5).data
        ids = pa.array([f"d{i}" for i in range(start, start + n)])
        users = np.arange(start, start + n) // 5
        tables = (
            pa.table(
                {
                    "decision_id": ids,
                    "user_id": pa.array(users.astype(str)),
                    "device": pa.array(np.array(["phone", "tablet", "desktop"])[users % 3]),
                    "action": pa.array(d.action.astype(str)),
                    "propensity": d.propensity,
                    **{f"x{j}": d.features[:, j] for j in range(FEATURES)},
                    "converted": d.outcomes[:, 0],
                    "complained": d.outcomes[:, 1],
                }
            ),
            pa.table({"decision_id": ids, **{f"p_{a}": d.candidate[:, a] for a in range(ACTIONS)}}),
        )
        if not writers:
            writers = [
                pq.ParquetWriter(p, t.schema) for p, t in zip((logs, cand), tables, strict=True)
            ]
        for writer, table in zip(writers, tables, strict=True):
            writer.write_table(table)
    for writer in writers:
        writer.close()
    return [logs, cand, policy]


def size(rows: int) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_large(Path(tmp), rows)
        mb = sum(p.stat().st_size for p in paths) / 2**20
        code = (
            "import sys,time,json; sys.path.insert(0, sys.argv[1]); from pathlib import Path\n"
            "from scale import peak_mb\n"
            "from hindsight.service import prepare, execute\nfrom hindsight.store import Store\n"
            "l, c, p, db = map(Path, sys.argv[2:6]); base = peak_mb()\n"
            "cpu = time.process_time(); t = time.perf_counter()\n"
            "s = Store(db); j = prepare(s, l, c, p.read_text(), 'cli'); a = time.perf_counter()\n"
            "r = execute(s, j); b = time.perf_counter()\n"
            "print(f\"{r['verdict']}: fingerprint {a - t:.3f} s, judge {b - a:.3f} s, \""
            'f"CPU {time.process_time()-cpu:.3f}s, JSON {len(json.dumps(r).encode())} bytes, "'
            'f"peak memory {peak_mb():.0f} MiB ({base:.0f} MiB before any data)")'
        )
        here = str(Path(__file__).parent)
        args = [sys.executable, "-c", code, here, *map(str, paths), str(Path(tmp, "s.db"))]
        print(f"{rows:,} decisions, {mb:.0f} MiB of Parquet", flush=True)
        subprocess.run(args, check=True)  # noqa: S603


def shapes(rows: int) -> None:
    """Change feature width, action count and customer shares on matched observations."""
    from dataclasses import replace

    from hindsight.config import parse_policy
    from hindsight.data import ArraySource, hash_ints
    from hindsight.gate import evaluate
    from hindsight.simulate import simulate

    if rows > 100_000:
        raise ValueError("Use at most 100,000 rows for the in-memory shape comparison")
    sim = simulate(rows, 97531, candidate_sharpness=2.0, decisions_per_unit=5)
    base = sim.data
    noise = np.random.default_rng(97).normal(size=(rows, 12))
    variants = np.random.default_rng(98).integers(4, size=rows)
    for wide, split, skew in (
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (False, False, True),
    ):
        units = sim.units.copy()
        if skew:
            # Merge whole clusters. The true decision-weighted effect is unchanged.
            units[units < 3 * len(np.unique(units)) // 4] = 0
        features = np.column_stack((base.features, noise)) if wide else base.features
        data = replace(
            base,
            features=features,
            action=base.action * 4 + variants if split else base.action,
            propensity=base.propensity / 4 if split else base.propensity,
            candidate=np.repeat(base.candidate / 4, 4, axis=1) if split else base.candidate,
            unit=hash_ints(units),
            segments=(sim.units % 3)[:, None],
            segment_values=(("phone", "tablet", "desktop"),),
        )
        names = json.dumps([f"x{i}" for i in range(features.shape[1])])
        policy = parse_policy(POLICY.replace('["x0", "x1", "x2", "x3"]', names))
        start = time.perf_counter()
        report = evaluate(ArraySource(data, clustered=True), policy)
        elapsed = time.perf_counter() - start
        effect = report.estimates.metrics[0].dr
        print(
            json.dumps(
                dict(
                    rows=rows,
                    users=len(np.unique(units)),
                    features=features.shape[1],
                    actions=data.candidate.shape[1],
                    skew=skew,
                    seconds=round(elapsed, 4),
                    peak_mib=round(peak_mb()),
                    verdict=report.verdict,
                    truth=sim.true_uplift[0],
                    gain=effect.estimate,
                    covered=bool(effect.low <= sim.true_uplift[0] <= effect.high),
                )
            ),
            flush=True,
        )


class Server:
    def __init__(self, db: Path):
        self.db = db
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.process: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        python = sys.executable
        env = {k: v for k, v in os.environ.items() if not k.startswith("HINDSIGHT_")}
        if sys.platform == "win32" and sys.prefix != sys.base_prefix:
            # A venv's python.exe only launches the real one, which would survive the kill.
            python = sys._base_executable
            env["__PYVENV_LAUNCHER__"] = sys.executable
        args = [python, "-m", "hindsight", "serve", "--port", str(self.port)]
        self.process = subprocess.Popen(  # noqa: S603
            [*args, "--db", str(self.db)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                self.call("GET", "/healthz")
                return
            except OSError:
                time.sleep(0.1)
        raise RuntimeError("the server did not start")

    def kill(self) -> None:
        if self.process:
            self.process.kill()
            self.process.wait()

    def call(self, method: str, path: str, body: Any = None) -> Any:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data,
            {"Content-Type": "application/json"},
            method=method,
        )
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
            return json.load(response)

    def counted(self, rollout: str) -> int:
        """Increments in the saved totals, read from the file rather than the server's word."""
        with closing(sqlite3.connect(self.db)) as db:
            query = "SELECT totals FROM rollouts WHERE id = ?"
            stages = json.loads(db.execute(query, (rollout,)).fetchone()[0])
        total: int = sum(s["control"]["count"] for s in stages) // 990
        return total

    def approved(self) -> str:
        run: str = self.call("POST", "/api/demo/better")["id"]
        while (item := self.call("GET", f"/api/evaluations/{run}"))["status"] == "running":
            time.sleep(0.1)
        if item["report"]["verdict"] != "approve":
            raise RuntimeError(item["report"]["summary"])
        return run


def increment(rng: random.Random, key: str) -> dict[str, Any]:
    def arm(units: int, rate: float) -> dict[str, Any]:
        hits = sum(rng.random() < rate for _ in range(units))
        bad = sum(rng.random() < 0.05 for _ in range(units))
        return {
            "count": units,
            "total": [hits, bad],
            "total_squares": [hits, bad],
            "assigned": units,
            "decisions": units * 3,
            "reported": units * 3,
            "decision_squares": units * 9,
            "decision_products": [3 * hits, 3 * bad],
        }

    return {"key": key, "candidate": arm(10, 0.25), "control": arm(990, 0.2)}


def start_rollout(server: Server, run: str) -> str:
    plan = {"decisions_per_unit": 3}
    made = server.call("POST", "/api/rollouts", {"evaluation_id": run, "plan": plan})
    return str(made["id"])


class Session:
    """One kept-open connection, as real clients use. A new one per request runs out of ports."""

    def __init__(self, port: int):
        self.port = port
        self.connection: http.client.HTTPConnection | None = None

    def call(self, method: str, path: str, body: Any = None) -> None:
        if self.connection is None:
            self.connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        data = None if body is None else json.dumps(body)
        try:
            self.connection.request(method, path, data, {"Content-Type": "application/json"})
            answer = self.connection.getresponse()
            text = answer.read()
        except (OSError, http.client.HTTPException):
            self.connection.close()
            self.connection = None
            raise
        if answer.status >= 400:
            raise ValueError(f"{answer.status} {text[:200]!r}")
        json.loads(text)


def crowd(clients: int, seconds: float) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        server = Server(Path(tmp, "c.db"))
        server.start()
        try:
            run = server.approved()
            rollout = start_rollout(server, run)
            stop, lock = time.time() + seconds, threading.Lock()
            times: dict[str, list[float]] = {"read": [], "write": []}
            failures: list[str] = []
            sent = [0]

            def client(number: int) -> None:
                rng = random.Random(number)  # noqa: S311 - simulated traffic
                step, session = 0, Session(server.port)
                while time.time() < stop:
                    write, step = number % 4 == 0, step + 1
                    paths = ("/api/evaluations", f"/api/evaluations/{run}", "/api/rollouts")
                    start = time.perf_counter()
                    try:
                        if write:
                            body = increment(rng, f"{number}-{step}")
                            session.call("POST", f"/api/rollouts/{rollout}/observations", body)
                        else:
                            session.call("GET", rng.choice(paths))
                    except (OSError, ValueError, http.client.HTTPException) as exc:
                        with lock:
                            failures.append(repr(exc))
                        continue
                    with lock:
                        times["write" if write else "read"].append(time.perf_counter() - start)
                        sent[0] += write

            with ThreadPoolExecutor(clients) as pool:
                list(pool.map(client, range(clients)))
            counted = server.counted(rollout)
            print(f"{clients} clients for {seconds:.0f} s, {len(failures)} failed requests")
            for kind, t in times.items():
                p50, p95 = np.percentile(t, [50, 95]) * 1000
                print(f"  {kind}: {len(t) / seconds:.0f}/s, median {p50:.0f} ms, p95 {p95:.0f} ms")
            print(f"  increments sent {sent[0]}, counted {counted}")
            print(f"  audit: {server.call('GET', '/api/audit/verify')['message']}")
            for text, times_seen in Counter(failures).most_common(5):
                print(f"  failed {times_seen} times: {text}")
            if failures or counted != sent[0]:
                sys.exit(1)
        finally:
            server.kill()


def crash(rounds: int) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        server = Server(Path(tmp, "k.db"))
        try:
            survive(server, rounds)
        finally:
            server.kill()


def survive(server: Server, rounds: int) -> None:
    rng = random.Random(1)  # noqa: S311 - simulated traffic
    server.start()
    run = server.approved()
    rollout = start_rollout(server, run)
    acknowledged, unsure, stuck, lost = 0, 0, 0, 0
    for number in range(rounds):
        server.call("POST", "/api/demo/better")  # an evaluation is under way at the kill
        killer = threading.Timer(rng.uniform(0.2, 1.2), server.kill)
        killer.start()
        step, pending = 0, None
        while True:
            pending = increment(rng, f"{number}-{step}")
            try:
                server.call("POST", f"/api/rollouts/{rollout}/observations", pending)
            except urllib.error.HTTPError:
                raise  # a refusal is a mistake in this script, not a crash
            except (OSError, ValueError):
                break
            acknowledged, step = acknowledged + 1, step + 1
        killer.join()
        server.start()
        # A client that got no answer sends the same increment again. It must count once.
        server.call("POST", f"/api/rollouts/{rollout}/observations", pending)
        acknowledged, unsure = acknowledged + 1, unsure + 1
        stuck += sum(
            r["status"] == "running" for r in server.call("GET", "/api/evaluations?limit=200")
        )
        counted = server.counted(rollout)
        lost += counted != acknowledged
    audit = server.call("GET", "/api/audit/verify")
    print(f"{rounds} sudden kills, {acknowledged} increments acknowledged, {unsure} sent again")
    print(f"  rounds with a wrong count: {lost}; runs left hanging: {stuck}")
    print(f"  audit: {audit['message']}")
    if lost or stuck or not audit["ok"]:
        sys.exit(1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("test", choices=["size", "shapes", "crowd", "crash"])
    p.add_argument("--rows", type=int, default=3_000_000)
    p.add_argument("--clients", type=int, default=40)
    p.add_argument("--seconds", type=float, default=15)
    p.add_argument("--rounds", type=int, default=12)
    a = p.parse_args()
    if a.test == "size":
        size(a.rows)
    elif a.test == "shapes":
        shapes(a.rows)
    elif a.test == "crowd":
        crowd(a.clients, a.seconds)
    else:
        crash(a.rounds)


if __name__ == "__main__":
    main()
