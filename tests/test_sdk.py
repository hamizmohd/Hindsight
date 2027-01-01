from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import pytest

from hindsight.config import Columns, Metric, ReleasePolicy, Segments
from hindsight.data import FileSource, log_fingerprint
from hindsight.errors import ContractError
from hindsight.sdk import (
    DecisionLogger,
    Explorer,
    ReportError,
    RolloutReporter,
    assign,
    write_candidate,
)

ACTIONS = ["none", "discount", "bundle"]
SRC = str(Path(__file__).resolve().parents[1] / "src")


# -------------------------------------------------------------------------------- exploration


@pytest.mark.parametrize(
    ("kwargs", "scores"),
    [
        ({"epsilon": 0.2, "floor": 0.05}, [1.0, 3.0, 2.0]),
        ({"epsilon": 0.0, "floor": 0.05}, [2.0, 2.0, 1.0]),
        ({"strategy": "softmax", "temperature": 0.5, "floor": 0.1}, [1.0, 2.0, -900.0]),
    ],
)
def test_reported_propensity_matches_draw_frequency(kwargs, scores):
    explorer = Explorer(ACTIONS, seed=1, **kwargs)
    expected = explorer.probabilities(scores)
    n = 25_000
    counts: Counter[str] = Counter()
    for _ in range(n):
        choice = explorer.choose(scores)
        assert choice.propensity == expected[choice.action] == choice.probabilities[choice.action]
        counts[choice.action] += 1
    for action, p in expected.items():
        assert p >= kwargs["floor"] - 1e-12
        assert abs(counts[action] / n - p) < 5 * np.sqrt(p * (1 - p) / n)
    assert sum(expected.values()) == pytest.approx(1, abs=1e-12)


def test_floor_is_exact_and_ties_split_evenly():
    p = Explorer(ACTIONS, epsilon=0.0, floor=0.1).probabilities([5, 5, 0])
    assert p["none"] == p["discount"] == pytest.approx(0.45)
    assert p["bundle"] == pytest.approx(0.1)


def test_extreme_draws_stay_in_range():
    explorer = Explorer(ACTIONS, floor=0.1)

    class Edge:
        value = 0.0

        def random(self) -> float:
            return self.value

    explorer._rng = Edge()  # type: ignore[assignment]
    assert explorer.choose([1, 2, 3], allowed=["discount", "bundle"]).action == "discount"
    Edge.value = np.nextafter(1.0, 0)
    assert explorer.choose([1, 2, 3], allowed=["none", "discount"]).action == "discount"


def test_allowed_actions_and_mapping_scores():
    explorer = Explorer(ACTIONS, seed=3)
    for _ in range(200):
        choice = explorer.choose(
            {"bundle": 9, "none": 0, "discount": 1}, allowed=["none", "discount"]
        )
        assert choice.action != "bundle"
        assert choice.probabilities["bundle"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"floor": 0.0},
        {"floor": 0.5},
        {"epsilon": 1.5},
        {"temperature": 0},
        {"strategy": "greedy"},
    ],
)
def test_bad_settings(bad):
    with pytest.raises(ContractError):
        Explorer(ACTIONS, **bad)


@pytest.mark.parametrize(
    "scores", [[1, 2], [1, 2, float("nan")], ["a", "b", "c"], {"none": 1.0}, None]
)
def test_bad_scores(scores):
    with pytest.raises(ContractError):
        Explorer(ACTIONS).choose(scores)


# ----------------------------------------------------------------------------------- logging


def _policy(features=("x0",)):
    return ReleasePolicy(
        name="t",
        columns=Columns(features=features, cluster="user_id"),
        segments=Segments(columns=("device",)),
        metrics=(Metric(name="converted", role="primary", min_improvement=0),),
    )


def _fill(logger, n=20, start=1000.0):
    for i in range(n):
        key = logger.log_decision(
            ACTIONS[i % 3],
            1 / 3,
            {"x0": i, "device": "mobile"},
            unit=f"u{i % 7}",
            decision_id=f"d{i}",
            at=start + i,
        )
        logger.log_outcome(key, {"converted": i % 2}, at=start + i + 1)


def _export(logger, path, **kw):
    options = {"metrics": ["converted"], "window": None, "missing": "error"}
    return logger.export(path, **{**options, **kw})


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_export_and_candidate_pass_the_real_file_source(tmp_path, suffix):
    with DecisionLogger(tmp_path / "logs") as logger:
        _fill(logger)
        # awkward text and a probability with every digit in use
        logger.log_decision(
            "bundle",
            0.1 + 0.2,
            {"x0": 1.5, "device": 'tab, "x" é'},
            unit="ü",
            decision_id="007",
        )
        logger.log_outcome("007", {"converted": True})
        report = _export(logger, tmp_path / f"log{suffix}")
    assert report.rows == 21
    rows = write_candidate(
        report.path,
        tmp_path / f"cand{suffix}",
        ACTIONS,
        lambda f: {ACTIONS[int(f["x0"]) % 3]: 1.0},
        features=["x0"],
    )
    source = FileSource(report.path, tmp_path / f"cand{suffix}", _policy(), rows=4)
    batches = list(source.batches())
    assert rows == sum(len(b.action) for b in batches) == 21
    assert np.concatenate([b.propensity for b in batches])[-1] == 0.1 + 0.2
    first = np.concatenate([b.candidate for b in batches])[:3].argmax(axis=1)
    assert first.tolist() == [0, 1, 2]  # p_none, p_discount, p_bundle follow the rows


def test_re_export_keeps_the_log_identity(tmp_path):
    with DecisionLogger(tmp_path) as logger:
        _fill(logger)
    _export(DecisionLogger(tmp_path), tmp_path / "a.csv")
    DecisionLogger(tmp_path).log_outcome("d0", {"refunded": 1})
    _export(DecisionLogger(tmp_path), tmp_path / "b.csv")
    assert log_fingerprint(tmp_path / "a.csv", _policy()) == log_fingerprint(
        tmp_path / "b.csv", _policy()
    )


def test_many_threads_and_two_loggers(tmp_path):
    loggers = [DecisionLogger(tmp_path), DecisionLogger(tmp_path)]

    def work(i: int) -> None:
        logger = loggers[i % 2]
        key = logger.log_decision("none", 0.5, {"x0": i, "note": "z" * (i % 900)})
        loggers[(i + 1) % 2].log_outcome(key, {"converted": 1})

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(work, range(2000)))
    for logger in loggers:
        logger.close()
    report = _export(DecisionLogger(tmp_path), tmp_path / "out.parquet")
    assert report.rows == 2000
    assert report.incomplete_lines == ()
    assert sorted(pq.read_table(report.path)["x0"].to_pylist()) == list(range(2000))


def test_process_killed_while_writing(tmp_path):
    script = (
        "import sys\n"
        "from hindsight.sdk import DecisionLogger\n"
        "log = DecisionLogger(sys.argv[1])\n"
        "i = 0\n"
        "while True:\n"
        "    log.log_decision('none', 0.5, {'t': 'y' * 200000}, decision_id=str(i))\n"
        "    print(i, flush=True)\n"
        "    i += 1\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)],
        stdout=subprocess.PIPE,
        env={**__import__("os").environ, "PYTHONPATH": SRC},
    )
    try:
        assert child.stdout is not None
        for _ in range(20):
            confirmed = int(child.stdout.readline())
    finally:
        child.kill()
        child.wait(timeout=10)
        if child.stdout:
            child.stdout.close()
    report = _export(
        DecisionLogger(tmp_path), tmp_path / "out.parquet", metrics=["c"], missing={"c": 0}
    )
    assert report.rows >= confirmed + 1  # every write that returned survives
    assert len(report.incomplete_lines) <= 1


def test_torn_line_is_reported_and_later_rows_survive(tmp_path):
    with DecisionLogger(tmp_path) as logger:
        _fill(logger, 3)
    [segment] = tmp_path.glob("decisions-*")
    with segment.open("ab") as handle:
        handle.write(b'{"id":"half","at":1,"act')
    with DecisionLogger(tmp_path) as restarted:
        restarted.log_decision("none", 0.5, {"x0": 9, "device": "d"}, unit="u", decision_id="after")
        restarted.log_outcome("after", {"converted": 0})
        report = _export(restarted, tmp_path / "out.csv")
    assert report.rows == 4
    assert report.incomplete_lines == (f"{segment.name} line 4",)


def test_damage_in_the_middle_is_an_error(tmp_path):
    with DecisionLogger(tmp_path) as logger:
        _fill(logger, 3)
    [segment] = tmp_path.glob("decisions-*")
    segment.write_bytes(b"garbage\n" + segment.read_bytes())
    with pytest.raises(ContractError, match="line 1 is damaged"):
        _export(DecisionLogger(tmp_path), tmp_path / "out.csv")


def test_failed_write_does_not_spoil_the_next(tmp_path, monkeypatch):
    import os

    real = os.write

    def half_then_full_disk(fd, data):
        real(fd, bytes(data[:10]))
        raise OSError("disk full")

    logger = DecisionLogger(tmp_path)
    logger.log_decision("none", 0.5, decision_id="a")
    monkeypatch.setattr(os, "write", half_then_full_disk)
    with pytest.raises(OSError, match="disk full"):
        logger.log_decision("none", 0.5, decision_id="b")
    monkeypatch.setattr(os, "write", real)
    logger.log_decision("none", 0.5, decision_id="c")
    report = _export(logger, tmp_path / "out.csv", metrics=["c"], missing={"c": 0})
    assert pacsv.read_csv(report.path)["decision_id"].to_pylist() == ["a", "c"]
    assert len(report.incomplete_lines) == 1
    logger.close()


def test_files_keep_their_order_when_the_clock_stands_still(tmp_path, monkeypatch):
    """The Windows clock can tick every 15 ms only, and any clock can be set back."""
    ticks = iter([5, 5, 5, 3, 3, 9, 9, 9])
    monkeypatch.setattr("hindsight.sdk.time.time_ns", lambda: next(ticks))
    logger = DecisionLogger(tmp_path)
    names = [str(n) for n in range(8)]
    for name in names:
        logger.log_decision("none", 0.5, decision_id=name, at=1.0)
        logger.close()  # the next record starts a new file
    report = _export(logger, tmp_path / "out.csv", metrics=["c"], missing={"c": 0})
    assert list(map(str, pacsv.read_csv(report.path)["decision_id"].to_pylist())) == names


def test_window_late_and_missing_rules(tmp_path):
    logger = DecisionLogger(tmp_path)
    for key, at in [("ok", 0), ("late", 0), ("silent", 0), ("young", 95)]:
        logger.log_decision("none", 0.5, decision_id=key, at=at)
    logger.log_outcome("ok", {"c": 1}, at=5)
    logger.log_outcome("late", {"c": 1}, at=50)
    logger.log_outcome("young", {"c": 1}, at=96)
    logger.log_outcome("never-logged", {"c": 1}, at=1)
    common = {"metrics": ["c"], "window": 10, "now": 100}

    with pytest.raises(ContractError, match="no 'c' outcome"):
        _export(logger, tmp_path / "o.csv", **common)
    dropped = _export(logger, tmp_path / "o.csv", **common, missing="drop")
    assert (dropped.rows, dropped.dropped_missing, dropped.immature) == (1, 2, 1)
    assert (dropped.late, dropped.orphaned) == (1, 1)
    filled = _export(logger, tmp_path / "o.csv", **common, missing={"c": 0})
    assert filled.filled == {"c": 2}
    assert pacsv.read_csv(filled.path)["c"].to_pylist() == [1, 0, 0]
    logger.close()


@pytest.mark.parametrize("suffix", ["csv", "parquet"])
@pytest.mark.parametrize("other", [None, "b", "a"])
def test_drop_cannot_hide_differential_missing_outcomes(tmp_path, suffix, other):
    logger = DecisionLogger(tmp_path)
    for action in ("a", "b"):
        first = logger.log_decision(action, 0.5, at=0)
        logger.log_outcome(first, {"gain": 1, "loss": 0}, at=2)
        second = logger.log_decision(action, 0.5, at=0)
        if action == other:
            logger.log_outcome(second, {"loss": 1}, at=1)
        else:
            logger.log_outcome(second, {"gain": 1}, at=1)
            logger.log_outcome(second, {"loss": 1}, at=11 if action == "a" else 2)
    path = tmp_path / f"result.{suffix}"
    path.write_bytes(b"previous export")
    with pytest.raises(ContractError, match="differ by action"):
        logger.export(path, metrics=["gain", "loss"], window=10, now=20, missing="drop")
    assert path.read_bytes() == b"previous export"
    logger.close()


def test_drop_compares_rates_only_for_mature_decisions(tmp_path, caplog):
    logger = DecisionLogger(tmp_path)
    for action, n in (("a", 2), ("b", 4)):
        for i in range(n):
            key = logger.log_decision(action, 0.5, at=0)
            if i % 2:
                logger.log_outcome(key, {"gain": 1}, at=1)
    logger.log_decision("b", 0.5, at=19)
    result = logger.export(tmp_path / "r.csv", metrics=["gain"], window=10, now=20, missing="drop")
    assert (result.immature, result.dropped_missing, result.rows) == (1, 3, 3)
    assert "selective losses" in caplog.text
    logger.close()


@pytest.mark.parametrize(("rule", "expected"), [("first", 2), ("last", 1), ("max", 5), ("sum", 8)])
def test_duplicate_rules(tmp_path, rule, expected):
    logger = DecisionLogger(tmp_path)
    logger.log_decision("none", 0.5, decision_id="a")
    logger.log_decision("none", 0.5, decision_id="a")
    for at, value in [(3, 1), (1, 2), (2, 5)]:
        logger.log_outcome("a", {"v": value}, at=at)
    with pytest.raises(ContractError, match="different values"):
        _export(logger, tmp_path / "o.csv", metrics=["v"])
    report = _export(logger, tmp_path / "o.csv", metrics=["v"], duplicates=rule)
    assert pacsv.read_csv(report.path)["v"].to_pylist() == [expected]
    assert (report.duplicate_decisions, report.duplicate_outcomes) == (1, 2)
    logger.close()


def test_identical_repeats_are_harmless_and_conflicting_decisions_are_not(tmp_path):
    logger = DecisionLogger(tmp_path)
    logger.log_decision("none", 0.5, decision_id="a")
    logger.log_outcome("a", {"v": 1})
    logger.log_outcome("a", {"v": 1})
    assert _export(logger, tmp_path / "o.csv", metrics=["v"]).duplicate_outcomes == 1
    logger.log_decision("bundle", 0.5, decision_id="a")
    with pytest.raises(ContractError, match="logged twice"):
        _export(logger, tmp_path / "o.csv", metrics=["v"])
    logger.close()


@pytest.mark.parametrize(
    "call",
    [
        lambda log: log.log_decision("a", 0),
        lambda log: log.log_decision("a", 1.01),
        lambda log: log.log_decision("a", float("nan")),
        lambda log: log.log_decision("a", True if False else "0.5"),
        lambda log: log.log_decision("", 0.5),
        lambda log: log.log_decision("a", 0.5, {"x": None}),
        lambda log: log.log_decision("a", 0.5, {"x": float("inf")}),
        lambda log: log.log_decision("a", 0.5, unit="\ud800"),
        lambda log: log.log_outcome("d", {}),
        lambda log: log.log_outcome("d", {"v": float("nan")}),
    ],
)
def test_bad_records_are_refused_at_once(tmp_path, call):
    with DecisionLogger(tmp_path) as logger, pytest.raises(ContractError):
        call(logger)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("first", "second", "message"),
    [
        ({"x": 1}, {"y": 1}, "same features"),
        ({"x": 1}, {"x": "one"}, "sometimes text"),
        ({"x": ""}, {"x": "SE"}, "CSV cannot hold"),
        ({"propensity": 1}, {"propensity": 1}, "collide"),
    ],
)
def test_logs_that_would_not_load_are_refused(tmp_path, first, second, message):
    with DecisionLogger(tmp_path) as logger:
        logger.log_decision("none", 0.5, first)
        logger.log_decision("none", 0.5, second)
        with pytest.raises(ContractError, match=message):
            _export(logger, tmp_path / "o.csv", metrics=["v"], missing={"v": 0})
    assert not (tmp_path / "o.csv").exists()


def test_candidate_must_be_probabilities_over_the_logged_actions(tmp_path):
    with DecisionLogger(tmp_path / "l") as logger:
        _fill(logger, 6)
        path = _export(logger, tmp_path / "log.csv").path
    for actions, fn, message in [
        (ACTIONS, lambda f: [1, 2, 3], "sum to 1"),
        (ACTIONS, lambda f: {"other": 1}, "unknown actions"),
        (["none", "discount"], lambda f: [0.5, 0.5], "not in `actions`"),
    ]:
        with pytest.raises(ContractError, match=message):
            write_candidate(path, tmp_path / "c.csv", actions, fn, features=["x0"])
    with pytest.raises(ContractError, match="missing columns"):
        write_candidate(path, tmp_path / "c.csv", ACTIONS, lambda f: [1, 0, 0], features=["nope"])
    assert not (tmp_path / "c.csv").exists()


# ------------------------------------------------------------------------------------- assign


def test_assign_split_monotonicity_and_independent_salts():
    units = [f"user-{i}" for i in range(40_000)]
    previous: set[str] = set()
    for share in (0.0, 0.01, 0.05, 0.25, 0.5, 1.0):
        chosen = {u for u in units if assign(u, "rollout-1", share) == "candidate"}
        assert previous <= chosen
        assert abs(len(chosen) / len(units) - share) <= 5 * np.sqrt(
            share * (1 - share) / len(units)
        )
        previous = chosen
    a = np.array([assign(u, "rollout-1", 0.2) == "candidate" for u in units])
    b = np.array([assign(u, "rollout-2", 0.2) == "candidate" for u in units])
    assert abs((a & b).mean() - 0.04) < 5 * np.sqrt(0.04 * 0.96 / len(units))


def test_assign_is_stable_and_validated():
    # Fixed answers: changing the hash would reshuffle every live rollout.
    got = "".join(assign(f"u{i}", "s", 0.5)[1] for i in range(8))
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from hindsight.sdk import assign;"
            "print(''.join(assign(f'u{i}','s',0.5)[1] for i in range(8)))",
        ],
        capture_output=True,
        text=True,
        env={**__import__("os").environ, "PYTHONPATH": SRC, "PYTHONHASHSEED": "7"},
        check=True,
        timeout=30,
    )
    assert child.stdout.strip() == got
    for bad in [("u", "s", 1.1), ("u", "s", -0.1), ("", "s", 0.5), (1, "s", 0.5)]:
        with pytest.raises(ContractError):
            assign(*bad)


# ----------------------------------------------------------------------------------- reporter

KEY = "hsk_abc123_SuperSecretValue"


class Server:
    def __init__(self) -> None:
        self.decision_counts = False
        self.stage, self.state = 0, "running"
        self.metrics = ["converted", "complained"]
        self.posts: list[bytes] = []
        self.gets = 0
        self.auth: list[str | None] = []
        self.faults: list[object] = []  # consumed by POSTs: a status code, "drop" or "slow"
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: object) -> None:
                pass

            def _reply(self, status: int, body: object, headers: dict[str, str] | None = None):
                data = json.dumps(body).encode()
                self.send_response(status)
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _view(self) -> dict[str, object]:
                return {
                    **({"decision_counts": True} if owner.decision_counts else {}),
                    "state": owner.state,
                    "stage": owner.stage,
                    "traffic_share": 0.01,
                    "metrics": [{"name": m} for m in owner.metrics],
                    "decision": {"action": "hold"},
                }

            def do_GET(self) -> None:
                owner.gets += 1
                owner.auth.append(self.headers.get("Authorization"))
                self._reply(200, self._view())

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                owner.posts.append(body)
                fault = owner.faults.pop(0) if owner.faults else None
                if fault == "drop":  # applied, but the answer never arrives
                    self.close_connection = True
                elif fault == "slow":
                    time.sleep(2.5)  # longer than the reporter waits
                    self.close_connection = True
                elif fault == 302:
                    self._reply(302, {}, {"Location": "/elsewhere"})
                elif isinstance(fault, int):
                    # a careless server that echoes the credential
                    self._reply(fault, {"detail": f"bad {self.headers.get('Authorization')}"})
                else:
                    self._reply(200, self._view())

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"
        self.thread = threading.Thread(target=self.http.serve_forever, args=(0.05,))
        self.thread.start()

    def close(self) -> None:
        self.http.shutdown()
        self.http.server_close()
        self.thread.join()


@pytest.fixture
def server():
    instance = Server()
    yield instance
    instance.close()


def _reporter(server, **kw):
    options = {"window": 0, "key": KEY, "backoff": 0, "timeout": 2}
    return RolloutReporter(server.url, "r1", ["complained", "converted"], **{**options, **kw})


def test_live_decisions_and_missing_outcomes_survive_retries(server):
    server.decision_counts = True
    server.faults = ["drop"]
    reporter = _reporter(server)
    for u in ("x", "x", "y"):
        reporter.expose(u, "candidate")
    reporter.add("x", {"converted": 2, "complained": 1})
    reporter.add("x", {"converted": 1, "complained": 0})
    reporter.add("y", {"converted": 1, "complained": 2})
    reporter.expose("z", "control")
    reporter.flush()
    assert server.posts[0] == server.posts[1]
    data = json.loads(server.posts[0])
    assert data["candidate"] == {
        "assigned": 2,
        "count": 2,
        "decisions": 3,
        "decision_squares": 5,
        "decision_products": [7, 4],
        "reported": 3,
        "total": [4, 3],
        "total_squares": [10, 5],
    }
    assert data["control"]["reported"] == 0
    assert data["control"]["assigned"] == data["control"]["decisions"] == 1


@pytest.mark.parametrize("problem", ["partial", "overcount", "switched"])
def test_ambiguous_units_still_report_harm_without_claiming_coverage(server, problem):
    server.decision_counts = True
    reporter = _reporter(server)
    reporter.expose("x", "candidate")
    if problem == "switched":
        reporter.expose("x", "control")
    if problem != "partial":
        reporter.add("x", {"converted": 0, "complained": 0})
    reporter.add(
        "x", {"complained": 1} if problem == "partial" else {"converted": 0, "complained": 1}
    )
    reporter.flush()
    data = json.loads(server.posts[0])
    assert data["candidate"]["total"] == [0, 1]
    assert data["candidate"]["reported"] == 0
    assert data["candidate"]["assigned"] == 1
    assert data["control"]["decision_products"] == [0, 0]


def test_reporter_totals_are_per_unit_and_in_server_order(server):
    reporter = _reporter(server)
    for unit, arm in [("a", "candidate"), ("b", "candidate"), ("c", "control")]:
        reporter.expose(unit, arm)
    reporter.add("a", {"converted": 1})
    reporter.add("a", {"converted": 2, "complained": 1})
    reporter.add("stranger", {"converted": 1})
    result = reporter.flush()
    assert (result.sent_candidate, result.sent_control, result.decision) == (2, 1, "hold")
    body = json.loads(server.posts[0])
    assert body["stage"] == 0 and body["key"]
    assert body["candidate"] == {"count": 2, "total": [3, 1], "total_squares": [9, 1]}
    assert body["control"] == {"count": 1, "total": [0, 0], "total_squares": [0, 0]}
    assert server.auth == [f"Bearer {KEY}"]
    reporter.expose("a", "candidate")  # already counted
    reporter.flush()
    assert len(server.posts) == 1
    assert reporter.ignored == 2


@pytest.mark.parametrize("fault", [503, 429, "drop", "slow"])
def test_retries_resend_the_same_bytes(server, fault):
    server.faults = [fault]
    reporter = _reporter(server)
    reporter.expose("a", "candidate")
    assert reporter.flush().sent_candidate == 1
    assert len(server.posts) == 2
    assert server.posts[0] == server.posts[1]


def test_outage_then_recovery_keeps_key_and_hides_secret(server, caplog):
    server.faults = [503] * 2
    reporter = _reporter(server, retries=1)
    reporter.expose("a", "control")
    with pytest.raises(ReportError) as error:
        reporter.flush()
    assert error.value.status == 503
    for text in (str(error.value), repr(error.value), repr(reporter), caplog.text):
        assert "SuperSecret" not in text
    assert error.value.__context__ is None
    reporter.expose("b", "control")
    assert reporter.flush().sent_control == 2
    assert server.posts[2] == server.posts[0]
    assert json.loads(server.posts[3])["key"] != json.loads(server.posts[0])["key"]


@pytest.mark.parametrize("status", [401, 302])
def test_refusals_are_not_retried_or_redirected(server, status):
    server.faults = [status]
    reporter = _reporter(server)
    reporter.expose("a", "control")
    with pytest.raises(ReportError) as error:
        reporter.flush()
    assert error.value.status == status
    assert "SuperSecret" not in str(error.value)
    assert len(server.posts) == 1
    assert server.gets == 1


def test_window_stage_change_and_stopped_rollout(server):
    reporter = _reporter(server, window=3600)
    reporter.expose("a", "control")
    assert reporter.flush().pending == 1
    server.stage = 1
    result = reporter.flush()
    assert (result.discarded, result.pending, server.posts) == (1, 0, [])
    server.state = "rolled_back"
    reporter.expose("b", "control")
    assert reporter.flush().discarded == 1
    assert server.posts == []


def test_conflict_discards_and_switching_arm_is_not_counted(server):
    reporter = _reporter(server)
    reporter.expose("switcher", "control")
    reporter.expose("switcher", "candidate")
    assert reporter.flush().sent_control == 0
    server.faults = [409]
    reporter.expose("a", "control")
    with pytest.raises(ReportError):
        reporter.flush()
    after = reporter.flush()
    assert (after.sent_control, after.discarded) == (0, 1)
    assert reporter.flush().discarded == 0
    assert len(server.posts) == 1


@pytest.mark.parametrize("status", [400, 413, 422])
def test_a_refused_report_does_not_hold_up_the_next_one(server, status):
    """Up to 2.9.0 the same sums were sent again for ever, and nothing after them."""
    reporter = _reporter(server, window=0)
    server.faults = [status]
    reporter.expose("a", "control")
    with pytest.raises(ReportError):
        reporter.flush()
    reporter.expose("b", "candidate")
    reporter.expose("c", "candidate")
    after = reporter.flush()
    assert (after.sent_candidate, after.sent_control, after.discarded) == (2, 0, 1)
    assert reporter.flush().discarded == 0


def test_unreachable_server_and_timeouts(server):
    reporter = _reporter(server, retries=0)
    reporter._url = "http://127.0.0.1:1/api/rollouts/r1"
    with pytest.raises(ReportError, match="request failed"):
        reporter.flush()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"key": "hsk_a_b\r\nX: y"},
        {"base_url": "http://example.com"},
        {"base_url": "file:///etc/passwd"},
        {"base_url": "https://user:pw@example.com"},
        {"metrics": []},
        {"window": -1},
    ],
)
def test_reporter_settings_are_checked(kwargs):
    options = {
        "base_url": "https://example.com",
        "rollout_id": "r",
        "metrics": ["m"],
        "window": 0,
        "key": KEY,
        **kwargs,
    }
    with pytest.raises(ContractError) as error:
        RolloutReporter(**options)
    assert "hsk_a_b" not in str(error.value)


def test_metric_mismatch(server):
    server.metrics = ["other"]
    with pytest.raises(ContractError, match="measures"):
        _reporter(server).flush()
