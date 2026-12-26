"""Each of these once let a problem look like success."""

import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from hindsight.cli import main
from hindsight.demo import write_demo
from hindsight.errors import ContractError
from hindsight.improve import load_scorer
from hindsight.sdk import DecisionLogger, write_candidate
from hindsight.service import execute, prepare
from hindsight.store import Store


def paths(folder, scenario="better", n=6000, fmt="parquet"):
    logs, candidate, policy = write_demo(scenario, folder, n, fmt)
    return logs, candidate, policy


@pytest.mark.parametrize("origin", ["cli", "improve"])
def test_a_starting_server_leaves_command_line_runs_alone(tmp_path, origin):
    logs, candidate, policy = paths(tmp_path / "in")
    store = Store(tmp_path / "s.db")
    job = prepare(store, logs, candidate, policy.read_text(encoding="utf-8"), origin)
    store.join()
    store.fail_interrupted()
    report = execute(store, job)
    assert store.get(job.run)["verdict"] == report["verdict"]


def test_a_verdict_that_was_not_recorded_is_an_error(tmp_path):
    logs, candidate, policy = paths(tmp_path / "in")
    store = Store(tmp_path / "s.db")
    job = prepare(store, logs, candidate, policy.read_text(encoding="utf-8"), "cli")
    store.fail(job.run, "closed elsewhere")
    with pytest.raises(ContractError, match="closed before it finished"):
        execute(store, job)


def test_a_failed_run_removes_the_earlier_report(tmp_path):
    logs, candidate, policy = paths(tmp_path / "in", fmt="csv", n=20_000)
    report = tmp_path / "r.html"
    args = ["evaluate", "--logs", str(logs), "--policy", str(policy), "--db", str(tmp_path / "s")]
    args += ["--report", str(report), "--candidate"]
    assert main([*args, str(candidate)]) == 0
    assert "APPROVE" in report.read_text(encoding="utf-8")
    lines = candidate.read_text(encoding="utf-8").splitlines(keepends=True)
    candidate.write_text("".join(lines[:50]), encoding="utf-8")
    assert main([*args, str(candidate)]) == 3
    assert not report.exists()


def test_na_is_a_group_of_its_own(tmp_path):
    logs, candidate, policy = paths(tmp_path / "in", fmt="csv")
    text = logs.read_text(encoding="utf-8").replace('"GB"', '"NA"')
    assert '"NA"' in text
    logs.write_text(text, encoding="utf-8")
    store = Store(tmp_path / "s.db")
    job = prepare(store, logs, candidate, policy.read_text(encoding="utf-8"), "cli")
    countries = {g["value"] for g in execute(store, job)["segments"] if g["column"] == "country"}
    assert "NA" in countries and "(missing)" not in countries


def log_some(folder, codes, metric="converted"):
    logger = DecisionLogger(folder)
    for i, code in enumerate(codes):
        d = logger.log_decision("a" if i % 2 else "b", 0.5, {"zip": code}, at=1000.0 + i)
        logger.log_outcome(d, {"converted": i % 2, metric: 1}, at=1001.0 + i)
    return logger


@pytest.mark.parametrize("codes", [("007", "010"), ("2024-01-01", "2024-01-02"), ("true", "false")])
def test_text_that_csv_would_retype_is_refused(tmp_path, codes):
    logger = log_some(tmp_path / "d", codes * 5)
    options = {"window": 10, "missing": "drop", "now": 9999.0}
    with pytest.raises(ContractError, match="different inputs"):
        logger.export(tmp_path / "l.csv", metrics=["converted"], **options)
    logger.export(tmp_path / "l.parquet", metrics=["converted"], **options)
    seen = []

    def model(features):
        seen.append(features["zip"])
        return {"a": 1.0}

    write_candidate(
        tmp_path / "l.parquet", tmp_path / "c.parquet", ["a", "b"], model, features=["zip"]
    )
    assert set(seen) == set(codes)


def test_na_survives_a_trip_through_csv(tmp_path):
    logger = log_some(tmp_path / "d", ("NA", "GB") * 5)
    logger.export(tmp_path / "l.csv", metrics=["converted"], window=10, missing="drop", now=9999.0)
    seen = []

    def model(features):
        seen.append(features["zip"])
        return {"a": 1.0}

    write_candidate(tmp_path / "l.csv", tmp_path / "c.csv", ["a", "b"], model, features=["zip"])
    assert set(seen) == {"NA", "GB"}


def test_a_misspelt_outcome_is_reported(tmp_path, caplog):
    logger = log_some(tmp_path / "d", ("x", "y") * 5, metric="complaint")
    done = logger.export(
        tmp_path / "l.parquet",
        metrics=["converted", "complained"],
        window=10,
        missing={"complained": 0},
        now=9999.0,
    )
    assert done.ignored_metrics == {"complaint": 10}
    assert "complaint" in caplog.text


def test_a_blocked_suggestion_cannot_be_loaded_by_mistake(tmp_path):
    saved = {
        "format": "hindsight-policy/1",
        "verdict": "block",
        "actions": ["a", "b"],
        "features": ["x"],
        "shift": [0.0],
        "scale": [1.0],
        "weights": np.zeros((2, 2)).tolist(),
        "mix": 0.5,
    }
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(saved), encoding="utf-8")

    def live(_):
        return {"a": 0.5, "b": 0.5}

    with pytest.raises(ContractError, match="gate said block"):
        load_scorer(path, live)
    assert load_scorer(path, live, allow_unapproved=True)({"x": 1.0}) == {"a": 0.5, "b": 0.5}


def test_a_later_failure_leaves_no_old_suggestion(tmp_path):
    from hindsight.config import load_policy
    from hindsight.improve import improve

    logs, candidate, policy = paths(tmp_path / "in")
    out = tmp_path / "out"
    out.mkdir()
    (out / "policy.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ContractError, match="disagree"):  # not the live system's probabilities
        improve(logs, candidate, load_policy(policy), out)
    assert not (out / "policy.json").exists()
    assert pq.read_metadata(logs).num_rows == 6000  # the inputs are untouched
