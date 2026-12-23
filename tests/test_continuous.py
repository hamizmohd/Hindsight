import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from choices_calibration import Prices, policy, prices_run

from hindsight import continuous
from hindsight.continuous import NumberBatch, bandwidth_for, evaluate_continuous, kernel_weights
from hindsight.errors import ContractError

LOG = ["decision_id", "action", "propensity", "converted"]
CAND = ["decision_id", "action"]


def data(n=8000, seed=0):
    batch = Prices("inside").batch(n, seed)
    logs = [[f"d{i}", float(batch.action[i]), 0.1, int(batch.outcomes[i, 0])] for i in range(n)]
    cands = [[f"d{i}", float(batch.chosen[i])] for i in range(n)]
    return logs, cands


def write(tmp_path, logs, cands, log_header=LOG, cand_header=CAND):
    paths = tmp_path / "log.csv", tmp_path / "cand.csv"
    for path, header, body in zip(paths, (log_header, cand_header), (logs, cands), strict=True):
        with path.open("w", newline="") as handle:
            csv.writer(handle).writerows([header, *body])
    return paths


@pytest.mark.parametrize("chosen", [0.0, 0.1, 5.0, 9.95, 10.0])
def test_kernel_integrates_to_one_without_first_order_bias(chosen):
    a = np.linspace(0, 10, 200_001)
    ones = np.ones_like(a)
    batch = NumberBatch(a, ones, chosen * ones, a[:, None], a.astype(np.uint64))

    w = kernel_weights(batch, 0.5, 0.0, 10.0) * (a[1] - a[0])
    w[[0, -1]] /= 2  # trapezium rule

    assert w.sum() == pytest.approx(1, abs=1e-3)
    assert w @ a == pytest.approx(chosen, abs=1e-3)


def test_bandwidth_depends_only_on_spread_and_count():
    assert bandwidth_for(2.0, 10_000) == pytest.approx(0.3)


@pytest.mark.parametrize(("kind", "n"), [("inside", 10_000), ("edge", 120_000)])
def test_boundary_error_coverage_and_power(kind, n):
    world = Prices(kind)
    truth = world.truth()
    trials = 80 if kind == "inside" else 20
    approved = covered = 0
    for seed in range(trials):
        report = prices_run(world, n, seed, truth)
        effect = report["metrics"][0]["dr"]
        approved += report["verdict"] == "approve"
        covered += effect["low"] <= truth <= effect["high"]

    assert approved / trials <= 0.1  # 5% plus simulation noise
    assert covered / trials >= 0.8
    assert prices_run(world, n, 1, 0.0)["verdict"] == "approve"


def test_choices_the_old_system_never_made_are_refused():
    report = prices_run(Prices("gap"), 5000, 0, 0.0)

    assert report["verdict"] == "insufficient_evidence"


def test_a_jump_next_to_the_candidate_is_not_detected():
    # Documented limit: smoothing reports no harm where conversion really falls by 20 points.
    world = Prices("jump")

    report = prices_run(world, 20_000, 0, world.truth())

    assert report["verdict"] == "approve"


def test_verdict_that_depends_on_the_bandwidth_is_refused(monkeypatch):
    # Demand is a narrow spike at the candidate's value: wider kernels flatten it away.
    rng = np.random.default_rng(0)
    n = 40_000
    a = rng.uniform(0, 10, n)
    y = (rng.random(n) < 0.3 + 0.6 * (np.abs(a - 5) < 0.3) - 0.25 * (np.abs(a - 5) < 0.9)).astype(
        float
    )
    batch = NumberBatch(
        a,
        np.full(n, 0.1),
        np.full(n, 5.0),
        y[:, None],
        np.arange(n, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15),
    )

    report = continuous.judge_numbers([batch], policy(0.05), bandwidth=0.5, low=0.0, high=10.0)

    check = next(c for c in report["checks"] if c["name"] == "Bandwidth does not decide")
    assert not check["passed"] and report["verdict"] == "insufficient_evidence"
    shown = report["diagnostics"]["bandwidth"]["estimates"]
    assert [e["bandwidth"] for e in shown] == [0.25, 0.5, 1.0]


def test_files_end_to_end_in_small_batches(tmp_path, monkeypatch):
    logs, cands = data()
    paths = write(tmp_path, logs, cands)
    whole = evaluate_continuous(*paths, policy(0.0), bounds=(0, 10))
    monkeypatch.setattr(continuous, "ROWS", 300)

    pieces = evaluate_continuous(*paths, policy(0.0), bounds=(0, 10))

    assert pieces["metrics"][0]["dr"] == pytest.approx(whole["metrics"][0]["dr"])
    assert whole["verdict"] == "approve" and whole["kind"] == "continuous"
    assert "smoothly" in whole["assumption"] and whole["sensitivity"] is None
    assert evaluate_continuous(*paths, policy(0.0))["verdict"] == "approve"
    with pytest.raises(ContractError, match=r"row \d+ is outside the given bounds"):
        evaluate_continuous(*paths, policy(), bounds=(2, 8))


@pytest.mark.parametrize(
    ("file", "column", "value"),
    [
        ("log", 0, ""),
        ("log", 1, "inf"),
        ("log", 2, 0),
        ("log", 2, -1),
        ("log", 3, ""),
        ("cand", 0, "other"),
        ("cand", 1, "nan"),
    ],
)
def test_bad_rows_name_their_row(tmp_path, file, column, value):
    logs, cands = data(20)
    (logs if file == "log" else cands)[4][column] = value

    with pytest.raises(ContractError, match="row 5"):
        evaluate_continuous(*write(tmp_path, logs, cands), policy())


def test_file_level_errors(tmp_path):
    logs, cands = data(20)
    with pytest.raises(ContractError, match="different row counts"):
        evaluate_continuous(*write(tmp_path, logs, cands[:-1]), policy())
    with pytest.raises(ContractError, match="empty"):
        evaluate_continuous(*write(tmp_path, [], []), policy())
    with pytest.raises(ContractError, match="missing columns: action"):
        evaluate_continuous(
            *write(tmp_path, logs, [r[:1] for r in cands], cand_header=CAND[:1]), policy()
        )
    repeated = [[*r] for r in logs], [[*r] for r in cands]
    repeated[0][7][0] = repeated[1][7][0] = "d0"
    with pytest.raises(ContractError, match="repeats a decision id at row 8"):
        evaluate_continuous(*write(tmp_path, *repeated), policy())
    same = [[r[0], 5.0, *r[2:]] for r in logs]
    with pytest.raises(ContractError, match="same"):
        evaluate_continuous(*write(tmp_path, same, cands), policy())
