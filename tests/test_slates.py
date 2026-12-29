import csv
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from choices_calibration import Slates, policy, slates_run

from hindsight import service, slates
from hindsight.data import hash_ints
from hindsight.errors import ContractError
from hindsight.slates import SlateBatch, evaluate_slates, judge_slates, log_fingerprint

LOG = ["decision_id", "position", "item", "propensity", "converted"]
CAND = ["decision_id", "position", "item", "probability"]


def rows(n=1500, length=3, seed=0):
    rng = np.random.default_rng(seed)
    logs, cands = [], []
    for d in range(n):
        for p in range(1, length + 1):
            item = f"i{rng.integers(4)}"
            logs.append([f"d{d}", p, item, 0.25, int(rng.random() < 0.3)])
            cands.append([f"d{d}", p, item, 0.25])
    return logs, cands


def write(tmp_path, logs, cands, log_header=LOG, cand_header=CAND):
    paths = tmp_path / "log.csv", tmp_path / "cand.csv"
    for path, header, body in zip(paths, (log_header, cand_header), (logs, cands), strict=True):
        with path.open("w", newline="") as handle:
            csv.writer(handle).writerows([header, *body])
    return paths


def study(world, trials, n=4000, probabilities=""):
    """False approvals and coverage with the requirement set to the truth."""
    approved = covered = 0
    for seed in range(trials):
        report = slates_run(world, n, seed, world.truth, probabilities)
        effect = report["metrics"][0]["dr"]
        approved += report["verdict"] == "approve"
        covered += effect["low"] <= world.truth <= effect["high"]
    return approved / trials, covered / trials


@pytest.mark.parametrize("kind", ["position", "list"])
def test_boundary_error_coverage_and_power(kind):
    world = Slates(kind)

    false, covered = study(world, 150)

    assert false <= 0.09  # 5% plus simulation noise
    assert 0.84 <= covered <= 0.96
    assert slates_run(world, 8000, 1, 0.0)["verdict"] == "approve"


def test_broken_item_position_assumption_is_not_detected():
    # Documented limit: items that compete make the answer confidently wrong.
    false, covered = study(Slates("rivals"), 10, n=8000)

    assert false == 1.0 and covered == 0.0


def test_marginal_probabilities_for_whole_list_outcomes_are_refused():
    world = Slates("list")

    report = slates_run(world, 8000, 0, 0.0, probabilities="marginal")

    assert report["verdict"] == "insufficient_evidence"
    assert not next(c for c in report["checks"] if c["name"] == "Weights balance")["passed"]


def test_choices_the_log_rarely_or_never_made_are_refused():
    n = 4000
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (n, 1, 1)).astype(float)
    here, unit = np.ones((n, 1), bool), hash_ints(np.arange(n))
    rare = np.where(rng.random((n, 1)) < 0.01, 100.0, 0.0)  # propensity 0.01: overlap is tiny
    thin = judge_slates([SlateBatch(rare, y, here, unit)], policy(-1.0))
    # Propensity 1 and a candidate that would sometimes do otherwise: never possible in the log.
    forced = judge_slates([SlateBatch(here * 1.0, y, here, unit, forced=400.0)], policy(-1.0))

    for report, name in ((thin, "Enough overlap"), (forced, "Candidate actions were tried")):
        assert report["verdict"] == "insufficient_evidence"
        assert not next(c for c in report["checks"] if c["name"] == name)["passed"]


def test_files_end_to_end_across_batch_boundaries_and_formats(tmp_path, monkeypatch):
    logs, cands = rows()
    paths = write(tmp_path, logs, cands)
    whole = evaluate_slates(*paths, policy(-0.2))
    monkeypatch.setattr(slates, "ROWS", 7)  # lists now straddle batches

    pieces = evaluate_slates(*paths, policy(-0.2))

    assert pieces["metrics"] == whole["metrics"]
    assert whole["verdict"] == "approve" and whole["kind"] == "slates"
    assert "other items" in whole["assumption"]
    assert whole["diagnostics"]["decisions"] == 1500
    assert whole["metrics"][0]["logged_mean"] == pytest.approx(sum(r[4] for r in logs) / 1500)
    parquet = tmp_path / "log.parquet"
    pq.write_table(
        pa.table(dict(zip(LOG, map(list, zip(*logs, strict=True)), strict=True))), parquet
    )
    assert evaluate_slates(parquet, paths[1], policy(-0.2))["metrics"] == whole["metrics"]
    assert log_fingerprint(parquet, policy()) == log_fingerprint(paths[0], policy())


def test_lists_of_different_lengths(tmp_path):
    logs, cands = rows()
    keep = [i for i, r in enumerate(logs) if r[1] == 1 or int(r[0][1:]) % 2]
    paths = write(tmp_path, [logs[i] for i in keep], [cands[i] for i in keep])

    report = evaluate_slates(*paths, policy(-0.2))

    assert report["diagnostics"]["decisions"] == 1500
    assert report["metrics"][0]["dr"]["estimate"] == pytest.approx(0.0, abs=1e-9)


def test_recording_level_must_match(tmp_path):
    logs, cands = rows()
    for r in logs:
        r[4] = int(r[0][1:]) % 3 == 0  # one value per list, repeated
        r[4] = int(r[4])
    paths = write(tmp_path, logs, cands)

    with pytest.raises(ContractError, match="whole-list"):
        evaluate_slates(*paths, policy())
    assert evaluate_slates(*paths, policy(-0.2), outcomes="list")["verdict"] == "approve"

    logs[4][4] = 1 - logs[4][4]
    with pytest.raises(ContractError, match="row 5"):
        evaluate_slates(*write(tmp_path, logs, cands), policy(), outcomes="list")
    with pytest.raises(ContractError, match="outcomes"):
        evaluate_slates(*paths, policy(), outcomes="both")


@pytest.mark.parametrize(
    ("file", "row", "column", "value", "message"),
    [
        ("log", 4, 0, "", "row 5"),
        ("log", 4, 1, 9, "row 5"),
        ("log", 4, 1, 1.5, "row 5"),
        ("log", 4, 1, "", "row 5"),
        ("log", 4, 2, "", "row 5"),
        ("log", 4, 3, 0, "row 5"),
        ("log", 4, 3, 1.5, "row 5"),
        ("log", 4, 4, "nan", "row 5"),
        ("cand", 4, 0, "other", "row 5"),
        ("cand", 4, 1, 3, "row 5"),
        ("cand", 4, 2, "i9", "row 5"),
        ("cand", 4, 3, -0.1, "row 5"),
        ("cand", 4, 3, "", "row 5"),
    ],
)
def test_bad_rows_name_their_row(tmp_path, file, row, column, value, message):
    logs, cands = rows(20)
    (logs if file == "log" else cands)[row][column] = value

    with pytest.raises(ContractError, match=message):
        evaluate_slates(*write(tmp_path, logs, cands), policy())


@pytest.mark.parametrize("batch_rows", [16_384, 4])
def test_repeated_decision_id_names_its_row(tmp_path, monkeypatch, batch_rows):
    monkeypatch.setattr(slates, "ROWS", batch_rows)
    logs, cands = rows(20)
    for body in (logs, cands):
        for r in body[30:33]:
            r[0] = "d0"

    with pytest.raises(ContractError, match="repeats a decision id at row 31"):
        evaluate_slates(*write(tmp_path, logs, cands), policy())


def test_file_level_errors(tmp_path):
    logs, cands = rows(20)
    with pytest.raises(ContractError, match="different row counts"):
        evaluate_slates(*write(tmp_path, logs, cands[:-1]), policy())
    with pytest.raises(ContractError, match="empty"):
        evaluate_slates(*write(tmp_path, [], []), policy())
    with pytest.raises(ContractError, match="missing columns: converted"):
        evaluate_slates(
            *write(tmp_path, [r[:4] for r in logs], cands, log_header=LOG[:4]), policy()
        )
    with pytest.raises(ContractError, match="probability"):
        evaluate_slates(
            *write(tmp_path, logs, [r[:3] for r in cands], cand_header=CAND[:3]), policy()
        )


def test_cluster_must_not_change_inside_a_list(tmp_path):
    logs, cands = rows(20)
    for r in logs:
        r.append("u" + r[0])
    logs[4][5] = "someone else"
    clustered = policy().model_copy(
        update={"columns": policy().columns.model_copy(update={"cluster": "user"})}
    )

    with pytest.raises(ContractError, match="row 5"):
        evaluate_slates(*write(tmp_path, logs, cands, log_header=[*LOG, "user"]), clustered)


@pytest.mark.parametrize(("outcomes", "results"), [("position", 10), ("list", 1)])
def test_a_list_can_fail_at_every_position(outcomes, results):
    """A rollout must expect as many failures of one user as a list has positions."""
    rng, n = np.random.default_rng(0), 2000
    failed = (rng.random((n, 10)) < 0.01).astype(float)
    report = judge_slates(
        [
            SlateBatch(
                np.ones((n, 10)),
                failed[:, :, None],
                np.ones((n, 10), bool),
                hash_ints(np.arange(n)),
            )
        ],
        policy(),
        outcomes=outcomes,
    )
    assert report["diagnostics"]["results_per_decision"] == results
    assert service._events_per_unit(1.0, report) == results
    assert service._events_per_unit(3.0, report) == 3 * results
