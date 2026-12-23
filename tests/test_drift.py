import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hindsight.config import parse_policy
from hindsight.data import hash_ints
from hindsight.drift import ContextBatch, TemporalDrift, compare_contexts, compare_streams
from hindsight.errors import ContractError

ROWS = 20_000


def run_time(
    mean: np.ndarray,
    *,
    sign: float = 1.0,
    need: float = 0.0,
    batch: int = 3000,
    unit: np.ndarray | None = None,
    noise: np.ndarray | None = None,
):
    n = len(mean)
    rng = np.random.default_rng(1)
    diff = sign * (mean + (rng.normal(0, 0.5, n) if noise is None else noise))
    ids = np.arange(n) if unit is None else unit
    bucket = (hash_ints(ids) % np.uint64(200)).astype(np.int64)
    acc = TemporalDrift(["m"], [sign], [need])
    for s in range(0, n, batch):
        acc.add(
            bucket[s : s + batch], np.ones(len(bucket[s : s + batch])), diff[s : s + batch, None]
        )
    return acc.result()


def step(before: float, after: float, at: float = 0.75) -> np.ndarray:
    return np.where(np.arange(ROWS) < at * ROWS, before, after)


def test_steady_gain_is_stable() -> None:
    report = run_time(np.full(ROWS, 0.05))
    assert report.status == "stable"
    assert report.decisions == ROWS
    assert report.metrics[0].overall == pytest.approx(0.05, abs=0.01)


def test_vanished_gain_is_flagged_despite_large_average() -> None:
    found = run_time(step(0.1, 0.0)).metrics[0]
    assert found.outcome == "gone"
    assert found.overall > 0.06
    assert abs(found.recent) < 0.03
    assert found.drop_low > 0.05
    assert "Do not ship" in found.finding


def test_partly_lost_gain_is_faded() -> None:
    assert run_time(step(0.2, 0.07)).status == "faded"


def test_growing_gain_is_not_a_decline() -> None:
    assert run_time(step(0.05, 0.2)).status in ("stable", "varies")


def test_bump_in_the_middle_only_varies() -> None:
    mean = np.full(ROWS, 0.05)
    mean[ROWS // 4 : ROWS // 2] = 0.14
    assert run_time(mean).status == "varies"


def test_decreasing_metrics_are_signed() -> None:
    assert run_time(step(0.1, 0.0), sign=-1.0).status == "gone"


def test_batch_size_does_not_change_the_result() -> None:
    a = run_time(step(0.1, 0.0), batch=17)
    b = run_time(step(0.1, 0.0), batch=ROWS)
    assert a.metrics[0].recent == pytest.approx(b.metrics[0].recent)
    assert [x.last_row for x in a.metrics[0].blocks] == [x.last_row for x in b.metrics[0].blocks]


def test_blocks_cover_the_log_evenly() -> None:
    blocks = run_time(np.zeros(ROWS)).metrics[0].blocks
    assert blocks[0].first_row == 1
    assert blocks[-1].last_row == ROWS
    sizes = [b.last_row - b.first_row + 1 for b in blocks]
    assert min(sizes) > 0.9 * ROWS / 8 and max(sizes) < 1.1 * ROWS / 8
    assert all(b.effective_sample == pytest.approx(s) for b, s in zip(blocks, sizes, strict=True))


def test_repeat_users_widen_the_uncertainty() -> None:
    rng = np.random.default_rng(3)
    unit = np.arange(ROWS) // 100  # 200 users, each in one stretch of the log
    noise = rng.normal(0, 0.3, 200)[unit] + rng.normal(0, 0.5, ROWS)
    grouped = run_time(np.zeros(ROWS), unit=unit, noise=noise).metrics[0]
    naive = run_time(np.zeros(ROWS), noise=noise).metrics[0]
    assert grouped.recent_high - grouped.recent_low > 2 * (naive.recent_high - naive.recent_low)


@pytest.mark.parametrize("rows,unit", [(50, None), (5000, np.zeros(5000, dtype=int))])
def test_too_little_data_is_not_judged(rows: int, unit: np.ndarray | None) -> None:
    report = run_time(np.zeros(rows), unit=unit)
    assert report.status == "not_judged"
    assert "not checked" in report.metrics[0].finding


def test_accumulator_rejects_mismatched_rows() -> None:
    acc = TemporalDrift(["m"], [1.0], [0.0])
    with pytest.raises(ValueError):
        acc.add(np.zeros(3, np.int64), np.ones(3), np.zeros((2, 1)))
    with pytest.raises(ValueError):
        TemporalDrift([], [], [])
    with pytest.raises(ValueError):
        TemporalDrift(["m"], [1.0], [0.0], blocks=2)


def batch(
    seed: int,
    n: int = 5000,
    shift: float = 0.0,
    rho: float = 0.0,
    values: tuple[str | None, ...] = ("a", "b"),
) -> ContextBatch:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    x[:, 1] = rho * x[:, 0] + np.sqrt(1 - rho**2) * x[:, 1]
    x[:, 0] += shift
    cat = pa.array([values[i] for i in rng.integers(len(values), size=n)], pa.string())
    return ContextBatch(x, (cat,), hash_ints(np.arange(n) + seed * 10**6))


def compare(recent: ContextBatch, log: ContextBatch | None = None):
    base = log or batch(1, 10_000)
    return compare_streams(lambda: [base], [recent], ["x", "y"], ["c"])


def test_same_traffic_is_quiet() -> None:
    result = compare(batch(2))
    assert result.level == "none"
    assert result.overall is not None and result.overall.p_value > 0.01
    assert "looks like the log" in result.findings[0]


@pytest.mark.parametrize("shift,level", [(0.2, "moderate"), (0.6, "major")])
def test_mean_shift_is_graded_and_named(shift: float, level: str) -> None:
    result = compare(batch(2, shift=shift))
    assert result.level == level
    moved = result.features[0]
    assert (moved.name, moved.level) == ("x", level)
    assert moved.smd == pytest.approx(shift, abs=0.06)
    assert result.features[1].level == "none"
    assert result.findings[0].startswith("x has")


def test_small_shift_in_huge_data_is_significant_but_not_material() -> None:
    result = compare(batch(2, 100_000, shift=0.04), batch(1, 100_000))
    assert result.level == "none"
    assert result.overall is not None and result.overall.p_value < 0.01


def test_correlation_change_with_unchanged_marginals() -> None:
    result = compare(batch(2, rho=0.6))
    assert result.level == "major"
    assert all(f.level == "none" for f in result.features)
    assert result.overall is not None
    assert result.overall.correlation_pair == ("x", "y")
    assert result.overall.p_value < 0.01


def test_unseen_and_missing_values() -> None:
    result = compare(batch(2, values=("a", "b", "zed", None, "")))
    found = result.features[2]
    assert found.level == "major"
    assert found.new_values == ("zed",)
    assert found.new_share == pytest.approx(0.2, abs=0.03)
    assert found.missing_recent == pytest.approx(0.4, abs=0.03)


def test_rare_values_are_grouped_not_called_new() -> None:
    values = tuple(f"v{i}" for i in range(80))
    result = compare(batch(2, values=values), batch(1, 10_000, values=values))
    assert result.features[2].new_share == 0
    assert result.level == "none"


def test_missing_numbers_are_reported() -> None:
    recent = batch(2)
    recent.features[:2000, 0] = np.nan
    recent.features[:, 1] = np.inf
    result = compare(recent)
    assert result.features[0].level == "major"
    assert result.features[0].missing_recent == pytest.approx(0.4)
    assert result.features[1].smd is None


def test_tiny_recent_file_is_not_judged() -> None:
    result = compare(batch(2, 50))
    assert result.level == "not_judged"
    assert "too few" in result.findings[0]


def test_flags_and_constant_columns() -> None:
    def flags(share: float, seed: int) -> ContextBatch:
        rng = np.random.default_rng(seed)
        x = np.column_stack([rng.random(5000) < share, np.ones(5000)]).astype(float)
        return ContextBatch(x, (), hash_ints(np.arange(5000) + seed * 10**6))

    result = compare_streams(lambda: [flags(0.1, 1)], [flags(0.4, 2)], ["flag", "one"], [])
    assert [f.level for f in result.features] == ["major", "none"]


POLICY = parse_policy(
    """
name = "p"
[columns]
cluster = "user_id"
features = ["x"]
[segments]
columns = ["device"]
[[metrics]]
name = "converted"
role = "primary"
min_improvement = 0.0
"""
)


def table(seed: int, n: int = 3000, users: bool = True) -> pa.Table:
    rng = np.random.default_rng(seed)
    data = {
        "x": rng.normal(size=n),
        "device": [["mobile", "desktop"][i] for i in rng.integers(2, size=n)],
    }
    if users:
        data["user_id"] = [f"u{i}" for i in rng.integers(1000, size=n)]
    return pa.table(data)


def test_files_without_outcomes(tmp_path: Path) -> None:
    log, recent = tmp_path / "log.parquet", tmp_path / "recent.csv"
    pq.write_table(table(1), log)
    rows = table(2, users=False)
    lines = [f"{x},{d}" for x, d in zip(*(c.to_pylist() for c in rows.columns), strict=True)]
    recent.write_text("x,device\n" + "\n".join([*lines, ",", "0.5,"]), encoding="utf-8")
    result = compare_contexts(log, recent, POLICY)
    assert result.level == "none"
    assert result.recent_rows == 3002
    assert "user_id" in result.notes[0]
    body = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert body["features"][1]["name"] == "device"


def test_file_problems_explain_the_fix(tmp_path: Path) -> None:
    log, recent = tmp_path / "log.parquet", tmp_path / "recent.parquet"
    pq.write_table(table(1), log)
    pq.write_table(table(2).drop_columns(["device"]), recent)
    with pytest.raises(ContractError, match="missing columns: device"):
        compare_contexts(log, recent, POLICY)
    pq.write_table(table(2).slice(0, 0), recent)
    with pytest.raises(ContractError, match="no rows"):
        compare_contexts(log, recent, POLICY)
    recent.with_suffix(".csv").write_text("x,device,user_id\nabc,mobile,u1\n", encoding="utf-8")
    with pytest.raises(ContractError, match="must hold numbers"):
        compare_contexts(log, recent.with_suffix(".csv"), POLICY)


def test_nothing_to_compare_and_temporal_serialises() -> None:
    with pytest.raises(ContractError, match="Nothing to compare"):
        compare_streams(lambda: [], [], [], [])
    with pytest.raises(ContractError, match="empty"):
        compare_streams(lambda: [], [], ["x"], [])
    acc = TemporalDrift.for_policy(POLICY)
    acc.add(np.zeros(0, np.int64), np.zeros(0), np.zeros((0, 1)))
    unjudged = acc.result().to_dict()
    assert unjudged["status"] == "not_judged"
    json.dumps(unjudged, allow_nan=False)
    json.dumps(run_time(step(0.1, 0.0)).to_dict(), allow_nan=False)
