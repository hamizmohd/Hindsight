from dataclasses import replace

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import pytest

from hindsight.config import load_policy, parse_policy, rules_id
from hindsight.data import FileSource
from hindsight.demo import POLICY, SCENARIOS, write_demo
from hindsight.errors import ContractError
from hindsight.gate import evaluate
from hindsight.quantiles import t_ppf


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    logs, cand, policy = write_demo("better", tmp_path_factory.mktemp("d"), 3000, "parquet")
    return pq.read_table(logs), pq.read_table(cand), load_policy(policy)


def consume(tmp_path, tables, logs=None, cand=None, rows=700):
    pq.write_table(tables[0] if logs is None else logs, tmp_path / "l.parquet", row_group_size=450)
    pq.write_table(tables[1] if cand is None else cand, tmp_path / "c.parquet", row_group_size=1000)
    source = FileSource(tmp_path / "l.parquet", tmp_path / "c.parquet", tables[2], rows=rows)
    return list(source.batches())


def replace_col(table, name, values):
    return table.set_column(table.column_names.index(name), name, pa.array(values))


def test_reads_every_row_across_mismatched_batches(tmp_path, tables):
    assert sum(len(b.action) for b in consume(tmp_path, tables)) == 3000


def test_csv_and_parquet_agree(tmp_path):
    reports = []
    for fmt in ("csv", "parquet"):
        logs, cand, policy = write_demo("better", tmp_path / fmt, 3000, fmt)
        p = load_policy(policy)
        reports.append(evaluate(FileSource(logs, cand, p), p).to_dict())
    a, b = reports
    assert a["verdict"] == b["verdict"]
    for x, y in zip(a["metrics"], b["metrics"], strict=True):
        assert x["dr"]["estimate"] == pytest.approx(y["dr"]["estimate"], rel=1e-6)


def test_rejects_reordered_ids(tmp_path, tables):
    with pytest.raises(ContractError, match="differ at row 1"):
        consume(tmp_path, tables, cand=tables[1].take(pa.array(range(2999, -1, -1))))


def test_rejects_different_lengths(tmp_path, tables):
    with pytest.raises(ContractError, match="row counts"):
        consume(tmp_path, tables, cand=tables[1].slice(0, 2999))


def test_rejects_duplicate_ids(tmp_path, tables):
    ids = tables[0]["decision_id"].to_pylist()
    ids[2500] = ids[3]
    with pytest.raises(ContractError, match="duplicate"):
        consume(
            tmp_path,
            tables,
            replace_col(tables[0], "decision_id", ids),
            replace_col(tables[1], "decision_id", ids),
        )


@pytest.mark.parametrize("value", [0.0, -0.1, 1.5])
def test_rejects_impossible_propensity(tmp_path, tables, value):
    p = tables[0]["propensity"].to_pylist()
    p[1999] = value
    with pytest.raises(ContractError, match="row 2000"):
        consume(tmp_path, tables, replace_col(tables[0], "propensity", p))


@pytest.mark.parametrize("value", [None, float("nan"), float("inf")])
def test_rejects_missing_outcomes(tmp_path, tables, value):
    y = [float(v) for v in tables[0]["converted"].to_pylist()]
    y[10] = value
    with pytest.raises(ContractError, match=r"'converted'.*row 11"):
        consume(tmp_path, tables, replace_col(tables[0], "converted", y))


def test_rejects_unknown_action(tmp_path, tables):
    a = tables[0]["action"].to_pylist()
    a[5] = "mystery"
    with pytest.raises(ContractError, match=r"'mystery' at row 6"):
        consume(tmp_path, tables, replace_col(tables[0], "action", a))


def test_rejects_probabilities_that_do_not_sum_to_one(tmp_path, tables):
    bad = replace_col(tables[1], "p_bundle", pc.add(tables[1]["p_bundle"], 0.1).to_pylist())
    with pytest.raises(ContractError, match="sum to 1"):
        consume(tmp_path, tables, cand=bad)


def test_rejects_missing_column_text_numbers_and_empty_files(tmp_path, tables):
    with pytest.raises(ContractError, match="missing columns: propensity"):
        consume(tmp_path, tables, tables[0].drop_columns(["propensity"]))
    with pytest.raises(ContractError, match="empty"):
        consume(tmp_path, tables, tables[0].slice(0, 0), tables[1].slice(0, 0))
    text = replace_col(tables[0], "converted", ["yes"] * 3000)
    pacsv.write_csv(text, tmp_path / "l.csv")
    pacsv.write_csv(tables[1], tmp_path / "c.csv")
    with pytest.raises(ContractError, match="must hold numbers"):
        list(FileSource(tmp_path / "l.csv", tmp_path / "c.csv", tables[2]).batches())


GOOD = POLICY.format(name="x")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("not toml =", "valid TOML"),
        (GOOD.replace("min_improvement = 0.0", "min_improvment = 0.0"), "min_improvment"),
        (GOOD.replace('"guardrail"', '"primary"'), "exactly one"),
        (GOOD.replace('"x3"]', '"converted"]'), "leaks"),
        (GOOD.replace("min_improvement = 0.0", "min_improvement = nan"), "finite"),
    ],
)
def test_policy_mistakes_are_explained(text, message):
    with pytest.raises(ContractError, match=message):
        parse_policy(text)


def test_demo_groups_arrive_as_codes_with_names(tmp_path, tables):
    source = FileSource(*_written(tmp_path, tables), tables[2], rows=700)
    assert tables[2].segments.columns == ("device", "country")
    for _ in range(2):  # codes keep their meaning across passes
        batches = list(source.batches())
        names = batches[0].segment_values
        decoded = [names[0][c] for b in batches for c in b.segments[:, 0]]
        assert decoded == tables[0]["device"].to_pylist()


def _written(tmp_path, tables, logs=None):
    pq.write_table(tables[0] if logs is None else logs, tmp_path / "l.parquet")
    pq.write_table(tables[1], tmp_path / "c.parquet")
    return tmp_path / "l.parquet", tmp_path / "c.parquet"


def test_empty_and_null_groups_are_named_and_numbers_become_text(tmp_path, tables):
    device = tables[0]["device"].to_pylist()
    device[0], device[1] = None, ""
    logs = replace_col(replace_col(tables[0], "device", device), "country", [7] * 3000)
    pq.write_table(logs, tmp_path / "l.parquet")
    pacsv.write_csv(logs, tmp_path / "l.csv")
    for name in ("l.parquet", "l.csv"):
        _written(tmp_path, tables)
        if name == "l.parquet":
            pq.write_table(logs, tmp_path / name)
        else:
            pacsv.write_csv(logs, tmp_path / name)
        batch = next(FileSource(tmp_path / name, tmp_path / "c.parquet", tables[2]).batches())
        devices, countries = batch.segment_values
        assert [devices[c] for c in batch.segments[:2, 0]] == ["(missing)", "(missing)"]
        assert list(countries) == ["7"]


def test_a_missing_segment_column_is_explained(tmp_path, tables):
    with pytest.raises(ContractError, match="missing columns: device"):
        consume(tmp_path, tables, tables[0].drop_columns(["device"]))


def test_an_identifier_used_as_a_segment_is_refused(tmp_path, tables, monkeypatch):
    monkeypatch.setattr("hindsight.data.MAX_SEGMENT_VALUES", 2)
    with pytest.raises(ContractError, match="identifier"):
        consume(tmp_path, tables)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (GOOD.replace('["device", "country"]', '["device", "device"]'), "unique"),
        (GOOD.replace('["device", "country"]', '["converted"]'), "segment columns are text"),
        (GOOD.replace('["device", "country"]', '["x0"]'), "segment columns are text"),
        (GOOD.replace('["device", "country"]', "[]"), "needs \\[segments\\]"),
        (GOOD.replace('"country"]', ", ".join(f'"c{i}"' for i in range(10)) + "]"), "columns"),
    ],
)
def test_segment_mistakes_are_explained(text, message):
    with pytest.raises(ContractError, match=message):
        parse_policy(text)


V1_POLICY = """
name = "v1"
[columns]
id = "decision_id"
action = "action"
propensity = "propensity"
cluster = "user_id"
features = ["x0", "x1", "x2", "x3"]
[[metrics]]
name = "converted"
role = "primary"
direction = "increase"
min_improvement = 0.0
[[metrics]]
name = "complained"
role = "guardrail"
direction = "decrease"
min_improvement = -0.01
[statistics]
alpha = 0.05
candidate_budget = 3
"""


def test_v1_policies_keep_their_rules_id_and_verdict(tmp_path, monkeypatch):
    # Recorded with the v1 code. A change here would reset "Rules unchanged" for every old log.
    v1 = "531de9ef1d40d800f929ffdf2e7a5db198828f2cbaeecb28df16b8804858c0b6"
    policy = parse_policy(V1_POLICY)
    assert rules_id(policy) == v1
    assert rules_id(parse_policy(V1_POLICY + "[segments]\nmin_decisions = 900\n")) == v1
    with_columns = parse_policy(V1_POLICY + '[segments]\ncolumns = ["device"]\n')
    assert rules_id(with_columns) != v1
    limited = V1_POLICY.replace("= -0.01", "= -0.01\nsegment_min_improvement = -0.02")
    assert rules_id(parse_policy(limited + '[segments]\ncolumns = ["device"]\n')) != rules_id(
        with_columns
    )
    monkeypatch.setitem(SCENARIOS, "better", replace(SCENARIOS["better"], seed=101))  # v1's seed
    logs, cand, _ = write_demo("better", tmp_path, 30_000)
    report = evaluate(FileSource(logs, cand, policy), policy).to_dict()
    assert report["verdict"] == "approve" and report["segments"] == []
    # Estimates recorded from the v1 code on the same seed: extra demo columns changed nothing.
    effects = [m["dr"] for m in report["metrics"]]
    usual = t_ppf(1 - 0.05 / 3, 199)  # v1's interval used it on both sides
    v1_low = [e["estimate"] - usual * e["se"] for e in effects]
    assert v1_low == pytest.approx([0.04772285967764552, -0.001398683819183045], rel=1e-9)
    # Since 2.8.0 the bound allows for rare yes/no results. It may only become more careful.
    assert all(e["low"] <= old + 1e-12 for e, old in zip(effects, v1_low, strict=True))


@pytest.mark.parametrize(
    ("scenario", "verdict"),
    [
        ("better", "approve"),
        ("worse", "block"),
        ("broken-logging", "insufficient_evidence"),
        ("hidden-harm", "block"),
        ("outdated", "insufficient_evidence"),
    ],
)
def test_demo_scenarios_reach_their_verdicts(tmp_path, scenario, verdict):
    logs, cand, path = write_demo(scenario, tmp_path, 30_000, "parquet")
    policy = load_policy(path)
    report = evaluate(FileSource(logs, cand, policy), policy)
    assert report.verdict.value == verdict
    if scenario == "hidden-harm":
        assert "device=tablet" in report.summary
        plain = V1_POLICY.replace('name = "v1"', 'name = "plain"')
        unsegmented = parse_policy(plain)
        assert evaluate(FileSource(logs, cand, unsegmented), unsegmented).verdict.value == "approve"


@pytest.mark.parametrize("label", ["(other)", "(missing)", "a \u00d7 b"])
def test_reserved_and_crossed_labels_cannot_merge_groups(tmp_path, tables, label):
    policy = parse_policy(POLICY.replace("[segments]", "[segments]\npairs = true"))
    log = replace_col(tables[0], "device", [label] * 3000)
    with pytest.raises(ContractError, match=r"reserved label|multiplication sign"):
        consume(tmp_path, (*tables[:2], policy), log)
