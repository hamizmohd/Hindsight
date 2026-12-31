"""A predeclared replication can veto a decision in either direction."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from statistical_validation import CASES_TO_RUN

from hindsight.changes import changes
from hindsight.config import ReleasePolicy, load_policy, rules_id
from hindsight.data import ArraySource, FileSource
from hindsight.demo import write_demo
from hindsight.gate import Verdict, _Half, evaluate
from hindsight.preflight import check_log


def setup_case(case, seed=1234):
    world, limit = CASES_TO_RUN[case]
    batch, policy = world.data(seed)
    if limit is not None:
        target = policy.metrics[0].model_copy(update={"min_improvement": limit})
        policy = policy.model_copy(update={"metrics": (target,)})
    stats = policy.statistics.model_copy(update={"replicate": True})
    return (
        ArraySource(batch, clustered=case == "balanced"),
        policy,
        policy.model_copy(update={"statistics": stats}),
    )


def test_rules_and_unsupported_choices():
    _, old, new = setup_case("benefit")
    assert rules_id(old) != rules_id(new)
    assert tuple(changes(old, new)[0])[-1] == "stricter"
    with pytest.raises(ValueError, match="single-action"):
        ReleasePolicy.model_validate(
            {**new.model_dump(), "choice": {"kind": "list", "outcomes": "list"}}
        )


@pytest.mark.parametrize("case,expected", [("benefit", "approve"), ("harm", "block")])
def test_strong_decisions_and_empty_half(case, expected):
    source, old, new = setup_case(case)
    result = evaluate(source, new)
    assert result.verdict == expected
    assert result.checks[-1].passed
    assert result.estimates.metrics[0].dr == evaluate(source, old).estimates.metrics[0].dr
    one_side = ArraySource(replace(source.data, split_id=np.zeros_like(source.data.unit)))
    refused = evaluate(one_side, new)
    assert refused.verdict is Verdict.INSUFFICIENT
    assert "too few independent units" in refused.summary
    assert "approval_screen" not in refused.to_dict()
    assert evaluate(source, new, same_rules=False).verdict is Verdict.INSUFFICIENT


def test_cluster_split_disjoint_and_stable():
    source, _, _ = setup_case("balanced")

    def halves(size):
        return [
            set(
                np.concatenate(
                    [b.unit for b in _Half(replace(source, batch_rows=size), i).batches()]
                )
            )
            for i in (0, 1)
        ]

    a, b = halves(133)
    assert a and b and a.isdisjoint(b)
    assert a | b == set(source.data.unit)
    assert [a, b] == halves(8192)


def test_file_split_and_forecast(tmp_path):
    log, candidate, path = write_demo("better", tmp_path, 12000)
    raw = load_policy(path).model_dump()
    raw["columns"]["cluster"] = None
    raw["statistics"]["replicate"] = True
    policy = ReleasePolicy.model_validate(raw)
    source = FileSource(log, candidate, policy, rows=500)
    assert next(source.batches()).split_id is not None
    result = evaluate(source, policy)
    assert result.checks[-1].name == "Independent halves agree"
    assert any("full log only" in f["detail"] for f in check_log(log, policy)["findings"])


@pytest.mark.parametrize("mode", ["list", "number"])
def test_direct_weighted_paths_cannot_skip_replication(mode):
    from hindsight.continuous import judge_numbers
    from hindsight.errors import ContractError
    from hindsight.slates import judge_slates

    _, _, policy = setup_case("benefit")
    with pytest.raises(ContractError, match="single-action"):
        if mode == "list":
            judge_slates([], policy)
        else:
            judge_numbers([], policy, bandwidth=0.2, low=0, high=1)


def test_same_group_must_be_identifiable_in_every_sample():
    from hindsight.gate import _failures
    from hindsight.segments import OTHER, Group, GroupMetric

    source, old, _ = setup_case("benefit")
    report = evaluate(source, old)
    failed = GroupMetric("m0", -1, -1, -0.9, 0, "fail")
    groups = tuple(Group("device", label, 1000, 500, (failed,)) for label in (OTHER, "tablet"))
    report = replace(report, estimates=replace(report.estimates, segments=groups))
    assert _failures(report) == {("device", "tablet", "m0")}


def test_distinct_harms_do_not_add_up_to_a_replicated_block():
    source, _, policy = setup_case("harm")
    data = source.data
    side = ((data.unit >> np.uint64(38)) & np.uint64(1)).astype(bool)
    a = data.action.astype(float)
    outcomes = np.column_stack([np.where(side, a, 1 - a), np.where(side, 1 - a, a)])
    # Make each loss larger than the offsetting gain on the other half.
    outcomes[:, 0] *= np.where(side, 0.1, 1)
    outcomes[:, 1] *= np.where(side, 1, 0.1)
    guard = policy.metrics[0].model_copy(update={"name": "m1", "role": "guardrail"})
    policy = policy.model_copy(update={"metrics": (*policy.metrics, guard)})
    result = evaluate(ArraySource(replace(data, outcomes=outcomes)), policy)
    assert result.metric_outcomes == ("fail", "fail")
    assert result.summary.count("returned block") == 3
    assert result.verdict is Verdict.INSUFFICIENT
    assert "No single metric" in result.summary


def test_balanced_customer_approval_needs_model_free_confirmation():
    source, _, policy = setup_case("balanced", 108000074)
    result = evaluate(source, policy)
    estimate = result.estimates.metrics[0]
    assert estimate.dr.low > 0 and estimate.snips.low > 0
    assert estimate.ips.low < 0 < estimate.ips.high
    assert result.checks[-2].passed and result.checks[-2].name == "Independent halves agree"
    assert result.checks[-1].name == "Clustered IPS confirmation"
    assert result.verdict is Verdict.INSUFFICIENT
    assert "approval_screen" not in result.to_dict()


def test_confirmed_clustered_approvals_can_roll_out_but_older_ones_cannot():
    from hindsight.service import _check_prior_approval
    from hindsight.store import Conflict

    source, _, policy = setup_case("balanced", 108000074)
    raw = policy.model_dump()
    raw["columns"]["cluster"] = "customer"
    raw["metrics"][0]["min_improvement"] = -0.04
    approved = evaluate(source, ReleasePolicy.model_validate(raw)).to_dict()
    assert approved["verdict"] == "approve"
    _check_prior_approval(approved)
    approved["checks"].pop()
    with pytest.raises(Conflict, match="clustered IPS"):
        _check_prior_approval(approved)


def test_quota_samples_require_every_group_with_every_metric():
    from confirmation_checks import QUOTAS, quota

    from hindsight.config import parse_policy

    policy = parse_policy(QUOTAS)
    good = quota(112000000, False)
    for data, expected in [(good, Verdict.APPROVE), (quota(112000000, True), Verdict.BLOCK)]:
        result = evaluate(ArraySource(data), policy)
        assert result.verdict is expected
        assert "sampled proportions" in result.summary
    for invalid in [
        replace(good, segment_values=(("small", "unexpected"),)),
        replace(good, segments=np.zeros_like(good.segments)),
    ]:
        refused = evaluate(ArraySource(invalid), policy)
        assert refused.verdict is Verdict.INSUFFICIENT
        assert "Sampling strata match" in refused.summary
    assert evaluate(ArraySource(good, clustered=True), policy).verdict is Verdict.INSUFFICIENT
    plain = policy.model_copy(
        update={"segments": policy.segments.model_copy(update={"stratified": False})}
    )
    assert rules_id(plain) != rules_id(policy)
    assert changes(plain, policy)[0].effect == "stricter"


@pytest.mark.parametrize("invalid", ["guardrail", "threshold", "cluster", "missing", "drift"])
def test_reject_unsafe_quota_design(invalid):
    from confirmation_checks import QUOTAS

    from hindsight.config import parse_policy

    raw = parse_policy(QUOTAS).model_dump(mode="json")
    if invalid == "guardrail":
        raw["segments"]["required"][0]["metrics"].pop()
    elif invalid == "threshold":
        raw["metrics"][0]["segment_min_improvement"] = -0.02
    elif invalid == "cluster":
        raw["columns"]["cluster"] = "customer"
    elif invalid == "missing":
        raw["segments"]["required"] = []
    else:
        raw["drift"] = {}
    with pytest.raises(ValueError, match="strat"):
        ReleasePolicy.model_validate(raw)


def test_stratified_study_cannot_borrow_evidence_from_other_tiers():
    from confirmation_checks import QUOTAS, quota

    from hindsight.config import parse_policy

    policy = parse_policy(QUOTAS + "\n[evidence]\nmin_decisions=25000\n")
    report = evaluate(ArraySource(quota(112000000, False)), policy)
    assert report.verdict is Verdict.INSUFFICIENT
    assert all(m.outcome == "pass" for g in report.estimates.segments for m in g.metrics)
    assert sum(not c.passed and c.name == "Within-stratum confirmation" for c in report.checks) == 2
    assert "Enough decisions" in report.summary


def test_replicating_clustered_policy_cannot_treat_customers_as_independent_rows():
    from hindsight.errors import ContractError

    source, _, policy = setup_case("balanced", 108000074)
    policy = policy.model_copy(
        update={"columns": policy.columns.model_copy(update={"cluster": "user"})}
    )
    with pytest.raises(ContractError, match="clustered source"):
        evaluate(replace(source, clustered=False), policy)


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_customer_column_cannot_silently_split_rows(blank):
    from hindsight.config import parse_policy
    from hindsight.demo import POLICY
    from hindsight.errors import ContractError
    from hindsight.service import _check_prior_approval
    from hindsight.store import Conflict

    with pytest.raises(ContractError, match=r"columns\.cluster"):
        parse_policy(POLICY.replace('"user_id"', f'"{blank}"'))
    source, _, policy = setup_case("benefit")
    report = evaluate(source, policy).to_dict()
    report["policy"]["columns"]["cluster"] = blank
    with pytest.raises(Conflict, match="blank customer"):
        _check_prior_approval(report)


def test_legacy_crossed_groups_must_be_unambiguous_to_roll_out():
    from hindsight.service import _check_prior_approval
    from hindsight.store import Conflict

    source, _, policy = setup_case("benefit")
    report = evaluate(source, policy).to_dict()
    report["policy"]["segments"].update(columns=["a", "b"], pairs=True)
    group = dict(column="a \u00d7 b", value="x \u00d7 y", metrics=[])
    report["segments"] = [group]
    _check_prior_approval(report)
    group["value"] += " \u00d7 z"
    with pytest.raises(Conflict, match="Ambiguous"):
        _check_prior_approval(report)


def test_stratum_imbalance_reports_actual_gap_without_relaxing_threshold():
    from confirmation_checks import QUOTAS, quota

    from hindsight.config import parse_policy

    batch = quota(114000045, False, 40000)
    report = evaluate(ArraySource(batch), parse_policy(QUOTAS))
    assert report.verdict is Verdict.INSUFFICIENT
    assert "tier=large" in report.summary and "Weights balance" in report.summary
    assert "0.98871" in report.summary and "3.54 standard errors" in report.summary
    assert "Sampling variation" in report.summary
    assert "approval_screen" not in report.to_dict()


def test_no_deployment_ranking_from_sample_quotas():
    from confirmation_checks import QUOTAS, quota

    from hindsight.compare import compare
    from hindsight.config import parse_policy

    policy = parse_policy(QUOTAS)
    good, bad = [evaluate(ArraySource(quota(112000000, harm)), policy) for harm in (False, True)]
    result = compare([("good", good), ("bad", bad)])
    assert good.verdict is Verdict.APPROVE and result.pairs[0].difference.low > 0
    assert result.recommended is None and result.pairs[0].better is None
    assert "sampled proportions" in result.summary


def test_preflight_checks_actual_quota_coverage(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from confirmation_checks import QUOTAS

    from hindsight.config import parse_policy

    log, _, _ = write_demo("better", tmp_path, 12000, "parquet")
    base = pq.read_table(log)
    for value in ("small", "unknown", None):
        table = base.append_column("tier", pa.array(["large", value] * 6000))
        pq.write_table(table, tmp_path / "study.parquet")
        result = check_log(tmp_path / "study.parquet", parse_policy(QUOTAS))
        assert not result["metrics"]
        finding = next(f for f in result["findings"] if "stratum" in f["title"])
        assert finding["level"] == ("weak" if value == "small" else "bad")
