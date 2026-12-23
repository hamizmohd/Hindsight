"""How log freshness changes a verdict, end to end."""

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pytest

from hindsight.cli import main
from hindsight.config import Drift, Evidence, rules_id
from hindsight.data import ArraySource
from hindsight.gate import Verdict, evaluate
from hindsight.simulate import simulate


def faded(n=40_000):
    """A clear winner until the last quarter of the log, where its choices stop paying."""
    sim = simulate(n, 31, candidate_sharpness=2.5)
    y = sim.data.outcomes.copy()
    cut = int(n * 0.7)
    best = sim.data.candidate[np.arange(n), sim.data.action] > 0.25
    late = (np.arange(n) >= cut) & best
    y[late, 0] = np.random.default_rng(1).random(int(late.sum())) < 0.02
    return type(sim.data)(**{**vars(sim.data), "outcomes": y})


def test_a_vanished_gain_withholds_approval(make_policy):
    data, policy = faded(), make_policy()
    checked = policy.model_copy(update={"drift": Drift()})
    without, with_check = (evaluate(ArraySource(data), p) for p in (policy, checked))
    assert without.verdict is Verdict.APPROVE
    assert with_check.verdict is Verdict.INSUFFICIENT
    assert "may no longer describe" in with_check.summary
    assert all(c.passed for c in with_check.checks)  # the estimates themselves are sound
    assert with_check.estimates.metrics == without.estimates.metrics


def test_a_stable_log_is_still_approved(make_policy):
    sim = simulate(40_000, 32, candidate_sharpness=2.0)
    policy = make_policy().model_copy(update={"drift": Drift()})
    assert evaluate(ArraySource(sim.data), policy).verdict is Verdict.APPROVE


def test_unused_drift_keeps_the_rules_identity(make_policy):
    policy = make_policy()
    assert "drift" in policy.model_dump()
    assert rules_id(policy) != rules_id(policy.model_copy(update={"drift": Drift()}))


@pytest.mark.parametrize(("shift", "code"), [(0.0, 0), (1.5, 2)])
def test_cli_compares_with_recent_traffic(tmp_path, capsys, shift, code):
    assert main(["demo", "better", "--out", str(tmp_path)]) == 0
    files = {p.stem: p for p in tmp_path.iterdir()}
    logs = next(p for name, p in files.items() if "log" in name or "decision" in name)
    candidate = next(p for name, p in files.items() if "candidate" in name)
    policy = next(p for p in files.values() if p.suffix == ".toml")
    table = pacsv.read_csv(logs)
    rng = np.random.default_rng(3)
    recent = table.take(pa.array(rng.choice(len(table), 4000, replace=False)))
    name = next(c for c in table.column_names if c.startswith("x"))
    i = recent.column_names.index(name)
    recent = recent.set_column(i, name, pa.array(recent[name].to_numpy() + shift))
    path = tmp_path / "recent.csv"
    pacsv.write_csv(recent, path)
    args = ["--logs", str(logs), "--candidate", str(candidate), "--policy", str(policy)]
    capsys.readouterr()
    assert main(["evaluate", *args, "--recent", str(path), "--db", str(tmp_path / "r.db")]) == code
    assert ("may no longer describe" in capsys.readouterr().out) == bool(code)


def test_actions_ruled_out_in_some_contexts(make_policy):
    """Right propensities, but half the users can never get two of the offers."""
    sim = simulate(30_000, 33, candidate_sharpness=2.0)
    d, rng = sim.data, np.random.default_rng(4)
    n, k = d.candidate.shape
    allowed = np.ones((n, k), dtype=bool)
    allowed[rng.random(n) < 0.5, :2] = False
    live = np.where(allowed, 1.0, 0.0)
    live /= live.sum(axis=1, keepdims=True)
    action = (rng.random(n)[:, None] > live.cumsum(axis=1)).sum(axis=1).clip(max=k - 1)
    candidate = np.where(allowed, d.candidate, 0.0)
    candidate /= candidate.sum(axis=1, keepdims=True)
    propensity = live[np.arange(n), action]

    def run(evidence, scale=1.0, cand=candidate):
        fields = {"action": action, "propensity": propensity * scale, "candidate": cand}
        data = type(d)(**{**vars(d), **fields})
        report = evaluate(ArraySource(data), make_policy(evidence=evidence))
        return {c.name: c for c in report.checks if not c.passed}

    strict = run(Evidence())
    assert "restricted_actions" in strict["Propensities match reality"].detail
    declared = Evidence(restricted_actions=True)
    assert "Propensities match reality" not in run(declared)
    assert run(declared, scale=0.8)  # understated propensities are still caught
    assert run(declared, scale=1.0, cand=d.candidate)  # as is a candidate using banned offers
