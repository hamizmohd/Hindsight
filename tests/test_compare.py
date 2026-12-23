import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hindsight.compare import compare
from hindsight.data import ArraySource
from hindsight.errors import ContractError
from hindsight.gate import evaluate
from hindsight.simulate import World, simulate, with_candidate


def judge(sim, policy, sharpness):
    world = World.create()
    probs = world.policy(sim.data.features, sharpness, 0.05)
    return evaluate(ArraySource(with_candidate(sim, probs).data), policy)


def test_pairing_separates_candidates_whose_intervals_overlap(make_policy):
    sim = simulate(30_000, 21, candidate_sharpness=2.0)
    a, b = judge(sim, make_policy(), 2.0), judge(sim, make_policy(), 2.2)
    da, db = a.estimates.metrics[0].dr, b.estimates.metrics[0].dr
    assert da.high > db.low  # on their own, the two look tied
    result = compare([("a", a), ("b", b)])
    pair = result.pairs[0]
    assert pair.better == "b"
    assert pair.difference.estimate == pytest.approx(da.estimate - db.estimate)
    assert pair.difference.se < 0.5 * np.hypot(da.se, db.se)
    assert result.recommended == "b"
    json.dumps(result.to_dict(), allow_nan=False)


def test_identical_candidates_are_never_separated(make_policy):
    sim = simulate(10_000, 22, candidate_sharpness=2.0)
    same = judge(sim, make_policy(), 2.0)
    result = compare([("a", same), ("b", same)])
    assert result.pairs[0].better is None
    assert "cannot show" in result.summary


def test_false_difference_rate_is_controlled(make_policy):
    """Three candidates with equal true value: any claimed winner is a mistake."""
    wrong, trials = 0, 120
    for seed in range(trials):
        sim = simulate(3000, 500 + seed, candidate_sharpness=2.0)
        y = np.random.default_rng(seed).random(sim.data.outcomes.shape) < 0.2  # no action matters
        sim = type(sim)(
            type(sim.data)(**{**vars(sim.data), "outcomes": y.astype(float)}), sim.units, (0, 0)
        )
        reports = [(str(s), judge(sim, make_policy(), s)) for s in (-1.0, 1.0, 2.5)]
        wrong += any(p.better for p in compare(reports).pairs)
    assert wrong / trials <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / trials)


def test_blocked_candidates_are_never_recommended(make_policy):
    sim = simulate(30_000, 23, candidate_sharpness=2.0)
    result = compare(
        [("bad", judge(sim, make_policy(), -2.0)), ("worse", judge(sim, make_policy(), -4.0))]
    )
    assert result.recommended is None


def test_rejects_different_logs_policies_and_names(make_policy):
    one, two = (simulate(n, 24, candidate_sharpness=2.0) for n in (5000, 6000))
    twin = simulate(5000, 25, candidate_sharpness=2.0)
    a, b = judge(one, make_policy(), 2.0), judge(two, make_policy(), 2.0)
    with pytest.raises(ContractError, match="same log"):
        compare([("a", a), ("b", b)])
    with pytest.raises(ContractError, match="same log"):  # another log of the same size
        compare([("a", a), ("b", judge(twin, make_policy(), 2.0))])
    with pytest.raises(ContractError, match="same log"):
        compare([("a", a), ("b", judge(one, make_policy(guardrail=-0.5), 2.0))])
    with pytest.raises(ContractError, match="different names"):
        compare([("a", a), ("a", a)])


def test_cli_compares_files_and_records_each_candidate(tmp_path, capsys):
    from hindsight.cli import main
    from hindsight.demo import write_demo
    from hindsight.store import Store

    logs, good, policy = write_demo("better", tmp_path, 12_000, "parquet")
    table = pq.read_table(good)
    names = [n for n in table.column_names if n.startswith("p_")]
    uniform = {n: np.full(len(table), 1 / len(names)) for n in names}
    other = tmp_path / "uniform.parquet"
    pq.write_table(pa.table({"decision_id": table["decision_id"], **uniform}), other)
    args = ["compare", "--logs", str(logs), "--policy", str(policy), "--db", str(tmp_path / "c.db")]
    assert main([*args, "--candidate", f"new={good}", "--candidate", f"flat={other}"]) == 0
    assert "new is better" in capsys.readouterr().out
    assert len(Store(tmp_path / "c.db").recent()) == 2
    assert main([*args, "--candidate", f"new={good}", "--candidate", "new=x"]) == 3
    many = [a for i in range(4) for a in ("--candidate", f"c{i}={good}")]
    assert main([*args, *many]) == 3
    assert "candidate_budget is 3" in capsys.readouterr().err
