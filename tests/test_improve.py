import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hindsight.config import Columns, Metric, ReleasePolicy, Statistics
from hindsight.data import hash_strings
from hindsight.errors import ContractError
from hindsight.improve import NO_IMPROVEMENT, _learning_side, improve, load_scorer
from hindsight.simulate import ACTIONS, FEATURES, World

NAMES = [f"x{i}" for i in range(FEATURES)]
WORLD = World.create()


def policy() -> ReleasePolicy:
    return ReleasePolicy(
        name="improve-test",
        columns=Columns(features=tuple(NAMES), cluster="user"),
        metrics=(
            Metric(name="y", role="primary", min_improvement=0.0),
            Metric(name="c", role="guardrail", direction="decrease", min_improvement=-0.02),
        ),
        statistics=Statistics(candidate_budget=1),
    )


def live_probs(x, sharp, never=None):
    live = WORLD.policy(x, sharp, 0.3)
    if never is not None:  # some contexts in which the live system cannot take action 0
        live[never, 0] = 0
        live /= live.sum(axis=1, keepdims=True)
    return live


def write(folder, n=12_000, seed=1, sharp=0.6, flat=False, restrict=False, error=0.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, FEATURES))
    live = live_probs(x, sharp, x[:, 0] > 0 if restrict else None)
    action = np.minimum((live.cumsum(axis=1) < rng.random((n, 1))).sum(axis=1), ACTIONS - 1)
    rows = np.arange(n)
    conversion = np.full_like(live, 0.2) if flat else WORLD.conversion(x)
    ids = pa.array([f"d{i}" for i in range(n)])
    log = {
        "decision_id": ids,
        "user": pa.array([f"u{i // 3}" for i in range(n)]),
        "action": pa.array(action.astype(str)),
        "propensity": live[rows, action] * (1 - error),
        "y": (rng.random(n) < conversion[rows, action]).astype(float),
        "c": (rng.random(n) < WORLD.complaint(x)[rows, action]).astype(float),
        **{name: x[:, i] for i, name in enumerate(NAMES)},
    }
    pq.write_table(pa.table(log), folder / "log.parquet")
    probs = {f"p_{a}": live[:, a] for a in range(ACTIONS)}
    pq.write_table(pa.table({"decision_id": ids, **probs}), folder / "live.parquet")
    return folder / "log.parquet", folder / "live.parquet"


@pytest.fixture(scope="module")
def suggestion(tmp_path_factory):
    folder = tmp_path_factory.mktemp("improve")
    logs, live = write(folder)
    return folder, logs, live, improve(logs, live, policy(), folder / "out")


def test_learns_a_better_policy_and_the_gate_judges_it(suggestion):
    _, _, _, result = suggestion
    assert result["status"] == "suggested"
    assert result["report"]["verdict"] == "approve"
    assert result["report"]["diagnostics"]["decisions"] == result["settings"]["heldout_rows"]
    assert 0 < result["settings"]["mix"] < 1
    assert sum(a["change"] for a in result["actions"]) == pytest.approx(0, abs=1e-9)
    assert max(a["change"] for a in result["actions"]) > 0.01


def test_no_user_is_on_both_sides(suggestion):
    _, logs, _, result = suggestion
    every = pq.read_table(logs, columns=["decision_id", "user"]).to_pydict()
    held = pq.read_table(result["files"]["heldout_log"]).to_pydict()
    held_users = set(held["user"])
    held_ids = set(held["decision_id"])
    pairs = zip(every["decision_id"], every["user"], strict=True)
    learned_users = {user for ident, user in pairs if ident not in held_ids}
    assert held_users and learned_users and not held_users & learned_users
    assert len(held["user"]) == result["settings"]["heldout_rows"]


def test_split_does_not_follow_engine_buckets():
    unit = hash_strings(pa.array([f"u{i}" for i in range(20_000)]))
    side = _learning_side(unit, 0.5)
    assert abs(side.mean() - 0.5) < 0.02
    for modulus in (200, 5):
        share = np.bincount((unit % np.uint64(modulus)).astype(int), side, modulus)
        share /= np.bincount((unit % np.uint64(modulus)).astype(int), minlength=modulus)
        assert share.min() > 0.15 and share.max() < 0.85


def test_scorer_matches_the_candidate_file_and_keeps_the_support(tmp_path):
    logs, live_file = write(tmp_path, n=6000, restrict=True)
    judged_by_caller = {"verdict": "block", "summary": "not judged."}
    result = improve(
        logs,
        live_file,
        policy(),
        tmp_path / "out",
        screen_z=None,
        judge=lambda *a: judged_by_caller,
    )
    held = pq.read_table(result["files"]["heldout_log"]).slice(0, 200).to_pylist()
    judged = pq.read_table(result["files"]["candidate"]).slice(0, 200).to_pylist()
    live = {r["decision_id"]: r for r in pq.read_table(live_file).to_pylist()}
    score = load_scorer(
        Path(result["files"]["policy"]),
        lambda f: {str(a): live[f["decision_id"]][f"p_{a}"] for a in range(ACTIONS)},
        allow_unapproved=True,
    )
    blocked = 0
    for row, expected in zip(held, judged, strict=True):
        probs = score(row)
        assert [probs[str(a)] for a in range(ACTIONS)] == pytest.approx(
            [expected[f"p_{a}"] for a in range(ACTIONS)]
        )
        if row["x0"] > 0:
            blocked += 1
            assert probs["0"] == 0 and expected["p_0"] == 0
    assert blocked > 0


def test_same_seed_same_result(suggestion):
    folder, logs, live, result = suggestion
    again = improve(logs, live, policy(), folder / "again")
    first = json.loads(Path(result["files"]["policy"]).read_text())
    second = json.loads(Path(again["files"]["policy"]).read_text())
    assert first == second


def test_nothing_to_gain_leaves_the_held_out_data_unused(tmp_path):
    logs, live = write(tmp_path, n=6000, flat=True)
    out = tmp_path / "out"
    out.mkdir()
    (out / "candidate.parquet").write_bytes(b"stale")
    called = []
    result = improve(logs, live, policy(), out, judge=lambda *a: called.append(a) or {})
    assert result["status"] == "no_safe_improvement"
    assert NO_IMPROVEMENT in result["summary"]
    assert result["report"] is None and result["files"] is None
    assert not called and not list(out.iterdir())


def test_caller_can_judge_and_learning_rows_are_capped(tmp_path):
    logs, live = write(tmp_path, n=6000)
    result = improve(
        logs,
        live,
        policy(),
        tmp_path / "out",
        max_learn_rows=1000,
        screen_z=None,
        judge=lambda held, cand: {"verdict": "block", "summary": "from the caller."},
    )
    assert result["report"]["verdict"] == "block"
    assert "from the caller." in result["summary"]
    assert result["settings"]["learning_rows_used"] == 1000


def test_refuses_live_probabilities_that_contradict_the_log(tmp_path):
    logs, live = write(tmp_path, n=2000, error=0.1)
    with pytest.raises(ContractError, match="disagree with the logged propensity at row 1"):
        improve(logs, live, policy(), tmp_path / "out")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"learn_share": 1.0}, "learn_share"), ({"max_learn_rows": 5}, "max_learn_rows")],
)
def test_refuses_bad_settings(tmp_path, kwargs, message):
    logs, live = write(tmp_path, n=2000)
    with pytest.raises(ContractError, match=message):
        improve(logs, live, policy(), tmp_path / "out", **kwargs)


def test_refuses_tiny_logs_and_overwriting_inputs(tmp_path):
    logs, live = write(tmp_path, n=300)
    with pytest.raises(ContractError, match="at least 200"):
        improve(logs, live, policy(), tmp_path / "out")
    clash = tmp_path / "candidate.parquet"
    live.rename(clash)
    with pytest.raises(ContractError, match="overwrite"):
        improve(logs, clash, policy(), tmp_path)


def test_scorer_refuses_bad_input(suggestion, tmp_path):
    result = suggestion[3]
    path = Path(result["files"]["policy"])
    uniform = {str(a): 1 / ACTIONS for a in range(ACTIONS)}
    features = dict.fromkeys(NAMES, 0.0)
    with pytest.raises(ContractError, match="Missing features"):
        load_scorer(path, lambda f: uniform)({})
    with pytest.raises(ContractError, match="never saw"):
        load_scorer(path, lambda f: {"new": 1.0})(features)
    with pytest.raises(ContractError, match="sum 1"):
        load_scorer(path, lambda f: {"0": 0.5})(features)
    broken = tmp_path / "broken.json"
    broken.write_text("{}")
    with pytest.raises(ContractError, match="Cannot read"):
        load_scorer(broken, lambda f: uniform)


def test_cli_records_the_suggestion_and_charges_its_budget(tmp_path, capsys):
    from hindsight.cli import main
    from hindsight.store import Store

    logs, live = write(tmp_path)
    toml = tmp_path / "p.toml"
    toml.write_text(
        'name = "improve-test"\n[columns]\ncluster = "user"\n'
        f"features = {json.dumps(NAMES)}\n"
        '[[metrics]]\nname = "y"\nrole = "primary"\nmin_improvement = 0.0\n'
        '[[metrics]]\nname = "c"\nrole = "guardrail"\ndirection = "decrease"\n'
        "min_improvement = -0.02\n[statistics]\ncandidate_budget = 1\n",
        encoding="utf-8",
    )
    db, out = tmp_path / "i.db", tmp_path / "out"
    args = ["improve", "--logs", str(logs), "--live", str(live), "--policy", str(toml)]
    assert main([*args, "--out", str(out), "--db", str(db)]) == 0
    assert "Suggested policy" in capsys.readouterr().out
    run = Store(db).recent()[0]
    assert (run["origin"], run["verdict"]) == ("improve", "approve")
