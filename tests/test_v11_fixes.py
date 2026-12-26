"""One test per defect found while preparing version 1.1."""

import io
import json
import sys
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pytest
from fastapi.testclient import TestClient

import hindsight.api
from hindsight import service
from hindsight.api import create_app
from hindsight.cli import main
from hindsight.config import load_policy, parse_policy, rules_id
from hindsight.continuous import Spread, evaluate_continuous
from hindsight.data import FileSource
from hindsight.demo import write_demo
from hindsight.engine import estimate
from hindsight.errors import ContractError
from hindsight.rollout import (
    Action,
    ArmTotals,
    LiveMetric,
    RolloutPlan,
    StageTotals,
    decide,
)
from hindsight.sdk import DecisionLogger, Explorer
from hindsight.store import Store


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    return write_demo("better", tmp_path_factory.mktemp("files"), 12_000)


# ---------------------------------------------------------------------------------- statistics


def test_one_mistyped_price_does_not_flip_the_verdict(tmp_path):
    n, rng = 20_000, np.random.default_rng(5)
    log_a = rng.normal(0, 0.5, n)
    a = np.exp(log_a)
    density = np.exp(-(log_a**2) / 0.5) / (a * 0.5 * np.sqrt(2 * np.pi))
    sold = (rng.random(n) < np.exp(-(log_a**2))).astype(float)
    chosen = np.exp(rng.normal(0, 0.2, n))
    ids = [str(i) for i in range(n)]
    rules = parse_policy(
        'name = "price"\n[[metrics]]\nname = "sold"\nrole = "primary"\nmin_improvement = 0.0\n'
        '[choice]\nkind = "number"\naccept_assumption = true\n'
    )
    pacsv.write_csv(pa.table({"decision_id": ids, "action": chosen}), tmp_path / "c.csv")
    widths = []
    for typo in (False, True):
        if typo:
            a[7], density[7] = 10_000.0, 1e-6
        table = {"decision_id": ids, "action": a, "propensity": density, "sold": sold}
        pacsv.write_csv(pa.table(table), tmp_path / "l.csv")
        report = evaluate_continuous(tmp_path / "l.csv", tmp_path / "c.csv", rules)
        assert report["verdict"] == "approve"
        widths.append(report["diagnostics"]["bandwidth"]["value"])
    assert widths[1] == pytest.approx(widths[0], rel=0.01)


def test_spread_is_the_usual_one_for_ordinary_data_however_it_arrives():
    values = np.random.default_rng(1).normal(3, 2, 3_000_000)
    spread = Spread()
    for part in np.array_split(values, 77):
        spread.add(part)
    assert spread.value() == pytest.approx(2, rel=0.01)
    two = Spread()
    two.add(np.array([1.0] * 90 + [2.0] * 10))  # the middle half is a single value
    assert two.value() == pytest.approx(0.3)


def quiet(errors: int, limit: float = -0.01, per_unit: float | None = 1.0):
    def arm(n, wins, bad):
        return ArmTotals(n, (float(wins), float(bad)), (float(wins), float(bad)))

    metrics = [LiveMetric("bought", 1, 0.0), LiveMetric("errors", -1, limit, per_unit)]
    stage = StageTotals(0.5, arm(20_000, 2_400, errors), arm(20_000, 2_000, 0))
    return decide(RolloutPlan((0.5,)), metrics, [stage])


def test_a_guardrail_that_never_fires_can_still_complete():
    done = quiet(0)
    assert done.action is Action.COMPLETE
    assert done.metrics[1].low == pytest.approx(-(np.log(200) / (1 - np.exp(-1))) / 20_000)
    assert quiet(4).action is Action.COMPLETE


def test_quiet_does_not_mean_anything_goes():
    assert quiet(0, limit=-0.0001).action is Action.HOLD  # 20,000 users cannot prove that
    assert quiet(0, per_unit=None).action is Action.HOLD  # not known to be a yes/no outcome


def test_quiet_metrics_are_rarely_passed_when_they_are_at_their_limit():
    rng, p, wrong = np.random.default_rng(2), 0.002, 0
    for _ in range(300):
        events = np.cumsum(rng.binomial(500, p, 12))
        for step, seen in enumerate(events, 1):
            n = 500 * step
            arms = [ArmTotals(n, (float(e),), (float(e),)) for e in (seen, 0)]
            live = [LiveMetric("errors", -1, -p, 1.0)]
            if decide(RolloutPlan((0.5,), 2), live, [StageTotals(0.5, *arms)]).metrics[
                0
            ].outcome == "pass":  # fmt: skip
                wrong += 1
                break
    assert wrong <= 6  # promised: at most 0.5%, here over 300 whole rollouts


def test_pairs_of_groups_find_harm_that_each_group_hides(tmp_path):
    n, rng = 24_000, np.random.default_rng(8)
    device, country = rng.choice(["phone", "pc"], n), rng.choice(["US", "DE"], n)
    better = (device == "phone") == (country == "US")
    action = rng.choice(["a", "b"], n)
    rate = 0.3 + np.where(action == "b", np.where(better, 0.25, -0.15), 0.0)
    ids = [str(i) for i in range(n)]
    log = {"decision_id": ids, "action": action, "propensity": [0.5] * n}
    log |= {"device": device, "country": country, "won": (rng.random(n) < rate).astype(int)}
    pacsv.write_csv(pa.table(log), tmp_path / "l.csv")
    pacsv.write_csv(
        pa.table({"decision_id": ids, "p_a": [0.0] * n, "p_b": [1.0] * n}), tmp_path / "c.csv"
    )
    text = (
        'name = "x"\n[[metrics]]\nname = "won"\nrole = "primary"\nmin_improvement = 0.0\n'
        'segment_min_improvement = -0.05\n[segments]\ncolumns = ["device", "country"]\n'
    )
    single, crossed = parse_policy(text), parse_policy(text + "pairs = true\n")
    assert rules_id(single) != rules_id(crossed)

    def hurt(policy):
        found = estimate(FileSource(tmp_path / "l.csv", tmp_path / "c.csv", policy), policy)
        return {g.value for g in found.segments if g.metrics[0].outcome == "fail"}

    assert hurt(single) == set()
    assert hurt(crossed) == {"phone \u00d7 DE", "pc \u00d7 US"}


def test_old_logs_keep_their_rules():
    """The identity of rules decides whether a log was judged before. It must not move."""
    text = (
        'name = "x"\n[[metrics]]\nname = "won"\nrole = "primary"\nmin_improvement = 0.0\n'
        '[segments]\ncolumns = ["device", "country"]\n'
    )
    plain = parse_policy(text)
    assert rules_id(plain) == rules_id(parse_policy(text + "pairs = false\n"))
    with pytest.raises(ContractError, match="pairs"):
        parse_policy(text.replace(', "country"', "") + "pairs = true\n")


# ------------------------------------------------------------------------------- the client kit


def test_export_from_several_workers_is_in_time_order(tmp_path):
    writers = [DecisionLogger(tmp_path / "events") for _ in range(2)]
    for i in range(8):
        writer, at = writers[i % 2], float(i)
        writer.log_decision("a", 0.5, {"x": 1.0}, decision_id=f"d{i}", at=at)
        writer.log_outcome(f"d{i}", {"won": 1}, at=at)
    writers[0].export(tmp_path / "log.csv", metrics=["won"], window=None, missing="error", now=99)
    assert pacsv.read_csv(tmp_path / "log.csv")["decision_id"].to_pylist() == [
        f"d{i}" for i in range(8)
    ]


def test_allowed_may_be_a_generator():
    explorer = Explorer(["a", "b", "c"], epsilon=0.5, seed=1)
    assert explorer.choose([1, 2, 3], allowed=(a for a in ["b"])).action == "b"


# ------------------------------------------------------------------- command line and storage


def old_windows_pipe(monkeypatch) -> io.BytesIO:
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))
    return raw


def test_a_new_key_is_shown_whatever_its_name(tmp_path, monkeypatch):
    raw = old_windows_pipe(monkeypatch)
    db = str(tmp_path / "a.db")
    assert main(["keys", "create", "--name", "CI \u2192 prod", "--role", "viewer", "--db", db]) == 0
    sys.stdout.flush()
    assert "CI \u2192 prod" in raw.getvalue().decode()


def test_an_approval_is_not_an_error_because_of_its_name(files, tmp_path, monkeypatch):
    logs, candidate, policy = files
    named = tmp_path / "p.toml"
    text = policy.read_text(encoding="utf-8").replace("Offer model v2", "Ranker \u2192 v2")
    named.write_text(text, encoding="utf-8")
    old_windows_pipe(monkeypatch)
    given = ["--logs", str(logs), "--candidate", str(candidate), "--policy", str(named)]
    assert main(["evaluate", *given, "--db", str(tmp_path / "a.db")]) == 0


def test_a_run_is_closed_once_the_database_can_be_written_again(tmp_path, monkeypatch):
    broken = {"on": True}
    real = Store.fail

    def crash(job):
        raise RuntimeError("disk full")

    def fail(self, run, error, again=False):
        if broken["on"]:
            raise OSError("disk full")
        real(self, run, error, again)

    monkeypatch.setattr(service, "judge_job", crash)
    monkeypatch.setattr(Store, "fail", fail)
    with TestClient(create_app(tmp_path / "a.db"), base_url="http://127.0.0.1") as client:
        run = client.post("/api/demo/better").json()["id"]
        path = f"/api/evaluations/{run}"
        for _ in range(100):
            if client.get(path).json()["status"] != "running":
                break
        assert client.get(path).json()["status"] == "running"
        broken["on"] = False
        for _ in range(200):
            if client.get(path).json()["status"] == "failed":
                break
            hindsight.api.time.sleep(0.05)
        assert client.get(path).json()["status"] == "failed"


def test_customer_data_of_a_killed_server_is_removed(tmp_path):
    left = tmp_path / "a.db-uploads" / "tmp1"
    left.mkdir(parents=True)
    (left / "logs.csv").write_text("secret")
    with TestClient(create_app(tmp_path / "a.db"), base_url="http://127.0.0.1"):
        assert not left.exists()


# --------------------------------------------------------------------------------------- replay


@pytest.fixture(scope="module")
def record(files, tmp_path_factory):
    folder = tmp_path_factory.mktemp("record")
    store = Store(folder / "a.db")
    logs, candidate, policy = files
    job = service.prepare(store, logs, candidate, policy.read_text(encoding="utf-8"), "cli")
    service.execute(store, job)
    return store.get(job.run)


def replayed(record, files, tmp_path, *extra) -> int:
    path = tmp_path / "record.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return main(
        ["replay", str(path), "--logs", str(files[0]), "--candidate", str(files[1]), *extra]
    )


def test_a_verdict_can_be_recomputed_without_the_database(record, files, tmp_path, capsys):
    assert replayed(record, files, tmp_path) == 0
    assert "Same result" in capsys.readouterr().out


def test_replay_notices_a_changed_number_and_a_changed_verdict(record, files, tmp_path, capsys):
    changed = json.loads(json.dumps(record))
    changed["report"]["metrics"][0]["dr"]["estimate"] += 0.001
    assert replayed(changed, files, tmp_path) == 1
    assert "metrics[0].dr.estimate" in capsys.readouterr().out
    assert replayed({**record, "report": {**record["report"], "verdict": "block"}}, files, tmp_path)


def test_replay_does_not_blame_the_record_for_another_version(record, files, tmp_path, capsys):
    report = json.loads(json.dumps(record["report"]))
    report["metrics"][0]["dr"]["low"] -= 0.01
    assert replayed({**record, "report": report}, files, tmp_path) == 1
    assert "Versions can calculate differently" not in capsys.readouterr().out
    report["version"] = "2.7.1-other"
    assert replayed({**record, "report": report}, files, tmp_path) == 1
    out = capsys.readouterr().out
    assert "Recorded by version 2.7.1-other" in out
    assert "does not mean that the record was changed" in out


def test_replay_refuses_other_files_and_old_records(record, files, tmp_path, capsys):
    assert replayed({**record, "logs_sha256": "0" * 64}, files, tmp_path) == 3
    report = {k: v for k, v in record["report"].items() if k != "inputs"}
    assert replayed({**record, "report": report}, files, tmp_path) == 3
    assert "1.1" in capsys.readouterr().err


# ------------------------------------------------------------------------------------ the demos


def test_the_cheaper_router_is_approved(tmp_path):
    logs, candidate, path = write_demo("llm-router", tmp_path, 30_000)
    store = Store(tmp_path / "a.db")
    job = service.prepare(store, logs, candidate, path.read_text(encoding="utf-8"), "cli")
    report = service.execute(store, replace(job))
    assert report["verdict"] == "approve"
    assert load_policy(path).metrics[0].name == "cost_cents"


@pytest.mark.parametrize(("effect", "state"), [("good", "running"), ("harmful", "rolled_back")])
def test_simulated_traffic_understands_costs(tmp_path, effect, state):
    with TestClient(create_app(tmp_path / "a.db"), base_url="http://127.0.0.1") as client:
        run = client.post("/api/demo/llm-router").json()["id"]
        for _ in range(400):
            if client.get(f"/api/evaluations/{run}").json()["status"] != "running":
                break
            hindsight.api.time.sleep(0.05)
        started = client.post(
            "/api/rollouts", json={"evaluation_id": run, "plan": {"decisions_per_unit": 3}}
        )
        assert started.status_code == 201, started.text
        path = f"/api/rollouts/{started.json()['id']}"
        for _ in range(3):
            if client.get(path).json()["state"] == "running":
                client.post(f"{path}/simulate", json={"effect": effect})
        view = client.get(path).json()
        assert view["state"] == state
        cost = view["decision"]["metrics"][0]["estimate"]
        assert (cost > 0) == (effect == "good")
