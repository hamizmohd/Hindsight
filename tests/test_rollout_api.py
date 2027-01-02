import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from hindsight import rollout as ro
from hindsight import service
from hindsight.api import create_app
from hindsight.cli import main
from hindsight.demo import write_demo
from hindsight.rollout import ArmTotals, LiveMetric, RolloutPlan, StageTotals, decide
from hindsight.store import Store

BASE = "http://localhost"
METRICS = [
    ("converted", "primary", "increase", 0.0, 0.2),
    ("complained", "guardrail", "decrease", -0.01, 0.03),
]
PLAN = {"stages": [0.2, 0.5], "min_units_per_stage": 100, "decisions_per_unit": 1}


def approved(
    store, verdict="approve", origin="api", name="Offer model", project="default", cluster=None
):
    """A finished evaluation without paying for a real one."""
    metrics = [
        {
            "name": n,
            "role": role,
            "direction": direction,
            "min_improvement": limit,
            "logged_mean": mean,
            "outcome": "pass",
            "dr": {"estimate": 0.01, "low": 0.005, "high": 0.015},
        }
        for n, role, direction, limit, mean in METRICS
    ]
    report = {"verdict": verdict, "name": name, "metrics": metrics, "approval_screen": 4}
    report["policy"] = {"columns": {"cluster": cluster}}
    report["diagnostics"] = {"decisions": 5000, "independent_units": 1000}
    # This run looks like one of a server, which would hold it. Otherwise a real one closes it.
    with (
        patch("hindsight.database._OnlyServer.alive", return_value=True),
        patch("hindsight.postgres._Presence.alive", return_value=True),
    ):
        run = store.begin(
            origin=origin,
            name=name,
            logs_sha="s",
            fingerprint=name,
            candidate_sha="c",
            policy_toml='name = "x"',
            rules="r",
            project=project,
        )[0]
        store.finish(run, report)
    return run


def once(n, hits):
    return {
        "count": n,
        "total": hits,
        "total_squares": hits,
        "assigned": n,
        "decisions": n,
        "reported": n,
        "decision_squares": n,
        "decision_products": hits,
    }


def arm(count, converted=0.2, complained=0.03):
    hits = [round(count * converted), round(count * complained)]
    return once(count, hits)


def observation(key, candidate=None, control=None):
    return {"key": key, "candidate": candidate or arm(200), "control": control or arm(800)}


def wait(client, run):
    for _ in range(300):
        item = client.get(f"/api/evaluations/{run}").json()
        if item["status"] != "running":
            return item
        time.sleep(0.1)
    raise AssertionError("evaluation did not finish")


@pytest.fixture
def app(tmp_path):
    with TestClient(create_app(tmp_path / "r.db"), base_url=BASE) as client:
        yield client, Store(tmp_path / "r.db")


def start(client, store, **kw):
    body = {"evaluation_id": approved(store, **kw), "plan": PLAN}
    response = client.post("/api/rollouts", json=body)
    assert response.status_code == 201, response.text
    return response.json()


def test_a_server_that_looks_for_lost_runs_leaves_those_of_these_tests_alone(tmp_path, monkeypatch):
    # It looks every 5 seconds, and now and then that was just between the two halves of `approved`.
    finish = Store.finish

    def later(*args):
        time.sleep(0.1)
        finish(*args)

    monkeypatch.setattr(Store, "finish", later)
    monkeypatch.setattr("hindsight.api.WATCH_SECONDS", 0.001)
    with TestClient(create_app(tmp_path / "r.db"), base_url=BASE):
        for each in range(5):
            approved(Store(tmp_path / "r.db"), name=f"m{each}")


def test_only_an_approval_starts_one_rollout(app):
    client, store = app
    for verdict in ("block", "insufficient_evidence"):
        run = approved(store, verdict, name=verdict)
        assert client.post("/api/rollouts", json={"evaluation_id": run}).status_code == 409
    assert client.post("/api/rollouts", json={"evaluation_id": "no"}).status_code == 404
    run = approved(store)
    for plan in ({"stages": [0.5, 0.1]}, {"alpha": 2}, {"surprise": 1}, {"stages": "x"}):
        body = {"evaluation_id": run, "plan": plan}
        assert client.post("/api/rollouts", json=body).status_code == 422
    extra = {"evaluation_id": run, "metrics": []}  # limits never come from the client
    assert client.post("/api/rollouts", json=extra).status_code == 422
    body = {"evaluation_id": run, "plan": {"decisions_per_unit": 1}}
    rollout = client.post("/api/rollouts", json=body).json()
    assert rollout["plan"]["stages"] == [0.01, 0.05, 0.25, 0.5]
    assert rollout["metrics"][1] == {
        "name": "complained",
        "direction": "decrease",
        "min_improvement": -0.01,
        "min_improvement_per_decision": -0.01,
        "role": "guardrail",
    }
    assert (rollout["state"], rollout["decision"], rollout["traffic_share"]) == (
        "running",
        None,
        0.01,
    )
    assert client.post("/api/rollouts", json={"evaluation_id": run}).status_code == 409
    assert client.get(f"/api/evaluations/{run}").json()["rollout_id"] == rollout["id"]
    assert client.get("/api/rollouts").json()[0]["id"] == rollout["id"]
    assert client.get("/api/rollouts?project=other").json() == []
    assert client.get("/api/rollouts/nope").status_code == 404


def test_observations_are_idempotent_and_validated(app):
    client, store = app
    url = f"/api/rollouts/{start(client, store)['id']}"
    first = client.post(f"{url}/observations", json=observation("k1")).json()
    again = client.post(f"{url}/observations", json=observation("k1")).json()
    assert again == first
    assert len(again["history"]) == 1
    changed = observation("k1", candidate=arm(201))
    assert client.post(f"{url}/observations", json=changed).status_code == 409

    good = arm(10)
    for bad in (
        {**good, "count": -1},
        {**good, "count": 1.5},
        {**good, "total": [1]},
        {**good, "total": [50, 0]},  # more successes squared than units can give
        {**good, "total_squares": [-1, 0]},
    ):
        response = client.post(f"{url}/observations", json=observation("bad", candidate=bad))
        assert response.status_code == 422, bad
    nan = json.dumps(observation("nan")).replace("[40, 6]", "[NaN, 6]", 1)
    headers = {"Content-Type": "application/json"}
    assert client.post(f"{url}/observations", content=nan, headers=headers).status_code == 422
    stale = {**observation("stale"), "stage": 1}
    assert client.post(f"{url}/observations", json=stale).status_code == 409
    huge = client.post(f"{url}/observations", content=b" " * 2_000_000, headers=headers)
    assert huge.status_code == 413
    assert client.get(url).json() == first  # nothing refused left a trace
    # A refused key was not consumed.
    assert client.post(f"{url}/observations", json=observation("bad")).status_code == 200


def test_advance_complete_and_final_states(app):
    client, store = app
    url = f"/api/rollouts/{start(client, store)['id']}"
    assert client.post(f"{url}/advance").status_code == 409  # nothing observed yet
    lift = observation("s0", arm(4000, 0.3, 0.02), arm(16000))
    state = client.post(f"{url}/observations", json=lift).json()
    assert (state["decision"]["action"], state["traffic_share"]) == ("advance", 0.2)
    state = client.post(f"{url}/advance").json()
    assert (state["stage"], state["traffic_share"], state["decision"]["action"]) == (1, 0.5, "hold")
    assert client.post(f"{url}/advance").status_code == 409  # cannot skip a stage
    done = observation("s1", arm(8000, 0.3, 0.02), arm(8000))
    state = client.post(f"{url}/observations", json=done).json()
    assert (state["state"], state["traffic_share"], state["simulatable"]) == ("completed", 1, False)
    assert [h["stage"] for h in state["history"]] == [0, 1, 1]
    assert client.post(f"{url}/observations", json=done).json() == state  # a late retry is fine
    assert client.post(f"{url}/observations", json=observation("new")).status_code == 409
    assert client.post(f"{url}/abort", json={"reason": "late"}).status_code == 409
    actions = [e["action"] for e in client.get("/api/audit").json()]
    assert {"rollout.started", "rollout.advanced", "rollout.completed"} <= set(actions)
    assert client.get("/api/audit/verify").json()["ok"]


def test_harm_rolls_back_for_good(app):
    client, store = app
    url = f"/api/rollouts/{start(client, store)['id']}"
    harm = observation("h", arm(2000, 0.08, 0.12), arm(8000))
    state = client.post(f"{url}/observations", json=harm).json()
    assert (state["state"], state["traffic_share"]) == ("rolled_back", 0)
    assert client.post(f"{url}/advance").status_code == 409
    assert client.post(f"{url}/observations", json=observation("again")).status_code == 409


def test_advice_from_before_an_update_is_judged_again_before_it_counts(app, monkeypatch):
    client, store = app
    rollout = start(client, store)["id"]
    judge = ro.judge_metrics

    def blind(*args):  # until 2.7.0, too few expected events hid even clear harm
        return tuple(
            replace(m, outcome="uncertain") if m.outcome == "fail" else m for m in judge(*args)
        )

    harm = observation("a", arm(400, complained=0.1), arm(1600, complained=0.001))
    with monkeypatch.context() as old:
        old.setattr(ro, "judge_metrics", blind)
        seen = client.post(f"/api/rollouts/{rollout}/observations", json=harm).json()
        assert seen["decision"]["action"] == "advance"
    after = client.post(f"/api/rollouts/{rollout}/advance").json()
    assert after["state"] == "rolled_back"
    assert after["traffic_share"] == 0


def test_abort_needs_a_reason(app):
    client, store = app
    url = f"/api/rollouts/{start(client, store)['id']}"
    assert client.post(f"{url}/abort", json={"reason": "  "}).status_code == 422
    state = client.post(f"{url}/abort", json={"reason": "incident"}).json()
    assert (state["state"], state["traffic_share"]) == ("aborted", 0)
    assert client.get("/api/audit?limit=1").json()[0]["detail"] == {"reason": "incident"}


def test_simulation_is_for_demos_only(app):
    client, store = app
    real = start(client, store)
    assert not real["simulatable"]
    refused = client.post(f"/api/rollouts/{real['id']}/simulate", json={"effect": "good"})
    assert refused.status_code == 409
    assert client.get(f"/api/rollouts/{real['id']}").json()["history"] == []
    for effect, final in (("good", "completed"), ("harmful", "rolled_back")):
        state = start(client, store, origin="demo", name=effect)
        assert state["simulatable"]
        url = f"/api/rollouts/{state['id']}"
        for _ in range(12):
            if state["state"] != "running":
                break
            if state["decision"] and state["decision"]["action"] == "advance":
                state = client.post(f"{url}/advance").json()
            state = client.post(f"{url}/simulate", json={"effect": effect}).json()
        assert state["state"] == final
    bad = client.post(f"/api/rollouts/{real['id']}/simulate", json={"effect": "great"})
    assert bad.status_code == 422


def test_racing_requests_stay_consistent(tmp_path):
    store = Store(tmp_path / "r.db")
    rollout = service.start_rollout(store, approved(store), PLAN, "x")["id"]
    ten = arm(100), arm(400)

    def send(i):
        # Every key is sent twice at once, as a client retrying too early would.
        return service.observe(Store(store.target), rollout, f"k{i // 2}", *ten, "x")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(send, range(20)))
    state = service.rollout_view(store, rollout)
    assert len(state["history"]) == 10
    with store.read() as db:
        totals = json.loads(db.execute("SELECT totals FROM rollouts").fetchone()[0])
    assert totals[0]["candidate"]["count"] == 1000

    def move(_):
        try:
            service.advance(Store(store.target), rollout, "x")
            return True
        except service.Conflict:
            return False

    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(move, range(8))) == 1
    assert service.rollout_view(store, rollout)["stage"] == 1
    assert store.verify_events()["ok"]


def test_cli_and_server_share_a_rollout(app, tmp_path, capsys):
    client, store = app
    db = ["--db", str(store.target)]
    run = approved(store)
    command = ["rollout", "start", run, "--stages", "0.2,0.5", "--min-units", "100", *db]
    assert main(command) == 3  # the limits need to know what a unit is
    command += ["--decisions-per-unit", "1"]
    assert main(command) == 0
    rollout = client.get("/api/rollouts").json()[0]["id"]
    file = tmp_path / "obs.json"
    file.write_text(json.dumps(observation("c1")), encoding="utf-8")
    assert main(["rollout", "observe", rollout, "--file", str(file), *db]) == 0
    assert client.get(f"/api/rollouts/{rollout}").json()["decision"]["action"] == "advance"
    assert main(["rollout", "status", rollout, *db]) == 0
    assert main(["rollout", "advance", rollout, *db]) == 0
    assert main(["rollout", "advance", rollout, *db]) == 3
    file.write_text("{}", encoding="utf-8")
    assert main(["rollout", "observe", rollout, "--file", str(file), *db]) == 3
    capsys.readouterr()
    assert main(["rollout", "abort", rollout, "--reason", "stop", *db]) == 0
    assert main(["rollout", "status", rollout, "--json", *db]) == 1
    assert '"state": "aborted"' in capsys.readouterr().out
    assert main(["rollout", "status", "nope", *db]) == 3


def test_decisions_match_decide_on_hand_computed_totals(app):
    client, store = app
    url = f"/api/rollouts/{start(client, store)['id']}"
    plan = RolloutPlan(stages=(0.2, 0.5), min_units_per_stage=100)
    live = [LiveMetric("converted", 1.0, 0.0), LiveMetric("complained", -1.0, -0.01)]

    def snapshot(share, candidate, control):
        arms = (ArmTotals(n, (a, b), (a, b)) for n, a, b in (candidate, control))
        return StageTotals(share, *arms)

    def post(key, candidate, control):
        arms = [once(n, [a, b]) for n, a, b in (candidate, control)]
        body = observation(key, *arms)
        return client.post(f"{url}/observations", json=body).json()

    post("a", (500, 110, 14), (2000, 400, 60))
    state = post("b", (300, 70, 8), (1200, 236, 37))
    first = snapshot(0.2, (800, 180, 22), (3200, 636, 97))
    assert state["decision"] == decide(plan, live, [first]).to_dict()
    assert state["decision"]["action"] == "advance"

    state = client.post(f"{url}/advance").json()
    carried = snapshot(0.5, (800, 180, 22), (3200, 636, 97))
    assert state["decision"] == decide(plan, live, [first, carried]).to_dict()

    state = post("c", (1000, 260, 25), (1000, 190, 31))
    second = snapshot(0.5, (1800, 440, 47), (4200, 826, 128))
    expected = decide(plan, live, [first, second]).to_dict()
    assert state["decision"] == expected
    assert (expected["stage"], state["stage"]) == (1, 1)
    assert state["history"][-1]["decision"] == expected


def test_real_evaluation_to_demo_rollout(tmp_path):
    files = write_demo("better", tmp_path / "in", 6_000)
    db, out = tmp_path / "p.db", tmp_path / "out.html"
    args = ["evaluate", "--logs", str(files[0]), "--candidate", str(files[1])]
    args += ["--policy", str(files[2]), "--db", str(db)]
    assert main([*args, "--project", "nope"]) == 3
    assert main([*args, "--report", str(tmp_path / "out.pdf")]) == 3
    assert Store(db).recent() == []
    assert main([*args, "--report", str(out)]) == 0
    assert "APPROVE" in out.read_text(encoding="utf-8")
    with TestClient(create_app(db), base_url=BASE) as client:
        client.post("/api/projects", json={"slug": "web", "name": "Web"})
        names = ("logs", "candidate", "policy")
        upload = {k: (p.name, p.read_bytes()) for k, p in zip(names, files, strict=True)}
        sent = client.post("/api/evaluations", files=upload, data={"project": "web"}).json()
        item = wait(client, sent["id"])
        assert (item["project"], item["actor"], item["origin"]) == ("web", "local", "api")
        assert item["rollout_id"] is None
        row = client.get("/api/evaluations?project=web&verdict=approve&q=Offer").json()[0]
        assert row["primary"]["name"] == "converted"
        demo = wait(client, client.post("/api/demo/better?project=web").json()["id"])
        assert demo["origin"] == "demo"
        run = client.post(
            "/api/rollouts", json={"evaluation_id": demo["id"], "plan": {"decisions_per_unit": 3}}
        ).json()
        assert (run["project"], run["simulatable"]) == ("web", True)
        url = f"/api/rollouts/{run['id']}/simulate"
        run = client.post(url, json={"effect": "good"}).json()
        assert run["decision"]["action"] == "advance"


def test_view_counts_units_of_the_current_step_and_names_each_role(app):
    client, store = app
    made = client.post(
        "/api/rollouts",
        json={"evaluation_id": approved(store, origin="demo"), "plan": PLAN},
    ).json()
    path = f"/api/rollouts/{made['id']}"
    assert client.get(path).json()["units"] == {"candidate": 0, "control": 0}
    client.post(f"{path}/simulate", json={"effect": "good"})
    first = client.get(path).json()
    assert min(first["units"].values()) >= 100
    assert [m["role"] for m in first["metrics"]] == ["primary", "guardrail"]
    assert client.post(f"{path}/advance").status_code == 200
    assert client.get(path).json()["units"] == {"candidate": 0, "control": 0}


def test_a_person_confirms_the_router_once_and_it_is_audited(app):
    client, store = app
    made = client.post(
        "/api/rollouts", json={"evaluation_id": approved(store, origin="demo"), "plan": PLAN}
    ).json()
    path = f"/api/rollouts/{made['id']}"
    assert client.post(f"{path}/router-checked").status_code == 409  # still running
    client.post(f"{path}/abort", json={"reason": "wrong setup"})
    assert client.get(path).json()["router_checked"] is None
    for _ in range(2):
        assert client.post(f"{path}/router-checked").json()["router_checked"]["by"]
    actions = [e["action"] for e in client.get("/api/audit").json()]
    assert actions.count("rollout.router_checked") == 1
    assert client.get("/api/audit/verify").json()["ok"]
    assert client.get(path).json()["state"] == "aborted"


def test_the_order_of_live_totals_is_explained(app, capsys):
    """Totals have no names. In a wrong order, a harmful model can complete its rollout."""
    client, store = app
    arm = client.get("/openapi.json").json()["components"]["schemas"]["Arm"]["properties"]
    assert "in the order of the rollout's `metrics`" in arm["total"]["description"]
    with pytest.raises(SystemExit):
        main(["rollout", "observe", "--help"])
    assert "order of the metrics" in " ".join(capsys.readouterr().out.split())

    def arm_of(count, converted, complained):  # the names are true, their order is not
        return once(count, [complained, converted])

    rollout = service.start_rollout(store, approved(store), PLAN, "cli")["id"]
    for step in range(2):  # fewer conversions and twice the complaints: 17% and 4%, not 20% and 2%
        share = PLAN["stages"][step]
        new, old = round(20_000 * share), round(20_000 * (1 - share))
        body = {
            "candidate": arm_of(new, new * 17 // 100, new * 4 // 100),
            "control": arm_of(old, old * 20 // 100, old * 2 // 100),
        }
        view = service.observe(store, rollout, f"k{step}", body["candidate"], body["control"], "x")
        if step == 0:
            service.advance(store, rollout, "x")
    assert view["state"] == "completed"
