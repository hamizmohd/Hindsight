"""What a project allows in the plan of a rollout. Whoever approves a model sees it."""

import pytest
import test_rollout_api
from fastapi.testclient import TestClient
from test_approvals import store, submitted
from test_rollout_api import BASE, approved

from hindsight import approvals, service
from hindsight.api import create_app
from hindsight.bounds import SAFE, Bounds
from hindsight.cli import main
from hindsight.errors import ContractError
from hindsight.store import Conflict

__all__ = ["store"]

PLAN = {"decisions_per_unit": 1}


def ready(store):
    run = submitted(store)
    approvals.approve(store, run, "ben")
    return run


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"stages": [0.9999]}, r"first step.*at most 5%.*99\.99%"),
        ({"stages": [0.06, 0.5]}, "first step"),
        ({"min_units_per_stage": 2}, "at least 500"),
        ({"alpha": 0.25}, "alpha of at most 0.05"),
        ({"max_fallback_share": 0.5}, "at most 5%"),
        ({"max_split_imbalance_p": 1e-300}, "wrong split"),
    ],
)
def test_an_approved_model_cannot_start_with_a_reckless_plan(store, change, said):
    run = ready(store)
    with pytest.raises(Conflict, match=said):
        service.start_rollout(store, run, {**PLAN, **change}, "ana")
    assert service.start_rollout(store, run, PLAN, "ana")["state"] == "running"


def test_every_broken_bound_is_named(store):
    plan = {**PLAN, "stages": [0.5], "min_units_per_stage": 10, "alpha": 0.2}
    with pytest.raises(Conflict, match=r"first step.*500.*alpha"):
        service.start_rollout(store, ready(store), plan, "ana")


def test_an_admin_sets_other_bounds_and_the_approver_sees_them(store):
    run = submitted(store)
    assert approvals.view(store, run, "ben")["bounds"] == SAFE.to_dict()
    wide = Bounds(0.2, 100, 0.1, 0.1)
    store.set_bounds("default", wide, "cy")
    assert approvals.view(store, run, "ben")["bounds"] == wide.to_dict()
    approvals.approve(store, run, "ben")
    plan = {**PLAN, "stages": [0.2, 0.5], "min_units_per_stage": 100, "alpha": 0.1}
    assert service.start_rollout(store, run, plan, "ana")["state"] == "running"
    (event,) = [e for e in store.events() if e["action"] == "project.bounds_changed"]
    assert event["actor"] == "cy" and event["detail"]["bounds"] == wide.to_dict()
    assert store.verify_events()["ok"], store.verify_events()


def test_bounds_widened_after_an_approval_need_a_new_one(store):
    run = ready(store)
    store.set_bounds("default", Bounds(max_first_share=0.9), "cy")
    plan = {**PLAN, "stages": [0.9]}
    with pytest.raises(Conflict, match=r"ben approved.*5%"):
        service.start_rollout(store, run, plan, "ana")
    approvals.withdraw(store, run, "ben")
    approvals.approve(store, run, "ben")
    service.start_rollout(store, run, plan, "ana")


def test_an_approval_that_saw_no_bounds_covers_only_the_usual_ones(store):
    """Versions before 2.10 kept no bounds with an approval."""
    run = ready(store)
    with store.write() as db:
        db.execute("UPDATE approvals SET bounds = NULL")
    store.set_bounds("default", Bounds(max_first_share=0.9), "cy")
    with pytest.raises(Conflict, match=r"ben approved.*5%"):
        service.start_rollout(store, run, {**PLAN, "stages": [0.9]}, "ana")
    service.start_rollout(store, run, PLAN, "ana")


def test_a_submitter_cannot_multiply_the_loss_that_was_approved(store):
    """The log shows one decision per user and the approver a loss of 1 point for each. Saying 4
    only means that several events of one user are expected."""
    run = ready(store)
    made = service.start_rollout(store, run, {"decisions_per_unit": 4}, "ana")
    complained = next(m for m in made["metrics"] if m["name"] == "complained")
    assert complained["min_improvement"] == complained["min_improvement_per_decision"] == -0.01
    store.set_approvals("default", 0, "cy")
    alone = service.start_rollout(store, submitted(store), {"decisions_per_unit": 4}, "ana")
    assert alone["metrics"][1]["min_improvement"] == pytest.approx(-0.04)


def test_bounds_narrowed_after_an_approval_count_at_once(store):
    store.set_bounds("default", Bounds(max_first_share=0.9), "cy")
    run = ready(store)
    store.set_bounds("default", None, "cy")
    with pytest.raises(Conflict, match="first step"):
        service.start_rollout(store, run, {**PLAN, "stages": [0.9]}, "ana")


def test_without_approvals_only_bounds_that_an_admin_set_count(store):
    store.set_approvals("default", 0, "cy")
    plan = {**PLAN, "stages": [0.5]}
    service.start_rollout(store, approved(store, name="one"), plan, "ana")
    store.set_bounds("default", SAFE, "cy")
    with pytest.raises(Conflict, match="first step"):
        service.start_rollout(store, approved(store, name="two"), plan, "ana")


def test_a_demo_has_no_bounds(store):
    run = submitted(store, origin="demo")
    service.start_rollout(store, run, {**PLAN, "stages": [0.5]}, "ana")


@pytest.mark.parametrize(
    "bad",
    [
        {"max_first_share": 0},
        {"max_first_share": 1},
        {"max_first_share": True},
        {"min_units_per_stage": 1},
        {"min_units_per_stage": 10.5},
        {"max_alpha": 0.3},
        {"max_alpha": float("nan")},
        {"max_fallback_share": 0.6},
    ],
)
def test_bounds_that_make_no_sense_are_refused(bad):
    with pytest.raises(ContractError):
        Bounds(**bad)


def test_bounds_on_the_command_line(store, capsys):
    db = str(store.target)
    set_them = ["project", "bounds", "default", "--first-step", "0.1", "--db", db]
    assert main(set_them) == 0
    assert "at most 10%" in capsys.readouterr().out
    assert store.projects()[0]["rollout_bounds"] == Bounds(max_first_share=0.1).to_dict()
    assert main(["project", "bounds", "default", "--alpha", "0.01", "--db", db]) == 0
    both = Bounds(max_first_share=0.1, max_alpha=0.01).to_dict()
    assert store.projects()[0]["rollout_bounds"] == both
    assert main(["project", "bounds", "default", "--reset", "--db", db]) == 0
    assert store.projects()[0]["rollout_bounds"] == SAFE.to_dict()  # approvals are needed here


def test_a_refused_change_leaves_the_bounds_as_they_were(store):
    client = TestClient(create_app(store.target), base_url=BASE)
    before = store.projects()[0]
    change = {"approvals_needed": 5, "rollout_bounds": {"max_first_share": 0.5}}  # too few people
    assert client.patch("/api/projects/default", json=change).status_code == 409
    assert store.projects()[0] == before


def gaining(store, monkeypatch, logged=5.0):
    """An approved model that must gain 2 points per decision, from a log with 5 for each user."""
    metrics = [("converted", "primary", "increase", 0.02, 0.05)]
    monkeypatch.setattr(test_rollout_api, "METRICS", metrics)
    monkeypatch.setattr(service, "_logged_per_unit", lambda report: logged)
    return ready(store)


def test_a_submitter_cannot_lower_the_gain_that_was_approved(store, monkeypatch):
    run = gaining(store, monkeypatch)
    with pytest.raises(Conflict, match=r"gain.*5 decisions"):
        service.start_rollout(store, run, {"decisions_per_unit": 1}, "ana")
    made = service.start_rollout(store, run, {"decisions_per_unit": 4.9}, "ana")
    assert made["metrics"][0]["min_improvement"] == pytest.approx(0.1)


def test_more_decisions_than_logged_ask_for_a_larger_gain(store, monkeypatch):
    run = gaining(store, monkeypatch)
    made = service.start_rollout(store, run, {"decisions_per_unit": 10}, "ana")
    assert made["metrics"][0]["min_improvement"] == pytest.approx(0.2)


def test_bounds_that_are_left_out_stay_as_they_are(store):
    client = TestClient(create_app(store.target), base_url=BASE)
    store.set_bounds("default", Bounds(0.01, 5000, 0.01, 0.01), "cy")
    change = {"rollout_bounds": {"max_alpha": 0.02}}
    said = client.patch("/api/projects/default", json=change)
    assert said.json()["rollout_bounds"] == Bounds(0.01, 5000, 0.02, 0.01).to_dict()


@pytest.mark.parametrize(
    ("slug", "change", "code"),
    [
        ("nowhere", {"approvals_needed": None}, 422),
        ("default", {"approvals_needed": None}, 422),
        ("nowhere", {"approvals_needed": 0}, 404),
    ],
)
def test_a_change_of_nothing_is_refused(store, slug, change, code):
    client = TestClient(create_app(store.target), base_url=BASE)
    assert client.patch(f"/api/projects/{slug}", json=change).status_code == code


def test_an_approval_covers_only_the_bounds_that_were_shown(store):
    """An admin may widen them while someone reads the report."""
    run = submitted(store)
    client = TestClient(create_app(store.target), base_url=BASE)
    url = f"/api/evaluations/{run}/approval"
    head = {"Authorization": f"Bearer {store.keys['ben']['secret']}"}
    seen = client.get(f"/api/evaluations/{run}", headers=head).json()["release"]["bounds"]
    store.set_bounds("default", Bounds(max_first_share=0.9), "cy")
    late = client.post(url, json={"bounds": seen}, headers=head)
    assert late.status_code == 409 and "changed" in late.json()["detail"]
    now = client.get(f"/api/evaluations/{run}", headers=head).json()["release"]["bounds"]
    assert client.post(url, json={"bounds": now}, headers=head).status_code == 201
