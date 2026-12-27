"""Harm that begins late must not hide behind the good time before it."""

import json

import pytest
from tamper import edit
from test_rollout_api import PLAN, approved, arm

from hindsight import rollout as ro
from hindsight import service
from hindsight.rollout import Action, ArmTotals, LiveMetric, RolloutPlan, StageTotals, Start, decide
from hindsight.store import Store

ERRORS = [LiveMetric("errors", -1.0, -0.015)]
ONE = RolloutPlan(stages=(0.5,))


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "a.db")


def totals(count, hits):
    return ArmTotals(count, (float(hits),), (float(hits),))


def test_late_harm_is_found_while_the_whole_still_looks_fine():
    """2% errors for 20,000 users in each group, then 6% for 5,000."""
    whole = [StageTotals(0.5, totals(25_000, 400 + 300), totals(25_000, 500))]
    assert decide(ONE, ERRORS, whole).action is not Action.ROLLBACK
    start = Start(40, 0, totals(20_000, 400), totals(20_000, 400))
    found = decide(ONE, ERRORS, whole, starts=[start])
    assert found.action is Action.ROLLBACK and "newest 10,000 units" in found.reason
    (errors,) = found.metrics
    assert (errors.outcome, errors.since) == ("fail", 10_000)
    assert errors.estimate == pytest.approx(-0.04) and errors.high < -0.015


def test_a_few_bad_units_prove_nothing():
    whole = [StageTotals(0.5, totals(20_499, 400 + 80), totals(20_499, 410))]
    start = Start(40, 0, totals(20_000, 400), totals(20_000, 400))
    assert decide(ONE, ERRORS, whole, starts=[start]).action is not Action.ROLLBACK


def test_a_later_start_may_lie_in_an_earlier_step():
    plan = RolloutPlan(stages=(0.2, 0.5))
    history = [
        StageTotals(0.2, totals(10_000, 200), totals(40_000, 800)),
        StageTotals(0.5, totals(18_000, 200 + 480), totals(48_000, 960)),
    ]
    assert decide(plan, ERRORS, history).action is not Action.ROLLBACK
    start = Start(9, 0, totals(9_000, 180), totals(36_000, 720))
    found = decide(plan, ERRORS, history, starts=[start])
    assert found.action is Action.ROLLBACK
    assert found.metrics[0].since == 9_000 + 12_000


def test_the_parts_of_the_allowed_error_add_up():
    late = sum(ro.late_alpha(0.05, k) for k in range(1, 100_000))
    assert late + ro.whole_alpha(0.05) == pytest.approx(0.05, abs=1e-6)
    assert late + ro.whole_alpha(0.05) <= 0.05


def test_starts_are_few_and_never_far_away():
    kept = []
    for newest in range(1, 5_000):
        kept = [n for n in kept if ro.still_kept(n, newest)] + [newest]
        assert len(kept) <= 30
    for wanted in (4_999, 4_990, 4_500, 3_000):
        age = 5_000 - wanted
        assert any(wanted - age <= n <= wanted for n in kept)


def test_a_rollout_notices_late_harm_and_seals_what_it_used(store):
    plan = {**PLAN, "stages": [0.5]}
    rollout = service.start_rollout(store, approved(store), plan, "ana")["id"]
    fine = arm(1000, converted=0.21, complained=0.02), arm(1000)
    for n in range(20):
        seen = service.observe(store, rollout, f"good{n}", *fine, "ana")
        if seen["state"] != "running":
            pytest.fail("this rollout should still wait for proof")
    for n in range(8):
        bad = arm(1000, converted=0.21, complained=0.08), arm(1000)
        seen = service.observe(store, rollout, f"bad{n}", *bad, "ana")
        if seen["state"] != "running":
            break
    assert seen["state"] == "rolled_back" and n < 3
    failed = [m for m in seen["decision"]["metrics"] if m["outcome"] == "fail"]
    assert [m["name"] for m in failed] == ["complained"] and failed[0]["since"]
    assert store.verify_events()["ok"]
    edit(store, "UPDATE rollouts SET starts = '[]'")
    assert "starting points" in store.verify_events()["message"]


def test_only_late_harm_adds_a_field_to_the_saved_decision():
    start = Start(40, 0, totals(20_000, 400), totals(20_000, 400))
    whole = [StageTotals(0.5, totals(25_000, 700), totals(25_000, 500))]
    assert "since" not in decide(ONE, ERRORS, whole).to_dict()["metrics"][0]
    found = decide(ONE, ERRORS, whole, starts=[start]).to_dict()
    assert found["metrics"][0]["since"] == 10_000


def test_the_first_start_is_set_once_there_are_enough_units(store):
    rollout = service.start_rollout(store, approved(store), PLAN, "ana")["id"]
    service.observe(store, rollout, "a", arm(200), arm(800), "ana")
    with store.read() as db:
        starts = json.loads(db.execute("SELECT starts FROM rollouts").fetchone()["starts"])
    assert [(s["number"], s["stage"], s["candidate"]["count"]) for s in starts] == [(1, 0, 200)]
