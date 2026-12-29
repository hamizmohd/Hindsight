"""Totals of yes/no results that no group of users can have."""

import json

import pytest
from test_rollout_api import PLAN, app, approved, arm

from hindsight import service
from hindsight.errors import ContractError

__all__ = ["app"]


@pytest.fixture
def send(app, monkeypatch):
    _, store = app
    monkeypatch.setattr(
        service, "scales_of", lambda report: {"converted": "rate", "complained": "rate"}
    )

    def begin(each=1, cluster=None):
        run = approved(store, name=f"m{each}", cluster=cluster)
        plan = {**PLAN, "decisions_per_unit": each}
        rollout = service.start_rollout(store, run, plan, "x")["id"]
        sent = iter(range(100))

        def observe(count, total, squares=None):
            squares = total if squares is None else squares
            body = {"count": count, "total": [total, 0], "total_squares": [squares, 0]}
            return service.observe(store, rollout, f"k{next(sent)}", body, arm(1200), "x")

        return observe

    return begin


@pytest.mark.parametrize(
    ("total", "squares"),
    [
        (900, 2700),  # three each, but the plan says that everybody decides once
        (-90, 90),
        (12.5, 12.5),
        (30, 20),  # 1 squared is 1, so squares are never fewer
        (10, 5000),  # all 10 with one user are 100
        (9, 12),  # they differ by an even number, whatever each user has
    ],
)
def test_impossible_totals_are_refused(send, total, squares):
    observe = send()
    with pytest.raises(ContractError, match="yes/no"):
        observe(300, total, squares)
    observe(300, 90)  # nothing of the refused report was kept
    assert observe(300, 300)["units"]["candidate"] == 600


def test_some_users_come_back_although_the_plan_says_one_decision(send):
    """A few do in any real rollout. Refusing them would hide the results of all others too."""
    observe = send()
    observe(200, 21, 23)  # one user bought twice
    observe(30, 40, 100)  # among a few users, the average says little
    with pytest.raises(ContractError, match=r"more than twice.*decisions_per_unit"):
        observe(300, 900, 2700)
    assert observe(300, 90, 180)["units"]["candidate"] == 530


def test_a_log_that_shows_a_little_more_than_one_decision_changes_nothing(app, monkeypatch):
    """How many users a log has is an estimate, which is rarely just the number of decisions."""
    _, store = app
    monkeypatch.setattr(service, "scales_of", lambda report: {"converted": "rate"})
    monkeypatch.setattr(service, "_logged_per_unit", lambda report: 1.02)
    run = approved(store, cluster="user_id")
    rollout = service.start_rollout(store, run, {**PLAN, "decisions_per_unit": 1}, "x")["id"]
    body = {"count": 300, "total": [900, 0], "total_squares": [2700, 0]}
    with pytest.raises(ContractError, match="more than twice"):
        service.observe(store, rollout, "a", body, arm(1200), "x")


def test_users_with_several_decisions_can_have_several_events(send):
    observe = send(each=5, cluster="user_id")
    observe(3, 40, 700)  # a few very active ones
    observe(300, 600, 2400)
    with pytest.raises(ContractError, match="four times"):
        observe(300, 9000, 300_000)


def test_the_same_holds_once_a_rollout_is_only_watched(app, monkeypatch):
    _, store = app
    monkeypatch.setattr(service, "scales_of", lambda report: {"converted": "rate"})
    plan = {**PLAN, "holdback": 0.05}
    rollout = service.start_rollout(store, approved(store), plan, "x")["id"]
    with store.write() as db:
        db.execute("UPDATE rollouts SET state = 'completed', watching = 1")
    with pytest.raises(ContractError, match="yes/no"):
        service.observe(
            store,
            rollout,
            "a",
            {"count": 300, "total": [900, 0], "total_squares": [2700, 0]},
            arm(1200),
            "x",
            stage=2,
        )


def test_without_a_word_about_decisions_several_events_are_possible(app, monkeypatch):
    """With a limit of 0 the plan need not say it if the log has users."""
    import test_rollout_api

    _, store = app
    metrics = [("complained", "primary", "decrease", 0.0, 0.03)]
    monkeypatch.setattr(test_rollout_api, "METRICS", metrics)
    monkeypatch.setattr(service, "scales_of", lambda report: {"complained": "rate"})
    unsaid = {k: v for k, v in PLAN.items() if k != "decisions_per_unit"}
    rollout = service.start_rollout(store, approved(store, cluster="user_id"), unsaid, "x")["id"]
    body = {"count": 300, "total": [500], "total_squares": [1500]}
    service.observe(store, rollout, "a", body, body, "x")


def test_a_model_that_makes_users_fail_again_and_again_is_rolled_back(app, monkeypatch):
    """Refusing its results as too many would hide just the harm that a rollout looks for."""
    _, store = app
    monkeypatch.setattr(service, "scales_of", lambda report: {"complained": "rate"})
    rollout = service.start_rollout(store, approved(store), PLAN, "x")["id"]
    harmed = {"count": 1000, "total": [200, 3000], "total_squares": [200, 9000]}
    after = service.observe(store, rollout, "a", harmed, arm(4000), "x")
    assert after["state"] == "rolled_back"


def test_the_current_model_cannot_have_too_many_failures(app, monkeypatch):
    """There they would make a bad new model look good."""
    _, store = app
    monkeypatch.setattr(service, "scales_of", lambda report: {"complained": "rate"})
    rollout = service.start_rollout(store, approved(store), PLAN, "x")["id"]
    wrong = {"count": 4000, "total": [800, 12000], "total_squares": [800, 36000]}
    with pytest.raises(ContractError, match="more than twice"):
        service.observe(store, rollout, "a", arm(1000), wrong, "x")


def test_a_rollout_from_before_the_upgrade_goes_on(send, app):
    """Older rollouts saved 1 event per user if all limits were 0, whatever the log showed."""
    _, store = app
    observe = send()
    with store.write() as db:
        (row,) = db.execute("SELECT metrics FROM rollouts").fetchall()
        older = [{k: v for k, v in m.items() if k != "once"} for m in json.loads(row["metrics"])]
        db.execute("UPDATE rollouts SET metrics = ?", (json.dumps(older),))
    assert observe(300, 1800, 11600)["units"]["candidate"] == 300


def test_one_bot_does_not_block_all_later_reports(send):
    observe = send()
    observe(50, 1002, 1_000_004)  # a bot with 1,000 among few users
    for _ in range(3):
        observe(300, 90)
    assert observe(300, 90)["units"]["candidate"] == 1250


def test_too_many_results_cannot_hide_in_small_reports(send):
    observe = send()
    observe(60, 180, 540)
    with pytest.raises(ContractError, match="more than twice"):
        observe(60, 180, 540)


def test_a_repeated_report_succeeds_whatever_the_rules_are_now(app, monkeypatch):
    """The answer to it was lost, and the server has been upgraded since."""
    _, store = app
    monkeypatch.setattr(service, "scales_of", lambda report: {"converted": "rate"})
    rollout = service.start_rollout(store, approved(store), PLAN, "x")["id"]
    odd = {"count": 300, "total": [90, 0], "total_squares": [91, 0]}
    with monkeypatch.context() as before:
        before.setattr(service, "_possible", lambda row, increment: None)
        service.observe(store, rollout, "a", odd, arm(1200), "x")
    again = service.observe(store, rollout, "a", odd, arm(1200), "x")
    assert again["units"]["candidate"] == 300


def test_a_few_busy_users_do_not_excuse_everybody(app, monkeypatch):
    """The log had one user with very many decisions, but the average is about all of them."""
    _, store = app
    monkeypatch.setattr(service, "scales_of", lambda report: {"converted": "rate"})
    monkeypatch.setattr(service, "_events_per_unit", lambda factor, report: 236.0)
    run = approved(store, cluster="user_id")
    rollout = service.start_rollout(store, run, {**PLAN, "decisions_per_unit": 2}, "x")["id"]
    body = {"count": 300, "total": [9000, 0], "total_squares": [270_000, 0]}
    with pytest.raises(ContractError, match="four times"):
        service.observe(store, rollout, "a", body, arm(1200), "x")
