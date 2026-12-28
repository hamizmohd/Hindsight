"""Totals of yes/no results that no group of users can have."""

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
        (900, 2700),  # three each, but everybody decides once
        (-90, 90),
        (90, 180),  # somebody counted twice
        (12.5, 12.5),
        (30, 20),  # 1 squared is 1, so squares are never fewer
    ],
)
def test_impossible_totals_are_refused(send, total, squares):
    observe = send()
    with pytest.raises(ContractError, match="yes/no"):
        observe(300, total, squares)
    observe(300, 90)  # nothing of the refused report was kept
    assert observe(300, 300)["units"]["candidate"] == 600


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
    """With a limit of 0 the plan need not say it, and the log here does not show it."""
    import test_rollout_api

    _, store = app
    metrics = [("complained", "primary", "decrease", 0.0, 0.03)]
    monkeypatch.setattr(test_rollout_api, "METRICS", metrics)
    monkeypatch.setattr(service, "scales_of", lambda report: {"complained": "rate"})
    unsaid = {k: v for k, v in PLAN.items() if k != "decisions_per_unit"}
    rollout = service.start_rollout(store, approved(store), unsaid, "x")["id"]
    body = {"count": 300, "total": [500], "total_squares": [1500]}
    service.observe(store, rollout, "a", body, body, "x")
