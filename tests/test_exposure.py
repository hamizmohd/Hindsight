"""Adversarial live reporting. All traffic is synthetic."""

import numpy as np
import pytest
from test_rollout_api import approved, arm

from hindsight import exposure, flags, service
from hindsight.errors import ContractError
from hindsight.rollout import Action, ArmTotals, LiveMetric, RolloutPlan, StageTotals, decide
from hindsight.store import Store


def traffic(rate, seed):
    rng = np.random.default_rng(seed)
    n = 100000
    d = np.full(n, 4)
    active = rng.random(n) < 0.001
    d[active] = rng.integers(120, 401, active.sum())
    y = rng.binomial(d, rate)
    return service._arm(
        dict(
            count=n,
            assigned=n,
            decisions=int(d.sum()),
            reported=int(d.sum()),
            decision_squares=int(d @ d),
            decision_products=[float(d @ y)],
            total=[float(y.sum())],
            total_squares=[float(y @ y)],
        ),
        1,
        "arm",
    )


def test_busy_customers_cannot_hide_per_decision_harm():
    plan = RolloutPlan(stages=(0.5,))
    metrics = [LiveMetric("solved", 1, -0.04256, 21)]
    a, b = traffic(0.674, 23), traffic(0.70, 71)
    first, second = (
        ArmTotals(x["count"], tuple(x["total"]), tuple(x["total_squares"])) for x in [a, b]
    )
    decision = decide(plan, metrics, [StageTotals(0.5, first, second)], dual=True)
    assert decision.action == Action.HOLD
    stage = dict(share=0.5, candidate=a, control=b)
    new = exposure.guard(decision, plan, metrics, [stage], 4.256)
    assert new.action == Action.ROLLBACK and "per-decision" in new.reason


@pytest.mark.parametrize("missing", ["outcomes", "assignments", "legacy", "wrong window"])
def test_incomplete_or_wrong_denominators_stop_traffic_and_survive_retries(tmp_path, missing):
    store = Store(tmp_path / "r.db")
    factor = 10 if missing == "wrong window" else 1
    run = approved(store, cluster="customer")
    rollout = service.start_rollout(
        store, run, {"stages": [0.5], "decisions_per_unit": factor}, "test"
    )
    assert rollout["decision_counts"]
    key = rollout["id"]
    a, b = arm(20000, 0.6, 0), arm(20000, 0.2, 0)
    if missing == "outcomes":
        a["reported"] -= 600
    elif missing == "assignments":
        a["assigned"] += 600
    elif missing == "legacy":
        a = {k: a[k] for k in ("count", "total", "total_squares")}
    result = service.observe(store, key, "k", a, b, "test")
    assert result["decision"]["paused"] and result["traffic_share"] == 0
    assert result["decision"]["action"] == "hold"
    assert result == service.observe(store, key, "k", a, b, "test")
    assert not flags.one(store, key, {"context": {"targetingKey": "u"}})["value"]
    clean = service.observe(store, key, "later", arm(20000, 0.6, 0), b, "test")
    assert clean["decision"]["paused"] and clean["traffic_share"] == 0
    assert store.verify_events()["ok"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("decision_squares", 40),
        ("decision_products", [22, 0]),
        ("assigned", 0),
        ("reported", 101),
        ("decisions", None),
        ("assigned", False),
    ],
)
def test_invalid_exposure_moments(field, value):
    with pytest.raises(ContractError):
        service._arm({**arm(100), field: value}, 2, "arm")


def test_complete_fixed_exposures_can_still_pass(tmp_path):
    store = Store(tmp_path / "r.db")
    run = approved(store, cluster="customer")
    key = service.start_rollout(store, run, {"stages": [0.5], "decisions_per_unit": 3}, "test")[
        "id"
    ]

    def repeated(rate, complaints):
        data = arm(20000, rate, complaints)
        return dict(
            data,
            decisions=60000,
            reported=60000,
            decision_squares=180000,
            decision_products=[3 * x for x in data["total"]],
        )

    result = service.observe(store, key, "k", repeated(0.6, 0.01), repeated(0.2, 0.07), "test")
    assert result["state"] == "completed"
    assert store.verify_events()["ok"]
