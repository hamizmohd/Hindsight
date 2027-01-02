"""Recent and post-release rates must use independent users as the sampling unit."""

from contextlib import closing

import numpy as np
import pytest
from test_rollout_api import approved

from hindsight import service
from hindsight.errors import ContractError
from hindsight.store import Store


@pytest.fixture
def store(tmp_path):
    with closing(Store(tmp_path / "r.db")) as db:
        yield db


def traffic(n, decisions, rate, complaints, seed):
    results = np.random.default_rng(seed).binomial(decisions, [rate, complaints], size=(n, 2))
    totals = results.sum(axis=0)
    return dict(
        count=n,
        assigned=n,
        decisions=n * decisions,
        reported=n * decisions,
        decision_squares=n * decisions**2,
        decision_products=(decisions * totals).tolist(),
        total=totals.tolist(),
        total_squares=(results**2).sum(axis=0).tolist(),
    )


def start(store, watch=False):
    plan = dict(
        stages=[0.5] if watch else [0.2, 0.5], holdback=0.1 if watch else 0, decisions_per_unit=4
    )
    key = service.start_rollout(store, approved(store, cluster="customer"), plan, "test")["id"]
    first = service.observe(
        store,
        key,
        "first",
        traffic(20000, 4, 0.85, 0.01, 2),
        traffic(20000 if watch else 80000, 4, 0.55, 0.06, 3),
        "test",
        0,
    )
    assert first["decision"]["action"] == ("complete" if watch else "advance")
    return key


@pytest.mark.parametrize("watch", [False, True])
@pytest.mark.parametrize("bad", [False, True])
def test_recent_conversion_loss_despite_higher_user_total(store, watch, bad):
    key = start(store, watch)
    if not watch:
        service.advance(store, key, "test")
    a = traffic(90000 if watch else 30000, 5, 0.60 if bad else 0.80, 0.01, 4)
    b = traffic(10000 if watch else 30000, 4, 0.70, 0.06, 5)
    assert a["total"][0] / a["count"] > b["total"][0] / b["count"]
    result = service.observe(store, key, "latest", a, b, "test", 1)
    if watch:
        health = result["health"]
        assert health["word"] == ("aged" if bad else "good")
        latest = health["periods"][-1]
        assert latest["metrics"][0]["outcome"] == "pass"
        assert latest["per_decision"][0]["outcome"] == ("fail" if bad else "pass")
        if bad:
            assert "converted per decision" in health["reason"]
            assert any(e["action"] == "rollout.aged" for e in store.events(100))
    else:
        assert result["state"] == ("rolled_back" if bad else "completed")
        if bad:
            assert "per-decision" in result["decision"]["reason"]
            assert result["traffic_share"] == 0
    assert store.verify_events()["ok"]


def test_within_stage_cut_can_stop_a_decline(store):
    key = start(store)
    result = service.observe(
        store,
        key,
        "late",
        traffic(5000, 5, 0.60, 0.01, 8),
        traffic(20000, 4, 0.70, 0.06, 9),
        "test",
        0,
    )
    assert result["state"] == "rolled_back"
    assert "newest 25,000" in result["decision"]["reason"]


def test_older_good_holdback_cannot_override_weak_new_evidence(store):
    key = start(store, True)
    service.observe(
        store,
        key,
        "good",
        traffic(90000, 5, 0.8, 0.01, 4),
        traffic(10000, 4, 0.7, 0.06, 5),
        "test",
        1,
    )
    result = service.observe(
        store, key, "small", traffic(45, 5, 0.61, 0.01, 5), traffic(5, 4, 0.71, 0.06, 6), "test", 1
    )
    assert result["health"]["word"] == "unclear"
    assert "per-decision" in result["health"]["reason"]


def test_impossible_exposures_rejected_before_key_and_audit_write(store):
    key = start(store)
    a = traffic(100, 1, 0, 0, 1)
    a.update(decisions=150, reported=150, decision_squares=226)
    b = traffic(400, 4, 0.7, 0.06, 2)
    with pytest.raises(ContractError, match="impossible assignment"):
        service.observe(store, key, "counts", a, b, "test", 0)
    a["decision_squares"] = 250
    service.observe(store, key, "counts", a, b, "test", 0)
    assert store.verify_events()["ok"]
