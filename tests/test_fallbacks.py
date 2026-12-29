"""When the new model is down, the current one answers. That must not look like success."""

import http.client
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from tamper import edit
from test_proxy import Model, running
from test_rollout_api import PLAN, approved, arm
from test_route_command import USERS, until
from test_store import BEFORE_KINDS

from hindsight import following, models, service
from hindsight.alerts import Alerts
from hindsight.api import create_app
from hindsight.auth import create_key
from hindsight.errors import ContractError
from hindsight.proxy import Proxy
from hindsight.rollout import Fallbacks, RolloutPlan
from hindsight.router import Router
from hindsight.sdk import assign
from hindsight.store import Conflict, Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "a.db")


def begin(store, **plan):
    return service.start_rollout(store, approved(store), {**PLAN, **plan}, "ana")["id"]


def view(store, rollout):
    return service.rollout_view(store, rollout)


def visit(port):
    def one(user):
        link = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        link.request("GET", "/", headers={"X-User": user})
        said = link.getresponse().read()
        link.close()
        return said

    with ThreadPoolExecutor(len(USERS)) as pool:  # Windows takes seconds to refuse a connection
        assert set(pool.map(one, USERS)) == {b"old"}


@pytest.mark.parametrize("stages", [[0.5, 0.6], [0.5]])
def test_a_dead_new_model_never_advances_or_completes(tmp_path, store, stages, offline_port):
    """Every visitor is answered by the current model, and the results look excellent."""
    rollout = begin(store, stages=stages)
    key = create_key(store, "edge", "router", "cli")["secret"]
    with (
        running(Model(b"old")) as old,
        running(create_app(tmp_path / "a.db", token="t" * 32)) as hindsight,
        Router(f"http://127.0.0.1:{hindsight}", rollout, key=key, refresh=0.1) as router,
        running(
            Proxy(
                router,
                control=f"http://127.0.0.1:{old}",
                candidate=f"http://127.0.0.1:{offline_port}",
                header="X-User",
            )
        ) as port,
    ):
        visit(port)
        sent = sum(assign(u, rollout, 0.5) == "candidate" for u in USERS)
        assert until(lambda: view(store, rollout)["routers"][0]["candidate"] == sent)
        for n in range(3):
            body = arm(1000, converted=0.4, complained=0.01), arm(1000)
            seen = service.observe(store, rollout, f"k{n}", *body, "ana")
            assert (seen["state"], seen["decision"]["action"]) == ("running", "hold")
        with pytest.raises(Conflict):
            service.advance(store, rollout, "ana")
    assert view(store, rollout)["stage"] == 0


A, B = "a" * 32, "b" * 32
GOOD = arm(1000, converted=0.4, complained=0.01), arm(4000)


@pytest.fixture
def later(monkeypatch):
    """Move the clock that lets old requests fade."""

    def go(seconds):
        class Moved(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime.now(tz) + timedelta(seconds=seconds)

        monkeypatch.setattr(following, "datetime", Moved)
        monkeypatch.setattr(following, "now", lambda: Moved.now(UTC).isoformat(timespec="seconds"))

    return go


def say(store, rollout, candidate, fallbacks, router=A, share=0.2, state="running", **kw):
    report = following.Report(router, state, share, candidate, 0, 0, 60, fallbacks=fallbacks, **kw)
    service.report_router(store, rollout, report, "edge")
    return view(store, rollout)["fallbacks"]


def give(store, rollout, key, results=GOOD):
    return service.observe(store, rollout, key, *results, "ana")


def alarms(store):
    return [e for e in store.events(limit=100) if e["action"] == "rollout.unreachable"]


def test_routers_that_cannot_tell_are_unknown_and_not_zero(store):
    rollout = begin(store)
    seen = say(store, rollout, 100, None)
    assert (seen["requests"], seen["answered"], seen["recent"]) == (0, None, None)
    assert view(store, rollout)["routers"][0]["fallbacks"] is None
    assert give(store, rollout, "a")["decision"]["action"] == "advance"  # as before
    seen = say(store, rollout, 50, 0, router=B)
    assert (seen["requests"], seen["answered"]) == (50, 0)


def test_a_fallback_that_ends_after_its_request_was_reported(store, later):
    rollout = begin(store)
    later(-30 * 86400)
    say(store, rollout, 10, 0)
    later(0)
    seen = say(store, rollout, 10, 1)
    assert (seen["requests"], seen["answered"]) == (10, 1) and seen["recent"] <= 1


def test_the_limit_is_part_of_the_plan(store):
    rollout = begin(store)
    assert view(store, rollout)["fallbacks"]["limit"] == 0.05
    assert not say(store, rollout, 100, 5)["too_high"]
    assert say(store, rollout, 200, 11)["too_high"]
    for wrong in (-0.1, 0.6, True, float("nan")):
        with pytest.raises(ContractError, match="max_fallback_share"):
            RolloutPlan(max_fallback_share=wrong)


def test_advice_given_before_the_new_model_went_away_is_withdrawn(store):
    rollout = begin(store)
    give(store, rollout, "a")
    say(store, rollout, 100, 0)
    assert view(store, rollout)["decision"]["action"] == "advance"
    say(store, rollout, 150, 50)
    now = view(store, rollout)["decision"]
    assert now["action"] == "hold" and "33.3% of its requests in this step" in now["reason"]
    with pytest.raises(Conflict, match="could not be reached"):
        service.advance(store, rollout, "ana")
    say(store, rollout, 1100, 50)
    assert view(store, rollout)["decision"]["action"] == "advance"
    assert service.advance(store, rollout, "ana")["stage"] == 1
    assert view(store, rollout)["fallbacks"]["answered"] is None  # a new step, a new count
    assert store.verify_events()["ok"]


def test_harm_still_rolls_back(store):
    rollout = begin(store)
    say(store, rollout, 100, 100)
    seen = give(store, rollout, "a", (arm(1000, complained=0.3), arm(4000)))
    assert seen["state"] == "rolled_back"


def test_a_long_good_time_does_not_hide_that_it_is_down_now(store, later):
    rollout = begin(store, stages=[0.2])
    later(-86400)
    say(store, rollout, 100_000, 0)
    later(0)
    seen = say(store, rollout, 100_100, 100)
    assert seen["answered"] / seen["requests"] < 0.001 and seen["recent"] > 0.99
    assert seen["too_high"]
    held = give(store, rollout, "a")
    assert held["state"] == "running" and "of its requests lately" in held["decision"]["reason"]
    later(3600)
    assert not say(store, rollout, 102_000, 100)["too_high"]
    assert give(store, rollout, "b")["state"] == "running"
    say(store, rollout, 102_000, 100)
    assert view(store, rollout)["state"] == "completed"


def test_a_late_report_does_not_hide_that_it_is_down_now(store, later):
    rollout = begin(store, stages=[0.2])
    later(-86400)
    say(store, rollout, 100_000, 0)
    later(0)
    before = say(store, rollout, 100_300, 300)
    late = say(store, rollout, 100_010, 10)  # sent before the last one
    assert late["too_high"] and late["requests"] == before["requests"]
    give(store, rollout, "a")
    say(store, rollout, 100_600, 600)
    assert view(store, rollout)["state"] == "running"


def test_the_sums_outlive_a_router_and_count_nothing_twice(store):
    rollout = begin(store)
    say(store, rollout, 10, 10)
    say(store, rollout, 10, 10)  # the same report again
    seen = say(store, rollout, 30, 20, leaving=True)
    assert not view(store, rollout)["routers"]
    assert (seen["requests"], seen["answered"]) == (30, 20)
    say(store, rollout, 5, 0, router=B)
    say(store, rollout, 0, None, router=B, state="unknown", share=0)  # lost its server
    seen = say(store, rollout, 7, 1, router=B)
    assert (seen["requests"], seen["answered"]) == (42, 21)


def test_reports_about_another_share_do_not_count_here(store):
    rollout = begin(store)
    give(store, rollout, "a")
    service.advance(store, rollout, "ana")
    say(store, rollout, 100, 100, share=0.2)  # a late word about the step before
    say(store, rollout, 100, 100, share=0.3)
    assert view(store, rollout)["fallbacks"]["answered"] is None
    assert not alarms(store)


def test_one_alert_for_each_time_it_goes_away(store, later, monkeypatch):
    sent = []
    alerts = Alerts(store, "http://localhost:1/x")
    monkeypatch.setattr(alerts, "_post", lambda m: sent.append(m["text"]))
    store.alert_position()
    rollout = begin(store)
    say(store, rollout, 9, 9)
    assert not alarms(store)  # the first few prove little
    for n in range(10, 14):
        say(store, rollout, n, n)
    assert len(alarms(store)) == 1
    say(store, rollout, 200, 13)
    later(7200)
    say(store, rollout, 1000, 13)
    assert len(alarms(store)) == 1
    say(store, rollout, 2000, 1013)
    assert len(alarms(store)) == 2
    told = models.story(store, "default", "Offer model")["timeline"]
    assert [e["action"] for e in told].count("rollout.unreachable") == 2
    alerts.deliver()
    assert "Offer model cannot be reached by many of its users" in sent[-1]
    assert store.verify_events()["ok"]


def test_a_problem_names_where_it_was_seen():
    assert Fallbacks(0, 0).problem(0) is None
    assert Fallbacks(100, 5, 0.05).problem(0.05) is None
    assert "6% of its requests in this step" in Fallbacks(100, 6, 0.5).problem(0.05)
    assert "50% of its requests lately" in Fallbacks(100, 5, 0.5).problem(0.05)


def test_the_api_takes_reports_with_and_without_the_number(tmp_path, store):
    rollout = begin(store)
    body = {"router": A, "state": "running", "share": 0.2, "candidate": 4, "control": 4}
    with TestClient(create_app(tmp_path / "a.db"), base_url="http://localhost") as c:
        url = f"/api/rollouts/{rollout}"
        for more, status in (({}, 200), ({"fallbacks": -1}, 422), ({"fallbacks": 3}, 200)):
            said = c.post(f"{url}/routers", json={**body, "max_age": 60, **more})
            assert said.status_code == status
        assert c.get(url).json()["fallbacks"]["answered"] == 3


def test_a_database_from_2_8_is_upgraded(tmp_path, store):
    rollout = begin(store)
    say(store, rollout, 40, None)
    edit(store, *BEFORE_KINDS)
    edit(store, "DROP TABLE fallbacks", "ALTER TABLE router_reports DROP COLUMN fallbacks")
    edit(store, "ALTER TABLE rollouts DROP COLUMN starts")
    edit(store, *(f"ALTER TABLE router_reports DROP COLUMN {c}" for c in ("pending", "due")))
    postgres = hasattr(store.engine, "open")
    edit(
        store,
        "UPDATE hindsight_version SET version = 12" if postgres else "PRAGMA user_version = 12",
    )
    again = Store(tmp_path / "a.db")
    (router,) = view(again, rollout)["routers"]
    assert (router["candidate"], router["fallbacks"]) == (40, None)
    assert say(again, rollout, 20, 20, router=B)["too_high"]
    assert again.verify_events()["ok"]
