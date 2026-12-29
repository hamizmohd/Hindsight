"""Whether a stop was followed: what routers report, and what Hindsight makes of it."""

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from test_rollout_api import PLAN, approved, arm, observation
from test_store import BEFORE_RECHECKS, KINDS_AS_RECORDED

from hindsight import following, service
from hindsight.alerts import Alerts
from hindsight.api import create_app
from hindsight.auth import create_key
from hindsight.cli import main
from hindsight.store import Store

A, B = "a" * 32, "b" * 32


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "a.db")


@pytest.fixture
def rollout(store):
    return service.start_rollout(store, approved(store), PLAN, "ana")["id"]


@pytest.fixture
def later(monkeypatch):
    """Move the clock of the judge."""

    def go(seconds):
        class Moved(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime.now(tz) + timedelta(seconds=seconds)

        monkeypatch.setattr(following, "datetime", Moved)
        monkeypatch.setattr(following, "now", lambda: Moved.now(UTC).isoformat(timespec="seconds"))

    return go


def say(store, rollout, router=A, state="running", share=0.2, candidate=0, control=0, **kw):
    given = {"without_id": 0, "max_age": 60, **kw}
    report = following.Report(router, state, share, candidate, control, **given)
    return service.report_router(store, rollout, report, "edge")


def stop(store, rollout):
    service.abort(store, rollout, "complaints", "ana")


def view(store, rollout):
    return service.rollout_view(store, rollout)


def words(store, rollout):
    return [r["status"] for r in view(store, rollout)["routers"]]


def events(store):
    return [e["action"] for e in store.events(limit=100)]


def test_while_it_runs(store, rollout, later):
    answer = say(store, rollout, candidate=20, control=80)
    assert answer == {"id": rollout, "state": "running", "stage": 0, "traffic_share": 0.2}
    (seen,) = view(store, rollout)["routers"]
    assert (seen["name"], seen["status"], seen["candidate"]) == ("edge", "following", 20)
    say(store, rollout, share=0.1)
    assert words(store, rollout) == ["changing"]
    later(66)
    assert words(store, rollout) == ["silent"]


def test_a_followed_stop_is_recorded_once(store, rollout):
    say(store, rollout, A)
    say(store, rollout, B)
    stop(store, rollout)
    say(store, rollout, A, "aborted", 0, control=3)
    assert words(store, rollout) == ["stopped", "waiting"]
    assert view(store, rollout)["router_checked"] is None
    say(store, rollout, B, "aborted", 0, control=4)
    say(store, rollout, B, "aborted", 0, control=9)
    checked = view(store, rollout)["router_checked"]
    assert checked["automatic"] and checked["by"] == "system"
    (event,) = [e for e in store.events(limit=100) if e["action"] == "rollout.router_followed"]
    assert event["detail"] == {"routers": 2, "requests": 7}
    assert store.verify_events()["ok"]


def test_a_rollback_is_followed_too(store, rollout):
    say(store, rollout)
    service.observe(store, rollout, "k", arm(400, complained=0.3), arm(1600), "ana")
    assert view(store, rollout)["state"] == "rolled_back"
    say(store, rollout, state="rolled_back", share=0)
    assert view(store, rollout)["router_checked"]["automatic"]


def test_a_silent_router_raises_one_alarm_and_may_still_confirm(store, rollout, later):
    say(store, rollout)
    stop(store, rollout)
    following.watch(store)
    assert "rollout.router_problem" not in events(store)
    later(62)
    following.watch(store)
    following.watch(store)
    assert events(store).count("rollout.router_problem") == 1
    assert words(store, rollout) == ["silent"]
    say(store, rollout, state="aborted", share=0)
    assert view(store, rollout)["router_checked"]["automatic"]


def test_a_router_that_ignores_the_stop(store, rollout):
    say(store, rollout)
    stop(store, rollout)
    for n in range(4):  # the first answers may have been lost
        assert words(store, rollout) == ["waiting"], n
        assert say(store, rollout, candidate=n)["traffic_share"] == 0
        if words(store, rollout) == ["ignoring"]:
            break
    say(store, rollout, candidate=9)
    assert words(store, rollout) == ["ignoring"]
    (event,) = [e for e in store.events(limit=100) if e["action"] == "rollout.router_problem"]
    assert "1 router still sent traffic" in event["detail"]["reason"]


def test_traffic_after_a_claimed_stop_is_not_a_confirmation(store, rollout):
    say(store, rollout)
    stop(store, rollout)
    say(store, rollout, state="aborted", share=0, candidate=1)
    assert view(store, rollout)["router_checked"] is None


def test_routers_that_left_or_were_long_gone_are_not_waited_for(store, rollout, later):
    say(store, rollout, A)
    say(store, rollout, B)
    say(store, rollout, B, leaving=True)
    assert len(words(store, rollout)) == 1
    later(-300)
    say(store, rollout, B)  # its last word came five minutes before the stop
    later(0)
    stop(store, rollout)
    assert words(store, rollout) == ["waiting"]
    say(store, rollout, A, "aborted", 0)
    assert view(store, rollout)["router_checked"]["automatic"]


def test_without_routers_a_person_has_to_look(store, rollout):
    stop(store, rollout)
    following.watch(store)
    assert view(store, rollout)["router_checked"] is None
    assert service.router_checked(store, rollout, "ana")["router_checked"] == {
        "by": "ana", "at": view(store, rollout)["router_checked"]["at"], "automatic": False,
    }  # fmt: skip


def test_a_completed_rollout_needs_no_more_reports(store, rollout, later):
    say(store, rollout, state="completed", share=1)
    with store.write() as db:
        db.execute("UPDATE rollouts SET state = 'completed'")
    later(9999)
    assert words(store, rollout) == ["following"]


def test_the_number_of_routers_is_bounded(store, rollout, monkeypatch):
    monkeypatch.setattr(following, "MAX_ROUTERS", 1)
    say(store, rollout, A)
    say(store, rollout, A)
    with pytest.raises(service.Conflict):
        say(store, rollout, B)


def test_alerts_tell_both(store, rollout, monkeypatch):
    sent = []
    alerts = Alerts(store, "http://localhost:1/x")
    monkeypatch.setattr(alerts, "_post", lambda m: sent.append(m["text"]))
    store.alert_position()  # as at the start of the server
    say(store, rollout)
    stop(store, rollout)
    for _ in range(5):
        say(store, rollout)
    say(store, rollout, state="aborted", share=0)
    alerts.deliver()
    assert "may still get traffic. 1 router still sent" in sent[-2]
    assert "gets no more traffic from any router that reports" in sent[-1]


def test_a_router_key_reports_and_can_do_nothing_else(tmp_path, store, rollout):
    keys = {r: create_key(store, r, r, "cli")["secret"] for r in ("viewer", "router")}
    body = {
        "router": A,
        "state": "running",
        "share": 0.2,
        "candidate": 1,
        "control": 4,
        "max_age": 60,
    }
    url = f"/api/rollouts/{rollout}"
    with TestClient(
        create_app(tmp_path / "a.db", token="t" * 32), base_url="http://localhost"
    ) as c:

        def post(path, json, role="router"):
            return c.post(path, json=json, headers={"Authorization": f"Bearer {keys[role]}"})

        assert post(f"{url}/routers", body).json()["traffic_share"] == 0.2
        assert post(f"{url}/routers", body, "viewer").status_code == 403
        assert post(f"{url}/abort", {"reason": "x"}).status_code == 403
        assert post(f"{url}/router-checked", None).status_code == 403
        assert post(f"{url}/observations", observation("a")).status_code == 403
        assert post("/api/rollouts/none/routers", body).status_code == 404
        for wrong in (
            {"router": "x"},
            {"share": 2},
            {"candidate": -1},
            {"max_age": 0},
            {"name": "\n"},
        ):
            assert post(f"{url}/routers", {**body, **wrong}).status_code == 422


def test_the_command_shows_routers(tmp_path, store, rollout, capsys):
    say(store, rollout, candidate=20, control=80, name="shop")
    main(["rollout", "status", rollout, "--db", str(tmp_path / "a.db")])
    assert "Router shop: following, 20 requests" in capsys.readouterr().out


@pytest.mark.sqlite
def test_a_file_from_2_0_is_upgraded_with_its_keys(tmp_path):
    path = tmp_path / "a.db"
    secret = create_key(Store(path), "ana", "admin", "cli")["secret"]
    with closing(sqlite3.connect(path)) as db:
        db.executescript(BEFORE_RECHECKS)
        db.executescript(
            "ALTER TABLE rollouts DROP COLUMN watching; ALTER TABLE rollouts DROP COLUMN periods;"
            "ALTER TABLE rollouts DROP COLUMN health;"
            "DROP TABLE router_reports; CREATE TABLE k AS SELECT * FROM keys; DROP TABLE keys;"
            "CREATE TABLE keys (id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, role TEXT NOT NULL "
            "CHECK (role IN ('viewer', 'submitter', 'admin')), secret_sha256 TEXT NOT NULL, "
            "created_at TEXT NOT NULL, revoked_at TEXT); INSERT INTO keys SELECT * FROM k;"
            "DROP TABLE k; PRAGMA user_version = 8"
        )
    store = Store(path)
    with store.write() as db:
        db.execute(KINDS_AS_RECORDED)
    assert store.active_key(secret.split("_")[1])["role"] == "admin"
    create_key(store, "edge", "router", "cli")
    assert store.verify_events()["ok"] and json.dumps(store.list_keys())


def test_a_router_that_comes_back_withdraws_the_confirmation(store, rollout, later):
    later(-300)
    say(store, rollout, B)  # cut off five minutes before the stop
    later(0)
    say(store, rollout, A)
    stop(store, rollout)
    say(store, rollout, A, "aborted", 0)
    assert view(store, rollout)["router_checked"]["automatic"]
    for _ in range(4):
        say(store, rollout, B, candidate=5)
        assert view(store, rollout)["router_checked"] is None
    assert "rollout.router_problem" in events(store)
    say(store, rollout, B, "aborted", 0)
    assert view(store, rollout)["router_checked"]["automatic"]
    say(store, rollout, B, "aborted", 0, candidate=1)
    assert not service.router_checked(store, rollout, "ana")["router_checked"]["automatic"]
    assert store.verify_events()["ok"]


def test_a_restart_of_the_server_is_not_the_silence_of_a_router(store, rollout, later):
    say(store, rollout)
    stop(store, rollout)
    later(70)
    following.watch(store, awake=datetime.now(UTC) + timedelta(seconds=65))
    assert "rollout.router_problem" not in events(store)
    later(130)
    following.watch(store, awake=datetime.now(UTC) + timedelta(seconds=65))
    assert "rollout.router_problem" in events(store)


def test_vanished_routers_make_room(store, rollout, later, monkeypatch):
    monkeypatch.setattr(following, "MAX_ROUTERS", 1)
    say(store, rollout, A)
    later(3700)
    say(store, rollout, B)
    assert [r["router"] for r in view(store, rollout)["routers"]] == [B]
