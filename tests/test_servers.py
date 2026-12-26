"""Several servers on one PostgreSQL database."""
# ruff: noqa: F811 - pytest fixtures taken from another module

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_alerts import harmful, receiver
from test_rechecks import files, put, series, store  # noqa: F401

from hindsight import api, moving, rechecks, service
from hindsight.alerts import Alerts
from hindsight.api import create_app
from hindsight.database import DatabaseInUse
from hindsight.store import Conflict, Store

SERVER = os.environ.get("HINDSIGHT_TEST_POSTGRES")
LOCAL = {"base_url": "http://127.0.0.1"}

pytestmark = pytest.mark.skipif(not SERVER, reason="needs HINDSIGHT_TEST_POSTGRES")


@pytest.fixture
def admin():
    import psycopg

    with psycopg.connect(SERVER, autocommit=True) as db:
        yield db


@pytest.fixture
def place(admin):
    name = f"s_{uuid.uuid4().hex[:16]}"
    admin.execute(f"CREATE SCHEMA {name}")
    yield f"{SERVER}?options=-csearch_path%3D{name}"
    admin.execute(f"DROP SCHEMA {name} CASCADE")


def cut_off(admin, name):
    """End every connection of one server, as a crash would."""
    admin.execute(
        "SELECT pg_terminate_backend(pid, 5000) FROM pg_stat_activity WHERE application_name = %s",
        (name,),
    )


def until(true, seconds=30):
    end = time.monotonic() + seconds
    while not (found := true()):
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.05)
    return found


def begin(store, origin="api"):
    return store.begin(
        origin=origin,
        name="Model",
        logs_sha="a",
        fingerprint="b",
        candidate_sha=uuid.uuid4().hex,
        policy_toml="",
        rules="r",
    )[0]


@pytest.fixture
def pair(place):
    stores = Store(f"{place}&application_name=one-{place[-16:]}"), Store(place)
    for each in stores:
        each.join()
    yield stores
    for each in stores:
        each.server.close()
        each.close()


def test_runs_of_a_dead_server_are_closed_and_no_others(pair, admin, place):
    one, two = pair
    lost, busy, command = begin(one), begin(two), begin(one, "cli")
    for each in pair:
        each.fail_interrupted()
    assert {one.get(r)["status"] for r in (lost, busy, command)} == {"running"}
    cut_off(admin, f"one-{place[-16:]}")
    two.fail_interrupted()
    assert "server stopped" in two.get(lost)["error"]
    assert two.get(busy)["status"] == two.get(command)["status"] == "running"
    two.fail(busy, "x")
    assert two.verify_events()["ok"]


def test_a_server_that_only_lost_its_connection_keeps_its_runs(pair, admin, place):
    one, two = pair
    run = begin(one)
    cut_off(admin, f"one-{place[-16:]}")
    one.server.keep()
    two.fail_interrupted()
    assert two.get(run)["status"] == "running"
    one.fail(run, "x")
    with one.read() as db:
        assert not one.server.alive(db, run) and one.server.alive(db, two.server.id)


def test_a_run_that_was_never_recorded_is_not_held(pair):
    one, _ = pair
    before = set(one.server._held)
    with pytest.raises(Exception, match="No project"):
        one.begin(
            origin="api",
            name="Model",
            logs_sha="a",
            fingerprint="b",
            candidate_sha="c",
            policy_toml="",
            rules="r",
            project="none",
        )
    assert one.server._held == before


def test_one_server_sends_the_alerts_and_another_takes_over(pair, admin, place):
    one, two = pair
    with receiver() as (url, got):
        first, second = Alerts(one, url), Alerts(two, url)
        for alerts in (first, second):
            alerts._seen = alerts._store.alert_position()
        harmful(one)
        first.deliver()
        count = len(got)
        assert count and second.deliver() == 0 and len(got) == count
        assert second.status()["elsewhere"] and not first.status()["elsewhere"]
        cut_off(admin, f"one-{place[-16:]}")
        assert second.deliver() == 0 and len(got) == count  # nothing is sent twice
        assert not second.status()["elsewhere"]
        harmful(two, "Another model")
        assert first.deliver() == 0 and first.status()["elsewhere"]
        assert second.deliver() and len(got) > count


def test_two_servers_answer_as_one(place):
    a, b = create_app(place), create_app(place)
    with TestClient(a, **LOCAL) as one, TestClient(b, **LOCAL) as two:
        ids = []

        def send(client):
            ids.extend(client.post("/api/demo/better").json()["id"] for _ in range(2))

        threads = [threading.Thread(target=send, args=(c,)) for c in (one, two)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(set(ids)) == 4
        for run in ids:
            for client in (one, two):
                path = f"/api/evaluations/{run}"
                until(lambda p=path, c=client: c.get(p).json()["status"] == "done")
        assert one.get("/api/evaluations").json() == two.get("/api/evaluations").json()
        assert two.get("/api/audit/verify").json()["ok"]
        assert one.get("/readyz").json() == {"status": "ready"}


def test_a_new_server_leaves_the_files_of_the_others_alone(place):
    folder = api._uploads_of(place)
    with TestClient(create_app(place), **LOCAL) as one:
        one.post("/api/demo/better")
        (mine,) = until(lambda: list(folder.iterdir()))
        (mine / "waiting.csv").write_text("not judged yet")
        dead = folder / "0123456789abcdef"
        dead.mkdir()
        (dead / "logs.csv").write_text("secret")
        with TestClient(create_app(place), **LOCAL):
            assert (mine / "waiting.csv").exists() and not dead.exists()
    assert not list(folder.iterdir())


def test_a_log_in_the_folder_is_judged_once(store, files, series, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "INBOX_SECONDS", 0.2)
    root = tmp_path / "in"
    put(files, "good", root / "offers" / "week-1")
    here = f"/api/rechecks/{series['id']}"
    apps = [create_app(tmp_path / "a.db", inbox=root) for _ in range(2)]
    with TestClient(apps[1], **LOCAL) as other:
        with TestClient(apps[0], **LOCAL) as one:
            until(lambda: [c for c in one.get(here).json()["checks"] if c["verdict"]])
            time.sleep(1)
            seen = one.get(here).json()
            assert len(seen["checks"]) == 1 and not seen["problems"]
        put(files, "good2", root / "offers" / "week-2")
        until(lambda: len([c for c in other.get(here).json()["checks"] if c["verdict"]]) == 2)
    assert store.verify_events()["ok"]


def test_a_log_that_two_servers_took_is_not_called_unusable(store, files, series, tmp_path):
    put(files, "good", tmp_path / "offers" / "week-1")
    (first,), (second,) = (list(rechecks.arrived(store, tmp_path)) for _ in range(2))
    assert not rechecks.taken(store, second.batch)
    service.prepare(store, *files["good"], files["policy"], "api", batch=first.batch)
    with pytest.raises(Conflict):
        service.prepare(store, *files["good"], files["policy"], "api", batch=second.batch)
    assert rechecks.taken(store, second.batch)


def test_copying_waits_for_every_server(pair, place, tmp_path):
    with pytest.raises(DatabaseInUse, match="Stop every server"):
        moving.copy(place, tmp_path / "copy.db")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(port, path, method="GET"):
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method)
    with urllib.request.urlopen(request, timeout=10) as answer:  # noqa: S310
        return json.load(answer)


def test_the_others_go_on_when_one_is_killed(place):
    def start():
        port = free_port()
        command = [sys.executable, "-m", "hindsight", "serve", "--port", str(port)]
        env = {**os.environ, "HINDSIGHT_DB": place}
        process = subprocess.Popen(command, env=env, stderr=subprocess.DEVNULL)

        def up():
            assert process.poll() is None, "the server did not start"
            try:
                return call(port, "/readyz")
            except OSError:
                return None

        until(up, 60)
        return process, port

    running = []
    try:
        running = [start(), start()]
        (first, one), (_, two) = running
        runs = [call(one, "/api/demo/better", "POST")["id"] for _ in range(6)]
        first.kill()
        first.wait()

        def ended():
            found = [call(two, f"/api/evaluations/{r}") for r in runs]
            return found if all(f["status"] != "running" for f in found) else None

        found = until(ended)
        stopped = [f for f in found if f["status"] == "failed"]
        assert stopped and all("server stopped" in f["error"] for f in stopped)
        again = call(two, "/api/demo/better", "POST")["id"]
        until(lambda: call(two, f"/api/evaluations/{again}")["status"] == "done")
        assert call(two, "/api/audit/verify")["ok"]
    finally:
        for process, _ in running:
            process.kill()
            process.wait()
        for left in Path(api._uploads_of(place)).glob("*"):
            shutil.rmtree(left, ignore_errors=True)
