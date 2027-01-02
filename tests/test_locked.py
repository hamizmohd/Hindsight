"""Another program holds the database file. The answer comes soon, and says so."""

import inspect
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from hindsight import database, service
from hindsight.api import create_app
from hindsight.auth import create_key
from hindsight.cli import main
from hindsight.demo import write_demo
from hindsight.sdk import RolloutReporter
from hindsight.store import Store

pytestmark = pytest.mark.sqlite


@pytest.fixture
def held(tmp_path, monkeypatch):
    path = tmp_path / "a.db"
    store = Store(path)
    secret = create_key(store, "ana", "admin", "cli")["secret"]
    monkeypatch.setattr(database, "PATIENCE", 0.2)
    with (
        TestClient(create_app(path), base_url="http://localhost") as client,
        closing(sqlite3.connect(path, isolation_level=None)) as other,
    ):
        yield client, other, secret, path


def test_a_change_is_answered_with_503(held):
    client, other, _, _ = held
    body = {"slug": "web", "name": "Web"}
    other.execute("BEGIN IMMEDIATE")
    began = time.monotonic()
    said = client.post("/api/projects", json=body)
    assert said.status_code == 503 and "locked" in said.json()["detail"]
    assert "Nothing was saved" in said.json()["detail"]
    assert int(said.headers["retry-after"]) >= 1
    assert time.monotonic() - began < 5
    other.execute("ROLLBACK")
    assert client.post("/api/projects", json=body).status_code == 201


def test_locked_submissions_return_their_queue_slots(held, monkeypatch):
    from hindsight import api

    client, other, _, path = held
    monkeypatch.setattr(api, "write_demo", lambda name, folder: write_demo(name, folder, 3000))
    other.execute("BEGIN IMMEDIATE")
    try:
        for _ in range(api.MAX_PENDING):
            response = client.post("/api/demo/better")
            assert response.status_code == 503
            assert "locked" in response.json()["detail"]
    finally:
        other.execute("ROLLBACK")
    assert not Store(path).recent()
    assert client.post("/api/demo/better").status_code == 202


def test_so_is_a_request_whose_key_cannot_be_checked(held):
    client, other, secret, _ = held
    other.execute("PRAGMA locking_mode = EXCLUSIVE")
    other.execute("BEGIN EXCLUSIVE")
    other.execute("PRAGMA journal_mode")
    headers = {"Authorization": f"Bearer {secret}"}
    with pytest.MonkeyPatch.context() as patch:
        # In WAL mode readers are rarely locked out, so stand in for the moments when they are.
        def locked(self, key):
            with self.engine.writing():
                raise AssertionError("the file is not locked")

        patch.setattr(Store, "active_key", locked)
        said = client.get("/api/projects", headers=headers)
    assert said.status_code == 503 and "locked" in said.json()["detail"]
    other.execute("ROLLBACK")


def test_the_command_line_says_it_too(held, capsys):
    _, other, _, path = held
    other.execute("BEGIN IMMEDIATE")
    assert main(["project", "approvals", "default", "0", "--db", str(path)]) == 3
    assert "locked" in capsys.readouterr().err


def test_nobody_waits_for_half_a_minute():
    assert database.PATIENCE <= 10


def test_a_locked_file_does_not_hold_up_the_start_for_minutes(tmp_path, monkeypatch, capsys):
    path = tmp_path / "a.db"
    Store(path)
    with closing(sqlite3.connect(path, isolation_level=None)) as other:
        other.execute("PRAGMA journal_mode = DELETE")
        other.execute("PRAGMA locking_mode = EXCLUSIVE")
        other.execute("BEGIN EXCLUSIVE")
        monkeypatch.setattr(database, "PATIENCE", 0.05)
        began = time.monotonic()
        assert main(["project", "approvals", "default", "0", "--db", str(path)]) == 3
        assert time.monotonic() - began < 2  # it tried a hundred times before
    assert "locked" in capsys.readouterr().err


def test_a_verdict_is_saved_although_the_file_was_locked_for_a_moment(tmp_path, monkeypatch):
    logs, candidate, policy = write_demo("better", tmp_path / "demo")
    path = tmp_path / "a.db"
    Store(path)
    monkeypatch.setattr(database, "PATIENCE", 0.1)
    judge, other = service.judge_job, sqlite3.connect(path, isolation_level=None)
    asked = Store.finish
    waited = []

    def judged(job):
        report = judge(job)
        other.execute("BEGIN IMMEDIATE")
        return report

    def finish(*given):
        waited.append(1)
        if len(waited) == 3:
            other.execute("ROLLBACK")
        return asked(*given)

    monkeypatch.setattr(service, "judge_job", judged)
    monkeypatch.setattr(Store, "finish", finish)
    files = ["--logs", str(logs), "--candidate", str(candidate), "--policy", str(policy)]
    assert main(["evaluate", *files, "--db", str(path)]) == 0
    other.close()
    (run,) = Store(path).recent()
    assert run["status"] == "done" and len(waited) == 3
    said = [e["action"] for e in Store(path).events()]
    assert said.count("evaluation.finished") == 1
    assert Store(path).verify_events()["ok"]


def test_a_project_is_not_changed_by_half(held, monkeypatch):
    client, other, _, path = held
    for name in ("ben", "cy"):
        create_key(Store(path), name, "submitter", "cli", "person")
    change = {"approvals_needed": 1, "rollout_bounds": {"max_first_share": 0.02}}
    begun = []
    writing = database.Sqlite.writing

    def one_change_at_a_time(self, *began):
        begun.append(1)
        if len(begun) == 2:
            other.execute("BEGIN IMMEDIATE")
        return writing(self, *began)

    monkeypatch.setattr(database.Sqlite, "writing", one_change_at_a_time)
    said = client.patch("/api/projects/default", json=change)
    monkeypatch.undo()
    if other.in_transaction:
        other.execute("ROLLBACK")
    (kept,) = client.get("/api/projects").json()
    assert said.status_code == 200
    assert kept["approvals_needed"] == 1 and kept["rollout_bounds"]["max_first_share"] == 0.02


def test_many_who_wait_at_once_do_not_wait_one_after_the_other(held):
    client, other, _, _ = held
    other.execute("BEGIN IMMEDIATE")
    began = time.monotonic()
    with ThreadPoolExecutor(8) as pool:
        asked = [
            pool.submit(client.post, "/api/projects", json={"slug": f"w{i}", "name": "W"})
            for i in range(8)
        ]
        codes = {a.result().status_code for a in asked}
    took = time.monotonic() - began
    other.execute("ROLLBACK")
    assert codes == {503}
    assert took < 8 * 0.2  # one after the other would take at least this long


def test_the_answer_comes_before_a_reporter_gives_up():
    waits = inspect.signature(RolloutReporter).parameters["timeout"].default
    assert waits - 2 >= database.PATIENCE
