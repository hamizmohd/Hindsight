"""Another program holds the database file. The answer comes soon, and says so."""

import sqlite3
import time
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from hindsight import database
from hindsight.api import create_app
from hindsight.auth import create_key
from hindsight.cli import main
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
