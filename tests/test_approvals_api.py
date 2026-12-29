"""The same rules through the web API, where the role and the name come from the key."""

import pytest
from fastapi.testclient import TestClient
from test_rollout_api import approved

from hindsight.api import create_app
from hindsight.auth import create_key
from hindsight.cli import main
from hindsight.store import Store


@pytest.fixture
def people(tmp_path):
    """A client for each person, and a finished run that Ana did not submit."""
    path = tmp_path / "a.db"
    store = Store(path)
    keys = {
        name: create_key(store, name, role, "cli", "person")["secret"]
        for name, role in (
            ("ana", "submitter"),
            ("ben", "submitter"),
            ("cy", "admin"),
            ("vi", "viewer"),
        )
    }
    app = create_app(path, token="t" * 32)
    with TestClient(app, base_url="http://localhost") as client:

        def call(who, method, path, **more):
            token = keys.get(who, "t" * 32)
            return client.request(
                method, path, headers={"Authorization": f"Bearer {token}"}, **more
            )

        call.run = approved(store)
        yield call


def test_from_the_setting_to_the_rollout(people):
    rules = {"json": {"approvals_needed": 1}}
    changed = people("cy", "PATCH", "/api/projects/default", **rules)
    assert (changed.status_code, changed.json()["approvals_needed"]) == (200, 1)
    where, begin = f"/api/evaluations/{people.run}", {"json": {"evaluation_id": people.run}}
    begin["json"]["plan"] = {"decisions_per_unit": 1}
    assert people("ana", "POST", "/api/rollouts", **begin).status_code == 409
    release = people("ana", "GET", where).json()["release"]
    # The run came from the command line, so nobody knows who submitted it.
    assert (release["needed"], release["submitter_unknown"], release["refusal"]) == (2, True, None)
    assert [w["id"] for w in people("ben", "GET", "/api/approvals").json()] == [people.run]
    for name in ("ana", "ben"):
        assert people(name, "POST", f"{where}/approval").status_code == 201
    assert people("ben", "GET", "/api/approvals").json() == []
    assert people("ben", "DELETE", f"{where}/approval").json()["ready"] is False
    assert people("ben", "POST", f"{where}/approval").json()["ready"] is True
    assert people("ana", "POST", "/api/rollouts", **begin).status_code == 201


def test_roles(people):
    rules = {"json": {"approvals_needed": 1}}
    for name in ("ana", "vi"):
        assert people(name, "PATCH", "/api/projects/default", **rules).status_code == 403
    people("cy", "PATCH", "/api/projects/default", **rules)
    where = f"/api/evaluations/{people.run}/approval"
    assert people("vi", "POST", where).status_code == 403
    shared = people("the shared token", "POST", where)
    assert shared.status_code == 409 and "your own access key" in shared.json()["detail"]


@pytest.mark.parametrize("wrong", [{"approvals_needed": n} for n in (-1, 6, "1", True)] + [{}])
def test_wrong_numbers(people, wrong):
    assert people("cy", "PATCH", "/api/projects/default", json=wrong).status_code == 422


def test_the_command(tmp_path, capsys):
    db = tmp_path / "c.db"
    store = Store(db)
    command = ["project", "approvals", "default", "1", "--db", str(db)]
    assert main(command) == 3
    assert "at least 2 access keys" in capsys.readouterr().err
    for name in ("ana", "ben"):
        create_key(store, name, "submitter", "cli", "person")
    assert main(command) == 0
    assert store.projects()[0]["approvals_needed"] == 1
