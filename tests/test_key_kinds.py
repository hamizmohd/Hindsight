"""Keys of programs are not people: they cannot approve, and do not say who submitted a model."""

import pytest
from fastapi.testclient import TestClient
from test_approvals import store, submitted
from test_rollout_api import BASE

from hindsight import approvals
from hindsight.api import create_app
from hindsight.auth import create_key
from hindsight.cli import main
from hindsight.errors import ContractError
from hindsight.store import Conflict

__all__ = ["store"]


def test_a_key_of_a_program_cannot_approve(store):
    create_key(store, "ci", "submitter", "cy", "service")
    run = submitted(store)
    with pytest.raises(Conflict, match="belongs to a program"):
        approvals.approve(store, run, "ci")
    assert "program" in approvals.view(store, run, "ci")["refusal"]


def test_what_a_program_submits_has_an_unknown_submitter(store):
    create_key(store, "ci", "submitter", "cy", "service")
    run = submitted(store, actor="ci")
    state = approvals.approve(store, run, "ana")
    assert state["submitter_unknown"] and state["needed"] == 2 and not state["ready"]
    assert approvals.approve(store, run, "ben")["ready"]


def test_a_key_is_one_of_a_program_unless_somebody_says_otherwise(store):
    assert create_key(store, "new", "submitter", "cy")["kind"] == "service"
    assert create_key(store, "dee", "submitter", "cy", "person")["kind"] == "person"
    with pytest.raises(ContractError, match="router"):
        create_key(store, "edge", "router", "cy", "person")
    with pytest.raises(ContractError, match="person or service"):
        create_key(store, "odd", "submitter", "cy", "robot")


def test_programs_do_not_count_as_people_who_could_approve(store):
    for name in ("ci", "reports", "export"):
        create_key(store, name, "submitter", "cy", "service")
    with pytest.raises(Conflict, match=r"There are 3\."):  # ana, ben and cy
        store.set_approvals("default", 3, "cy")


def older(store, *names):
    """As an upgrade from 2.9.0 leaves these keys."""
    with store.write() as db:
        for name in names:
            db.execute("UPDATE keys SET kind = 'unknown' WHERE name = ?", (name,))


def test_an_older_key_cannot_approve_until_an_admin_says_whose_it_is(store):
    run = submitted(store)
    approvals.approve(store, run, "ben")
    older(store, "ben", "ana")
    state = approvals.view(store, run, "cy")
    assert not state["given"] and state["submitter_unknown"]
    with pytest.raises(Conflict, match="An admin has to say"):
        approvals.approve(store, submitted(store, name="b"), "ben")
    for name in ("ana", "ben"):
        store.set_kind(store.keys[name]["id"], "person", "cy")
    assert approvals.view(store, run, "cy")["ready"]


def test_the_answer_is_final(store):
    key = create_key(store, "ci", "submitter", "cy", "service")
    with pytest.raises(Conflict, match="Create a new key"):
        store.set_kind(key["id"], "person", "cy")
    with pytest.raises(Conflict, match="Create a new key"):
        store.set_kind(store.keys["ana"]["id"], "service", "cy")


def test_over_the_api(store):
    client = TestClient(create_app(store.target), base_url=BASE)
    made = client.post("/api/keys", json={"name": "ci", "role": "submitter"}).json()
    assert made["kind"] == "service"
    body = {"name": "dee", "role": "submitter", "kind": "person"}
    assert client.post("/api/keys", json=body).json()["kind"] == "person"
    older(store, "ben")
    ben = store.keys["ben"]["id"]
    as_ana = {"Authorization": f"Bearer {store.keys['ana']['secret']}"}
    say = {"kind": "person"}
    assert client.post(f"/api/keys/{ben}/kind", json=say, headers=as_ana).status_code == 403
    assert client.post(f"/api/keys/{ben}/kind", json=say).status_code == 200
    assert {k["name"]: k["kind"] for k in client.get("/api/keys").json()}["ben"] == "person"
    assert client.post(f"/api/keys/{ben}/kind", json={"kind": "service"}).status_code == 409


def test_on_the_command_line(store, capsys):
    db = str(store.target)
    assert main(["keys", "create", "--name", "ci", "--role", "submitter", "--db", db]) == 0
    assert "cannot approve" in capsys.readouterr().out
    person = ["keys", "create", "--name", "dee", "--role", "submitter", "--kind", "person"]
    assert main([*person, "--db", db]) == 0
    older(store, "ben")
    assert main(["keys", "kind", store.keys["ben"]["id"], "person", "--db", db]) == 0
    capsys.readouterr()
    assert main(["keys", "list", "--db", db]) == 0
    lines = {line.split()[-1]: line for line in capsys.readouterr().out.splitlines()}
    assert "service" in lines["ci"] and "person" in lines["dee"] and "person" in lines["ben"]
