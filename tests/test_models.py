"""The page of one model: every verdict and rollout, and how its rules changed."""

import pytest
from fastapi.testclient import TestClient
from test_policies import TEXT
from test_rollout_api import PLAN, approved, arm

from hindsight import models, service
from hindsight.api import create_app
from hindsight.store import NotFound, Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "a.db")


def name_of(store, run):
    return next(e["name"] for e in store.recent() if e["id"] == run)


def test_the_whole_story(store):
    first = approved(store)
    rollout = service.start_rollout(store, first, PLAN, "ana")["id"]
    service.observe(store, rollout, "k", arm(400, complained=0.3), arm(1600), "job")
    second = approved(store)
    found = models.story(store, "default", name_of(store, first))
    assert [e["id"] for e in found["evaluations"]] == [second, first]
    assert found["total"] == 2 and found["evaluations"][0]["primary"]["name"]
    assert "policy_toml" not in found["evaluations"][0]
    assert [(r["id"], r["state"]) for r in found["rollouts"]] == [(rollout, "rolled_back")]
    actions = [e["action"] for e in found["timeline"]]
    assert actions[0] == "evaluation.finished"
    assert actions.index("rollout.rolled_back") < actions.index("rollout.started")
    assert "rollout.observed" not in actions
    assert set().union(*(e["detail"] for e in found["timeline"])) <= set(models.DETAILS)


def test_rules_that_changed(store):
    runs = [approved(store) for _ in range(3)]
    with store.write() as db:
        db.execute("UPDATE evaluations SET policy_toml = ?", (TEXT.format(0.0),))
        easier = TEXT.format(-0.5)
        db.execute(
            "UPDATE evaluations SET policy_toml = ?, rules_id = 'other' WHERE id = ?",
            (easier, runs[1]),
        )
        db.execute(
            "UPDATE evaluations SET policy_toml = '?', rules_id = 'odd' WHERE id = ?", (runs[2],)
        )
    odd, changed = models.story(store, "default", name_of(store, runs[0]))["rules"]
    assert (odd["id"], odd["changes"]) == (runs[2], [])
    assert changed["id"] == runs[1]
    assert [c["effect"] for c in changed["changes"]] == ["looser"]


def test_one_name_in_one_project(store):
    run = approved(store)
    name = name_of(store, run)
    store.add_project("web", "Web", "ana")
    for project, other in (("web", name), ("default", name.upper()), ("default", "%")):
        with pytest.raises(NotFound):
            models.story(store, project, other)


def test_the_endpoint_takes_any_name(tmp_path, store):
    run, odd = approved(store), "Preis/Modell 100% & é?"
    with store.write() as db:
        db.execute("UPDATE evaluations SET name = ? WHERE id = ?", (odd, run))
    with TestClient(create_app(tmp_path / "a.db"), base_url="http://localhost") as client:
        said = client.get("/api/models/default", params={"name": odd})
        assert said.status_code == 200 and said.json()["name"] == odd
        assert client.get("/api/models/default", params={"name": "none"}).status_code == 404
        assert client.get("/api/models/default").status_code == 422
