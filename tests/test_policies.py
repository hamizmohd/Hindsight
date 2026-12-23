import pytest
from test_rollout_api import approved

from hindsight import policies
from hindsight.config import parse_policy, rules_id
from hindsight.errors import ContractError
from hindsight.store import Conflict, Store

TEXT = """name = "Offers"
[[metrics]]
name = "converted"
role = "primary"
min_improvement = {}
"""


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "p.db")


def save(store, limit=0.0, note="", name="offers", project="default"):
    return policies.save(store, project, name, TEXT.format(limit), "ana", note)


def test_versions_and_what_changed(store):
    assert save(store) == {"project": "default", "name": "offers", "version": 1, "changes": []}
    assert save(store, 0.01, " Finance asked ")["changes"][0]["effect"] == "stricter"
    save(store, -0.02)
    versions = policies.history(store, "default", "offers")
    assert [v["version"] for v in versions] == [3, 2, 1]
    assert [[c["effect"] for c in v["changes"]] for v in versions] == [["looser"], ["stricter"], []]
    assert versions[1]["note"] == "Finance asked"
    (change,) = policies.compare(store, "default", "offers", 1, 3)
    assert (change["old"], change["new"]) == ("0", "-0.02")
    assert policies.get(store, "default", "offers")["version"] == 3
    assert policies.get(store, "default", "offers", 1)["policy_toml"] == TEXT.format(0.0)
    (newest,) = policies.listed(store)
    assert (newest["version"], newest["note"]) == (3, "")
    assert store.verify_events()["ok"]


def test_the_same_rules_make_no_new_version_but_old_ones_can_return(store):
    save(store)
    with pytest.raises(Conflict, match="rules of version 1"):
        policies.save(store, "default", "offers", TEXT.format("0.0  # same"), "ana")
    save(store, 0.01)
    assert save(store)["version"] == 3


def test_projects_and_names_are_apart(store):
    store.add_project("search", "Search", "ana")
    save(store)
    assert save(store, project="search")["version"] == 1
    assert save(store, name="prices")["version"] == 1
    assert [p["name"] for p in policies.listed(store, "default")] == ["offers", "prices"]


@pytest.mark.parametrize(
    ("given", "problem"),
    [
        ({"name": "No Spaces"}, "policy name"),
        ({"project": "gone"}, "No project"),
        ({"note": "x" * 201}, "one line"),
        ({"note": "a\nb"}, "one line"),
        ({"limit": '"text"'}, "Invalid release policy"),
    ],
)
def test_what_is_refused(store, given, problem):
    with pytest.raises(ContractError, match=problem):
        save(store, **given)
    assert policies.listed(store) == []


def test_missing_ones(store):
    save(store)
    with pytest.raises(ContractError, match="no version 2"):
        policies.get(store, "default", "offers", 2)
    for look in (policies.get, policies.history):
        with pytest.raises(ContractError, match="No policy 'x'"):
            look(store, "default", "x")


def test_an_evaluation_finds_its_version_by_its_rules(store):
    run = approved(store)
    save(store)
    assert policies.matching(store, run) is None
    with store.write() as db:
        rules = rules_id(parse_policy(TEXT.format(0.0)))
        db.execute("UPDATE evaluations SET rules_id = ?", (rules,))
    save(store, 0.01)
    found = policies.matching(store, run)
    assert (found["name"], found["version"], found["newest"]) == ("offers", 1, 2)


@pytest.mark.parametrize(
    ("statement", "problem"),
    [
        ("UPDATE policies SET policy_toml = policy_toml || ' '", "differs"),
        ("UPDATE policies SET note = 'x'", "differs"),
        ("DELETE FROM policies WHERE version = 2", "version 2, was removed"),
    ],
)
def test_editing_the_database_shows(store, statement, problem):
    save(store)
    save(store, 0.01)
    with store.write() as db:
        db.execute(statement)
    assert problem in store.verify_events()["message"]
