"""Copying everything to another database."""

import os
import uuid

import pytest
from tamper import edit, edit_events
from test_policies import TEXT as RULES
from test_rollout_api import PLAN, approved, observation

import hindsight.cli
import hindsight.database
from hindsight import following, moving, people, policies, rechecks, service
from hindsight.auth import create_key
from hindsight.cli import main
from hindsight.database import DatabaseInUse
from hindsight.errors import ContractError
from hindsight.sso import Identity
from hindsight.store import Conflict, NotFound, Store

SERVER = os.environ.get("HINDSIGHT_TEST_POSTGRES")


def fill(store):
    """Something in every table."""
    for name in ("zoe", "ana", "bob"):
        create_key(store, name, "submitter", "x", "person")
    key = create_key(store, "gone", "viewer", "x")
    store.revoke_key(key["id"], "x", bootstrap=True)
    people.sign_in(store, Identity("i", "s", "eve", "viewer"), 9999)
    store.add_project("web", "Wéb 店", "ana")
    policies.save(store, "web", "offers", RULES.format(0.0), "ana", "first")
    store.derive("part", "whole", "ana")
    store.alert_position()
    run = approved(store, name="live")
    rollout = service.start_rollout(store, run, PLAN, "ana")["id"]
    sent = observation("k1")
    service.observe(store, rollout, *(sent[k] for k in ("key", "candidate", "control")), "ana")
    said = following.Report("a" * 32, "running", 0.2, 3, 40, 0, 7.5, fallbacks=1)
    service.report_router(store, rollout, said, "edge")
    other = approved(store, name="waiting")
    series = rechecks.start(store, other, "ana", folder="offers")
    rechecks.refuse(store, rechecks.Batch(series["id"], "week-1", "[]"), "unreadable")
    store.set_approvals("default", 1, "ana")
    with store.write() as db:
        db.execute(
            "INSERT INTO approvals (evaluation_id, actor, at) VALUES (?, 'bob', '')", (other,)
        )
        hindsight.store.add_event(db, "bob", "release.approved", other, {})
    assert store.verify_events()["ok"], store.verify_events()
    return rollout


def everything(store):
    with store.read() as db:
        return {t: list(moving._rows(db, t)) for t in moving.TABLES}


@pytest.fixture
def original(tmp_path):
    store = Store(tmp_path / "old.db")
    fill(store)
    return store


def test_every_table_is_copied(original, tmp_path):
    with original.read() as db:
        catalogue = (
            "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
            if SERVER
            else "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite%'"
        )
        names = {r[0] for r in db.execute(catalogue).fetchall()}
    assert names - {"last_event", "hindsight_version"} == set(moving.TABLES)
    before = everything(original)
    assert all(before.values()), [t for t, rows in before.items() if not rows]
    counts = moving.copy(original.target, tmp_path / "new.db")
    copied = Store(tmp_path / "new.db")
    assert everything(copied) == before == everything(original)
    assert counts == {t: len(rows) for t, rows in before.items()}
    assert copied.verify_events() == original.verify_events()


def test_work_goes_on_in_the_copy(original, tmp_path):
    moving.copy(original.target, tmp_path / "new.db")
    store = Store(tmp_path / "new.db")
    newest = store.recent(1)[0]["seq"]
    run = approved(store, name="after")
    assert store.recent(1)[0]["seq"] == newest + 1
    store.set_approvals("default", 0, "ana")
    assert service.start_rollout(store, run, PLAN, "ana")["state"] == "running"
    assert [k["name"] for k in store.list_keys()] == ["zoe", "ana", "bob", "gone"]
    assert store.verify_events()["ok"], store.verify_events()


def test_a_place_with_data_is_never_overwritten(original, tmp_path):
    taken = Store(tmp_path / "taken.db")
    taken.add_project("mine", "Mine", "ana")
    with pytest.raises(Conflict, match="already holds"):
        moving.copy(original.target, taken.target)
    with pytest.raises(Conflict, match="already holds"):
        moving.copy(original.target, original.target)
    assert [p["slug"] for p in taken.projects()] == ["default", "mine"]


def test_a_damaged_original_is_not_copied(original, tmp_path):
    edit(original, "UPDATE projects SET name = 'Other' WHERE slug = 'web'")
    with pytest.raises(ContractError, match="not intact"):
        moving.copy(original.target, tmp_path / "new.db")
    assert empty(tmp_path / "new.db")


def test_a_trail_that_was_cut_off_is_not_copied(original, tmp_path):
    newest = original.verify_events()["checked"]
    edit_events(original, f"DELETE FROM events WHERE seq = {newest}")  # noqa: S608
    with pytest.raises(ContractError, match=f"broken at event {newest}"):
        moving.copy(original.target, tmp_path / "new.db")


def empty(target):
    engine = moving.engine_of(target)
    engine.prepare()
    with engine.reading() as db:
        return engine.version(db) == 0


@pytest.mark.parametrize("table", ["keys", "recheck_batches"])
def test_a_copy_that_differs_is_not_saved(original, tmp_path, monkeypatch, table):
    real = moving._transfer

    def careless(old, new, name):
        seen = real(old, new, name)
        if name == table:
            new.execute(f"DELETE FROM {table}")  # noqa: S608
        return seen

    monkeypatch.setattr(moving, "_transfer", careless)
    with pytest.raises(ContractError, match=f"'{table}' differs"):
        moving.copy(original.target, tmp_path / "new.db")
    assert empty(tmp_path / "new.db")
    monkeypatch.undo()
    moving.copy(original.target, tmp_path / "new.db")  # and the place can still be used


def test_a_running_server_must_be_stopped_first(original, tmp_path, capsys):
    lock = original.join()
    assert main(["copy", str(original.target), str(tmp_path / "new.db")]) == 3
    assert capsys.readouterr().err.startswith("error: ")
    with pytest.raises(DatabaseInUse):
        moving.copy(original.target, tmp_path / "new.db")
    lock.close()
    moving.copy(original.target, tmp_path / "new.db")


def test_sources_that_cannot_be_copied(original, tmp_path):
    with pytest.raises(NotFound):
        moving.copy(tmp_path / "none.db", tmp_path / "new.db")
    if not SERVER:
        assert not (tmp_path / "none.db").exists() and not (tmp_path / "new.db").exists()
        for version, said in ((10, "older"), (99, "newer")):
            edit(original, f"PRAGMA user_version = {version}")
            with pytest.raises(ContractError, match=said):
                moving.copy(original.target, tmp_path / "new.db")


def test_the_command_line(original, tmp_path, capsys):
    old, new = str(original.target), str(tmp_path / "new.db")
    assert main(["copy", old, new]) == 0
    assert "Copied 2 evaluations, 1 rollouts and all" in capsys.readouterr().out
    assert main(["copy", old, new]) == 3
    assert "already holds" in capsys.readouterr().err
    assert main(["audit", "verify", "--db", new]) == 0


@pytest.mark.skipif(not SERVER, reason="needs HINDSIGHT_TEST_POSTGRES")
def test_from_a_file_to_postgresql_and_back(tmp_path, monkeypatch):
    import psycopg

    for module in (hindsight.store, hindsight.cli, moving):  # files are files in this test
        monkeypatch.setattr(module, "engine_of", hindsight.database.engine_of)
    name = f"p_{uuid.uuid4().hex[:16]}"
    there = f"{SERVER}?options=-csearch_path%3D{name}"
    with psycopg.connect(SERVER, autocommit=True) as admin:
        admin.execute(f"CREATE SCHEMA {name}")
        try:
            file = Store(tmp_path / "old.db")
            fill(file)
            moving.copy(file.target, there)
            moving.copy(there, tmp_path / "back.db")
            middle, back = Store(there), Store(tmp_path / "back.db")
            assert everything(file) == everything(middle) == everything(back)
            heads = {s.verify_events()["head"] for s in (file, middle, back)}
            assert len(heads) == 1
            approved(middle, name="after")
            assert middle.verify_events()["ok"]
            middle.close()
        finally:
            admin.execute(f"DROP SCHEMA {name} CASCADE")
