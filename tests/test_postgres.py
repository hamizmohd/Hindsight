"""What can go wrong only with PostgreSQL. The other tests run on both databases."""

import os
import sqlite3
import uuid
from contextlib import closing

import pytest

from hindsight.cli import main
from hindsight.database import _TABLES, DatabaseInUse, DatabaseUnavailable, Sqlite
from hindsight.errors import ContractError
from hindsight.store import Store

SERVER = os.environ.get("HINDSIGHT_TEST_POSTGRES")
pytestmark = pytest.mark.skipif(not SERVER, reason="needs HINDSIGHT_TEST_POSTGRES")
if SERVER:
    import psycopg

    from hindsight.postgres import _SCHEMA, Postgres, _translated


@pytest.fixture
def admin():
    with psycopg.connect(SERVER, autocommit=True) as db:
        yield db


@pytest.fixture
def place(admin):
    """The address of an empty schema."""
    name = f"p_{uuid.uuid4().hex[:16]}"
    admin.execute(f"CREATE SCHEMA {name}")
    yield f"{SERVER}?options=-csearch_path%3D{name}"
    admin.execute(f"DROP SCHEMA {name} CASCADE")


@pytest.fixture
def store(place):
    made = Store(place)
    yield made
    made.close()


def cut_off(admin):
    """End every other connection, as a restart of the server would."""
    admin.execute(
        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
        "WHERE pid != pg_backend_pid() AND application_name = 'hindsight-lost'"
    )


def test_both_databases_have_the_same_tables(store, admin, place, tmp_path):
    engine = Sqlite(tmp_path / "a.db")
    with closing(sqlite3.connect(engine.path)) as db:
        for statement in engine.statements(0):
            db.execute(statement)
        tables = [
            r[0]
            for r in db.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite%'"
            )
        ]
        here = {
            t: {r[1]: bool(r[3]) for r in db.execute(f"PRAGMA table_info({t})")} for t in tables
        }
        keys = {t: {r[1] for r in db.execute(f"PRAGMA table_info({t})") if r[5]} for t in tables}
    there: dict[str, dict[str, bool]] = {}
    schema = place.rsplit("%3D", 1)[1]
    for table, column, nullable in admin.execute(
        "SELECT table_name, column_name, is_nullable FROM information_schema.columns "
        "WHERE table_schema = %s",
        (schema,),
    ):
        there.setdefault(table, {})[column] = nullable == "NO"
    assert set(there) - set(here) == {"last_event", "hindsight_version"}
    for table, columns in here.items():
        found = {k: v for k, v in there[table].items() if k != "rowid"}
        assert set(found) == set(columns), table
        # SQLite does not report a key as NOT NULL.
        assert {k for k, v in found.items() if v} == {k for k, v in columns.items() if v} | keys[
            table
        ]


def test_marks_are_translated_outside_of_quotes():
    assert (
        _translated("a = ? AND b LIKE '50%?' AND 5 % 2") == b"a = %s AND b LIKE '50%%?' AND 5 %% 2"
    )
    assert _TABLES and _SCHEMA


def test_a_restart_of_the_database_is_survived(place, admin):
    store = Store(f"{place}&application_name=hindsight-lost")
    store.add_project("web", "Web", "ana")
    cut_off(admin)
    store.add_project("app", "App", "ana")
    cut_off(admin)
    assert [p["slug"] for p in store.projects()] == ["default", "app", "web"]
    assert store.verify()["ok"]
    store.close()


def test_whoever_must_be_alone_waits_for_every_server(place, admin):
    first, second = Store(f"{place}&application_name=hindsight-lost"), Store(place)
    one, two = first.join(), second.join()
    with pytest.raises(DatabaseInUse, match="Stop every server"):
        second.claim_server()
    two.close()
    with pytest.raises(DatabaseInUse):
        second.claim_server()
    cut_off(admin)
    alone = second.claim_server()  # as if the first server had died
    for _ in range(2):
        with pytest.raises(DatabaseInUse, match="copied or upgraded"):
            one.keep()
    with pytest.raises(DatabaseInUse):
        second.join()
    alone.close()
    one.keep()
    with pytest.raises(DatabaseInUse):
        second.claim_server()
    one.close()
    first.close()
    second.close()


def test_a_change_that_failed_halfway_is_never_reported_as_saved(store):
    with pytest.raises(RuntimeError, match="not saved"), store.write() as db:
        db.execute("INSERT INTO projects (slug, name, created_at) VALUES ('a', 'A', '')")
        with pytest.raises(psycopg.Error):
            db.execute("SELECT nothing FROM nowhere")
    assert [p["slug"] for p in store.projects()] == ["default"]
    store.add_project("web", "Web", "ana")
    assert store.verify()["ok"]


def test_a_reader_cannot_write_and_sees_one_moment(store, place):
    other = Store(place)
    with store.read() as db:
        assert db.execute("SELECT COUNT(*) FROM projects").fetchone()[0] == 1
        other.add_project("web", "Web", "ana")
        assert db.execute("SELECT COUNT(*) FROM projects").fetchone()[0] == 1
    assert len(store.projects()) == 2
    with pytest.raises(psycopg.Error), store.read() as db:
        db.execute("DELETE FROM projects")
    other.close()


def test_two_schemas_do_not_disturb_each_other(place, admin):
    admin.execute("CREATE SCHEMA p_second")
    try:
        one, two = Store(place), Store(f"{SERVER}?options=-csearch_path%3Dp_second")
        locks = one.claim_server(), two.claim_server()
        with one.write() as db:
            db.execute("SELECT 1")
            two.add_project("web", "Web", "ana")
        assert (len(one.projects()), len(two.projects())) == (1, 2)
        for lock in locks:
            lock.close()
        one.close()
        two.close()
    finally:
        admin.execute("DROP SCHEMA p_second CASCADE")


def test_places_that_cannot_be_used(place, admin, store):
    with store.write() as db:
        db.execute("UPDATE hindsight_version SET version = 99")
    with pytest.raises(ContractError, match="newer"):
        Store(place)
    with pytest.raises(ContractError, match="no such schema"):
        Store(f"{SERVER}?options=-csearch_path%3Dnowhere")
    schema = place.rsplit("%3D", 1)[1]
    admin.execute(f"DROP TABLE {schema}.hindsight_version")
    with pytest.raises(ContractError, match="another program"):
        Store(place)


def test_no_message_shows_the_password(capsys):
    address = "postgresql://ana:s3cret-word@127.0.0.1:1/shop"
    with pytest.raises(DatabaseUnavailable, match=r"'shop' on 127\.0\.0\.1") as away:
        Store(address)
    assert "s3cret-word" not in str(away.value)
    assert away.value.__cause__ is None and away.value.__suppress_context__
    with pytest.raises(ContractError) as unreadable:
        Postgres("postgresql://ana:s3cret-word@127.0.0.1:1/shop?nonsense=1")
    assert "s3cret-word" not in str(unreadable.value)
    assert main(["audit", "verify", "--db", address]) == 3
    said = capsys.readouterr()
    assert "Cannot reach" in said.err and "s3cret-word" not in said.err + said.out


def test_an_empty_database_does_not_verify(place, capsys):
    assert main(["audit", "verify", "--db", place]) == 3
    assert "No database at" in capsys.readouterr().err


def test_text_that_cannot_be_saved_is_refused(store):
    assert store.get("a") is None
    with pytest.raises(ContractError, match="NUL"):
        store.get("a\0b")


def test_the_events_cannot_be_emptied(store):
    store.add_project("web", "Web", "ana")
    with pytest.raises(psycopg.Error, match="append-only"), store.write() as db:
        db.execute("TRUNCATE events")
