import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest
from tamper import edit, edit_events

from hindsight.errors import ContractError
from hindsight.store import Conflict, NotFound, Store

V1_SCHEMA = """
CREATE TABLE evaluations (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  id TEXT NOT NULL UNIQUE,
  created_at TEXT NOT NULL,
  origin TEXT NOT NULL,
  name TEXT NOT NULL,
  logs_sha256 TEXT NOT NULL,
  logs_fingerprint TEXT NOT NULL,
  candidate_sha256 TEXT NOT NULL,
  policy_toml TEXT NOT NULL,
  rules_id TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('running', 'done', 'failed')),
  verdict TEXT,
  error TEXT,
  report TEXT
);
CREATE INDEX by_logs ON evaluations (logs_fingerprint, candidate_sha256);
"""
REPORT = {
    "verdict": "approve",
    "metrics": [
        {
            "name": "converted",
            "role": "primary",
            "min_improvement": 0.0,
            "dr": {"estimate": 0.02, "low": 0.01, "high": 0.03},
        }
    ],
}

# What 2.10.0 added, besides a column of the table fallbacks.
BEFORE_KINDS = (
    "ALTER TABLE keys DROP COLUMN kind",
    "ALTER TABLE projects DROP COLUMN rollout_bounds",
    "ALTER TABLE approvals DROP COLUMN bounds",
)
# The trail of these imitated databases was written by today's code, so it knows the kind.
KINDS_AS_RECORDED = "UPDATE keys SET kind = 'service'"
BEFORE_RECHECKS = f"""
{";".join(BEFORE_KINDS)};
DROP TABLE fallbacks;
ALTER TABLE rollouts DROP COLUMN starts;
DROP TABLE sessions;
DROP TABLE people;
DROP TABLE recheck_batches;
DROP TABLE rechecks;
DROP INDEX by_recheck;
ALTER TABLE evaluations DROP COLUMN recheck_id;
ALTER TABLE evaluations DROP COLUMN batch;
ALTER TABLE evaluations DROP COLUMN look;
"""


def v1_database(path):
    db = sqlite3.connect(path)
    db.executescript(V1_SCHEMA)
    rows = [
        ("old1", "done", "approve", json.dumps(REPORT), "c1"),
        ("old2", "failed", None, None, "c2"),
    ]
    for run, status, verdict, report, candidate in rows:
        db.execute(
            "INSERT INTO evaluations (id, created_at, origin, name, logs_sha256, "
            "logs_fingerprint, candidate_sha256, policy_toml, rules_id, status, verdict, report) "
            "VALUES (?, '2026-01-01T00:00:00+00:00', 'api', 'n', 's', 'L', ?, '', 'r', ?, ?, ?)",
            (run, candidate, status, verdict, report),
        )
    db.commit()
    db.close()


def begin(store, candidate="c", **kw):
    args = dict(
        origin="cli",
        name="n",
        logs_sha="s",
        fingerprint="L",
        candidate_sha=candidate,
        policy_toml="",
        rules="r",
    )
    return store.begin(**{**args, **kw})


@pytest.mark.sqlite
def test_v1_database_migrates_with_its_rows(tmp_path):
    path = tmp_path / "v1.db"
    v1_database(path)
    store = Store(path)
    rows = {r["id"]: r for r in store.recent()}
    assert rows["old1"]["project"] == "default"
    assert rows["old1"]["actor"] == ""
    assert rows["old1"]["primary"] == {
        "name": "converted",
        "estimate": 0.02,
        "low": 0.01,
        "high": 0.03,
        "min_improvement": 0.0,
        "direction": None,
        "scale": None,
    }
    assert rows["old2"]["primary"] is None
    assert store.get("old1")["report"] == REPORT
    assert store.projects()[0]["evaluations"] == 2
    # The v1 budget carries over: c1 used the log first, the failed c2 does not count.
    assert begin(store, "c3")[1] == 1
    assert store.verify_events()["ok"]
    assert [e["action"] for e in store.events()][-1] == "database.migrated"
    Store(path)  # opening again changes nothing
    assert len(store.projects()) == 1


@pytest.mark.sqlite
def test_processes_opening_one_v1_database_migrate_it_once(tmp_path):
    path = tmp_path / "v1.db"
    v1_database(path)
    with ThreadPoolExecutor(8) as pool:
        stores = list(pool.map(lambda _: Store(path), range(8)))
    done = ["database.sealed", "database.migrated"]  # newest first
    assert [e["action"] for e in stores[0].events()] == done


@pytest.mark.sqlite
def test_newer_database_is_refused(tmp_path):
    path = tmp_path / "n.db"
    db = sqlite3.connect(path)
    db.execute("PRAGMA user_version = 99")
    db.close()
    with pytest.raises(ContractError, match="newer"):
        Store(path)


def test_change_and_its_event_are_one_transaction(tmp_path, monkeypatch):
    store = Store(tmp_path / "a.db")
    run = begin(store)[0]

    def broken(*_):
        raise RuntimeError("disk full")

    monkeypatch.setattr("hindsight.store.add_event", broken)
    with pytest.raises(RuntimeError):
        store.finish(run, REPORT)
    with pytest.raises(RuntimeError):
        store.add_project("web", "Web", "x")
    with pytest.raises(RuntimeError):
        begin(store, "other")
    assert store.get(run)["status"] == "running"
    assert [p["slug"] for p in store.projects()] == ["default"]
    assert len(store.recent()) == 1


def test_parallel_writers_keep_one_unbroken_chain(tmp_path):
    path = tmp_path / "a.db"
    Store(path)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: begin(Store(path), str(i)), range(40)))
    result = Store(path).verify_events()
    assert (result["ok"], result["checked"]) == (True, 40)


@pytest.mark.parametrize(
    ("sql", "broken"),
    [
        ("UPDATE events SET actor = 'someone else' WHERE seq = 2", 2),
        ("UPDATE events SET detail = '{}' WHERE seq = 1", 1),
        ("UPDATE events SET detail = 'not json' WHERE seq = 3", 3),
        ("DELETE FROM events WHERE seq = 2", 2),
        ("DELETE FROM events WHERE seq = 3", 3),
    ],
)
def test_verify_names_the_first_broken_event(tmp_path, sql, broken):
    store = Store(tmp_path / "a.db")
    for i in range(3):
        begin(store, str(i))
    with pytest.raises(Exception, match="append-only"):
        edit(store, sql)
    edit_events(store, sql)
    result = store.verify_events()
    assert (result["ok"], result["first_broken"]) == (False, broken)


def test_projects_count_verdicts_and_must_exist(tmp_path):
    store = Store(tmp_path / "a.db")
    store.add_project("web", "Web shop", "x")
    for i, verdict in enumerate(["approve", "block", "insufficient_evidence"]):
        run = begin(store, str(i), project="web")[0]
        store.finish(run, {**REPORT, "verdict": verdict})
    web = store.projects()[1]
    assert [web[k] for k in ("evaluations", "approved", "blocked", "refused")] == [3, 1, 1, 1]
    # The candidate budget belongs to the log, so another project does not reset it.
    assert begin(store, "new", project="default")[1] == 3
    with pytest.raises(NotFound):
        begin(store, project="nope")
    with pytest.raises(Conflict):
        store.add_project("web", "Again", "x")
    for slug in ("", "Web", "a b", "-x", "a" * 64):
        with pytest.raises(ContractError):
            store.add_project(slug, "n", "x")


def test_list_filters_and_search_is_literal(tmp_path):
    store = Store(tmp_path / "a.db")
    for name in ("50% off", "500 off", "a_b"):
        begin(store, name, name=name)
    assert [r["name"] for r in store.recent(q="50%")] == ["50% off"]
    assert [r["name"] for r in store.recent(q="_")] == ["a_b"]
    assert [r["seq"] for r in store.recent(before=3, limit=1)] == [2]
    assert store.recent(q="'; DROP TABLE evaluations; --") == []
    assert store.recent(verdict="approve") == []


@pytest.mark.sqlite
def test_lists_learn_which_metrics_are_rates_when_an_older_database_is_opened(tmp_path):
    from test_rollout_api import approved

    path = tmp_path / "old.db"
    store = Store(path)
    run = approved(store)
    db = sqlite3.connect(path)
    old = {"name": "converted", "estimate": 0.01, "low": 0.005, "high": 0.015}
    db.execute(
        "UPDATE evaluations SET primary_metric = ?",
        (json.dumps({**old, "min_improvement": 0.0}),),
    )
    db.execute("DROP TABLE alert_position")
    db.execute("ALTER TABLE evaluations DROP COLUMN signature")
    db.execute("ALTER TABLE projects DROP COLUMN approvals_needed")
    db.execute("DROP TABLE policies")
    db.execute("DROP TABLE router_reports")
    db.execute("ALTER TABLE rollouts DROP COLUMN watching")
    db.execute("ALTER TABLE rollouts DROP COLUMN periods")
    db.execute("ALTER TABLE rollouts DROP COLUMN health")
    db.executescript(BEFORE_RECHECKS)
    db.execute("DROP TABLE approvals")
    db.execute("PRAGMA user_version = 4")
    db.commit()
    db.close()
    again = Store(path)
    assert again.recent(5)[0]["id"] == run
    assert "scale" in again.recent(5)[0]["primary"]
    assert again.verify()["ok"], again.verify()


def test_only_yes_or_no_metrics_count_as_rates():
    from hindsight.audit import scales_of

    metrics = [{"name": "bought", "logged_mean": 0.2}, {"name": "revenue", "logged_mean": 0.7}]
    report = {"metrics": metrics, "diagnostics": {"decisions": 1000, "events": [200.0, 90.0]}}
    assert scales_of(report) == {"bought": "rate"}
    assert scales_of({}) == {}
