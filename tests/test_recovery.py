"""Recovery drills with disposable SQLite databases and simulated history."""

import sqlite3
from contextlib import closing

import pytest
from test_moving import everything, fill
from test_rollout_api import observation
from test_store import v1_database

from hindsight import service
from hindsight.cli import main
from hindsight.store import Store

pytestmark = pytest.mark.sqlite


@pytest.mark.parametrize("kind", ["empty", "unrelated", "partial", "view", "damaged"])
def test_audit_never_initializes_an_invalid_backup(tmp_path, kind, capsys):
    path = tmp_path / "backup #1.db"
    if kind in ("partial", "view"):
        with closing(sqlite3.connect(path)) as db:
            if kind == "partial":
                db.execute(
                    "CREATE TABLE evaluations(id, seq, logs_fingerprint, "
                    "candidate_sha256, rules_id)"
                )
            else:
                db.execute(
                    "CREATE VIEW evaluations AS SELECT 1 seq, 2 id, 3 created_at, 4 origin, "
                    "5 name, 6 logs_sha256, 7 logs_fingerprint, 8 candidate_sha256, "
                    "9 policy_toml, 10 rules_id, 11 status, 12 verdict, 13 error, 14 report"
                )
    elif kind == "unrelated":
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE invoices(id INTEGER)")
    else:
        path.write_bytes(b"" if kind == "empty" else b"interrupted copy")
    before = path.read_bytes()
    assert main(["audit", "verify", "--db", str(path)]) == 3
    message = capsys.readouterr().err
    assert "No database at" in message or "Cannot read" in message
    assert path.read_bytes() == before
    target = tmp_path / "copy.db"
    assert main(["copy", str(path), str(target)]) == 3
    assert not target.exists()
    assert path.read_bytes() == before


def test_explicit_initialization_still_accepts_an_empty_file(tmp_path):
    path = tmp_path / "fresh.db"
    path.touch()
    assert main(["keys", "create", "--name", "setup", "--role", "admin", "--db", str(path)]) == 0
    assert main(["audit", "verify", "--db", str(path)]) == 0


def test_audit_still_migrates_a_legacy_backup(tmp_path):
    path = tmp_path / "old #1.db"
    v1_database(path)
    assert main(["audit", "verify", "--db", str(path)]) == 0
    assert len(Store(path).recent()) == 2


def test_online_backup_recovers_only_committed_data_and_keeps_retry_keys(tmp_path):
    path, backup = tmp_path / "live.db", tmp_path / "backup.db"
    store = Store(path)
    rollout = fill(store)
    saved, audit = everything(store), store.verify_events()
    with (
        closing(sqlite3.connect(path)) as writer,
        closing(sqlite3.connect(path)) as source,
        closing(sqlite3.connect(backup)) as target,
    ):
        writer.execute("UPDATE projects SET name='unfinished' WHERE slug='web'")
        source.backup(target)
        writer.rollback()
    service.abort(store, rollout, "later stop", "ana")
    restored = Store(backup)
    assert everything(restored) == saved
    assert restored.verify_events() == audit
    # The live stop is newer than this snapshot. A retry must still be idempotent.
    view = service.observe(restored, rollout, **observation("k1"), actor="ana")
    assert view["state"] == "running"
    assert restored.verify_events() == audit
    service.abort(restored, rollout, "reconcile before routing", "ana")
    reopened = Store(backup)
    assert service.rollout_view(reopened, rollout)["state"] == "aborted"
    assert reopened.verify_events()["ok"]
