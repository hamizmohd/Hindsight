"""Logs in any format, prepared by the server for the form."""

import gzip
import json
import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from hindsight.api import create_app
from hindsight.auth import create_key
from hindsight.store import Store

ROWS = [
    {"req": f"r{i}", "arm": "ab"[i % 2], "won": "yes" if i % 3 else "no", "user": {"age": 20 + i},
     "probs": {"a": 0.25, "b": 0.75}, "t": 9 - i}
    for i in range(6)
]  # fmt: skip
LINES = "\n".join(map(json.dumps, ROWS)).encode()


@pytest.fixture
def client(tmp_path):
    app = create_app(tmp_path / "a.db", max_upload=200_000)
    with TestClient(app, base_url="http://localhost") as client:
        client.left = lambda: list((tmp_path / "a.db-uploads").glob("*/*"))
        yield client


def send(client, where, *files, **how):
    sent = [("files", (name, content)) for name, content in files]
    return client.post(f"/api/import{where}", files=sent, data={"how": json.dumps(how)})


def test_inspect_then_import(client):
    log = ("events.jsonl", LINES)
    seen = send(client, "/inspect", log).json()
    columns = {c["name"]: c for c in seen["columns"]}
    assert (seen["rows"], seen["damaged"], seen["probabilities"]) == (6, 0, ["probs"])
    assert columns["won"] == {
        "name": "won", "kind": "text", "examples": ["no", "yes"], "missing": 0, "values": 2,
        "chance": False, "yes_no": True,
    }  # fmt: skip
    assert columns["user.age"]["kind"] == "whole" and not columns["arm"]["yes_no"]
    made = send(
        client, "", log, rename={"req": "decision_id"}, probabilities="probs", yes_no=["won"],
        drop=["arm", "user.age"], sort="t",
    )  # fmt: skip
    assert made.status_code == 200, made.text
    head, first, *_ = made.text.replace('"', "").splitlines()
    assert head == "decision_id,won,p_a,p_b,t"
    assert first == "r5,1,0.25,0.75,4"
    assert client.left() == []


def test_a_missing_field_is_counted_in_every_part(client):
    rows = [b'{"a": 1}', b'{"a": 2, "late": 5}', b'{"a": 3}']
    seen = send(client, "/inspect", *[(f"{i}.jsonl", r) for i, r in enumerate(rows)]).json()
    assert {c["name"]: c["missing"] for c in seen["columns"]} == {"a": 0, "late": 2}


def test_unreadable_lines_need_a_decision(client):
    log = ("e.jsonl", LINES + b'\n{"req": "cut o')
    seen = send(client, "/inspect", log).json()
    assert (seen["rows"], seen["damaged"]) == (6, 1)
    refused = send(client, "", log)
    assert refused.status_code == 422 and "e.jsonl, line 7" in refused.json()["detail"]
    assert send(client, "", log, skip_bad=True).status_code == 200
    assert client.left() == []


def test_other_formats_and_several_files(client):
    semi = b"id;x\n1;0.5\n"
    assert send(client, "", ("a.csv", semi)).text.replace('"', "").splitlines() == ["id,x", "1,0.5"]
    packed = ("b.CSV.GZ", gzip.compress(b"id,x\n2,0.7\n"))
    both = send(client, "", packed, ("a.csv", semi)).text
    assert both.replace('"', "").splitlines() == ["id,x", "1,0.5", "2,0.7"]
    old = ("c.csv", "id,city\n1,Köln\n".encode("cp1252"))
    refused = send(client, "/inspect", old)
    assert refused.status_code == 422 and "c.csv is not UTF-8" in refused.json()["detail"]
    assert "Köln" in send(client, "", old, encoding="windows-1252").text


def test_sqlite_asks_for_a_table_and_never_runs_a_view(client, tmp_path):
    path = tmp_path / "x.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE one (id INTEGER, x REAL)")
        db.execute("CREATE TABLE two (id INTEGER)")
        db.execute("INSERT INTO one VALUES (1, 0.5)")
        endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i FROM n) SELECT i FROM n"
        db.execute(f"CREATE VIEW trap AS {endless}")
        db.commit()
    log = ("x.db", path.read_bytes())
    assert send(client, "/inspect", log).json() == {"tables": ["one", "two"]}
    assert send(client, "/inspect", log, table="one").json()["rows"] == 1
    assert send(client, "", log, table="trap").status_code == 422


def test_a_small_file_cannot_unpack_into_a_huge_one(client):
    bomb = gzip.compress(b"id,x\n" + b"1,2\n" * 5_000_000)
    assert len(bomb) < 100_000
    for where in ("/inspect", ""):
        refused = send(client, where, ("b.csv.gz", bomb))
        assert refused.status_code == 422 and "too large" in refused.json()["detail"]
    assert client.left() == []


@pytest.mark.parametrize("name", ["x.exe", "x", "../../x.py", "x.csv.exe", ""])
def test_other_files_are_refused(client, name):
    assert send(client, "/inspect", (name, b"a\n1\n")).status_code == 422
    assert client.left() == []


def test_unclear_settings_are_refused(client):
    log = ("a.csv", b"id\n1\n")
    for how in ({"sorted": "id"}, {"encoding": "rot13"}, {"drop": ["nope"]}):
        assert send(client, "", log, **how).status_code == 422
    files = [("files", log)]
    assert client.post("/api/import", files=files, data={"how": "x"}).status_code == 422
    assert client.post("/api/import", files=files, data={"hwo": "{}"}).status_code == 422
    assert client.post("/api/import", data={"how": "{}"}).status_code == 422


def test_align(client):
    files = {
        "logs": ("log.csv", b"id,x\na,1\nb,2\n"),
        "candidate": ("new.csv", b"id,p_x\nc,0\nb,0.2\na,0.1\n"),
    }
    made = client.post("/api/import/align", files=files, data={"column": "id"})
    assert made.text.replace('"', "").splitlines()[1:] == ["a,0.1", "b,0.2"]
    assert made.headers["x-left-out"] == "1"
    files["candidate"] = ("new.csv", b"id,p_x\na,0.1\n")
    refused = client.post("/api/import/align", files=files, data={"column": "id"})
    assert refused.status_code == 422 and "new.csv lacks 1 of" in refused.json()["detail"]
    assert client.left() == []


def test_only_submitters_may_upload(tmp_path):
    db = tmp_path / "a.db"
    secret = create_key(Store(db), "vi", "viewer", "cli")["secret"]
    with TestClient(create_app(db, token="t" * 32), base_url="http://localhost") as client:
        client.headers["Authorization"] = f"Bearer {secret}"
        for where in ("", "/inspect"):
            assert send(client, where, ("a.csv", b"id\n1\n")).status_code == 403
