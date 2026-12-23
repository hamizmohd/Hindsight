import gzip
import json
import sqlite3
from contextlib import closing

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hindsight.errors import ContractError
from hindsight.prepare.read import Reading, files_of, format_of, read


def rows(path, how=None):
    return [r for t in read(path, how or Reading()) for r in t.to_pylist()]


@pytest.mark.parametrize("separator", [",", ";", "\t", "|"])
def test_the_separator_is_recognised(tmp_path, separator):
    path = tmp_path / "log.csv"
    path.write_text(separator.join(["id", '"a, b; c"', "x"]) + "\n" + separator.join("123") + "\n")
    assert rows(path) == [{"id": "1", "a, b; c": "2", "x": "3"}]


def test_text_that_looks_like_nothing_is_kept(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text("country,n\nNA,1\n,null\n")
    assert rows(path) == [{"country": "NA", "n": "1"}, {"country": None, "n": "null"}]


def test_other_encodings(tmp_path):
    path = tmp_path / "log.csv"
    path.write_bytes("name\nMünchen\n".encode("latin-1"))
    assert rows(path, Reading(encoding="latin-1")) == [{"name": "München"}]
    with pytest.raises(ContractError, match=r"log\.csv"):
        rows(path)
    with pytest.raises(ContractError, match="unknown encoding klingon"):
        rows(path, Reading(encoding="klingon"))


def test_a_marked_file_from_a_spreadsheet(tmp_path):
    path = tmp_path / "log.csv"
    path.write_bytes("\ufeffid;x\r\n1;2\r\n".encode())
    assert rows(path) == [{"id": "1", "x": "2"}]


@pytest.mark.parametrize("name", ["log.csv.gz", "log.jsonl.gz"])
def test_compressed_files(tmp_path, name):
    path = tmp_path / name
    text = "id\n1\n" if "csv" in name else '{"id": "1"}\n'
    path.write_bytes(gzip.compress(text.encode()))
    assert rows(path) == [{"id": "1"}]


def test_json_lines_are_flattened(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_text('{"id": 1, "user": {"age": 30, "geo": {"country": "IN"}}}\n\n{"id": 2}\n')
    assert rows(path) == [
        {"id": 1, "user.age": 30, "user.geo.country": "IN"},
        {"id": 2, "user.age": None, "user.geo.country": None},
    ]


def test_a_broken_line_is_named_or_counted(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_text('{"id": 1}\n[1]\n{"id": 3}\n{"id": 4')
    with pytest.raises(ContractError, match=r"log\.jsonl, line 2: each line must be"):
        rows(path)
    how = Reading(skip_bad=True)
    assert [r["id"] for r in rows(path, how)] == [1, 3]
    assert sum(how.skipped.values()) == 2


def test_long_lines_across_blocks(tmp_path):
    path = tmp_path / "log.jsonl"
    values = [{"id": i, "text": "ü" * 300_000} for i in range(5)]
    path.write_text("\n".join(json.dumps(v, ensure_ascii=False) for v in values), encoding="utf-8")
    assert rows(path) == values


def test_sqlite(tmp_path):
    path = tmp_path / "log.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE TABLE "my ""log" (id INTEGER, x REAL, who TEXT)')
        db.execute('INSERT INTO "my ""log" VALUES (1, 0.5, NULL), (2, 1, \'a\')')
    assert rows(path) == [{"id": 1, "x": 0.5, "who": None}, {"id": 2, "x": 1.0, "who": "a"}]
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE other (blob BLOB)")
        db.execute("INSERT INTO other VALUES (x'00')")
    with pytest.raises(ContractError, match='--table: my "log, other'):
        rows(path)
    assert len(rows(path, Reading(table='my "log'))) == 2
    with pytest.raises(ContractError, match="holds binary data"):
        rows(path, Reading(table="other"))


def test_a_folder_is_read_in_name_order(tmp_path):
    for name in ("b.jsonl", "a.csv", "notes.md", ".hidden.csv"):
        (tmp_path / name).write_text("x\n")
    pq.write_table(pa.table({"x": [1]}), tmp_path / "c.parquet")
    assert [p.name for p in files_of([tmp_path])] == ["a.csv", "b.jsonl", "c.parquet"]


def test_what_cannot_be_read_is_said(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ContractError, match="no file that can be read"):
        files_of([tmp_path / "empty"])
    with pytest.raises(ContractError, match="does not exist"):
        files_of([tmp_path / "gone.csv"])
    for name in ("log.xlsx", "log"):
        with pytest.raises(ContractError, match="with the usual file ending"):
            format_of(tmp_path / name)
    with pytest.raises(ContractError, match="unpack this file first"):
        format_of(tmp_path / "log.parquet.gz")
    (tmp_path / "log.csv").write_text("")
    with pytest.raises(ContractError, match="is empty"):
        rows(tmp_path / "log.csv")
    (tmp_path / "log.parquet").write_text("not parquet")
    with pytest.raises(ContractError, match=r"Cannot read log\.parquet"):
        rows(tmp_path / "log.parquet")
