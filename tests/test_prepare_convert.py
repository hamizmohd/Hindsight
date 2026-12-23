import json

import pyarrow.parquet as pq
import pytest

from hindsight.config import Columns, Metric, ReleasePolicy, Segments
from hindsight.data import FileSource
from hindsight.errors import ContractError
from hindsight.prepare import convert as module
from hindsight.prepare.convert import convert
from hindsight.prepare.read import Reading
from hindsight.prepare.shape import Recipe


def save(path, *rows):
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


def test_json_lines_become_a_file_the_gate_reads(tmp_path):
    logs = save(
        tmp_path / "raw.jsonl",
        {"req": 1, "arm": "a", "p": 0.5, "bought": True, "device": "tv", "user": "u1"},
        {"req": 2, "arm": "b", "p": 1, "bought": False, "device": "pc", "user": "u2"},
    )
    scores = save(
        tmp_path / "scores.jsonl",
        {"decision_id": 1, "probs": {"a": 0.25, "b": 0.75}},
        {"decision_id": 2, "probs": {"a": 1}},
    )
    names = {"req": "decision_id", "arm": "action", "p": "propensity"}
    made = convert([logs], tmp_path / "logs.parquet", Recipe(rename=names, one_hot=["device"]))
    convert([scores], tmp_path / "candidate.csv", Recipe(probabilities="probs"))
    assert (made.rows, made.columns["bought"], made.columns["device"]) == (2, "whole", "text")
    policy = ReleasePolicy(
        name="x",
        columns=Columns(features=("device=pc", "device=tv"), cluster="user"),
        metrics=(Metric(name="bought", role="primary", min_improvement=0),),
        segments=Segments(columns=("device",)),
    )
    (batch,) = FileSource(tmp_path / "logs.parquet", tmp_path / "candidate.csv", policy).batches()
    assert batch.features.tolist() == [[0, 1], [1, 0]]
    assert batch.outcomes.tolist() == [[1], [0]]
    assert batch.candidate.tolist() == [[0.25, 0.75], [1, 0]]


def test_a_later_word_changes_the_whole_column(tmp_path, monkeypatch):
    monkeypatch.setattr("hindsight.prepare.read.PART", 2)
    raw = save(tmp_path / "raw.jsonl", *({"x": v} for v in (1, 2, 3, "none")))
    made = convert([raw], tmp_path / "out.parquet")
    assert made.columns == {"x": "text"}
    assert pq.read_table(tmp_path / "out.parquet")["x"].to_pylist() == ["1", "2", "3", "none"]


def test_a_value_is_spelt_the_same_in_every_part(tmp_path, monkeypatch):
    monkeypatch.setattr("hindsight.prepare.read.PART", 1)
    raw = save(tmp_path / "raw.jsonl", {"x": 1}, {"x": 0.5}, {"x": 1.0})
    made = convert([raw], tmp_path / "out.parquet", Recipe(one_hot=["x"]))
    assert set(made.columns) == {"x", "x=0.5", "x=1"}


def test_text_probabilities_from_a_spreadsheet(tmp_path):
    (tmp_path / "c.csv").write_text("id;p.a;p.b\n1;1;\n2;0.5;0.5\n")
    convert([tmp_path / "c.csv"], tmp_path / "out.csv", Recipe(probabilities="p"))
    text = (tmp_path / "out.csv").read_text().replace('"', "")
    assert text == "id,p_a,p_b\n1,1,0\n2,0.5,0.5\n"


def test_several_files_in_time_order(tmp_path):
    save(tmp_path / "w1.jsonl", {"t": "2026-01-03", "n": 1}, {"t": "2026-01-01", "n": 2})
    save(tmp_path / "w2.jsonl", {"t": "2026-01-02", "n": 3}, {"t": "2026-01-01", "n": 4})
    out = tmp_path / "out" / "all.parquet"
    made = convert([tmp_path], out, sort="t")
    assert (made.files, made.rows) == (2, 4)
    assert pq.read_table(out)["n"].to_pylist() == [2, 4, 3, 1]
    with pytest.raises(ContractError, match="no column 'when' to sort by"):
        convert([tmp_path], out, sort="when", force=True)


def test_lines_left_out_are_counted_once(tmp_path):
    raw = tmp_path / "raw.jsonl"
    raw.write_text('{"x": "a"}\n{"x"\n')
    how = Reading(skip_bad=True)
    made = convert([raw], tmp_path / "out.csv", Recipe(one_hot=["x"]), how=how)
    assert made.skipped == {"this line is not complete JSON": 1}


def test_nothing_is_overwritten_by_surprise(tmp_path):
    raw = save(tmp_path / "raw.jsonl", {"x": 1})
    out = tmp_path / "out.csv"
    convert([raw], out)
    with pytest.raises(ContractError, match="already exists"):
        convert([raw], out)
    with pytest.raises(ContractError, match="also an input"):
        convert([out], out, force=True)
    with pytest.raises(ContractError, match=r"must end in \.parquet or \.csv"):
        convert([raw], tmp_path / "out.xlsx")
    with pytest.raises(ContractError, match="no column 'y'"):
        convert([raw], tmp_path / "b.csv", text=["y"])
    (tmp_path / "none.jsonl").write_text("")
    with pytest.raises(ContractError, match="no rows"):
        convert([tmp_path / "none.jsonl"], tmp_path / "b.csv")


def test_a_failure_leaves_the_old_file_and_no_half_file(tmp_path, monkeypatch):
    raw = save(tmp_path / "raw.jsonl", {"x": 1})
    out = tmp_path / "out.csv"
    out.write_text("old")

    def broken(*args):
        raise OSError("disk full")

    monkeypatch.setattr(module.pacsv, "CSVWriter", broken)
    with pytest.raises(OSError, match="disk full"):
        convert([raw], out, force=True)
    assert out.read_text() == "old"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.csv", "raw.jsonl"]


def test_only_keeps_the_columns_that_one_hot_makes(tmp_path):
    (tmp_path / "a.csv").write_text("id,device,x\n1,web,5\n2,app,6\n", encoding="utf-8")
    out = tmp_path / "out.csv"
    made = convert([tmp_path / "a.csv"], out, Recipe(only=["id"], one_hot=["device"]))
    assert list(made.columns) == ["id", "device=app", "device=web"]
