import pyarrow.parquet as pq
import pytest

from hindsight.errors import ContractError
from hindsight.prepare.align import align


def test_a_candidate_file_gets_the_order_of_the_log(tmp_path):
    logs, cand, out = tmp_path / "l.csv", tmp_path / "c.csv", tmp_path / "o.parquet"
    logs.write_text("decision_id\n007\nb\nc\n")
    cand.write_text("decision_id,p_x\nc,3\nx,9\nb,2\n007,1\n")
    made = align(logs, cand, out)
    assert (made.rows, made.moved, made.extra) == (3, 3, 1)
    assert pq.read_table(out).to_pylist() == [
        {"decision_id": "007", "p_x": 1},
        {"decision_id": "b", "p_x": 2},
        {"decision_id": "c", "p_x": 3},
    ]


@pytest.mark.parametrize(
    ("candidate", "why"),
    [
        ("decision_id,p_x\na,1\n", r"lacks 1 of the log's 2 decisions, for example 'b'"),
        ("decision_id,p_x\na,1\na,1\nb,1\n", "an id twice"),
        ("decision_id,p_x\n,1\nb,1\n", "missing values"),
        ("id,p_x\na,1\n", "no column 'decision_id'"),
    ],
)
def test_a_gap_is_never_filled(tmp_path, candidate, why):
    logs, cand = tmp_path / "l.csv", tmp_path / "c.csv"
    logs.write_text("decision_id\na\nb\n")
    cand.write_text(candidate)
    with pytest.raises(ContractError, match=why):
        align(logs, cand, tmp_path / "o.csv")
    assert not (tmp_path / "o.csv").exists()
