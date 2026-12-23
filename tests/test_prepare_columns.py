import pyarrow as pa
import pytest

from hindsight.errors import ContractError
from hindsight.prepare.columns import Kind, Kinds, table_of


def learn(*columns, text=()):
    kinds = Kinds(text)
    for values in columns:
        kinds.add(pa.table({"x": values}))
    return kinds


@pytest.mark.parametrize(
    ("values", "kind"),
    [
        (["1", "-20", None], Kind.WHOLE),
        (["1", "0.5", ".5", "1e-3"], Kind.NUMBER),
        (["1", "two"], Kind.TEXT),
        (["007", "008"], Kind.TEXT),  # leading zeros belong to a name
        (["1", ""], Kind.TEXT),
        (["1", "."], Kind.TEXT),
        (["1", "NaN"], Kind.TEXT),
        (["9" * 25, "1"], Kind.NUMBER),
        ([None, None], Kind.EMPTY),
        ([True, False], Kind.WHOLE),
        ([1.5, None], Kind.NUMBER),
    ],
)
def test_the_kind_follows_from_the_values(values, kind):
    assert learn(values).found["x"] is kind


def test_a_word_after_many_numbers_still_counts():
    kinds = learn(["1", "2"], ["3", "none"])
    assert kinds.found["x"] is Kind.TEXT
    assert kinds.convert(pa.table({"x": ["1", "2"]}))["x"].to_pylist() == ["1", "2"]


def test_whole_and_decimal_numbers_meet_as_numbers():
    kinds = learn([1, 2], [0.5])
    assert kinds.convert(pa.table({"x": [1, 2]}))["x"].to_pylist() == [1.0, 2.0]


def test_large_ids_are_never_rounded():
    big = 2**53 + 1
    kinds = learn([big], [0.5])
    assert kinds.found["x"] is Kind.TEXT
    assert kinds.convert(pa.table({"x": [big]}))["x"].to_pylist() == [str(big)]


def test_a_column_can_be_kept_as_text():
    assert learn(["1", "2"], text=["x"]).found["x"] is Kind.TEXT


def test_yes_and_no_become_one_and_zero():
    kinds = learn([True, False])
    assert kinds.convert(pa.table({"x": [True, None]}))["x"].to_pylist() == [1, None]


def test_a_column_missing_from_one_part_is_empty_there():
    kinds = Kinds()
    kinds.add(pa.table({"a": [1]}))
    kinds.add(pa.table({"b": ["x"]}))
    made = kinds.convert(pa.table({"b": ["y"]}))
    assert made.to_pylist() == [{"a": None, "b": "y"}]


def test_dates_become_text_and_lists_are_refused():
    import datetime

    kinds = learn([datetime.date(2026, 1, 2)])
    assert (
        kinds.convert(pa.table({"x": [datetime.date(2026, 1, 2)]}))["x"][0].as_py() == "2026-01-02"
    )
    with pytest.raises(ContractError, match="Column 'x' holds list"):
        learn([[1, 2]])


def test_rows_with_different_fields_make_one_table():
    made = table_of([{"a": 1, "b": "x"}, {"a": 0.5, "c": True}, {"b": [1, 2]}])
    assert made.to_pylist() == [
        {"a": 1.0, "b": "x", "c": None},
        {"a": 0.5, "b": None, "c": 1},
        {"a": None, "b": "[1, 2]", "c": None},
    ]


def test_numbers_too_large_for_a_number_stay_exact():
    assert table_of([{"id": 2**70}])["id"].to_pylist() == [str(2**70)]
    assert table_of([{"id": 2**60}, {"id": 0.5}])["id"].to_pylist() == [str(2**60), "0.5"]
