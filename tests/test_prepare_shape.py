import pyarrow as pa
import pytest

from hindsight.errors import ContractError
from hindsight.prepare.shape import Recipe, Shaper


def shaped(recipe, *parts):
    shaper = Shaper(recipe)
    tables = [pa.table(p) for p in parts]
    for t in tables:
        shaper.learn(t)
    shaper.check()
    return [r for t in tables for r in shaper.apply(t).to_pylist()]


def test_columns_get_new_names():
    assert shaped(Recipe(rename={"req": "decision_id"}), {"req": ["a"]}) == [{"decision_id": "a"}]
    with pytest.raises(ContractError, match="no column 'rq'"):
        shaped(Recipe(rename={"rq": "decision_id"}), {"req": ["a"]})
    with pytest.raises(ContractError, match="Two columns would both be called 'b'"):
        shaped(Recipe(rename={"a": "b"}), {"a": [1], "b": [2]})


def test_nested_probabilities_become_columns():
    made = shaped(Recipe(probabilities="p"), {"id": [1, 2], "p.a": [0.4, 1.0], "p.b": [0.6, None]})
    assert made == [{"id": 1, "p_a": 0.4, "p_b": 0.6}, {"id": 2, "p_a": 1.0, "p_b": 0.0}]
    with pytest.raises(ContractError, match="no probabilities inside 'q'"):
        shaped(Recipe(probabilities="q"), {"id": [1]})


def test_yes_and_no():
    made = shaped(Recipe(yes_no=["x"]), {"x": ["Yes", "false", None, " N "]})
    assert [r["x"] for r in made] == [1, 0, None, 0]
    assert shaped(Recipe(yes_no=["x"]), {"x": [True]}) == [{"x": 1}]
    with pytest.raises(ContractError, match="contains 'maybe'"):
        shaped(Recipe(yes_no=["x"]), {"x": ["yes", "maybe"]})


def test_text_becomes_numbers_with_the_same_columns_in_every_part():
    made = shaped(Recipe(one_hot=["d"]), {"d": ["tv", None]}, {"d": ["pc"]})
    assert made == [
        {"d": "tv", "d=pc": 0, "d=tv": 1},
        {"d": None, "d=pc": 0, "d=tv": 0},
        {"d": "pc", "d=pc": 1, "d=tv": 0},
    ]


def test_an_identifier_is_not_turned_into_thousands_of_columns():
    with pytest.raises(ContractError, match="over 50 different values"):
        shaped(Recipe(one_hot=["user"]), {"user": [str(i) for i in range(51)]})


def test_only_some_columns():
    recipe = Recipe(only=["id"], probabilities="live")
    assert shaped(recipe, {"id": [1], "x": [2], "live.a": [1.0]}) == [{"id": 1, "p_a": 1.0}]
    with pytest.raises(ContractError, match="no column 'idd'"):
        shaped(Recipe(only=["idd"]), {"id": [1]})
