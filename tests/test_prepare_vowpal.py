import json

import pytest

from hindsight.errors import ContractError
from hindsight.prepare.read import Reading
from hindsight.prepare.vowpal import is_vowpal, read_vowpal


def line(i=1, cost=-1.0, **changes):
    made = {
        "_label_cost": cost,
        "_label_probability": 0.8,
        "_label_Action": 2,
        "_labelIndex": 1,
        "Timestamp": "2026-01-02T03:04:05Z",
        "EventId": f"e{i}",
        "a": [2, 1],
        "p": [0.8, 0.2],
        "c": {
            "User": {"age": 30, "device": "tv", "_secret": 1},
            "_multi": [{"_tag": "news"}, {"i": {"id": "sport"}, "x": 1}],
        },
    }
    return {**made, **changes}


def load(tmp_path, *lines, how=None):
    path = tmp_path / "log.json"
    path.write_text("\n".join(json.dumps(v) for v in lines))
    how = how or Reading()
    assert is_vowpal(path, how)
    return [r for t in read_vowpal(path, how) for r in t.to_pylist()]


def test_a_decision_becomes_one_row(tmp_path):
    assert load(tmp_path, line()) == [
        {
            "decision_id": "e1",
            "time": "2026-01-02T03:04:05Z",
            "action": "sport",
            "propensity": 0.8,
            "reward": 1.0,  # a cost is a negative reward
            "User.age": 30,
            "User.device": "tv",
            "live.sport": 0.8,
            "live.news": 0.2,
        }
    ]


def test_actions_without_a_name_are_counted_from_one(tmp_path):
    made = load(tmp_path, line(c={"_multi": [{}, {"x": 1}]}))
    assert made[0]["action"] == "2"


def test_the_context_does_not_replace_the_label(tmp_path):
    same = {"reward": 9, "action": "x", "propensity": 0.01, "decision_id": "x", "time": "x"}
    assert load(tmp_path, line(c={**line()["c"], **same})) == load(tmp_path, line())


def test_what_is_left_out_is_counted(tmp_path):
    how = Reading()
    late = {"EventId": "e1", "RewardValue": 1}
    assert len(load(tmp_path, line(1), late, line(2, DeferredAction=True), how=how)) == 1
    assert how.skipped == {
        "a reward without its decision": 1,
        "a decision that was never shown": 1,
    }


def test_a_changing_sample_is_refused(tmp_path):
    assert len(load(tmp_path, line(1, pdrop=0.5), line(2, pdrop=0.5))) == 2
    with pytest.raises(ContractError, match=r"line 2: the share .* changed from 0 to 0\.5"):
        load(tmp_path, line(1), line(2, pdrop=0.5))


@pytest.mark.parametrize(
    ("changes", "why"),
    [
        ({"c": {"_multi": [{"id": 1}, {"id": 1}]}}, "same name"),
        ({"p": [1.0]}, "do not match"),
        ({"_label_Action": 9}, "not offered"),
        ({"_label_Action": 0}, "not offered"),  # Python would take the last one
        ({"c": {}}, "missing '_multi'"),
    ],
)
def test_a_broken_decision_names_its_line(tmp_path, changes, why):
    with pytest.raises(ContractError, match=rf"log\.json, line 2: .*{why}"):
        load(tmp_path, line(), line(2, **changes))


def test_other_json_is_not_taken_for_it(tmp_path):
    (tmp_path / "log.json").write_text('{"id": 1}')
    assert not is_vowpal(tmp_path / "log.json", Reading())
