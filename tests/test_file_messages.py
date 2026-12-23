"""A refused file must say what is wrong in words that lead to the repair."""

import pytest

from hindsight.config import load_policy
from hindsight.data import FileSource
from hindsight.demo import write_demo
from hindsight.errors import ContractError


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("files")
    log, candidate, policy = write_demo("better", folder, 2000)
    return log.read_text(), candidate.read_text(), load_policy(policy)


def last_column(text, value):
    head, first, *rest = text.split("\n")
    return "\n".join([head, first.rsplit(",", 1)[0] + f",{value}", *rest])


CASES = {
    "semicolons": (lambda log: log.replace(",", ";"), None, "semicolons"),
    "misspelt": (
        lambda log: log.replace("propensity", "propensty", 1),
        None,
        "'propensty' for 'prop",
    ),
    "columns shown": (lambda log: log.replace('"action"', '"zz"', 1), None, "Found: decision_id"),
    "words": (
        lambda log: last_column(log, "false"),
        None,
        "must hold numbers, but contains 'false'",
    ),
    "no prefix": (None, lambda c: c.replace('"p_', '"'), "such as p_a and p_b"),
    "no id": (None, lambda c: c.replace("decision_id", "id", 1), "Candidate file is missing"),
    "other id": (None, lambda c: c.replace("d0000000", "zz", 1), "the candidate file 'zz'"),
}


@pytest.mark.parametrize("case", CASES)
def test_message_names_the_cause(files, tmp_path, case):
    change_log, change_candidate, says = CASES[case]
    log, candidate, policy = files
    a, b = tmp_path / "logs.csv", tmp_path / "candidate.csv"
    a.write_text(change_log(log) if change_log else log)
    b.write_text(change_candidate(candidate) if change_candidate else candidate)
    with pytest.raises(ContractError) as refused:
        for _ in FileSource(a, b, policy).batches():
            pass
    assert says in str(refused.value)
