"""Costs or revenue can be larger, or vary more, under an action that the log rarely shows. Such a
verdict is wrong too often, see "Known limits" in docs/DESIGN.md, so everybody who reads it is told.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pytest
from test_kits import needs_node, node

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from stress import CASES, Lists, Outcome, Single, money, yes

from hindsight.cli import main
from hindsight.data import ArraySource
from hindsight.gate import evaluate

STATIC = Path(__file__).parents[1] / "src/hindsight/static"
KNOWN = [name for name in CASES if name.startswith("unseen")]
COMMON = Single(20_000, 0.5, money(0.2, 1.0), money(0.2, 1.0))  # about 2,000 amounts


def judged(case, seed=1, change=lambda batch: batch):
    batch, policy = case.data(seed)
    batch = change(batch)
    return batch, evaluate(ArraySource(batch), policy).to_dict()


@pytest.mark.parametrize("name", KNOWN)
def test_every_known_bad_case_is_warned_about(name):
    assert len(KNOWN) == 8
    batch, report = judged(CASES[name])
    [warning] = report["warnings"]
    rare = batch.candidate.shape[1] - 1
    preferred = (batch.action == rare) & (batch.candidate[:, rare] > batch.propensity)
    seen = int((batch.outcomes[preferred, 0] != 0).sum())
    assert warning["metric"] == "m0"
    assert list(warning["actions"]) == [{"name": str(rare), "amounts": seen}]
    for words in ("m0", f"'{rare}'", f"{seen:,}", "more often", "stricter limit"):
        assert words in warning["finding"]


def test_enough_amounts_need_no_warning():
    assert judged(COMMON)[1]["warnings"] == []


def test_yes_no_results_need_no_warning():
    for case in ("yes/no, rare", "part moves, 10%", "shop, rare failure, everyone"):
        assert judged(CASES[case])[1]["warnings"] == []


def three_actions(share):
    """A `share` of the customers goes to the rare third action, and the others to the second."""

    def change(batch):
        rng = np.random.default_rng(5)
        n, logged = len(batch.action), np.array([0.45, 0.45, 0.1])
        action = rng.choice(3, n, p=logged)
        candidate = np.eye(3)[np.where(rng.random(n) < share, 2, 1)]
        return replace(batch, action=action, propensity=logged[action], candidate=candidate)

    return change


def test_an_action_that_hardly_matters_is_not_worth_a_warning():
    assert judged(COMMON, change=three_actions(0.02))[1]["warnings"] == []
    [warning] = judged(COMMON, change=three_actions(0.3))[1]["warnings"]
    assert [a["name"] for a in warning["actions"]] == ["2"]


def test_many_rare_actions_that_matter_together_are_named_together():
    """Each gets a small part of the change, so that none would count alone."""

    def change(batch):
        rng = np.random.default_rng(5)
        n = len(batch.action)
        logged = np.r_[0.6, np.full(20, 0.02)]
        action = rng.choice(21, n, p=logged)
        candidate = np.eye(21)[rng.integers(1, 21, n)]
        return replace(batch, action=action, propensity=logged[action], candidate=candidate)

    [warning] = judged(COMMON, change=change)[1]["warnings"]
    assert len(warning["actions"]) == 20
    assert "and 17 more" in warning["finding"]


def test_the_usual_result_is_no_amount():
    """Every decision costs 5 for shipping. Only what differs from that says how amounts vary."""

    def change(batch):
        return replace(batch, outcomes=np.where(batch.outcomes == 0, 5.0, batch.outcomes + 5))

    case = CASES["unseen, wider costs, 60 seen"]
    [plain], [shipped] = (judged(case, change=c)[1]["warnings"] for c in (lambda b: b, change))
    assert shipped["actions"] == plain["actions"]
    assert "other than the usual 5" in shipped["finding"]
    assert "usual" not in plain["finding"]


def test_lists_and_numbers_do_not_claim_to_be_checked():
    report, _ = Lists(5_000, 0.1, money(0.05, 1.0), money(0.06, 1.0)).report(1)
    assert report["warnings"] is None  # and not [], which would mean that nothing was found
    page = (STATIC / "view-report.js").read_text(encoding="utf-8")
    assert "rarely logged amounts" in page


POLICY = """
name = "email costs"
[columns]
cluster = "user_id"
[statistics]
candidate_budget = 1
[[metrics]]
name = "cost"
role = "primary"
direction = "decrease"
min_improvement = -0.5
"""


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """Costs of an action that the log shows in a tenth of the decisions."""
    folder = tmp_path_factory.mktemp("costs")

    def write(name, today: Outcome, then: Outcome):
        batch, _ = Single(12_000, 0.1, today, then).data(3)
        ids = [f"d{i}" for i in range(len(batch.action))]
        actions = np.array(["letter", "email"])[batch.action]
        log = {"decision_id": ids, "user_id": ids, "action": actions}
        log |= {"propensity": batch.propensity, "cost": batch.outcomes[:, 0]}
        pacsv.write_csv(pa.table(log), folder / f"{name}.csv")
        new = {"decision_id": ids, "p_letter": np.zeros(len(ids)), "p_email": np.ones(len(ids))}
        pacsv.write_csv(pa.table(new), folder / "new.csv")
        return int((batch.outcomes[batch.action == 1, 0] != 0).sum())

    (folder / "policy.toml").write_text(POLICY, encoding="utf-8")
    seen = write("money", money(0.1, 1.0), money(0.1, 1.0))
    write("yes", yes(0.1), yes(0.1))
    return folder, seen


def test_the_command_line_and_the_reports_show_it(files, tmp_path, capsys):
    folder, seen = files
    given = ["--candidate", str(folder / "new.csv"), "--policy", str(folder / "policy.toml")]
    given += ["--db", str(tmp_path / "a.db"), "--report"]
    for log, warned in (("money", True), ("yes", False)):
        for name in ("report.md", "report.html", "report.json"):
            path = tmp_path / name
            assert main(["evaluate", "--logs", str(folder / f"{log}.csv"), *given, str(path)]) == 0
            told = f"only {seen} amounts"
            assert (told in capsys.readouterr().out) is warned
            text = path.read_text(encoding="utf-8").replace("\\", "")
            assert (told in text) is warned
            assert ("Few amounts were logged" in text) is (warned and name != "report.json")
        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["report"]
        assert [w["actions"][0]["name"] for w in report["warnings"]] == ["email"] * warned


def test_the_check_names_rarely_logged_actions(files, capsys):
    """There is no new model yet, so every action with few amounts may be the one it prefers."""
    folder, seen = files

    def check(log):
        given = ["--logs", str(folder / f"{log}.csv"), "--policy", str(folder / "policy.toml")]
        code = main(["check", *given, "--json"])
        return code, json.loads(capsys.readouterr().out)["findings"]

    code, findings = check("money")
    [found] = [f for f in findings if f["title"] == "Few amounts of cost for some actions"]
    assert found["level"] == "weak"
    assert code == 2  # usable, with limits
    assert f"'email' ({seen})" in found["detail"]
    assert "'letter'" not in found["detail"]  # over 1,000 amounts
    for words in ("larger or vary more", "more often", "stricter limit"):
        assert words in found["detail"]
    code, findings = check("yes")
    assert code == 0
    assert not [f for f in findings if "amounts" in f["title"]]


@needs_node
def test_the_dashboard_shows_it_next_to_the_verdict(tmp_path):
    program = tmp_path / "say.mjs"
    program.write_text(
        f"import {{ warnings }} from {json.dumps((STATIC / 'advice.js').as_uri())};\n"
        "const says = (r) => warnings({ report: r });\n"
        "console.log(JSON.stringify([says({ warnings: [{ finding: 'a' }, { finding: 'b' }] }),"
        " says({ warnings: [] }), says({ warnings: null }), says({})]));\n",
        encoding="utf-8",
    )
    # A report from before this version has no such field, and one of a list has null.
    assert json.loads(node(program)) == [["a", "b"], [], [], []]
    page = (STATIC / "view-report.js").read_text(encoding="utf-8")
    assert "warnings(item)" in page.partition("function slip")[2].partition("\n}")[0]
