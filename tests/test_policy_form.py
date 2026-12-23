"""The form in the dashboard must write exactly the policy a person chose."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from hindsight.config import parse_policy
from hindsight.demo import write_demo

POLICY_JS = Path(__file__).parents[1] / "src" / "hindsight" / "static" / "policy.js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js to run the form's code")

LOG = (
    "decision_id,user_id,action,propensity,device,x0,converted,complained,minutes\n"
    "1,u1,a,0.5,phone,0.1,0,1,3.5\n2,u2,b,0.25,laptop,0.7,1,0,2\n3,u2,b,0.25,tablet,0.2,1,0,9\n"
)
CANDIDATE = "decision_id,p_a,p_b\n1,0.5,0.5\n2,0,1\n3,0,1\n"


def run(body: str, **values: object) -> object:
    source = POLICY_JS.read_text(encoding="utf-8")
    call = f"console.log(JSON.stringify((() => {{{body}}})()));"
    code = f"{source}\nconst v = {json.dumps(values)};\n{call}"
    done = subprocess.run(
        [str(NODE), "--input-type=module"],
        input=code,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


START = """
const log = readCsv(v.log), cand = readCsv(v.cand), g = guess(log, cand);
const d = { ...emptyDraft(), name: 'Offer "v2" \\\\ é', id: g.id, action: g.action,
  propensity: g.propensity, cluster: g.cluster, ordered: "no" };
d.goal = { ...d.goal, name: g.goal };
"""


def test_guesses_fit_a_usual_log() -> None:
    found = run(START + "return g;", log=LOG, cand=CANDIDATE)
    assert found == {
        "id": "decision_id",
        "action": "action",
        "propensity": "propensity",
        "cluster": "user_id",
        "goal": "converted",
    }


def test_a_property_of_a_person_is_not_taken_for_the_person() -> None:
    log = "decision_id,user_age,user_type,user_id\n1,20,new,5\n2,30,old,6\n"
    assert run("return guess(readCsv(v.log)).cluster;", log=log) == "user_id"
    assert run("return guess(readCsv(v.log)).cluster;", log=log.replace("user_id", "x")) == ""


def test_what_the_rules_leave_out_is_said() -> None:
    gaps = run(START + "return gaps(d, log);", log=LOG, cand=CANDIDATE)
    assert [g.split()[0] for g in gaps] == ["Nothing", "No", "Whether"]
    full = """d.guards.complained = { direction: "decrease", limit: "1", group: "" };
d.groups = ["device"]; d.ordered = "yes"; return gaps(d, log);"""
    assert run(START + full, log=LOG, cand=CANDIDATE) == []


def test_an_outcome_is_never_offered_as_a_group_or_as_known_before() -> None:
    body = "return [groupable(log, d), describing(log, d)].map((l) => l.map((c) => c.name));"
    groups, known = run(START + body, log=LOG, cand=CANDIDATE)
    assert "complained" not in groups + known
    assert "device" in groups


def test_smallest_form_gives_a_valid_policy() -> None:
    text = run(START + "return [problems(d, log, cand), toToml(d, log)];", log=LOG, cand=CANDIDATE)
    assert text[0] == []
    policy = parse_policy(text[1])
    assert policy.name == 'Offer "v2" \\ é'
    assert policy.columns.cluster == "user_id"
    assert [(m.name, m.role, m.min_improvement) for m in policy.metrics] == [
        ("converted", "primary", 0)
    ]
    assert policy.statistics.alpha == 0.05
    assert policy.statistics.candidate_budget == 3
    assert policy.drift is None


def test_every_choice_reaches_the_policy() -> None:
    body = (
        START
        + """
d.goal.limit = "0.5"; d.goal.group = "2";
d.guards = { minutes: { direction: "increase", limit: "0.25", group: "" },
             complained: { direction: "decrease", limit: "1", group: "3" } };
d.groups = ["device"]; d.features = ["x0"]; d.ordered = "yes"; d.restricted = true;
d.budget = "4"; d.error = "2.5";
return [problems(d, log, cand), toToml(d, log), inWords(d, log)];"""
    )
    found, text, words = run(body, log=LOG, cand=CANDIDATE)
    assert found == []
    policy = parse_policy(text)
    # Yes/no outcomes are typed in percentage points, anything else in its own units.
    assert [
        (m.name, m.role, m.direction, m.min_improvement, m.segment_min_improvement)
        for m in policy.metrics
    ] == [
        ("converted", "primary", "increase", 0.005, -0.02),
        ("complained", "guardrail", "decrease", -0.01, -0.03),
        ("minutes", "guardrail", "increase", -0.25, None),
    ]
    assert policy.segments.columns == ("device",)
    assert policy.columns.features == ("x0",)
    assert policy.drift is not None
    assert policy.evidence.restricted_actions
    assert (policy.statistics.alpha, policy.statistics.candidate_budget) == (0.025, 4)
    assert "complained may rise by at most 1 percentage point." in words
    assert "minutes may fall by at most 0.25." in words


@pytest.mark.parametrize(
    ("change", "says"),
    [
        ("d.name = ' ';", "name"),
        ("d.cluster = d.id;", "two things"),
        ("d.goal.name = '';", "main goal"),
        ("d.ordered = '';", "time order"),
        ("d.goal.limit = '-1';", "must improve"),
        ("d.goal.limit = 'x';", "must improve"),
        ("d.guards.minutes = { direction: 'increase', limit: '0', group: '' };", "above 0"),
        ("d.guards.minutes = { direction: 'increase', limit: '', group: '' };", "above 0"),
        ("d.groups = ['device'];", "how much worse a group"),
        ("d.groups = ['device']; d.goal.group = '-2';", "number above 0"),
        ("d.budget = '2.5';", "whole number"),
        ("d.error = '60';", "below 50%"),
        ("d.propensity = 'device';", "must hold numbers"),
        ("d.propensity = 'minutes';", "Write 25% as 0.25"),
    ],
)
def test_mistakes_are_named_before_sending(change: str, says: str) -> None:
    found = run(START + change + "return problems(d, log, cand);", log=LOG, cand=CANDIDATE)
    assert any(says in p for p in found), found


@pytest.mark.parametrize(
    ("cand", "says"),
    [
        ("id,p_a,p_b\n1,0.5,0.5\n", "needs the column"),
        ("decision_id,a,b\n1,0.5,0.5\n", "p_ and the action"),
        ("decision_id,p_a,p_c\n1,0.5,0.5\n", "no column “p_b”"),
    ],
)
def test_the_two_files_must_fit_together(cand: str, says: str) -> None:
    found = run(START + "return problems(d, log, cand);", log=LOG, cand=cand)
    assert any(says in p for p in found), found


@pytest.mark.parametrize(
    ("text", "says"),
    [
        ("", "empty"),
        ("a;b;c\n1;2;3\n", "semicolons"),
        ("a,b\n", "no complete rows"),
        ("a,a\n1,2\n", "Two columns"),
    ],
)
def test_unusable_files_are_explained(text: str, says: str) -> None:
    assert says in str(run("return fileProblem(readCsv(v.text));", text=text))


def test_csv_quoting_and_a_cut_off_last_row() -> None:
    text = '\ufeffid,"na,me"\r\n1,"a ""b""\nc"\r\n2,\r\n3,cut o'
    found = run("return readCsv(v.text, false);", text=text)
    assert found["names"] == ["id", "na,me"]
    assert found["rows"] == 2
    assert found["columns"][1]["values"] == ['a "b"\nc', ""]


def test_the_form_reads_the_files_the_demo_writes(tmp_path: Path) -> None:
    log, candidate, _ = write_demo("better", tmp_path, 2000)
    found, text = run(
        START + "return [problems(d, log, cand), toToml(d, log)];",
        log=log.read_text(),
        cand=candidate.read_text(),
    )
    assert found == []
    parse_policy(text)


def test_a_count_that_starts_as_yes_or_no_is_noticed_further_down() -> None:
    script = (
        POLICY_JS.read_text(encoding="utf-8")
        + """
const log = readCsv("id,won,n\\n1,0,1\\n2,1,0\\n");
async function* pieces() { yield 'id,won,n\\n1,0,'; yield '1\\n2,1,"0'; yield '"\\n3,1,2'; }
console.log(JSON.stringify(await notYesNo(pieces(), log, ["won", "n"])));
"""
    )
    done = subprocess.run(
        [str(NODE), "--input-type=module"],
        input=script,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert json.loads(done.stdout) == ["n"], done.stderr


def test_an_outcome_with_gaps_is_explained_not_hidden() -> None:
    log = "id,won,paid,note\n1,1,true,x\n2,,false,y\n3,0,true,z\n4,1,true,w\n"
    flaws = run(START + "return spoilt(log, d).map((c) => [c.name, c.flaw]);", log=log, cand="")
    assert flaws == [["won", "is empty in row 2"], ["paid", "holds words. Write 1 and 0 instead"]]


def test_combined_groups_reach_the_policy() -> None:
    log = LOG.replace("device", "device,country").replace("phone", "phone,US")
    log = log.replace("laptop", "laptop,DE").replace("tablet", "tablet,US")
    body = """d.groups = ["device", "country"]; d.goal.group = "2"; d.pairs = true;
      return [toToml(d, log), inWords(d, log).at(-1)];"""
    toml, words = run(START + body, log=log, cand=CANDIDATE)
    assert parse_policy(toml).segments.pairs is True
    assert "combination" in words


def test_the_fast_and_the_careful_reader_agree_wherever_the_text_is_cut() -> None:
    body = """
      const read = (text, size) => {
        const rows = [], p = splitter((r) => rows.push(r));
        for (let i = 0; i < text.length; i += size) p.push(text.slice(i, i + size));
        p.end();
        return JSON.stringify(rows);
      };
      return v.texts.map((t) => [...Array(t.length).keys()].every((n) =>
        read(t, n + 1) === JSON.stringify(v.rows)));
    """
    plain = "\ufeffa,b,c\r\n\r\n1,,3\n,,\nx y,5,\r\n7,8,9"
    quoted = '\ufeffa,"b",c\r\n\r\n"1","",3\n"",,\n"x y",5,\r\n7,8,"9"\n'
    rows = [["a", "b", "c"], ["1", "", "3"], ["", "", ""], ["x y", "5", ""], ["7", "8", "9"]]
    assert run(body, texts=[plain, quoted], rows=rows) == [True, True]
