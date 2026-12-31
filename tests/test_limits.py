"""A limit that no model could miss protects nothing, and is easily written by mistake."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pytest
from fastapi.testclient import TestClient

from hindsight import rechecks, service
from hindsight.api import create_app
from hindsight.cli import main
from hindsight.config import parse_policy
from hindsight.demo import write_demo, write_newer
from hindsight.errors import ContractError
from hindsight.limits import never_missed
from hindsight.preflight import check_log
from hindsight.replay import replay
from hindsight.store import Conflict, Store

LOCAL = {"base_url": "http://127.0.0.1"}


@pytest.fixture(scope="module")
def worse(tmp_path_factory):
    """A model that loses 5 conversions per 100 decisions."""
    return write_demo("worse", tmp_path_factory.mktemp("worse"))


def write_log(folder, columns):
    path = folder / "log.csv"
    pacsv.write_csv(pa.table(columns), path)
    return path


def policy_of(*metrics, more=""):
    rows = []
    for name, direction, limit, *group in metrics:
        role = "guardrail" if rows else "primary"
        rows.append(
            f'[[metrics]]\nname = "{name}"\nrole = "{role}"\ndirection = "{direction}"\n'
            f"min_improvement = {limit}\n"
            + "".join(f"segment_min_improvement = {g}\n" for g in group)
        )
    return parse_policy('name = "m"\n' + "".join(rows) + more)


def limited(text, limit):
    """The policy of a demo with the same limit everywhere."""
    lines = [
        f"{line.split('=')[0]}= {limit}" if "min_improvement" in line.split("=")[0] else line
        for line in text.splitlines()
    ]
    return "\n".join(lines) + "\n"


@pytest.fixture
def yes_no(tmp_path):
    """10% convert and 2% complain, in 1,000 rows."""
    return write_log(
        tmp_path,
        {
            "converted": [1] * 100 + [0] * 900,
            "complained": [0] * 980 + [1] * 20,
            "cost": np.linspace(0, 1, 1000),
        },
    )


@pytest.mark.parametrize("limit", ["-1", "-0.5", "-0.1"])
def test_more_than_everything_cannot_be_lost(yes_no, limit):
    (said,) = never_missed(yes_no, policy_of(("converted", "increase", limit)))
    assert "'converted'" in said and "fall by more than 0.1" in said


@pytest.mark.parametrize("limit", ["-0.0999", "-0.01", "0.0", "0.02"])
def test_a_limit_that_can_be_missed_is_fine(yes_no, limit):
    assert never_missed(yes_no, policy_of(("converted", "increase", limit))) == []


def test_what_should_fall_can_rise_to_every_decision(yes_no):
    assert never_missed(yes_no, policy_of(("complained", "decrease", "-0.97"))) == []
    (said,) = never_missed(yes_no, policy_of(("complained", "decrease", "-0.98")))
    assert "'complained'" in said and "rise by more than 0.98" in said


def test_other_units_have_no_such_rule(yes_no):
    assert never_missed(yes_no, policy_of(("cost", "decrease", "-5"))) == []
    assert never_missed(yes_no, policy_of(("cost", "increase", "-5"))) == []


def test_a_metric_that_never_changes_is_left_to_the_evidence_checks(tmp_path):
    log = write_log(tmp_path, {"cost": [0] * 1000})
    assert never_missed(log, policy_of(("cost", "increase", "-5"))) == []


def test_groups_count_only_if_they_are_judged(tmp_path):
    # 5% convert on phones and 30% on desktops. The three tablets convert always.
    log = write_log(
        tmp_path,
        {
            "converted": [1] * 50 + [0] * 950 + [1] * 300 + [0] * 700 + [1] * 3,
            "device": ["phone"] * 1000 + ["desktop"] * 1000 + ["tablet"] * 3,
        },
    )
    more = '[segments]\ncolumns = ["device"]\n'

    def of(group):
        return never_missed(log, policy_of(("converted", "increase", "0.0", group), more=more))

    assert of("-0.29") == []  # desktops could still miss it
    (said,) = of("-0.3")
    assert "group limit" in said and "0.3" in said


def test_pairs_of_groups_count_too(tmp_path):
    # Each column shows 50% at most, but every German phone converts.
    log = write_log(
        tmp_path,
        {
            "converted": [1] * 500 + [0] * 1500,
            "device": ["phone"] * 1000 + ["desktop"] * 1000,
            "country": (["DE"] * 500 + ["US"] * 500) * 2,
        },
    )
    metric = ("converted", "increase", "0.0", "-0.6")
    columns = '[segments]\ncolumns = ["device", "country"]\n'
    assert len(never_missed(log, policy_of(metric, more=columns))) == 1
    assert never_missed(log, policy_of(metric, more=columns + "pairs = true\n")) == []


def test_without_a_judged_group_only_the_impossible_is_refused(tmp_path):
    log = write_log(tmp_path, {"converted": [1, 0] * 50, "device": ["phone"] * 100})
    more = '[segments]\ncolumns = ["device"]\n'
    found = [
        len(never_missed(log, policy_of(("converted", "increase", "0.0", g), more=more)))
        for g in ("-1", "-0.9")
    ]
    assert found == [1, 0]


def test_ranked_lists_are_counted_per_list(tmp_path):
    # Three positions, 1.5 clicks per list: a list can lose more than one click.
    log = write_log(tmp_path, {"position": [1, 2, 3] * 200, "clicked": [1, 1, 0, 1, 0, 0] * 100})
    more = '[choice]\nkind = "list"\naccept_assumption = true\n'
    assert never_missed(log, policy_of(("clicked", "increase", "-1"), more=more)) == []
    assert len(never_missed(log, policy_of(("clicked", "increase", "-1.5"), more=more))) == 1
    whole = '[choice]\nkind = "list"\noutcomes = "list"\n'
    log = write_log(tmp_path, {"position": [1, 2, 3] * 200, "bought": [1, 1, 1, 0, 0, 0] * 100})
    assert len(never_missed(log, policy_of(("bought", "increase", "-0.5"), more=whole))) == 1
    assert never_missed(log, policy_of(("bought", "increase", "-0.4"), more=whole)) == []


def test_a_harmful_model_does_not_pass_by_a_typing_mistake(worse, tmp_path, capsys):
    logs, candidate, policy = worse
    files = ["--logs", str(logs), "--policy"]
    given = ["--candidate", str(candidate), "--db", str(tmp_path / "a.db")]
    assert main(["evaluate", *files, str(policy), *given]) == 1
    wrong = tmp_path / "wrong.toml"
    wrong.write_text(limited(policy.read_text("utf-8"), "-1"), "utf-8")
    other = ["--candidate", str(candidate), "--db", str(tmp_path / "b.db")]
    capsys.readouterr()
    assert main(["evaluate", *files, str(wrong), *other]) == 3
    said = capsys.readouterr().err
    assert "'converted'" in said and "'complained'" in said and "-0.01" in said
    # Nothing was recorded, so the mistake does not fix the rules of this log.
    assert Store(tmp_path / "b.db").events() == []
    assert main(["evaluate", *files, str(policy), *other]) == 1


def test_the_log_check_says_it_first(worse, tmp_path, capsys):
    logs, _, policy = worse
    text = limited(policy.read_text("utf-8"), "-1")
    found = [f for f in check_log(logs, parse_policy(text))["findings"] if "never" in f["title"]]
    assert found and all(f["level"] == "bad" and "-0.01" in f["detail"] for f in found)
    wrong = tmp_path / "wrong.toml"
    wrong.write_text(text, "utf-8")
    assert main(["check", "--logs", str(logs), "--policy", str(wrong)]) == 1


def test_the_log_check_and_the_report_say_which_way_is_better(worse, tmp_path, capsys):
    logs, candidate, policy = worse
    main(["check", "--logs", str(logs), "--policy", str(policy)])
    said = capsys.readouterr().out
    asks = {line.split(":")[0].strip(): line for line in said.splitlines() if "is better" in line}
    assert "higher is better" in asks["converted"]
    assert "lower is better" in asks["complained"] and "rise by at most" in asks["complained"]
    page = tmp_path / "r.md"
    given = ["--logs", str(logs), "--candidate", str(candidate), "--policy", str(policy)]
    main(["evaluate", *given, "--db", str(tmp_path / "a.db"), "--report", str(page)])
    said = capsys.readouterr().out
    assert "higher is better" in said and "lower is better" in said
    assert "lower" in page.read_text("utf-8")


def test_the_server_refuses_it_readably(worse, tmp_path):
    logs, candidate, policy = worse
    text = limited(policy.read_text("utf-8"), "-1")
    with TestClient(create_app(tmp_path / "a.db"), **LOCAL) as client:
        sent = {
            "logs": ("l.csv", logs.read_bytes()),
            "candidate": ("c.csv", candidate.read_bytes()),
            "policy": ("p.toml", text),
        }
        done = client.post("/api/evaluations", files=sent)
        assert done.status_code == 422 and "-0.01" in done.json()["detail"]
        assert client.get("/api/evaluations").json() == []


@pytest.fixture(scope="module")
def newer(tmp_path_factory):
    home = tmp_path_factory.mktemp("newer")
    title = "Offer model v2 (better)"
    first = write_demo("better", home / "first")
    return {
        "first": first[:2],
        "policy": first[2].read_text("utf-8"),
        "good": write_newer(title, home / "good", 7, False)[:2],
        "aged": write_newer(title, home / "aged", 9, True)[:2],
    }


def before_this_rule(store, files, text, monkeypatch):
    """An evaluation from a version that let such a limit pass."""
    with monkeypatch.context() as patched:
        patched.setattr(service, "never_missed", lambda *_: [])
        job = service.prepare(store, *files, text, "api", actor="ana")
        return job.run, service.execute(store, job)


def test_an_old_approval_stays_readable_but_starts_nothing(newer, tmp_path, monkeypatch):
    store = Store(tmp_path / "a.db")
    text = limited(newer["policy"], "-1")
    run, report = before_this_rule(store, newer["first"], text, monkeypatch)
    assert report["verdict"] == "approve"
    assert store.get(run)["report"]["verdict"] == "approve"
    assert replay(json.loads(json.dumps(store.get(run))), *newer["first"])["differences"] == []
    with pytest.raises(Conflict, match="can never be missed"):
        service.start_rollout(store, run, {"decisions_per_unit": 1}, "ana")


def test_a_series_with_such_a_limit_can_block_but_not_approve(newer, tmp_path, monkeypatch):
    store = Store(tmp_path / "a.db")
    # Only the main goal can be missed.
    text = newer["policy"].replace("min_improvement = -0.01", "min_improvement = -1")
    text = text.replace("min_decisions = 500", "min_decisions = 5000")
    assert text != newer["policy"]
    first, report = before_this_rule(store, newer["first"], text, monkeypatch)
    assert report["verdict"] == "approve"
    series = rechecks.start(store, first, "ana")["id"]

    def again(which):
        batch = rechecks.Batch(series, which)
        job = service.prepare(store, *newer[which], text, "api", actor="ana", batch=batch)
        return job.run, service.execute(store, job)

    run, report = again("good")
    assert report["verdict"] == "insufficient_evidence"
    assert "approval_screen" not in report
    assert "'complained'" in report["summary"] and "new evaluation" in report["summary"]
    assert "meets every requirement" not in report["summary"]
    assert "Overall requirements passed" not in report["summary"]
    assert "lack the evidence" in report["summary"] and "country=" in report["summary"]
    assert replay(json.loads(json.dumps(store.get(run))), *newer["good"])["differences"] == []
    assert again("aged")[1]["verdict"] == "block"


def test_learning_does_not_begin_with_such_a_limit(worse, tmp_path):
    logs, candidate, policy = worse
    text = limited(policy.read_text("utf-8"), "-1")
    with pytest.raises(ContractError, match="can never be missed"):
        service.suggest(Store(tmp_path / "a.db"), logs, candidate, text, tmp_path / "out")
    assert not (tmp_path / "out").exists()
