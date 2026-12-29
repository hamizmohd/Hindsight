"""A model that learned from the log that judges it looks good by luck. No check can see that, so
the program and its pages have to say it."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pytest

from hindsight import service
from hindsight.cli import main
from hindsight.demo import write_demo
from hindsight.export import FRESH, UNSEEN
from hindsight.store import Store

ROOT = Path(__file__).parents[1]
ROWS, ACTIONS, KINDS = 12_000, 4, 300
POLICY = """
name = "learned"
[columns]
cluster = "user_id"
[[metrics]]
name = "bought"
role = "primary"
min_improvement = 0.0
"""


def verdict(folder, rows, action, bought, new, today):
    ids = [f"d{i}" for i in np.flatnonzero(rows)]
    log = {
        "decision_id": ids,
        "user_id": ids,
        "action": [f"a{a}" for a in action[rows]],
        "propensity": today[rows, action[rows]],
        "bought": bought[rows],
    }
    probabilities = {f"p_a{a}": new[rows, a] for a in range(ACTIONS)}
    pacsv.write_csv(pa.table(log), folder / "log.csv")
    pacsv.write_csv(pa.table({"decision_id": ids, **probabilities}), folder / "new.csv")
    store = Store(folder / "own.db")
    job = service.prepare(store, folder / "log.csv", folder / "new.csv", POLICY, "cli")
    report = service.execute(store, job)
    store.close()
    return report["verdict"]


def test_a_harmful_model_that_learned_from_its_log_is_approved(tmp_path):
    """Why the warning is needed. The same model fails on decisions that it did not learn from."""
    r = np.random.default_rng(61_000_000)
    every = np.arange(ROWS)
    today = np.full((ROWS, ACTIONS), 0.1)
    best = r.integers(0, ACTIONS, ROWS)  # today's system knows it, and the new model does not
    today[every, best] = 0.7
    action = (today.cumsum(1) < r.random((ROWS, 1))).sum(1).clip(0, ACTIONS - 1)
    bought = (r.random(ROWS) < np.where(action == best, 0.23, 0.18)).astype(int)
    kind = r.integers(0, KINDS, ROWS)  # of customer; it changes nothing

    def learn(rows):
        sales, seen = np.zeros((KINDS, ACTIONS)), np.zeros((KINDS, ACTIONS))
        np.add.at(sales, (kind[rows], action[rows]), bought[rows])
        np.add.at(seen, (kind[rows], action[rows]), 1)
        return 0.025 + 0.9 * np.eye(ACTIONS)[((sales + 1) / (seen + 5))[kind].argmax(1)]

    everything, first = np.ones(ROWS, bool), every < ROWS // 2
    for name in ("same", "other"):
        (tmp_path / name).mkdir()
    same = verdict(tmp_path / "same", everything, action, bought, learn(everything), today)
    other = verdict(tmp_path / "other", ~first, action, bought, learn(first), today)
    assert same == "approve"
    assert other != "approve"


def test_the_check_says_it_before_there_is_a_verdict(tmp_path, capsys):
    logs, _, policy = write_demo("better", tmp_path)
    assert main(["check", "--logs", str(logs), "--policy", str(policy)]) == 0
    assert "did not learn from" in capsys.readouterr().out


@pytest.mark.parametrize(("kind", "said"), [("better", True), ("worse", False)])
def test_every_approval_says_it(tmp_path, capsys, kind, said):
    """Whoever only reads the result, such as a colleague who must agree, sees it too."""
    logs, candidate, policy = write_demo(kind, tmp_path)
    given = ["--logs", str(logs), "--candidate", str(candidate), "--policy", str(policy)]
    given += ["--db", str(tmp_path / "a.db"), "--report"]
    for name in ("report.md", "report.html"):
        assert main(["evaluate", *given, str(tmp_path / name)]) == (0 if said else 1)
        printed = capsys.readouterr().out
        assert (UNSEEN in printed) is said and (FRESH in printed) is not said
        text = (tmp_path / name).read_text(encoding="utf-8").replace("\\", "")  # Markdown escapes
        assert (UNSEEN in text) is said and (FRESH in text) is not said
    page = (ROOT / "src/hindsight/static/advice.js").read_text(encoding="utf-8")
    assert UNSEEN in page  # the report page says it in the same words
    closer = [line for line in page.splitlines() if "test a model closer" in line]
    assert len(closer) == 1 and "${FRESH}" in closer[0]


@pytest.mark.parametrize(
    "page",
    [
        "README.md",
        "docs/GUIDE.md",
        "docs/INTEGRATION.md",
        "docs/DESIGN.md",
        "docs/pilot/pilot-guide.md",
        "src/hindsight/static/view-new.js",
    ],
)
def test_every_place_that_asks_for_the_new_models_file_says_it(page):
    text = " ".join((ROOT / page).read_text(encoding="utf-8").split())
    assert "did not learn from" in text
