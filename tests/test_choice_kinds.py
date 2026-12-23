"""Ranked lists and number choices through the policy, command line, store and exports."""

import csv
import json

import numpy as np
import pytest

from hindsight.cli import main
from hindsight.config import parse_policy
from hindsight.errors import ContractError
from hindsight.store import Store

BASE = """name = "demo"
[[metrics]]
name = "clicked"
role = "primary"
min_improvement = 0.0
"""


def save(path, header, rows):
    with path.open("w", newline="") as handle:
        csv.writer(handle).writerows([header, *rows])
    return str(path)


def lists(folder, n=6000):
    """Four items in three positions, drawn uniformly; the candidate prefers the best item."""
    rng, logs, cands = np.random.default_rng(1), [], []
    chance, liked = (0.1, 0.1, 0.1, 0.4), (0.15, 0.15, 0.15, 0.55)
    for d in range(n):
        for p in range(1, 4):
            i = int(rng.integers(4))
            logs.append([f"d{d}", p, f"i{i}", 0.25, int(rng.random() < chance[i])])
            cands.append([f"d{d}", p, f"i{i}", liked[i]])
    return (
        save(folder / "l.csv", ["decision_id", "position", "item", "propensity", "clicked"], logs),
        save(folder / "c.csv", ["decision_id", "position", "item", "probability"], cands),
    )


def numbers(folder, n=12_000):
    """Prices from 0 to 10; acceptance falls with the price and the candidate charges less."""
    rng = np.random.default_rng(2)
    price = rng.uniform(0, 10, n)
    clicked = rng.random(n) < 0.9 - 0.08 * price
    logs = [[f"d{i}", float(price[i]), 0.1, int(clicked[i])] for i in range(n)]
    cands = [[f"d{i}", 3.0 + float(rng.random())] for i in range(n)]
    return (
        save(folder / "l.csv", ["decision_id", "action", "propensity", "clicked"], logs),
        save(folder / "c.csv", ["decision_id", "action"], cands),
    )


@pytest.mark.parametrize(
    ("make", "choice"),
    [
        (lists, 'kind = "list"\naccept_assumption = true'),
        (numbers, 'kind = "number"\nbounds = [0, 10]\naccept_assumption = true'),
    ],
)
def test_cli_judges_records_and_exports(tmp_path, capsys, make, choice):
    logs, candidate = make(tmp_path)
    policy = tmp_path / "p.toml"
    policy.write_text(f"{BASE}\n[choice]\n{choice}\n", encoding="utf-8")
    report, db = tmp_path / "r.html", tmp_path / "k.db"
    args = ["--logs", logs, "--candidate", candidate, "--policy", str(policy), "--db", str(db)]
    assert main(["evaluate", *args, "--json", "--report", str(report)]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["assumption"]
    assert "Assumption this verdict rests on" in report.read_text(encoding="utf-8")
    assert Store(db).recent()[0]["verdict"] == "approve"
    assert (
        main(
            [
                "compare",
                *args[:2],
                *args[4:],
                "--candidate",
                f"a={candidate}",
                "--candidate",
                f"b={candidate}",
            ]
        )
        == 3
    )
    assert "single actions only" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("choice", "message"),
    [
        ('kind = "list"', "does not depend on the other items"),
        ('kind = "number"', "without a jump"),
        ('kind = "number"\noutcomes = "list"\naccept_assumption = true', "'list' only"),
        ('kind = "list"\nbounds = [0, 1]\naccept_assumption = true', "'number' only"),
        ('kind = "number"\nbounds = [1, 0]\naccept_assumption = true', "smallest, largest"),
        ('kind = "list"\noutcomes = "list"\n[drift]', "not available"),
    ],
)
def test_policy_must_state_what_it_assumes(choice, message):
    with pytest.raises(ContractError, match=message):
        parse_policy(f"{BASE}\n[choice]\n{choice}\n")


def test_a_bad_file_never_leaves_an_open_run(tmp_path):
    logs, _ = numbers(tmp_path, 300)
    broken = save(tmp_path / "bad.csv", ["decision_id", "action"], [["zzz", 1.0]])
    policy = tmp_path / "p.toml"
    policy.write_text(
        f'{BASE}\n[choice]\nkind = "number"\naccept_assumption = true\n', encoding="utf-8"
    )
    db = tmp_path / "k.db"
    args = ["--logs", logs, "--candidate", broken, "--policy", str(policy), "--db", str(db)]
    assert main(["evaluate", *args]) == 3
    assert all(r["status"] == "failed" for r in Store(db).recent())
