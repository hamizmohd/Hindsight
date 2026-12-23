import json

import numpy as np
import pytest

from hindsight.cli import main
from hindsight.simulate import ACTIONS, simulate

POLICY = """
name = "News ranker"
[columns]
features = ["User.f0", "User.f1", "User.f2", "User.f3"]
[[metrics]]
name = "reward"
role = "primary"
min_improvement = 0
"""


@pytest.fixture
def personalizer(tmp_path):
    """A simulated service that logged like Azure Personalizer, and a better model's scores."""
    data = simulate(4000, 3, candidate_sharpness=2.5).data
    names = [f"n{i}" for i in range(ACTIONS)]
    logs, scores = [], []
    for i, chosen in enumerate(data.action.tolist()):
        rest = [a for a in range(ACTIONS) if a != chosen]
        chance = float(data.propensity[i])
        logs.append(
            {
                "_label_cost": -float(data.outcomes[i, 0]),
                "_label_probability": chance,
                "_label_Action": chosen + 1,
                "EventId": f"e{i}",
                "a": [a + 1 for a in (chosen, *rest)],
                "p": [chance, *[(1 - chance) / len(rest)] * len(rest)],
                "c": {
                    "User": {f"f{j}": float(v) for j, v in enumerate(data.features[i])},
                    "_multi": [{"_tag": n} for n in names],
                },
            }
        )
        model = dict(zip(names, data.candidate[i].tolist(), strict=True))
        scores.append({"decision_id": f"e{i}", "model": model})
    np.random.default_rng(1).shuffle(scores)
    for name, lines in (("service", logs), ("scores", scores)):
        (tmp_path / f"{name}.json").write_text("\n".join(map(json.dumps, lines)))
    (tmp_path / "policy.toml").write_text(POLICY)
    return tmp_path


def test_from_a_personalizer_log_to_a_verdict(personalizer, monkeypatch, capsys):
    monkeypatch.chdir(personalizer)
    judge = "evaluate --logs logs.parquet --candidate {} --policy policy.toml --db h.db"
    assert main(["import", "service.json", "--out", "logs.parquet"]) == 0
    assert "Wrote 4,000 rows from 1 file(s)" in capsys.readouterr().out
    assert (
        main(["import", "scores.json", "--probabilities", "model", "--out", "mixed.parquet"]) == 0
    )
    assert main(judge.format("mixed.parquet").split()) == 3
    assert "'hindsight align' puts them in order" in capsys.readouterr().err
    order = "align --logs logs.parquet --candidate mixed.parquet --out ready.parquet"
    assert main(order.split()) == 0
    assert main(judge.format("ready.parquet").split()) == 0
    assert "APPROVE" in capsys.readouterr().out


def test_the_options_reach_the_converter(tmp_path, capsys):
    raw, out = tmp_path / "raw.csv", tmp_path / "out.csv"
    raw.write_text("t;a=b;ok;kind\n2;1;yes;x\n1;2;no;y\n")
    options = ["--rename", "a=b=n", "--yes-no", "ok", "--one-hot", "kind", "--sort", "t"]
    assert main(["import", str(raw), "--out", str(out), *options, "--text", "n"]) == 0
    assert out.read_text().replace('"', "") == (
        "t,n,ok,kind,kind=x,kind=y\n1,2,0,y,0,1\n2,1,1,x,1,0\n"
    )
    assert "text    n" in capsys.readouterr().out


def test_problems_end_with_the_code_for_errors(tmp_path, capsys):
    raw = tmp_path / "raw.jsonl"
    raw.write_text('{"a": 1}\n{"a"\n')
    command = ["import", str(raw), "--out", str(tmp_path / "out.csv")]
    assert main(command) == 3
    assert "raw.jsonl, line 2" in capsys.readouterr().err
    assert main([*command, "--skip-bad"]) == 0
    assert "Left out 1: this line is not complete JSON" in capsys.readouterr().out
    assert main([*command, "--force", "--rename", "a"]) == 3
    assert "--rename needs OLD=NEW" in capsys.readouterr().err
