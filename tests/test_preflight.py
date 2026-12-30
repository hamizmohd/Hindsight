"""The log check must forecast what the real engine later finds, and record nothing."""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pytest
from fastapi.testclient import TestClient
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from check_forecast import LOGS, REFERENCE

from hindsight.api import create_app
from hindsight.cli import main
from hindsight.config import load_policy
from hindsight.data import FileSource
from hindsight.demo import write_demo
from hindsight.engine import estimate
from hindsight.errors import ContractError
from hindsight.preflight import check_log
from hindsight.store import Store

LOCAL = {"base_url": "http://127.0.0.1"}


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    return write_demo("better", tmp_path_factory.mktemp("log"), 12_000)


def rewrite(files, folder: Path, change) -> Path:
    table = pacsv.read_csv(files[0])
    out = folder / "changed.csv"
    pacsv.write_csv(change(table), out)
    return out


def replaced(table: pa.Table, name: str, values) -> pa.Table:
    return table.set_column(table.column_names.index(name), name, pa.array(values))


def test_forecast_matches_the_engine(files, tmp_path):
    logs, candidate, path = files
    policy = load_policy(path)
    plain = policy.columns.model_copy(update={"features": ()})
    policy = policy.model_copy(update={"columns": plain})
    table = pacsv.read_csv(candidate)
    names = table.column_names[1:]
    picks = np.eye(len(names))[np.random.default_rng(3).integers(0, len(names), table.num_rows)]
    random = tmp_path / "random.csv"
    columns = {n: picks[:, i] for i, n in enumerate(names)}
    pacsv.write_csv(pa.table({"decision_id": table["decision_id"], **columns}), random)

    found = estimate(FileSource(logs, random, policy), policy)
    z = stats.t.ppf(1 - policy.statistics.effective_alpha, 199) + stats.norm.ppf(0.8)
    for metric, engine in zip(check_log(logs, policy)["metrics"], found.metrics, strict=True):
        assert metric["detectable"][-1]["share"] == 1.0
        effect, dr = metric["detectable"][-1]["effect"], engine.dr
        assert effect == pytest.approx(z * dr.se, rel=0.2)
        # The verdict decides with this end of the interval, which is further off than z * se.
        assert effect == pytest.approx(dr.estimate - dr.low + stats.norm.ppf(0.8) * dr.se, rel=0.2)
        effects = [d["effect"] for d in metric["detectable"]]
        assert effects == sorted(effects)


@pytest.mark.parametrize(
    "name", ["failures, 2%, action logged at 5%", "failures, 0.5%, action logged at 10%"]
)
def test_with_rare_failures_the_promised_effect_passes_in_80_percent(name):
    # The forecast once knew less than the verdict, and 53% and 46% of such logs passed. Chance
    # alone moves the share in 150 logs by up to 9 points.
    judged = [LOGS[name].judged(seed, (REFERENCE,))[0] for seed in range(150)]
    assert 0.71 <= np.mean([least < promised for promised, least in judged]) <= 0.89


def test_with_a_few_huge_costs_the_effect_promised_for_a_small_change_passes_in_80_percent():
    # The forecast once took the largest weight for smaller than it is, and 52% of such logs passed.
    log = LOGS["cost, 5% of decisions, a few huge"]
    judged = [log.judged(seed, (0.1,))[0] for seed in range(150)]
    assert 0.71 <= np.mean([least < promised for promised, least in judged]) <= 0.89


def test_a_good_log_is_ready_and_spends_nothing(files, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["check", "--logs", str(files[0]), "--policy", str(files[2])]) in (0, 2)
    assert "READY" in (said := capsys.readouterr().out) or "USABLE" in said
    assert not list(tmp_path.iterdir())  # not even a database


def titles(result, level):
    return {f["title"] for f in result["findings"] if f["level"] == level}


def test_many_distinct_customers_can_still_have_insufficient_independent_traffic(files, tmp_path):
    policy = load_policy(files[2])
    column = policy.columns.cluster
    assert column

    def concentrate(table):
        ids = [str(max(0, i - 9000)) for i in range(table.num_rows)]
        return replaced(table, column, ids)

    result = check_log(rewrite(files, tmp_path, concentrate), policy)
    assert result["units"] == 3000
    assert "Enough separate units" in titles(result, "bad")


def test_a_log_without_exploration_is_refused(files, tmp_path):
    logs = rewrite(files, tmp_path, lambda t: replaced(t, "propensity", [1.0] * t.num_rows))
    result = check_log(logs, load_policy(files[2]))
    assert result["level"] == "bad"
    assert "The live system tried alternatives" in titles(result, "bad")


def test_wrong_probabilities_and_silent_outcomes_are_named(files, tmp_path):
    def spoil(table):
        p = np.minimum(table["propensity"].to_numpy() * 2, 1)
        return replaced(replaced(table, "propensity", p), "complained", [0] * table.num_rows)

    result = check_log(rewrite(files, tmp_path, spoil), load_policy(files[2]))
    bad = titles(result, "bad")
    assert {"Recorded probabilities match reality", "Every outcome was seen"} <= bad


def test_a_small_log_says_how_much_is_needed(files, tmp_path):
    logs = rewrite(files, tmp_path, lambda t: t.slice(0, 1500))
    result = check_log(logs, load_policy(files[2]))
    guard = next(m for m in result["metrics"] if m["name"] == "complained")
    assert guard["decisions_needed"] > 1500
    assert result["level"] == "weak"


def test_a_log_of_the_size_it_asks_for_is_enough(tmp_path):
    def check(n):
        logs, _, path = write_demo("better", tmp_path, n)
        metrics = check_log(logs, load_policy(path))["metrics"]
        return next(m for m in metrics if m["name"] == "complained")

    small = check(1500)
    assert small["decisions_needed"] > 1500
    large = check(small["decisions_needed"])
    reach = next(d["effect"] for d in large["detectable"] if d["share"] == 0.5)
    assert reach == pytest.approx(-large["min_improvement"], rel=0.2)


def test_missing_columns_and_bad_rows_are_refused(files, tmp_path):
    policy = load_policy(files[2])
    with pytest.raises(ContractError, match="propensity"):
        check_log(rewrite(files, tmp_path, lambda t: t.drop(["propensity"])), policy)
    with pytest.raises(ContractError, match="repeats"):
        repeated = rewrite(files, tmp_path, lambda t: pa.concat_tables([t.slice(0, 5)] * 2))
        check_log(repeated, policy)


def test_the_api_checks_without_recording(files, tmp_path):
    db = tmp_path / "a.db"
    with TestClient(create_app(db), **LOCAL) as client, files[0].open("rb") as logs:
        sent = {"logs": ("l.csv", logs), "policy": ("p.toml", files[2].read_bytes())}
        done = client.post("/api/check", files=sent)
        assert done.status_code == 200, done.text
        assert json.loads(done.text)["decisions"] == 12_000
        assert client.get("/api/evaluations").json() == []
        wrong = {"logs": ("l.txt", b"x"), "policy": ("p.toml", files[2].read_bytes())}
        assert client.post("/api/check", files=wrong).status_code == 422
    assert not list((tmp_path / "a.db-uploads").iterdir())
    assert Store(db).events() == []
