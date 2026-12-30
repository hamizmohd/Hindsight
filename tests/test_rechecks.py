"""The same model, judged again on newer logs: the error it may spend, folders, and lateness."""

import json
import os
import shutil
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pyarrow.csv
import pyarrow.parquet
import pytest
from fastapi.testclient import TestClient
from test_kits import needs_node, node

from hindsight import api, approvals, models, rechecks, service
from hindsight.alerts import ACTIONS, Alerts
from hindsight.api import create_app
from hindsight.cli import main
from hindsight.config import parse_policy
from hindsight.demo import write_demo, write_newer
from hindsight.errors import ContractError
from hindsight.replay import replay
from hindsight.store import Conflict, NotFound, Store

TITLE = "Offer model v2 (better)"


@pytest.fixture(scope="session")
def files(tmp_path_factory):
    home = tmp_path_factory.mktemp("logs")
    logs, candidate, policy = write_demo("better", home / "first")
    made = {"first": (logs, candidate), "policy": policy.read_text("utf-8")}
    for name, seed, aged in (("good", 7, False), ("good2", 8, False), ("aged", 9, True)):
        made[name] = write_newer(TITLE, home / name, seed, aged)[:2]
    return made


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "a.db")


def judge(store, files, which, batch=None, actor="ana"):
    job = service.prepare(store, *files[which], files["policy"], "api", actor=actor, batch=batch)
    return job.run, service.execute(store, job)


@pytest.fixture
def series(store, files):
    first, report = judge(store, files, "first")
    assert report["verdict"] == "approve"
    return rechecks.start(store, first, "ana", folder="offers")


def again(store, files, series, which, name=None):
    return judge(store, files, which, rechecks.Batch(series["id"], name or which))


def test_mandatory_evidence_survives_recheck(store, files):
    strict = files["policy"].replace(
        "[segments]",
        '[segments]\nrequired = [{column="device", value="watch", metrics=["converted"]}]',
    )
    inputs = dict(files, policy=strict)
    first, report = judge(store, inputs, "first")
    series = rechecks.start(store, first, "ana")
    _, newer = again(store, inputs, series, "good")
    for result in (report, newer):
        assert result["verdict"] == "insufficient_evidence"
        assert "device=watch" in result["required_group_gaps"][0]


def age(store, table, days, where="1 = 1"):
    then = (datetime.now(UTC) - timedelta(days=days)).isoformat(timespec="seconds")
    with store.write() as db:
        db.execute(f"UPDATE {table} SET created_at = ? WHERE {where}", (then,))  # noqa: S608


def test_the_error_adds_up_to_what_is_allowed():
    assert sum(rechecks.share(k) for k in range(100_000)) == pytest.approx(1, abs=1e-4)
    assert rechecks.share(0) == 0.5


def test_each_check_spends_its_own_part(store, files, series):
    alpha = parse_policy(files["policy"]).statistics.effective_alpha
    for look, which in enumerate(("good", "good2")):
        run, report = again(store, files, series, which)
        assert report["verdict"] == "approve"
        assert report["confidence"] == pytest.approx(1 - 2 * alpha * rechecks.share(look))
        assert report["inputs"]["recheck"] == look
        assert store.get(run)["look"] == look
    seen = rechecks.one(store, series["id"])
    assert [c["batch"] for c in seen["checks"]] == ["good2", "good"]
    assert seen["verdict"] == "approve" and not seen["late"]
    assert store.verify()["ok"], store.verify()["message"]


def test_a_verdict_of_a_series_can_be_recomputed(store, files, series):
    again(store, files, series, "good")
    run, _ = again(store, files, series, "good2")
    record = json.loads(json.dumps(store.get(run)))
    assert replay(record, *files["good2"])["differences"] == []
    record["report"]["inputs"]["recheck"] = 0  # with more error to spend, the ranges are narrower
    assert replay(record, *files["good2"])["differences"]


def test_no_log_counts_twice(store, files, series):
    with pytest.raises(Conflict, match="first evaluation"):
        again(store, files, series, "first")
    again(store, files, series, "good")
    with pytest.raises(Conflict, match="already judged, as 'good'"):
        again(store, files, series, "good", "other name")
    with pytest.raises(Conflict, match="new name"):
        again(store, files, series, "good2", "good")
    assert len(rechecks.one(store, series["id"])["checks"]) == 1


def test_starting_over_does_not_win_back_error(store, files, series):
    again(store, files, series, "good")
    rechecks.stop(store, series["id"], "ana")
    with pytest.raises(Conflict, match="was stopped"):
        again(store, files, series, "good2")
    second = rechecks.start(store, series["evaluation_id"], "ana")
    run, _ = again(store, files, second, "good2")
    assert store.get(run)["look"] == 1
    assert store.verify()["ok"], store.verify()["message"]


def test_a_failed_check_costs_nothing(store, files, series):
    job = service.prepare(
        store, *files["good"], files["policy"], "api", batch=rechecks.Batch(series["id"], "x")
    )
    store.fail(job.run, "broken")
    run, _ = again(store, files, series, "good", "x")
    assert store.get(run)["look"] == 0


def test_what_cannot_be_repeated(store, files, series):
    first = series["evaluation_id"]
    with pytest.raises(NotFound):
        rechecks.start(store, "none", "ana")
    with pytest.raises(Conflict, match="already being checked"):
        rechecks.start(store, first, "ana")
    run, _ = again(store, files, series, "good")
    with pytest.raises(Conflict, match="re-check itself"):
        rechecks.start(store, run, "ana")
    for bad in ({"every_days": 0}, {"every_days": 366}, {"folder": "../x"}, {"folder": "A b"}):
        with pytest.raises(ContractError):
            rechecks.start(store, first, "ana", **bad)


def test_a_newer_block_holds_the_rollout(store, files, series):
    plan = {"decisions_per_unit": 3}
    good, _ = again(store, files, series, "good")
    _, report = again(store, files, series, "aged")
    assert report["verdict"] == "block"
    for run in (series["evaluation_id"], good):
        with pytest.raises(Conflict, match="re-check 'aged' blocked"):
            service.start_rollout(store, run, plan, "ana")
        assert rechecks.about(store, run)["blocked_by"]["batch"] == "aged"
    newest, _ = again(store, files, series, "good2")  # and a later approval lets it go again
    assert service.start_rollout(store, newest, plan, "ana")["state"] == "running"
    assert rechecks.about(store, series["evaluation_id"])["blocked_by"] is None


def verdict_of(store, run, verdict):
    """Another answer than the log gave, to test only what follows from it."""
    with store.write() as db:
        db.execute("UPDATE evaluations SET verdict = ? WHERE id = ?", (verdict, run))


def test_a_check_that_cannot_tell_does_not_lift_a_block(store, files, series):
    again(store, files, series, "aged")
    unsure, _ = again(store, files, series, "good")
    verdict_of(store, unsure, "insufficient_evidence")
    with pytest.raises(Conflict, match="re-check 'aged' blocked"):
        service.start_rollout(store, series["evaluation_id"], {"decisions_per_unit": 3}, "ana")
    assert rechecks.about(store, series["evaluation_id"])["blocked_by"]["batch"] == "aged"


def test_judging_the_old_log_again_does_not_lift_a_block(store, files, series):
    good, _ = again(store, files, series, "good")
    again(store, files, series, "aged")
    for which in ("first", "good"):  # the same model on a log that it already passed
        copy, report = judge(store, files, which)
        assert report["verdict"] == "approve"
        with pytest.raises(Conflict, match="re-check 'aged' blocked"):
            service.start_rollout(store, copy, {"decisions_per_unit": 3}, "ana")
    newest, _ = again(store, files, series, "good2")
    assert service.start_rollout(store, copy, {"decisions_per_unit": 3}, "ana")
    assert good != newest


def restart(store, series, evaluation=None):
    rechecks.stop(store, series["id"], "ana")
    return rechecks.start(store, evaluation or series["evaluation_id"], "ana")


def test_an_old_log_in_a_new_series_does_not_lift_a_block(store, files, series):
    good, _ = again(store, files, series, "good")
    again(store, files, series, "aged")
    second = restart(store, series)
    copy, report = again(store, files, second, "good")  # the folder still holds the old logs
    assert report["verdict"] == "approve"
    for run in (series["evaluation_id"], good, copy):
        with pytest.raises(Conflict, match="re-check 'aged' blocked"):
            service.start_rollout(store, run, {"decisions_per_unit": 3}, "ana")
    again(store, files, second, "good2")
    assert service.start_rollout(store, copy, {"decisions_per_unit": 3}, "ana")


def test_an_old_log_in_a_new_series_does_not_block_again(store, files, series):
    again(store, files, series, "aged")
    again(store, files, series, "good2")
    _, report = again(store, files, restart(store, series), "aged")
    assert report["verdict"] == "block"
    first = series["evaluation_id"]
    assert service.start_rollout(store, first, {"decisions_per_unit": 3}, "ana")


def test_a_block_counts_in_every_series_of_the_model(store, files, series):
    again(store, files, series, "good")
    by_hand, _ = judge(store, files, "good")
    again(store, files, restart(store, series, by_hand), "aged")
    for run in (series["evaluation_id"], by_hand):
        with pytest.raises(Conflict, match="re-check 'aged' blocked"):
            service.start_rollout(store, run, {"decisions_per_unit": 3}, "ana")


@pytest.fixture
def exported_again(files, tmp_path):
    """The old log with the same probabilities, saved in another format."""
    logs, candidate = files["good"]
    other = tmp_path / "candidate.parquet"
    pyarrow.parquet.write_table(pyarrow.csv.read_csv(candidate), other)
    return {**files, "good": (logs, other)}


def test_an_old_log_with_a_new_candidate_file_does_not_lift_a_block(
    store, files, series, exported_again
):
    again(store, files, series, "good")
    again(store, files, series, "aged")
    second = restart(store, series)
    copy, report = again(store, exported_again, second, "good")
    assert report["verdict"] == "approve"
    for run in (series["evaluation_id"], copy):
        with pytest.raises(Conflict, match="re-check 'aged' blocked"):
            service.start_rollout(store, run, {"decisions_per_unit": 3}, "ana")
    seen = rechecks.one(store, second["id"])  # what the page of the model shows
    assert (seen["verdict"], seen["blocked_by"]["batch"]) == ("approve", "aged")
    assert models.story(store, "default", TITLE)["blocked_by"]["batch"] == "aged"
    again(store, files, second, "good2")
    assert rechecks.one(store, second["id"])["blocked_by"] is None
    assert models.story(store, "default", TITLE)["blocked_by"] is None
    assert service.start_rollout(store, copy, {"decisions_per_unit": 3}, "ana")


def test_a_copy_without_a_verdict_can_be_looked_at(store, files, series):
    again(store, files, series, "aged")
    job = service.prepare(store, *files["aged"], files["policy"], "api")
    assert rechecks.about(store, job.run)["blocked_by"]["batch"] == "aged"
    store.fail(job.run, "broken")
    assert rechecks.about(store, job.run)["blocked_by"]["batch"] == "aged"


STATIC = Path(rechecks.__file__).parent / "static"


@needs_node
def test_the_page_does_not_call_a_blocked_model_fine(tmp_path):
    program = tmp_path / "page.mjs"
    program.write_text(
        "import { standing } from './rechecks.js';\n"
        "const c = { verdict: 'approve', checks: [], problems: [] };\n"
        "const blocked = { ...c, blocked_by: { batch: 'aged' } };\n"
        "const unsure = { ...blocked, verdict: 'insufficient_evidence' };\n"
        "console.log(JSON.stringify([c, blocked, unsure].map((s) => standing(s)[1])));\n",
        encoding="utf-8",
    )
    for name in STATIC.glob("*.js"):  # Node reads them as modules only next to such a file
        shutil.copy(name, tmp_path)
    (tmp_path / "package.json").write_text('{"type": "module"}')
    fine, *others = json.loads(node(program))
    assert fine == "Still passes on newer logs" and others == ["Still blocked"] * 2


PLAN = {"decisions_per_unit": 3, "stages": [0.5]}
AFTER_HARM = "rolled back on live traffic"


def roll_out(store, run):
    return service.start_rollout(store, run, PLAN, "ana")["id"]


def harm(store, rollout):
    def arm(complained):
        return {"count": 5000, "total": [1000.0, complained], "total_squares": [1000.0, complained]}

    seen = service.observe(store, rollout, "harm", arm(2000.0), arm(100.0), "ana")
    assert seen["state"] == "rolled_back"


def refused_after_harm(store, run):
    with pytest.raises(Conflict, match=AFTER_HARM):
        roll_out(store, run)
    return rechecks.about(store, run)["rolled_back"]


def test_a_model_that_did_harm_needs_a_newer_log(store, files):
    first, _ = judge(store, files, "first")
    before, _ = judge(store, files, "first")  # the same log and model, judged before the harm
    assert rechecks.about(store, before)["rolled_back"] is None
    rollout = roll_out(store, first)
    harm(store, rollout)
    after, report = judge(store, files, "first")
    assert report["verdict"] == "approve"
    for run in (before, after):
        assert refused_after_harm(store, run)["id"] == rollout
    newer, _ = judge(store, files, "good")
    assert rechecks.about(store, newer)["rolled_back"] is None
    assert roll_out(store, newer)
    assert store.verify()["ok"], store.verify()["message"]


def test_harm_counts_for_every_log_of_the_series(store, files, series):
    good, _ = again(store, files, series, "good")
    harm(store, roll_out(store, good))
    for run in (series["evaluation_id"], judge(store, files, "good")[0]):
        refused_after_harm(store, run)
    newest, _ = again(store, files, series, "good2")
    assert roll_out(store, newest)


def test_a_log_from_before_the_harm_is_not_newer(store, files, series):
    rollout = roll_out(store, series["evaluation_id"])
    good, _ = again(store, files, series, "good")  # approved while the model still seemed fine
    harm(store, rollout)
    refused_after_harm(store, good)
    refused_after_harm(store, judge(store, files, "good")[0])


def test_a_new_candidate_file_does_not_make_the_log_newer(store, files, series, exported_again):
    good, _ = again(store, files, series, "good")
    harm(store, roll_out(store, good))
    copy, report = again(store, exported_again, restart(store, series), "good")
    assert report["verdict"] == "approve"
    refused_after_harm(store, copy)


def test_harm_after_the_newest_approval_counts_again(store, files, series):
    harm(store, roll_out(store, series["evaluation_id"]))
    good, _ = again(store, files, series, "good")
    harm(store, roll_out(store, good))
    refused_after_harm(store, judge(store, files, "good")[0])


def test_only_harm_asks_for_a_newer_log(store, files, tmp_path):
    first, _ = judge(store, files, "first")
    service.abort(store, roll_out(store, first), "the router was wrong", "ana")
    second, _ = judge(store, files, "first")  # a person stopped it, not the results
    harm(store, roll_out(store, second))
    # Another model on the same log is not the one that did harm.
    logs, candidate = files["first"]
    rows = candidate.read_text("utf-8").splitlines()
    cells = rows[1].split(",")
    cells[-1], cells[-2] = cells[-2], cells[-1]
    other = tmp_path / "other.csv"
    other.write_text("\n".join([rows[0], ",".join(cells), *rows[2:]]) + "\n", "utf-8")
    job = service.prepare(store, logs, other, files["policy"], "api", actor="ana")
    assert service.execute(store, job)["verdict"] == "approve"
    assert roll_out(store, job.run)


def test_a_confirmed_model_asks_for_no_new_approval(store, files, series):
    with store.write() as db:
        db.execute("UPDATE projects SET approvals_needed = 1")
    again(store, files, series, "good")
    assert [w["id"] for w in approvals.waiting(store, "ben")] == [series["evaluation_id"]]


def test_silence_is_said_once(store, files, series):
    long_ago = datetime.now(UTC) - timedelta(days=30)
    age(store, "rechecks", 7.5)
    rechecks.watch(store, long_ago)
    assert not rechecks.one(store, series["id"])["late"]  # a day of grace
    age(store, "rechecks", 8.5)
    rechecks.watch(store, datetime.now(UTC))  # the server has only just started
    assert not rechecks.one(store, series["id"])["late"]
    for _ in range(2):
        rechecks.watch(store, long_ago)
    assert rechecks.one(store, series["id"])["late"]
    late = [e for e in store.events() if e["action"] == "recheck.late"]
    assert len(late) == 1 and "one every 7 days" in late[0]["detail"]["reason"]
    assert store.verify()["ok"], store.verify()["message"]
    again(store, files, series, "good")
    assert not rechecks.one(store, series["id"])["late"]
    assert store.verify()["ok"], store.verify()["message"]
    rechecks.stop(store, series["id"], "ana")
    age(store, "evaluations", 90)
    rechecks.watch(store, long_ago)
    assert not rechecks.one(store, series["id"])["late"]


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ("UPDATE rechecks SET every_days = 300", "differs from its record"),
        ("UPDATE rechecks SET stopped_at = 'x'", "differs from its record"),
        ("UPDATE rechecks SET late = 1", "differs from its record"),
        ("UPDATE evaluations SET look = 5 WHERE look = 0", "altered look"),
        ("UPDATE evaluations SET recheck_id = 'x' WHERE look IS NULL", "without a record"),
        ("DELETE FROM recheck_batches; DELETE FROM rechecks", "was removed"),
    ],
)
def test_tampering_shows(store, files, series, change, said):
    again(store, files, series, "good")
    with store.write() as db:
        for statement in change.split(";"):
            db.execute(statement)
    assert said in store.verify_events()["message"]


def test_alerts_say_that_it_was_again(store, files, series):
    again(store, files, series, "aged")
    rechecks.refuse(store, rechecks.Batch(series["id"], "x"), "secret customer data")
    age(store, "rechecks", 90)
    age(store, "evaluations", 90)
    rechecks.watch(store, datetime.now(UTC) - timedelta(days=1))
    texts = [Alerts._message(e)["text"] for e in store.alert_events(0, ACTIONS)[0]]
    assert "was approved" in texts[0]
    assert "checked again and is now blocked" in texts[1]
    assert "the new log is not usable" in texts[2] and "secret" not in texts[2]
    assert "got no new log" in texts[3] and TITLE in texts[3]


# The folder


def put(files, which, place):
    place.mkdir(parents=True)
    for path in files[which]:
        shutil.copy(path, place)
    return place


def test_which_folders_count(store, files, series, tmp_path):
    root = tmp_path / "in"
    home = root / "offers"
    assert list(rechecks.arrived(store, root)) == []
    put(files, "good", home / "week-1")
    for ignored in (".week", "_week", "week.tmp", "week.PART"):
        put(files, "good", home / ignored)
    put(files, "good", root / "other" / "week-1")
    (home / "week-2").mkdir()
    shutil.copy(files["good"][0], home / "week-2")  # the candidate file is still missing
    (home / "notes.txt").write_text("hello")
    (found,) = rechecks.arrived(store, root)
    assert found.batch.name == "week-1" and set(found.files) == {"logs", "candidate"}
    (home / "week-1" / "logs.parquet").write_bytes(b"")
    (found,) = rechecks.arrived(store, root)
    assert "two files called 'logs'" in found.problem


def test_no_way_out_of_the_folder(store, files, series, tmp_path):
    place = put(files, "good", tmp_path / "in" / "offers" / "week-1")
    outside = shutil.copy(files["good"][0], tmp_path / "secret.csv")
    (place / "logs.csv").unlink()
    try:
        os.symlink(outside, place / "logs.csv")
    except OSError:
        pytest.skip("this account may not make links")
    (found,) = rechecks.arrived(store, tmp_path / "in")
    assert "outside" in found.problem


def wait_for(check, seconds=40):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if found := check():
            return found
        time.sleep(0.1)
    raise AssertionError("it did not happen in time")


def test_the_server_judges_what_arrives(store, files, series, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "INBOX_SECONDS", 0.2)
    root = tmp_path / "in"
    app = create_app(tmp_path / "a.db", inbox=root)
    root.mkdir()
    with TestClient(app, base_url="http://localhost") as client:
        here = f"/api/rechecks/{series['id']}"

        def done(n):
            seen = client.get(here).json()
            ready = [c for c in seen["checks"] if c["verdict"]]
            return seen if len(ready) == n else None

        place = put(files, "good", root / "offers" / "week-1")
        put(files, "aged", root / "offers" / "week-2")
        seen = wait_for(lambda: done(2))
        assert [(c["batch"], c["verdict"]) for c in seen["checks"]] == [
            ("week-2", "block"),
            ("week-1", "approve"),
        ]
        assert sorted(p.name for p in place.iterdir()) == ["candidate.csv", "logs.csv"]
        bad = root / "offers" / "week-3"
        bad.mkdir()
        (bad / "logs.csv").write_text("a,b\n1,2\n")
        (bad / "candidate.csv").write_text("a\n1\n")
        seen = wait_for(lambda: (s := client.get(here).json())["problems"] and s)
        assert seen["problems"][0]["batch"] == "week-3"
        time.sleep(1)  # the same broken files are not refused again and again
        refused = [e for e in store.events() if e["action"] == "recheck.refused"]
        assert len(refused) == 1
        for path in files["good2"]:
            shutil.copy(path, bad)
        assert wait_for(lambda: done(3))["problems"] == []
    assert store.verify()["ok"], store.verify()["message"]
    assert {e["actor"] for e in store.recent()} == {"ana", "system"}


def test_a_stopped_server_reads_the_log_again(store, files, series, tmp_path):
    put(files, "good", tmp_path / "offers" / "week-1")
    (new,) = rechecks.arrived(store, tmp_path)
    service.prepare(store, *files["good"], files["policy"], "api", batch=new.batch)
    assert list(rechecks.arrived(store, tmp_path)) == []
    store.join()
    store.fail_interrupted()
    assert [a.batch for a in rechecks.arrived(store, tmp_path)] == [new.batch]


# Over the network


def test_sending_a_log(store, files, series, tmp_path):
    with TestClient(create_app(tmp_path / "a.db"), base_url="http://localhost") as client:
        here = f"/api/rechecks/{series['id']}"

        def send(which, **form):
            logs, candidate = files[which]
            with logs.open("rb") as a, candidate.open("rb") as b:
                parts = {"logs": ("l.csv", a), "candidate": ("c.csv", b)}
                return client.post(f"{here}/logs", files=parts, data=form)

        assert send("good", batch="june").status_code == 202
        seen = wait_for(lambda: (s := client.get(here).json())["verdict"] and s)
        assert seen["checks"][0]["batch"] == "june"
        assert send("good").status_code == 409
        assert send("good2", bach="x").status_code == 422
        assert send("good2", batch="\n").status_code == 422
        assert client.post(f"{here}/simulate", json={"effect": "good"}).status_code == 409
        given = {"evaluation_id": series["evaluation_id"], "folder": "x"}
        assert "HINDSIGHT_INBOX" in client.post("/api/rechecks", json=given).json()["detail"]
        assert client.post(f"{here}/stop").json()["stopped_at"]
        assert send("good2").status_code == 409
        del given["folder"]
        assert client.post("/api/rechecks", json=given).status_code == 201
        assert len(client.get("/api/rechecks").json()) == 2
        assert len(client.get("/api/rechecks?active=true").json()) == 1
        page = client.get("/api/models/default", params={"name": TITLE}).json()
        assert len(page["rechecks"]) == 2
        assert "recheck.started" in {e["action"] for e in page["timeline"]}


def test_a_demo_can_age(tmp_path, monkeypatch):
    # A few good logs in a hundred are refused by chance, so these must not be random ones.
    seeds = iter(range(9))
    monkeypatch.setattr("hindsight.api.secrets.randbelow", lambda _: next(seeds))
    with TestClient(create_app(tmp_path / "a.db"), base_url="http://localhost") as client:
        run = client.post("/api/demo/better").json()["id"]
        wait_for(lambda: client.get(f"/api/evaluations/{run}").json()["status"] == "done")
        made = client.post("/api/rechecks", json={"evaluation_id": run}).json()
        here = f"/api/rechecks/{made['id']}"
        for n, (effect, verdict) in enumerate((("good", "approve"), ("harmful", "block")), 1):
            assert client.post(f"{here}/simulate", json={"effect": effect}).status_code == 202
            seen = wait_for(
                lambda n=n: (
                    (s := client.get(here).json())
                    and sum(bool(c["verdict"]) for c in s["checks"]) == n
                    and s
                )
            )
            assert seen["verdict"] == verdict
        about = client.get(f"/api/evaluations/{run}").json()["rechecks"]
        assert about["active"] and about["blocked_by"]["id"] == seen["checks"][0]["id"]


def test_the_command_line(store, files, series, tmp_path, capsys):
    db = ["--db", str(tmp_path / "a.db")]

    def run(*words):
        code = main(["recheck", *map(str, words), *db])
        return code, capsys.readouterr()

    logs, candidate = files["aged"]
    given = ("--logs", logs, "--candidate", candidate, "--batch", "june")
    assert run("judge", series["id"], *given)[0] == 1
    assert "already judged" in run("judge", series["id"], *given)[1].err
    assert "1 checks  block" in run("list")[1].out
    assert run("stop", series["id"])[0] == 0
    code, said = run("start", series["evaluation_id"], "--every", "30")
    assert code == 0 and "every 30 days" in said.out
    assert run("judge", "none", *given)[0] == 3
