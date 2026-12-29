"""One test per finding of the expert review. Each failed before its fix."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta

import numpy as np
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq
import pytest
import tamper
import test_rollout_api
from fastapi.testclient import TestClient
from test_rollout_api import BASE, PLAN, app, approved, arm, observation, start

from hindsight import api, approvals, audit, following, people, service
from hindsight.api import create_app
from hindsight.auth import create_key
from hindsight.bounds import SAFE
from hindsight.config import parse_policy
from hindsight.data import log_fingerprint
from hindsight.database import _TABLES
from hindsight.demo import write_demo
from hindsight.errors import ContractError
from hindsight.majority import Majority
from hindsight.rollout import ArmTotals, LiveMetric, RolloutPlan, StageTotals, decide
from hindsight.sdk import write_candidate
from hindsight.sso import Identity
from hindsight.store import Conflict, DatabaseInUse, Store, add_event

__all__ = ["app"]


# Statistics


def test_limits_per_decision_are_converted_to_the_live_unit(app):
    _, store = app
    run = approved(store, cluster="user_id")
    unsaid = {k: v for k, v in PLAN.items() if k != "decisions_per_unit"}
    with pytest.raises(ContractError, match=r"decisions_per_unit.*log it was 5"):
        service.start_rollout(store, run, unsaid, "x")
    with pytest.raises(ContractError, match="decisions_per_unit"):  # also without a cluster column
        service.start_rollout(store, approved(store, name="alone"), unsaid, "x")
    for bad in (0, 0.5, -1, True, "5", 21):
        with pytest.raises(ContractError, match="decisions_per_unit"):
            service.start_rollout(store, run, {**PLAN, "decisions_per_unit": bad}, "x")
    made = service.start_rollout(store, run, {**PLAN, "decisions_per_unit": 5}, "x")
    assert [m["min_improvement"] for m in made["metrics"]] == [0, pytest.approx(-0.05)]
    assert made["metrics"][1]["min_improvement_per_decision"] == -0.01


def test_a_plan_without_decisions_per_unit_uses_what_the_log_shows(app, monkeypatch):
    # With a limit of 0 the plan need not say it. Up to 2.9.0 the rollout then took it for 1, and
    # did not expect a user to fail several times.
    _, store = app
    monkeypatch.setattr(
        test_rollout_api, "METRICS", [("complained", "primary", "decrease", 0.0, 0.03)]
    )
    monkeypatch.setattr(service, "scales_of", lambda report: {"complained": "rate"})
    run = approved(store, cluster="user_id")
    unsaid = {k: v for k, v in PLAN.items() if k != "decisions_per_unit"}
    made = service.start_rollout(store, run, unsaid, "x")
    assert made["metrics"][0]["events_per_unit"] == 5
    assert made["metrics"][0]["min_improvement"] == 0
    # Without a column for users the log cannot tell, so somebody has to.
    alone = approved(store, name="alone")
    with pytest.raises(ContractError, match=r"no column for users.*decisions_per_unit"):
        service.start_rollout(store, alone, unsaid, "x")
    made = service.start_rollout(store, alone, {**PLAN, "decisions_per_unit": 1}, "x")
    assert made["metrics"][0]["events_per_unit"] == 1


@pytest.mark.parametrize(
    ("busy", "said", "expected"), [(25.7, 2, 25.7), (25.7, 4, 51.4), (2.4, 2, 2), (None, 2, 2)]
)
def test_a_few_busy_users_count_in_a_rollout(busy, said, expected):
    seen = {"decisions": 2_000, "independent_units": 1_000, "busy_unit": busy}
    report = {"diagnostics": seen, "policy": {"columns": {"cluster": "user_id"}}}
    assert service._events_per_unit(said, report) == pytest.approx(expected)


def test_a_split_mismatch_can_never_be_diluted(app):
    client, store = app
    url = f"/api/rollouts/{start(client, store)['id']}"

    def send(key, candidate, control):
        body = observation(key, arm(candidate), arm(control))
        return client.post(f"{url}/observations", json=body).json()["decision"]

    assert send("bad", 400, 800)["split_mismatch"]
    for i in range(6):
        latest = send(f"clean{i}", 2000, 8000)
    assert latest["action"] == "hold" and latest["split_mismatch"]
    assert "earlier" in latest["reason"]
    assert client.post(f"{url}/advance").status_code == 409


def test_yes_no_metrics_that_should_fall_need_events_too():
    history = [StageTotals(0.5, ArmTotals(400, (0,), (0,)), ArmTotals(400, (5,), (5,)))]
    plan = RolloutPlan(stages=(0.5,), min_units_per_stage=100, alpha=0.25)
    down = decide(plan, [LiveMetric("complaints", -1.0, -0.5)], history)
    assert down.metrics[0].outcome == "uncertain"


def test_two_stray_values_do_not_make_a_dead_metric_look_observed():
    dead = np.zeros((10_000, 1))
    dead[17], dead[4242] = -3, 8
    count = Majority(1)
    for part in np.array_split(dead, 7):
        count.add(part)
    assert count.value[0] == 0
    assert count.others()[0] <= 10
    alive = Majority(1)
    alive.add(np.random.default_rng(0).normal(size=(1000, 1)))
    assert alive.others()[0] >= 499


def test_majority_never_overstates_the_informative_rows():
    rng = np.random.default_rng(3)
    for _ in range(200):
        values = rng.choice([0.0, 1.0, 2.0], size=(60, 1), p=rng.dirichlet([1, 1, 1]))
        count = Majority(1)
        for part in np.array_split(values, rng.integers(1, 9)):
            count.add(part)
        most = max(np.unique(values, return_counts=True)[1])
        truth = 60 - most
        assert truth / 2 <= count.others()[0] <= truth


def test_reordering_or_converting_a_log_keeps_its_identity(tmp_path):
    logs, _, policy_file = write_demo("better", tmp_path, 3000)
    policy = parse_policy(policy_file.read_text(encoding="utf-8"))
    table = pq.read_table(logs) if logs.suffix == ".parquet" else pa_csv.read_csv(logs)
    order = np.random.default_rng(1).permutation(len(table))
    pq.write_table(table.take(pa.array(order)), tmp_path / "shuffled.parquet")
    pa_csv.write_csv(table, tmp_path / "copy.csv")
    pq.write_table(table.slice(1), tmp_path / "other.parquet")
    original = log_fingerprint(logs, policy)
    assert log_fingerprint(tmp_path / "shuffled.parquet", policy) == original
    assert log_fingerprint(tmp_path / "copy.csv", policy) == original
    assert log_fingerprint(tmp_path / "other.parquet", policy) != original


# Security


def test_a_local_proxy_does_not_make_visitors_local(tmp_path):
    with TestClient(create_app(tmp_path / "a.db"), base_url=BASE) as client:
        assert client.get("/api/projects").status_code == 200
        for name in ("X-Forwarded-For", "Forwarded", "X-Forwarded-Host"):
            assert client.get("/api/projects", headers={name: "9.9.9.9"}).status_code == 401


def test_a_viewer_is_refused_before_an_upload_is_read(tmp_path):
    store = Store(tmp_path / "a.db")
    secret = create_key(store, "reader", "viewer", "x")["secret"]
    with TestClient(create_app(tmp_path / "a.db", token="t" * 32), base_url=BASE) as client:
        headers = {"Authorization": f"Bearer {secret}"}
        sent = client.post("/api/evaluations", content=b"not a form", headers=headers)
        assert sent.status_code == 403


def test_a_stalled_upload_is_dropped(tmp_path, monkeypatch):
    import asyncio

    monkeypatch.setattr(api, "BODY_IDLE", 0.05)
    app = create_app(tmp_path / "a.db")
    sent = []

    async def receive():
        await asyncio.sleep(60)

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/projects",
        "raw_path": b"/api/projects",
        "query_string": b"",
        "headers": [(b"host", b"localhost"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1),
        "server": ("localhost", 80),
        "scheme": "http",
        "http_version": "1.1",
        "root_path": "",
    }
    asyncio.run(asyncio.wait_for(app(scope, receive, send), 10))
    assert sent[0]["status"] == 408


def test_huge_texts_are_refused(tmp_path):
    logs, _, policy_file = write_demo("better", tmp_path, 3000)
    table = pq.read_table(logs) if logs.suffix == ".parquet" else pa_csv.read_csv(logs)
    policy = parse_policy(policy_file.read_text(encoding="utf-8"))
    i = table.column_names.index(policy.columns.id)
    bomb = tmp_path / "bomb.parquet"
    pq.write_table(table.set_column(i, policy.columns.id, pa.array(["x" * 5000] * 3000)), bomb)
    with pytest.raises(ContractError, match="over 1000 bytes"):
        log_fingerprint(bomb, policy)


EDITS = {
    "fingerprint": "UPDATE evaluations SET logs_fingerprint = 'new'",
    "unfinished run closed": "UPDATE evaluations SET status = 'failed' WHERE status = 'running'",
    "unfinished run called done": "UPDATE evaluations SET status = 'done' WHERE status = 'running'",
    "origin": "UPDATE evaluations SET origin = 'demo'",
    "policy": "UPDATE evaluations SET policy_toml = 'x'",
    "actor": "UPDATE evaluations SET actor = 'someone'",
    "main result": "UPDATE evaluations SET primary_metric = replace(primary_metric, '0.01', '9')",
    "project": "UPDATE projects SET name = 'x' WHERE slug = 'web'",
    "derived": "DELETE FROM derived_logs",
    "decision": "UPDATE rollouts SET decision = replace(decision, 'hold', 'advance')",
    "history": "UPDATE rollout_history SET share = 0.9",
    "history gone": "DELETE FROM rollout_history",
    "verdict": "UPDATE evaluations SET verdict = 'approve' WHERE verdict = 'block'",
    "report": "UPDATE evaluations SET report = replace(report, '0.2', '0.9')",
    "forged": "INSERT INTO evaluations (id, created_at, origin, name, logs_sha256, "
    "logs_fingerprint, candidate_sha256, policy_toml, rules_id, status, verdict, report) "
    "VALUES ('f', '', 'api', 'f', '', '', '', '', '', 'done', 'approve', '{}')",
    "deleted run": "DELETE FROM evaluations WHERE verdict = 'block'",
    "key role": "UPDATE keys SET role = 'admin'",
    "key restored": "UPDATE keys SET revoked_at = NULL",
    "rollout state": "UPDATE rollouts SET state = 'completed'",
    "rollout plan": "UPDATE rollouts SET plan = replace(plan, '100', '2')",
    "rollout limits": "UPDATE rollouts SET metrics = replace(metrics, '-0.01', '-0.5')",
    "rollout totals": "UPDATE rollouts SET totals = replace(totals, '200', '201')",
    "key secret": "UPDATE keys SET secret_sha256 = 'x' WHERE name = 'ana'",
    "key kind": "UPDATE keys SET kind = 'person' WHERE name = 'ci'",
    "bounds": "UPDATE projects SET rollout_bounds = replace(rollout_bounds, '500', '2')",
    "bounds of an approval": "UPDATE approvals SET bounds = NULL",
    "observation gone": "DELETE FROM observations",
    "observation changed": "UPDATE observations SET body_sha256 = 'x'",
    "observation added": "INSERT INTO observations (rollout_id, key, body_sha256, at) "
    "SELECT id, 'b', 'x', '' FROM rollouts",
    "fallbacks at 0": "UPDATE fallbacks SET answered = 0, recent_answered = 0",
    "recent fallbacks at 0": "UPDATE fallbacks SET recent_answered = 0",
    "fallbacks gone": "DELETE FROM fallbacks",
    "rollout name": "UPDATE rollouts SET name = 'x'",
    "evaluation time": "UPDATE evaluations SET created_at = '2020-01-01T00:00:00+00:00'",
}


@pytest.mark.parametrize("edit", EDITS)
def test_verify_notices_edited_state(app, edit):
    client, store = app
    made = start(client, store)
    said = following.Report("a" * 32, "running", 0.2, 100, 40, 0, 60.0, fallbacks=2)
    service.report_router(store, made["id"], said, "edge")
    sent = client.post(f"/api/rollouts/{made['id']}/observations", json=observation("a"))
    assert sent.status_code == 200
    for name, kind in (("ana", "person"), ("ben", "person"), ("ci", "service")):
        create_key(store, name, "submitter", "x", kind)
    store.set_approvals("default", 1, "x")
    store.set_bounds("default", SAFE, "x")
    approvals.approve(store, approved(store, name="waiting"), "ana")
    client.post(f"/api/rollouts/{made['id']}/advance")
    approved(store, "block", name="blocked")
    store.add_project("web", "Web", "x")
    store.derive("part", "whole", "x")
    store.begin(
        origin="cli",
        name="open",
        logs_sha="s",
        fingerprint="open",
        candidate_sha="c",
        policy_toml="",
        rules="r",
    )
    key = create_key(store, "reader", "viewer", "x")
    store.revoke_key(key["id"], "x", bootstrap=True)
    assert store.verify_events()["ok"], store.verify_events()["message"]
    assert tamper.edit(store, EDITS[edit])
    result = store.verify_events()
    assert not result["ok"] and "does not match" in result["message"]


def test_what_was_reported_before_the_upgrade_is_sealed_too(app):
    """Events said only the key of an observation before 2.10, not what it held."""
    client, store = app
    made = start(client, store)
    url = f"/api/rollouts/{made['id']}/observations"
    assert client.post(url, json=observation("a")).status_code == 200
    with store.read() as db:
        (event,) = db.execute(
            "SELECT seq, detail FROM events WHERE action = 'rollout.observed'"
        ).fetchall()
    older = json.loads(event["detail"])
    older.pop("body_sha256")
    names = "events_no_change ON events" if is_postgres(store) else "events_no_update"
    tamper.edit(
        store,
        f"DROP TRIGGER {names}",
        ("UPDATE events SET detail = ? WHERE seq = ?", json.dumps(older), event["seq"]),
    )
    with store.write() as db:
        assert "from before version 2.10" in audit.state_problem(db)
        add_event(db, "system", "database.sealed", "database", audit.seal_older(db))
        assert audit.state_problem(db) is None
        db.execute("UPDATE observations SET body_sha256 = 'x'")
        assert "altered observation key" in audit.state_problem(db)


def is_postgres(store):
    return type(store.engine).__name__ == "Postgres"


def test_an_edited_verdict_cannot_start_a_rollout(app):
    _, store = app
    run = approved(store, "block")
    tamper.edit(store, "UPDATE evaluations SET verdict = 'approve'")
    with pytest.raises(Conflict, match="different verdict"):
        service.start_rollout(store, run, PLAN, "x")


# API


def test_bad_requests_get_clear_refusals(app):
    client, store = app
    url = f"/api/rollouts/{start(client, store)['id']}/observations"
    body = observation("k")
    long = {**body, "candidate": {**arm(200), "total": [0] * 50_000}}
    for sent in (long, {**body, "candidate": {**arm(200), "total": ["1", True]}}):
        answer = client.post(url, json=sent)
        assert answer.status_code == 422 and len(answer.text) < 2000
    bad = client.post("/api/projects", content=b'{"slug": "a", "name": "\\ud800"}')
    assert bad.status_code == 422
    assert client.post(url, content=b'{"key": "\\ud800"}').status_code == 422
    run = approved(store, name="other")
    for plan in ({"min_units_per_stage": 10**30}, {"stages": [1e-9, 0.5]}):
        answer = client.post("/api/rollouts", json={"evaluation_id": run, "plan": plan})
        assert answer.status_code == 422
    assert len(client.get("/api/rollouts?limit=1").json()) == 1
    assert client.get("/api/rollouts?offset=1").json() == []


def test_deeply_nested_policy_is_refused():
    with pytest.raises(ContractError):
        parse_policy("a = " + "[" * 20_000)


def test_misspelt_form_fields_and_bad_recent_files_are_refused(app, tmp_path):
    client, store = app
    files = write_demo("better", tmp_path / "in", 3000)
    names = ("logs", "candidate", "policy")
    upload = {k: (p.name, p.read_bytes()) for k, p in zip(names, files, strict=True)}
    sent = client.post("/api/evaluations", files=upload, data={"projct": "web"})
    assert sent.status_code == 422 and "projct" in sent.text
    recent = {**upload, "recent": ("recent.csv", b"a,b\n1,2\n")}
    sent = client.post("/api/evaluations", files=recent)
    assert sent.status_code == 422 and "missing columns" in sent.text
    assert store.recent() == []


# Database


@pytest.mark.sqlite
def test_an_old_file_is_not_upgraded_under_a_running_server(tmp_path):
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    for statement in _TABLES:
        db.execute(statement)
    insert = (
        "INSERT INTO evaluations (id, created_at, origin, name, logs_sha256, logs_fingerprint, "
        "candidate_sha256, policy_toml, rules_id, status, verdict, report) "
        "VALUES (?, '', 'api', 'n', '', '', '', '', '', 'done', 'approve', ?)"
    )
    db.executemany(insert, [("good", '{"metrics": []}'), ("cut", '{"metr')])
    db.commit()
    db.close()
    lock = sqlite3.connect(f"{path}-server", isolation_level=None)
    lock.execute("BEGIN EXCLUSIVE")
    with pytest.raises(DatabaseInUse):
        Store(path)
    lock.close()
    store = Store(path)  # an unreadable report does not block the rest
    assert len(store.recent()) == 2
    assert store.verify_events()["ok"]


def test_an_abandoned_run_gives_its_budget_slot_back(tmp_path):
    store = Store(tmp_path / "a.db")
    given = {"origin": "cli", "name": "n", "logs_sha": "s", "fingerprint": "f"}
    given |= {"policy_toml": "", "rules": "r"}
    earlier = (datetime.now(UTC) - timedelta(hours=20)).isoformat(timespec="seconds")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("hindsight.store.now", lambda: earlier)
        run = store.begin(candidate_sha="killed", **given)[0]
    assert store.begin(candidate_sha="b", **given)[1] == 1
    with pytest.MonkeyPatch.context() as patch:  # as if some hours had passed
        patch.setattr("hindsight.store.ABANDONED", timedelta(hours=10))
        assert store.begin(candidate_sha="c", **given)[1] == 1  # only "b" still counts
    assert store.get(run)["status"] == "failed"
    assert store.verify_events()["ok"]


def test_the_rollout_list_leaves_out_the_history(app):
    client, store = app
    made = start(client, store)
    client.post(f"/api/rollouts/{made['id']}/observations", json=observation("a"))
    assert "history" not in client.get("/api/rollouts").json()[0]
    assert len(client.get(f"/api/rollouts/{made['id']}").json()["history"]) == 1


def test_the_api_description_names_sign_in_and_errors(app):
    client, _ = app
    described = client.get("/openapi.json").json()
    assert "HTTPBearer" in described["components"]["securitySchemes"]
    start_rollout = described["paths"]["/api/rollouts"]["post"]
    assert start_rollout["security"] and {"401", "409", "422"} <= set(start_rollout["responses"])


# Second round


def test_an_edited_decision_cannot_move_traffic(app):
    client, store = app
    url = f"/api/rollouts/{start(client, store)['id']}"
    client.post(f"{url}/observations", json=observation("a", arm(10), arm(40)))
    with store.write() as db:
        db.execute("UPDATE rollouts SET decision = replace(decision, 'hold', 'advance')")
    for path, body in (("advance", None), ("observations", observation("b"))):
        answer = client.post(f"{url}/{path}", json=body)
        assert answer.status_code == 409 and "audit trail" in answer.text


def test_the_held_out_half_keeps_the_budget_of_its_log(tmp_path):
    store = Store(tmp_path / "a.db")
    logs, candidate, policy_file = write_demo("better", tmp_path / "in", 6000)
    text = policy_file.read_text(encoding="utf-8")
    table = pq.read_table(logs) if logs.suffix == ".parquet" else pa_csv.read_csv(logs)
    other = pa_csv.read_csv(candidate)
    pa_csv.write_csv(table.slice(0, 3000), tmp_path / "half.csv")
    pa_csv.write_csv(other.slice(0, 3000), tmp_path / "half_candidate.csv")
    half = tmp_path / "half.csv", tmp_path / "half_candidate.csv"
    service.prepare(store, logs, candidate, text, "cli")
    service.prepare(store, *half, text, "improve", parent=logs)
    loosened = text.replace("min_improvement = 0.0", "min_improvement = -0.05", 1)
    assert loosened != text
    direct = service.prepare(store, *half, loosened, "cli")
    assert not direct.same_rules and direct.previous_candidates == 1


def test_a_log_saved_in_32_bits_is_the_same_log(tmp_path):
    logs, _, policy_file = write_demo("better", tmp_path, 3000)
    policy = parse_policy(policy_file.read_text(encoding="utf-8"))
    table = pa_csv.read_csv(logs)
    i = table.column_names.index("propensity")
    small = table.set_column(i, "propensity", table["propensity"].cast(pa.float32()))
    pq.write_table(small, tmp_path / "small.parquet")
    pa_csv.write_csv(small, tmp_path / "small.csv")
    names = (logs, tmp_path / "small.parquet", tmp_path / "small.csv")
    assert len({log_fingerprint(p, policy) for p in names}) == 1


def test_every_kind_of_text_column_is_capped(tmp_path):
    logs, _, policy_file = write_demo("better", tmp_path, 3000)
    policy = parse_policy(policy_file.read_text(encoding="utf-8"))
    table = pa_csv.read_csv(logs)
    i = table.column_names.index("decision_id")
    fine = table.set_column(i, "decision_id", table["decision_id"].cast(pa.large_string()))
    pq.write_table(fine, tmp_path / "large.parquet")
    assert log_fingerprint(tmp_path / "large.parquet", policy) == log_fingerprint(logs, policy)
    for kind, problem in ((pa.large_string(), "over 1000 bytes"), (pa.binary(), "raw bytes")):
        column = pa.array(["x" * 5000] * 3000).cast(kind)
        pq.write_table(table.set_column(i, "decision_id", column), tmp_path / "bomb.parquet")
        with pytest.raises(ContractError, match=problem):
            log_fingerprint(tmp_path / "bomb.parquet", policy)


def test_more_proxy_headers_and_hidden_surrogates(app):
    client, store = app
    for name in ("X-Real-IP", "Via"):
        assert client.get("/api/projects", headers={name: "9.9.9.9"}).status_code == 401
    body = b'{"evaluation_id": "x", "plan": {"\\ud800": 1}}'
    assert client.post("/api/rollouts", content=body).status_code == 422
    start(client, store)
    assert len(client.get("/api/rollouts?state=running").json()) == 1
    assert client.get("/api/rollouts?state=completed").json() == []


def test_a_csv_candidate_never_holds_a_formula(tmp_path):
    ids = pa.array(["=1+1", "b"])
    pq.write_table(pa.table({"decision_id": ids, "x": [1.0, 2.0]}), tmp_path / "log.parquet")
    given = (["a", "b"], lambda f: {"a": 1.0})
    with pytest.raises(ContractError, match="cannot hold safely"):
        write_candidate(tmp_path / "log.parquet", tmp_path / "c.csv", *given, features=["x"])
    write_candidate(tmp_path / "log.parquet", tmp_path / "c.parquet", *given, features=["x"])


def test_a_database_with_only_company_sign_ins_is_sealed_too(app):
    _, store = app
    people.sign_in(store, Identity("i", "1", "dora", "submitter"), 9999)
    with store.read() as db:
        (event,) = db.execute(
            "SELECT seq, detail FROM events WHERE action = 'session.started'"
        ).fetchall()
    older = json.loads(event["detail"])
    older.pop("secret_mark")  # which 2.9 did not write
    names = "events_no_change ON events" if is_postgres(store) else "events_no_update"
    tamper.edit(
        store,
        f"DROP TRIGGER {names}",
        ("UPDATE events SET detail = ? WHERE seq = ?", json.dumps(older), event["seq"]),
    )
    with store.write() as db:
        sealed = audit.seal_older(db)
        assert sealed
        add_event(db, "system", "database.sealed", "database", sealed)
        assert audit.state_problem(db) is None


def test_fallbacks_of_a_later_step_are_not_mixed_up(app):
    """After a backup was restored, routers may still report the share of a later step."""
    client, store = app
    made = start(client, store)

    def report(share, asked, failed):
        said = following.Report("a" * 32, "running", share, asked, 40, 0, 60.0, fallbacks=failed)
        service.report_router(store, made["id"], said, "edge")

    report(0.5, 5000, 20)
    report(0.2, 60, 1)
    url = f"/api/rollouts/{made['id']}"
    lift = observation("a", arm(4000, 0.3, 0.02), arm(16000))
    assert client.post(f"{url}/observations", json=lift).status_code == 200
    for asked in (130, 200, 270):  # the results wait until the router has reported again
        report(0.2, asked, 2)
    assert store.verify_events()["ok"], store.verify_events()["message"]
    said = client.post(f"{url}/advance")
    assert said.status_code == 200, said.text
    assert store.verify_events()["ok"], store.verify_events()["message"]
