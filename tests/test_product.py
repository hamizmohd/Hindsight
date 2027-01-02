import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from hindsight import api
from hindsight.api import create_app
from hindsight.cli import main
from hindsight.demo import write_demo
from hindsight.store import DatabaseInUse, Store

BASE = "http://localhost"


def wait(client, run, **kw):
    for _ in range(300):
        item = client.get(f"/api/evaluations/{run}", **kw).json()
        if item["status"] != "running":
            return item
        time.sleep(0.1)
    raise AssertionError("evaluation did not finish")


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "t.db"), base_url=BASE) as c:
        yield c


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    return write_demo("better", tmp_path_factory.mktemp("files"), 12_000)


def upload(files, **override):
    names = dict(zip(("logs", "candidate", "policy"), files, strict=True))
    return {k: (p.name, override.get(k) or p.read_bytes()) for k, p in names.items()}


@pytest.mark.parametrize(("scenario", "code"), [("better", 0), ("worse", 1), ("broken-logging", 2)])
def test_cli_exit_codes(tmp_path, capsys, scenario, code):
    assert main(["demo", scenario, "--out", str(tmp_path / "in")]) == 0
    logs, cand, policy = (tmp_path / "in" / n for n in ("logs.csv", "candidate.csv", "policy.toml"))
    args = [
        "evaluate",
        "--logs",
        str(logs),
        "--candidate",
        str(cand),
        "--policy",
        str(policy),
        "--db",
        str(tmp_path / "a.db"),
    ]
    assert main(args) == code
    capsys.readouterr()
    assert main([*args, "--json"]) == code  # the same candidate never spends the budget twice
    assert json.loads(capsys.readouterr().out)["checks"][-1]["detail"].startswith("Candidate 1 of")


def test_cli_errors_never_look_like_a_verdict(tmp_path, monkeypatch):
    args = ["evaluate", "--logs", "no.csv", "--candidate", "no.csv", "--policy", "no.toml"]
    assert main([*args, "--db", str(tmp_path / "a.db")]) == 3
    usage = subprocess.run([sys.executable, "-m", "hindsight", "evaluate"], capture_output=True)
    assert usage.returncode == 3
    monkeypatch.delenv("HINDSIGHT_TOKEN", raising=False)
    assert main(["serve", "--host", "0.0.0.0", "--db", str(tmp_path / "a.db")]) == 3  # noqa: S104


def test_api_evaluates_an_upload(client, files):
    response = client.post("/api/evaluations", files=upload(files))
    assert response.status_code == 202
    item = wait(client, response.json()["id"])
    assert item["status"] == "done"
    assert item["report"]["verdict"] == "approve"
    assert client.get("/api/evaluations").json()[0]["verdict"] == "approve"


def test_api_explains_bad_input(client, files):
    bad_policy = client.post("/api/evaluations", files=upload(files, policy=b"name = 1"))
    assert bad_policy.status_code == 422
    assert "Invalid release policy" in bad_policy.json()["detail"]
    text = files[0].read_text().splitlines()
    cells = text[1].split(",")
    cells[text[0].split(",").index('"propensity"')] = "7"
    text[1] = ",".join(cells)
    run = client.post("/api/evaluations", files=upload(files, logs="\n".join(text).encode()))
    item = wait(client, run.json()["id"])
    assert (item["status"], "row 1 is outside" in item["error"]) == ("failed", True)
    assert client.get("/api/evaluations/nope").status_code == 404


def test_api_security(tmp_path, client):
    evil = {"Origin": "https://evil.test"}
    assert client.post("/api/demo/better", headers=evil).status_code == 403
    assert client.get("/", headers={"Host": "evil.test"}).status_code == 400
    page = client.get("/")
    assert "script-src 'self'" in page.headers["content-security-policy"]
    with TestClient(create_app(tmp_path / "s.db", token="s3cret"), base_url=BASE) as locked:
        assert locked.get("/healthz").status_code == 200
        assert locked.get("/api/evaluations").status_code == 401
        good = {"Authorization": "Bearer s3cret"}
        assert locked.get("/api/evaluations", headers=good).status_code == 200


def test_upload_limit_covers_chunked_bodies(tmp_path):
    with TestClient(create_app(tmp_path / "s.db", max_upload=1000), base_url=BASE) as small:
        assert small.post("/api/evaluations", content=b"x" * 2000).status_code == 413
        kind = {"Content-Type": "multipart/form-data; boundary=b"}
        chunks = (b"x" * 600 for _ in range(4))
        assert small.post("/api/evaluations", content=chunks, headers=kind).status_code == 413


def test_budget_counts_distinct_candidates_and_skips_failures(tmp_path):
    store = Store(tmp_path / "b.db")

    def begin(candidate, log="L", rules="r"):
        return store.begin(
            origin="cli",
            name="n",
            logs_sha="s",
            fingerprint=log,
            candidate_sha=candidate,
            policy_toml="",
            rules=rules,
        )

    assert begin("a")[1] == 0
    assert begin("a")[1] == 0
    run, previous, *_ = begin("b")
    assert previous == 1
    store.fail(run, "bad file")
    assert begin("c")[1] == 1
    assert begin("a")[1] == 0
    assert begin("c", log="other")[1] == 0
    assert begin("a")[2] is True
    assert begin("a", rules="easier")[2] is False
    assert begin("a", log="new", rules="easier")[2] is True


def test_restart_marks_interrupted_runs(tmp_path):
    store = Store(tmp_path / "r.db")
    run, *_ = store.begin(
        origin="api",
        name="n",
        logs_sha="l",
        fingerprint="f",
        candidate_sha="c",
        policy_toml="",
        rules="r",
    )
    store.join()
    store.fail_interrupted()
    assert store.get(run)["status"] == "failed"


def test_reformatting_a_log_does_not_reset_the_budget(tmp_path, files):
    from hindsight.config import load_policy
    from hindsight.data import log_fingerprint

    table = pacsv.read_csv(files[0])
    pq.write_table(table.append_column("note", table["user_id"]), tmp_path / "same.parquet")
    pacsv.write_csv(table.slice(1), tmp_path / "other.csv")
    policy = load_policy(files[2])
    original = log_fingerprint(files[0], policy)
    assert log_fingerprint(tmp_path / "same.parquet", policy) == original
    assert log_fingerprint(tmp_path / "other.csv", policy) != original


@pytest.mark.sqlite
def test_second_server_cannot_touch_the_first_ones_runs(tmp_path):
    db = tmp_path / "x.db"
    with TestClient(create_app(db), base_url=BASE) as first:
        with pytest.raises(DatabaseInUse), TestClient(create_app(db), base_url=BASE):
            pass
        assert main(["serve", "--db", str(db)]) == 3
        run = first.post("/api/demo/better").json()["id"]
        assert wait(first, run)["status"] == "done"


def test_queue_limit_and_shutdown_cleanup(tmp_path, monkeypatch):
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    db = tmp_path / "q.db"
    # Measure admission independently of how quickly a worker finishes. Keep
    # real concurrent preparation and writes without generating 240k demo rows.
    resume = Event()
    execute = api.execute

    def paused(store, job):
        if not resume.wait(60):
            raise TimeoutError("Queue admission did not finish")
        return execute(store, job)

    monkeypatch.setattr(api, "execute", paused)
    monkeypatch.setattr(api, "write_demo", lambda name, folder: write_demo(name, folder, 3000))
    with (
        TestClient(create_app(db), base_url=BASE) as client,
        ThreadPoolExecutor(12) as pool,
    ):
        try:
            codes = list(pool.map(lambda _: client.post("/api/demo/better").status_code, range(12)))
            assert sorted(codes) == [202] * 8 + [429] * 4
            assert len(Store(db).recent()) == 8
        finally:
            resume.set()
    assert not list(temp.glob("hindsight-*"))
    assert all(r["status"] != "running" for r in Store(db).recent())


def test_static_files_come_from_one_directory(client, tmp_path, monkeypatch):
    static = tmp_path / "static"
    static.mkdir()
    for name in ("index.html", "a.js", "a.css", "notes.py"):
        (static / name).write_text("x", encoding="utf-8")
    (tmp_path / "secret.js").write_text("secret", encoding="utf-8")
    monkeypatch.setattr("hindsight.api.STATIC", static)
    assert client.get("/").headers["content-type"].startswith("text/html")
    assert client.get("/static/a.js").headers["content-type"].startswith("text/javascript")
    assert client.get("/static/a.css").headers["content-type"].startswith("text/css")
    for path in (
        "notes.py",
        "missing.js",
        "..%2fsecret.js",
        "..%5csecret.js",
        "%2e%2e/secret.js",
        "C:%5cWindows%5cwin.ini",
        "a.js::$DATA",
    ):
        assert client.get(f"/static/{path}").status_code == 404, path


HOSTILE = "<script>alert(1)</script> | [x](javascript:alert(1)) @everyone `` ` www.evil.test"


@pytest.mark.parametrize("extras", [False, True])
def test_reports_escape_every_name(tmp_path, extras):
    report = {
        "name": HOSTILE,
        "verdict": "block",
        "summary": HOSTILE,
        "confidence": 0.9,
        "metrics": [
            {
                "name": HOSTILE,
                "role": "primary",
                "min_improvement": 0.0,
                "outcome": "fail",
                "dr": {"estimate": -0.1, "low": -0.2, "high": -0.05},
            }
        ],
        "checks": [{"name": "c", "passed": False, "detail": HOSTILE}],
    }
    if extras:
        group = {"name": HOSTILE, "estimate": None, "low": None, "high": None, "limit": None}
        report["segments"] = [
            {
                "column": HOSTILE,
                "value": HOSTILE,
                "decisions": 5,
                "metrics": [{**group, "outcome": "not_judged"}],
            }
        ]
        report["sensitivity"] = {
            "metric": HOSTILE,
            "flips_at": 1.32,
            "survives": False,
            "curve": [{"factor": 1.0, "low": 0.02, "high": 0.02}],
        }
    store = Store(tmp_path / "e.db")
    run = store.begin(
        origin="api",
        name=HOSTILE,
        logs_sha="l",
        fingerprint="f",
        candidate_sha="c",
        policy_toml=f"name = '''\n```\n{HOSTILE}\n'''",
        rules="r",
    )[0]
    store.finish(run, report)  # before the server starts, or it counts as interrupted
    with TestClient(create_app(tmp_path / "e.db"), base_url=BASE) as client:
        assert client.get("/api/evaluations/nope/report.html").status_code == 404
        page = client.get(f"/api/evaluations/{run}/report.html")
        text = client.get(f"/api/evaluations/{run}/report.md")
    assert page.headers["content-disposition"] == f'attachment; filename="hindsight-{run}.html"'
    assert "<script>" not in page.text
    assert "&lt;script&gt;" in page.text
    assert ("1.32" in page.text) is extras
    assert ("not_judged" in page.text) is extras
    outside = text.text.split("\n````text\n")[0]  # the policy sits in a longer fence than its own
    assert len(outside) < len(text.text)
    assert "<script>" not in outside
    assert "[x](" not in outside
    assert "@everyone" not in outside
    assert "www.evil" not in outside


def test_report_before_finishing_is_refused(tmp_path):
    store = Store(tmp_path / "p.db")
    with TestClient(create_app(tmp_path / "p.db"), base_url=BASE) as client:
        run = store.begin(
            origin="cli",
            name="n",
            logs_sha="l",
            fingerprint="f",
            candidate_sha="c",
            policy_toml="",
            rules="r",
        )[0]
        assert client.get(f"/api/evaluations/{run}/report.md").status_code == 409
