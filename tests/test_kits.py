"""Every kit gives the same answers. The cases are in kits/cases."""

import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from test_proxy import running
from test_rollout_api import PLAN, approved
from test_router import USERS, clock, server  # noqa: F401 - fixtures

from hindsight import __version__, service
from hindsight.api import create_app
from hindsight.auth import create_key
from hindsight.router import Router
from hindsight.sdk import DecisionLogger, assign
from hindsight.store import Store

KITS = Path(__file__).parent.parent / "kits"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(not NODE and not os.environ.get("CI"), reason="needs Node.js")


def node(*args, **more):
    done = subprocess.run(
        [str(NODE), *map(str, args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=100,
        **more,
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return done.stdout


JAVAC, JAVA = shutil.which("javac"), shutil.which("java")
needs_java = pytest.mark.skipif(not JAVAC and not os.environ.get("CI"), reason="needs Java")


@pytest.fixture(scope="session")
def java(tmp_path_factory):
    """Compiles the kit once, with every warning as an error, and runs its programs."""
    out = tmp_path_factory.mktemp("java")
    sources = [*(KITS / "java").rglob("*.java"), *(Path(__file__).parent / "java").glob("*.java")]
    strict = ["--release", "17", "-encoding", "UTF-8", "-Xlint:all", "-Werror"]

    def run(*command):
        done = subprocess.run(
            [str(c) for c in command], capture_output=True, text=True, errors="replace", timeout=100
        )
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
        return done.stdout

    run(JAVAC, *strict, "-d", out, *sources)
    return lambda name, *args: run(JAVA, "-cp", out, name, *args)


GO = shutil.which("go")
needs_go = pytest.mark.skipif(not GO and not os.environ.get("CI"), reason="needs Go")


@pytest.fixture(scope="session")
def go(tmp_path_factory):
    """Builds the program that uses the Go kit once, and runs it."""
    program = tmp_path_factory.mktemp("go") / "kitruns.exe"
    here = Path(__file__).parent / "go"
    subprocess.run([str(GO), "build", "-o", str(program), "."], cwd=here, check=True, timeout=100)

    def run(*args):
        done = subprocess.run(
            [str(program), *map(str, args)],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=100,
        )
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
        return done.stdout

    return run


def test_the_answers_never_change():
    spec = importlib.util.spec_from_file_location("make", KITS / "cases" / "make.py")
    make = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make)
    for name, content in make.cases().items():
        saved = json.loads((KITS / "cases" / name).read_text(encoding="utf-8"))
        if name == "explorer.json":  # the last digit of an exponential depends on the processor
            for case, new in zip(saved, content, strict=True):
                assert case.pop("probabilities") == pytest.approx(new.pop("probabilities"))
        assert saved == content


ROUTER = json.loads((KITS / "cases" / "router.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", ROUTER, ids=[c["name"] for c in ROUTER])
def test_router_cases(case, server, clock):  # noqa: F811
    def say(step):
        answer = step["answer"]
        server.status = answer if isinstance(answer, int) else 200
        server.view = {"id": "r1", **answer} if isinstance(answer, dict) else {}
        server.refuses = step.get("refuse")

    steps = case["steps"]
    say(steps[0])
    with Router(server.url, "r1", refresh=30, max_age=60) as router:
        for i, step in enumerate(steps):
            say(step)
            clock.go(step.get("wait", 0))
            before = len(server.reports) if i else 0
            if i:
                router._look()
            assert (router.state, router.share) == (step["state"], step["share"]), i
            routes = [router.route(u) for u in USERS]
            assert {r.counts for r in routes} == {step["counts"]}, i
            assert [r.arm for r in routes] == [assign(u, "r1", step["share"]) for u in USERS]
            if "reports" in step:
                assert [r["state"] for r in server.reports[before:]] == step["reports"]


def test_the_kit_has_the_version_of_the_server():
    package = json.loads((KITS / "javascript" / "package.json").read_text(encoding="utf-8"))
    assert package["version"] == __version__
    for name in ("pom.xml", "README.md"):
        text = (KITS / "java" / name).read_text(encoding="utf-8")
        assert f"  <version>{__version__}</version>" in text
    # Go takes the version from a tag of its own, kits/go/vX.Y.Z, which each release needs.
    text = (KITS / "go" / "README.md").read_text(encoding="utf-8")
    assert f"/kits/go/v{__version__[0]}@v{__version__}\n" in text


@needs_node
def test_the_javascript_kit():
    node("--test", cwd=KITS / "javascript")


@needs_java
def test_the_java_kit(java):
    assert java("io.github.hamizmohd.hindsight.KitTest", KITS / "cases").count("ok  ") == 16


@needs_go
def test_the_go_kit():
    done = subprocess.run(
        [str(GO), "test", "-count=1", "."],
        cwd=KITS / "go",
        env={**os.environ, "HINDSIGHT_CASES": "needed"},
        capture_output=True,
        text=True,
        errors="replace",
        timeout=100,
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]


@needs_node
def test_decisions_logged_in_javascript_export_like_any_other(tmp_path):
    node(Path(__file__).parent / "kit_log.mjs", tmp_path / "log")
    exports_like_any_other(tmp_path)


@needs_java
def test_decisions_logged_in_java_export_like_any_other(tmp_path, java):
    java("KitRuns", "log", tmp_path / "log")
    exports_like_any_other(tmp_path)


@needs_go
def test_decisions_logged_in_go_export_like_any_other(tmp_path, go):
    go("log", tmp_path / "log")
    exports_like_any_other(tmp_path)


def exports_like_any_other(tmp_path):
    logger = DecisionLogger(tmp_path / "log")
    logger.log_outcome(
        logger.log_decision("a", 0.5, {"big": 1, "half": 2, "city": "x"}, unit="p"), {"clicked": 1}
    )
    made = logger.export(tmp_path / "out.csv", metrics=["clicked"], window=None, missing="error")
    assert made.rows == 51 and not made.incomplete_lines
    second = (tmp_path / "out.csv").read_text(encoding="utf-8").splitlines()[2]
    assert '"Zürich"' in second and second.endswith(",0")
    logger.close()


@needs_java
def test_a_java_service_follows_a_real_rollout(tmp_path, java):
    said = follows_a_real_rollout(tmp_path, lambda *w: java("KitRuns", "service", *w), "java")
    assert said == {"state": "ABORTED", "arm": "CONTROL"}


@needs_go
def test_a_go_service_follows_a_real_rollout(tmp_path, go):
    said = follows_a_real_rollout(tmp_path, lambda *w: go("service", *w), "go")
    assert said == {"state": "aborted", "arm": "control", "share": 0}


def follows_a_real_rollout(tmp_path, run, name):
    store = Store(tmp_path / "a.db")
    rollout = service.start_rollout(store, approved(store), PLAN, "ana")
    metrics = [m["name"] for m in rollout["metrics"]]
    keys = [create_key(store, r, r, "cli")["secret"] for r in ("router", "submitter")]
    with running(create_app(tmp_path / "a.db", token="t" * 32)) as port:
        url = f"http://127.0.0.1:{port}"
        said = json.loads(run(url, rollout["id"], *metrics, *keys))
    share = rollout["traffic_share"]
    new = sum(assign(f"u{i}", rollout["id"], share) == "candidate" for i in range(1000))
    seen = service.rollout_view(store, rollout["id"])
    sent = {arm: said.pop(arm) for arm in ("candidate", "control")}
    assert seen["units"] == sent == {"candidate": new, "control": 1000 - new}
    assert seen["router_checked"]["automatic"] and seen["routers"][0]["name"] == name
    assert store.verify_events()["ok"]
    return said


@needs_node
def test_a_javascript_service_follows_a_real_rollout(tmp_path):
    store = Store(tmp_path / "a.db")
    rollout = service.start_rollout(store, approved(store), PLAN, "ana")
    metrics = [m["name"] for m in rollout["metrics"]]
    keys = {r: create_key(store, r, r, "cli")["secret"] for r in ("router", "submitter")}
    with running(create_app(tmp_path / "a.db", token="t" * 32)) as port:
        words = [
            f"http://127.0.0.1:{port}",
            rollout["id"],
            *metrics,
            keys["router"],
            keys["submitter"],
        ]
        said = json.loads(node(Path(__file__).parent / "kit_service.mjs", *words))
    assert said["state"] == "aborted"
    assert said["sent"]["sentCandidate"] == said["arms"]["candidate"] > 100
    seen = service.rollout_view(store, rollout["id"])
    assert seen["units"] == said["arms"]
    assert seen["router_checked"]["automatic"] and seen["routers"][0]["name"] == "js"
    assert store.verify_events()["ok"]
