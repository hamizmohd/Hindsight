"""`hindsight route` as people run it, with a real Hindsight server behind it."""

import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from test_proxy import Model, free, running
from test_rollout_api import PLAN, approved

from hindsight import service
from hindsight.api import create_app
from hindsight.auth import create_key
from hindsight.store import Store

SRC = str(Path(__file__).resolve().parents[1] / "src")
USERS = [f"u{i}" for i in range(60)]


def until(check, seconds=30):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "a.db")


def test_traffic_follows_the_rollout_and_survives_the_server(tmp_path, store):
    rollout = service.start_rollout(store, approved(store), {**PLAN, "stages": [0.5]}, "ana")["id"]
    key = create_key(store, "edge-1", "router", "cli")["secret"]
    app, port = create_app(tmp_path / "a.db", token="t" * 32), free()
    with running(Model(b"old")) as old, running(Model(b"new")) as new:
        command = [
            sys.executable, "-m", "hindsight", "route", rollout,
            "--control", f"http://127.0.0.1:{old}", "--candidate", f"http://127.0.0.1:{new}",
            "--user-header", "X-User", "--port", str(port), "--refresh", "0.2", "--max-age", "60",
        ]  # fmt: skip
        base = f"http://127.0.0.1:{port}"
        with httpx.Client(base_url=base, trust_env=False) as visitor, running(app) as hindsight:

            def met():
                return {u: visitor.get("/", headers={"X-User": u}).content for u in USERS}

            def ready():
                try:
                    return visitor.get("/_hindsight/healthz").json()["following"]
                except httpx.HTTPError:
                    return False

            env = {**os.environ, "PYTHONPATH": SRC, "HINDSIGHT_KEY": key}
            with (tmp_path / "route.log").open("wb") as log:
                process = subprocess.Popen(
                    [*command, "--server", f"http://127.0.0.1:{hindsight}"], env=env, stderr=log
                )
            try:
                assert until(ready)
                first = met()
                assert set(first.values()) == {b"old", b"new"} and met() == first
                service.abort(store, rollout, "complaints", "ana")
                assert until(lambda: set(met().values()) == {b"old"}, 10)
                assert until(lambda: service.rollout_view(store, rollout)["router_checked"], 10)
                met()

                def reported():
                    (seen,) = service.rollout_view(store, rollout)["routers"]
                    return seen["name"], seen["status"], seen["candidate"], seen["control"] >= 60

                assert until(lambda: reported() == ("edge-1", "stopped", 0, True), 10)
            finally:
                process.terminate()
                process.wait(20)
    text = (tmp_path / "route.log").read_text(encoding="utf-8")
    assert "running, 50% new model" in text and "aborted, 0% new model" in text
    assert key not in text and "Traceback" not in text


def test_a_lost_server_sends_everyone_back(tmp_path, store):
    from hindsight.router import Router

    rollout = service.start_rollout(store, approved(store), {**PLAN, "stages": [0.5]}, "ana")["id"]
    with running(create_app(tmp_path / "a.db")) as hindsight:
        router = Router(f"http://127.0.0.1:{hindsight}", rollout, refresh=0.1, max_age=60)
        assert {router.route(u).arm for u in USERS} == {"candidate", "control"}
    with router:
        assert router.state == "running"  # its last answer still counts
        router.max_age = 1  # only now, so that a slow computer cannot pass for a lost server
        assert until(lambda: {router.route(u).arm for u in USERS} == {"control"}, 10)
        assert router.state == "unknown"
