"""The ready settings for nginx, with a real nginx between the visitor and the models."""

import os
import re
import shutil
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
from ports import reserved_port
from test_proxy import Fixed, Model, running
from test_rollout_api import PLAN, approved, arm
from test_route_command import USERS, until

from hindsight import service
from hindsight.api import create_app
from hindsight.auth import create_key
from hindsight.cli import main
from hindsight.proxy import Decider
from hindsight.router import Router
from hindsight.sdk import assign
from hindsight.store import Store

NGINX = os.environ.get("HINDSIGHT_NGINX") or shutil.which("nginx")
needs_nginx = pytest.mark.skipif(not NGINX, reason="needs nginx, named by HINDSIGHT_NGINX")
SETTINGS = Path(__file__).parents[1] / "kits" / "nginx" / "hindsight.conf"
TEMPORARY = ("client_body", "proxy", "fastcgi", "uwsgi", "scgi")


def end(process, seconds=20):
    """Ask until it has ended. Without a master process, nginx looks for a stop signal only after an
    event, so one that comes just before it waits for the next event goes unseen."""
    limit = time.monotonic() + seconds
    while time.monotonic() < limit:
        process.terminate()
        try:
            process.wait(0.5)
            return
        except subprocess.TimeoutExpired:
            pass
    process.kill()
    process.wait(10)
    raise AssertionError(f"nginx did not stop within {seconds} seconds and was killed")


def test_offline_port_stays_reserved(offline_port):
    with socket.socket() as other, pytest.raises(OSError):
        other.bind(("127.0.0.1", offline_port))


@contextmanager
def nginx(folder, old, new, decides):
    """The settings as we ship them. Only the addresses change."""
    with reserved_port() as port, reserved_port() as second:
        command = configure_nginx(folder, old, new, decides, port, second)
    # nginx -t binds the listener ports too. Release both together before checking.
    checked = subprocess.run([*command, "-t"], capture_output=True, text=True, timeout=30)
    assert checked.returncode == 0 and "[warn]" not in checked.stderr, checked.stderr
    process = subprocess.Popen(command, stderr=subprocess.DEVNULL)

    def listens():
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", port)) == 0

    try:
        assert until(listens), (folder / "logs/error.log").read_text()
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as visitor:
            yield visitor
    finally:
        end(process)


def configure_nginx(folder, old, new, decides, port, second):
    text = SETTINGS.read_text(encoding="utf-8")
    for given, here in {
        "127.0.0.1:8323": f"127.0.0.1:{second}",
        "10.0.0.5:9000": f"127.0.0.1:{old}",
        "10.0.0.6:9000": f"127.0.0.1:{new}",
        "127.0.0.1:8322": f"127.0.0.1:{decides}",
        "listen 80;": f"listen 127.0.0.1:{port};",
    }.items():
        assert given in text
        text = text.replace(given, here)
    (folder / "hindsight.conf").write_text(text, encoding="utf-8")
    (folder / "logs").mkdir()
    places = "".join(f"{name}_temp_path {name}_temp;\n" for name in TEMPORARY)
    (folder / "nginx.conf").write_text(
        "daemon off; master_process off; pid nginx.pid; error_log logs/error.log;\n"
        f"events {{}}\nhttp {{\naccess_log off;\n{places}include hindsight.conf;\n}}\n",
        encoding="utf-8",
    )
    return [str(NGINX), "-p", f"{folder.as_posix()}/", "-c", "nginx.conf"]


@pytest.fixture
def world(tmp_path):
    old, new, router = Model(b"old"), Model(b"new"), Fixed()
    with (
        running(old) as a,
        running(new) as b,
        running(Decider(router, header="X-User-Id")) as c,
        nginx(tmp_path, a, b, c) as visitor,
    ):
        yield visitor, old, new, router


def user(name):
    return {"X-User-Id": name}


@needs_nginx
def test_each_user_reaches_their_model_with_the_request_unchanged(world):
    visitor, old, new, router = world
    assert visitor.get("/", headers=user("new-1")).content == b"new"
    assert visitor.get("/", headers=user("ana")).content == b"old"
    body = os.urandom(300_000)
    answer = visitor.post("/a%2Fb/%20c?q=%C3%A9&q=2", content=body, headers=user("new-2"))
    assert answer.content == body
    assert new.seen[-1] == ("POST", b"/a%2Fb/%20c", b"q=%C3%A9&q=2", body)
    assert (b"x-hindsight-arm", b"candidate") in new.headers
    assert (b"x-hindsight-arm", b"control") in old.headers
    assert router.asked == ["new-1", "ana", "new-2"]  # once each
    assert (router.watched, router.fallbacks) == (3, 0)


@needs_nginx
def test_visitors_cannot_choose_or_claim_a_model(world):
    visitor, old, new, router = world
    claims = [("X-Hindsight-Arm", "candidate"), ("X-Hindsight-Counts", "yes")]
    assert visitor.get("/", headers=claims).content == b"old"
    assert not [v for k, v in old.headers if k == b"x-hindsight-arm"]  # does not count
    twice = [("X-User-Id", "new-1"), ("X-User-Id", "new-2")]
    assert visitor.get("/", headers=twice).content == b"old"
    asked = visitor.get("/_hindsight/arm", headers=user("new-1"))
    assert not asked.content and not [k for k in asked.headers if "hindsight" in k]
    assert router.asked == [None, None] and not new.seen


@needs_nginx
def test_a_models_errors_and_redirects_reach_the_visitor(world):
    visitor, _, new, _ = world
    assert visitor.get("/bad", headers=user("new-1")).status_code == 500
    assert visitor.get("/go", headers=user("new-1")).headers["location"] == "http://elsewhere/"
    assert len(new.seen) == 2


@needs_nginx
def test_without_a_decision_everyone_gets_the_current_model(tmp_path, offline_port):
    async def fails(scope, receive, send):
        status = int(dict(scope["headers"]).get(b"x-status", b"500"))
        claim = [(b"x-hindsight-arm", b"candidate"), (b"x-hindsight-counts", b"yes")]
        await send({"type": "http.response.start", "status": status, "headers": claim})
        await send({"type": "http.response.body", "body": b""})

    old, new = Model(b"old"), Model(b"new")
    silent = socket.create_server(("127.0.0.1", 0))  # takes the question and never answers
    with running(old) as a, running(new) as b, running(fails) as broken, silent:
        for name, port in {
            "down": offline_port,
            "silent": silent.getsockname()[1],
            "broken": broken,
        }.items():
            (tmp_path / name).mkdir()
            with nginx(tmp_path / name, a, b, port) as visitor:
                for status in ("401", "403", "404", "500", "503") if name == "broken" else ("",):
                    before = time.monotonic()
                    headers = {**user("new-1"), **({"X-Status": status} if status else {})}
                    answer = visitor.post("/", content=b"x", headers=headers)
                    assert (answer.status_code, answer.content) == (200, b"x"), (name, status)
                    assert time.monotonic() - before < 5
                    assert not [v for k, v in old.headers if k == b"x-hindsight-arm"]
    assert len(old.seen) == 7 and not new.seen


@needs_nginx
def test_when_the_new_model_is_down_the_current_one_answers(tmp_path, offline_port):
    old, router = Model(b"old"), Fixed()
    with (
        running(old) as a,
        running(Decider(router, header="X-User-Id")) as c,
        nginx(tmp_path, a, offline_port, c) as visitor,
    ):
        for n in range(3):
            path, body = f"/a%2Fb/%20c?q=%C3%A9&n={n}", os.urandom(300_000)
            answer = visitor.post(path, content=body, headers=user("new-1"))
            assert (answer.status_code, answer.content) == (200, body)
            assert old.seen[-1] == ("POST", b"/a%2Fb/%20c", f"q=%C3%A9&n={n}".encode(), body)
        came = [(k, v) for k, v in old.headers if k in (b"host", b"x-forwarded-for")]
        assert sorted(came) == [(b"host", b"127.0.0.1"), (b"x-forwarded-for", b"127.0.0.1")]
        assert (b"x-hindsight-arm", b"candidate") in old.headers
        assert visitor.get("/bad", headers=user("new-1")).status_code == 500
        assert visitor.get("/go", headers=user("new-1")).headers["location"] == "http://elsewhere/"
        assert len(old.seen) == 5  # each arrived once
        assert router.fallbacks == router.watched == 5
        assert visitor.get("/", headers=user("ana")).content == b"old"
        assert router.fallbacks == 5  # it was meant for the current model


@needs_nginx
def test_visitors_are_served_when_nobody_hears_of_the_fallback(tmp_path, offline_port):
    router = Fixed()
    router.fell_back = lambda: 1 / 0  # the server then answers 500
    with (
        running(Model(b"old")) as a,
        running(Decider(router, header="X-User-Id")) as c,
        nginx(tmp_path, a, offline_port, c) as visitor,
    ):
        assert visitor.get("/", headers=user("new-1")).content == b"old"


@needs_nginx
def test_visitors_cannot_invent_a_fallback(world):
    visitor, _, _, router = world
    for path in ("/_hindsight/fallback", "/_hindsight/arm-and-fallbacks"):
        assert visitor.get(path, headers=user("new-1")).content == b"new"
    assert router.fallbacks == 0


@needs_nginx
def test_a_dead_new_model_behind_nginx_stops_the_rollout_from_going_on(tmp_path, offline_port):
    store = Store(tmp_path / "a.db")
    rollout = service.start_rollout(store, approved(store), {**PLAN, "stages": [0.5]}, "ana")["id"]
    key = create_key(store, "nginx", "router", "cli")["secret"]
    with (
        running(Model(b"old")) as a,
        running(create_app(tmp_path / "a.db", token="t" * 32)) as hindsight,
        Router(f"http://127.0.0.1:{hindsight}", rollout, key=key, refresh=0.2) as router,
        running(Decider(router, header="X-User-Id")) as c,
        nginx(tmp_path, a, offline_port, c) as visitor,
    ):
        assert {visitor.get("/", headers=user(u)).content for u in USERS} == {b"old"}
        sent = sum(assign(u, rollout, 0.5) == "candidate" for u in USERS)

        def seen():
            found = service.rollout_view(store, rollout)["fallbacks"]
            return found["requests"], found["answered"]

        assert until(lambda: seen() == (sent, sent), 10), seen()
        good = arm(1000, converted=0.4, complained=0.01), arm(1000)
        after = service.observe(store, rollout, "k", *good, "ana")
        assert (after["state"], after["decision"]["action"]) == ("running", "hold")


@needs_nginx
@pytest.mark.parametrize("dead", [True, False])
def test_results_that_are_quicker_than_nginx_wait_for_it(tmp_path, monkeypatch, dead, offline_port):
    """nginx says nothing about a request that arrived, so only silence can show that it did."""
    monkeypatch.setattr("hindsight.proxy.SILENCE", 3.0)
    store = Store(tmp_path / "a.db")
    rollout = service.start_rollout(store, approved(store), {**PLAN, "stages": [0.5]}, "ana")["id"]
    key = create_key(store, "nginx", "router", "cli")["secret"]
    with (
        running(Model(b"old")) as a,
        running(Model(b"new")) as b,
        running(create_app(tmp_path / "a.db", token="t" * 32)) as hindsight,
        Router(f"http://127.0.0.1:{hindsight}", rollout, key=key, refresh=0.2) as router,
        running(Decider(router, header="X-User-Id")) as c,
        nginx(tmp_path, a, offline_port if dead else b, c) as visitor,
    ):
        begun = time.monotonic()
        for user_id in USERS:
            visitor.get("/", headers=user(user_id))
        good = arm(1000, converted=0.4, complained=0.01), arm(1000)
        after = service.observe(store, rollout, "k", *good, "ana")
        assert (after["state"], after["decision"]["action"]) == ("running", "hold")

        def now():
            return service.rollout_view(store, rollout)

        if dead:
            assert until(lambda: "could not be reached" in now()["decision"]["reason"], 20)
            assert now()["state"] == "running" and now()["fallbacks"]["too_high"]
        else:
            assert until(lambda: now()["state"] == "completed", 20)
            assert time.monotonic() - begun > 3
            assert now()["fallbacks"]["answered"] == 0
        assert store.verify_events()["ok"]


@needs_nginx
def test_a_streamed_answer_is_not_held_back_by_the_fallback(tmp_path, offline_port):
    done = threading.Event()

    async def streams(scope, receive, send):
        if scope["type"] == "http":
            headers = [(b"x-accel-buffering", b"no")]
            await send({"type": "http.response.start", "status": 200, "headers": headers})
            await send({"type": "http.response.body", "body": b"first", "more_body": True})
            while (await receive())["type"] != "http.disconnect":
                pass
            done.set()

    with (
        running(streams) as a,
        running(Decider(Fixed(), header="X-User-Id")) as c,
        nginx(tmp_path, a, offline_port, c) as visitor,
    ):
        with visitor.stream("GET", "/", headers=user("new-1")) as answer:
            assert next(answer.iter_raw()) == b"first"  # before the model has finished
        assert done.wait(10)  # a visitor who leaves stops the model


@needs_nginx
@pytest.mark.parametrize("down", [False, True])
def test_websockets_reach_their_model(tmp_path, down, offline_port):
    met = []
    with socket.create_server(("127.0.0.1", 0)) as new:

        def talk():
            conn, _ = new.accept()
            with conn:
                met.append(conn.recv(65536).lower())
                conn.sendall(
                    b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                    b"Connection: Upgrade\r\n\r\nhello"
                )
                met.append(conn.recv(100))

        ports = [offline_port, new.getsockname()[1]]
        thread = threading.Thread(target=talk, daemon=True)
        thread.start()
        with (
            running(Decider(Fixed(), header="X-User-Id")) as c,
            nginx(tmp_path, *(ports[::-1] if down else ports), c) as visitor,
            socket.create_connection(("127.0.0.1", visitor.base_url.port), 10) as s,
        ):
            s.sendall(
                b"GET /ws HTTP/1.1\r\nHost: x\r\nX-User-Id: new-1\r\n"
                b"Upgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
            )
            said = b""
            while not said.endswith(b"hello"):
                piece = s.recv(1000)
                assert piece, said
                said += piece
            s.sendall(b"ping")
            thread.join(10)
    assert b"upgrade: websocket" in met[0] and met[1] == b"ping"


@needs_nginx
def test_nginx_follows_a_real_rollout(tmp_path):
    store = Store(tmp_path / "a.db")
    rollout = service.start_rollout(store, approved(store), {**PLAN, "stages": [0.5]}, "ana")["id"]
    key = create_key(store, "nginx", "router", "cli")["secret"]
    with (
        running(Model(b"old")) as a,
        running(Model(b"new")) as b,
        running(create_app(tmp_path / "a.db", token="t" * 32)) as hindsight,
        Router(f"http://127.0.0.1:{hindsight}", rollout, key=key, name="nginx", refresh=0.2) as r,
        running(Decider(r, header="X-User-Id")) as c,
        nginx(tmp_path, a, b, c) as visitor,
    ):

        def met():
            return {u: visitor.get("/", headers=user(u)).content for u in USERS}

        assert met() == {u: b"new" if r.route(u).arm == "candidate" else b"old" for u in USERS}
        assert set(met().values()) == {b"old", b"new"}
        service.abort(store, rollout, "complaints", "ana")
        assert until(lambda: set(met().values()) == {b"old"}, 10)


class Deaf:
    """A program that misses the first signals to stop."""

    def __init__(self, misses):
        self.misses, self.asked, self.ended, self.killed = misses, 0, False, False

    def terminate(self):
        self.asked += 1
        self.ended = self.asked > self.misses

    def kill(self):
        self.ended = self.killed = True

    def wait(self, seconds):
        if not self.ended:
            time.sleep(0.01)
            raise subprocess.TimeoutExpired("nginx", seconds)


def test_a_stop_signal_that_was_missed_is_sent_again():
    late, never = Deaf(misses=2), Deaf(misses=10**9)
    end(late)
    assert (late.asked, late.killed) == (3, False)
    with pytest.raises(AssertionError, match="did not stop"):
        end(never, seconds=0.1)
    assert never.killed


def test_the_decider_answers_any_path_and_names_the_model():
    router = Fixed()
    with (
        running(Decider(router, cookie="uid")) as port,
        httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as proxy,
    ):
        for path, cookie, model, counts in (
            ("/", "uid=new-1", "candidate", "yes"),
            ("/any/path?x=1", "uid=ana", "control", "yes"),
            ("/", "uid=new-1; uid=ana", "control", "no"),
            ("/_hindsight/arm", "uid=new-1", "candidate", "yes"),  # settings from before 2.9
        ):
            said = proxy.get(path, headers={"Cookie": cookie})
            assert said.status_code == 200 and said.headers["cache-control"] == "no-store"
            assert said.headers["x-hindsight-arm"] == model
            assert said.headers["x-hindsight-counts"] == counts
        assert proxy.get("/_hindsight/healthz").json() == {"status": "ok", "following": True}
        assert router.watched == 0  # nobody promised to tell of fallbacks


def test_the_command_wants_addresses_or_decide_only(capsys):
    start = ["route", "r", "--server", "http://127.0.0.1:1", "--user-header", "X"]
    old, new = ["--control", "http://127.0.0.1:2"], ["--candidate", "http://127.0.0.1:3"]
    for wrong in ([], old, new, [*old, "--decide-only"], [*new, "--decide-only"]):
        assert main([*start, *wrong]) == 3
        assert re.search("--decide-only", capsys.readouterr().err)
