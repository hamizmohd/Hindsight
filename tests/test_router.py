"""The router follows a rollout, and sends everyone to the current model when in doubt."""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hindsight import router as module
from hindsight.errors import ContractError
from hindsight.router import Route, Router
from hindsight.sdk import assign

USERS = [f"u{i}" for i in range(400)]


class Clock:
    """Both clocks of the router, under the control of a test."""

    def __init__(self):
        self.ticks, self.clock = 1000.0, 5000.0

    def monotonic(self):
        return self.ticks

    def time(self):
        return self.clock

    def go(self, seconds):
        self.ticks += seconds
        self.clock += seconds


@pytest.fixture
def clock(monkeypatch):
    made = Clock()
    monkeypatch.setattr(module, "time", made)
    return made


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            owner.asked.append((self.path, self.headers.get("Authorization")))
            self.answer(owner.status)

        def do_POST(self):
            owner.reports.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.answer(owner.refuses or owner.status)

        def answer(self, status):
            data = owner.raw if owner.raw is not None else json.dumps(owner.view).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    owner = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    owner.view, owner.status = {"id": "r1", "state": "running", "traffic_share": 0.5}, 200
    owner.raw, owner.asked, owner.reports, owner.refuses = None, [], [], None
    owner.url = f"http://127.0.0.1:{owner.server_address[1]}"
    thread = threading.Thread(target=owner.serve_forever, args=(0.02,))
    thread.start()
    yield owner
    owner.shutdown()
    owner.server_close()
    thread.join()


@pytest.fixture
def router(server, clock):
    with Router(server.url, "r1", refresh=30, max_age=60, key="hsk_a_b") as made:
        yield made


def new_model(router):
    return {u for u in USERS if router.route(u).arm == "candidate"}


def test_it_splits_like_assign_and_marks_what_counts(router, server):
    assert new_model(router) == {u for u in USERS if assign(u, "r1", 0.5) == "candidate"}
    assert router.route("u1").counts
    before = new_model(router)
    server.view["traffic_share"] = 0.8
    router._look()
    assert before < new_model(router)


@pytest.mark.parametrize("state", ["rolled_back", "aborted"])
def test_a_stopped_rollout_stays_stopped(router, server, clock, state):
    server.view.update(state=state, traffic_share=0.5)  # even with a wrong share
    router._look()
    assert not new_model(router) and router.state == state
    assert router.route("u1") == Route("control", False)
    clock.go(10_000)
    assert router.state == state


def test_a_completed_rollout_needs_no_server(router, server, clock):
    server.view.update(state="completed", traffic_share=1.0)
    router._look()
    clock.go(10_000)
    assert len(new_model(router)) == len(USERS)
    assert not router.route("u1").counts


def test_an_old_answer_is_not_used(router, server, clock):
    server.status = 503
    clock.go(59)
    router._look()
    assert new_model(router)  # a short failure changes nobody's model
    clock.go(2)
    assert not new_model(router) and router.state == "unknown"
    assert router.route("u1") == Route("control", False)
    server.status = 200
    router._look()
    assert new_model(router)


def test_age_counts_from_the_question_and_survives_sleep_and_clock_changes(router, clock):
    clock.clock += 61  # the machine slept: one clock stood still
    assert router.share == 0
    clock.clock -= 5000  # somebody set the clock back
    assert router.share == 0.5
    clock.ticks += 61
    assert router.share == 0


@pytest.mark.parametrize(
    "change",
    [
        {"traffic_share": 1.5},
        {"traffic_share": -0.1},
        {"traffic_share": float("nan")},
        {"traffic_share": True},
        {"traffic_share": "0.9"},
        {"traffic_share": None},
        {"state": "paused", "traffic_share": 0.9},
        {"state": "completed", "traffic_share": 0.4},
        {"id": "r2", "traffic_share": 0.9},
    ],
)
def test_a_strange_answer_is_no_answer(router, server, clock, change):
    server.view.update(change)
    router._look()
    assert router.share == 0.5
    clock.go(61)
    router._look()
    assert router.share == 0


@pytest.mark.parametrize("raw", [b"", b"[]", b"<html>", b"\xff", b"[" * 100_000])
def test_an_unreadable_answer_does_not_stop_the_router(router, server, clock, raw):
    server.raw = raw
    clock.go(61)
    router._look()
    assert router.share == 0
    server.raw = None
    router._look()
    assert router.share == 0.5


def test_it_starts_without_a_server(clock, caplog):
    with Router("http://127.0.0.1:1", "r1", key="hsk_a_secret", timeout=0.2) as router:
        assert not new_model(router)
    assert "All get the old model" in caplog.text and "secret" not in caplog.text


@pytest.mark.parametrize("unit", [None, "", 7, "\ud800", b"x", ["u1"]])
def test_route_never_raises(router, unit):
    assert router.route(unit) == Route("control", False)


def test_changes_are_told_once(router, server, clock, caplog):
    caplog.clear()
    router._look()
    assert not caplog.records
    server.view["state"] = "rolled_back"
    router._look()
    router._look()
    assert [r.getMessage() for r in caplog.records] == [
        "Hindsight router: rolled_back, 0% new model"
    ]


def test_the_background_thread_follows_and_ends(server, monkeypatch):
    router = Router(server.url, "r1", refresh=0.02, max_age=5)
    (thread,) = [t for t in threading.enumerate() if t.name == "hindsight-router"]
    monkeypatch.setattr(module, "AFTER", 0.1)
    server.view["state"] = "aborted"
    thread.join(10)
    assert not thread.is_alive() and router.state == "aborted"


def test_a_copied_process_follows_again(router, monkeypatch):
    begun = []
    monkeypatch.setattr(router, "_begin", lambda: begun.append(1))
    copy = os.getpid() + 1
    monkeypatch.setattr(module.os, "getpid", lambda: copy)
    router.route("u1")
    assert begun


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_worker_sees_the_stop(server):
    with Router(server.url, "r1", refresh=0.05, max_age=5) as router:
        child = os.fork()
        if not child:
            import time

            until = time.monotonic() + 10
            while time.monotonic() < until and router.route("u1") and router.state != "aborted":
                time.sleep(0.05)
            os._exit(0 if router.state == "aborted" else 1)
        server.view["state"] = "aborted"
        assert os.waitpid(child, 0)[1] == 0


@pytest.mark.parametrize(
    "change", [{"refresh": 0}, {"refresh": 40}, {"max_age": float("inf")}, {"timeout": 0}]
)
def test_settings_are_checked(change):
    with pytest.raises(ContractError):
        Router("http://127.0.0.1:1", "r1", **{"refresh": 10, "max_age": 60, **change})


def told(server):
    last = server.reports[-1]
    return tuple(last[k] for k in ("state", "share", "candidate", "control", "without_id"))


def test_it_reports_what_it_did_and_confirms_a_stop_at_once(router, server):
    assert [r["state"] for r in server.reports] == ["unknown", "running"]
    new = len(new_model(router))
    router.route(None)
    router._look()
    assert told(server) == ("running", 0.5, new, len(USERS) + 1 - new, 1)
    server.view["state"] = "aborted"
    before = len(server.reports)
    router._look()  # hears of the stop, follows it, and says so
    assert len(server.reports) == before + 2 and told(server) == ("aborted", 0, 0, 0, 0)
    new_model(router)
    router._look()
    assert told(server) == ("aborted", 0, 0, len(USERS), 0)
    assert "u1" not in json.dumps(server.reports)  # user ids stay here


def test_requests_during_an_outage_are_not_mixed_with_others(router, server, clock):
    new_model(router)
    clock.go(61)
    router.route("u1")
    router._look()
    first, second = server.reports[-2:]
    assert (first["state"], first["candidate"], first["control"]) == ("unknown", 0, 1)
    assert (second["state"], second["candidate"], second["control"]) == ("running", 0, 0)


@pytest.mark.parametrize("status", [403, 404, 405, 501])
def test_it_follows_without_the_right_to_report(server, clock, caplog, status):
    server.refuses = status
    with Router(server.url, "r1", refresh=30, max_age=60, key="hsk_a_b") as router:
        assert new_model(router) and "role 'router'" in caplog.text
        router._look()
        server.view["state"] = "aborted"
        router._look()
        assert not new_model(router)
    assert len(server.reports) == 1 and server.asked[0] == ("/api/rollouts/r1", "Bearer hsk_a_b")


@pytest.mark.parametrize("status", [409, 422, 500])
def test_a_refused_report_neither_hides_a_stop_nor_ends_the_reports(router, server, status):
    server.refuses, server.view["state"] = status, "aborted"
    router._look()
    assert router.state == "aborted" and not new_model(router)
    server.refuses = None
    router._look()
    assert told(server)[0] == "aborted" and len(server.asked) == 1


def test_goodbye_is_said_once(server, clock):
    router = Router(server.url, "r1", refresh=30, max_age=60, name="shop")
    router.close()
    router.close()
    assert [r["leaving"] for r in server.reports] == [False, False, True]
    assert server.reports[-1]["name"] == "shop"


def test_a_copy_has_its_own_name_and_counts(router, server, monkeypatch):
    new_model(router)
    monkeypatch.setattr(router, "_begin", lambda: None)
    copy = os.getpid() + 1
    monkeypatch.setattr(module.os, "getpid", lambda: copy)
    router.route("u1")
    router._look()
    assert server.reports[-1]["router"] != server.reports[0]["router"]
    assert sum(told(server)[2:4]) == 1
    monkeypatch.undo()


def outcomes(router):
    """Fallbacks and requests that nobody knows the end of, or None if it cannot tell."""
    said = json.loads(router._report()[1])
    return (said["fallbacks"], said["pending"]) if "fallbacks" in said else None


NEW = next(u for u in USERS if assign(u, "r1", 0.5) == "candidate")


def test_a_request_counts_as_known_only_once_its_end_is(server, router):
    assert outcomes(router) is None  # nothing seen yet
    first, second = (router.route(NEW, watched=True) for _ in range(2))
    assert outcomes(router) == (0, 2)
    router.settled(first, True)
    assert outcomes(router) == (0, 1)
    router.settled(second, False)
    assert outcomes(router) == (1, 0)
    router.route(NEW)  # by someone who does not promise to tell
    assert outcomes(router) is None


def test_silence_means_reached_only_after_a_while(router, clock):
    for _ in range(3):
        router.route(NEW, watched=True, within=10)
    router.fell_back()
    assert outcomes(router) == (1, 2)
    clock.ticks += 9
    router.route(NEW, watched=True, within=10)
    assert outcomes(router) == (1, 3)
    clock.ticks += 2
    assert outcomes(router) == (1, 1)
    router.fell_back()
    assert outcomes(router) == (2, 0)
    router.fell_back()  # it took longer, so it was taken for reached
    assert outcomes(router) == (3, 0)
    for _ in range(5):
        router.fell_back()
    assert outcomes(router) == (4, 0)  # never more than there were


def test_an_end_from_before_a_change_of_share_does_not_count(server, router):
    before = router.route(NEW, watched=True)
    router.route(NEW, watched=True, within=10)
    server.view = {**server.view, "traffic_share": 0.6}
    router._look()
    router.route(NEW, watched=True)
    router.settled(before, False)
    router.fell_back()
    assert outcomes(router) == (0, 1)


def test_an_older_server_still_gets_its_reports(server, router, caplog):
    for user in USERS:
        router.route(user, watched=True)
    server.refuses = 422  # it knows no fallbacks
    router._look()
    assert "fallbacks" in server.reports[-1] and "server is older" in caplog.text
    server.refuses = None
    router._look()
    assert "fallbacks" not in server.reports[-1] and server.reports[-1]["candidate"] > 0
