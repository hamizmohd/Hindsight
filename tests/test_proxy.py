"""The forwarding server, between real sockets."""

import asyncio
import gzip
import http.client
import socket
import sys
import threading
import time
from contextlib import contextmanager

import pytest
import uvicorn

from hindsight.cli import main
from hindsight.errors import ContractError
from hindsight.proxy import Proxy
from hindsight.router import Route
from hindsight.upstream import origin


class Fixed:
    """A router whose answer a test decides."""

    state = "running"

    def __init__(self):
        self.asked, self.stopped, self.fallbacks, self.watched = [], False, 0, 0
        self.reached = 0

    def fell_back(self):
        self.fallbacks += 1

    def settled(self, route, reached):
        assert route.arm == "candidate"
        self.reached += reached
        self.fallbacks += not reached

    def route(self, unit, *, watched=False, within=None):
        self.asked.append(unit)
        self.watched += watched
        if unit is None or self.stopped:
            return Route("control", False)
        return Route("candidate" if unit.startswith("new") else "control", True)

    def close(self):
        pass


@contextmanager
def running(app):
    listener = socket.create_server(("127.0.0.1", 0))
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            log_level="critical",
            ws="none",
            proxy_headers=False,
            timeout_graceful_shutdown=3,  # see hindsight.cli.STOPPING
        )
    )
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]})
    thread.start()
    while not server.started:
        time.sleep(0.01)
    try:
        yield listener.getsockname()[1]
    finally:
        server.should_exit = True
        thread.join()
        listener.close()


class Model:
    """An upstream that remembers what reached it."""

    def __init__(self, name):
        self.name, self.seen, self.left = name, [], threading.Event()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            while (await receive())["type"] != "lifespan.shutdown":
                await send({"type": "lifespan.startup.complete"})
            await send({"type": "lifespan.shutdown.complete"})
            return
        body, more = b"", True
        while more:
            message = await receive()
            body += message.get("body", b"")
            more = message.get("more_body", False)
        self.seen.append((scope["method"], scope["raw_path"], scope["query_string"], body))
        self.headers = [(k, v) for k, v in scope["headers"]]
        headers = [(b"set-cookie", b"a=1"), (b"set-cookie", b"b=2"), (b"x-model", self.name)]
        if scope["path"] == "/zip":
            data = gzip.compress(b"hello")
            headers += [(b"content-encoding", b"gzip"), (b"content-length", b"%d" % len(data))]
        elif scope["path"] == "/go":
            data = b""
            headers += [(b"location", b"http://elsewhere/")]
        else:
            data = body or self.name
        status = {"/go": 302, "/bad": 500}.get(scope["path"], 200)
        await send({"type": "http.response.start", "status": status, "headers": headers})
        if scope["path"] == "/stream":
            await send({"type": "http.response.body", "body": b"first", "more_body": True})
            while (await receive())["type"] != "http.disconnect":
                pass
            self.left.set()
            return
        await send({"type": "http.response.body", "body": data})


@pytest.fixture(scope="module")
def world():
    old, new, router = Model(b"old"), Model(b"new"), Fixed()
    with running(old) as a, running(new) as b:
        app = Proxy(
            router,
            control=f"http://127.0.0.1:{a}",
            candidate=f"http://127.0.0.1:{b}",
            header="X-User",
            timeout=5,
        )
        with running(app) as port:
            yield port, old, new, router


def ask(port, path="/", method="GET", body=None, headers=None, **kw):
    link = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    link.request(method, path, body, headers or {}, **kw)
    answer = link.getresponse()
    data = answer.read()
    link.close()
    return answer, data


def test_each_user_reaches_their_model(world):
    port, old, new, _ = world
    for user, model in (("new1", new), ("old1", old)):
        answer, data = ask(port, headers={"X-User": user})
        assert (answer.status, data) == (200, model.name)
        arm = "candidate" if model is new else "control"
        assert dict(model.headers)[b"x-hindsight-arm"] == arm.encode()


def test_requests_and_answers_pass_unchanged(world):
    port, _, new, _ = world
    path = "/a%2Fb/%C3%A9//c;d?q=1&q=%20+x"
    big = bytes(range(256)) * 20_000
    answer, data = ask(port, path, "PUT", big, {"X-User": "new1"})
    assert data == big and new.seen[-1][:3] == ("PUT", *(p.encode() for p in path.split("?")))
    assert answer.headers.get_all("set-cookie") == ["a=1", "b=2"]
    pieces = iter([b"one", b"two"])
    assert ask(port, "/", "POST", pieces, {"X-User": "new1"}, encode_chunked=False)[1] == b"onetwo"
    answer, data = ask(port, "/zip", headers={"X-User": "new1"})
    assert answer.headers["content-encoding"] == "gzip" and gzip.decompress(data) == b"hello"
    answer, _ = ask(port, "/go", headers={"X-User": "new1"})
    assert (answer.status, answer.headers["location"]) == (302, "http://elsewhere/")
    assert ask(port, "/bad", headers={"X-User": "new1"})[0].status == 500
    assert ask(port, "/", "HEAD", headers={"X-User": "new1"})[1] == b""


def test_visitors_cannot_choose_or_claim_a_model(world):
    port, old, _, router = world
    for name in ("X-Hindsight-Arm", "X_Hindsight_Arm"):
        ask(port, headers={name: "candidate"})
        assert router.asked[-1] is None
        assert not [k for k, _ in old.headers if b"hindsight" in k]
    link = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    link.putrequest("GET", "/")
    link.putheader("X-User", "old1")
    link.putheader("X-User", "new1")
    link.endheaders()
    assert link.getresponse().read() == b"old" and router.asked[-1] is None
    link.close()


def test_connection_headers_end_here_and_the_visitor_is_named(world):
    port, _, new, _ = world
    sent = {
        "X-User": "new1", "Connection": "close, x-private", "X-Private": "1", "TE": "trailers",
        "X-Forwarded-For": "9.9.9.9", "Host": "shop.example",
    }  # fmt: skip
    ask(port, headers=sent)
    got = dict(new.headers)
    assert b"x-private" not in got and b"te" not in got
    assert got[b"x-forwarded-for"] == b"9.9.9.9, 127.0.0.1"
    assert (got[b"x-forwarded-host"], got[b"x-forwarded-proto"]) == (b"shop.example", b"http")


def test_an_answer_streams_and_a_visitor_who_leaves_stops_the_model(world):
    port, _, new, _ = world
    link = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    link.request("GET", "/stream", headers={"X-User": "new1"})
    assert link.getresponse().read1(100) == b"first"  # before the model has finished
    link.sock and link.sock.close()
    link.close()
    assert new.left.wait(10)


@pytest.mark.parametrize("command", ["serve", "route"])
def test_a_connection_that_was_cut_does_not_keep_the_server_from_stopping(
    monkeypatch, tmp_path, command
):
    """On Windows, Python then fails to count it as closed. Here that happens every time."""
    servers, port = [], free()

    class Known(uvicorn.Server):
        def __init__(self, config):
            super().__init__(config)
            servers.append(self)

    def cut(*_):
        raise ConnectionResetError

    monkeypatch.setattr(uvicorn, "Server", Known)
    monkeypatch.setattr(sys.modules["uvicorn.main"], "Server", Known)  # for uvicorn.run
    monkeypatch.setattr("hindsight.cli.STOPPING", 1)
    words = {
        "serve": ["serve", "--db", str(tmp_path / "a.db")],
        "route": [
            "route",
            "r",
            "--server",
            "http://127.0.0.1:9",
            "--decide-only",
            "--user-header",
            "X",
        ],
    }[command]
    thread = threading.Thread(target=main, args=([*words, "--port", str(port)],), daemon=True)
    thread.start()
    end = time.monotonic() + 30
    while not (servers and servers[0].started) and time.monotonic() < end:
        time.sleep(0.02)
    with socket.create_connection(("127.0.0.1", port)) as visitor:
        visitor.sendall(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        assert visitor.recv(1000)
        monkeypatch.setattr(socket.socket, "shutdown", cut)
        servers[0].should_exit = True
        thread.join(15)
    assert not thread.is_alive()


def test_health(world):
    answer, data = ask(world[0], "/_hindsight/healthz")
    assert answer.status == 200 and data == b'{"status": "ok", "following": true}'


def free():
    with socket.create_server(("127.0.0.1", 0)) as taken:
        return taken.getsockname()[1]


def test_when_a_model_is_down(offline_port):
    old = Model(b"old")
    with running(old) as a:
        down = f"http://127.0.0.1:{offline_port}"
        there = f"http://127.0.0.1:{a}"
        with running(Proxy(router := Fixed(), control=there, candidate=down, cookie="uid")) as port:
            # The current model answers, once, but the request still counts for the new one.
            sent = {"Cookie": "a=b; uid=new1"}
            assert ask(port, "/", "POST", b"pay", sent)[1] == b"pay"
            assert [s[3] for s in old.seen] == [b"pay"]
            assert dict(old.headers)[b"x-hindsight-arm"] == b"candidate"
            assert ask(port, headers={"Cookie": "uid=ana"})[1] == b"old" and router.fallbacks == 1
        router = Fixed()
        with running(Proxy(router, control=down, candidate=there, cookie="uid")) as port:
            assert ask(port)[0].status == 502  # nobody else is sent to the new model
        assert router.fallbacks == 0


def test_a_request_that_may_have_arrived_is_not_repeated():
    old, hits, over = Model(b"old"), [], threading.Event()
    listener = socket.create_server(("127.0.0.1", 0))

    def cut():
        for answer in (b"", b"HTTP/1.1 200 OK\r\ncontent-length: 99\r\n\r\nhalf", None):
            link, _ = listener.accept()
            link.recv(65536)
            hits.append(1)
            if answer is None:
                over.wait(30)  # silent for longer than the proxy waits
            else:
                link.sendall(answer)
            link.close()

    thread = threading.Thread(target=cut)
    thread.start()
    new = f"http://127.0.0.1:{listener.getsockname()[1]}"
    router = Fixed()
    with running(old) as a:
        app = Proxy(router, control=f"http://127.0.0.1:{a}", candidate=new, cookie="u", timeout=2)
        with running(app) as port:
            sent = {"Cookie": "u=new1"}
            assert ask(port, "/", "POST", b"pay", sent)[0].status == 502
            with pytest.raises(http.client.IncompleteRead):
                ask(port, headers=sent)
            assert ask(port, headers=sent)[0].status == 504
            over.set()
    thread.join()
    listener.close()
    assert len(hits) == 3 and not old.seen and not router.fallbacks
    assert router.reached == 3


def test_it_is_known_at_once_whether_the_new_model_was_reached():
    """A slow answer keeps nobody waiting for that."""
    router, asked, go = Fixed(), threading.Event(), threading.Event()

    async def slow(scope, receive, send):
        if scope["type"] != "http":
            return
        asked.set()
        await asyncio.to_thread(go.wait, 20)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    with running(slow) as new:
        there = f"http://127.0.0.1:{new}"
        with running(Proxy(router, control=there, candidate=there, cookie="u")) as port:
            visit = threading.Thread(
                target=ask, args=(port,), kwargs={"headers": {"Cookie": "u=new"}}
            )
            visit.start()
            assert asked.wait(20)
            assert (router.reached, router.fallbacks) == (1, 0)
            go.set()
            visit.join()
    assert (router.reached, router.fallbacks) == (1, 0)


def test_who_leaves_while_the_new_model_does_not_answer_the_door_did_not_reach_it(
    monkeypatch, offline_port
):
    """Otherwise a dead machine looks fine wherever visitors have little patience."""
    router, trying = Fixed(), threading.Event()

    async def nobody(self, target):
        trying.set()
        await asyncio.sleep(60)

    monkeypatch.setattr("hindsight.upstream.Client._open", nobody)
    down = f"http://127.0.0.1:{offline_port}"
    with running(Proxy(router, control=down, candidate=down, cookie="u")) as port:
        link = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        link.request("GET", "/", headers={"Cookie": "u=new"})
        assert trying.wait(20)
        link.close()
        for _ in range(200):
            if router.fallbacks:
                break
            time.sleep(0.05)
    assert (router.reached, router.fallbacks) == (0, 1)


@pytest.mark.parametrize("url", ["shop", "ftp://x", "http://x/path", "http://u:p@x", "http://x?q"])
def test_addresses_are_checked(url):
    with pytest.raises(ContractError):
        origin(url, "control")


def test_mistakes_stop_the_command(capsys):
    start = ["route", "r1", "--server", "http://127.0.0.1:1", "--user-header", "x"]
    same = ["--control", "http://a", "--candidate", "http://a"]
    assert main([*start, *same]) == 3
    assert "same address" in capsys.readouterr().err
