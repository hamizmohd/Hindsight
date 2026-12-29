"""What a server in between can get wrong: mixing up, repeating, or cutting off requests."""

import http.client
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest
from ports import reserved_port
from test_proxy import Fixed, Model, ask, running

from hindsight import upstream
from hindsight.proxy import Proxy

NEW = {"X-User": "new1"}


@contextmanager
def scripted(*turns):
    """A model that does exactly what each connection's function says."""
    listener, errors = socket.create_server(("127.0.0.1", 0)), []

    def work():
        for turn in turns:
            link, _ = listener.accept()
            link.settimeout(10)
            try:
                turn(link)
            except Exception as exc:
                errors.append(exc)
            link.close()

    thread = threading.Thread(target=work)
    thread.start()
    yield f"http://127.0.0.1:{listener.getsockname()[1]}"
    thread.join(20)
    listener.close()
    assert not thread.is_alive() and not errors, errors


@contextmanager
def front(new, old=None, **kw):
    with reserved_port() as offline:
        app = Proxy(
            Fixed(),
            candidate=new,
            control=old or f"http://127.0.0.1:{offline}",
            header="X-User",
            **kw,
        )
        with running(app) as port:
            yield port


def head(link):
    data = b""
    while b"\r\n\r\n" not in data:
        data += link.recv(1)
    return data


OK = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"


def test_answers_are_never_mixed_up():
    old, new = Model(b"old"), Model(b"new")
    with (
        running(old) as a,
        running(new) as b,
        front(f"http://127.0.0.1:{b}", f"http://127.0.0.1:{a}") as port,
    ):

        def visit(i):
            link = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
            for n in range(15):
                kind = "new" if (i + n) % 2 else "old"
                text = f"{kind}-{i}-{n}-".encode() * (1 + 3000 * (n % 3))
                link.request("POST", "/", text, {"X-User": f"{kind}{i}"})
                answer = link.getresponse()
                assert answer.read() == text and answer.headers["x-model"] == kind
            link.close()

        with ThreadPoolExecutor(12) as pool:
            list(pool.map(visit, range(12)))


def test_a_kept_connection_that_closed_is_replaced():
    def once(link):
        head(link)
        link.sendall(OK)

    def closes_on_the_second(link):
        once(link)
        head(link)  # reads the next request and hangs up

    with scripted(closes_on_the_second, once, closes_on_the_second) as new, front(new) as port:
        assert ask(port, headers=NEW)[1] == b"ok"
        assert ask(port, headers=NEW)[1] == b"ok"  # reading again is harmless
        time.sleep(0.2)  # the connection was closed after its answer, so a new one is opened
        assert ask(port, headers=NEW)[1] == b"ok"
        assert ask(port, "/", "POST", b"pay", NEW)[0].status == 502  # paying again is not


def test_an_early_answer_to_a_long_upload():
    def refuses(link):
        head(link)
        link.sendall(b"HTTP/1.1 413 Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        while link.recv(1 << 20):
            pass

    with (
        scripted(refuses) as new,
        front(new) as port,
        socket.create_connection(("127.0.0.1", port), timeout=10) as visitor,
    ):
        visitor.sendall(
            b"POST / HTTP/1.1\r\nHost: x\r\nX-User: new1\r\nContent-Length: 9\r\n\r\nab"
        )
        assert visitor.recv(4096).startswith(b"HTTP/1.1 413")


def test_a_visitor_who_leaves_during_an_upload():
    got = []

    def listens(link):
        head(link)
        while piece := link.recv(1000):
            got.append(piece)

    with (
        scripted(listens) as new,
        front(new) as port,
        socket.create_connection(("127.0.0.1", port), timeout=10) as visitor,
    ):
        visitor.sendall(b"POST / HTTP/1.1\r\nHost: x\r\nX-User: new1\r\n")
        visitor.sendall(b"Transfer-Encoding: chunked\r\n\r\n2\r\nab\r\n")
        time.sleep(0.3)
    assert b"".join(got) == b"2\r\nab\r\n"  # without the mark that ends a complete body


def test_a_slow_upload_is_not_a_silent_model():
    def patient(link):
        data = head(link)
        while not data.endswith(b"0\r\n\r\n"):
            data += link.recv(1000)
        link.sendall(OK)

    def slowly():
        for _ in range(8):
            time.sleep(0.3)
            yield b"x"

    with scripted(patient) as new, front(new, timeout=2) as port:
        assert ask(port, "/", "POST", slowly(), NEW)[1] == b"ok"


def test_notices_and_answers_without_a_length():
    def old_style(link):
        head(link)
        link.sendall(
            b"HTTP/1.1 103 Early Hints\r\nLink: x\r\n\r\nHTTP/1.0 200 OK\r\n\r\nto the end"
        )

    with scripted(old_style) as new, front(new) as port:
        assert ask(port, headers=NEW)[1] == b"to the end"


@pytest.mark.parametrize("raw", [b"nonsense\r\n\r\n", b"HTTP/1.1 200 OK\r\nX: " + b"y" * 200_000])
def test_a_model_that_speaks_nonsense(raw):
    def babble(link):
        head(link)
        link.sendall(raw)

    with scripted(babble) as new, front(new) as port:
        assert ask(port, "/", "POST", b"x", NEW)[0].status == 502


def test_a_failed_encryption_goes_to_the_current_model(monkeypatch):
    monkeypatch.setattr(upstream, "CONNECT", 5.0)
    with running(Model(b"old")) as a:
        plain = f"127.0.0.1:{a}"
        with front(f"https://{plain}", f"http://{plain}") as port:
            assert ask(port, headers=NEW)[1] == b"old"


def test_it_is_not_an_open_proxy():
    with (
        running(Model(b"new")) as b,
        front(f"http://127.0.0.1:{b}") as port,
        socket.create_connection(("127.0.0.1", port), timeout=10) as visitor,
    ):
        visitor.sendall(b"CONNECT example.com:443 HTTP/1.1\r\nHost: example.com\r\n\r\n")
        assert b" 405 " in visitor.recv(100)
