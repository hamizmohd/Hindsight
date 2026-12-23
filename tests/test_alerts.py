"""Alerts against a real receiver on this computer."""

import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient
from test_rollout_api import BASE, PLAN, approved, arm

from hindsight import alerts as module
from hindsight import service
from hindsight.alerts import Alerts, check_url, signature
from hindsight.api import create_app
from hindsight.errors import ContractError
from hindsight.store import Store


@contextmanager
def receiver(*answers):
    """Collects what arrives. `answers` are the status codes to give first, then 200."""
    got, codes = [], list(answers)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            code = codes.pop(0) if codes else 200
            got.append((code, dict(self.headers), body))
            self.send_response(code)
            if code == 302:
                self.send_header("Location", "/elsewhere")
            self.end_headers()

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/hook/secret-path", got
    finally:
        server.shutdown()
        server.server_close()


def types(got):
    return [json.loads(body)["type"] for _, _, body in got]


def ready(store, url, secret=None):
    made = Alerts(store, url, secret)
    made._seen = store.alert_position()
    return made


def harmful(store, name="Offer model"):
    rollout = service.start_rollout(store, approved(store, name=name), PLAN, "ann")
    service.observe(store, rollout["id"], "k", arm(4000, 0.05, 0.2), arm(16000), "ann")
    return rollout["id"]


def test_a_rollback_is_sent_once_and_survives_a_restart(tmp_path):
    store = Store(tmp_path / "a.db")
    with receiver() as (url, got):
        first = ready(store, url)
        rollout = harmful(store)
        assert first.deliver() == 2
        assert types(got) == ["evaluation.finished", "rollout.rolled_back"]
        message = json.loads(got[1][2])
        assert message["subject"] == rollout and message["name"] == "Offer model"
        assert "rolled back" in message["text"] and "router" in message["text"]
        assert ready(store, url).deliver() == 0  # a new process continues where this one stopped
    assert store.verify_events()["ok"]


def test_old_history_is_not_sent_when_alerts_are_first_switched_on(tmp_path):
    store = Store(tmp_path / "a.db")
    harmful(store)
    with receiver() as (url, got):
        assert ready(store, url).deliver() == 0
        assert got == []


def test_an_unreachable_receiver_delays_alerts_and_loses_none(tmp_path):
    store = Store(tmp_path / "a.db")
    with receiver(503, 429) as (url, got):
        sender = ready(store, url)
        harmful(store)
        for _ in range(2):
            with pytest.raises(OSError):
                sender.deliver()
        assert sender.deliver() == 2
        assert types(got)[-2:] == ["evaluation.finished", "rollout.rolled_back"]
        assert sender.last_error is None


@pytest.mark.parametrize("code", [404])
def test_a_refused_alert_does_not_block_the_next_one(tmp_path, code):
    store = Store(tmp_path / "a.db")
    with receiver(code) as (url, got):
        sender = ready(store, url)
        harmful(store)
        assert sender.deliver() == 1
        assert types(got) == ["evaluation.finished", "rollout.rolled_back"]


def test_an_alert_more_than_a_day_old_is_dropped(tmp_path, monkeypatch):
    store = Store(tmp_path / "a.db")
    with receiver() as (url, got):
        sender = ready(store, url)
        harmful(store)
        monkeypatch.setattr(module, "TOO_OLD", -module.TOO_OLD)
        assert sender.deliver() == 0 and got == []


def test_a_wrong_traffic_split_is_sent_once(tmp_path):
    store = Store(tmp_path / "a.db")
    with receiver() as (url, got):
        sender = ready(store, url)
        rollout = service.start_rollout(store, approved(store), PLAN, "ann")["id"]
        for key in "ab":
            view = service.observe(store, rollout, key, arm(5000), arm(5000), "ann")
        assert view["state"] == "running"
        sender.deliver()
        assert types(got) == ["evaluation.finished", "rollout.split_mismatch"]
    assert store.verify()["ok"]


def test_messages_are_signed_and_names_cannot_mention_people(tmp_path):
    store = Store(tmp_path / "a.db")
    with receiver() as (url, got):
        sender = ready(store, url, "s3cret")
        approved(store, name="<!channel> & co")
        sender.deliver()
        _, headers, body = got[0]
        expected = signature("s3cret", headers["X-Hindsight-Timestamp"], body)
        assert headers["X-Hindsight-Signature"] == f"sha256={expected}"
        assert "&lt;!channel&gt; &amp; co" in json.loads(body)["text"]


def test_the_address_must_be_safe():
    assert check_url("https://hooks.example.com/x") == "hooks.example.com"
    assert check_url("http://127.0.0.1:9000/x") == "127.0.0.1"
    for bad in (
        "http://example.com/x",
        "file:///etc/passwd",
        "hooks.example.com",
        "https://",
        "https://me:pw@example.com/x",
        "https://example.com/a b",
        "https://example.com/ä",
    ):
        with pytest.raises(ContractError):
            check_url(bad)


def test_the_server_sends_by_itself_and_only_admins_see_the_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "POLL_SECONDS", 0.05)
    with receiver() as (url, got):
        app = create_app(tmp_path / "a.db", token="t", webhook=url)
        with TestClient(app, base_url=BASE) as client:
            admin = {"Authorization": "Bearer t"}
            made = client.post("/api/keys", json={"name": "bo", "role": "viewer"}, headers=admin)
            viewer = {"Authorization": f"Bearer {made.json()['secret']}"}
            assert client.get("/api/alerts", headers=viewer).status_code == 403
            assert client.post("/api/alerts/test", headers=viewer).status_code == 403
            tested = client.post("/api/alerts/test", headers=admin)
            assert tested.status_code == 200 and tested.json()["last_sent"]
            assert "secret-path" not in tested.text  # the full address is a secret
            harmful(Store(tmp_path / "a.db"))  # as the command line would
            end = time.monotonic() + 10
            while len(got) < 3 and time.monotonic() < end:
                time.sleep(0.05)
        assert types(got) == ["test", "evaluation.finished", "rollout.rolled_back"]


def test_a_failed_test_alert_says_why(tmp_path):
    with receiver(404) as (url, _):
        app = create_app(tmp_path / "a.db", webhook=url)
        with TestClient(app, base_url=BASE, client=("127.0.0.1", 1)) as client:
            answer = client.post("/api/alerts/test")
            assert answer.status_code == 422 and "answered 404" in answer.json()["detail"]
    with TestClient(create_app(tmp_path / "b.db"), base_url=BASE, client=("127.0.0.1", 1)) as c:
        assert c.get("/api/alerts").json() == {"configured": False}
        assert c.post("/api/alerts/test").status_code == 409


def test_a_failure_alert_never_quotes_customer_data():
    event = {
        "seq": 1, "at": "2026-01-01T00:00:00+00:00", "action": "evaluation.failed", "subject": "e",
        "project": "p", "origin": "api", "name": "@everyone [x](https://evil.invalid)",
        "detail": {"error": "l.csv: contains 'jane@example.test'"},
    }  # fmt: skip
    text = Alerts._message(event)["text"]
    assert "jane" not in text and "Open Hindsight for the reason" in text
    assert "@everyone" not in text and "](" not in text


def test_a_local_receiver_is_reached_past_a_proxy_and_redirects_are_tried_again(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.delenv("no_proxy", raising=False)
    with receiver(302, 200) as (url, got):
        store = Store(tmp_path / "a.db")
        alerts = ready(store, url)
        harmful(store)
        with pytest.raises(OSError):
            alerts.deliver()
        alerts.deliver()
        assert "rollout.rolled_back" in types(got)
