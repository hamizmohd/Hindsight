"""Tell people when something was decided, by posting to one web address.

The audit trail is the queue. Every change is recorded there in the same transaction that makes
it, so an alert cannot be lost by a crash, and changes made on the command line are sent too.
Delivery is at least once: the receiver can drop repeats by `id`.

The address comes only from the server's own settings, never from the web interface or the API.
So nobody with a key can make the server send requests to a place of their choosing.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import logging
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

from .errors import ContractError
from .store import Store

log = logging.getLogger("hindsight.alerts")

ACTIONS = (
    "evaluation.finished",
    "evaluation.failed",
    "rollout.rolled_back",
    "rollout.split_mismatch",
    "rollout.unreachable",
    "rollout.completed",
    "rollout.aborted",
    "rollout.aged",
    "rollout.watch_mismatch",
    "rollout.router_problem",
    "rollout.router_followed",
    "recheck.late",
    "recheck.refused",
)
VERDICTS = {
    "approve": "was approved",
    "block": "was blocked",
    "insufficient_evidence": "could not be judged: not enough evidence",
}
RECHECKED = {
    "approve": "was checked again and still passes",
    "block": "was checked again and is now blocked",
    "insufficient_evidence": "was checked again, without enough evidence for an answer",
}
MESSAGES = {
    "recheck.late": "got no new log to be checked again",
    "recheck.refused": "could not be checked again: the new log is not usable",
    "evaluation.failed": "could not be evaluated",
    "rollout.rolled_back": "was rolled back. Check that your router sends it no traffic",
    "rollout.split_mismatch": "has a wrong traffic split. The rollout is on hold",
    "rollout.unreachable": "cannot be reached by many of its users. The rollout is on hold",
    "rollout.completed": "finished its rollout",
    "rollout.aborted": "had its rollout aborted. Check that your router sends it no traffic",
    "rollout.aged": "is no longer good enough",
    "rollout.watch_mismatch": "can no longer be compared with the old model",
    "rollout.router_problem": "was stopped, but may still get traffic",
    "rollout.router_followed": "gets no more traffic from any router that reports to Hindsight",
}
TOO_OLD = timedelta(days=1)  # a late alert about yesterday misleads more than it helps
POLL_SECONDS = 2.0
MAX_WAIT = 300.0
TIMEOUT = 10.0
LOCAL = {"localhost", "127.0.0.1", "::1"}


class _Refused(Exception):
    """The receiver understood the request and will not take it. Sending again cannot help."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # A redirect could carry the message to an address nobody configured.
    def redirect_request(self, *_: Any, **__: Any) -> None:
        return None


def check_url(url: str) -> str:
    try:
        parts = urlsplit(url)
        host = parts.hostname
        _ = parts.port
    except ValueError as exc:
        raise ContractError("HINDSIGHT_WEBHOOK_URL is not a valid address") from exc
    if not host or parts.scheme not in ("http", "https"):
        raise ContractError("HINDSIGHT_WEBHOOK_URL must start with https://")
    if parts.scheme == "http" and host not in LOCAL:
        raise ContractError("HINDSIGHT_WEBHOOK_URL must use https unless it is on this computer")
    if "@" in parts.netloc or not all("!" <= c <= "~" for c in url):
        raise ContractError("HINDSIGHT_WEBHOOK_URL may hold no user name, spaces or accents")
    return host


def signature(secret: str, timestamp: str, body: bytes) -> str:
    return hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256).hexdigest()


def _plain(text: str) -> str:
    """Chat tools turn <...>, @name and [a](b) into links and mentions, and users type names."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return text.replace("@", "@\u200b").replace("](", "]\u200b(")


class Alerts:
    def __init__(self, store: Store, url: str, secret: str | None = None):
        self.host = check_url(url)
        self._store, self._url, self._secret = store, url, secret
        handlers: list[Any] = [_NoRedirect]
        if urlsplit(url).scheme == "http":  # stays on this computer, also when a proxy is set
            handlers.append(urllib.request.ProxyHandler({}))
        self._opener = urllib.request.build_opener(*handlers)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._seen = 0
        self._leads = True
        self.last_sent: str | None = None
        self.last_error: str | None = None

    def start(self) -> None:
        self._seen = self._store.alert_position()
        self._thread = threading.Thread(target=self._run, name="alerts", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(TIMEOUT + 1)

    def status(self) -> dict[str, Any]:
        # Only the host: the full address of a chat webhook is itself a secret.
        return {
            "configured": True,
            "host": self.host,
            "signed": bool(self._secret),
            "elsewhere": not self._leads,  # another server sends them at the moment
            "last_sent": self.last_sent,
            "last_error": self.last_error,
        }

    def send_test(self) -> None:
        """Raises ContractError with a readable reason when it does not arrive."""
        text = "Test alert from Hindsight. Alerts are working."
        try:
            self._post({"id": 0, "type": "test", "text": text})
        except (_Refused, OSError, http.client.HTTPException) as exc:
            self.last_error = self._reason(exc)
            raise ContractError(f"The test alert did not arrive: {self.last_error}") from exc

    def _run(self) -> None:
        wait = POLL_SECONDS
        while not self._stop.wait(wait):
            try:
                self.deliver()
                wait = POLL_SECONDS
            except Exception as exc:  # the thread must survive anything, or alerts end silently
                self.last_error = self._reason(exc)
                log.warning("Alert not sent, will try again: %s", self.last_error)
                wait = min(wait * 2, MAX_WAIT)

    def deliver(self) -> int:
        """Send what is waiting, oldest first. Raises when the receiver cannot be reached."""
        server = self._store.server
        self._leads = server is None or server.leads("alerts")
        if not self._leads:
            return 0
        # Another server may have sent some since this one last did.
        self._seen = max(self._seen, self._store.alert_position())
        events, newest = self._store.alert_events(self._seen, ACTIONS)
        oldest = datetime.now(UTC) - TOO_OLD
        sent = 0
        for event in events:
            if self._stop.is_set():
                return sent
            if datetime.fromisoformat(event["at"]) < oldest:
                log.warning("Alert %s is over a day old and was not sent", event["seq"])
            else:
                try:
                    self._post(self._message(event))
                    sent += 1
                except _Refused as exc:
                    self.last_error = self._reason(exc)
                    log.error("Alert %s was refused: %s", event["seq"], self.last_error)
            self._seen = event["seq"]
            self._store.save_alert_position(self._seen)
        self._seen = max(self._seen, newest)
        return sent

    @staticmethod
    def _message(event: dict[str, Any]) -> dict[str, Any]:
        detail, action = event["detail"], event["action"]
        verdict = detail.get("verdict")
        if action == "evaluation.finished":
            words = VERDICTS if event["look"] is None else RECHECKED
            what = words.get(str(verdict), "was evaluated")
        else:
            what = MESSAGES[action]
        name = event["name"] or event["subject"]
        demo = "[Demo] " if event["origin"] == "demo" else ""
        # An error text can quote customer data from the file, so it is shown only in the app.
        reason = detail.get("reason") or (
            "Open Hindsight for the reason."
            if action in ("evaluation.failed", "recheck.refused")
            else ""
        )
        text = f"{demo}{name} {what}." + (f" {reason}" if reason else "")
        return {
            "id": event["seq"],
            "type": action,
            "at": event["at"],
            "subject": event["subject"],
            "project": event["project"],
            "name": name,
            "verdict": verdict,
            "demo": bool(demo),
            "text": _plain(text),
        }

    def _post(self, message: dict[str, Any]) -> None:
        body = json.dumps(message, ensure_ascii=False).encode()
        headers = {"Content-Type": "application/json", "User-Agent": "hindsight"}
        if self._secret:
            at = str(int(time.time()))
            headers["X-Hindsight-Timestamp"] = at
            headers["X-Hindsight-Signature"] = "sha256=" + signature(self._secret, at, body)
        request = urllib.request.Request(  # noqa: S310 - check_url allows http and https only
            self._url, body, headers, method="POST"
        )
        try:
            with self._opener.open(request, timeout=TIMEOUT):
                pass
        except urllib.error.HTTPError as exc:
            exc.close()
            if 400 <= exc.code < 500 and exc.code not in (408, 425, 429):
                raise _Refused(f"the receiver answered {exc.code}") from exc
            raise
        self.last_sent, self.last_error = datetime.now(UTC).isoformat(timespec="seconds"), None

    @staticmethod
    def _reason(exc: Exception) -> str:
        # Written without the address, which may hold a secret.
        if isinstance(exc, _Refused):
            return str(exc)
        if isinstance(exc, urllib.error.HTTPError):
            return f"the receiver answered {exc.code}"
        if isinstance(exc, TimeoutError):
            return "the receiver did not answer in time"
        if isinstance(exc, OSError):
            return "the receiver could not be reached"
        return type(exc).__name__
