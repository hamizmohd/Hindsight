"""Decides who meets the new model, following a rollout.

One rule stands above all others: when in doubt, the current model. An answer that is missing, old
or odd sends everyone to it, and a request never waits for the Hindsight server.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
import uuid
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from .errors import ContractError
from .sdk import Arm, Connection, ReportError, _number, _text, assign

__all__ = ["Route", "Router"]

log = logging.getLogger("hindsight")

ENDED = ("rolled_back", "aborted")
AFTER = 600.0  # seconds of reports after the end, to show that no request went the wrong way
CANNOT_REPORT = (403, 404, 405, 501)  # a key that may only read, or an older server
NOT_UNDERSTOOD = 422  # what a server before 2.9 says to a report with fallbacks


@dataclass(frozen=True)
class Route:
    arm: Arm
    counts: bool  # whether this request is part of the comparison and should be reported
    turn: int = field(default=0, compare=False, repr=False)  # of the counts it belongs to


@dataclass(frozen=True)
class _Seen:
    """What the server last said. Replaced as a whole, so readers need no lock."""

    share: float
    state: str
    ticks: float
    clock: float

    @property
    def final(self) -> bool:
        """Whether nothing can change any more. A holdback can still end, and so can its model."""
        return self.state in ENDED or (self.state == "completed" and self.share == 1)

    @property
    def lasting(self) -> bool:
        """Whether it holds without news. During a rollout, silence means the old model. After it,
        the old model may no longer be ready for everyone, so the last share stays."""
        return self.state != "running"

    def age(self) -> float:
        # Some systems stop the first clock while they sleep, and people can change the second.
        return max(time.monotonic() - self.ticks, time.time() - self.clock)


def _understand(view: dict[str, Any], rollout_id: str) -> tuple[float, str]:
    """The share and the state, or an error. A strange answer is no answer."""
    share, state = view.get("traffic_share"), view.get("state")
    if view.get("id") != rollout_id:
        raise ReportError("The server described another rollout")
    if state in ENDED:
        return 0.0, str(state)
    if isinstance(share, bool) or not isinstance(share, int | float) or not 0 <= share <= 1:
        raise ReportError("The server gave no usable traffic share")
    if state == "running" or (state == "completed" and share >= 0.5):  # the largest holdback
        return float(share), str(state)
    raise ReportError("The server's rollout description is not understood")


class Router:
    """Follows one rollout in the background and says which model each unit meets.

    The first read happens here, so creating it can take up to `timeout` seconds. After that, a
    share that could not be confirmed for `max_age` seconds is no longer used. A rollout that was
    stopped stays stopped, whatever the server says later. One that finished keeps its last share
    while the server is silent. `route` never raises.

    With a key of the role `router` it also tells the server how many requests it sent where, so
    that Hindsight can see whether a stop was followed. No user ids are sent.
    """

    def __init__(
        self,
        base_url: str,
        rollout_id: str,
        *,
        key: str | None = None,
        refresh: float = 10.0,
        max_age: float = 60.0,
        name: str | None = None,
        timeout: float = 5.0,
        allow_http: bool = False,
    ):
        self._server = Connection(
            base_url, key=key, timeout=timeout, retries=0, allow_http=allow_http
        )
        self._url = self._server.rollout_url(rollout_id)
        self.rollout_id = rollout_id
        self.refresh, self.max_age = _number(refresh, "refresh"), _number(max_age, "max_age")
        if self.refresh <= 0 or self.max_age < 2 * self.refresh:
            raise ContractError("refresh must be above 0, and max_age at least twice as long")
        if self.max_age > 86400:
            raise ContractError("max_age may be at most a day")
        if name is not None and not (0 < len(_text(name, "name")) <= 100 and name.isprintable()):
            raise ContractError("name must have 1 to 100 printable characters")
        self._name = name
        self._seen: _Seen | None = None
        self._told: str | None = None
        self._warned = False
        self._reports = True
        self._tells = True
        self._fresh()
        self._look()
        self._begin()

    def __repr__(self) -> str:
        return f"Router({self._url!r}, state={self.state!r}, share={self.share:g})"

    def __enter__(self) -> Router:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Stop following and say goodbye. After `max_age` seconds all get the current model."""
        if self._stop.is_set():
            return
        self._stop.set()
        if self._process != os.getpid():
            return  # a copy that never routed must not say goodbye for the original
        if self._thread:
            self._thread.join(self._server.timeout + 1)
        if self._reports:
            with suppress(ReportError):
                self._server.request(f"{self._url}/routers", self._report(leaving=True)[1])

    def _trusted(self) -> _Seen | None:
        seen = self._seen
        return seen if seen and (seen.lasting or seen.age() <= self.max_age) else None

    @property
    def share(self) -> float:
        """The share of units that meet the new model now."""
        seen = self._trusted()
        return seen.share if seen else 0.0

    @property
    def state(self) -> str:
        """running, completed, rolled_back or aborted; or unknown, without a recent answer."""
        seen = self._trusted()
        return seen.state if seen else "unknown"

    def route(
        self, unit_id: str | None, *, watched: bool = False, within: float | None = None
    ) -> Route:
        """`watched` promises to tell whether the new model was then reached, by a call of
        `settled`. With `within`, only `fell_back` is called, and that many seconds without it mean
        that the model was reached. Until then nobody knows, and the reports say so."""
        if self._process != os.getpid():  # a web server copied this process, without its threads
            self._fresh()
            self._begin()
        seen = self._trusted()
        if seen is None:
            self._count(None, "control")
            return Route("control", False)
        try:
            arm = assign(unit_id, self.rollout_id, seen.share)  # type: ignore[arg-type]
        except ContractError as exc:
            if unit_id and not self._warned:
                self._warned = True
                log.warning("Hindsight router: %s. Such requests get the current model", exc)
            self._count(seen, "control", "without_id")
            return Route("control", False)
        if arm == "control" or not watched:
            return Route(arm, not seen.final, self._count(seen, arm))
        return Route(arm, not seen.final, self._count(seen, arm, "watched", within=within))

    def settled(self, route: Route, reached: bool) -> None:
        """Say once, for a watched request to the new model, whether that was reached."""
        with self._lock:
            if route.turn == self._turn:  # else its counts are gone
                self._add("settled", *(() if reached else ("fallbacks",)))

    def fell_back(self) -> None:
        """One of the requests routed with `within` could not reach the new model."""
        with self._lock:
            self._ripen()
            if self._open:  # which of them does not matter, so the one that waited longest
                self._open[0][1] -= 1
                if not self._open[0][1]:
                    self._open.popleft()
                self._add("settled", "fallbacks")
            elif self._sent.get("fallbacks", 0) < self._sent.get("settled", 0):
                self._add("fallbacks")  # it came late, and was taken for reached

    def _fresh(self) -> None:
        """A name and counts of its own, for this router or a copy of it in another process."""
        self._id, self._lock = uuid.uuid4().hex, threading.Lock()
        self._epoch: tuple[str, float] = ("unknown", 0.0)
        self._sent: dict[str, int] = {}
        self._turn = 0
        self._open: deque[list[float]] = deque()  # when silence means reached, and how many

    def _enter(self, seen: _Seen | None) -> None:
        """Counts belong to one state and share, and start again with the next."""
        epoch = (seen.state, seen.share) if seen else ("unknown", 0.0)
        if epoch != self._epoch:
            self._epoch, self._sent = epoch, {}
            self._turn += 1
            self._open.clear()

    def _add(self, *names: str) -> None:
        for name in names:
            self._sent[name] = self._sent.get(name, 0) + 1

    def _count(self, seen: _Seen | None, *names: str, within: float | None = None) -> int:
        with self._lock:
            self._enter(seen)
            self._add(*names)
            if within is not None:
                until = math.ceil((time.monotonic() + within) * 10) / 10  # few, however busy it is
                if self._open and self._open[-1][0] >= until:
                    self._open[-1][1] += 1
                else:
                    self._open.append([until, 1])
            return self._turn

    def _ripen(self) -> None:
        """Requests that nobody complained about in time have reached the new model."""
        while self._open and self._open[0][0] <= time.monotonic():
            self._sent["settled"] = self._sent.get("settled", 0) + int(self._open.popleft()[1])

    def _fallbacks(self, sent: dict[str, int]) -> dict[str, int]:
        """Empty while unknown, which is not zero: some of the requests may not be watched."""
        candidate = sent.get("candidate", 0)
        if not self._tells or not candidate or sent.get("watched", 0) < candidate:
            return {}
        pending = candidate - sent.get("settled", 0)
        return {"fallbacks": sent.get("fallbacks", 0), "pending": pending}

    def _report(self, leaving: bool = False) -> tuple[tuple[str, float], bytes]:
        with self._lock:
            self._enter(self._trusted())
            self._ripen()
            epoch, sent = self._epoch, dict(self._sent)
        body = {
            "router": self._id,
            "state": epoch[0],
            "share": epoch[1],
            **{k: sent.get(k, 0) for k in ("candidate", "control", "without_id")},
            **self._fallbacks(sent),
            "max_age": self.max_age,
            "name": self._name,
            "leaving": leaving,
        }
        return epoch, json.dumps(body).encode()

    def _begin(self) -> None:
        self._process, self._stop = os.getpid(), threading.Event()
        self._thread: threading.Thread | None = None
        if self._reports or not (self._seen and self._seen.final):
            self._thread = threading.Thread(
                target=self._follow, args=(self._stop,), name="hindsight-router", daemon=True
            )
            self._thread.start()

    def _follow(self, stop: threading.Event) -> None:
        while not stop.wait(self.refresh):
            seen = self._seen
            if seen and seen.final and (not self._reports or seen.age() > AFTER):
                return
            self._look()

    def _ask(self) -> tuple[dict[str, Any], tuple[str, float] | None]:
        """What the server says, and what it was told in the same request."""
        refused = None
        if self._reports:
            epoch, body = self._report()
            try:
                return self._server.request(f"{self._url}/routers", body), epoch
            except ReportError as exc:
                if exc.status is None:
                    raise  # no answer at all, so asking again would only take longer
                refused = exc.status
                if refused == NOT_UNDERSTOOD and self._tells and b'"fallbacks"' in body:
                    self._tells = False  # the next report comes without them, and is understood
                    log.warning(
                        "Hindsight router: the server is older than this router, so it cannot "
                        "watch how often the new model is unreachable. Update it"
                    )
        # A report that is refused, for whatever reason, must not keep a stop from arriving.
        view = self._server.request(self._url)
        if refused in CANNOT_REPORT:  # reading works, so it is the reporting that does not
            self._reports = False
            log.warning(
                "Hindsight router: cannot report what it does. Give it a key with the role "
                "'router', and a server of the same version. It follows the rollout all the same"
            )
        return view, None

    def _look(self) -> None:
        problem = ""
        for _ in range(2):  # once more after a change, so that the server hears it was followed
            ticks, clock = time.monotonic(), time.time()  # a slow answer is as old as its question
            try:
                view, told = self._ask()
                share, state = _understand(view, self.rollout_id)
                if not (self._seen and self._seen.final):
                    self._seen = _Seen(share, state, ticks, clock)
            except ReportError as exc:
                problem = f" ({exc})"
                break
            except Exception as exc:  # this thread must outlive anything, or nobody follows
                problem = f" ({type(exc).__name__})"
                break
            if told is None or told == (self.state, self.share):
                break
        now = f"{self.state}, {self.share:.4g}"
        if now != self._told:
            self._told = now
            if self.state == "unknown":
                log.warning("Hindsight router: no recent answer%s. All get the old model", problem)
            else:
                log.warning("Hindsight router: %s, %g%% new model", self.state, self.share * 100)
