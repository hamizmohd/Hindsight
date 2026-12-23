"""Decides who meets the new model, following a rollout.

One rule stands above all others: when in doubt, the current model. An answer that is missing, old
or odd sends everyone to it, and a request never waits for the Hindsight server.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

from .errors import ContractError
from .sdk import Arm, Connection, ReportError, _number, assign

__all__ = ["Route", "Router"]

log = logging.getLogger("hindsight")

ENDED = ("rolled_back", "aborted")


@dataclass(frozen=True)
class Route:
    arm: Arm
    counts: bool  # whether this request is part of the comparison and should be reported


@dataclass(frozen=True)
class _Seen:
    """What the server last said. Replaced as a whole, so readers need no lock."""

    share: float
    state: str
    ticks: float
    clock: float

    @property
    def final(self) -> bool:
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
    if state == "running" or (state == "completed" and share == 1):
        return float(share), str(state)
    raise ReportError("The server's rollout description is not understood")


class Router:
    """Follows one rollout in the background and says which model each unit meets.

    The first read happens here, so creating it can take up to `timeout` seconds. After that, a
    share that could not be confirmed for `max_age` seconds is no longer used. A rollout that was
    stopped stays stopped, whatever the server says later. `route` never raises.
    """

    def __init__(
        self,
        base_url: str,
        rollout_id: str,
        *,
        key: str | None = None,
        refresh: float = 10.0,
        max_age: float = 60.0,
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
        self._seen: _Seen | None = None
        self._told: str | None = None
        self._warned = False
        self._look()
        self._begin()

    def __repr__(self) -> str:
        return f"Router({self._url!r}, state={self.state!r}, share={self.share:g})"

    def __enter__(self) -> Router:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Stop following. After `max_age` seconds everyone gets the current model."""
        self._stop.set()

    def _trusted(self) -> _Seen | None:
        seen = self._seen
        return seen if seen and (seen.final or seen.age() <= self.max_age) else None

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

    def route(self, unit_id: str | None) -> Route:
        if self._process != os.getpid():  # a web server copied this process, without its threads
            self._begin()
        seen = self._trusted()
        if seen is None:
            return Route("control", False)
        try:
            arm = assign(unit_id, self.rollout_id, seen.share)  # type: ignore[arg-type]
        except ContractError as exc:
            if unit_id and not self._warned:
                self._warned = True
                log.warning("Hindsight router: %s. Such requests get the current model", exc)
            return Route("control", False)
        return Route(arm, not seen.final)

    def _begin(self) -> None:
        self._process, self._stop = os.getpid(), threading.Event()
        if not (self._seen and self._seen.final):
            threading.Thread(
                target=self._follow, args=(self._stop,), name="hindsight-router", daemon=True
            ).start()

    def _follow(self, stop: threading.Event) -> None:
        while not stop.wait(self.refresh):
            self._look()
            if self._seen and self._seen.final:
                return

    def _look(self) -> None:
        ticks, clock = time.monotonic(), time.time()  # a slow answer is as old as its question
        problem = ""
        try:
            share, state = _understand(self._server.request(self._url), self.rollout_id)
            self._seen = _Seen(share, state, ticks, clock)
        except ReportError as exc:
            problem = f" ({exc})"
        except Exception as exc:  # this thread must outlive anything, or nobody follows
            problem = f" ({type(exc).__name__})"
        now = f"{self.state}, {self.share:.4g}"
        if now != self._told:
            self._told = now
            if self.state == "unknown":
                log.warning("Hindsight router: no recent answer%s. All get the old model", problem)
            else:
                log.warning("Hindsight router: %s, %g%% new model", self.state, self.share * 100)
