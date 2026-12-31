"""Warns when costs or revenue rest on an action with few logged amounts.

If amounts are larger, or vary more, under such an action than elsewhere, a lucky log lacks the
largest of them, and nothing in it hints at them. The verdict is then wrong more often than
promised. So this goes by how many amounts were seen, and not by how they look: those logs look
harmless.

Warnings and approval evidence use different count thresholds on the same traffic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Float, Int

FEW = 500  # amounts of one action; above it the risk is smaller, but not gone
PART = 0.1  # of all changed decisions; actions that get less than this together hardly matter
NAMED, KEPT = 3, 50  # actions in the text, and in the report
RISK = "If amounts are larger or vary more under {} than elsewhere, "


@dataclass(frozen=True)
class Seen:
    name: str
    amounts: int


@dataclass(frozen=True)
class FewAmounts:
    metric: str
    actions: tuple[Seen, ...]  # the most preferred first
    finding: str


def is_amount(outcomes: Float, usual: Float) -> np.ndarray:
    """Zero says that nothing happened, and the usual value nothing about how amounts vary."""
    out: np.ndarray = (outcomes != 0) & (outcomes != usual)
    return out


def _listed(names: list[str], counts: list[int]) -> str:
    shown = [f"'{n}' ({c})" for n, c in zip(names[:NAMED], counts, strict=False)]
    more = len(names) - len(shown)
    return ", ".join(shown) + (f" and {more} more" if more else "")


def _besides(usual: float) -> str:
    return f" other than the usual {usual:g}" if np.isfinite(usual) and usual else ""


class Preferred:
    """Counts the amounts of each action where the candidate prefers it."""

    def __init__(self, actions: int, yes_no: np.ndarray, usual: Float):
        self.metrics = np.flatnonzero(~yes_no)
        self.usual = usual[self.metrics]
        self.gained = np.zeros(actions)  # decisions that move to an action, estimated from the log
        self.seen = np.zeros((actions, len(self.metrics)), dtype=np.int64)

    def add(self, action: Int, weight: Float, outcomes: Float) -> None:
        if not len(self.metrics):
            return
        more = weight > 1 + 1e-9  # a copy of the log has weights of 1, up to rounding
        action, size = action[more], len(self.gained)
        self.gained += np.bincount(action, weight[more] - 1, size)
        amounts = is_amount(outcomes[more][:, self.metrics], self.usual)
        for j in range(len(self.metrics)):
            self.seen[:, j] += np.bincount(action[amounts[:, j]], minlength=size)

    def _thin(self, j: int, minimum: int) -> Int:
        thin = np.flatnonzero((self.gained > 0) & (self.seen[:, j] < minimum))
        if self.gained[thin].sum() <= PART * self.gained.sum():
            return thin[:0]
        return thin

    def sparse(self, minimum: int) -> tuple[int, ...]:
        """Use all actions before truncating the names for display."""
        return tuple(int(m) for j, m in enumerate(self.metrics) if len(self._thin(j, minimum)))

    def result(self, actions: tuple[str, ...], metrics: list[str]) -> tuple[FewAmounts, ...]:
        found = []
        for j, metric in enumerate(self.metrics):
            thin = self._thin(j, FEW)
            if not len(thin):
                continue
            thin = thin[np.argsort(-self.gained[thin], kind="stable")]
            names, counts = [actions[a] for a in thin], [int(self.seen[a, j]) for a in thin]
            found.append(
                FewAmounts(
                    metrics[metric],
                    tuple(Seen(n, c) for n, c in zip(names[:KEPT], counts, strict=False)),
                    _finding(metrics[metric], names, counts, _besides(float(self.usual[j]))),
                )
            )
        return tuple(found)


def _finding(metric: str, names: list[str], counts: list[int], besides: str) -> str:
    if len(names) == 1:
        [name], [count] = names, counts
        amounts = f"only {count} amount{'s' * (count != 1)}" if count else "no amounts"
        return (
            f"The new model chooses '{name}' more often than the old system. Where it does, the "
            f"log shows {amounts} of {metric}{besides}. {RISK.format('this action')}this verdict "
            f"can be wrong. Log '{name}' more often, or set a stricter limit for {metric}."
        )
    return (
        "The new model chooses some actions more often than the old system. Where it does, the log "
        f"shows only few amounts of {metric}{besides}: {_listed(names, counts)}. "
        f"{RISK.format('these actions')}this verdict can be wrong. Log these actions more often, "
        f"or set a stricter limit for {metric}."
    )


def rarely_logged(metric: str, names: list[str], counts: list[int], usual: float) -> str | None:
    """The same before there is a new model, which may prefer any action. None if all is well."""
    few = sorted((c, n) for n, c in zip(names, counts, strict=True) if c < FEW)
    if not few:
        return None
    listed = _listed([n for _, n in few], [c for c, _ in few])
    return (
        f"The log shows fewer than {FEW} amounts of {metric}{_besides(usual)} for: {listed}. "
        f"{RISK.format('such an action')}the verdict on a model that chooses it more often can be "
        f"wrong. Log it more often, or set a stricter limit for {metric}."
    )
