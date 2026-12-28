"""Limits that no model could miss, and what a limit means in words.

A policy states limits per decision, so 1 percent of a yes/no result is 0.01. Who writes -1 for it
allows a loss of 100 in 100 decisions. Then the metric protects nothing, and a harmful model passes
with a report full of green marks.

The log shows where a limit stops to mean anything. If 10% convert today, no model can lose more
than 0.10, so a limit of -0.10 or below can never be missed. A result that should fall can rise to
every decision, which leaves one minus today's share. For groups, the group that could move furthest
counts, among those large enough to be judged. So nothing is refused that could ever block a model.

Amounts such as costs have no such end, and there is no rule for them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from .config import Metric, ReleasePolicy
from .data import Float, _columns_of, _read
from .segments import MAX_VALUES
from .slates import POSITION

_ROUNDING = 1e-12
HINT = "Limits are shares, not percentages: write -0.01 for 1 percent, which is 1 in 100 decisions."


def _message(name: str, limit: float, falls: bool, room: float, mean: float | None) -> str:
    """`mean` is None for the limit of groups."""
    way, most = "fall" if falls else "rise", f"{room:.3g}"
    kind = "limit" if mean is not None else "group limit"
    where = "" if mean is not None else " in any group that is judged"
    today = f" and {mean:.3g} on average today" if mean is not None else ""
    return (
        f"The {kind} {limit:g} for '{name}' can never be missed, so it protects nothing. "
        f"'{name}' is always 0 or 1{today}, so it cannot {way} by more than {most}{where}. "
        f"Choose a limit above -{most}."
    )


def _impossible(limit: float | None, room: float) -> bool:
    return limit is not None and limit < 0 and -limit >= room - _ROUNDING


def refusal(found: list[str]) -> str:
    return " ".join([*found, HINT])


def never_missed(logs: Path, policy: ReleasePolicy) -> list[str]:
    """One message for each limit that every model would meet on this log.

    Files that break the contract give none, because whoever judges the log says so in detail.
    """
    asked = [
        m for m in policy.metrics if min(m.min_improvement, m.segment_min_improvement or 0.0) < 0
    ]
    grouped = any((m.segment_min_improvement or 0.0) < 0 for m in asked)
    columns = policy.segments.columns if grouped else ()
    groupings: list[tuple[str, ...]] = [(name,) for name in columns]
    if grouped:
        groupings += [(columns[a], columns[b]) for a, b in policy.segments.crossed]
    ranked = policy.choice is not None and policy.choice.kind == "list"
    whole = ranked and policy.choice is not None and policy.choice.outcomes == "list"
    names = [m.name for m in asked]
    types = {**dict.fromkeys(names, pa.float64()), **dict.fromkeys(columns, pa.string())}
    if ranked:
        types[POSITION] = pa.float64()
    if not asked or not types.keys() <= set(_columns_of(logs)):
        return []

    decisions, ones, zeros = 0, np.zeros(len(asked)), np.zeros(len(asked))
    yes_no = np.ones(len(asked), dtype=bool)
    tallies: list[dict[tuple[str, ...], Float]] = [{} for _ in groupings]
    for batch in _read(logs, types):
        y = np.column_stack([batch.column(n).to_numpy(zero_copy_only=False) for n in names])
        if ranked:  # one row per item, but limits are per list
            first = batch.column(POSITION).to_numpy(zero_copy_only=False) == 1
            decisions += int(first.sum())
            y = y[first] if whole else y
        else:
            decisions += len(y)
        yes_no &= ((y == 0) | (y == 1)).all(axis=0)
        if not yes_no.any():
            return []
        ones += (y == 1).sum(axis=0)
        zeros += (y == 0).sum(axis=0)
        for keys, tally in zip(groupings, tallies, strict=True):
            _count(batch, keys, y, tally)

    out = []
    for j, m in enumerate(asked):
        # One that never changes says nothing about its unit, and cannot be judged anyway.
        if not (yes_no[j] and decisions and ones[j] and zeros[j]):
            continue
        falls = m.direction == "increase"
        room = float(ones[j] if falls else zeros[j]) / decisions
        if _impossible(m.min_improvement, room):
            mean = float(ones[j]) / decisions
            out.append(_message(m.name, m.min_improvement, falls, room, mean))
        limit = m.segment_min_improvement
        furthest = max(
            (_furthest(t, j, falls, policy.segments.min_decisions) for t in tallies), default=1.0
        )
        if limit is not None and _impossible(limit, furthest):
            out.append(_message(m.name, limit, falls, furthest, None))
    return out


def _count(
    batch: pa.RecordBatch, keys: tuple[str, ...], y: Float, tally: dict[tuple[str, ...], Float]
) -> None:
    """Add the decisions of every group, then its ones for each metric."""
    table = pa.table(
        {
            **{f"k{i}": batch.column(k).fill_null("") for i, k in enumerate(keys)},
            "n": np.ones(len(y)),
            **{f"y{j}": np.nan_to_num(y[:, j]) for j in range(y.shape[1])},
        }
    )
    sums = ["n", *(f"y{j}" for j in range(y.shape[1]))]
    found = table.group_by([f"k{i}" for i in range(len(keys))]).aggregate(
        [(name, "sum") for name in sums]
    )
    labels = zip(*(found.column(f"k{i}").to_pylist() for i in range(len(keys))), strict=True)
    values = np.column_stack([found.column(f"{name}_sum").to_numpy() for name in sums])
    for label, row in zip(labels, values, strict=True):
        tally[label] = tally[label] + row if label in tally else row


def _furthest(tally: dict[tuple[str, ...], Float], j: int, falls: bool, smallest: int) -> float:
    """How far the metric could move in the judged group where it could move furthest."""
    table = np.array(list(tally.values())).reshape(len(tally), -1)
    if len(table) <= MAX_VALUES:  # beyond that, small groups are judged together
        table = table[table[:, 0] >= smallest]
    if not len(table):
        return 1.0
    share = table[:, j + 1] / table[:, 0]
    return float((share if falls else 1 - share).max())


def never_missed_in(report: dict[str, Any], scales: dict[str, str]) -> list[str]:
    """The same from a saved report, for approvals that are older than this rule.

    It holds no averages of groups, so of their limits only -1 or below is certain.
    """
    out = []
    for m in report["metrics"]:
        mean, falls = m["logged_mean"], m["direction"] == "increase"
        if scales.get(m["name"]) != "rate" or not 0 < mean < 1:
            continue
        room = mean if falls else 1 - mean
        if _impossible(m["min_improvement"], room):
            out.append(_message(m["name"], m["min_improvement"], falls, room, mean))
        limit = m.get("segment_min_improvement")
        if _impossible(limit, 1.0):
            out.append(_message(m["name"], limit, falls, 1.0, None))
    return out


def better(direction: str) -> str:
    return "lower is better" if direction == "decrease" else "higher is better"


def in_words(metric: Metric, mean: float, rate: bool) -> str:
    """What the policy asks of one metric, so that a wrong sign or unit is seen by a person."""
    limit, up = metric.min_improvement, metric.direction == "increase"
    points = f"{abs(limit) * 100:.3g} percentage point"
    amount = points + "s" * (abs(limit) != 0.01) if rate else f"{abs(limit):.3g}"

    def level(value: float) -> str:
        return f"{value * 100:.3g}%" if rate else f"{value:.4g}"

    if limit == 0:
        asks = f"It must {'rise' if up else 'fall'}, by any real amount"
    elif limit > 0:
        asks = f"It must {'rise' if up else 'fall'} by more than {amount}"
    else:
        end = mean + limit * metric.sign
        end = min(max(end, 0.0), 1.0) if rate else end
        asks = f"It may {'fall' if up else 'rise'} by at most {amount}, to {level(end)}"
    return f"{better(metric.direction)}. Today it is {level(mean)}. {asks}."
