"""Decision logs of Vowpal Wabbit and Azure Personalizer ("dsjson").

Azure Personalizer was retired in 2026. Its logs already hold what the gate needs: the action, the
probability it had, and the reward. Each line is one decision:

    {"_label_cost": -1, "_label_probability": 0.8, "_label_Action": 2, "EventId": "...",
     "a": [2, 1], "p": [0.8, 0.2], "c": {"User": {...}, "_multi": [{...}, {...}]}}

Costs are negative rewards, and actions are counted from 1.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from itertools import islice
from pathlib import Path
from typing import Any

import pyarrow as pa

from ..errors import ContractError
from .columns import table_of
from .read import PART, Reading, flat, json_objects

LIVE = "live"  # the live system's probabilities, for `hindsight improve`


def is_vowpal(path: Path, how: Reading) -> bool:
    peek = Reading(encoding=how.encoding, skip_bad=True)
    first = next(iter(json_objects(path, peek)), None)
    return first is not None and ("_label_probability" in first[1] or "_labelIndex" in first[1])


def _name(action: Any, position: int) -> str:
    """What an action is called: its tag or id. A position means something else in every line."""
    if isinstance(action, Mapping):
        inner = action.get("i")
        for value in (
            action.get("_tag"),
            inner.get("id") if isinstance(inner, Mapping) else None,
            action.get("id"),
        ):
            if isinstance(value, str | int) and str(value):
                return str(value)
    return str(position)


def _shared(context: Mapping[str, Any]) -> dict[str, Any]:
    kept = {k: v for k, v in flat(context).items() if not k.split(".")[-1].startswith("_")}
    return {k: v for k, v in kept.items() if not isinstance(v, list)}


def _decision(line: Mapping[str, Any]) -> dict[str, Any]:
    context = line["c"]
    order, chances = line["a"], line["p"]
    names = [_name(a, i) for i, a in enumerate(context["_multi"], 1)]
    if len(set(names)) != len(names):
        raise ValueError("two actions have the same name")
    if len(order) != len(chances):
        raise ValueError("the actions and probabilities do not match")
    chosen = int(line.get("_label_Action", order[0]))
    if any(not 1 <= int(a) <= len(names) for a in (chosen, *order)):
        raise ValueError("it names an action that was not offered")
    label = {
        "decision_id": str(line["EventId"]),
        "time": line.get("Timestamp"),
        "action": names[chosen - 1],
        "propensity": float(line["_label_probability"]),
        "reward": -float(line["_label_cost"]),
    }
    return {
        **label,
        **_shared(context),
        **label,  # the context may hold a value called "reward", which is not the result
        **{f"{LIVE}.{names[int(a) - 1]}": float(p) for a, p in zip(order, chances, strict=True)},
    }


def _rows(path: Path, how: Reading) -> Iterator[dict[str, Any]]:
    dropped: float | None = None
    for number, line in json_objects(path, how):
        if "_label_cost" not in line:
            how.skipped["a reward without its decision"] += 1
            continue
        if line.get("DeferredAction") or line.get("_skipLearn"):
            how.skipped["a decision that was never shown"] += 1
            continue
        share = float(line.get("pdrop", 0))
        if dropped is not None and share != dropped:
            raise ContractError(
                f"{path.name}, line {number}: the share of decisions left out of this log changed "
                f"from {dropped:g} to {share:g}. Convert the parts before and after separately"
            )
        dropped = share
        try:
            yield _decision(line)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            why = f"missing {exc}" if isinstance(exc, KeyError) else str(exc)
            how.bad(path, number, f"this decision cannot be used: {why}")


def read_vowpal(path: Path, how: Reading) -> Iterator[pa.Table]:
    rows = _rows(path, how)
    while part := list(islice(rows, PART)):
        yield table_of(part)
