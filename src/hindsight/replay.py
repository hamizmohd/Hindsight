"""Recompute a saved verdict from the original files.

An audit trail shows that a record was not changed. This shows more: that the verdict follows from
the files. Anyone with the record and the files can check it, without the server or its database.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .config import parse_policy
from .data import file_sha256
from .errors import ContractError

TOLERANCE = 1e-6  # relative; other processors round the last digits differently
# Texts may be reworded between versions, and the version itself is no result.
IGNORED = frozenset({"version", "summary", "detail", "finding", "findings", "notes", "assumption"})


def replay(
    record: dict[str, Any], logs: Path, candidate: Path, recent: Path | None = None
) -> dict[str, Any]:
    """Compare the record with a fresh calculation. `differences` is empty if they agree."""
    from .service import Job, judge_job

    try:
        report, text = record["report"], record["policy_toml"]
        inputs = report["inputs"]
        previous, same = int(inputs["previous_candidates"]), bool(inputs["same_rules"])
        wanted = {"logs": record["logs_sha256"], "candidate": record["candidate_sha256"]}
        wanted["recent"] = inputs["recent_sha256"]
        look = None if inputs.get("recheck") is None else int(inputs["recheck"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError(
            "This is not a record that can be replayed. Download it as JSON from a finished "
            "evaluation made with version 1.1 or newer"
        ) from exc
    for kind, path in (("logs", logs), ("candidate", candidate), ("recent", recent)):
        if (path is None) != (wanted[kind] is None):
            raise ContractError(
                f"This verdict {'used' if path is None else 'did not use'} a file of recent traffic"
            )
        if path is not None and file_sha256(path) != wanted[kind]:
            raise ContractError(f"{path.name} is not the file this verdict was based on")
    fresh = judge_job(Job("", logs, candidate, parse_policy(text), previous, same, recent, look))
    differences = _differences(report, json.loads(json.dumps(fresh)), "")
    return {
        "recorded": report["verdict"],
        "recomputed": fresh["verdict"],
        "recorded_version": report.get("version"),
        "version": fresh["version"],
        "differences": differences,
    }


def _differences(old: Any, new: Any, where: str) -> list[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for key in old:
            if key in IGNORED:
                continue
            here = f"{where}.{key}" if where else str(key)
            out += _differences(old[key], new[key], here) if key in new else [f"{here} is missing"]
        return out
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return [f"{where} has {len(new)} entries, recorded {len(old)}"]
        return [
            d for i, (a, b) in enumerate(zip(old, new, strict=True))
            for d in _differences(a, b, f"{where}[{i}]")
        ]  # fmt: skip
    if (
        isinstance(old, bool)
        or not isinstance(old, int | float)
        or not isinstance(new, int | float)
    ):
        return [] if old == new else [f"{where} is {new!r}, recorded {old!r}"]
    near = math.isclose(old, new, rel_tol=TOLERANCE, abs_tol=1e-9)
    return [] if near else [f"{where} is {new!r}, recorded {old!r}"]
