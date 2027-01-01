"""Rollouts as feature flags, in the words of the OpenFeature Remote Evaluation Protocol (OFREP).

Every language with an OpenFeature kit can ask this way, without a kit of ours. The flag's key is
the rollout's id. It is true for a user who should meet the new model.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .errors import ContractError
from .sdk import assign
from .service import share_of
from .store import Store

MOST = 200  # flags in one answer, newest first


class Refused(Exception):
    """The caller's default value applies, which must be the current model."""

    def __init__(self, status: int, code: str, details: str):
        super().__init__(details)
        self.status, self.code = status, code

    def body(self, key: str | None = None) -> dict[str, str]:
        named = {"key": key} if key is not None else {}
        return {**named, "errorCode": self.code, "errorDetails": str(self)}


def unit_of(request: Any) -> str:
    context = request.get("context") if isinstance(request, dict) else None
    if not isinstance(context, dict):
        raise Refused(400, "INVALID_CONTEXT", "Send a JSON object with a context")
    unit = context.get("targetingKey")
    if unit is None or unit == "":
        raise Refused(400, "TARGETING_KEY_MISSING", "The targetingKey must be the user's id")
    if not isinstance(unit, str):
        raise Refused(400, "INVALID_CONTEXT", "The targetingKey must be text")
    try:
        unit.encode()
    except UnicodeEncodeError:
        raise Refused(400, "INVALID_CONTEXT", "The targetingKey is not valid Unicode") from None
    return unit


def _flag(row: Any, unit: str) -> dict[str, Any]:
    state = row["state"]
    compared = state == "running" or bool(row["watching"])
    share = share_of(row)
    compared = compared and share > 0
    try:
        arm = assign(unit, row["id"], share)
    except ContractError as exc:  # pragma: no cover - unit_of has checked it
        raise Refused(400, "INVALID_CONTEXT", str(exc)) from exc
    return {
        "key": row["id"],
        "value": arm == "candidate",
        "variant": arm,
        "reason": "SPLIT" if compared else "STATIC",
        # Only what counts belongs in the live results.
        "metadata": {"name": row["name"], "state": state, "share": share, "counts": compared},
    }


def one(store: Store, key: str, request: Any) -> dict[str, Any]:
    unit = unit_of(request)
    with store.read() as db:
        row = db.execute(
            "SELECT id, name, state, stage, plan, watching, decision FROM rollouts WHERE id = ?",
            (key,),
        ).fetchone()
    if row is None:
        raise Refused(404, "FLAG_NOT_FOUND", "No rollout has this id")
    return _flag(row, unit)


def every(store: Store, request: Any) -> tuple[dict[str, Any], str]:
    """All flags for one user, and a tag that changes when any of them does."""
    unit = unit_of(request)
    with store.read() as db:
        rows = db.execute(
            "SELECT id, name, state, stage, plan, watching, decision FROM rollouts "
            "ORDER BY seq DESC LIMIT ?",
            (MOST,),
        ).fetchall()
    found = {"flags": [_flag(r, unit) for r in rows]}
    return found, hashlib.sha256(json.dumps(found).encode()).hexdigest()[:32]
