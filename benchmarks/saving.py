"""Saves what a simulation measured, with everything somebody needs to repeat it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import hindsight


def code() -> str:
    """A short name for the exact source that ran: one version number covers many states of it."""
    digest = hashlib.sha256()
    for file in sorted(Path(hindsight.__file__).parent.glob("*.py")):
        digest.update(file.name.encode())
        digest.update(file.read_text(encoding="utf-8").encode())  # the same on every system
    return digest.hexdigest()[:12]


def save(path: Path | None, script: str, results: Any, **settings: Any) -> None:
    """Write `results` as JSON. `settings` are the seed, the number of trials and the like."""
    if path is None:
        return
    about = {"script": script, "version": hindsight.__version__, "code": code(), **settings}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**about, "results": results}, indent=1) + "\n", encoding="utf-8")
