"""Judge the same model again whenever a new log arrives, and say so when none does.

A verdict describes the log it was made from. A re-check repeats it on newer logs, under the rules
of the first evaluation, which nobody can change along the way.

Error budget
    Judging again and again finds a wrong answer by luck sooner or later. So the re-check with
    number ``k`` (from 0) may spend ``alpha / ((k + 1)(k + 2))``, which adds up to ``alpha`` over
    any number of them. In its whole life a series wrongly approves a bad model with probability at
    most ``alpha`` and wrongly blocks a good one with probability at most ``alpha``, on top of the
    first evaluation. The union bound needs no independence, so logs may share users or decisions.
    The price is that later re-checks need stronger evidence. Stopping a series and starting
    another for the same evaluation goes on counting.

Where logs come from
    Somebody sends them, or the server finds them in a folder. That folder lies inside the one the
    server was started with, so nobody with a key can make the server read a place of their
    choosing. Each log is a folder of its own with ``logs`` and ``candidate`` files. It is judged
    once nothing in it has changed between two looks. Files are never moved, changed or deleted.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .config import ReleasePolicy
from .database import Database, Row
from .errors import ContractError
from .store import KEY_NAME, SLUG, Conflict, NotFound, Store, add_event, now

MAX_DAYS = 365
GRACE = timedelta(days=1)  # jobs do not run at the same second each time
SHOWN = 50  # re-checks returned for each series, newest first
UNFINISHED = re.compile(r"[._].*|.*\.(tmp|part|partial)", re.IGNORECASE)
KINDS = ("logs", "candidate", "recent")
ENDINGS = (".csv", ".parquet")


@dataclass(frozen=True)
class Batch:
    """One new log for one series."""

    recheck: str
    name: str
    signature: str = ""  # of the files in the folder; empty when somebody sent them


@dataclass(frozen=True)
class Arrived:
    batch: Batch
    files: dict[str, Path]
    problem: str | None = None


def share(look: int) -> float:
    """The part of the allowed error that re-check number `look` may spend."""
    return 1 / ((look + 1) * (look + 2))


def judged_by(policy: ReleasePolicy, look: int | None) -> ReleasePolicy:
    if look is None:
        return policy
    statistics = policy.statistics
    spent = statistics.model_copy(update={"alpha": statistics.alpha * share(look)})
    return policy.model_copy(update={"statistics": spent})


# Series


def start(
    store: Store, evaluation_id: str, actor: str, *, every_days: int = 7, folder: str | None = None
) -> dict[str, Any]:
    if isinstance(every_days, bool) or not 1 <= every_days <= MAX_DAYS:
        raise ContractError(f"Expect a new log every 1 to {MAX_DAYS} days")
    if folder is not None and not SLUG.fullmatch(folder):
        raise ContractError("A folder name uses a-z, 0-9 and '-', at most 63 characters")
    made = uuid.uuid4().hex
    with store.write() as db:
        run = db.execute("SELECT * FROM evaluations WHERE id = ?", (evaluation_id,)).fetchone()
        if run is None:
            raise NotFound("No such evaluation")
        if run["status"] != "done":
            raise Conflict("Only a finished evaluation can be repeated")
        if run["recheck_id"]:
            raise Conflict("This is a re-check itself. Repeat the evaluation it belongs to.")
        if db.execute(
            "SELECT 1 FROM rechecks WHERE project = ? AND name = ? AND stopped_at IS NULL",
            (run["project"], run["name"]),
        ).fetchone():
            raise Conflict("This model is already being checked again. Stop that first.")
        if (
            folder
            and db.execute(
                "SELECT 1 FROM rechecks WHERE folder = ? AND stopped_at IS NULL", (folder,)
            ).fetchone()
        ):
            raise Conflict(f"Another model already gets its logs from the folder '{folder}'")
        db.execute(
            "INSERT INTO rechecks (id, evaluation_id, project, name, folder, every_days, actor, "
            "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (made, evaluation_id, run["project"], run["name"], folder, every_days, actor, now()),
        )
        detail = {
            "evaluation_id": evaluation_id,
            "project": run["project"],
            "name": run["name"],
            "folder": folder,
            "every_days": every_days,
        }
        add_event(db, actor, "recheck.started", made, detail)
        return _view(db, _row(db, made))


def stop(store: Store, recheck_id: str, actor: str) -> dict[str, Any]:
    with store.write() as db:
        _active(db, recheck_id)
        db.execute("UPDATE rechecks SET stopped_at = ? WHERE id = ?", (now(), recheck_id))
        add_event(db, actor, "recheck.stopped", recheck_id, {})
        return _view(db, _row(db, recheck_id))


def _row(db: Database, recheck_id: str) -> Row:
    row: Row | None = db.execute(
        "SELECT c.*, e.policy_toml, e.origin, e.logs_fingerprint FROM rechecks c "
        "JOIN evaluations e ON e.id = c.evaluation_id WHERE c.id = ?",
        (recheck_id,),
    ).fetchone()
    if row is None:
        raise NotFound("No such re-check")
    return row


def _active(db: Database, recheck_id: str) -> Row:
    row = _row(db, recheck_id)
    if row["stopped_at"]:
        raise Conflict("This re-check was stopped. Start a new one.")
    return row


def _due(db: Database, row: Row) -> datetime:
    last = db.execute(
        "SELECT MAX(created_at) FROM evaluations WHERE recheck_id = ?", (row["id"],)
    ).fetchone()[0]
    return datetime.fromisoformat(last or row["created_at"]) + timedelta(days=row["every_days"])


def _view(db: Database, row: Row) -> dict[str, Any]:
    checks = db.execute(
        "SELECT id, created_at, batch, look, status, verdict, error, primary_metric "
        "FROM evaluations WHERE recheck_id = ? ORDER BY seq DESC LIMIT ?",
        (row["id"], SHOWN),
    ).fetchall()
    problems = db.execute(
        "SELECT batch, error, at FROM recheck_batches WHERE recheck_id = ? AND error IS NOT NULL "
        "ORDER BY at DESC, batch DESC LIMIT ?",
        (row["id"], SHOWN),
    ).fetchall()
    names = ("id", "evaluation_id", "project", "name", "folder", "every_days", "created_at")
    judged = next((c for c in checks if c["verdict"]), None)
    first = db.execute("SELECT * FROM evaluations WHERE id = ?", (row["evaluation_id"],)).fetchone()
    return {
        **{k: row[k] for k in names},
        "by": row["actor"],
        "stopped_at": row["stopped_at"],
        "late": bool(row["late"]) and not row["stopped_at"],
        "due_at": None if row["stopped_at"] else _due(db, row).isoformat(timespec="seconds"),
        "simulatable": row["origin"] == "demo" and not row["stopped_at"],
        "verdict": judged and judged["verdict"],
        # The newest result can be about an old log, and then it does not lift a block.
        "blocked_by": None if row["stopped_at"] else newer_block(db, first),
        "checks": [
            {
                **{k: c[k] for k in ("id", "created_at", "batch", "look", "status", "verdict")},
                "error": c["error"],
                "primary": json.loads(c["primary_metric"]) if c["primary_metric"] else None,
            }
            for c in checks
        ],
        "problems": [dict(p) for p in problems],
    }


def one(store: Store, recheck_id: str) -> dict[str, Any]:
    with store.read() as db:
        return _view(db, _row(db, recheck_id))


def listed(store: Store, project: str | None = None, active: bool = False) -> list[dict[str, Any]]:
    with store.read() as db:
        return _listed(db, "c.project = COALESCE(?, c.project)", (project,), active)


def of_model(db: Database, project: str, name: str) -> list[dict[str, Any]]:
    return _listed(db, "c.project = ? AND c.name = ?", (project, name), False)


def _listed(db: Database, where: str, args: tuple[Any, ...], active: bool) -> list[dict[str, Any]]:
    rows = db.execute(
        "SELECT c.*, e.origin FROM rechecks c "  # noqa: S608 - fixed clauses
        "JOIN evaluations e ON e.id = c.evaluation_id "
        f"WHERE {where} AND (? = 0 OR c.stopped_at IS NULL) ORDER BY c.seq DESC LIMIT 200",
        (*args, int(active)),
    ).fetchall()
    return [_view(db, r) for r in rows]


# Judging


def rules(store: Store, recheck_id: str) -> tuple[str, str, str]:
    """The project, the policy and the origin of a series that still takes logs."""
    with store.read() as db:
        row = _active(db, recheck_id)
        return row["project"], row["policy_toml"], row["origin"]


def claim(db: Database, run: str, batch: Batch, fingerprint: str) -> dict[str, Any]:
    """Give this run its place in the series. Call inside the transaction that records the run."""
    if not KEY_NAME.fullmatch(batch.name) or not batch.name.isprintable():
        raise ContractError("The name of a log needs 1 to 100 printable characters")
    row = _active(db, batch.recheck)
    if fingerprint == row["logs_fingerprint"]:
        raise Conflict("This is the log of the first evaluation. A re-check needs a newer one.")
    same = db.execute(
        "SELECT batch, logs_fingerprint FROM evaluations WHERE recheck_id = ? "
        "AND status != 'failed' AND (batch = ? OR logs_fingerprint = ?) LIMIT 1",
        (batch.recheck, batch.name, fingerprint),
    ).fetchone()
    if same and same["logs_fingerprint"] == fingerprint:
        raise Conflict(f"This log was already judged, as '{same['batch']}'")
    if same:
        raise Conflict(f"A log named '{batch.name}' was already judged. Give this one a new name.")
    last = db.execute(
        "SELECT MAX(v.look) FROM evaluations v JOIN rechecks c ON c.id = v.recheck_id "
        "WHERE c.evaluation_id = ? AND v.status != 'failed'",
        (row["evaluation_id"],),
    ).fetchone()[0]
    look = 0 if last is None else last + 1
    place = {"recheck_id": batch.recheck, "batch": batch.name, "look": look}
    db.execute(
        "UPDATE evaluations SET recheck_id = ?, batch = ?, look = ? WHERE id = ?",
        (*place.values(), run),
    )
    db.execute("UPDATE rechecks SET late = 0 WHERE id = ?", (batch.recheck,))
    _remember(db, batch, None)
    return place


def _remember(db: Database, batch: Batch, error: str | None) -> None:
    db.execute(
        "INSERT INTO recheck_batches (recheck_id, batch, signature, error, at) "
        "VALUES (?, ?, ?, ?, ?) ON CONFLICT (recheck_id, batch) DO UPDATE SET "
        "signature = excluded.signature, error = excluded.error, at = excluded.at",
        (batch.recheck, batch.name, batch.signature, error, now()),
    )


def taken(store: Store, batch: Batch) -> bool:
    """Whether a server has already dealt with exactly these files."""
    with store.read() as db:
        row = db.execute(
            "SELECT signature FROM recheck_batches WHERE recheck_id = ? AND batch = ?",
            (batch.recheck, batch.name),
        ).fetchone()
    return row is not None and row["signature"] == batch.signature


def refuse(store: Store, batch: Batch, error: str) -> None:
    """A log from the folder that cannot be judged. It is tried again once its files change."""
    with store.write() as db:
        try:
            _active(db, batch.recheck)
        except Conflict:
            return  # stopped meanwhile
        _remember(db, batch, error)
        add_event(
            db, "system", "recheck.refused", batch.recheck, {"batch": batch.name, "error": error}
        )


def _same_model(db: Database, evaluation: Row) -> list[Row]:
    """Every verdict known to be about this model: on the same log and candidate file, or in a
    series with it."""
    # Without the reports, which are large: a model may have hundreds of re-checks.
    columns = (
        "SELECT id, seq, origin, logs_fingerprint, candidate_sha256, recheck_id, batch, verdict, "
        "created_at FROM evaluations WHERE verdict IS NOT NULL AND "
    )
    # Every demo of a kind has the same log.
    copies = (
        "(id = ? OR (logs_fingerprint = ? AND candidate_sha256 = ? AND origin != 'demo' "
        "AND ? != 'demo'))"
    )
    series = (
        "(id IN (SELECT evaluation_id FROM rechecks WHERE id = ?) "
        "OR recheck_id IN (SELECT id FROM rechecks WHERE evaluation_id = ?))"
    )
    found: dict[str, Row] = {}
    waiting = [evaluation]
    while waiting:
        run = waiting.pop()
        same = (run["id"], run["logs_fingerprint"], run["candidate_sha256"], run["origin"])
        for row in db.execute(columns + copies, same).fetchall():
            if row["id"] not in found:
                found[row["id"]] = row
                linked = (row["recheck_id"], row["id"])
                waiting += db.execute(columns + series, linked).fetchall()
    return list(found.values())


def _first_use(db: Database, evaluation: Row) -> Row:
    """The first evaluation of this log, of whichever model. That is how old the log is here.

    The candidate file must not matter: the same probabilities exported again have other bytes.
    """
    row: Row = db.execute(
        "SELECT id, seq FROM evaluations WHERE id = ? OR (logs_fingerprint = ? "
        "AND verdict IS NOT NULL AND origin != 'demo' AND ? != 'demo') ORDER BY seq LIMIT 1",
        (evaluation["id"], evaluation["logs_fingerprint"], evaluation["origin"]),
    ).fetchone()
    return row


def live_harm(db: Database, evaluation: Row) -> dict[str, Any] | None:
    """The newest rollout of this model that was rolled back, if this log was known before that.

    Live traffic showed what the log did not, so the same log cannot approve the model again. The
    order comes from the audit trail, because clocks of several servers can differ.
    """
    found = [
        row
        for run in _same_model(db, evaluation)
        for row in db.execute(
            "SELECT r.id, e.at, e.seq FROM rollouts r JOIN events e ON e.subject = r.id "
            "WHERE r.evaluation_id = ? AND e.action = 'rollout.rolled_back'",
            (run["id"],),
        )
    ]
    if not found:
        return None
    newest = max(found, key=lambda row: row["seq"])
    known = db.execute(
        "SELECT MIN(seq) FROM events WHERE subject = ? AND action = 'evaluation.started'",
        (_first_use(db, evaluation)["id"],),
    ).fetchone()[0]
    if known and known > newest["seq"]:  # version 1 kept no events, so its logs are older
        return None
    return {"id": newest["id"], "at": newest["at"]}


def newer_block(db: Database, evaluation: Row) -> dict[str, Any] | None:
    """The re-check that blocked this model on a newer log, unless a later one approved it again.

    A re-check that could not tell does not lift a block. Nor does judging a log once more that was
    known before the block, also not in another series: a log is as old as its first evaluation.
    """
    model = _same_model(db, evaluation)
    begun: dict[str, int] = {}  # when this model was first judged on each log
    for row in model:
        log = row["logs_fingerprint"]
        begun[log] = min(row["seq"], begun.get(log, row["seq"]))
    rechecked = [row for row in model if row["recheck_id"]]
    blocks = [row for row in rechecked if row["verdict"] == "block"]
    if not blocks:
        return None
    newest = max(blocks, key=lambda row: (begun[row["logs_fingerprint"]], row["seq"]))
    since = begun[newest["logs_fingerprint"]]
    for row in [evaluation, *(r for r in rechecked if r["verdict"] == "approve")]:
        if row["seq"] > since and _first_use(db, row)["seq"] > since:
            return None
    return {k: newest[k] for k in ("id", "batch", "verdict", "created_at")}


def about(store: Store, run: str) -> dict[str, Any] | None:
    """What the report page says about re-checks of this evaluation."""
    with store.read() as db:
        row = db.execute("SELECT * FROM evaluations WHERE id = ?", (run,)).fetchone()
        if row is None:
            return None
        active = db.execute(
            "SELECT 1 FROM rechecks WHERE project = ? AND name = ? AND stopped_at IS NULL",
            (row["project"], row["name"]),
        ).fetchone()
        return {
            "active": bool(active),
            "blocked_by": newer_block(db, row),
            "rolled_back": live_harm(db, row),
        }


def watch(store: Store, awake: datetime) -> None:
    """Say once that a series lacks a new log. The time before `awake` is not held against it."""
    clock = datetime.now(UTC)
    if clock - awake < timedelta(hours=1):
        return  # logs that came while the server was off are being judged now
    with store.read() as db:
        waiting = _overdue(db, clock)
    if not waiting:
        return
    with store.write() as db:
        for row, due in _overdue(db, clock):
            db.execute("UPDATE rechecks SET late = 1 WHERE id = ?", (row["id"],))
            days = "day" if row["every_days"] == 1 else f"{row['every_days']} days"
            reason = f"A new log was expected by {due:%d %B %Y}, one every {days}."
            add_event(db, "system", "recheck.late", row["id"], {"reason": reason})


def _overdue(db: Database, clock: datetime) -> list[tuple[Row, datetime]]:
    rows = db.execute("SELECT * FROM rechecks WHERE stopped_at IS NULL AND late = 0").fetchall()
    return [(r, due) for r in rows if clock > (due := _due(db, r)) + GRACE]


# The folder


def signature(files: dict[str, Path]) -> str:
    seen = [(p.name, (s := p.stat()).st_size, s.st_mtime_ns) for p in files.values()]
    return json.dumps(sorted(seen))


def _files(place: Path, root: Path) -> tuple[dict[str, Path], str | None]:
    files: dict[str, Path] = {}
    for path in sorted(place.iterdir()):
        kind, ending = path.stem.lower(), path.suffix.lower()
        if kind not in KINDS or ending not in ENDINGS or not path.is_file():
            continue
        if not path.resolve().is_relative_to(root):
            return files, f"{path.name} is a link to a place outside the folder for logs"
        if kind in files:
            return files, f"There are two files called '{kind}'. Keep one."
        files[kind] = path
    return files, None


def arrived(store: Store, root: Path) -> Iterator[Arrived]:
    """Logs that are complete and not yet dealt with. A log still being written may be among them,
    so judge one only if its signature is the same at the next look."""
    root = root.resolve()
    with store.read() as db:
        series = db.execute(
            "SELECT id, folder FROM rechecks WHERE stopped_at IS NULL AND folder IS NOT NULL"
        ).fetchall()
        known = {
            (r["recheck_id"], r["batch"]): r["signature"]
            for r in db.execute(
                "SELECT b.* FROM recheck_batches b JOIN rechecks c ON c.id = b.recheck_id "
                "WHERE c.stopped_at IS NULL"
            )
        }
    for one_series in series:
        home = root / one_series["folder"]
        if not home.is_dir():
            continue
        for place in sorted(home.iterdir()):
            name = place.name
            if UNFINISHED.fullmatch(name) or not place.is_dir():
                continue
            if not name.isprintable() or not KEY_NAME.fullmatch(name):
                continue
            files, problem = _files(place, root)
            if not problem and not {"logs", "candidate"} <= files.keys():
                continue  # not complete yet
            batch = Batch(one_series["id"], name)
            batch = replace(batch, signature=signature(files))
            if known.get((batch.recheck, name)) != batch.signature:
                yield Arrived(batch, files, problem)
