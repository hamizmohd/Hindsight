"""Command line. Exit codes let a deployment pipeline act on the verdict directly."""

from __future__ import annotations

import argparse
import errno
import io
import json
import logging
import os
import socket
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__, people, policies, rechecks, service, signing, sso
from .auth import LOOPBACK, ROLES, create_key
from .bounds import Bounds
from .config import parse_policy
from .data import file_sha256
from .database import DatabaseInUse, DatabaseUnavailable, engine_of, is_address
from .demo import SCENARIOS, write_demo
from .errors import ContractError
from .export import FRESH, UNSEEN, report_html, report_markdown
from .limits import better
from .opinions import METHODS
from .preflight import check_log
from .prepare.align import align
from .prepare.convert import convert
from .prepare.read import Reading
from .prepare.shape import Recipe
from .replay import replay
from .service import execute, prepare
from .store import Store

EXIT = {"approve": 0, "block": 1, "insufficient_evidence": 2}
EXIT_ERROR = 3
NO_IPV6 = {errno.EAFNOSUPPORT, errno.EADDRNOTAVAIL, 10047, 10049}  # the numbers are Windows'
READINESS = {
    "good": (0, "READY  This log can judge a new model."),
    "weak": (2, "USABLE, WITH LIMITS  This log can judge some models, but read the notes."),
    "bad": (1, "NOT READY  This log cannot judge a new model yet."),
}
MARKS = {"good": "ok  ", "weak": "note", "bad": "FAIL"}
REPORTS: dict[str, Callable[[dict[str, Any]], str]] = {
    ".html": report_html,
    ".md": report_markdown,
    ".json": lambda item: json.dumps(item, indent=2),
}


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Any:
        # argparse exits with 2, which would read as "insufficient evidence"
        self.print_usage(sys.stderr)
        self.exit(EXIT_ERROR, f"{self.prog}: error: {message}\n")


def _print(report: dict[str, Any]) -> None:
    print(f"\n{report['verdict'].replace('_', ' ').upper()}  {report['name']}")
    print(f"{report['summary']}\n")
    if report["verdict"] == "approve":
        print(f"{UNSEEN}\n")
    elif report["verdict"] == "block":
        print(f"{FRESH}\n")
    for warning in report.get("warnings") or []:  # reports of older versions have none
        print(f"Few amounts were logged. {warning['finding']}\n")
    print(f"Improvement per decision (positive is better), {report['confidence']:.1%} interval")
    for m in report["metrics"]:
        e = m["dr"]
        print(
            f"  {m['name']:<20} {e['estimate']:+.5f}  [{e['low']:+.5f}, {e['high']:+.5f}]"
            f"  needs > {m['min_improvement']:+g}  {m['outcome']}  ({better(m['direction'])})"
        )
    views = report.get("opinions")
    if views:
        print(f"\nSecond opinions on {views['metric']}: {views['finding']}")
        for o in views["opinions"][1:]:
            print(f"  {METHODS[o['method']]:<26} {o['estimate']:+.5f}{'  differs' * o['differs']}")
    if not report.get("kind") and not (report.get("drift") or {}).get("over_time"):
        print("\nNot checked: whether the gain has faded along the log. See [drift] in the policy.")
    print("\nEvidence checks")
    for c in report["checks"]:
        print(f"  {'ok  ' if c['passed'] else 'FAIL'} {c['name']}: {c['detail']}")


def _place(given: str) -> Path | str:
    return given if is_address(given) else Path(given)


def _parser() -> argparse.ArgumentParser:
    p = _Parser(prog="hindsight", description="Judge a decision model from logged decisions.")
    p.add_argument("--version", action="version", version=__version__)
    default_db = _place(os.environ.get("HINDSIGHT_DB", "hindsight.db"))
    sub = p.add_subparsers(dest="command", required=True)

    e = sub.add_parser("evaluate", help="exit 0 approve, 1 block, 2 insufficient evidence, 3 error")
    e.add_argument("--logs", type=Path, required=True)
    e.add_argument("--candidate", type=Path, required=True)
    rules = e.add_mutually_exclusive_group(required=True)
    rules.add_argument("--policy", type=Path)
    rules.add_argument(
        "--saved-policy", metavar="NAME[@VERSION]", help="see 'hindsight policy'; newest if omitted"
    )
    e.add_argument(
        "--recent", type=Path, help="recent contexts, to check the log still resembles traffic"
    )
    e.add_argument("--json", action="store_true", help="print the full report as JSON")
    e.add_argument("--db", type=_place, default=default_db)
    e.add_argument("--project", default="default")
    e.add_argument("--report", type=Path, help="also write a .html, .md or .json report")

    proof = sub.add_parser(
        "verify", help="who issued this verdict? exit 0 genuine, 1 not genuine, 3 error"
    )
    proof.add_argument("record", type=Path, help="the JSON download of a finished evaluation")
    proof.add_argument("--public-key", type=Path, required=True, help="from the people you trust")
    proof.add_argument("--logs", type=Path, help="also check that this is the log it judged")
    proof.add_argument("--candidate", type=Path, help="also check the candidate file")
    proof.add_argument("--json", action="store_true")

    log = sub.add_parser(
        "check", help="is a log good enough? exit 0 yes, 1 no, 2 only for large effects, 3 error"
    )
    log.add_argument("--logs", type=Path, required=True)
    log.add_argument("--policy", type=Path, required=True)
    log.add_argument("--json", action="store_true")

    again = sub.add_parser(
        "replay", help="recompute a saved verdict; exit 0 same result, 1 different, 3 error"
    )
    again.add_argument("record", type=Path, help="the JSON download of a finished evaluation")
    again.add_argument("--logs", type=Path, required=True)
    again.add_argument("--candidate", type=Path, required=True)
    again.add_argument("--recent", type=Path)
    again.add_argument("--json", action="store_true")

    c = sub.add_parser(
        "compare", help="exit 0 if a candidate is recommended, 1 if all are blocked, else 2"
    )
    c.add_argument("--logs", type=Path, required=True)
    c.add_argument("--policy", type=Path, required=True)
    c.add_argument(
        "--candidate",
        action="append",
        required=True,
        metavar="NAME=FILE",
        help="repeat for each candidate",
    )
    c.add_argument("--project", default="default")
    c.add_argument("--json", action="store_true")
    c.add_argument("--db", type=_place, default=default_db)

    i = sub.add_parser("improve", help="learn a better policy, then judge it on held-out decisions")
    i.add_argument("--logs", type=Path, required=True)
    i.add_argument(
        "--live", type=Path, required=True, help="the live system's probability of every action"
    )
    i.add_argument("--policy", type=Path, required=True)
    i.add_argument("--out", type=Path, required=True, help="folder for the suggested policy")
    i.add_argument("--project", default="default")
    i.add_argument("--json", action="store_true")
    i.add_argument("--db", type=_place, default=default_db)

    m = sub.add_parser(
        "import", help="turn JSON lines, SQLite, folders and other logs into one clean file"
    )
    m.add_argument("sources", type=Path, nargs="+", metavar="FILE", help="files or folders")
    m.add_argument("--out", type=Path, required=True, help="a .parquet or .csv file")
    m.add_argument(
        "--rename", action="append", default=[], metavar="OLD=NEW", help="repeat for each column"
    )
    m.add_argument("--probabilities", metavar="NAME", help="turn NAME.a, NAME.b into p_a, p_b")
    for option, text in (
        ("--yes-no", "a column of yes/no or true/false that becomes 1/0"),
        ("--one-hot", "a text column that becomes one 0/1 column per value"),
        ("--text", "keep as text even if it looks like a number"),
        ("--only", "write only this column, and the probabilities"),
    ):
        m.add_argument(option, action="append", default=[], metavar="COLUMN", help=text)
    m.add_argument("--sort", metavar="COLUMN", help="sort by numbers, or by times like 2026-12-31")
    m.add_argument("--table", help="the table to read from a SQLite file")
    m.add_argument("--encoding", default="utf-8")
    m.add_argument("--skip-bad", action="store_true", help="count unreadable lines, do not stop")
    m.add_argument("--force", action="store_true", help="replace an existing file")

    o = sub.add_parser("align", help="put a candidate file in the order of the log")
    o.add_argument("--logs", type=Path, required=True)
    o.add_argument("--candidate", type=Path, required=True)
    o.add_argument("--out", type=Path, required=True, help="a .parquet or .csv file")
    o.add_argument("--id", default="decision_id", help="the column with the decision's id")
    o.add_argument("--force", action="store_true", help="replace an existing file")

    d = sub.add_parser("demo", help="write simulated input files")
    d.add_argument("scenario", choices=sorted(SCENARIOS))
    d.add_argument("--out", type=Path, default=Path("demo"))
    d.add_argument("--format", choices=["csv", "parquet"], default="csv")

    y = sub.add_parser("copy", help="copy all data to another database, such as PostgreSQL")
    y.add_argument("source", type=_place, metavar="FROM", help="a file or a postgresql:// address")
    y.add_argument("target", type=_place, metavar="TO", help="a new file or an empty database")

    s = sub.add_parser("serve", help="run the web interface and API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8321)
    s.add_argument("--db", type=_place, default=default_db)

    w = sub.add_parser("route", help="send each user to the current or the new model")
    w.add_argument("rollout")
    w.add_argument("--server", required=True, help="the Hindsight server that has the rollout")
    w.add_argument("--control", help="address of the current model")
    w.add_argument("--candidate", help="address of the new model")
    w.add_argument(
        "--decide-only",
        action="store_true",
        help="only say which model, for a proxy such as nginx that passes the requests on",
    )
    who = w.add_mutually_exclusive_group(required=True)
    who.add_argument("--user-header", help="request header that holds the user's id")
    who.add_argument("--user-cookie", help="cookie that holds the user's id")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8322)
    w.add_argument("--refresh", type=float, default=10.0, help="seconds between looks")
    w.add_argument(
        "--max-age",
        type=float,
        default=60.0,
        help="seconds without an answer until everyone gets the current model",
    )
    w.add_argument("--name", help="what Hindsight calls this router")
    w.add_argument("--timeout", type=float, default=300.0, help="seconds a model may be silent")
    w.add_argument(
        "--allow-http", action="store_true", help="send the key over a network without encryption"
    )

    def group(name: str, text: str) -> Any:
        return sub.add_parser(name, help=text).add_subparsers(dest="action", required=True)

    def leaf(parent: Any, name: str, text: str | None = None) -> argparse.ArgumentParser:
        q: argparse.ArgumentParser = parent.add_parser(name, help=text)
        q.add_argument("--db", type=_place, default=default_db)
        return q

    keys = group("keys", "manage API keys")
    k = leaf(keys, "create", "print a new key once")
    k.add_argument("--name", required=True)
    k.add_argument("--role", choices=ROLES, required=True)
    k.add_argument(
        "--kind", choices=KINDS, default="service", help="only the key of a person can approve"
    )
    k = leaf(keys, "kind", "say whose a key from before version 2.10 is")
    k.add_argument("id")
    k.add_argument("kind", choices=KINDS)
    leaf(keys, "list")
    leaf(keys, "revoke").add_argument("id")

    staff = group("people", "people who sign in through a company account")
    leaf(staff, "list")
    leaf(staff, "block", "end their sessions and refuse new ones").add_argument("id")
    leaf(staff, "allow", "undo a block").add_argument("id")

    projects = group("project", "settings of a project")
    q = leaf(projects, "approvals", "how many other people must approve before a rollout")
    q.add_argument("project")
    q.add_argument("needed", type=int, help="0 turns it off")

    q = leaf(projects, "bounds", "how bold the plan of a rollout may be")
    q.add_argument("project")
    q.add_argument("--first-step", type=float, metavar="SHARE", help="largest, such as 0.05")
    q.add_argument("--users", type=int, metavar="N", help="fewest in each group per step")
    q.add_argument("--alpha", type=float, help="largest")
    q.add_argument("--fallbacks", type=float, metavar="SHARE", help="largest")
    q.add_argument("--reset", action="store_true", help="go back to the default")

    saved = group("policy", "release policies as numbered versions")
    q = leaf(saved, "save", "add the next version")
    q.add_argument("name")
    q.add_argument("file", type=Path)
    q.add_argument("--note", default="", help="why it changed")
    r = leaf(saved, "show", "print the policy file of a version")
    r.add_argument("name")
    r.add_argument("--version", type=int, help="the newest if omitted")
    t = leaf(saved, "changes", "what changed between two versions, or since the start")
    t.add_argument("name")
    t.add_argument("old", type=int, nargs="?")
    t.add_argument("new", type=int, nargs="?")
    for command in (leaf(saved, "list"), q, r, t):
        command.add_argument("--project", default="default")

    again = group("recheck", "judge the same model again on newer logs")
    q = leaf(again, "start", "expect a new log every few days, judged by the same rules")
    q.add_argument("evaluation_id")
    q.add_argument("--every", type=int, default=7, metavar="DAYS")
    q.add_argument("--folder", help="where the server finds new logs, inside HINDSIGHT_INBOX")
    q = leaf(again, "judge", "judge one new log; exit codes as for evaluate")
    q.add_argument("id")
    q.add_argument("--logs", type=Path, required=True)
    q.add_argument("--candidate", type=Path, required=True)
    q.add_argument("--recent", type=Path)
    q.add_argument("--batch", help="a name for this log, such as its date")
    leaf(again, "list")
    leaf(again, "stop").add_argument("id")

    signs = group("signing", "sign verdicts, to prove who issued them")
    signs.add_parser("new", help="make a key pair").add_argument("path", type=Path)

    leaf(group("audit", "check the audit trail"), "verify", "exit 0 intact, 1 broken")

    rollouts = group("rollout", "operate a gradual rollout")
    r = leaf(rollouts, "start")
    r.add_argument("evaluation_id")
    r.add_argument("--stages", help="traffic shares, e.g. 0.01,0.05,0.25")
    r.add_argument("--min-units", type=int)
    r.add_argument("--decisions-per-unit", type=float, help="needed when a limit is not 0")
    r.add_argument("--alpha", type=float)
    r.add_argument(
        "--holdback", type=float, help="share that keeps the old model afterwards, e.g. 0.05"
    )
    r = leaf(rollouts, "observe", "add one increment")
    r.add_argument("id")
    r.add_argument(
        "--file",
        required=True,
        help="JSON with key, candidate, control; - for stdin. The totals follow the order of the "
        "metrics that 'rollout status --json' names",
    )
    r = leaf(rollouts, "status", "exit 1 if stopped, aged or monitoring mismatched")
    r.add_argument("id")
    r.add_argument("--json", action="store_true")
    leaf(rollouts, "advance").add_argument("id")
    leaf(rollouts, "end-watch", "give the new model to everyone held back").add_argument("id")
    r = leaf(rollouts, "abort")
    r.add_argument("id")
    r.add_argument("--reason", required=True)
    return p


def _print_rollout(r: dict[str, Any]) -> None:
    print(f"{r['state'].replace('_', ' ').upper()}  {r['name']}  ({r['id']})")
    print(f"Candidate traffic {r['traffic_share'] * 100:g}%, stage {r['stage'] + 1}")
    if r["decision"]:
        print(f"{r['decision']['action']}: {r['decision']['reason']}")
    if r["watching"]:
        print(f"Since then: {(r['health'] or {}).get('reason', 'no results yet')}")
    for router in r["routers"]:
        print(
            f"Router {router['name']}: {router['status']}, {router['candidate']:,} requests to the "
            f"candidate and {router['control']:,} to control since its last change"
        )


def _rollout(args: argparse.Namespace, store: Store) -> int:
    if args.action == "start":
        plan: dict[str, Any] = {}
        if args.stages:
            try:
                plan["stages"] = [float(v) for v in args.stages.split(",")]
            except ValueError as exc:
                raise ContractError("--stages takes numbers separated by commas") from exc
        if args.min_units is not None:
            plan["min_units_per_stage"] = args.min_units
        if args.decisions_per_unit is not None:
            plan["decisions_per_unit"] = args.decisions_per_unit
        if args.alpha is not None:
            plan["alpha"] = args.alpha
        if args.holdback is not None:
            plan["holdback"] = args.holdback
        result = service.start_rollout(store, args.evaluation_id, plan, "cli")
    elif args.action == "observe":
        text = (
            sys.stdin.read()
            if args.file == "-"
            else Path(args.file).read_text(encoding="utf-8-sig")
        )
        try:
            body = json.loads(text)
            key, candidate, control = body["key"], body["candidate"], body["control"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ContractError("The file needs JSON with key, candidate and control") from exc
        result = service.observe(store, args.id, key, candidate, control, "cli", body.get("stage"))
    elif args.action == "advance":
        result = service.advance(store, args.id, "cli")
    elif args.action == "end-watch":
        result = service.end_watch(store, args.id, "cli")
    elif args.action == "abort":
        result = service.abort(store, args.id, args.reason, "cli")
    else:
        result = service.rollout_view(store, args.id)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            _print_rollout(result)
        aged = result["watching"] and (result["health"] or {}).get("word") in ("aged", "mismatch")
        return 1 if aged or result["state"] in ("rolled_back", "aborted") else 0
    _print_rollout(result)
    return 0


def _compare(args: argparse.Namespace) -> int:
    candidates: dict[str, Path] = {}
    for item in args.candidate:
        name, _, path = item.partition("=")
        if not name or not path or name in candidates:
            raise ContractError(f"--candidate {item!r}: use NAME=FILE, with a different name each")
        candidates[name] = Path(path)
    policy = args.policy.read_text(encoding="utf-8-sig")
    result = service.compare_candidates(
        Store(args.db), args.logs, candidates, policy, project=args.project
    ).to_dict()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for c in result["candidates"]:
            print(f"{c['verdict'].replace('_', ' ').upper():<22} {c['name']}: {c['summary']}")
        print("\nDifferences (first minus second, positive favours the first)")
        for p in result["pairs"]:
            d = p["difference"]
            print(
                f"  {p['first']} vs {p['second']}: {d['estimate']:+.5f} "
                f"[{d['low']:+.5f}, {d['high']:+.5f}]  "
                + (f"{p['better']} is better" if p["better"] else "no winner established")
            )
        print(f"\n{result['summary']}")
    if result["recommended"]:
        return 0
    return 1 if all(c["verdict"] == "block" for c in result["candidates"]) else 2


def _check(args: argparse.Namespace) -> int:
    result = check_log(args.logs, parse_policy(args.policy.read_text(encoding="utf-8-sig")))
    if args.json:
        print(json.dumps(result, indent=2))
        return READINESS[result["level"]][0]
    print(f"\n{READINESS[result['level']][1]}\n")
    for f in result["findings"]:
        print(f"  {MARKS[f['level']]} {f['title']}: {f['detail']}")
    if result["metrics"]:
        print("\nWhat the policy asks. Is the direction right, and is the limit what you mean?")
        for m in result["metrics"]:
            print(f"  {m['name']}: {m['asks']}")
        shares = [d["share"] for d in result["metrics"][0]["detectable"]]
        print("\nSmallest change it could prove, if the new model changes this share of decisions")
        print(f"  {'':<20}" + "".join(f"{s:>11.0%}" for s in shares))
        for m in result["metrics"]:
            print(f"  {m['name']:<20}" + "".join(f"{d['effect']:>11.5f}" for d in m["detectable"]))
    print("\nJudge only a model that did not learn from this log. No check can see it if it did.")
    print("Nothing was recorded, and no candidate of this log's budget was used.")
    return READINESS[result["level"]][0]


def _import(args: argparse.Namespace) -> int:
    renames = {}
    for pair in args.rename:
        old, equals, new = pair.rpartition("=")
        if not (old and equals and new):
            raise ContractError(f"--rename needs OLD=NEW, not '{pair}'")
        renames[old] = new
    recipe = Recipe(renames, args.probabilities, args.yes_no, args.one_hot, args.only)
    how = Reading(encoding=args.encoding, table=args.table, skip_bad=args.skip_bad)
    made = convert(
        args.sources, args.out, recipe, how=how, text=args.text, sort=args.sort, force=args.force
    )
    print(f"Wrote {made.rows:,} rows from {made.files} file(s) to {args.out}")
    for name, kind in list(made.columns.items())[:40]:
        print(f"  {kind:<7} {name}")
    if len(made.columns) > 40:
        print(f"  and {len(made.columns) - 40} more columns")
    for why, lines in made.skipped.items():
        print(f"Left out {lines:,}: {why}")
    return 0


def _align(args: argparse.Namespace) -> int:
    made = align(args.logs, args.candidate, args.out, args.id, args.force)
    print(f"Wrote {made.rows:,} rows to {args.out}. {made.moved:,} changed their place.")
    if made.extra:
        print(f"Left out {made.extra:,} that are not in the log.")
    return 0


def _record(path: Path) -> Any:
    def once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        # Programs disagree on which of two equal names counts, so one could hide the other.
        if len({name for name, _ in pairs}) != len(pairs):
            raise ContractError(f"{path.name} names something twice")
        return dict(pairs)

    try:
        return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=once)
    except ContractError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ContractError(f"{path.name} is not JSON") from exc


def _new_signing_key(path: Path) -> int:
    public = signing.new_key(path)
    print(f"Secret key: {path}. Keep it private, and out of version control.")
    print(f"Public key: {path}.pub. Give it to everyone who checks your verdicts.")
    print(f"Fingerprint: {signing.fingerprint(public)}")
    print(f"To sign every verdict, set {signing.KEY_VARIABLE} to the secret key's path.")
    return 0


def _verify(args: argparse.Namespace) -> int:
    keys = signing.parse_public(args.public_key.read_text(encoding="utf-8-sig"))
    result = signing.verify(_record(args.record), keys)
    if result["genuine"]:
        signed = result["statement"]
        for kind, path in (("logs", args.logs), ("candidate", args.candidate)):
            if path and file_sha256(path) != signed[f"{kind}_sha256"]:
                result = {"genuine": False, "problem": f"{path.name} is not the file it judged"}
    if args.json:
        print(json.dumps(result, indent=2))
    elif not result["genuine"]:
        print(f"NOT GENUINE  {result['problem']}.")
    else:
        print(f"GENUINE  {signed['verdict'].replace('_', ' ')}  {signed['name']}")
        print(f"Issued by {signed['actor']} in project {signed['project']}, {signed['signed_at']}")
        print(f"Signed with {result['key']}")
        if signed["origin"] == "demo":
            print("This is a demo on simulated data, not a verdict about a real model.")
    return 0 if result["genuine"] else 1


def _replay(args: argparse.Namespace) -> int:
    record = _record(args.record)
    result = replay(record, args.logs, args.candidate, args.recent)
    if args.json:
        print(json.dumps(result, indent=2))
    elif not result["differences"]:
        print(f"Same result: {result['recorded'].replace('_', ' ')}. Every number was reproduced.")
    else:
        print(f"Different: recorded {result['recorded']}, recomputed {result['recomputed']}.")
        for line in result["differences"][:10]:
            print(f"  {line}")
        if result["version"] != result["recorded_version"]:
            print(
                f"Recorded by version {result['recorded_version']}, this is {result['version']}. "
                "Versions can calculate differently, so this alone does not mean that the record "
                "was changed. Repeat it with the version that recorded it."
            )
    return 1 if result["differences"] else 0


def _improve(args: argparse.Namespace) -> int:
    policy = args.policy.read_text(encoding="utf-8-sig")
    result = service.suggest(
        Store(args.db), args.logs, args.live, policy, args.out, project=args.project
    )
    report = result["report"]
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["summary"])
        if report:
            _print(report)
            print(f"\nSuggested policy: {args.out}")
    return EXIT[report["verdict"]] if report else EXIT["insufficient_evidence"]


def _say_changes(found: list[dict[str, str]]) -> None:
    for c in found:
        effect = "" if c["effect"] == "other" else f"  ({c['effect']})"
        print(f"  {c['what']}: {c['old']} -> {c['new']}{effect}")


def _policy(args: argparse.Namespace, store: Store) -> int:
    where = (store, args.project)
    if args.action == "save":
        text = args.file.read_text(encoding="utf-8-sig")
        made = policies.save(*where, args.name, text, "cli", args.note)
        print(f"Saved {made['name']}, version {made['version']}")
        _say_changes(made["changes"])
    elif args.action == "list":
        for p in policies.listed(*where):
            print(f"{p['name']}  version {p['version']}  {p['created_at']}  {p['note']}".rstrip())
    elif args.action == "show":
        print(policies.get(*where, args.name, args.version)["policy_toml"], end="")
    elif args.old is None:
        for v in policies.history(*where, args.name):
            note = f": {v['note']}" if v["note"] else ""
            print(f"Version {v['version']}, {v['created_at']}, {v['actor']}{note}")
            _say_changes(v["changes"])
    else:
        new = args.new or policies.get(*where, args.name)["version"]
        found = policies.compare(*where, args.name, args.old, new)
        _say_changes(found)
        if not found:
            print("Nothing changed")
    return 0


def _recheck(args: argparse.Namespace, store: Store) -> int:
    if args.action == "judge":
        project, policy, _ = rechecks.rules(store, args.id)
        job = prepare(
            store,
            args.logs,
            args.candidate,
            policy,
            "cli",
            project=project,
            recent=args.recent,
            batch=rechecks.Batch(args.id, args.batch or f"{datetime.now(UTC):%Y-%m-%d %H:%M:%S}"),
        )
        report = execute(store, job)
        _print(report)
        return EXIT[report["verdict"]]
    if args.action == "start":
        made = rechecks.start(
            store, args.evaluation_id, "cli", every_days=args.every, folder=args.folder
        )
        print(f"Re-check {made['id']} of {made['name']}, a new log every {made['every_days']} days")
    elif args.action == "stop":
        rechecks.stop(store, args.id, "cli")
        print(f"Stopped {args.id}")
    else:
        for r in rechecks.listed(store):
            state = "stopped" if r["stopped_at"] else "no new log" if r["late"] else "active"
            newest = r["verdict"] or "no result yet"
            print(f"{r['id']}  {state:<10}  {len(r['checks'])} checks  {newest}  {r['name']}")
    return 0


def _saved_policy(store: Store, project: str, wanted: str) -> str:
    name, at, version = wanted.partition("@")
    if at and not (version.isascii() and version.isdigit() and len(version) < 10):
        raise ContractError("--saved-policy takes a name, or a name and version such as offers@3")
    text: str = policies.get(store, project, name, int(version) if at else None)["policy_toml"]
    return text


def _admin(args: argparse.Namespace) -> int:
    # A mistyped path must not create an empty database that then "verifies".
    creates = (args.command, args.action) in {("keys", "create"), ("policy", "save")}
    if not creates and not (engine := engine_of(args.db)).exists():
        raise ContractError(f"No database at {engine.name}. Point --db or HINDSIGHT_DB at it.")
    store = Store(args.db)
    if args.command == "rollout":
        return _rollout(args, store)
    if args.command == "audit":
        result = store.verify_events()
        print(result["message"])
        if result["head"]:
            print(f"Newest hash: {result['head']}")
        return 0 if result["ok"] else 1
    if args.command == "policy":
        return _policy(args, store)
    if args.command == "recheck":
        return _recheck(args, store)
    if args.command == "project":
        if args.action == "bounds":
            return _bounds(args, store)
        store.set_approvals(args.project, args.needed, "cli")
        print(f"Approvals needed by other people in '{args.project}': {args.needed}")
        return 0
    if args.command == "people":
        return _people(args, store)
    if args.action == "create":
        made = create_key(store, args.name, args.role, "cli", args.kind)
        if made["kind"] == "service":
            print("It is for a program, so it cannot approve models. For a person: --kind person")
        print(f"Key {made['id']} ({made['role']}) for {made['name']}. It is shown only once:")
        print(made["secret"])
    elif args.action == "kind":
        store.set_kind(args.id, args.kind, "cli")
        print(f"Key {args.id} belongs to a {'person' if args.kind == 'person' else 'program'}")
    elif args.action == "list":
        for k in store.list_keys():
            state = f"revoked {k['revoked_at']}" if k["revoked_at"] else "active"
            print(f"{k['id']}  {k['role']:<9}  {k['kind']:<7}  {state:<34}  {k['name']}")
    else:
        store.revoke_key(args.id, "cli", bootstrap=bool(os.environ.get("HINDSIGHT_TOKEN")))
        print(f"Revoked {args.id}")
    return 0


def _bounds(args: argparse.Namespace, store: Store) -> int:
    def now() -> dict[str, Any] | None:
        for p in store.projects():
            if p["slug"] == args.project:
                found: dict[str, Any] | None = p["rollout_bounds"]
                return found
        raise ContractError(f"No project '{args.project}'")

    given = {
        "max_first_share": args.first_step,
        "min_units_per_stage": args.users,
        "max_alpha": args.alpha,
        "max_fallback_share": args.fallbacks,
    }
    given = {k: v for k, v in given.items() if v is not None}
    if args.reset and given:
        raise ContractError("--reset goes back to the default, so it takes no other bounds")
    now()  # says so if there is no such project
    if args.reset:
        store.set_bounds(args.project, None, "cli")
    elif given:
        store.set_rules(args.project, "cli", limits=given)
    allowed = now()
    says = Bounds(**allowed).says() if allowed else "any plan"
    print(f"Rollouts in '{args.project}' may have {says}")
    return 0


def _people(args: argparse.Namespace, store: Store) -> int:
    if args.action == "list":
        for p in people.listed(store):
            state = "blocked" if p["blocked_at"] else p["role"] or "signed out"
            print(f"{p['id']}  {state:<10}  {p['name']}")
        return 0
    people.set_blocked(store, args.id, args.action == "block", "cli")
    print(f"{'Blocked' if args.action == 'block' else 'Allowed'} {args.id}")
    return 0


def _copy(source: Path | str, target: Path | str) -> int:
    from .moving import copy

    counts = copy(source, target)
    print(
        f"Copied {counts['evaluations']} evaluations, {counts['rollouts']} rollouts and all "
        f"{counts['events']} events. The copy matches the original, which was not changed."
    )
    print("Now point HINDSIGHT_DB or --db at the copy, everywhere. Nothing keeps the two in step.")
    return 0


def _without_codes(record: logging.LogRecord) -> bool:
    """The access log keeps every address, and the way back from a sign-in holds a code."""
    if isinstance(record.args, tuple):
        record.args = tuple(
            "/auth/callback" if isinstance(a, str) and a.startswith("/auth/callback") else a
            for a in record.args
        )
    return True


def _serve(host: str, port: int, db: Path | str) -> int:
    import uvicorn

    from .api import create_app

    token = os.environ.get("HINDSIGHT_TOKEN") or None
    company = sso.from_settings(os.environ)
    if host not in LOOPBACK and not token and not company:
        print("Set HINDSIGHT_TOKEN before listening on a network address.", file=sys.stderr)
        return EXIT_ERROR
    hosts = [h for h in os.environ.get("HINDSIGHT_ALLOWED_HOSTS", "").split(",") if h]
    try:  # check before uvicorn starts, for a clear message
        store = Store(db)
        store.join().close()
        store.close()
    except DatabaseInUse as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    inbox = Path(given) if (given := os.environ.get("HINDSIGHT_INBOX")) else None
    if inbox and not inbox.is_dir():
        print(f"error: HINDSIGHT_INBOX is not a folder: {inbox}", file=sys.stderr)
        return EXIT_ERROR
    if key := signing.configured_key():
        print(f"Signing with {signing.fingerprint(signing.public_key(key))}", file=sys.stderr)
    app = create_app(
        db,
        token=token,
        allowed_hosts=hosts,
        webhook=os.environ.get("HINDSIGHT_WEBHOOK_URL") or None,
        webhook_secret=os.environ.get("HINDSIGHT_WEBHOOK_SECRET") or None,
        inbox=inbox,
        sso=company,
    )
    if host in LOOPBACK:
        print(f"Open http://localhost:{port} in your browser.", file=sys.stderr, flush=True)
    config = uvicorn.Config(app, host=host, port=port, timeout_graceful_shutdown=STOPPING)
    logging.getLogger("uvicorn.access").addFilter(_without_codes)
    uvicorn.Server(config).run(sockets=_loopback_sockets(port) if host in LOOPBACK else None)
    return 0


# Seconds for open requests when a server stops. Without a limit it can wait for ever on Windows,
# where Python sometimes forgets to count a connection as closed that the other side cut.
STOPPING = 30


def _route(args: argparse.Namespace) -> int:
    import uvicorn

    from .proxy import Decider, Proxy
    from .router import Router
    from .upstream import origin

    # A typing mistake stops the start. A silent server does not: the current model must go on.
    if args.decide_only:
        if args.control or args.candidate:
            raise ContractError("With --decide-only, the proxy that asks has the models' addresses")
    elif not (args.control and args.candidate):
        raise ContractError("Give --control and --candidate, or --decide-only")
    elif origin(args.control, "--control") == origin(args.candidate, "--candidate"):
        raise ContractError("--control and --candidate are the same address")
    logging.basicConfig(format="%(asctime)s %(message)s", level=logging.WARNING)
    router = Router(
        args.server,
        args.rollout,
        key=os.environ.get("HINDSIGHT_KEY") or None,
        refresh=args.refresh,
        max_age=args.max_age,
        name=args.name,
        allow_http=args.allow_http,
    )
    who = {"header": args.user_header, "cookie": args.user_cookie}
    app = (
        Decider(router, **who)
        if args.decide_only
        else Proxy(
            router, control=args.control, candidate=args.candidate, timeout=args.timeout, **who
        )
    )
    print(
        f"{'Deciding' if args.decide_only else 'Routing'} on http://{args.host}:{args.port}",
        file=sys.stderr,
        flush=True,
    )
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="warning",
        access_log=False,  # it would keep every visitor's address
        ws="none",
        lifespan="on",
        timeout_graceful_shutdown=STOPPING,
        proxy_headers=False,
        server_header=False,
        date_header=False,
    )
    return 0


def _loopback_sockets(port: int) -> list[socket.socket] | None:
    """Listen on both local addresses. Browsers try ::1 first for "localhost", and on Windows
    each new connection waits 0.2 seconds before it falls back to 127.0.0.1."""
    found = []
    for family, address in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            found.append(socket.create_server((address, port), family=family))
        except OSError as exc:
            if family == socket.AF_INET:
                return None  # uvicorn then reports the problem in its usual words
            if exc.errno not in NO_IPV6:
                # Another program holds ::1, and browsers would send "localhost" and its keys there.
                found[0].close()
                raise ContractError(
                    f"Port {port} is in use by another program on [::1]. Choose another with --port"
                ) from exc
    return found


def _speak_utf8() -> None:
    """Names hold any character, but a Windows pipe or an old terminal may not. A name that cannot
    be printed must not turn a recorded approval into an error, or lose a key shown only once."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            if stream.isatty():
                stream.reconfigure(errors="replace")
            else:
                stream.reconfigure(encoding="utf-8", errors="replace")


KINDS = ("person", "service")


def main(argv: list[str] | None = None) -> int:
    _speak_utf8()
    args = _parser().parse_args(argv)
    try:
        if args.command == "serve":
            return _serve(args.host, args.port, args.db)
        if args.command == "route":
            return _route(args)
        if args.command == "demo":
            paths = write_demo(args.scenario, args.out, fmt=args.format)
            print("Wrote " + ", ".join(map(str, paths)))
            return 0
        if args.command == "copy":
            return _copy(args.source, args.target)
        if args.command == "check":
            return _check(args)
        if args.command == "import":
            return _import(args)
        if args.command == "align":
            return _align(args)
        if args.command == "verify":
            return _verify(args)
        if args.command == "signing":
            return _new_signing_key(args.path)
        if args.command == "replay":
            return _replay(args)
        if args.command == "compare":
            return _compare(args)
        if args.command == "improve":
            return _improve(args)
        if args.command != "evaluate":
            return _admin(args)
        if args.report and args.report.suffix.lower() not in REPORTS:
            raise ContractError("--report must end in .html, .md or .json")
        if args.report:  # if this run fails, an earlier verdict must not stay in its place
            args.report.unlink(missing_ok=True)
        store = Store(args.db)
        if args.policy:
            policy = args.policy.read_text(encoding="utf-8-sig")
        else:
            policy = _saved_policy(store, args.project, args.saved_policy)
        job = prepare(
            store,
            args.logs,
            args.candidate,
            policy,
            "cli",
            project=args.project,
            recent=args.recent,
        )
        report = execute(store, job)
        item = store.get(job.run)
        assert item is not None  # noqa: S101 - it was just written
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            render = REPORTS[args.report.suffix.lower()]
            args.report.write_text(render(item), encoding="utf-8")
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            _print(report)
            if item["signature"]:
                print(f"\nSigned with {item['signature']['fingerprint']}")
        return EXIT[report["verdict"]]
    except (ContractError, DatabaseUnavailable, OSError, UnicodeDecodeError, DatabaseInUse) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except Exception as exc:  # a crash must never look like "block" (exit code 1)
        print(f"internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
