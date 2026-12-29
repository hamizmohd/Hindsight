"""Self-contained Markdown and HTML reports.

Names of policies, metrics, actions, segments and keys come from users, so every value is escaped
for the format it lands in.
"""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from typing import Any

from .opinions import METHODS

_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\u202a-\u202e\u2066-\u2069]+")
_MARKUP = re.compile(r"([\\`*_{}\[\]()#+\-.!|:~=$^\"])")
_STYLE = (
    "body{font:14px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem}"
    "table{border-collapse:collapse;width:100%;margin:.5rem 0 1.5rem}"
    "th,td{border:1px solid #bbb;padding:.3rem .5rem;text-align:left;vertical-align:top}"
    "pre{white-space:pre-wrap;word-break:break-word;border:1px solid #bbb;padding:.75rem}"
    "td,p,li,h1{overflow-wrap:anywhere}"
)

# A section is a heading with a paragraph (str), a table (tuple) or preformatted text (Pre).
Table = tuple[Sequence[str], list[list[str]]]


class Pre(str):
    pass


# Shown with every approval. No part of the verdict, because nothing in the files can prove it.
UNSEEN = (
    "This approval counts only if the new model did not learn from this log. The files cannot "
    "show that, so ask whoever trained it."
)
# Shown with every block: on the log that a model was changed to suit, any model looks good.
FRESH = (
    "Judge a changed model on decisions that it did not learn from. If it learned from this log, "
    "or was changed to do better on it, collect a new one."
)


def _clean(value: object) -> str:
    return _CONTROL.sub(" ", str(value))


def _md(value: object) -> str:
    text = _MARKUP.sub(r"\\\1", _clean(value))
    text = text.replace("<", "&lt;").replace(">", "&gt;").replace("@", "&#64;")
    return re.sub(r"&(?!lt;|gt;|\\#64;|#64;)", "&amp;", text)


def _number(value: object, spec: str = "+.5f") -> str:
    return format(value, spec) if isinstance(value, int | float) else "n/a"


def _interval(effect: dict[str, Any]) -> str:
    return f"[{_number(effect.get('low'))}, {_number(effect.get('high'))}]"


def _sections(item: dict[str, Any]) -> list[tuple[str, str | Table]]:
    report = item["report"]
    out: list[tuple[str, str | Table]] = [("Summary", str(report["summary"]))]
    if report["verdict"] == "approve":
        out.append(("Before you rely on it", UNSEEN))
    elif report["verdict"] == "block":
        out.append(("Before you try again", FRESH))
    out += [("Few amounts were logged", str(w["finding"])) for w in report.get("warnings") or []]
    if report.get("assumption"):
        out.append(("Assumption this verdict rests on", str(report["assumption"])))
    out.append(
        (
            "Record",
            (
                ("Field", "Value"),
                [
                    [label, str(item.get(key) or "")]
                    for label, key in (
                        ("Evaluation", "id"),
                        ("Created", "created_at"),
                        ("Project", "project"),
                        ("Submitted by", "actor"),
                        ("Origin", "origin"),
                        ("Decision log SHA-256", "logs_sha256"),
                        ("Candidate SHA-256", "candidate_sha256"),
                        ("Rules id", "rules_id"),
                    )
                ]
                + (
                    [["Signed with", f"{seal.get('fingerprint')} (check the JSON report)"]]
                    if (seal := item.get("signature"))
                    else []
                ),
            ),
        )
    )
    confidence = _number(report.get("confidence"), ".1%")
    out.append(
        (
            f"Improvement per decision (positive is better), {confidence} interval",
            (
                ("Metric", "Role", "Better", "Estimate", "Interval", "Needs more than", "Outcome"),
                [
                    [
                        m["name"],
                        m["role"],
                        "lower" if m.get("direction") == "decrease" else "higher",
                        _number(m["dr"]["estimate"]),
                        _interval(m["dr"]),
                        _number(m["min_improvement"], "+g"),
                        m["outcome"],
                    ]
                    for m in report["metrics"]
                ],
            ),
        )
    )
    out.append(
        (
            "Evidence checks",
            (
                ("Check", "Result", "Detail"),
                [
                    [c["name"], "ok" if c["passed"] else "FAILED", c["detail"]]
                    for c in report["checks"]
                ],
            ),
        )
    )
    segments = report.get("segments")
    if segments:
        rows = [
            [
                str(s["column"]),
                str(s["value"]),
                _number(s.get("decisions"), ",.0f"),
                str(m["name"]),
                _number(m.get("estimate")),
                _interval(m),
                _number(m.get("limit"), "+g"),
                str(m["outcome"]),
            ]
            for s in segments
            for m in s["metrics"]
        ]
        header = ("Column", "Group", "Decisions", "Metric", "Estimate", "Interval", "Limit")
        out.append(("Groups", ((*header, "Outcome"), rows)))
    views = report.get("opinions")
    if views:
        rows = [
            [
                METHODS.get(o["method"], str(o["method"])),
                _number(o.get("estimate")),
                _interval(o) if o.get("low") is not None else "none",
                "yes" if o.get("differs") else "no",
            ]
            for o in views["opinions"]
        ]
        titles = ("Method", "Estimate", "Interval", "Differs from the first")
        out.append((f"Second opinions: {views['metric']}", (titles, rows)))
        out.append(("What the second opinions say", str(views["finding"])))
    sens = report.get("sensitivity")
    if sens:
        flips = sens.get("flips_at")
        if sens.get("survives"):
            text = "The primary result survives every propensity error factor tested."
        elif flips is None:
            text = "The primary requirement is not met even with exact propensities."
        else:
            text = (
                "The primary requirement is no longer met if true weights differ from the logged "
                f"ones by a factor of {_number(flips, '.2f')}."
            )
        out.append((f"Sensitivity to wrong propensities: {sens.get('metric', '')}", text))
        curve = [
            [_number(p.get("factor"), ".2f"), _number(p.get("low")), _number(p.get("high"))]
            for p in sens.get("curve") or []
        ]
        if curve:
            out.append(("Sensitivity bounds", (("Factor", "Low", "High"), curve)))
    drift = report.get("drift") or {}
    over_time, recent = drift.get("over_time"), drift.get("recent")
    if over_time:
        out.append(
            (
                "Does the gain hold over time?",
                (
                    ("Metric", "Result", "Earlier", "Newest", "Finding"),
                    [
                        [
                            m["metric"],
                            m["outcome"].replace("_", " "),
                            _number(m.get("earlier")),
                            _number(m.get("recent")),
                            m["finding"],
                        ]
                        for m in over_time["metrics"]
                    ],
                ),
            )
        )
    elif not report.get("kind"):
        # A harm that began late can hide in the average, so silence would read as an all-clear.
        out.append(
            (
                "Does the gain hold over time?",
                "Not checked. Add a [drift] table to the policy if the log is in time order.",
            )
        )
    if recent:
        text = " ".join([*recent["findings"], *recent["notes"]])
        out.append(
            (
                "Does the log resemble recent traffic?",
                f"Difference: {recent['level'].replace('_', ' ')}. {text}",
            )
        )
    out.append(("Policy", Pre(item.get("policy_toml") or "")))
    return out


def _title(item: dict[str, Any]) -> tuple[str, str]:
    report = item["report"]
    return str(report["name"]), str(report["verdict"]).replace("_", " ").upper()


def report_markdown(item: dict[str, Any]) -> str:
    name, verdict = _title(item)
    lines = [f"# {_md(name)}", "", f"**Verdict: {_md(verdict)}**", ""]
    for heading, body in _sections(item):
        lines += [f"## {_md(heading)}", ""]
        if isinstance(body, Pre):
            text = body.replace("\r\n", "\n")
            longest = max((len(run) for run in re.findall("`+", text)), default=0)
            fence = "`" * max(3, longest + 1)  # the content cannot close its own block
            lines += [fence + "text", text.rstrip("\n"), fence]
        elif isinstance(body, str):
            lines.append(_md(body))
        else:
            header, rows = body
            lines.append("| " + " | ".join(map(_md, header)) + " |")
            lines.append("|" + " --- |" * len(header))
            lines += ["| " + " | ".join(map(_md, row)) + " |" for row in rows]
        lines.append("")
    return "\n".join(lines)


def report_html(item: dict[str, Any]) -> str:
    def esc(value: object) -> str:
        return html.escape(_clean(value))

    def cells(tag: str, row: Sequence[str]) -> str:
        return "<tr>" + "".join(f"<{tag}>{esc(v)}</{tag}>" for v in row) + "</tr>"

    name, verdict = _title(item)
    parts = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta http-equiv="Content-Security-Policy" '
        "content=\"default-src 'none'; style-src 'unsafe-inline'\">",
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{esc(name)}</title><style>{_STYLE}</style></head><body>",
        f"<h1>{esc(name)}</h1><p><strong>Verdict: {esc(verdict)}</strong></p>",
    ]
    for heading, body in _sections(item):
        parts.append(f"<h2>{esc(heading)}</h2>")
        if isinstance(body, Pre):
            parts.append(f"<pre>{html.escape(body)}</pre>")
        elif isinstance(body, str):
            parts.append(f"<p>{esc(body)}</p>")
        else:
            header, rows = body
            parts.append("<table><thead>" + cells("th", header) + "</thead><tbody>")
            parts += [cells("td", row) for row in rows]
            parts.append("</tbody></table>")
    parts.append("</body></html>")
    return "\n".join(parts)
