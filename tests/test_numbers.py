"""The error rates on the front pages are the measured ones, with the number of candidates per log.

If a new measurement is saved in benchmarks/results, these tests fail until the pages say the same.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
VERDICTS = {
    "approve": "Approve",
    "block": "Block",
    "insufficient_evidence": "Not enough evidence",
}
SITUATIONS = {  # as docs/EVIDENCE.md calls them
    "borderline": "Exactly on the limit (should approve at most 5%)",
    "borderline, 10 decisions per user": "Same, 10 decisions per user",
    "borderline, weak overlap": "Same, policies overlap weakly",
    "clearly better": "Clearly better",
    "clearly worse": "Clearly worse",
    "no overlap": "Policies barely overlap",
    "wrong propensities": "Log recorded wrong probabilities",
}


def measured(name):
    return json.loads((ROOT / "benchmarks" / "results" / f"{name}.json").read_text("utf-8"))


def page(name):
    return " ".join((ROOT / name).read_text(encoding="utf-8").split())


def percent(share):
    return "0%" if share == 0 else "100%" if share == 1 else f"{share:.1%}"


def limit_sentences():
    """What the README has to say about a model exactly at its limit."""
    one, three = (measured(f"calibration-budget-{n}") for n in (1, 3))
    assert (one["candidate_budget"], three["candidate_budget"]) == (1, 3)
    assert one["trials"] == three["trials"]
    at_limit = [
        next(r["approve"] for r in d["results"] if r["scenario"] == "borderline")
        for d in (one, three)
    ]
    cases = measured("stress-2000")["results"]
    # A case broke the promise if a model that is not good enough was approved, or if a metric
    # with costs or revenue blocked a sound one, more often than chance explains. Many guardrails
    # together block more often by design, which DESIGN.md explains.
    wrong = {r["case"] for r in cases if r["above"] and not r["case"].startswith("metrics,")}
    again = [r for r in measured("stress-5000")["results"] if r["case"] in wrong]
    assert {r["case"] for r in again} == wrong
    rates = [max(r["approved"], r["blocked"]) for r in again]
    return [
        f"approved in {percent(at_limit[0])} of {one['trials']:,} simulated logs that judged one "
        "candidate each",
        f"in {percent(at_limit[1])} with the default of three",
        f"In {len(cases) - len(wrong)} of {len(cases)} harder cases, nearly all with one candidate "
        "per log, wrong approvals stayed within 5%",
        f"The other {len(wrong)}, all with costs or revenue, gave {min(rates):.0%} to "
        f"{max(rates):.0%} wrong verdicts: the amounts were larger, or varied more",
    ]


def test_the_readme_gives_the_measured_error_rates():
    readme = page("README.md")
    sentences = limit_sentences()
    for sentence in sentences:
        assert sentence in readme
    limits = readme.partition("## The main limits")[2].partition("## ")[0]
    told = re.findall(r"\d[\d.]*%", limits)
    assert set(told) <= set(re.findall(r"\d[\d.]*%", " ".join(sentences)))


def test_the_design_guide_says_how_often_the_warning_about_few_amounts_appears():
    saved = measured("rare-amounts")
    design = page("docs/DESIGN.md")
    of = {
        kind: [r for r in saved["results"] if r["set"] == kind]
        for kind in ("known", "sound", "longer")
    }
    warned = {k: sum(r["warned"] for r in rows) / len(rows) for k, rows in of.items()}
    assert len(of["known"]) == 8
    assert min(r["warned"] for r in of["known"]) == 1
    assert f"In {saved['trials']} logs of each case, the warning appeared in 100% of" in design
    assert (
        f"also in {percent(warned['sound'])} of the logs of {len(of['sound'])} sound cases"
        in design
    )
    beyond = [r["silent"] for r in of["longer"] if not r["warned"]]
    assert len(beyond) == 6
    assert f"{min(beyond):.0%} to {max(beyond):.0%} of the verdicts were still wrong" in design


def test_the_example_gives_the_measured_click_rates_and_verdicts():
    results = measured("open-bandit")
    assert results["candidate_budget"] == 1
    forward = [r for r in results["results"] if r["log"] == "random"]
    back = [r for r in results["results"] if r["log"] == "bts"]
    assert [r["campaign"] for r in forward] == [r["campaign"] for r in back]
    for name in ("README.md", "docs/CASE-STUDY.md"):
        for r in forward:
            rates = " | ".join(f"{r[k]:.2%}" for k in ("logged_rate", "predicted", "actual"))
            verdict = VERDICTS[r["verdict"]]
            assert f"| {r['campaign'].capitalize()} | {rates} | {verdict} |" in page(name)
    # What the pages say below the table.
    assert all(r["low"] <= r["actual_lift"] <= r["high"] for r in forward)
    assert {r["verdict"] for r in back} == {"insufficient_evidence"}
    assert max(abs(r["gap_z"]) for r in back) < 1.65
    assert all(r["high"] > 0 for r in back)


def test_the_pages_give_the_measured_email_results():
    results = measured("email")
    assert (results["candidate_budget"], results["splits"]) == (1, 25)
    rules = {r["rule"]: r for r in results["results"]}
    inside = f"{sum(r['within_90'] for r in rules.values()) / len(rules):.0%}"
    evidence, study = page("docs/EVIDENCE.md"), page("docs/CASE-STUDY.md")
    assert f"{inside} of the results fell inside the 90% range" in evidence
    assert f"{inside} of results fell inside the 90% range" in study
    names = {
        "Nobody gets an email": ("Emailing nobody", "Email nobody"),
        "Men's email to everyone": (None, "Everyone gets the men's email"),
        "Match past purchases": ("Emailing by past purchases", "Match past purchases"),
    }
    for rule, (short, row) in names.items():
        told, happened = rules[rule]["predicted"], rules[rule]["actual"]
        if short:
            assert f"{short}: {told:.1%} predicted, {happened:.1%} happened" in evidence
        assert f"| {row} | {told:.2%} | {happened:.2%} |" in study
    assert rules["Nobody gets an email"]["verdicts"] == {"block": 25}


def test_the_evidence_page_gives_the_measured_error_rates():
    evidence, results = page("docs/EVIDENCE.md"), measured("calibration-budget-1")
    assert f"{results['trials']:,} trials each" in evidence
    assert "one candidate per log (`candidate_budget = 1`)" in evidence
    assert {r["scenario"] for r in results["results"]} == set(SITUATIONS)
    for row in results["results"]:
        shares = " | ".join(percent(row[k]) for k in ("approve", "block", "refuse"))
        assert f"| {SITUATIONS[row['scenario']]} | {shares} |" in evidence


def test_the_evidence_page_gives_the_measured_intervals():
    evidence, results = page("docs/EVIDENCE.md"), measured("textbook-comparison")["results"]
    assert results
    for name in dict.fromkeys(r["data"] for r in results):
        shares = " | ".join(f"{r['coverage']:.1%}" for r in results if r["data"] == name)
        assert f"| {shares} |" in evidence, name
