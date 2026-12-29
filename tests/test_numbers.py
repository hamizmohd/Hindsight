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


def test_the_design_guide_gives_the_measured_rollouts():
    saved, design = measured("rollout-calibration"), page("docs/DESIGN.md")
    of = {r["world"]: r for r in saved["results"]}
    assert f"{saved['trials']:,} rollouts per row" in design
    for world, row in {
        "one metric": "5%",
        "baseline drifts between stages": "5%, with a baseline that changes between steps",
        "rare events (0.5%)": "0.5%",
        "very rare events (0.1%)": "0.1%",
        "nearly always (99.9%)": "99.9%",
    }.items():
        told = f"{of[world]['rollback']:.1%} | {of[world]['naive_rollback']:.1%}"
        assert f"| {row} | {told} |" in design
    for world, row in {
        "errors 2% -> 6%, 1.5 allowed": "errors rise from 2% to 6%, 1.5 points allowed, after "
        "20,000 users of the new model",
        "5% -> 3%, after 20,000": "conversion falls from 5% to 3%, after 20,000",
        "5% -> 3%, after 50,000": "the same, after 50,000",
        "6% -> 4%, after 20,000": "from 1 point better to 1 point worse, after 20,000",
        "5% -> 4%, after 20,000": "conversion falls from 5% to 4%, after 20,000",
    }.items():
        r = of[world]
        told = f"{r['rollback']:.1%} | {r['median_units']:,.0f} | {r['average_rollback']:.1%}"
        assert f"| {row} | {told} | {r['average_units']:,.0f} |" in design


def test_the_design_guide_gives_the_measured_ageing():
    saved, design = measured("aging-calibration"), page("docs/DESIGN.md")
    of = {r["world"]: r for r in saved["results"]}
    assert f"{saved['trials']:,} models per row" in design
    for world, row in {
        "new users": "a model exactly at its limit, called aged",
        "the same users in every period": "the same, with the same users in every period",
    }.items():
        assert f"| {row} | {of[world]['aged']:.1%} | {of[world]['t_tests']:.1%} |" in design
    for far, period in ((5, 4), (5, 13), (3, 4), (3, 13), (1, 4)):
        points = "point" if far == 1 else "points"
        r = of[f"to {far} {points} worse, in period {period}"]
        told = f"{percent(r['aged']) if r['aged'] == 1 else format(r['aged'], '.0%')}"
        row = f"| {far} {points} worse, in period {period} | {told} | {r['delay']:.1f} periods |"
        assert row in design


def test_the_design_guide_gives_the_measured_rollouts_with_repeated_failures():
    design, changes = page("docs/DESIGN.md"), page("CHANGELOG.md")
    now = measured("rollout-repeats")["results"]
    before = [
        r
        for name in ("rollout-repeats-before", "rollout-repeats-before-more")
        for r in measured(name)["results"]
    ]
    old, new = ({r["case"]: r["completed"] for r in rows} for rows in (before, now))
    for case, row in {
        "1 user in 300 fails 20 of 20 times": "1 user in 300, 20 of 20 times",
        "1 user in 1,000 fails 20 of 20 times": "1 user in 1,000, 20 of 20 times",
        "1 user in 3,000 fails 20 of 20 times": "1 user in 3,000, 20 of 20 times",
        "the same, last step 5%": "1 user in 1,000 loses 20 of 20 successes, last step 5%",
        "lists of 10, 1 user in 1,000 fails at every position": "1 user in 1,000, at all 10 "
        "positions of a list",
        "5% have 20 decisions, 1 user in 1,000 fails always": "1 user in 1,000, and 5% of the "
        "users make 20 decisions",
        "1 user in 1,000 fails 40 times, 20 on average": "1 user in 1,000, 40 times, 20 on average",
    }.items():
        assert f"| {row} | {old[case]:.1%} | {new[case]:.1%} |" in design
    repeats = [r for r in now if not r["sound"] and not r["case"].startswith("one decision")]
    worst = max(r["completed"] for r in repeats)
    assert (
        f"In all {len(repeats)} cases with repeated failures it was at most {worst:.1%}" in design
    )
    assert f"at most {worst:.1%} in the {len(repeats)} cases with repeated failures" in changes
    busy = "2% have 50 decisions, 1% fail, limit 0.5 points"
    assert [r["case"] for r in now if r["sound"] and r["completed"] < 1] == [busy]
    assert sum(r["sound"] for r in now) == 7  # the busy one and the "six kinds"
    longer = measured("rollout-busy")
    (row,) = longer["results"]
    assert (longer["looks"], row["case"], row["completed"], old[busy]) == (600, busy, 1, 1)
    half = f"{row['median_looks'] * 1000:,.0f}"
    assert f"and {new[busy]:.1%} do now" in design
    assert f"half of them within {half}" in design
    assert f"half of the sound ones needed {half} users, where 68,000 were enough" in changes
    assert next(r["median_looks"] for r in before if r["case"] == busy) == 68


def test_the_design_guide_gives_the_measured_small_groups_and_large_customers():
    design, changes = page("docs/DESIGN.md"), page("CHANGELOG.md")
    rows = {
        "stress-corner": {
            "corner, logged 2%": "Harm in 1% of the traffic, action logged there at 2%",
            "corner, logged 1%": "the same, logged at 1%",
            "corner, logged 5%": "the same, logged at 5%",
            "corner, no feature shows it": "the same at 2%, and no feature shows the group",
            "corner, harm in every second decision": "**the same at 2%, harm in every second "
            "decision**",
            "corner, sales rise there": "the same at 2%, but sales rise there",
        },
        "stress-costs": {
            "corner, costs": "Costs instead of failures, logged at 2%",
            "corner, costs, a few huge": "the same, a few huge",
            "corner, costs, logged 5%": "Costs, logged at 5%",
        },
        "stress-large": {
            "large customers, one makes a quarter": "300 customers, the largest makes a quarter",
            "large customers, each likes other models": "the same, and each likes other models",
            "large customers, same action each time": "the same, and each gets the same action "
            "every time",
            "large customers, other tastes, same action each time": "300 customers, the largest "
            "a quarter, other tastes, same action every time",
            "large customers, one makes 40%": "300 customers, the largest makes 40%",
            "large customers, one makes 40%, other tastes, same action": "the same, other "
            "tastes, same action every time",
            "large customers, one makes 9%": "300 customers, the largest makes 9%",
            "large customers, 3,000 of them": "3,000 customers, a few very large",
            "large customers, three of 16% who gain or lose 10 points": "**Three of 16% with "
            "opposite tastes**",
        },
    }
    worst = {}
    for name, told in rows.items():
        old, new = (
            {r["case"]: r for r in measured(f"{name}{end}")["results"]} for end in ("-before", "")
        )
        assert set(old) == set(new) == set(told)
        for case, row in told.items():
            shares = [f"{d[case][w]:.1%}" for w in ("approved", "blocked") for d in (old, new)]
            assert f"| {row} | {' | '.join(shares)} |" in design
        worst[name] = [
            max(r["approved"] for case, r in d.items() if "three of 16%" not in case)
            for d in (old, new)
        ]
    before, now = worst["stress-large"]
    assert f"up to {before:.1%} of the models at the limit were approved" in changes
    assert f"Now it is at most {now:.1%}, with one exception" in changes
    before, now = (max(worst["stress-corner"][i], worst["stress-costs"][i]) for i in (0, 1))
    assert f"up to {before:.1%} were approved before, and at most {now:.1%} now" in changes


def test_the_design_guide_gives_the_measured_hard_cases():
    design = page("docs/DESIGN.md")
    old, new = (
        {r["case"]: r for r in measured(name)["results"]}
        for name in ("stress-before-2.8.0", "stress-2000")
    )
    for row, case, error in (
        ("Rare failure, only a tenth of the decisions change", "part moves, 10%", "approved"),
        (
            "the same, towards an action the log rarely shows",
            "part moves, 10%, rarer action",
            "approved",
        ),
        (
            "Very rare failure, and every weight is another one",
            "shop, very rare failure",
            "approved",
        ),
        (
            "Failures of one user come together, 100 decisions each",
            "users, 100 decisions",
            "approved",
        ),
        ("Rare events that are counted", "count, rare", "approved"),
        ("Costs with a few huge values", "money, cost, huge values", "approved"),
        (
            "the same, only some customers get a rare action",
            "shop, huge costs, some customers",
            "approved",
        ),
        ("Costs, a few very active users", "shop, costs, very active users", "approved"),
        (
            "More frequent costs just where the choice changes",
            "part moves, larger costs there",
            "approved",
        ),
        (
            "Costs four times larger under a new action, 60 seen with it",
            "shop, costs 4 times larger, some customers",
            "approved",
        ),
        (
            "**Costs that differ more under a new action, 360 seen**",
            "unseen, wider costs, 360 seen",
            "approved",
        ),
        (
            "**Costs that are larger and differ more under a new action, 100 seen**",
            "unseen, larger costs with the new action",
            "approved",
        ),
        (
            "**the same, 10 seen, only a tenth of the decisions change**",
            "unseen, larger costs, part moves",
            "approved",
        ),
        (
            "**Revenue that differs more under a new action, 20 orders seen**",
            "unseen, wider revenue",
            "blocked",
        ),
        ("Revenue with a few huge values", "money, revenue, huge values", "blocked"),
        ("20 groups with rare conversions", "groups, 20 rare conversions", "blocked"),
        ("`compare`, rare failures", "pair, rare", "wrong winner"),
        (
            "Ranked lists, rare failure, few lists change",
            "lists, rare, part moves",
            "approved",
        ),
    ):
        shares = " | ".join(f"{d[case][error.replace(' ', '_')]:.1%}" for d in (old, new))
        assert f"| {row} | {error} | {shares} |" in design


def test_the_design_guide_gives_the_measured_cost_of_a_safer_bound():
    design = page("docs/DESIGN.md")
    first = {
        "conversions, 20%": "Conversions, 20%",
        "conversions, 20%, 10 decisions per user": "the same, 10 decisions per user",
        "failures, 1%": "Failures, 1%",
        "failures, 0.3%": "Failures, 0.3%",
        "failures, 1%, only 10% of decisions change": "Failures, 1%, only a tenth of the "
        "decisions change",
        "failures, 1%, 20 decisions per user": "Failures, 1%, 20 decisions per user",
        "shop, failures, very active users": "Failures, a few very active users*",
        "cost, 30% of decisions, mild": "Costs, mild",
        "cost, 5% of decisions, a few huge": "Costs, a few huge",
        "shop, costs, very active users": "Costs, a few very active users*",
        "shop, huge costs, some customers": "Costs, a few huge, only some customers get a rare "
        "action*",
        "shop, revenue, huge orders": "Revenue, a few huge orders*",
        "shop, common conversions": "Conversions, common*",
        "ranked lists, failures, 1%": "Ranked lists, failures, 1%",
        "compare, conversions, 20%": "`compare`, conversions, 20%",
        "compare, failures, 1%": "`compare`, failures, 1%",
    }
    saved = {r["model"]: r for r in measured("approval-cost-budget-1")["results"]}
    assert set(saved) == set(first)
    for model, row in first.items():
        r = saved[model]
        more = r["more_room"]
        needs = (
            "none"
            if f"{more:.0%}" == "0%"
            else f"{more:.0%}"
            if more < 1
            else f"{1 + more:.0f} times as much"
        )
        assert f"| {row} | {' | '.join(f'{a:.1%}' for a in r['approved'])} | {needs} |" in design
    second = {
        "conversions, 20%": "Conversions, 20%",
        "failures, 1%": "Failures, 1%",
        "failures, 1%, only 10% of decisions change": "Failures, 1%, only a tenth of the "
        "decisions change",
        "shop, failures, very active users": "Failures, a few very active users",
        "cost, 30% of decisions, mild": "Costs, mild",
        "cost, 5% of decisions, a few huge": "Costs, a few huge",
        "shop, huge costs, some customers": "**Costs, a few huge, only some customers get a rare "
        "action**",
        "shop, costs, very active users": "Costs, a few very active users",
        "shop, revenue, huge orders": "Revenue, a few huge orders",
        "corner, logged 2%": "Harm in 1% of the traffic, action logged there at 2%",
        "large customers, one makes a quarter": "300 customers, the largest makes a quarter",
        "large customers, same action each time": "the same, and each gets the same action every "
        "time",
        "large customers, one makes 40%": "300 customers, the largest makes 40%",
        "large customers, one makes 40%, other tastes, same action": "the same, other tastes, "
        "same action every time",
        "large customers, one makes 9%": "300 customers, the largest makes 9%",
        "large customers, 3,000 of them": "3,000 customers, a few very large",
    }
    old, new = (
        {r["model"]: r["approved"] for r in measured(f"approval-cost-{v}")["results"]}
        for v in ("2.9.0", "2.10.0")
    )
    for model, row in second.items():
        shares = [
            f"{now:.1%}" if before < 1 else "not reached"
            for before, now in zip(old[model], new[model], strict=True)
        ]
        assert f"| {row} | {' | '.join(shares)} |" in design


def test_the_design_guide_gives_the_measured_rare_harm():
    design = page("docs/DESIGN.md")
    one, three = (measured(f"rare-harm-budget-{n}")["results"] for n in (1, 3))
    rows = [(a, b) for a, b in zip(one, three, strict=True) if "approved" in a]
    assert len(rows) == 4
    for a, b in rows:
        row = re.search(rf"\| {a['today']:.1%} and {a['new']:.1%} \| [\d.]+% \| (.*?) \|\s", design)
        assert row, a
        assert f"{row[0]}{b['approved']:.1%} |" in design
        assert row[1] == f"{a['approved']:.1%}"


def test_the_design_guide_gives_the_measured_forecasts():
    design = page("docs/DESIGN.md")
    old, new = (
        {r["log"]: r["passed"] for r in measured(name)["results"]}
        for name in ("check-forecast-before", "check-forecast")
    )
    rows = {
        "cost, 30% of decisions, mild": "Costs, mild",
        "cost, 5% of decisions, a few huge": "Costs, a few huge",
        "cost, mild, 20 decisions per user": "Costs, mild, 20 decisions per user",
    }
    for log, now in new.items():
        shares = " | ".join(f"{p:.1%}" for p in (*old[log], *now))
        assert f"| {rows.get(log, log[0].upper() + log[1:])} | {shares} |" in design
    every = [p for passed in new.values() for p in passed]
    assert f"From {min(every):.1%} to {max(every):.1%} passed" in design

    # The forecast of 2.10.0, before its largest weight was repaired.
    changes = page("CHANGELOG.md")
    was = {r["log"]: r for r in measured("check-forecast-2.10.0")["results"]}
    huge = was["cost, 5% of decisions, a few huge"]["passed"]
    assert min(r["passed"][0] for r in was.values()) == huge[0]
    assert f"with a few huge costs, {huge[0]:.1%} of such logs passed" in changes
    larger = max(
        now / before
        for r in measured("check-forecast")["results"]
        for now, before in zip(r["promised_effect"], was[r["log"]]["promised_effect"], strict=True)
    )
    assert f"up to {larger - 1:.0%} larger" in changes


def test_the_design_guide_gives_the_other_measured_rates():
    design = page("docs/DESIGN.md")
    said = [r for r in measured("opinions")["results"] if "method" in r]
    held = {(r["world"], r["method"]): r["coverage"] for r in said}
    error = {(r["world"], r["method"]): r["rmse"] for r in said}
    worlds = ("good overlap", "weak overlap")
    for method, row in (("doubly_robust", "DR (decides)"), ("snips", "SNIPS"), ("ips", "IPS")):
        errors = " | ".join(f"{error[w, method]:.4f}" for w in worlds)
        ranges = ", ".join(f"{held[w, method]:.1%}" for w in worlds)
        assert f"| {row} | {errors} | {ranges} |" in design

    approved, blocked, *worse = measured("rechecks")["results"]
    for r, row in ((approved, "ever wrongly approved"), (blocked, "ever wrongly blocked")):
        assert f"| {row} | {r['here']:.1%} | {r['full_error']:.1%} |" in design
    for r in worse:
        points = f"{r['worse_by'] * 100:g} point{'s' if r['worse_by'] < 0.01 else ''}"
        logs = "the first log" if r["after_logs"] == 1 else f"{r['after_logs']:g} logs"
        assert f"| {points} | {r['blocked']:.0%} | {logs} |" in design

    limit = next(r for r in measured("improve")["results"] if "at its limit" in r["scenario"])
    told = f"Of {limit['suggested']} suggestions placed exactly at their limit"
    assert told in design
    assert f"the gate approved {limit['approved']:.1%}." in design

    lists = measured("choices-lists-5000")
    rates = {f"{r['false_approval']:.1%}" for r in lists["results"] if "broken" not in r["case"]}
    assert len(rates) == 1
    assert f"were approved in {rates.pop()} of {lists['trials']:,} logs" in design

    many = measured("stress-5000")
    common = next(r for r in many["results"] if r["case"] == "yes/no, common")
    assert (
        f"{common['approved']:.1%} approved and {common['blocked']:.1%} blocked in "
        f"{many['trials']:,} logs" in design
    )
