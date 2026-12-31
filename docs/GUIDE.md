# Guide

- [Install](#install)
- [Use your own data](#use-your-own-data)
- [Check the log first](#check-the-log-first)
- [Get the verdict](#get-the-verdict)
- [Require evidence for a group](#require-evidence-for-a-group)
- [Check exposure to large costs](#check-exposure-to-large-costs)
- [Confirm a verdict](#confirm-a-verdict)
- [Let someone else agree first](#let-someone-else-agree-first)
- [Keep your release rules in versions](#keep-your-release-rules-in-versions)
- [Prove who issued a verdict](#prove-who-issued-a-verdict)

## Install

Needs Python 3.11 or newer. It is tested on Windows and Linux. It should run on macOS
too, but the tests do not run there. The first command takes a minute or two:

```
python -m pip install hindsight-gate
python -m hindsight serve
```

To keep it apart from your other Python packages, or if your system says that its Python is "externally managed",
run `python -m venv hindsight-env` first. Then use `hindsight-env\Scripts\python` on Windows, or
`hindsight-env/bin/python` elsewhere, in place of `python`.
Wherever these pages say `hindsight`, `python -m hindsight` does the same.

The dashboard is at <http://localhost:8321>. Its guided tour goes from an approval to a rollout that is stopped.
Everything is saved in `hindsight.db`, in the folder you started it from.

## Use your own data

[INTEGRATION.md](INTEGRATION.md) shows how to add logging to a live service with
`hindsight.sdk`, and [examples/offers.py](../examples/offers.py) runs the whole journey offline.

In the dashboard, **New evaluation** asks for two files, recognises their columns, and turns your
answers into the rules. JSON lines, SQLite, Parquet, compressed files and other CSV styles are prepared
there first, column by column. It names the problems it finds before you send anything. For the command line you
need three files; the first two hold the same decisions in the same order.

**Decision log:** what happened.

| decision_id | user_id | action | propensity | x0 | converted | complained |
|---|---|---|---|---|---|---|
| d1 | u1 | bundle | 0.22 | 0.4 | 1 | 0 |

`propensity` is the probability the live system gave the action it took. **You must log this, and the
live system must sometimes explore.** Without it, no method can answer the question reliably.

**Candidate:** the probability the new model gives every action, in `p_<action>` columns summing to 1.

| decision_id | p_no_offer | p_bundle | ... |
|---|---|---|---|
| d1 | 0.10 | 0.65 | ... |

**Use decisions that the new model did not learn from.** A model remembers the luck of the rows it was trained on, and
the same rows then praise it. Hindsight [cannot see this](DESIGN.md#known-limits), and a harmful model can be approved.
Train on older decisions and judge on newer ones, or keep a part of the users out of the training.

**Policy:** what the model must prove. `hindsight demo better` writes a commented example.

```toml
name = "Offer model v2"

[columns]
cluster = "user_id"          # decisions by one user are not independent
features = ["x0"]

[[metrics]]
name = "converted"
role = "primary"
min_improvement = 0.0        # must be better than today

[[metrics]]
name = "complained"
role = "guardrail"
direction = "decrease"       # fewer is better; without this line, more counts as better
min_improvement = -0.01      # a share, not a percentage: at most 1 extra complaint per 100 decisions
```

**Limits are shares, not percentages.** For a yes/no result, 1 percent is `0.01`. Who writes `-1` allows a loss of 100 in
100 decisions. Hindsight refuses such a limit before it judges anything: if 10% convert today, no model can lose more than
0.10, so `-0.10` or below protects nothing. It cannot refuse a limit that is only too generous, such as `-0.5` for 1%
complaints, or a missing `direction`. For amounts such as costs there is no such rule. So `hindsight check` says in words
what each limit allows. Read that before the first evaluation.

The rules are fixed the first time a log is used, and each log may judge three candidates by default. Both limits make
it harder to try again until something passes. They are a guard, not a lock: reordering or converting the log does not
reset them, but dropping rows from it does, and so does a new database. If that matters to you, give everyone one
shared database that they cannot replace, such as [a server for the team](TEAM.md).

## Check the log first

You do not need a new model to find out whether your log can judge one:

```
hindsight check --logs demo/logs.csv --policy demo/policy.toml
```

It says whether the live system explored enough, whether the logged probabilities are believable, what your limits mean
in words, and the smallest change this log could prove. For costs and revenue it also names the actions with fewer than
500 logged amounts, because verdicts on them [can be wrong too often](DESIGN.md#known-limits). It records nothing and
uses none of the log's three attempts. The same check is a button on the New evaluation page.

## Get the verdict

```
hindsight demo better --out demo
hindsight evaluate --logs demo/logs.csv --candidate demo/candidate.csv --policy demo/policy.toml
```

In a deployment pipeline the exit code is the decision: 0 approve, 1 block, 2 not enough evidence. 3 means an error,
never a verdict.

## Require evidence for a group

In the development checkout, generate `python -m hindsight demo better --out example`.
Replace its existing `[segments]` table with the following. Keep the metrics and
their `segment_min_improvement` values. Use a fresh database for practice.

```toml
[segments]
columns = ["device", "country"]
min_decisions = 500
required = [{ column = "device", value = "tablet", metrics = ["converted", "complained"] }]
```

Use the TOML upload or a saved policy. The visual form does not author these rules.
Version 2.10.2 cannot read them. Set the rule **before** evaluating any candidate
on a log. Changing it changes the rules ID and requires fresh evidence.

Every observed group with a metric limit must occupy at least 30 independent
buckets and have at least 100 effective decisions before approval. Collect
more independent observations and improve candidate action coverage when this
check fails. A missing group cannot be detected from observed rows alone.
Above these minimums, inconclusive findings can coexist with approval.
With the explicit requirement above,
both tablet lower bounds must exceed their respective limits. A missing, pooled,
too small or uncertain group prevents approval. Check labels, then collect more
independent observations, events and action coverage. Clear violations still
block when overall evidence checks pass. Single columns only. The 50 largest
values per column are separate, and pooled or missing labels cannot be required.

Groups need enough decisions, 30 occupied buckets, effective sample size of at
least 100 and adequate weight balance. Passing also needs `evidence.min_events`
(default 20). A harm finding can use five events. The gate divides the candidate's
error budget by the number of eligible group and metric tests. Eligibility depends
on observed events, so this adjustment gives no demonstrated familywise guarantee.
Use independent units, logged randomization, complete outcomes and a fixed candidate.
Review [known estimation risks](statistical-validation.md) before acting.

### Confirm a rare group on fresh data

When a rare group has too few decisions to judge, keep the original refusal.
If you can sample independent decisions separately within every group, plan a
fresh, fixed-size confirmation study. The development version supports one
exhaustive segment column. This policy tests conversion and limits added
complaints to two percentage points in **each** tier.

```toml
name = "Tier confirmation"
[[metrics]]
name = "converted"
role = "primary"
min_improvement = 0.0
segment_min_improvement = 0.0
[[metrics]]
name = "complained"
role = "guardrail"
direction = "decrease"
min_improvement = -0.02
segment_min_improvement = -0.02
[statistics]
candidate_budget = 1
[segments]
columns = ["tier"]
stratified = true
required = [
  {column="tier", value="small", metrics=["converted", "complained"]},
  {column="tier", value="large", metrics=["converted", "complained"]}
]
```

Choose the candidate, limits, pre-action groups and quotas before observing
outcomes. Sample at random within each group, using the original logging
policy and recording its true probabilities. Do not duplicate rows, sample
by outcome, reuse the failed log or stop once the result looks favorable.
The software checks labels and evidence. It cannot verify random sampling
or your stopping rule. Account for any earlier candidate selection.

Each group must pass every metric at a limit at least as strict as the
overall limit. The full gate runs separately within each group as well.
Missing, unexpected or pooled labels prevent approval. Sample means,
effects and intervals describe the quota mix. Never use them to predict
the production average. Monitor actual traffic and group outcomes separately.
This mode excludes clustered decisions, temporal drift and aggregate cost
bounds. Retain those protections when the application needs them.

For quota studies, `hindsight check` reports the smallest declared sample
and flags missing or unexpected strata. It omits pooled power projections.
`hindsight compare` shows differences in the sample but gives no deployment
ranking. Even a large difference can reverse under different group proportions.

If a group fails **Weights balance**, compare its mean importance weight with
1. The check fails only if the gap exceeds both the configured absolute
tolerance and three estimated standard errors. Verify that candidate
actions were possible and probabilities reflect final actions after
overrides. Chance can trigger this check even with accurate logging. Keep
the inconclusive result and plan an independent study with a fixed stopping
rule. Do not discard rows, relax thresholds or keep sampling until a pass.

Use a nonblank customer column for repeated decisions. Reserve the literal
labels `(missing)` and `(other)` for the report. When crossing columns,
rename any column or value containing the multiplication sign (U+00D7)
so distinct combinations retain distinct identities.

## Check exposure to large costs

The development version can require independent evidence that average costs
will fall even when the log might have missed expensive requests. For example,
suppose an enforced tariff caps every request at six units, and the logger
randomizes over three actions with each probability at least 0.25. Put the
following in the policy before collecting the evaluation log.

```toml
[[metrics]]
name = "cost"
role = "primary"
direction = "decrease"
min_improvement = 0.0
bounded_cost = { maximum = 6.0, min_propensity = 0.25 }
```

Both guarantees must hold for **all** eligible actions in every context.
Never use a maximum or minimum inferred from a sample. Verify the logger and
the enforced total cost including retries, taxes and failures. The gate rejects
observed contradictions. It cannot detect an unlogged exception. When a credible
ceiling or exploration floor is unavailable, withhold deployment authorization
and evaluate under a controlled design.

Use this only for independent, single-action decisions with full support and
complete outcomes. The candidate and evaluation horizon must be fixed in advance.
Clustered, restricted-action, list and continuous policies cannot use this option.
The additional lower bound applies to average cost improvement, excluding group
and individual guarantees. It may require much more data than the model estimate.
See [how approval checks work](DESIGN.md#approval-evidence).

### When the log contains too few bills

Two bills on a preferred action cannot establish how expensive the next one
will be. Keep the release paused. Check coverage in the contexts where the
candidate actually changes decisions. Freeze the model, population, metrics,
limits, safety controls and sample size before collecting independent evidence.
Do not lower an event threshold or rerun a test until it passes.

One [synthetic confirmation design](statistical-validation.md) uses a fresh
50/50 randomized mixture of incumbent and candidate policies. For each logged
action, record half its incumbent probability plus half its candidate probability.
If an action had probabilities 0.05 and 1, log 0.525 when that action is taken.
The other action has probability 0.475. Log all outcomes, including failures.
For mean differences the candidate gain against the mixture is half its gain
against the incumbent. A zero limit stays zero. For a nonzero absolute limit,
halve it before the experiment and double reported gain endpoints when comparing
with the original goal. Check every guardrail and group separately. This assumes
stable populations, independent decisions and no interference between arms.
The example is a simulation. Any live experiment needs its own safety review.

The development version requires a current approval to begin a new rollout.
Older reports can still be inspected. Reevaluate on fresh evidence before
starting a rollout. Existing rollout records remain unchanged.

## Require a decision to repeat

For higher-risk single-action comparisons, decide before collecting the log
whether to require the result to hold in two disjoint samples. Add this line
to the existing statistics table, or create the table if absent.

```toml
[statistics]
replicate = true
```

Keep stable decision IDs and set `columns.cluster` for repeat customers.
Every customer stays in one half. A full-log approval must also pass in each
half. A block needs the same failed metric or named group and metric in all
three evaluations. Otherwise the verdict is insufficient evidence. **Do not
deploy on that verdict**, even if the full-log metrics all show a pass.
Read the “Independent halves agree” check for the two decisions. A log that
was already inconclusive skips the extra work.

For clustered decisions the full log must also support each improvement
using raw inverse propensity weighting. This check can withhold approval
even when both halves pass. Replicated cluster approvals from earlier builds
need a fresh evaluation before a new rollout.

Each half must independently meet the original evidence minimums. Even double
the usual sample can fall short if traffic is concentrated. Preflight describes
the full log only. Plan the sample size with simulations and freeze the policy
and IDs before observing outcomes. Never try several splits or turn replication
off until an answer passes. A shared logging error can affect both halves.
See the [measured tradeoffs](statistical-validation.md).

## Confirm a verdict

Download a report as JSON. Anyone with that file and the original data can recompute it, without your
server or its database. Exit code 0 means every number was reproduced, 1 means something differs.
Use the version named in the report, because versions can calculate differently:

```
hindsight replay hindsight-1a2b3c4d.json --logs demo/logs.csv --candidate demo/candidate.csv
```

## Let someone else agree first

An admin can require that one to five people besides the submitter approve a model before its rollout starts, in
Settings or with:

```
hindsight project approvals default 1
```

Models that wait appear on the Overview. An approval needs a personal access key or a company account, and
nobody can approve a model that they submitted with it. If it is not known who submitted, for example from the command
line, one more approval is needed instead. Every approval and change of the setting is in the audit trail. It compares
keys and accounts, so it cannot stop one person who holds two: [what it cannot stop](DESIGN.md#approvals).

## Keep your release rules in versions

Save a policy under a name. Every change becomes the next version, and each version says in words what it changed and,
where that is certain, whether it makes approval easier:

```
hindsight policy save offers policy.toml --note "Finance accepts a little more"
hindsight policy changes offers
hindsight evaluate --logs log.csv --candidate model.csv --saved-policy offers@2
```

Without `@2` the newest version is used. The dashboard has the same under Settings, and a report's Record tab names
the version whose rules it used.

## Prove who issued a verdict

Make a key once, and give the `.pub` file to everyone who checks your verdicts:

```
hindsight signing new team-key
```

Set `HINDSIGHT_SIGNING_KEY` to the path of the secret file `team-key`. From then on the server and the command
line sign every verdict. Whoever receives a report as JSON can check it:

```
hindsight verify hindsight-1a2b3c4d.json --public-key team-key.pub
```

Exit code 0 means that your key signed it and nothing was changed, 1 means it is not genuine. Signing uses
`ssh-keygen`, which comes with Windows and macOS and is in the `openssh-client` package on Linux.
