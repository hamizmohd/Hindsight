# Hindsight

[![CI](https://github.com/hamizmohd/Hindsight/actions/workflows/ci.yml/badge.svg)](https://github.com/hamizmohd/Hindsight/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![MIT licence](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

**Should the new model go live? Hindsight answers from decisions you already logged, before any customer sees it.**

[Look at an example](https://hamizmohd.github.io/Hindsight/) or [try it](#try-it).

## The problem

Your system makes decisions: which offer to show, what price to ask, which language model to ask. Now there is
a new model. An A/B test is slow, and a bad model costs money while it runs. Averaging the old log only
shows what followed the old model's choices.

If the old system sometimes tried other options, its log can still answer. Hindsight gives more weight to decisions that
the new model would make more often, estimates what would have happened, and gives one of three verdicts:

| Verdict | Meaning | Exit code |
|---|---|---|
| **Approve** | Every requirement is met with the confidence you asked for | 0 |
| **Block** | A requirement would be missed, or a group you named would be harmed | 1 |
| **Not enough evidence** | The log cannot support an answer, and the report says why | 2 |

After an approval, it can watch the gradual rollout and say when to stop.

It is free and runs on your own machine, without an account or API key. Your data stays there.

## One example

ZOZOTOWN, a fashion site, ran two recommendation policies side by side and published the logs. From the random policy's
log, Hindsight predicted the click rate of the other. That other policy kept changing, so its probabilities were rebuilt
from its own display log: each item's share of what it had shown in the hour before.

| Campaign | Random policy | Predicted | What really happened | Verdict |
|---|---|---|---|---|
| Men | 0.51% | 0.64% | 0.68% | Approve |
| Women | 0.48% | 0.67% | 0.64% | Approve |
| All | 0.35% | 0.50% | 0.50% | Approve |

The real improvement always fell inside the predicted interval. Measured with version 2.9.0 and one candidate per log.
[More tests](docs/EVIDENCE.md)

## See it in your browser

The real dashboard, recorded with simulated customers:

[![A verdict: the cheaper language-model router is approved](docs/images/report.png)](https://hamizmohd.github.io/Hindsight/#/evaluations/2f31ebba488277f9e2cdfc6bc27546be)

## Try it

You need Python 3.11 or newer. Tested on Windows and Linux.

```
python -m pip install https://github.com/hamizmohd/Hindsight/archive/refs/heads/main.zip
python -m hindsight serve
```

Open <http://localhost:8321> and take the tour: five short steps on simulated data. Ctrl+C stops it.
Everything is saved in `hindsight.db`, in the folder you started it from. This code may be newer than the
last [release](https://github.com/hamizmohd/Hindsight/releases). If your system says that its Python is "externally
managed", use [an environment of its own](docs/GUIDE.md#install).

Without a browser, as a pipeline would run it:

```
python -m hindsight demo hidden-harm --out demo
python -m hindsight evaluate --logs demo/logs.csv --candidate demo/candidate.csv --policy demo/policy.toml
```

This model wins more customers on average. The verdict is still **Block**, because tablet users would lose more than the
policy allows.

## What your log needs

One row for each decision, with what was chosen, what came of it, and the propensity:

| decision_id | user_id | action | propensity | x0 | converted |
|---|---|---|---|---|---|
| d1 | u1 | bundle | 0.22 | 0.4 | 1 |

**Propensity** is the probability with which your live system picked the action it took. Log it at the moment of the
decision. The system must sometimes try other actions, or no method can answer reliably.

You also need the new model's probabilities for the same decisions, and a short policy file that says what it must
prove. [The guide](docs/GUIDE.md) shows all three.

Check your log before you have a new model:

```
python -m hindsight check --logs demo/logs.csv --policy demo/policy.toml
```

## The main limits

- **An approval means "safe enough to start a gradual rollout"**, not "skip the A/B test".
- **It can be wrong.** A model exactly at your limit was approved in 4.8% of 2,000 simulated logs that judged one
  candidate each, and in 1.2% with the default of three. In 90 of 98 harder cases, nearly all with one candidate per
  log, wrong approvals stayed within 5%. The other 8, all with costs or revenue, gave 11% to 20% wrong verdicts: the
  amounts were larger, or varied more, under an action that the log rarely showed.
- **Use decisions the model did not learn from.** Otherwise a harmful one can be approved.
- **It judges only the groups you name.** Harm to a tiny group that the old system never explored can go unnoticed.
- **It cannot see slow effects**, such as customers tiring of offers.
- **Prices and ranked lists rest on an assumption** that no log can test. You must accept it in writing.
- **A log may judge three candidates by default.** This is a guard, not a lock: whoever drops rows, or starts a
  new database, can try again.
- **No company uses it yet.** There is no support contract.

[Every known limit](docs/DESIGN.md#known-limits)

## Run it for a team

[TEAM.md](docs/TEAM.md) covers Docker, access keys, company sign-in, PostgreSQL and alerts.

## Read more

- [Guide](docs/GUIDE.md): your own data, the policy, approvals, signed verdicts
- [Integration](docs/INTEGRATION.md): logging in a live service, GitHub Actions, rollouts, re-checks
- [Features](docs/FEATURES.md): everything it can do
- [Scope](docs/SCOPE.md): what is core or extra, and what support to expect
- [Pilot](docs/pilot): test or review it
- [Evidence](docs/EVIDENCE.md) and [case study](docs/CASE-STUDY.md), including what went wrong
- [Comparison](docs/COMPARISON.md) with other tools, and where they are better
- [Roadmap](docs/ROADMAP.md), [changes](CHANGELOG.md), [contributing](CONTRIBUTING.md) and
  [reporting a security problem](SECURITY.md)

[MIT licence](LICENSE)
