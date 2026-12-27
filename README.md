# Hindsight

[![CI](https://github.com/hamizmohd/Hindsight/actions/workflows/ci.yml/badge.svg)](https://github.com/hamizmohd/Hindsight/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![MIT licence](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

**A release gate for decision models. It judges a new model from decisions you already logged,
before any customer sees it, then watches its rollout.**

**[Look at an example](https://hamizmohd.github.io/Hindsight/)** in your browser, with nothing to install, or
[try it on your computer](#try-it) with two commands.

You have a new pricing, ranking, offer or recommendation model. An A/B test is slow, and a bad model
costs money while it runs. Hindsight replays your logs, estimates what the new model *would have*
done, and answers with one of three verdicts:

| Verdict | Meaning | Exit code |
|---|---|---|
| **Approve** | Every requirement is met with the confidence you asked for | 0 |
| **Block** | A requirement would be missed, or a group of users would be harmed | 1 |
| **Not enough evidence** | The log cannot support an answer, and the report says why | 2 |

It runs on your own machine. There are no API keys, paid services or uploads to anyone.

[![A verdict: the cheaper language-model router is approved](docs/images/report.png)](https://hamizmohd.github.io/Hindsight/#/evaluations/2f31ebba488277f9e2cdfc6bc27546be)

## Try it

Needs Python 3.11 or newer, on Windows, macOS or Linux. The first command takes a minute or two:

```
python -m pip install https://github.com/hamizmohd/Hindsight/archive/refs/heads/main.zip
python -m hindsight serve
```

Open <http://localhost:8321> and take the guided tour: five short steps on simulated data, from an
approval to a rollout that is stopped. Everything is saved in `hindsight.db`, in the folder you started it from.

To keep it apart from your other Python packages, or if your system says that its Python is "externally managed",
run `python -m venv hindsight-env` first. Then use `hindsight-env\Scripts\python` on Windows, or
`hindsight-env/bin/python` elsewhere, in place of `python`.
Wherever this guide says `hindsight`, `python -m hindsight` does the same.

## What it does

| Question | Where |
|---|---|
| Can it read the logs I already have? | `hindsight import`: JSON lines, SQLite, folders, Vowpal Wabbit, Azure Personalizer |
| Is my log good enough, before I build a model? | `hindsight check` |
| Is the new model better, on every metric that matters? | `hindsight evaluate` |
| Does it hurt one group while the average improves? | segments in the policy, also combined (`pairs = true`) |
| Is the log still like today's traffic? | freshness check, `--recent` |
| How wrong may the logged probabilities be before the answer flips? | every report |
| Would another method say the same? | second opinions, every report on single choices |
| Which of these five candidates should ship? | `hindsight compare` |
| Is there a better policy hiding in the log? | `hindsight improve` |
| Is it going well in production? May I look every hour? | `hindsight rollout`, Rollouts page |
| Has the new model aged since everyone got it? | `--holdback`, Rollouts page |
| Does the verdict still hold on this week's log? | `hindsight recheck`, or the model's page |
| Our service is not in Python | Kits for [JavaScript and TypeScript](kits/javascript), for [Java](kits/java) and for [Go](kits/go), OpenFeature, or `hindsight route` for the rest |
| What happened to this model so far? | Its own page: every verdict, rollout and change of rules |
| Did the traffic really stop? | The rollout page, from what each router reports |
| Who sends the users to the right model? | `hindsight route`, `hindsight.router` in Python, or your nginx with [ready settings](kits/nginx/hindsight.conf) |
| Can someone else confirm the verdict from the files alone? | `hindsight replay` |
| Did our team really issue this verdict? | `hindsight verify`, with the public key alone |
| Who approved what, and was it changed later? | `hindsight audit verify`, Audit page |

It handles single choices, ranked lists and numbers such as prices. That includes routers that choose a
language model per request: `hindsight demo llm-router` asks whether sending easy requests to a small
model saves money without worse answers.

In a deployment pipeline the exit code is the decision (3 means an error, never a verdict):

```
hindsight demo better --out demo
hindsight evaluate --logs demo/logs.csv --candidate demo/candidate.csv --policy demo/policy.toml
```

[action.yml](action.yml) wraps this as a GitHub Action.

[How it compares](docs/COMPARISON.md) with GrowthBook, LaunchDarkly, Argo Rollouts and open-source
libraries, including where they are better.

## Does it work?

**On a real shop.** ZOZOTOWN, a fashion site, ran two recommendation policies side by side
and published the logs. Hindsight saw only the random policy's log and predicted the click rate of the
other one:

| Campaign | Random policy | Predicted | What really happened | Verdict |
|---|---|---|---|---|
| Men | 0.51% | 0.64% | 0.68% | Approve |
| Women | 0.48% | 0.67% | 0.64% | Approve |
| All | 0.35% | 0.50% | 0.50% | Approve |

In all three, the real improvement fell inside the predicted interval. In the opposite direction, with
up to 12.4 million decisions, the estimates were also within 1.6 standard errors of the truth, but the
gate gave no verdict: some items were shown 5% to 36% less often than the logged probabilities said.

**On a real email experiment.** 64,000 customers were randomly sent one of two emails or none. For
six different targeting rules, Hindsight saw half of the customers and predicted the visit rate of
the other half, 25 times each. 88% of the results fell inside the 90% range. Emailing nobody: 10.6%
predicted, 10.6% happened. Emailing by past purchases: 18.4% predicted, 18.5% happened.

**On simulations with known answers** (2,000 trials each, 10,000 decisions, 5% error rate requested):

| Situation | Approve | Block | Refuse |
|---|---|---|---|
| Exactly on the limit (should approve at most 5%) | 4.8% | 5.2% | 90.0% |
| Same, 10 decisions per user | 4.2% | 5.2% | 90.6% |
| Same, policies overlap weakly | 4.2% | 5.3% | 90.5% |
| Clearly better | 99.7% | 0% | 0.3% |
| Clearly worse | 0% | 99.5% | 0.5% |
| Policies barely overlap | 0% | 0% | 100% |
| Log recorded wrong probabilities | 0% | 0% | 100% |

**Against textbook methods** (400 trials; a 90% interval should hold the truth 90% of the time):

| Decisions per user | Hindsight | IPS | SNIPS | Doubly robust |
|---|---|---|---|---|
| 1 | 89.5% | 89.0% | 88.0% | 88.5% |
| 10 | 91.5% | 86.8% | 88.5% | 88.2% |
| 30 | 90.8% | 81.5% | 82.8% | 83.0% |

The textbook versions were written for this comparison and treat every row as independent. That is
the usual shortcut, and it becomes overconfident when users return.

**Under load**, on one laptop: 3 million decisions judged in 15 seconds with 540 MB of memory; 40
clients at once with no failed request; about 8 minutes of steady traffic with flat memory; the
server killed 20 times mid-work with no acknowledged result lost and none counted twice.

The [case study](docs/CASE-STUDY.md) has the details, including what went wrong on the way. Every
number comes from a script in [benchmarks/](benchmarks).

## Use your own data

[docs/INTEGRATION.md](docs/INTEGRATION.md) shows how to add logging to a live service with
`hindsight.sdk`, and [examples/offers.py](examples/offers.py) runs the whole journey offline.

In the dashboard, **New evaluation** asks for two files, recognises their columns, and turns your
answers into the rules. JSON lines, SQLite, Parquet, compressed files and other CSV styles are prepared
there first, column by column. It names every problem before you send anything. For the command line you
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
direction = "decrease"
min_improvement = -0.01      # tolerate at most 1 extra complaint per 100 decisions
```

The rules are fixed the first time a log is used, and each log may judge three candidates by default.
Both limits stop people from trying again until something passes.

## Run it for a team

```
docker build -t hindsight .
docker run -p 8321:8321 -v hindsight:/data -e HINDSIGHT_TOKEN=<long random value> hindsight
```

Hindsight will not listen on a network without a token or company sign-in. Put HTTPS in front of it, and set
`HINDSIGHT_ALLOWED_HOSTS` to the host name people will use. Then give each person or service its own
key with `hindsight keys create --name ci --role submitter`. Viewers read, submitters evaluate and
run rollouts, admins manage projects and keys.

**Company sign-in.** People can sign in with the account they already have, if your company's login service speaks
OpenID Connect. Pipelines go on using keys. Register Hindsight there as a web application with the return address
`https://hindsight.example/auth/callback`, and start the server with:

```
HINDSIGHT_URL=https://hindsight.example
HINDSIGHT_OIDC_ISSUER=https://login.example
HINDSIGHT_OIDC_CLIENT_ID=<from the login service>
HINDSIGHT_OIDC_CLIENT_SECRET=<from the login service>
HINDSIGHT_OIDC_ROLES=ml-team=submitter; ml-leads=admin; ana@example.com=admin; *@example.com=viewer
```

The last line says who may do what, by group or by email address. Whoever matches several rules gets the strongest
role, and whoever matches none is not let in. An address counts only if the login service says that it has checked it.

- [INTEGRATION.md](docs/INTEGRATION.md#company-sign-in) lists the other settings and what to do when it does not work.
- A session lasts 8 hours. If someone leaves the company, block them in Settings or with `hindsight people block`:
  this works at once. Otherwise a session that is already open goes on until it ends.
- An account keeps the name of its first sign-in for good, so nobody can approve their own model under a new name.

**PostgreSQL.** One file is enough for most teams, and nothing needs to be installed. If you already run PostgreSQL
(14 or newer) and want its backups, install the driver and give Hindsight an empty database or schema of its own:

```
pip install "hindsight[postgres] @ git+https://github.com/hamizmohd/Hindsight"
HINDSIGHT_DB=postgresql://hindsight@db.example/hindsight hindsight serve
```

Put the password in `PGPASSWORD` or a `.pgpass` file, so that it does not appear in the list of running programs.
Connect directly: a pooler such as PgBouncer in transaction mode breaks the locks that servers use to share the work.

To bring along what you already have, stop every server and copy the file:

```
hindsight copy hindsight.db postgresql://hindsight@db.example/hindsight
```

This copies everything, with the whole audit history. The copy is compared with the original before it is saved, and
the original is only read. Then set `HINDSIGHT_DB` for the server and for every command. It works in the other
direction too.

**Several servers.** With PostgreSQL you can run as many servers as you like, behind a load balancer, so that Hindsight
stays up when one of them stops. Start each with the same `HINDSIGHT_DB` and the same other settings. Any server can
answer any request. Each judges the logs that were sent to it, one alert is sent once, and a log in the folder for
re-checks is judged once.

- If a server dies, another closes the evaluations it was working on and says so. Submit those again: the logs were
  only on the server that died. Logs from the folder for re-checks are judged again by themselves.
- Let the load balancer ask `/readyz`. It answers 503 when that server cannot reach the database. The question needs a
  host name from `HINDSIGHT_ALLOWED_HOSTS`, like any other.
- Keep the clocks of the servers in step, as most systems do by themselves.
- To upgrade, stop all servers if the changelog says that the database changes. Otherwise replace them one by one.

A file still has one server.

**Alerts.** Set `HINDSIGHT_WEBHOOK_URL` and restart the server. It then sends a message when a model is
rolled back, blocked or approved, or when the traffic split is wrong. With `HINDSIGHT_WEBHOOK_SECRET`
every message is signed, so the receiver can tell that it is genuine. Settings has a test button.

## Check the log first

You do not need a new model to find out whether your log can judge one:

```
hindsight check --logs demo/logs.csv --policy demo/policy.toml
```

It says whether the live system explored enough, whether the logged probabilities are believable, and
the smallest change this log could prove. It records nothing and uses none of the log's three attempts.
The same check is a button on the New evaluation page.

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

Models that wait appear on the Overview. An approval needs a personal access key, nobody can approve a model they
submitted, and every approval and change of the setting is in the audit trail.

## Keep your release rules in versions

Save a policy under a name. Every change becomes the next version, and each version says in words what it changed and
whether that makes approval easier:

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

## Limits

An approval means "safe enough to start a gradual rollout", not "skip the A/B test". Harm to a tiny
group the old system never explored can go unnoticed, and effects that build up over time are not
measured. [docs/DESIGN.md](docs/DESIGN.md) covers the methods and every known limit.

The test suite runs on Linux and Windows with Python 3.11 and 3.13, and the Docker image is built and
started on every change. The load figures come from one Windows laptop. No company uses it yet.

## Development

```
pip install -e ".[dev]"
pytest -n auto && ruff check . && mypy
```

| File | Role |
|---|---|
| `config.py` | the release policy and its validation |
| `data.py` | streaming readers and the file contract |
| `engine.py`, `segments.py`, `sensitivity.py`, `drift.py` | the estimates behind a verdict |
| `slates.py`, `continuous.py`, `weighted.py` | ranked lists and numbers |
| `gate.py` | evidence checks and the verdict |
| `preflight.py`, `replay.py` | checking a log first; recomputing a verdict |
| `compare.py`, `improve.py` | several candidates; learning a better one |
| `rollout.py` | live decisions that stay valid however often you look |
| `router.py`, `proxy.py`, `upstream.py` | sending each user to the current or the new model |
| `following.py` | whether the routers followed a stop |
| `flags.py`, `models.py` | answers for flag tools; the page of one model |
| `store.py`, `audit.py`, `auth.py` | history, budget, audit trail, keys |
| `database.py`, `postgres.py` | the two places data can live, behind one interface |
| `moving.py` | copies everything to another database, and checks the copy |
| `rechecks.py` | the same model judged again on newer logs, within one error budget |
| `aging.py` | whether a finished model still beats the old one |
| `alerts.py` | messages to a webhook, sent at least once |
| `service.py`, `cli.py`, `api.py`, `static/`, `sdk.py` | ways to use it |

## Licence

[MIT](LICENSE)
