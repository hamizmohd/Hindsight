# Integrating Hindsight

About an afternoon of work for a backend developer: change how your service picks an action, write
down what it did, and later what happened. Everything here is in `hindsight.sdk`.

To see the whole journey run first (offline, under a minute):

```
python examples/offers.py --out my-run
```

The two things that matter most:

1. **Your live system must sometimes explore.** If it always picks the "best" action for a given
   situation, nothing shows what the other actions would have done, and no statistics can fix that.
2. **The logged probability must be the one actually used.** Not the model's score, not a number
   recomputed later.

## 1. Choose the action

```python
from hindsight.sdk import Explorer

explorer = Explorer(
    ["no_offer", "free_shipping", "discount"],
    epsilon=0.1,  # 10% of choices are random
    floor=0.02,  # no action ever drops below 2%
)

choice = explorer.choose(model_scores(user), allowed=in_stock_offers)
show(choice.action)
```

`choice.propensity` is the exact probability of that draw. Ties in the top score share the greedy
probability equally. `strategy="softmax", temperature=...` explores more among close scores.

- **Business rules go in `allowed`.** If code changes the action after `choose` (out of stock,
  frequency cap, manual override), the log is false. If something can only be decided afterwards,
  do not log that decision at all, and make sure the rule does not depend on the chosen action.
  If you use `allowed`, add `restricted_actions = true` under `[evidence]` in the release policy.
- Create one explorer per worker process, after forking. A shared `seed` makes workers repeat each
  other; leave it unset in production.
- Exploration costs a little. A larger floor means you can judge more different new models.

## 2. Log the decision, then the outcome

```python
from hindsight.sdk import DecisionLogger

logger = DecisionLogger("/var/lib/myapp/decisions")  # one per process; safe for threads

decision_id = logger.log_decision(
    choice.action,
    choice.propensity,
    {"recency": 0.4, "basket": 0.9, "device": "mobile"},  # known BEFORE choosing
    unit=user.id,
)
...
logger.log_outcome(decision_id, {"converted": 1})  # minutes or days later, any process
```

Log at the moment the action is really shown, with the same feature names every time. Numbers are
features; text such as `device` can be used to check groups (`[segments]` in the policy). `unit` is
whoever makes repeated decisions, normally the user; give it for all decisions or none.

A logger writes its own files and never edits them. A killed process loses at most the line it was
writing; export reports that line instead of failing. On servers without a lasting disk, ship the
folder somewhere that lasts. Put no secrets or unneeded personal data in features: use an opaque id
for `unit`. Delete old `.jsonl` files according to your own retention rules.

## 3. Export

```python
report = logger.export(
    "log.parquet",  # or .csv
    metrics=["converted", "complained"],
    window=7 * 86400,  # seconds an outcome has to arrive
    missing={"converted": 0, "complained": 0},
    duplicates="error",
)
print(report)
```

You must say what you mean; there is no safe guess.

| Situation | Rule |
|---|---|
| Decision younger than `window` | Left out, even if it has an outcome already |
| Outcome arrives after `window` | Ignored and counted in `report.late` |
| No outcome, and silence means "did not happen" (clicks, purchases) | `missing={"converted": 0}` |
| No outcome, and silence means "we do not know" | `missing="drop"`, and find out why |
| No outcome should ever be missing | `missing="error"` |
| Same value reported twice (retries) | Counted once, except with `duplicates="sum"` |
| Different values | `"error"`, `"first"`, `"last"`, `"max"` or `"sum"` (several purchases) |

Export with `missing="drop"` refuses unequal missing fractions across actions, both
overall and for each metric. This strict completeness check can reject random
imbalances. Equal fractions still produce a warning because they cannot rule out
outcome-dependent loss. Prefer `missing="error"` and recover missing records.
Use `window=None` only when every outcome is already final. Keep a separate
assignment ledger. Rows deleted before ingestion cannot be reconstructed.

Check `report.orphaned` (outcomes for ids never logged, usually a bug) and
`report.incomplete_lines`. CSV cannot hold text such as `NA` or an empty string; export says so, and
Parquet works. Export reads everything into memory: for tens of millions of rows, export a month at
a time from separate folders.

### If you already have logs

You do not need the logger above. In the dashboard, choose your files under **New evaluation**: it shows what every
column holds and prepares a clean file, and puts the new model's file in the order of the log. Save a copy of
what it made, because repeating the evaluation needs the same file.

On the command line, `hindsight import` turns existing logs into one clean file:

```
hindsight import logs/ --out log.parquet --rename req=decision_id --yes-no bought --one-hot device
```

It reads CSV with any usual separator, JSON lines, Parquet, SQLite, `.gz`, `.bz2` and `.zst` files, and whole
folders. Nested fields get names with a dot, such as `user.age`.

| Option | Use |
|---|---|
| `--rename old=new` | Give a column the name the policy uses |
| `--yes-no column` | Turn yes/no or true/false into 1/0 |
| `--one-hot column` | Turn text into one 0/1 column per value, for use as features (at most 50 values) |
| `--probabilities name` | Turn `{"name": {"a": 0.4, "b": 0.6}}` into `p_a` and `p_b` |
| `--sort column` | Put rows in the order of a time, which the freshness checks need. Use numbers, or times like `2026-12-31 14:05` in one time zone: `12/31/2026` is sorted as text, so wrongly |
| `--skip-bad` | Count unreadable lines. Without it, the first one stops the import and is named |

**Vowpal Wabbit and Azure Personalizer.** Their `dsjson` logs are recognised without options. The action,
its probability, the reward and the shared features are filled in. Features of the single actions are not
carried over. The log must be one where the learned policy was really shown.

If the candidate file has another order than the log, put it right. A missing decision is an error, never
a guess:

```
hindsight align --logs log.parquet --candidate scores.parquet --out candidate.parquet
```

### Check it first

Before you build a model, ask whether this log could judge one. It uses none of the log's attempts:

```
hindsight check --logs log.parquet --policy policy.toml
```

## 4. Ask the new model about the same decisions

**This log must hold only decisions that the new model did not learn from.** Otherwise the model looks good by luck, a
harmful one can be approved, and no check can see it. Train on older decisions and judge on newer ones. The same holds
for settings that you chose by looking at this log.

```python
from hindsight.sdk import write_candidate

write_candidate(
    "log.parquet",
    "candidate.parquet",
    explorer.actions,
    lambda f: explorer.probabilities(new_model_scores(f)),
    features=["recency", "basket"],
)
```

The function must return **how the new model would really behave**: a probability for each action.
For a model that always picks its favourite, return `{favourite: 1.0}`; if it will be deployed with
exploration, include the exploration, as above. Apply the same eligibility rules as production
(log whatever they need as a feature), and give the new model only what was known at decision time.

## 5. Get the verdict

Write a policy (see the README, or run `hindsight demo better` for a commented one), with
`cluster = "user_id"` under `[columns]` if you logged `unit`. Then:

```
hindsight evaluate --logs log.parquet --candidate candidate.parquet --policy policy.toml \
  --report report.html
```

Exit codes: 0 approve, 1 block, 2 not enough evidence, 3 error. Decide your limits **before**
looking. A log allows three candidates by default, so do not spend them on experiments.

### In GitHub Actions

```yaml
- uses: actions/cache/restore@v6    # brings back the candidate budget and the fixed rules
  with:
    path: hindsight.db
    key: hindsight-${{ github.run_id }}-${{ github.run_attempt }}
    restore-keys: hindsight-
- uses: hamizmohd/Hindsight@v2.10.2   # or a path to a checkout of this repository
  with:
    logs: log.parquet
    candidate: candidate.parquet
    policy: policy.toml
    report: report.html
- uses: actions/cache/save@v6
  if: always()                      # a blocked model must be remembered too
  with:
    path: hindsight.db
    key: hindsight-${{ github.run_id }}-${{ github.run_attempt }}
```

To sign verdicts here, keep the secret key as a repository secret, write it to a file only the runner can read
(`umask 077`), and set `HINDSIGHT_SIGNING_KEY` to its path in the step's `env`. Use `report: report.json` for a
record that others can check with `hindsight verify`.

Keep the last step. The usual `actions/cache` saves only when the job succeeds, so every blocked
model would be forgotten and people could retry until one passes.

The step passes only on approve, and sets the `verdict` output. A cache can be evicted and two
runs at once can each start from the same copy; for a gate people cannot reset, run a Hindsight
server or use a self-hosted runner with a permanent database.

## 6. Roll out gradually

An approval means "safe enough to start small". Start a rollout from the approved evaluation (web interface or
`hindsight rollout start <id>`). If any limit is not 0, or the log has no column for users, add `--decisions-per-unit`:
how many decisions one user will meet inside the reporter's `window`. Limits are per decision and live results are per
user, so this number converts them. Measure it over the live window. For example, ten decisions
per month cannot stand in for one per day. The plan accepts 1 to four times the logged mean.
Hindsight also checks live counts in each arm and stage, and checks per-decision effects
with customer-level uncertainty when customers repeat. A mismatch or incomplete outcomes
can pause the rollout at zero candidate share. Abort and restart after correcting the cause. Then let the router send each user to a model. It reads the
share from Hindsight every 10 seconds, so a rollback reaches your traffic by itself. A user keeps their model, and a
larger share only moves users from the current model (`control`) to the new one (`candidate`).

**In a Python service:**

```python
from hindsight.router import Router

router = Router(
    "https://hindsight.example.com",
    rollout_id,
    key=os.environ["HINDSIGHT_KEY"],  # hindsight keys create --name shop --role router
)  # once, when the service starts

route = router.route(user.id)  # never waits for the network and never raises
model = new_model if route.arm == "candidate" else current_model
if route.counts:  # not for visitors without an id, or while Hindsight is silent
    reporter.expose(user.id, route.arm)
```

**In JavaScript or TypeScript**, use the [kit for Node.js](../kits/javascript). It has the same router, reporter,
explorer and logger, and gives every user the same model as the Python one.

**In Java** 17 or newer, use the [kit for Java](../kits/java). It does the same, has no dependencies, and many threads
can share it. **In Go** 1.22 or newer, the same is true of the [kit for Go](../kits/go).

**With a feature-flag tool** that speaks OpenFeature: Hindsight answers the OpenFeature Remote Evaluation Protocol
(OFREP), for which there are ready providers in many languages. Give the provider the address of your Hindsight
server and a `viewer` key. The flag's key is the rollout's id, the targeting key is the user's id, and the flag is
true for users who should meet the new model:

```
POST /ofrep/v1/evaluate/flags/<rollout id>   {"context": {"targetingKey": "user-123"}}
{"key": "...", "value": true, "variant": "candidate", "reason": "SPLIT", "metadata": {"counts": true, ...}}
```

- Always use `false` as the default value, so that everyone gets the current model when Hindsight cannot answer.
- Report only users whose answer says `counts: true`.
- Each question goes over the network, unless your provider keeps answers. If it does, a stop arrives that much later.
- Hindsight cannot confirm a stop here, because it does not learn what your service did with the answer.

**In any other language**, run both models and put this in front of them. The key is read from
`HINDSIGHT_KEY`:

```
hindsight route <rollout id> --server https://hindsight.example.com --control http://10.0.0.5:9000 --candidate http://10.0.0.6:9000 --user-header X-User-Id
```

It passes requests and answers on unchanged, also streamed ones, and adds the header `X-Hindsight-Arm` for the
model. Report exactly the requests that have this header. `--user-cookie` reads the id from a cookie instead.

| What happens | What the router does |
|---|---|
| Rollout rolled back or aborted | Everyone gets the current model, for good. After a rollback, the same model needs an approval on a newer log before another rollout |
| Rollout completed | Everyone gets the new model, also without Hindsight |
| No usable answer from Hindsight for 60 seconds (`--max-age`) | Everyone gets the current model until it answers again |
| Started while Hindsight is down | The same |
| Request without a user id, or with two | The current model; not part of the comparison |
| New model cannot be reached (`hindsight route`, nginx) | The current model answers. The request still counts for the new one, and Hindsight learns how often this happens |
| New model fails after it was reached | The visitor sees the error. Sending the request again could act twice |

**Did the traffic really move?** The router also tells Hindsight how many requests it sent to each model, so the
rollout page can say it. It needs a key with the role `router`, which can read, send these counts and nothing
else. No user ids are sent. With a `viewer` key the router works the same, but Hindsight cannot check it. Call
`router.close()` when your service ends, so that nobody waits for it; `hindsight route` does so by itself.

| After a stop, the page says | Meaning |
|---|---|
| Confirmed by 2 routers | Every router that reports took the stop, and sent the new model nothing since |
| Not confirmed yet | A router has not answered since the stop. Usually a few seconds |
| Silent | It did not report for longer than its `max_age`. It may have crashed, or lost its connection. Look yourself |
| Ignores the stop | It was told at least three times and still does not follow. Take the new model out of service |

The last two also send an alert if you set one up, once per rollout. Hindsight sees only routers that report to it. If
traffic can reach the new model in another way, no message here covers it. With a router of your own, confirm a
stop by hand on the rollout page.

**When the new model cannot be reached**, the current one answers, and these good answers count for the new model. They
have to: leaving them out would remove exactly the requests with which it had trouble. But a model that is down would
then look as good as the current one. So Hindsight also counts these requests. If they are more than 5% of the
requests meant for the new model, in this step or lately, the rollout can neither advance nor complete, the page says
why, and an alert goes out. Harm still rolls back at once.

- **The next step, or the end, waits a moment for the routers.** Results can arrive before a router knows and reports
  what became of its requests. So once the results are good enough, every router has to report again, and account for
  all requests that it had sent by then. Then the rollout goes on by itself. This usually takes up to 10 seconds, with
  nginx up to 20. In a script, ask again (`hindsight rollout status`) instead of expecting the answer with the results.
  Nobody waits for routers that cannot tell, that have fallen silent, or that do not exist, and harm never waits.
- Another limit goes into the plan when you start through the API: `"max_fallback_share": 0.02`. The highest is 0.5.
  The page shows it as "Requests that may fail to reach the new model". [Why 5%](DESIGN.md#during-the-rollout).
- To go on, bring the new model back. The share falls as good requests arrive. If it was down for long, start a new
  rollout instead, because the results so far are partly those of the current model.
- **Only `hindsight route` and nginx with our settings measure this.** A router inside your own service (Python, or a
  kit) chooses the model but does not see whether it answered, and neither does OFREP. The page then says "Not
  measured", never zero, and nothing is held back. With routers of both kinds, the page says how many of the requests
  were measured. If your service falls back to the current model by itself, watch that yourself.
- **Update the server first, then the routers.** A router before 2.9 does not send the number, so it is not measured
  either. A newer router with an older server works, but leaves the number out.

Your own service must set the user header. If visitors can set it themselves, they can choose their model.
`hindsight route` listens on this machine only, unless you give `--host`; it speaks plain HTTP and has no
WebSockets, so keep your usual web server in front of it. Do not cache answers there without looking at the
user. One process passes on some hundred requests a second. For more, run several: they all send a user to the
same model. `/_hindsight/healthz` answers as long as it runs.

**With nginx in front already**, let nginx carry the traffic, and Hindsight only say which model. Start this on the
same machine, with the key in `HINDSIGHT_KEY`:

```
hindsight route <rollout id> --server https://hindsight.example.com --decide-only --user-header X-User-Id
```

Then copy [these settings](../kits/nginx/hindsight.conf) to where your nginx reads them, and change the addresses.

- WebSockets work, and so does everything else that your nginx does.
- Without an answer within a second, everyone gets the current model. When the new model cannot be reached, the
  current one answers, and nginx tells Hindsight. For that the settings contain a second server, which listens on
  `127.0.0.1:8323`, for this machine only. Choose another port if yours is taken, in both places. nginx says nothing
  when a request did arrive, so one counts as reached after 10 seconds without news. Keep `proxy_connect_timeout`
  well below that.
- **If you copied these settings before 2.9, copy them again.** The old ones go on working, but do not say when the new
  model cannot be reached, so the page shows "Not measured".
- Report exactly the requests that reach a model with the header `X-Hindsight-Arm`, as above.
- For small requests it is not faster than `hindsight route` alone, because nginx asks about each one. For more, run
  several and list them all under `upstream hindsight_decides`.
- nginx allows one `auth_request` per location. If you use it for sign-in already, these settings do not fit there.

Other proxies that can ask a server about each request may use the same answer, but we have tested only nginx. Any
path gets the status 200 and the headers `X-Hindsight-Arm` (`candidate` or `control`) and `X-Hindsight-Counts` (`yes`
or `no`). Make sure that visitors get the current model when there is no answer. Hindsight then does not know how often
the new model could not be reached.

Report what happened with **one** reporter per rollout, for example in a single job that reads your
event stream:

```python
from hindsight.sdk import RolloutReporter

reporter = RolloutReporter(
    "https://hindsight.example.com",
    rollout_id,
    ["converted", "complained"],
    window=86400,  # each user's totals are sent once, after this long
    key=os.environ["HINDSIGHT_KEY"],  # hindsight keys create --name rollout --role submitter
)
reporter.flush()  # once at start

reporter.expose(user.id, arm)  # once per counted decision, before invoking the model
reporter.add(user.id, {"converted": 1, "complained": 0})  # once when final
reporter.flush()  # every few minutes; safe to repeat after errors
```

- When `decision_counts` is true, send every metric together exactly once per
  exposure, including explicit zeros for known non-events. Persist assignments
  before executing the model. Reconcile them with final outcomes by decision ID
  upstream. A lost result and a duplicate can cancel in counts. A crash must
  be recorded by an independent observer, never inferred to be a success.
- `flush` raises `ReportError` when the server is unreachable. Call it again: the
  same numbers go with the same key, so nothing is lost and nothing counts twice. Only when the
  rollout has ended or moved to its next step are those numbers dropped, which the result reports.
- If the server refuses the numbers themselves, such as impossible totals, `flush` raises `ReportError` too, and drops
  them so that later users are still reported. Do not ignore that error: those users are missing from the results.
- When the stage changes, users still inside their window are discarded, because they were split at
  the old share. Advance when most of the stage's data has been sent.
- The reporter keeps its state in memory. After a restart, users not yet sent are lost, and users
  already sent would be counted again if you replayed their events. Do not replay.

**With numbers from your own analytics**, send them to `POST /api/rollouts/<id>/observations`, or with
`hindsight rollout observe <id> --file numbers.json`. Our reporters avoid these mistakes; here you have to:

```json
{"key": "2026-12-28-14h", "stage": 0,
 "candidate": {"count": 210, "total": [44, 3], "total_squares": [44, 3],
   "assigned": 210, "decisions": 210, "reported": 210,
   "decision_squares": 210, "decision_products": [44, 3]},
 "control": {"count": 1890, "total": [380, 41], "total_squares": [380, 41],
   "assigned": 1890, "decisions": 1890, "reported": 1890,
   "decision_squares": 1890, "decision_products": [380, 41]}}
```

- Count independently assigned users in `assigned` and represented users in
  `count`. For each user let D be exposures and Y the user's metric total.
  `decisions` sums D, `decision_squares` sums D squared and `decision_products`
  sums D times Y for each metric. `reported` counts complete outcomes.
  This example has one decision per person. Reports without these fields can
  trigger a rollback but cannot authorize more traffic. Upgrade reporters
  before starting a rollout and re-evaluate older approvals.
- **`total` has no names.** Its numbers follow the order of `metrics` in `hindsight rollout status <id> --json`. If
  complaints stand where conversions belong, a harmful model can complete its rollout, and Hindsight cannot see it.
  Compare the rates on the rollout page with your own after the first report.
- `count` is the number of users, not of events. Count users who did nothing, too.
- `total_squares` adds up the square of each user's total. If nobody can have more than 1, it equals `total`.
- Send only users who are new since the last report, each once. Sending again after an error needs the same `key`.

### Afterwards: notice when the model ages

Models age: customers, prices and seasons change. Once everyone has the new model, nobody can tell that from a quiet
month. So keep a few users on the old one, for example 5%:

```
hindsight rollout start <evaluation id> --holdback 0.05
```

After the rollout your router gets a share of 95% instead of 100%, and your reporter goes on. Nothing else changes in
your code. Hindsight cuts the traffic into periods and says after each report whether the model is still better, has
aged, or cannot be told. Higher user totals can conceal fewer successes per decision.
Hindsight compares both measures for repeated use. The dashboard shows per-decision
results in each monitored period. `hindsight rollout status` exits with 1 for an aged model
or a monitoring mismatch. Review the alert and the counts behind it.
It never stops a finished model by itself. You choose: `rollout abort` returns to the old model, `rollout end-watch`
gives the new one to everyone.

- **The old model must stay ready** for as long as you hold users back. While Hindsight is silent, routers keep the
  last share, because the old model may no longer be able to serve everyone.
- **Update routers and reporters to 2.2 first.** Older ones do not understand a holdback and send everyone to the old
  model once the rollout is finished.
- **Without a reporter kit**, send `stage` as the number in `report_stage`, only for users who were routed since the
  end, and each user once in a `period`. Both numbers are in `GET /api/rollouts/<id>`.
- **A small holdback sees large declines only.** With 2,000 held-back users in a period and a conversion of 20%, a
  model that fell from 3 points better to 5 points worse was found within a period, one that fell to 3 points worse in
  three out of four cases within the second year, and one that fell to 1 point worse almost never. Hold back more
  users, or raise `min_units_per_stage`, if that matters to you.

## 7. Check the model again on newer logs

A verdict describes the log it was made from. While a model waits for its rollout, or when the first log could not
settle the question, let Hindsight judge it again on every new log, by the same rules:

```
hindsight recheck start <evaluation id> --every 7
```

Then send each new log together with the same model's probabilities for it, from the job that exports it:

```
curl -f -H "Authorization: Bearer $HINDSIGHT_KEY" \
  -F logs=@logs.parquet -F candidate=@candidate.parquet -F batch=2027-week-01 \
  https://hindsight.example/api/rechecks/<re-check id>/logs
```

Without a server, `hindsight recheck judge <re-check id> --logs ... --candidate ...` does the same and ends with the
exit codes of `evaluate`.

**Or let the server fetch them.** Start it with `HINDSIGHT_INBOX` set to a folder, and give the re-check a name inside
it with `--folder offers`. Each log is then a folder of its own:

```
<HINDSIGHT_INBOX>/offers/2027-week-01/logs.parquet
<HINDSIGHT_INBOX>/offers/2027-week-01/candidate.parquet
```

- Files are judged once they have not changed for about 20 seconds. If yours take longer to write, write to a folder
  whose name ends in `.tmp` and rename it when it is complete.
- Hindsight only reads them. It never moves, changes or deletes your files.
- A log that cannot be used is shown with the reason, and read again once its files change.

What follows from a re-check:

- **If one blocks the model, it cannot start a rollout until a newer one approves it.** A re-check that cannot tell does
  not lift the block, and neither does judging an old log again. Rollouts that already run are not touched, because live
  results tell more than a log.
- An alert goes out for every result, for a log that cannot be used, and when no new log came in time plus one day.
- Judging often does not lead to a wrong answer by luck: each re-check may spend a smaller part of the allowed error.
  Later ones therefore need somewhat clearer evidence. A log counts once, also under another name.

Two limits. Hindsight cannot see whether the probabilities really come from the same model, so export them with the
same model version. And the comparison is always with the system that made the log. Once the new model serves everyone,
its own log cannot tell whether it ages: use a holdback for that.

## Company sign-in

[TEAM.md](TEAM.md#company-sign-in) shows the smallest setup. All settings of the server:

| Setting | Meaning |
|---|---|
| `HINDSIGHT_URL` | The address people use, with `https://` and without a path. Plain `http://` works only on `localhost` |
| `HINDSIGHT_OIDC_ISSUER` | The login service, exactly as it names itself |
| `HINDSIGHT_OIDC_CLIENT_ID`, `HINDSIGHT_OIDC_CLIENT_SECRET` | What the login service gave you for Hindsight |
| `HINDSIGHT_OIDC_ROLES` | Rules such as `group=role`, `ana@example.com=role`, `*@example.com=role` or `*=role` (everyone who can sign in there), separated by `;`. Roles are `viewer`, `submitter` and `admin` |
| `HINDSIGHT_OIDC_GROUPS` | Where the groups are, `groups` by default. A dot looks inside, as in `realm_access.roles` |
| `HINDSIGHT_OIDC_SCOPES` | What to ask for, `openid profile email` by default. Some services tell the groups only if you add `groups` |
| `HINDSIGHT_OIDC_LABEL` | The words on the button, after "Sign in with your". The default is `company account` |
| `HINDSIGHT_OIDC_HOURS` | How long a session lasts, 8 by default and at most 168 |

Give every server the same settings. With company sign-in on, people on the server's own computer have to sign in too.
The command line works on the database directly, so it still needs no sign-in: `hindsight people list`, `block` and
`allow`.

If it does not work, the page says what happened and the server's log says why:

| What you see | What to do |
|---|---|
| "Your account may not use Hindsight" | No rule matches. Groups are compared exactly, and some services send ids instead of names. An address counts only if the service says it was checked |
| "Sign-in is not set up right" | The log names the setting. Often the issuer differs by a slash at the end |
| "The login service refused this sign-in" | Check the client id and secret |
| An error on the login service's own page | Register the return address exactly: `HINDSIGHT_URL` followed by `/auth/callback` |
| "too old, or was started in another window" | Start again, and finish within 10 minutes in the same window |

## Common mistakes

| Mistake | What goes wrong |
|---|---|
| Logging the model score as the propensity | Meaningless estimates; usually refused |
| No exploration (propensity always 1) | Refused: the other actions were never tried |
| Overriding the action after drawing it | Silently biased results |
| Recomputing propensities later from a newer model | Silently biased results |
| Features that include the future ("did buy") | The new model looks brilliant and is not |
| Logging outcomes only for successes and using `missing="drop"` | Success rate of 100% |
| Filtering out bots or errors after the fact, based on what they did | Biased; filter before deciding |
| Leaving out users who did nothing during a rollout | Averages inflated in one or both arms |
| Changing the salt during a rollout | Users switch arms |
| A proxy in front of a server that has neither `HINDSIGHT_TOKEN` nor company sign-in | Visitors can look like local admins |
| A proxy that changes the `Host` header | Every change is refused as "cross-origin". In nginx, set `proxy_set_header Host $host;` and add the public name to `HINDSIGHT_ALLOWED_HOSTS` |
| A fresh audit database in every CI run | The retry limit does nothing |

Hindsight checks for some wrong propensities (actions taken more or less often than logged), but it
cannot catch every one. Test your own logging: after a day, the share of decisions with each action
should be close to the average logged probability of that action.
