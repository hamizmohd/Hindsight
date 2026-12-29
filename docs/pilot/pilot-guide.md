# A four-week trial for one team

You already test new models with A/B tests. In this trial Hindsight judges the same models from your old log, and you
compare its verdicts with your real results. **It only watches.** It decides nothing, and nothing in your live system
changes. No company has used Hindsight yet, so you would be the first. That is why the trial looks like this.

| Week | What you do | Our guess of your time |
|---|---|---|
| 1 | Install it, try the demo, check your log | One day |
| 2 and 3 | Judge the models that you are testing anyway | One or two hours for each model |
| 4 | Compare with the A/B results | Half a day |

Nobody has done this trial yet, so the times are guesses.

## Is your team a fit?

All of these must be true. If one is not, please do not start. The result would mean nothing.

- **Your system chooses from a short list of actions,** such as offers or models. Prices and ranked lists need
  [an extra assumption](../DESIGN.md#ranked-lists-and-numbers), so leave them out of a first trial.
- **Your main metric is a yes/no result,** such as a purchase or a complaint. For costs or revenue, also as a second
  metric, Hindsight can be [wrong far more often than 5%](../DESIGN.md#known-limits), if the amounts are larger or vary
  more under an action that your log rarely shows.
- **It sometimes tries other actions by chance.** If it always takes the best one, no method can help.
- **It logged the propensity at the moment of the decision:** the probability with which it picked the action it took.
  Not the score of the model, and not a number computed later. If you do not log it yet,
  [add that first](../INTEGRATION.md) and come back when the log is long enough.
- **At least one A/B test ends before week 4.** It compares a new model with the system that wrote the log, and users
  were assigned at random.
- **You can ask the new model** what it would have done for each old decision.

## The data you need

| File | Contents |
|---|---|
| Log | One row per decision: id, user, action, propensity, what was known before the choice, and the result |
| New model | One row per decision, in the same order: the new model's probability for every action |
| Policy | What the model must prove. Use the same goals and limits as in your A/B test |

**Limits are shares, not percentages.** If your A/B test allows a loss of 1 percentage point, write `-0.01`, not `-1`.
Write `direction = "decrease"` for everything that should go down, such as complaints. Hindsight refuses a yes/no limit
that no model could miss, but not one that is only too generous.

[The guide](../GUIDE.md#use-your-own-data) shows all three. Never include decisions made by the new model.
**The log must hold only decisions that the new model did not learn from.** Otherwise even a harmful model can look good,
and Hindsight cannot see it. The old-system group of the A/B test is usually safe. Decisions from before the test are
safe only if they are newer than the model's training data. Use an opaque user id, and leave out names and addresses.

**Your data stays on your computer.** Installing downloads Hindsight and the packages it needs. After that, the commands
on this page need no network. Nothing is sent to us or to anyone else. Your history is in `hindsight.db`, in the folder
where you work.

## Week 1: check the log

**Install.** Use version 2.10.1. Versions before 2.10.0 [approve too often](../DESIGN.md#uncertainty) in hard cases,
also with yes/no results. 2.10.0 repairs those that we know, except for some with costs or revenue, and one with yes/no
results that is blocked in 6.8% of the logs instead of 5%. You need Python 3.11 or newer. In a new, empty folder:

```
python -m venv hindsight-env
hindsight-env\Scripts\python -m pip install https://github.com/hamizmohd/Hindsight/archive/refs/tags/v2.10.1.zip
hindsight-env\Scripts\hindsight --version
```

On Linux or macOS, write `hindsight-env/bin/` instead of `hindsight-env\Scripts\`. Below, `hindsight` always means the
program in that folder. Keep this installation for all four weeks, because versions can calculate differently.

**Try it on made-up data:**

```
hindsight demo better --out demo
hindsight check --logs demo/logs.csv --policy demo/policy.toml
hindsight evaluate --logs demo/logs.csv --candidate demo/candidate.csv --policy demo/policy.toml
```

`check` says READY, and `evaluate` says APPROVE. Now see what a log with wrong probabilities looks like:

```
hindsight demo broken-logging --out demo-broken
hindsight check --logs demo-broken/logs.csv --policy demo-broken/policy.toml
hindsight evaluate --logs demo-broken/logs.csv --candidate demo-broken/candidate.csv --policy demo-broken/policy.toml
```

`check` still says READY. Only `evaluate` refuses, with INSUFFICIENT EVIDENCE. So READY is not proof that your
probabilities are right. Ask the person who wrote the logging code, too.

**Prepare and check your own log.** `import` reads most formats, and `--sort` puts the rows in the order of time. The
times must be numbers, or look like `2026-12-31 14:05`, all in one time zone. `align` puts the new model's file in the
order of the log:

```
hindsight import my-logs.csv --out log.parquet --sort time
hindsight check --logs log.parquet --policy policy.toml
hindsight align --logs log.parquet --candidate my-model.csv --out model-a.parquet
```

Read what `check` says under "What the policy asks". It names for each metric which direction is better and how far it may
move. A wrong limit is easy to see there, and the first evaluation fixes the limits for this log.

`check` also prints the smallest change that your log could prove. This forecast is for a model that picks at random. One
that moves many decisions to an action your log rarely shows [can need more data](../DESIGN.md#known-limits).

**Rehearse** with a model whose A/B test is already over. You know that result, so it does not count. It shows whether
your files are right.

**Go on to week 2 only if** `check` says READY, the rehearsal was not refused because of the probabilities, and you filled
in the first part of [the results page](results-template.md). If not, stop here. That is a useful result too: please
[tell us where you got stuck](https://github.com/hamizmohd/Hindsight/issues/new/choose).

## Weeks 2 and 3: judge the models you are testing

Use a log that was not used for the rehearsal. For each model, before anyone who runs Hindsight has seen its A/B result:

1. Write the limits into the policy, and do not change them any more. If they change, Hindsight refuses that log.
2. Get the verdict, once as a file for people and once as a record. The same model counts only once:

```
hindsight evaluate --logs log.parquet --candidate model-a.parquet --policy policy.toml --report model-a.html
hindsight evaluate --logs log.parquet --candidate model-a.parquet --policy policy.toml --report model-a.json
```

3. Write the verdict and the predicted effect into the results page, with the date.

One log judges three models by default. For more, take another log. Do not start with a new database to get around this.

**Do not act on the verdict.** Your A/B tests run as if Hindsight did not exist. A Block is no reason to stop a test, and
an Approve is no reason to end one early. If a verdict points to a possible harm, look at your own live numbers and decide
by those.

## Week 4: compare

1. Take the effect from your A/B test for each metric: average result **per decision**, new model minus old system. Turn
   the sign round if lower is better, because Hindsight always prints better as positive.
2. Take its 95% interval, with users as the independent units. If your tool counts per user, convert or recompute.
3. Fill in the [results page](results-template.md) and follow its rules word by word.
4. Check that nothing in the record was changed, and that a verdict can be repeated:

```
hindsight audit verify
hindsight replay model-a.json --logs log.parquet --candidate model-a.parquet
```

Some honest reasons for a difference: the season changed between the log and the test, users got tired of an offer, or
the live model differed from the one you asked. Write them down. They explain a "No" but never turn it into a "Yes".

## What counts as a failure of Hindsight

- **It approved a model that missed a limit in the A/B test.** One such case can be bad luck, but we want to know about
  every one. Two in one trial count as a failure.
- **The predicted effect did not fit the real one** for more than one model.
- **It approved a model on a log whose probabilities later turned out to be wrong.**
- **It refused every model** although `check` said READY. A gate that never answers is of no use to you.
- **It got in your way:** it did not run, you could not understand a report, or week 1 took more than a week.

A trial without a failure is encouraging, but [it proves little](results-template.md#what-these-numbers-cannot-show).

## Stop and remove everything

You can stop on any day, without a reason. No live system depends on Hindsight.

1. If you opened the dashboard with `hindsight serve`, stop it with Ctrl+C.
2. Save `hindsight.db` and your reports if you want to keep the record.
3. Delete the folder. It holds the program, the database, your copies of the log and the reports.

pip may keep downloaded packages in its own cache, but none of your data. If you added logging code for this trial, take
it out, or keep it: the propensities are useful without Hindsight too.

## What we would like to hear

The filled results page, or only its [seven numbers](results-template.md#the-count). You decide what leaves your
company. Please never send logs, customer data or report files with private names.
[Issues](https://github.com/hamizmohd/Hindsight/issues/new/choose) are public. We name your company only if you ask for
it.
