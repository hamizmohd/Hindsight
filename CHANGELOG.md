# Changelog

## Unreleased

- Check action support in individual groups for policies with three or
  more actions. Screen 4 requires re-evaluation of older approvals before
  starting a rollout.
- Check recent per-decision harm during rollout and in post-rollout
  holdback periods. CLI status returns 1 for monitoring mismatches too.
- Reject impossible sums of squared decision counts using integer bounds
  and bounded exact checks before accepting an observation.

- Check binary outcomes for missed adverse results under sparse action
  support and repeated customer assignments. Re-evaluate older approvals
  before starting a new rollout.
- Require assignment and decision counts to increase live traffic.
  Reconcile outcomes, compare live and planned exposure, and check
  per-decision harm with customer-level uncertainty alongside user totals.
  Upgrade all reporters before starting a rollout. Incomplete reporting
  pauses candidate traffic. See the [integration guide](docs/INTEGRATION.md).
- Refuse differential missingness when dropping incomplete SDK records.

- Reject blank customer columns and ambiguous segment labels. Check stored
  approvals for blank customer columns and ambiguous crossed groups before rollout.
- Explain failed checks in each stratum and replication half. Check quota
  coverage before evaluation and withhold pooled forecasts and rankings.
  Remove approval metadata from inconclusive rechecks.
- Default OpenBLAS and OpenMP to one thread at command startup, including
  the server. Explicit thread counts and direct library imports are unaffected.

- Require full-log raw IPS support for replicated customer approvals.
  Earlier replicated customer approvals need re-evaluation for new rollouts.
- Add `segments.stratified` for fresh, independent samples drawn within
  predeclared groups. Every group must pass a separate evaluation.

- Withhold approval when an observed group with a declared limit has fewer
  than 30 occupied buckets or 100 effective decisions. Earlier approvals
  with unjudged groups need evidence of this coverage before a new rollout.

- Add optional `statistics.replicate` for single-action decisions. Require
  full-log approvals and blocks to repeat in two disjoint samples. An
  unconfirmed block still withholds deployment.

- Widen aggregate intervals for nonbinary amounts with a majority baseline
  and for uneven customer traffic. Previously decisive results can become
  inconclusive in either direction. Older reports remain readable. A new
  rollout requires a fresh evaluation under the current uncertainty rules.
- Withhold otherwise passing releases when too few informative amounts support
  actions gaining traffic or too few customers carry the traffic. The default
  support checks apply after testing for harm with the revised intervals.
- Add an optional independent cost bound with externally guaranteed maximum
  cost and minimum logging probability.
- Restore CSV and ranked-list evaluation on PyArrow 15 when joining input batches.
- Require positive evidence for selected group and metric combinations with
  `segments.required`. Unused policy fields preserve historical rule identities.
  Approval summaries flag inconclusive group checks.
- Reject empty or unrelated SQLite files before initializing an audit or copy source.
- Correct the simulated customer benchmark for clipped probabilities. Production
  estimates are unchanged. Add five synthetic pilots and measured calibration limits.
- Exercise rollout count boundaries on Windows with NumPy 1.26 as well as current NumPy.

## 2.10.2 (30 December 2026)

The README now links to PyPI and shows how to install the published package with
`python -m pip install hindsight-gate`. The pilot and PostgreSQL guides also use PyPI.
There are no changes to verdicts or the database.

## 2.10.1 (30 December 2026)

The database stays the same, so 2.10.0 can still open it.

- **`hindsight check` promised too much in 2.10.0.** It says which effect would pass in 80% of the logs. For a model
  that changes a tenth of the decisions, with a few huge costs, 51.9% of such logs passed, and with rare failures as few
  as 73.2%. The forecast took the largest weight of a decision for smaller than it is. It now names effects that are
  up to 11% larger, and may ask for more decisions than before. No verdict changes. If you planned the size of a log
  with 2.10.0, check it again.
- The tables in [DESIGN.md](docs/DESIGN.md) that still came from 2.8.0 and 2.9.0 are measured again. The most visible
  change: sound models are approved a little less often than the old tables said, above all with a few huge costs.

## 2.10.0 (29 December 2026)

**Before you upgrade, stop every server and back up your database.** It moves to version 14 when 2.10.0 first opens it,
and 2.9.0 cannot open it afterwards. Then do two things: say for each access key whether it belongs to a person or a
program, and look at the limits for rollouts in every project that asks for approvals.

**Judge a log again** if you approved a model with version 2.9.0 or older and one of these is true:

- the new model often chooses an action that some users almost never got before;
- your policy has limits for groups, and the report said that some groups were unproven or lack the evidence;
- a few customers make most of the decisions.

**Look again at every completed rollout** where one user meets several decisions and the metric is a yes/no result, such
as a failure.

What was wrong, and is repaired:

- **Harm in a small part of the traffic could stay hidden.** If the old system rarely took the new action just there,
  a model exactly at its limit was approved in 12.2% of the logs instead of 5% if the action was logged there at 2%. In
  the nine cases of this kind that were measured, up to 28.7% were approved before, and at most 3.1% now. One of them is
  still blocked too often, in 6.8% instead of 5%. Ordinary logs lose few approvals, except costs with a few huge
  amounts: a sound model that was approved in 50% of such logs is now approved in 36.7%. **Sound models that change just
  such a small part of the traffic lose far more**, up to 42 points. They need more data there.
- **A model could be approved although a named group looked worse than its limit.** An approval is now withheld if
  such a group is worse by more than half of its standard error. The verdict is then "not enough evidence". Every group
  that is not proven safe is now named in the summary, on the command line and in the dashboard, where only their
  number was given before. In 3,000 logs, a group that lost 7 points where 5 were allowed was approved in 78.2% before
  and in 6.3% now. Sound models with many groups and a tight limit lose up to 8.4 points of their approvals.
- **The same for groups that are too small to be judged.** The report only said that they lack the evidence, however bad
  they looked. An approval is now withheld if such a group has at least 200 decisions and looks worse than its limit by
  more than 1.64 standard errors, also if it is a single customer. A small country that lost 14 points where 5 were
  allowed was approved in 97.6% before and in 0.8% now. Both rules together cost sound models up to 10.1 points. Groups
  with fewer decisions are named, and can still hide harm.
- **A rollout could complete before anybody met the harm.** If 1 user in 1,000 fails all 20 times, a model exactly at
  its limit completed in 16.2% of the rollouts instead of 5%, and in 40.5% if it is 1 user in 3,000. Now both are
  0.0%, and at most 0.5% in the 18 cases with repeated failures that were measured. All rollouts of six kinds of sound
  models still complete as before. **A rollout takes much longer if a few users are far more active than the rest**: with
  2% who make 50 decisions, half of the sound ones needed 155,000 users, where 68,000 were enough before.
- **Very large customers made verdicts too sure.** If a few customers make most of the decisions, up to 12.2% of the
  models at the limit were approved. Now it is at most 4.3%, with one exception. Logs with users of similar size lose
  nothing. **One case is not repaired**: with three equally large customers who make half of the decisions, and like
  opposite models, 10.6% are still approved. With very large customers, sound models lose up to 27 points.
- **After an approval, the submitter could send nearly everyone to the new model at once.** Admins can now limit a
  rollout for each project: the largest first step, the fewest users per step, the largest alpha and the largest share
  of failed calls. Projects that ask for approvals have safe limits from the start (5%, 500 users, 0.05 and 5%), and
  whoever approves sees them. If you start rollouts by script with bolder plans in such a project, they are refused until
  an admin allows them. Limits that are widened after an approval need a new approval, and an approval from before this
  version covers the default ones. In such a project, a plan also cannot allow a larger loss per user, or ask for less
  gain, than the log shows by naming another `decisions_per_unit`, or switch off the alarm for a wrong split.
- **A program's key could approve a model, or hide who submitted it.** Every key is now a person's or a program's. Keys
  of programs cannot approve, and what they submit counts as "submitter unknown", so one more approval is needed.
  **Older keys count as neither until an admin says so**: they work as before, but their approvals do not count, and a
  model submitted with one needs one more approval. **New keys are for programs** unless you say `--kind person`, or
  `"kind": "person"` over the API. Change scripts that create keys for people.
- **Impossible totals were accepted**, such as 900 conversions from 300 users with one decision each, or -90. They are
  refused now, and nothing is counted from such a report. If the plan says one decision per user, up to twice as many
  results are still accepted, because some users always come back. Many failures under the new model are never refused
  for their number: they are the harm that a rollout looks for, and roll it back.
- **A report that the server refused was sent again and again, and held up all later ones.** The reporters for Python,
  JavaScript, Go and Java now drop it, raise the error once and count its users as discarded. Update them too.
- **After a block, the advice left out the most important part:** the changed model needs decisions that it did not learn
  from. It now says so everywhere.
- **`hindsight audit verify` missed some changes made directly in the database:** a key's secret, a deleted key of an
  observation, fallbacks set to 0, the name of a rollout, the time of an evaluation, the secret of a session, and an
  unfinished evaluation that was marked as failed. It finds them now, and prints the newest hash. Write that hash down
  somewhere else, to notice if the whole record is replaced.
- **Restoring an old backup brings a rolled-back rollout to life again.** [TEAM.md](docs/TEAM.md#backup-and-restore) now
  says how to back up and restore safely.
- **A locked SQLite file gave error 500 after half a minute.** Now it is error 503 after about 7 seconds, with a clear
  message and when to try again. An evaluation that finishes while the file is locked tries four times to save its
  verdict.
- **The documents claimed too much.** They said that yes/no results showed no such problem, which was wrong. They also
  now say that the fashion site's probabilities were rebuilt from its own display log, and that the harm in the online
  example was added on purpose.
- `hindsight replay` finds other numbers for older verdicts with such logs, because the calculation changed. A rollout
  that runs during the upgrade keeps its results, and its completion needs the new, stricter proof. A new step does
  not: it only asks that nothing looks harmful.
- **Hindsight now warns when costs or revenue rest on an action with few logged amounts.** Verdicts on such a metric
  can be wrong too often if amounts are larger, or vary more, under that action. The README said so, but the program
  did not. The report, the dashboard and the command line now name the metric, the action and how many amounts were
  seen, and say what to do. No verdict and no number changes. The warning appears below 500 amounts, and it is no
  all-clear above.
- `hindsight check` names such actions before there is a new model. It then ends with exit code 2, "usable, with
  limits", where it ended with 0 before. If you use this code in a script, expect the change.
- Ranked lists and numbers are not checked for this. The dashboard says so in their reports.

## 2.9.0 (28 December 2026)

**Before you upgrade, stop every server and back up your database.** It moves to version 13 when 2.9.0 first opens it,
and 2.8.0 cannot open it afterwards. Update the server first, then the routers.

**Judge your logs again** if you approved a model with rare failures, costs, revenue, ranked lists or many decisions
per user, or if you chose a winner with `hindsight compare`. Your saved verdicts stay as they are, and
`hindsight replay` finds other numbers for them, because the calculation changed.

What was wrong, and who is affected:

- **Models were approved too easily when failures are rare, costs vary a lot or users return often.** Exactly at the
  limit, up to 33% of such logs led to an approval, where 5% is promised. Every interval now allows for how small its
  error looks in a lucky log. Some sound models need more data for an approval, above all when a few costs are huge.
- **This is not solved for every log with costs or revenue.** In 8 of 98 hard cases, 11% to 20% of the verdicts are
  still wrong, because amounts are larger, or vary more, under an action that the log rarely shows. Log such an action
  more often before you judge it, or set a stricter limit. (Yes/no results have the same problem, see 2.10.0.)
- **`hindsight compare` could name a lucky model the winner.** With rare failures this happened in about 7% of logs
  between two equal models. It is now 2%.
- **Sound models were blocked because of rare successes.** With 20 groups and rare conversions, this happened in half
  of the logs.
- **`hindsight check` promised too much.** It says which effect would pass in 80% of the logs, but with 0.5% failures
  and half of the decisions changed, only 26% passed. Now about 80% do. It names larger effects than before, and asks
  for more decisions.
- **A rollout went on although the new model could not be reached.** The current model answered instead, so a dead
  model looked fine. This affects everyone who uses `hindsight route` or the nginx settings. A rollout now neither
  advances nor completes while more than 5% of the requests to the new model fail (`max_fallback_share`). An alert
  goes out. Before each step it waits until its routers know what became of their requests, and then goes on by
  itself. Other routers and proxies cannot tell; the page then says "Not measured". **With nginx, copy the settings
  again.**
- **Harm that begins late in a rollout showed slowly.** In one simulated case it is now found after 9,000 users
  instead of 40,000. Harm from the start is found slightly later.
- **A scheduled re-check could lift a block by mistake.** If a re-check blocked a model, and the next one had too
  little evidence, the older approval counted again and a new rollout could start. Judging an old log again had the
  same effect, also after the re-checks were stopped and started again. The block now stays until a newer log approves
  the model. A log is as old as its first evaluation, also if that was for another model or if the new model's
  probabilities were exported again. If you use the folder for re-checks, look at models that were blocked there and
  have a rollout.
- **A model that did harm on live traffic could go live again without new evidence.** After a rollback, judging it on
  the same log once more gave a new approval, and a new rollout could start. It now needs an approval on a log that was
  first judged after the rollback. This also holds for rollbacks from before the upgrade. A rollout that a person
  stopped can start again as before. If you start rollouts by script, expect this refusal.
- **Approvals by people who signed in with a company account were never counted.** With required approvals, only
  access keys counted, so the rollout could not start.
- **With required approvals, people could approve their own model after a re-check.** If a job with its own key sent the
  newer log, only that key counted as the submitter. Now whoever submitted the model at first cannot approve it either.
  If the sender is not known, as with logs from a folder, one more approval is needed instead.
  If you use required approvals and re-checks, look at who approved the rollouts that started from a re-check.
- **A limit that no model can miss was accepted.** Somebody who means 1 percent and writes `min_improvement = -1` allows
  the loss of everything, and a harmful model was approved without a warning. For yes/no results, such a limit is now
  refused, before the log is used up. `hindsight check` says it too, and says in words what each limit allows. An older
  approval with such a limit can no longer start a rollout, and a re-check with one can still block but not approve.
- **Nothing said that a model must be judged on decisions it did not learn from.** A model that learned from the same log
  looks good by luck, so a harmful one can be approved, and no check can see it. The program does not decide differently
  now, but `hindsight check`, the New evaluation page, every approval and the guides say it. If an approved model had
  learned from its log, judge it again on other decisions.
- **The order of live numbers was not explained.** If you send totals to a rollout without one of our reporters, they must
  follow the order of the rollout's metrics. In another order a harmful model can complete, and no check can see it. The
  guide, the API description and `hindsight rollout observe --help` now say it. The reporters go by name and were right.
- The Java, JavaScript and Go routers could report once more after they were closed. The server then took them for
  alive, and later called them silent.
- In logs of Vowpal Wabbit, a value in the context called `reward`, `action` or `propensity` replaced the real one.
- The line that installs the PostgreSQL driver named the wrong package. It is `hindsight-gate[postgres]`.

New or clearer:

- The README gives the measured error rates, and a test fails if they differ from the saved results in
  `benchmarks/results/`. The fashion site and the email experiment were measured again, and no verdict changed.
- Several claims were too strong and are corrected: the limit on candidates is a guard, not a lock.
- The GitHub Action warns when it starts with a new database, because the limit on candidates then counts from zero.
- [SCOPE.md](docs/SCOPE.md) says what is core and what is extra. There is a guide for contributors, a security policy,
  and [a guide for a four-week trial](docs/pilot/pilot-guide.md).
- **An example anyone can open**, without installing anything: the real dashboard, recorded with simulated customers.
  `python examples/online/build.py` records it, and GitHub Pages publishes it with every change of `main`.
- Installing takes two commands and no longer needs Git.

## 2.8.0 (26 December 2026)

The database does not change. These faults were found by testing every verdict with rare failures, small groups and
harm that starts late. If you approved a model with a rare yes/no guardrail or with group limits, judge its log again.

- **A model with a rare failure was approved too easily.** Exactly at its limit it was approved in up to about 10% of
  logs, where 5% is promised. The verdict now allows for how few failures a lucky model shows. Some logs that were just
  enough for an approval now need more decisions.
- **Clear harm to a small group could go unreported.** A group with fewer than 20 events was not judged, although its
  whole interval was beyond the limit. Five events are now enough to call a group harmed, and not to call it fine.
- **A wrong traffic split hid that a finished model had become harmful.** The message now names the harm too.
- `hindsight replay` finds other numbers for older verdicts with yes/no metrics, because the calculation changed. It now
  says so, and which version to use. The saved verdicts themselves stay as they are.
- Reports and the command line say when nobody checked whether the gain holds over time.

## 2.7.1 (26 December 2026)

The database does not change.

- **A rollout could advise more traffic for a model that clearly harmed users.** This happened when a problem is rare
  today, such as an error in 0.1% of cases, and the new model still had a small share of traffic. The rule against hasty
  verdicts asked for ten expected events, and also held back rollbacks. A rollback now needs 100 users in each group and
  no minimum number of events. Approvals are as strict as before. The check for aged models had the same fault.
  All earlier versions with rollouts are affected. If one is running, look at its rare problems by hand. After the
  update it may roll back when the next results arrive: that is the fix working.
- The advice to go further now names the metrics that are not proven yet, and the dashboard no longer calls that safe.
- On Windows, `hindsight serve` and `hindsight route` could hang when they were told to stop, if someone's connection had
  just been cut. They now stop after 30 seconds at the latest, also on other systems. Longer requests end then.

## 2.7.0 (26 December 2026)

The database does not change.

- Ready settings for nginx. It sends each user to their model and falls back to the current one when Hindsight, or the
  new model, does not answer.
- `hindsight route --decide-only` says which model a request belongs to, for a proxy that carries the traffic itself.

## 2.6.0 (26 December 2026)

The database does not change.

- Kits for Java 17 and Go 1.22, or newer: the router, reporter, explorer and decision logger, without dependencies.
  Every user meets the same model as in the Python and JavaScript kits.

## 2.5.0 (26 December 2026)

**Before you upgrade, stop every server and back up your database.** It is upgraded when 2.5.0 first opens it, and
2.4.0 cannot open it afterwards.

- People can sign in with their company account, through any login service that follows OpenID Connect. Keys keep
  working. Nothing changes until you set it up.
- Roles come from the groups or the checked email address that the login service reports. Whoever matches no rule is
  not let in.
- Admins see who has signed in, and can block someone at once, in Settings or with `hindsight people`.
- Sign-ins, sign-outs and blocks are in the audit history.

## 2.4.0 (26 December 2026)

**With PostgreSQL, stop the 2.3.0 server before you start 2.4.0.** The two do not run side by side. The database does
not change.

- Several servers can share one PostgreSQL database behind a load balancer. If one stops, the others go on, and close
  the evaluations it was working on. A file still has one server.
- Each alert is sent by one server, and each log in the folder for re-checks is judged by one. If that server stops,
  another takes over.
- `/readyz` tells a load balancer whether a server can reach its database.
- `hindsight copy` no longer calls it an internal error when a server is still running. It stops, as before.

## 2.3.0 (26 December 2026)

- PostgreSQL (14 or newer) can hold the data instead of a file: set `HINDSIGHT_DB` to its address. The file stays the
  default, its format does not change, and the driver is an extra that only PostgreSQL users install.
- `hindsight copy` brings an existing file to PostgreSQL, or back, with the whole audit history. It checks the copy
  before saving it, and never changes the original.
- When the database cannot be reached, the server answers 503 and says so, and commands end with code 3.

## 2.2.0 (26 December 2026)

**Before you upgrade, copy your database file.** It is upgraded when 2.2.0 first opens it, and 2.1.0 cannot open it
afterwards.

- Keep watching after a rollout: with a holdback, for example 5% of users who keep the old model, Hindsight says when
  the new model has aged. Each period is judged on its own, so a late decline is not averaged away. A model that keeps
  meeting its limits is falsely called aged with a chance of at most 5% in its whole life, not per look.
- Check a model again on every newer log, by the same rules: logs are sent by a script, added on the page, or found in
  a folder. However often it is judged, the chance of ever approving a bad model or blocking a good one by luck stays
  within the limit. If the newest re-check blocks a model, its older approval can no longer start a rollout. An alert
  goes out when no new log arrives in time.
- **Update your routers and reporters before you use a holdback.** Those of 2.1.0 do not understand one, and send
  everyone to the old model once the rollout is finished.

## 2.1.0 (25 December 2026)

**Before you upgrade, copy your database file.** It is upgraded when 2.1.0 first opens it, and 2.0.0 cannot open it
afterwards. Policy files, commands, access keys and saved reports from 2.0.0 keep working.

- A router that moves the traffic: `hindsight.router.Router` inside a Python service, or `hindsight route` in front
  of two models in any language. It follows the rollout, and when Hindsight is silent everyone gets the current model.
- A check that a stop was followed: routers report how many requests they sent where. The rollout page confirms a
  stop by itself, and warns, also by alert, when a router goes silent or keeps sending traffic to the new model.
- A kit for JavaScript and TypeScript, in `kits/javascript`: explore, log, route and report as in Python. Both kits
  must pass the same test cases, so a user meets the same model in either.
- Feature-flag tools that speak OpenFeature can ask Hindsight directly: every rollout is a flag.
- A page per model: its results over time, every verdict and rollout, when its rules changed and what happened when.
- A new role for access keys, `router`: it can read and report what a router did, and nothing else.
- The New evaluation page accepts every format that `hindsight import` reads, one file or several. It shows what
  each column holds, suggests what it should become, and never leaves out an unreadable line without your yes.
- The same page notices when the new model's file is not in the order of the log, and can put it right.

## 2.0.0 (23 December 2026)

**Before you upgrade, copy your database file.** It is upgraded when 2.0.0 first opens it, and 1.1.0 cannot open it
afterwards. Policy files, commands and saved reports from 1.1.0 keep working.

### New

- `hindsight import`: turn JSON lines, SQLite, compressed files, folders and the logs of Vowpal Wabbit or Azure
  Personalizer into one clean file, with new names and with text as numbers.
- `hindsight align`: put a candidate file in the order of the log.
- Second opinions: every report on single choices compares the verdict's estimate with six other methods and
  says what a disagreement means.
- Signed verdicts: `hindsight signing new` makes a key, `HINDSIGHT_SIGNING_KEY` signs every verdict, and
  `hindsight verify` checks one with the public key alone.
- Approvals: a project can require that up to five other people approve a model before its rollout starts.
- Saved policies: keep release rules under a name as numbered versions, see what each version changed and whether it
  makes approval easier, and judge a model with one, in the dashboard or with `hindsight policy`.
- `evaluate --report x.json` saves the record that `replay` and `verify` read.

### Fixed

- After a failed write, decisions logged within the same clock tick could be exported in the wrong order.
- In windows 1,280 to 1,350 or about 780 pixels wide, the list of evaluations was cut off at the right.

## 1.1.0 (23 December 2026)

### New

- `hindsight check` and a "Check the log only" button: find out what a log could prove before you have a
  model. Records nothing and uses no attempt.
- `hindsight replay`: recompute a saved verdict from the original files, without the server.
- `pairs = true` under `[segments]`: also check every combination of two groups.
- A demo for language-model routing: is the cheaper router just as good?
- Rollouts page loads older rollouts; the overview and running evaluations refresh by themselves.
- A new interface: lists and results are tables with headings, every metric shows today, the new model, the
  change, its likely range, the requirement and the result, and colour only marks a decision.

### Faster

- The server answers sooner after a start, because the statistics library loads in the background.
- The interface's files are kept by the browser until they change.
- Large files no longer freeze the form while it reads them.

### Fixed

- A guardrail that nobody ever triggered could never pass, so its rollout could not finish.
- One mistyped number, such as a price of 10,000, could change a verdict about numeric choices.
- Decisions logged by several processes were exported out of time order, which confused the freshness check.
- On Windows, some characters in a name could lose a newly created key, or turn an approval into an error.
- A run whose result could not be saved stayed "running" forever. It is now closed as soon as possible.
- Uploaded files of a server that was killed are removed when it starts again.
- The form took a count for a yes/no outcome if only the first rows were 0 and 1. It now reads the whole file.
- The form could keep the old name after you chose another model file, and could send the same files twice.
- `allowed` in the client kit accepts any iterable; absurdly large totals are refused before sending.
- The GitHub Action no longer changes the Python of later steps.
- Clearer wording throughout, correct plurals, and no "100%" for something that is only almost certain.

Reports saved by version 1.0 still open. They cannot be replayed, because they lack the needed details.

## 1.0.0 (23 December 2026)

First public version.
