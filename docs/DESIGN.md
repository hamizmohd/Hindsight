# How Hindsight decides

## The question

A deployed policy chose action *a* in context *x* with probability *p*, and we saw outcome *r*. A
candidate would have chosen *a* with probability *c(a|x)*. What would the average outcome have been
under the candidate? We only ever see the outcome of the action actually taken.

## Estimators

With weight `w = c(a|x) / p`:

| Estimator | Formula per decision | Used for |
|---|---|---|
| IPS | `w r` | reported; simple and unbiased |
| SNIPS | `w r`, normalised by the mean of `w` | cross-check |
| Doubly robust (DR) | `sum_a c(a\|x) q(x,a) + w (r - q(x,a))` | the verdict |

`q` is a ridge regression per action, shrunk towards a model pooled over all actions. It is
cross-fitted: each decision is scored by a model that never saw its fold. A poor `q` makes DR less
precise, not wrong, provided the propensities are right.

## Second opinions

Every report on single choices also shows the primary metric by six other methods: IPS, SNIPS, the outcome
model alone, IPS with cut weights, switching to the model where a weight is too large, and DR with shrunken
weights. The weight limit is the one with the smallest estimated error on the log.

They never change the verdict, because a vote among methods has no known error rate. In 1,000 simulated logs
each, with 6,000 decisions and 90% ranges:

| Method | Typical error, good overlap | Weak overlap | Range holds the truth |
|---|---|---|---|
| DR (decides) | 0.0030 | 0.0196 | 90.7%, 94.6% |
| SNIPS | 0.0029 | 0.0197 | 89.5%, 89.1% |
| IPS | 0.0032 | 0.0231 | 90.2%, 90.3% |
| Switching | 0.0030 | 0.0214 | no range |
| DR with shrunken weights | 0.0032 | 0.0202 | no range |
| IPS with cut weights | 0.0033 | 0.0224 | no range |
| Outcome model alone | 0.0063 | 0.0467 | no range |

The last four are biased on purpose. In a first version their ranges held the truth in 0% to 88% of the logs,
so they are shown without one. None of them beat DR clearly here. Their use is to disagree: with wrong logged
probabilities the report said so in 98.4% of the logs, and in none of the 2,000 sound ones
(`benchmarks/opinions_calibration.py`).

## Uncertainty

Decisions by one user are correlated, so users are hashed into 200 buckets and the standard error
comes from a delete-one-bucket jackknife. Folds are made of whole buckets, so no user is split
between fitting and scoring. The jackknife treats the fitted `q` as fixed.

A metric passes when its one-sided lower bound beats `min_improvement`. Every metric must pass, so
having several metrics does not inflate false approvals. It does inflate false blocks: each metric may block a sound
model with its own 5%. With five rare guardrails, all exactly at their limits, 11.1% of the logs were blocked.

**Luck hides in the standard error.** It is measured on the same log as the estimate. A model that is lucky with a rare
failure, or with a few very large costs, shows few of them: it looks good and its error looks small, both at once. The
usual interval is then too short exactly where it matters. Across logs, the squared error falls in proportion to how
far the estimate is too good. So the distance *d* from the estimate to an end of the interval solves

    d² = z² (se² + slope · d)

which is the usual `z · se` for a slope of zero, and never less. With only a few failures a small extra term brings it
to the exact limits for a rare count. The slope is a skewness, made of three factors:

| Factor | Large when |
|---|---|
| Weights | the candidate prefers what the log rarely shows |
| Outcomes | results are rare, or a few amounts are far larger than the rest |
| Clumps | the results of one user come together |

They are measured apart, because a lucky log lacks just the decisions where they meet. It still shows the weights of the
one and the outcomes of the others. Their product is right only if outcomes do not depend on the weight. A model can do
harm just where the log rarely shows its action. Then a few large weights carry all of the harm, while the first factor
is an average over all of them. So since 2.10.0 the slope is also measured directly, from weight times outcome, as if
−log(α) more results had been missed at the largest weight, which is as many as chance can hide. The larger slope counts.
The slope is measured towards both ends, so rare successes do not block a sound
model either. The same bound decides for groups, ranked lists, numbers, and the differences in `compare`
(`src/hindsight/skew.py`).

**Very large customers.** If one customer makes a quarter of all decisions, the error is measured with a few values only,
however long the log is. The factor *z* then has to be larger. It comes from a t distribution, and since 2.10.0 its
degrees of freedom say how evenly the variance is spread over the customers (`freedom` in the same file), where it was
always 199 before. With users of similar size nothing changes. If each customer always gets the same action, the customer
as a whole is a single draw, and the count is about half as large.

Measured with the model exactly at its limit, where at most 5% may be wrong
(`python benchmarks/stress.py`, 2,000 logs per row, the same logs for both versions):

| Situation | Error | 2.8.0 | now |
|---|---|---|---|
| Rare failure, only a tenth of the decisions change | approved | 9.1% | 1.9% |
| the same, towards an action the log rarely shows | approved | 13.2% | 2.8% |
| Very rare failure, and every weight is another one | approved | 18.8% | 0.0% |
| Failures of one user come together, 100 decisions each | approved | 10.8% | 1.8% |
| Rare events that are counted | approved | 10.1% | 2.5% |
| Costs with a few huge values | approved | 19.4% | 0.1% |
| the same, only some customers get a rare action | approved | 32.6% | 0.0% |
| Costs, a few very active users | approved | 17.0% | 0.0% |
| More frequent costs just where the choice changes | approved | 26.8% | 0.1% |
| Costs four times larger under a new action, 60 seen with it | approved | 18.9% | 1.6% |
| **Costs that differ more under a new action, 360 seen** | approved | 15.7% | 9.3% |
| **Costs that are larger and differ more under a new action, 100 seen** | approved | 17.4% | 9.4% |
| **the same, 10 seen, only a tenth of the decisions change** | approved | 32.8% | 21.2% |
| **Revenue that differs more under a new action, 20 orders seen** | blocked | 39.8% | 15.8% |
| Revenue with a few huge values | blocked | 20.2% | 0.1% |
| 20 groups with rare conversions | blocked | 50.5% | 0.0% |
| `compare`, rare failures | wrong winner | 6.7% | 1.9% |
| Ranked lists, rare failure, few lists change | approved | 14.5% | 1.4% |

The rows in bold break the promise. They belong to eight of the 98 cases, all of one kind, which is explained under
[Known limits](#known-limits). In the other 90, no wrong approval was more frequent than 5% beyond chance. Common yes/no
results were right before and stay so: 5.0% approved and 5.1% blocked in 5,000 logs, which is 5% within the ±0.6
points that chance allows. The bound is an approximation and not a proof, so its error rates rest on these simulations.
Every case and its result, with seed, number of logs and version, is in `benchmarks/results/`.

**What it costs.** A safer bound also withholds approval from some sound models. For each kind of log, models were placed
so far above their limit that 2.8.0 approved them in exactly 50%, 80%, 95% and 99% of 1,000 logs. Approved now, on the
same logs (`python benchmarks/approval_cost.py`, budget of 1). A second table below shows which part of this came with
2.10.0:

| Log | 50% | 80% | 95% | 99% | more room needed for 80% |
|---|---|---|---|---|---|
| Conversions, 20% | 49.8% | 79.9% | 94.9% | 98.9% | none |
| the same, 10 decisions per user | 48.5% | 78.1% | 94.6% | 98.9% | 2% |
| Failures, 1% | 49.3% | 79.1% | 94.7% | 98.9% | 1% |
| Failures, 0.3% | 48.5% | 78.4% | 94.0% | 98.9% | 1% |
| Failures, 1%, only a tenth of the decisions change | 16.3% | 48.7% | 83.0% | 95.6% | 42% |
| Failures, 1%, 20 decisions per user | 30.4% | 64.5% | 89.8% | 97.8% | 19% |
| Failures, a few very active users* | 9.6% | 34.8% | 65.0% | 84.9% | 93% |
| Costs, mild | 36.3% | 68.5% | 89.0% | 96.3% | 19% |
| Costs, a few huge | 10.1% | 40.9% | 75.1% | 94.0% | 99% |
| Costs, a few very active users* | 0.0% | 1.0% | 22.3% | 61.8% | 4 times as much |
| Costs, a few huge, only some customers get a rare action* | 0.0% | 0.0% | 4.7% | 55.4% | 14 times as much |
| Revenue, a few huge orders* | 46.4% | 75.0% | 93.1% | 98.1% | 7% |
| Conversions, common* | 49.9% | 79.9% | 94.9% | 98.9% | none |
| Ranked lists, failures, 1% | 41.2% | 73.6% | 92.1% | 97.9% | 9% |
| `compare`, conversions, 20% | 49.8% | 79.9% | 94.9% | 98.9% | none |
| `compare`, failures, 1% | 35.0% | 64.4% | 89.0% | 98.2% | 18% |

Room is how far the true result is above the limit. In the rows with a star, five actions are logged and the
probabilities differ from row to row, as in a real shop. Conversions and evenly spread failures pay nothing or almost
nothing. The price is highest for costs when a few amounts are huge or a few users make most decisions. There 2.8.0
approved up to a third of the logs wrongly, and the bound is now stricter than it needs to be. A milder one was tried and
taken out again: it broke the promise when costs are larger under a rarely logged action than elsewhere. For such a
metric, plan a much larger log, or limit the amount that a single decision can count before you log it, if that still
answers your question.

**Harm in a small part of the traffic, and very large customers.** Version 2.9.0 still broke the promise here. Each model
is exactly at its limit, so every verdict except "not enough evidence" is wrong (`python benchmarks/stress.py`, 1,000
logs per row for 2.9.0 and 3,000 for now):

| Situation | approved, 2.9.0 | now | blocked, 2.9.0 | now |
|---|---|---|---|---|
| Harm in 1% of the traffic, action logged there at 2% | 12.2% | 0.0% | 2.8% | 3.1% |
| the same, logged at 1% | 28.7% | 0.4% | 2.3% | 2.4% |
| the same, logged at 5% | 6.0% | 2.1% | 3.9% | 3.8% |
| the same at 2%, and no feature shows the group | 12.1% | 0.0% | 1.2% | 1.1% |
| **the same at 2%, harm in every second decision** | 6.1% | 1.1% | 7.8% | 6.8% |
| the same at 2%, but sales rise there | 2.8% | 3.1% | 12.2% | 0.0% |
| Costs instead of failures, logged at 2% | 16.2% | 0.0% | 2.8% | 2.7% |
| the same, a few huge | 1.2% | 0.0% | 0.6% | 0.5% |
| Costs, logged at 5% | 7.0% | 0.0% | 2.0% | 1.4% |
| 300 customers, the largest makes a quarter | 5.1% | 2.9% | 5.6% | 3.3% |
| the same, and each likes other models | 5.6% | 2.9% | 6.8% | 2.9% |
| the same, and each gets the same action every time | 7.5% | 1.7% | 6.2% | 1.3% |
| 300 customers, the largest a quarter, other tastes, same action every time | 10.2% | 2.2% | 10.7% | 2.7% |
| 300 customers, the largest makes 40% | 6.3% | 3.5% | 6.6% | 3.5% |
| the same, other tastes, same action every time | 12.2% | 2.2% | 12.3% | 2.7% |
| 300 customers, the largest makes 9% | 4.2% | 4.3% | 4.7% | 4.1% |
| 3,000 customers, a few very large | 6.0% | 3.0% | 5.9% | 3.5% |
| **Three of 16% with opposite tastes** | 11.5% | 10.6% | 12.3% | 10.5% |

The last row used a zero limit. Clipping probabilities makes the true effect about +0.000668.
See the [corrected benchmark](statistical-validation.md) before interpreting this historical comparison.

The two rows in bold are still wrong too often. What the two corrections cost, for models that 2.9.0 approved in exactly
50%, 80%, 95% and 99% of 1,000 logs (`python benchmarks/approval_cost.py`, budget of 1). "Not reached" means
that 2.9.0 did not approve so often however good the model was:

| Log | 50% | 80% | 95% | 99% |
|---|---|---|---|---|
| Conversions, 20% | 49.9% | 79.9% | 94.9% | 98.9% |
| Failures, 1% | 49.5% | 79.7% | 94.7% | 98.9% |
| Failures, 1%, only a tenth of the decisions change | 47.7% | 78.5% | 94.7% | 98.7% |
| Failures, a few very active users | 46.4% | 78.7% | 94.7% | 98.9% |
| Costs, mild | 49.9% | 79.7% | 94.8% | 98.9% |
| Costs, a few huge | 49.3% | 78.5% | 94.2% | 98.8% |
| **Costs, a few huge, only some customers get a rare action** | 36.7% | 73.1% | 93.2% | 98.5% |
| Costs, a few very active users | 43.6% | 76.1% | 94.3% | 98.8% |
| Revenue, a few huge orders | 48.4% | 77.0% | 92.7% | 98.4% |
| Harm in 1% of the traffic, action logged there at 2% | 18.0% | 48.8% | 75.9% | 95.3% |
| 300 customers, the largest makes a quarter | 40.3% | 70.1% | 90.0% | 98.3% |
| the same, and each gets the same action every time | 25.0% | 62.3% | not reached | not reached |
| 300 customers, the largest makes 40% | 35.8% | 66.9% | 89.3% | not reached |
| the same, other tastes, same action every time | 22.9% | 64.0% | not reached | not reached |
| 300 customers, the largest makes 9% | 48.6% | 79.0% | 94.7% | 98.8% |
| 3,000 customers, a few very large | 37.3% | 71.1% | 90.1% | 97.6% |

Ordinary logs pay little, except the one in bold: costs with a few huge amounts. **With a few very large customers, a
sound model needs a much longer log or a clearer gain**, above all if each always gets the same action. Then each of them
is a single draw, and a log with few draws proves little. For costs, the correction could be left out,
but then 16.2% of the models that raise the costs of a small group to exactly the limit would be approved.

The rare failures that 2.8.0 already handled stay handled (`python benchmarks/rare_harm.py --trials 2000`):

| Failures today and then | up to 2.7.1 | now | now, with a budget of 3 |
|---|---|---|---|
| 0.3% and 1.3% | 10.2% | 2.4% | 0.5% |
| 1.0% and 2.0% | 8.2% | 3.2% | 0.9% |
| 0.3% and 0.8% | 10.4% | 2.4% | 0.5% |
| 0.2% and 2.2% | 7.4% | 2.9% | 0.6% |

**The budget is part of the promise.** The 5% are shared over `candidate_budget`, which is 3 unless the policy says
otherwise. So one model exactly at its limit is approved in about 1.2% of the logs by default, and in 4.8% with a budget
of 1 (`python benchmarks/calibration.py --trials 2000 --budget 3`).

## When it refuses

| Check | Failure it prevents |
|---|---|
| Decisions, independent units, overlap, dominant decision | confident answers from very little evidence |
| Candidate actions were tried | judging actions the log says nothing about |
| Weights balance | hidden groups that never got an alternative; wrong propensities |
| Propensities match reality | logging bugs, by comparing logged and real action frequencies |
| Every metric was observed | a broken guardrail that reads zero forever, even with a few stray values |
| Estimators agree | any problem that affects the two estimators differently |
| Candidate budget | trying models until one passes by luck; alpha is divided by the budget |
| Rules unchanged | loosening the requirements after seeing the result |

Two more things can withhold an approval without making the estimates wrong:

| Reason | What it means |
|---|---|
| A group would be harmed | the average improves, but a device, country or other named group gets worse than its limit |
| The log is out of date | the gain has gone in the newest decisions, or recent traffic no longer looks like the log |

If rules sometimes make an action impossible (out of stock, not allowed in a country), set
`evidence.restricted_actions = true`. An action is then allowed to appear less often than its
propensities imply, which would otherwise look like a logging bug.

## Limits that nothing can miss

A limit is a share per decision, so somebody who means 1 percent and writes `-1` allows everything. The metric then
protects nothing. For a yes/no result the log shows where that begins. If a share *r* says yes today, a result that should
rise can fall by at most *r*, and one that should fall can rise by at most 1 − *r*. A limit at or beyond that point is
refused. No candidate could ever be blocked by it, so no useful policy is lost. For the limits of groups, the judged group
that could move furthest counts. Ranked lists count per list. A result that is not only 0 and 1, or that never changes in
the log, has no such rule (`src/hindsight/limits.py`).

- **A new evaluation** is refused before it is recorded. So the mistake does not become the first rules of the log.
- **A re-check** repeats the rules of its first evaluation, and a yes/no result can become so rare that an old limit stops
  to mean anything. The log is still judged, because other limits can block the model. But it cannot be approved: the
  verdict is "not enough evidence", and says to start a new evaluation with another limit.
- **An older approval** with such a limit stays as it is and can be read and replayed, but it cannot start a rollout.
  A saved report holds no averages of groups, so of the group limits only -1 or below is noticed there. A rollout that
  already runs goes on.

A limit that is only too generous passes, and so does a metric with the wrong `direction`. The files cannot prove either
mistake. `hindsight check` and every report say which direction counts as better, and the check says in words how far each
metric may move.

## Who is helped or hurt

`[segments]` names text columns such as `device`. The effect in each group is a ratio of bucket sums
with the same jackknife and the same allowance for luck. A group blocks the release only if its whole interval lies below
`segment_min_improvement`. The error rate is shared over every judged group and metric (Bonferroni),
so checking 50 groups does not produce false blocks. Small groups are shown but never judged, and
the report says how many were left out: silence would read as "every group is fine".

Harm needs less evidence than safety. To call a group fine, it must show `evidence.min_events` events. To call it harmed,
five are enough, if the interval agrees: a small group shows few cases even when a failure has become a hundred times as
common. In simulated logs where failures rose from 0.1% to 12% in a group of 800 users, 98% were blocked, against
51% up to 2.7.1. With a budget of 3 it is 94%.

**Harm that is likely, but not proven.** A small group rarely shows enough to block. So an approval is also withheld, with
the verdict "not enough evidence", if a judged group looks worse than its limit by more than half of its own standard
error. Up to 2.9.0 such a model was approved, with a note about unproven groups. The half is a compromise. With many
groups, some sound ones look a little worse than their limit by luck, so without it sound models lost many approvals.

Before approval, each observed group with a limit must occupy at least 30
buckets and have at least 100 effective decisions. This uses the same
support thresholds as group inference. Harm established elsewhere still
blocks first. A group above both thresholds can lack enough evidence for
a full judgment. If it has at least 200 decisions and looks worse than its
limit by more than 1.64 standard errors, it also withholds approval.
The historical comparison below predates the minimum coverage check.

Approved, of 3,000 logs per row (`python benchmarks/group_rule.py --trials 3000 --seed 44000000`):

| Model | as in 2.9.0 | withheld as soon as a judged group looks worse | half a standard error | now, small groups too |
|---|---|---|---|---|
| Sound: 20 countries, 5 points allowed | 99.6% | 99.3% | 99.6% | 99.6% |
| Sound: 20 countries, 3 points allowed | 99.6% | 78.2% | 92.5% | 92.5% |
| Sound: 50 countries, 3 points allowed | 99.6% | 73.1% | 91.1% | 91.1% |
| Sound: 20 small countries, 5 points allowed | 99.4% | 98.4% | 99.1% | 98.9% |
| **Sound: 20 small countries, 3 points allowed** | 99.4% | 76.8% | 92.0% | 89.4% |
| Harmed: smallest of 5 loses 7 points, 5 allowed | 78.2% | 2.0% | 6.3% | 6.3% |
| Harmed: smallest of 5 loses 9 points, 5 allowed | 7.3% | 0.0% | 0.0% | 0.0% |
| Harmed: one of 20 small countries loses 10 points, 5 allowed | 98.1% | 88.8% | 95.6% | 42.0% |
| Harmed: one of 20 small countries loses 14 points, 5 allowed | 97.6% | 88.4% | 95.1% | 0.8% |
| **Harmed: one of 50 tiny countries loses 21 points, 5 allowed** | 95.1% | 82.3% | 91.3% | 88.6% |

So harm of nearly three times the limit is rarely hidden in a group with at least 200 decisions. Harm of twice the limit
still passed in 42% of the logs with small countries. **A tiny group hides much more**, as the last row shows. Sound
models lose up to ten points of their approvals if there are many groups with a tight limit. In that case, use a longer
log or name fewer groups.

Every group that is not proven safe is named in the summary, on the command line and in the dashboard.

With `pairs = true`, every combination of two columns is judged as well, such as German tablet users. More
groups share the same error rate, so each one needs more data to be proven harmed.

## Before there is a model

`hindsight check` asks what a typical candidate could prove. The reference is a model that changes a share
*s* of all decisions, each to an action picked at random. The variance of its estimated improvement
follows from the log alone, and so does the slope of the bound that [allows for luck](#uncertainty). Together they give
the smallest effect that would pass with 80% probability, by the same bound that decides the verdict
(`src/hindsight/skew.py`). In a test the forecast stays within 20% of what the real engine finds for such a candidate. A
model that chooses cleverly, or features that explain the outcome, need less data. No candidate is judged, so no slot of
the budget is used.

Measured on 1,000 logs per row with 20,000 decisions and two actions: how often did the promised effect pass, if the
candidate changes a tenth, half or all of the decisions (`python benchmarks/check_forecast.py`)? It should be 80%, and
chance moves each number by up to 2.6 points. "Before" is the forecast from the plain standard error, on the same logs.

| Log | before: 10% | 50% | 100% | now: 10% | 50% | 100% |
|---|---|---|---|---|---|---|
| Failures, 20%, action logged at 30% | 78.7% | 78.5% | 79.8% | 81.4% | 79.3% | 80.4% |
| Failures, 2%, action logged at 30% | 71.7% | 78.8% | 78.3% | 79.1% | 82.0% | 81.0% |
| Failures, 2%, action logged at 5% | 31.4% | 53.4% | 60.3% | 80.2% | 79.4% | 82.0% |
| Failures, 0.5%, action logged at 10% | 4.7% | 45.7% | 53.3% | 81.7% | 82.0% | 81.3% |
| Failures, 0.5%, action logged at 5% | 0.0% | 26.2% | 36.6% | 78.3% | 81.4% | 83.6% |
| Costs, mild | 38.5% | 60.5% | 64.0% | 84.3% | 82.6% | 81.5% |
| Costs, a few huge | 0.0% | 8.6% | 16.2% | 85.4% | 85.3% | 84.6% |
| Failures, 20%, 20 decisions per user | 42.8% | 68.0% | 70.2% | 85.8% | 82.8% | 81.7% |
| Failures, 1%, 20 decisions per user | 0.0% | 3.5% | 21.4% | 80.4% | 84.6% | 86.5% |
| Costs, mild, 20 decisions per user | 13.1% | 43.9% | 52.8% | 83.8% | 80.5% | 83.3% |

From 78.3% to 86.5% passed. With costs and with many decisions per user the forecast is a little too careful, by up to 7
points. An honest forecast is a larger number: for
0.5% failures, an action logged at 5% and half of the decisions changed, the smallest effect is 1.9 times what it said
before, and for a few huge costs 3.0 times.

## How wrong could the logged probabilities be?

Suppose each true probability differs from the logged one by at most a factor *G*. The worst and best
self-normalised estimates under that assumption are solved exactly, and the report gives the *G* at
which the primary requirement stops being met. It covers wrong logging, not sampling noise.

## Several candidates on one log

Candidates judged on the same decisions share most of their noise. `hindsight compare` works on the
differences per bucket, so it can separate two models whose own intervals overlap. The bound for these differences
allows for luck as well, with the weights of one candidate minus those of the other. Without that, of two equally good
models with rare failures the lucky one was called better in 6.7% of the logs. All pairs share
the error rate, and each candidate uses one slot of the budget. The recommendation goes to the best
guaranteed improvement (the lower bound), not the best estimate.

## Suggesting a better model

`hindsight improve` splits users in two halves. On the first it learns a softmax policy that
maximises a pessimistic estimate: the doubly robust value minus a penalty for uncertainty and for
each guardrail. The result is mixed with the live policy so it stays inside what the log can judge.
The normal gate then judges it on the second half, which the learner never saw. "No safe improvement
found" is a normal answer. The first half is never presented as evidence.
Of 959 suggestions placed exactly at their limit, with rare failures, the gate approved 3.1%.
The budget and rules of the original log apply, so learning from a log does not make it new.

## Ranked lists and numbers

| `choice.kind` | Estimator | Assumption the log cannot test |
|---|---|---|
| `list`, outcome per position | item-position weights | the outcome at one position does not depend on the other items shown |
| `list`, one outcome per list | full-list weights | none beyond correct propensities, but it needs much more data |
| `number` | kernel-smoothed weights | outcomes change smoothly with the number, without a jump near the chosen values |

If one of these assumptions is false, the verdict can be confidently wrong, and simulations confirm
that no check notices. Where they are true, lists exactly at their limit were approved in 4.8% of 5,000 logs, with either
kind of outcome (`python benchmarks/choices_calibration.py`). So the policy must state `accept_assumption = true`, and
every report prints the assumption next to the verdict.

## During the rollout

The candidate gets 1%, then 5%, 25% and 50% of traffic. People look at rollouts all the time, and a
normal significance test repeated many times will eventually raise a false alarm. Hindsight uses an
asymptotic confidence sequence instead: an interval that stays valid however often you look. It also
tests that traffic really is split as planned, with a sequential multinomial test.

Limits in the policy are per decision. Live results are totals per user (or whatever `cluster` names), so
the plan must state `decisions_per_unit`, and the limits are multiplied by it. If the project asks for approvals, a loss
is multiplied by no more than the log shows, and a required gain by no less. Another number would allow more harm to each
user, or ask for less gain, than was agreed. A log
without a column for users cannot show how often one user decides, so for a yes/no metric the plan must then say it even
if every limit is 0. Once the split was
wrong, the rollout can no longer advance or complete, because the bad units stay in the totals.

**Quiet metrics.** A yes/no guardrail that nobody has triggered has no variance, so the usual interval does
not exist. Its rate is then bounded by a test for rare events that also stays valid however often you look.
It uses a tenth of the error rate. In 2,000 simulated rollouts exactly at the limit, it passed wrongly in 0.05%.

**Harm that nobody has met yet.** A user who meets 20 decisions can fail 20 times. If only 1 user in 1,000 does, the first
steps may not have met one, and the results look calm. So if a user can have several events, the bound that lets a
yes/no metric pass also covers one more kind of user, whose every decision goes wrong, as many as chance can still hide.
For a metric that should rise, that is a user whose successes all vanish. The bound for a rollback stays as it is.

How many events one user can have is not the average number of decisions. If 2% of the users make 50 decisions and the
others one, the average is 2, but every second decision comes from a user with 50. The log tells how many decisions the
user behind an average decision has (`busy` in `src/hindsight/skew.py`), and the bound allows for that many. A plan for
twice as many decisions as the log shows doubles it. In a ranked list with a result for each position, every position
counts. **One very active user in the log can therefore make a sound rollout wait much longer.** The reason for the hold
says so. If that user is a robot, take it out of the log and the rollout.

Completed although the model is exactly at its limit, in rollouts of at most 150,000 users
(`python benchmarks/rollout_repeats.py`, 1,000 rollouts per row with 2.9.0 and 3,000 now):

| Who fails | 2.9.0 | now |
|---|---|---|
| 1 user in 300, 20 of 20 times | 6.2% | 0.1% |
| 1 user in 1,000, 20 of 20 times | 16.2% | 0.0% |
| 1 user in 3,000, 20 of 20 times | 40.5% | 0.0% |
| 1 user in 1,000 loses 20 of 20 successes, last step 5% | 36.3% | 0.0% |
| 1 user in 1,000, at all 10 positions of a list | 13.8% | 0.0% |
| 1 user in 1,000, and 5% of the users make 20 decisions | 15.4% | 0.4% |
| 1 user in 1,000, 40 times, 20 on average | 16.4% | 0.5% |

In all 18 cases with repeated failures it was at most 0.5%. Of six kinds of sound models all rollouts still completed.
**The price is time if a few users are far more active than the rest.** With 2% who make 50 decisions, all sound rollouts
completed within 150,000 users before, and 35.0% do now. All completed within 600,000 users, half of them within 155,000.

**When it may act.** A verdict needs at least 100 users in each group. To pass, a yes/no metric also needs about ten
expected events, or the test for quiet metrics above, because silence can look like safety. A rollback needs no
minimum number of events: while a small group fails next to a large healthy one, the expected number stays low however
bad the new model is. The interval is an approximation and weakest when events are rare, so this rests on simulations
and not on a proof.

Measured at the limit, with a look after every 1,000 users and α = 5%, 2,000 rollouts per row
(`python benchmarks/rollout_calibration.py`):

| how often the event happens | false rollback | ordinary tests at every look |
|---|---|---|
| 5% | 2.4% | 38.9% |
| 5%, with a baseline that changes between steps | 2.9% | 43.5% |
| 0.5% | 0.8% | 24.6% |
| 0.1% | 0.4% | 16.6% |
| 99.9% | 0.3% | 13.3% |

**Harm that begins late.** One average since the start hides it behind the good time before. So the results since
later starting points are judged too, each alone. A new start is set whenever the smaller group has another
`min_units_per_stage` users, whatever their results were. The average of everything keeps four fifths of the allowed
error, and start *k* may spend 1/(*k*(*k*+1)) of the last fifth. This adds up to α however long the rollout is, and
needs no independence. Old starts are thinned out, so that only a few are stored. A later start can cause a rollback,
but never allow a step up. Same benchmark, against judging only the one average, as versions up to 2.8 did:

| what goes wrong | found | users until the rollback | one average: found | users |
|---|---|---|---|---|
| errors rise from 2% to 6%, 1.5 points allowed, after 20,000 users of the new model | 99.9% | 9,000 | 81.4% | 40,000 |
| conversion falls from 5% to 3%, after 20,000 | 99.5% | 11,000 | 98.5% | 17,000 |
| the same, after 50,000 | 89.7% | 13,000 | 72.2% | 24,000 |
| from 1 point better to 1 point worse, after 20,000 | 96.4% | 48,000 | 60.2% | 83,000 |
| conversion falls from 5% to 4%, after 20,000 | 87.4% | 36,000 | 86.7% | 38,000 |
| conversion is 3% instead of 5% from the start | 100% | 67,000 | 100% | 66,000 |
| conversion is 4.5% instead of 5% from the start | 80.1% | 140,000 | 82.8% | 137,000 |

Users are those of both groups, after the harm began, as a median over the rollouts where it was found. The last two
rows are the price: harm from the start is found slightly later, because the average has less error to spend.

**When the new model cannot be reached**, `hindsight route` and nginx let the current model answer. These requests
must count for the new model. Leaving them out would compare selected users, for example only those outside the busy
hours in which it breaks down. But if a share *f* of its requests is answered by the current model, every difference
shows at only 1 − *f* of its size, and a dead model looks exactly as good as the current one. So the rollout can
neither advance nor complete while *f* is above `max_fallback_share`. The default is 5%: harm is then understated by at
most a twentieth, which is little next to the width of the intervals, while a restart or a short network fault does
not stop a rollout. *f* is judged over the whole step, and also lately (older requests count half after 10 minutes), so
that a long good time does not hide a model that is down now. A rollback comes before this check and needs no
permission from it. Routers that do not send the number are unknown, and never count as zero.

Whether a request reached the new model is known a little later than it was sent, and reported later still. Until then
it counts as pending, not as fine. A completed rollout is final, so results alone cannot complete one or allow a step
up: from the moment they would, every router must report once more, and know the outcome of all requests it had sent
by that report. Users behind the results were routed before, so their requests are covered. Then everything is judged
again without new results. The wait begins only once in a step, so frequent results cannot prolong it. It ends without
a router that falls silent, and after two minutes in any case. Routers that cannot tell are not waited for.

Harm beyond the limit rolls back at once, and that is final. The same model can start another rollout only after an
approval on a log that Hindsight first judged after the rollback, for this model or any other: live traffic showed what
the older logs did not. This also holds for copies of an evaluation and for the logs of its re-checks. A rollout that a
person stopped does not count as harm. Moving up a stage always needs a person or your own automation to ask for it.

This is a guard, not a lock. Hindsight knows when it first judged a log, not when the log was collected. A log with
some rows removed, or an old one that it has never seen, counts as newer. It takes two evaluations for the same model
only if a series of re-checks links them, or if their logs hold the same decisions and their candidate files are the
same byte for byte. So the same probabilities, exported again to another format, count as another model, and so does
the model that was judged by hand on another log. Another rollout of the same model that already runs goes on by its
own results.

## After the rollout

A model that serves everyone cannot be compared with anything. With a holdback, a small random share of users keeps
the old model, so the comparison stays randomised and concurrent.

One average over the whole time would hide a decline that begins late. Traffic is therefore cut into periods, by the
number of users and never by their results, and each period is judged alone with the same kind of interval as a
rollout. Period *k* may spend α/((k+1)(k+2)) of the allowed error, which adds up to α however long it goes on. This
needs no independence between periods, and there is none: the same users come back.

Measured over 24 periods with α = 5%, 4,000 models per row (`python benchmarks/aging_calibration.py`):

| | Hindsight | ordinary tests at every look |
|---|---|---|
| a model exactly at its limit, called aged | 0.2% | 97.8% |
| the same, with the same users in every period | 0.4% | 83.9% |

| the model was 3 points better and falls to | called aged | median delay | one long average |
|---|---|---|---|
| 5 points worse, in period 4 | 100% | 0.5 periods | 3.3 periods |
| 5 points worse, in period 13 | 100% | 0.6 periods | 9.9 periods |
| 3 points worse, in period 4 | 97% | 2.0 periods | 5.8 periods |
| 3 points worse, in period 13 | 76% | 3.8 periods | almost never found |
| 1 point worse, in period 4 | 2% | 3.0 periods | 37% found, after 17.8 periods |

The last row is the price: a slight decline stays unseen unless more users are held back. Later periods also need
stronger evidence than early ones.

## The same model on newer logs

A re-check repeats the evaluation on a newer log, by the policy text of the first one. Re-check *k*, from 0, may spend
α/((k+1)(k+2)), the same division as above. So over a whole series, the chance of ever approving a bad model is at
most α, and so is the chance of ever blocking a good one. This comes on top of the first evaluation, which has its own
α. Logs may overlap, because the sum needs no independence. Stopping a series and starting it again for the same
evaluation goes on counting, and a log with the same decisions is refused.

The number of the re-check is saved in the report, so `hindsight replay` recomputes the same ranges.

Measured with 24 re-checks of 10,000 decisions each, α = 5%, 1,000 models
(`python benchmarks/recheck_calibration.py --series 1000`):

| a model exactly at its limit is | here | with the full error every time |
|---|---|---|
| ever wrongly approved | 3.3% | 71.1% |
| ever wrongly blocked | 3.7% | 68.8% |

| 1 point better for 12 logs, then worse by | blocked within the next 12 | median delay |
|---|---|---|
| 1 point | 100% | the first log |
| 0.5 points | 46% | 4 logs |
| 0.25 points | 4% | 5 logs |

With rare failures, many decisions per user or rare conversions, at most 1.6% were ever wrongly approved and 1.4% ever
wrongly blocked (500 models each, a single experiment whose script was not kept). As before, a slight decline can stay
unseen. Larger logs help most.

A newer block stops an older approval from starting a rollout, until a still newer log approves the model. One that cannot
tell lifts nothing. A log is as old as its first verdict here, whichever model that was about, so judging an old one
again lifts nothing either, also with a candidate file that was exported again. Only blocks from re-checks count: one
from an evaluation by hand does not stop an older approval. A rollout that already runs goes on, because there live users
are compared directly.

## Two databases, one set of rules

Everything outside `database.py` and `postgres.py` writes SQL that SQLite and PostgreSQL both understand. The whole
test suite runs on each.

- **Writes happen one after another on both.** In PostgreSQL every change first takes one advisory lock, and only then
  reads. Two runs cannot claim the same slot of the error budget, and the audit chain never forks. Judging a log takes
  seconds and saving the verdict takes milliseconds, so this is not what limits speed.
- **Reading sees one moment**, through a read-only snapshot.
- **The events are protected by triggers** against changes, deletion and emptying. Whoever owns the database can remove
  triggers, on either engine. The audit check finds what was done then, also if the newest events were cut off.
- **Copying keeps every number**, so the audit chain ends in the same hash. The copy is one transaction. Before it is
  saved, every row is read back and compared, and the whole audit check runs on it. A history that is not intact is
  refused, because a copy could no longer show, for example, that its newest events were cut off.

## Several servers

Only PostgreSQL allows more than one. Everything that must outlive a request was already in the database, so what was
left is to know who is alive.

- **A server is alive as long as its connection is.** Each keeps one connection for locks: a shared one that says "a
  server is running", and one of its own for each evaluation in its hands. PostgreSQL lets them go when the connection
  ends, also after a crash. There is no heartbeat to tune and no clock to trust. If a computer loses power, PostgreSQL
  is asked to notice within about half a minute.
- **The lock comes before the record.** A server holds the lock of an evaluation before others can see that it runs. So
  a running evaluation without a lock always belongs to a server that is gone, and any other may close it.
- **A server that was only cut off** takes its locks again within seconds. If another was quicker, its verdict is
  refused instead of saved, because the evaluation is closed already. A closed evaluation never gets a verdict later.
- **Some duties need exactly one server:** sending alerts and reading the folder for re-checks. Whoever takes the lock
  first does them until it stops. An alert can arrive twice if a server dies between sending it and noting that down.
- **Logs stay on the server that got them.** They can be gigabytes, and would make every backup of the database larger.
  The price is that an evaluation is lost with its server and has to be submitted again.
- **Copying and upgrading need every server to be stopped.** They take the shared lock for themselves. Versions before
  2.4.0 do too, so an old server never runs beside a new one.

## Company sign-in

- **The server fetches the proof of who someone is by itself.** The browser only carries a code that works once, and
  only together with a secret that never leaves the server and the cookie of the browser that began. So a stolen
  address is worth nothing, and nobody can be signed in to someone else's account by a link.
- **The signature of the ID token is not checked.** The token comes straight from the login service over HTTPS, and
  OpenID Connect allows relying on that in exactly this case. It saves a cryptography library. Issuer, audience, expiry
  and nonce are checked. HTTPS is required, except on the same computer, and redirects are not followed.
- **An account has one name for good.** Approvals compare names, so a person who could change theirs could approve
  their own model. The account is recognised by the login service's permanent id, not by its name or email. If a name
  is taken, the next one gets "(2)".
- **Sessions are in the database,** so every server knows them and an admin can end them. Only a hash of the secret is
  stored. The cookie cannot be read by scripts, and a change also needs the `Origin` header that browsers send.
- **The audit trail** checks the saved people and sessions against what the events recorded. It holds a hash of the
  account's id, not the id.
- **Known limits.** A role is read at sign-in, so a change of groups takes effect at the next one. Signing out of
  Hindsight does not sign out of the company account. It was tested against a login service written for the tests, not
  against the products of real providers.

## Recomputing a verdict

A saved report names the hashes of its files and everything else the verdict depended on: the policy, how many
candidates came before, and whether the rules were unchanged. `hindsight replay` refuses other files,
calculates again and compares every number (to one part in a million, since processors round differently).
The number of earlier candidates is taken from the record: only the server's audit trail can confirm it.

## The audit trail

Every event stores a hash of itself and of the event before it. `hindsight audit verify` finds edits,
insertions and deletions, and also compares saved verdicts, reports, keys and rollouts with what the
events recorded. Rollout totals are recalculated from the recorded observations. It cannot detect
someone who rewrites the whole database consistently: for that, copy the newest hash, which it prints, somewhere else.

- **Secrets of keys** are only stored as a digest. The events hold a digest of that digest, so a swapped secret shows.
  The same holds for the sessions of people who sign in with a company account.
- **Failed calls to the new model** are reported every few seconds, which is too often for an event each. Every
  decision of the rollout records their number so far. It can only grow, and a checksum covers what came since then.
  Whoever knows how that checksum is made can still lower the number to the last recorded one without being noticed.
- **From an older database**, the upgrade to 2.10.0 records the secrets, the times of evaluations, the reported results
  and the failed calls as it finds them. It cannot say whether they had been edited before that.
- **Not covered** is what decides nothing: the error text of a failed evaluation, the times of approvals, keys, projects,
  policies and history entries, and what each router reported last.

## Approvals

A verdict says that the numbers are good enough. Whether to act on them can need a second person.

- The number is a setting of the project, which only admins change. It applies to every model that has not started
  its rollout yet.
- Only the access key of a person or a company account counts. `local`, `cli`, the shared token and the key of a program
  are open to several people. Whose a key is, an admin says when creating it, or once for a key from before 2.10.0.
- If a model was submitted under one of those names, one more approval is needed, since an approver may have been the
  submitter.
- An approver agrees to a rollout within the project's limits: the largest first step, the fewest users in each group
  per step, the largest alpha and the largest share of failed calls. They are kept with the approval. A plan must fit the
  limits of today and those of every approval that counts. An approval from before 2.10.0 showed no limits, so it covers
  the default ones. The alarm for a wrong split cannot be made weaker than usual either.
- A re-check has two submitters: who submitted the model at first, and who sent the newer log. Neither can approve it.
  If one of them is not known, as with logs from the folder, one more approval is needed instead, and all approvals
  count. That makes up for one submitter, not for two: if the known one and the unknown one are different people and both
  approve, one approval less than usual comes from others. With one required approval that can be none, but it still
  takes two different people.
- Approvals of a revoked key or a blocked person do not count. The check, the start of the rollout and its audit event
  are one transaction, and the event names the approvers.
- The setting is refused if too few people have a key of their own or have signed in to ever meet it. Demos are exempt,
  as they move no traffic.

What it cannot stop: one person who holds two keys, an admin who calls the key of a program a person's, an admin who
turns the setting off (the audit trail shows it), a model submitted to a project that asks for less, or someone who can
write to the database file. On a computer without `HINDSIGHT_TOKEN` or company sign-in, every local user is an admin, so
set a token first.

## Saved policies

- A version is never changed or removed. The audit trail holds its fingerprint, so an edit in the database shows.
- Saving the rules of the newest version again is refused. Going back to older rules makes a new version.
- An evaluation is matched to a version by its rules, within its project. So a policy file kept in Git counts as the
  same version, and a policy saved after an evaluation can match it too. The match says which rules were used, not
  that they had been saved before.
- Every setting is compared. "Easier to approve" is said only where the direction is certain, such as a larger
  tolerated loss. A change like a different column is only called different.
- A new version is no way around the first rules of a log. If a log was judged before under other rules, the verdict
  is still "not enough evidence".

Any submitter can save a version, and nobody is forced to use one: an evaluation may bring its own policy file.

## Signatures

| Question | Answered by |
|---|---|
| Was something in this database edited? | `hindsight audit verify` |
| Do the numbers follow from the files? | `hindsight replay` |
| Did our team issue this, unchanged? | `hindsight verify` |

A signed verdict carries a statement: the run's id, name, project, origin, person and time, the digests of both
files, the policy and the report, and the verdict. `ssh-keygen` signs that text under the name
`hindsight-verdict`, so a signature made for another purpose, such as a Git commit, is not accepted. The check
repeats every digest and compares every field.

- The key is given by whoever checks. The one inside the record is ignored, because a forger would put in their own.
- If a key is set and cannot be used, no verdict is recorded and the server does not start.
- Signatures are part of the audit trail. Removing one shows, and blocks the rollout.
- To replace a key, list the old and the new public key in one file, one per line. If a key was stolen, remove it:
  its older verdicts then no longer count, because the time in a statement is the signer's own claim.
- The secret key has no passphrase, because a server cannot type one. Anyone who can read the file can sign, and
  so can anyone who controls the server.
- HTML and Markdown reports name the key but prove nothing. Only the JSON download can be checked.

Without Hindsight, save `statement` and `signature` from the record as they are, put `hindsight` and the public
key on one line in `allowed`, and run:

```
ssh-keygen -Y verify -f allowed -I hindsight -n hindsight-verdict -s signature < statement
```

## Replication within a log

For single actions, `statistics.replicate` optionally requires the same
decision on each side of a deterministic partition. This choice is part
of the rules identity. Omitting it preserves historical identities.
Partition on bit 38 of the hashed cluster ID, or hashed decision ID without
clusters. In-memory simulations supply the hashed unit. Keep each row's
existing bucket assignment, segment labels and temporal order. Each half
refits its own outcome models and applies all evidence checks. A decisive
result costs up to six streaming passes instead of two.

The full report retains its original estimates and intervals. Replication
can only change a decision to insufficient evidence. A block needs a common
violation across all three evaluations. Frequency-based pools can contain
different groups in each sample, so the pooled label cannot confirm harm.
All full-log findings remain visible, including any unconfirmed harms.

For one fixed policy and immutable log, the event of a replicated false
approval is a subset of the corresponding full-log event. The same inclusion
holds for false blocks. It also holds for correct decisions, so measure power.
The full log contains both halves. Shared biases, correlated units, selection
and the common recent-traffic check can invalidate independence assumptions.
Do not square alpha or claim narrower intervals. Prospective randomized
confirmation still requires fresh data.

### Clustered confirmation

With replication enabled, a clustered approval also needs each full-log
raw IPS lower bound strictly above its metric limit. Both halves can share
the same outcome model assumptions. Raw IPS avoids the fitted model and
weight normalization. Its existing bucket jackknife interval uses the same
observations, with no extra tail or variance inflation. Treat it as an
additional veto. It cannot correct wrong logging probabilities. A large
constant offset in the outcome can increase raw IPS variance and cost power.
Confirmed blocks and the reported intervals are unchanged.

### Stratified confirmation

Fix a partition before sampling. If each conditional expected improvement
exceeds its overall limit, every convex combination of these improvements
also exceeds that limit. This requires representative samples within strata
and stable conditional populations. It says nothing about the magnitude of
the effect under a different traffic mix. The displayed aggregate uses the
sample proportions.

The gate checks every stratum and metric using the existing group intervals.
For an otherwise passing study it then refits and evaluates each stratum
alone, using its own action coverage and evidence thresholds. A nonpassing
separate evaluation vetoes approval. It cannot introduce a new formal block.
This can add two streaming passes per stratum, or more with replication.
The configuration and sampling assumptions are described in the
[guide](GUIDE.md#confirm-a-rare-group-on-fresh-data).

## Decision counts and rollout stops

The service reconciles assignments and observed users, then exposures and
complete results, in each arm. Reports must cover every user and decision
in a closed observation window. Incomplete evidence prevents progression.
A pause sets the candidate share to zero, including for flag clients, and
persists across retries. Abort and restart after repair. An existing rollback
continues to take precedence. Previously completed rollouts keep their state.
Holdback monitoring labels reporting gaps as a mismatch unless harm is
already apparent.

Each arm and stage with at least 100 users also gets a diagnostic for
a mistaken observation window. Compare mean decisions per user to the
declared value. Pause when the absolute difference exceeds both one quarter
of the plan and four empirical standard errors. This operational tolerance
is separate from statistical proof. Even within tolerance, repeated
decisions require a per-decision check against the original policy limit.

For each stage and arm let D be the number of decisions and Y the metric
total for one independent user. The rate R is sum(Y) / sum(D). Use the
linearized user value R + (Y - R D) / mean(D). It has mean R and centered
sum of squares

    (sum(Y^2) - 2 R sum(Y D) + R^2 sum(D^2)) / mean(D)^2.

This removes the variation in totals caused purely by differences in use.
The additional check uses the original stage weighting, pooled variance
floor and asymptotic confidence sequence. It requires independent users,
representative complete windows and stable positive exposure means. Huge
individual leverage and very small samples remain limitations. Both the
original user test and this check must support completion. A completely
silent binary metric can reuse its conservative user-level lower bound only
if that bound clears the per-decision limit too.

For plans permitting repeated use, split the whole-history rollback error
budget equally between the two tests, retaining the existing late-harm
allocation. If only the original unsplit test detects harm, pause traffic.
For a plan declaring exactly one decision, the original test retains its
budget. Unexpected repeated-use evidence of harm pauses traffic. Pauses
are operational stops and do not assert statistically proven harm.
For repeated use, half of the existing late-harm allocation stays with
user totals. The other half is divided equally between per-decision tests
starting at stage boundaries and at the existing observation checkpoints.
Within each family, start k spends 1 / (k (k + 1)) of its share, divided
across metrics. Pruning checkpoints never renumbers them. The last stage
must also establish its own per-decision improvement before completion.
A recent failure cannot be offset by an earlier gain.

After completion each holdback period keeps its own error allocation.
The service divides the harm budget equally between user totals and
per-decision rates. A signal that meets only the original unsplit threshold
triggers a monitoring warning. An earlier good period cannot override
inconclusive repeated-use rates in the latest period. Monitoring alerts
operators without automatically changing the share of a completed rollout.

For n users and d exposures the smallest possible squared sum occurs when
the users have either floor(d/n) or ceil(d/n) decisions. The largest occurs
when all but one have one decision. Both bounds and parity are checked
with integers. Two-user reports have an exact discriminant check. After
subtracting a guaranteed common lower bound, up to 32 excess decisions
are checked by enumerating reachable squared sums with cached bitsets.
Larger inputs receive an additional bound from the maximum feasible
individual count. These necessary checks cannot establish the existence
of underlying records for every large aggregate.

The low-level `rollout.decide` primitive consumes per-unit totals only.
Use the service and the [reporting contract](INTEGRATION.md#6-roll-out-gradually)
for the additional checks. No component can discover assignments absent from
all input records or reliably reconcile duplicates without upstream IDs.

## Approval evidence

**Sparse binary outcomes.** Before approving, stress the lower bound for
adverse observations that may be absent. In a two-action log, the probability
of the alternative is one minus the recorded probability. For the gaining
side, bin the probability shift by powers of two of shift divided by logging
probability. Allocate minus log of the one-sided risk in hypothetical missed
events to the highest ratios first. Cap each bin's effect by its total
shift. Scale the allowance by outcome range and divide by log size. For
clustered logs inflate the number of missed events by observed weight
dependence, capped by the estimated busy customer's size. A lower bound
that no longer clears the limit withholds approval. No block is inferred
from this sensitivity check. Screen 4 requires fresh evaluation of older
approvals before a new rollout.

This stress case is a sensitivity diagnostic, with no universal coverage
guarantee. With more than two actions the unchosen probability is known
only in aggregate. A hidden reallocation among those alternatives may
remain undetectable. Preserve explicit group checks and collect fresh
randomized data where support is low.

**Local action support.** With three or more actions the gate also measures
each action within individual numeric features with 2 to 50 distinct
levels and within the existing segment partitions, including configured
crosses. For candidate mass M in a cell, observed overlap sums the smaller
of 1 and the importance weight over matching rows. A cell with zero
overlap or a shortfall above sqrt(2 M log(20)) needs effective support
of at least `min_events`, adjusted for repeated assignments. The fixed
diagnostic does not change with the candidate budget. If these sparse
cells account for more than `max_unsupported_mass` of candidate traffic
in any one partition, approval is withheld. Overlapping partitions are
never added together. This cannot identify latent groups, arbitrary
interactions or every continuous context. Declare important groups and
collect fresh randomized data before judging their safety.

In the development version, the aggregate single-action interval accounts for
two additional sources of uncertainty before checking either direction. The
estimate and jackknife standard error stay the same. Wider intervals can turn
an approval or a block into insufficient evidence.

**Amount tails.** When one value is a strict majority, count it exactly on the
second pass. Start with the observed range across the whole log. For a strict
majority of zeroes and two or more nonzero amounts, also stress the ratio of
the third moment to the second with exp(m + 2.5v). Here m and v are the
sample mean and variance of log absolute nonzero amounts. This ratio follows
from lognormal moments. Cap the extrapolation at the observed range divided
by the allocated one-sided risk a. Use the larger of the observed range and
the extrapolation. Pooling before candidate selection avoids estimating a
tail from just the two or three bills on the changed action.

Extend each exposed side of the existing score interval by this size times
the directional exposure times −log(a), divided by the decision count. The
factor −log(a) is the expected count for which a Poisson sample has probability
a of observing zero events. For positive costs use max(0, max(w) − 1) on
the lower gain bound. On the upper bound use max(0, 1 − min(w)) because an
overlooked bill for an action losing traffic makes the candidate look worse.
Reverse the roles for positive revenue or negative costs. With departures
in both directions, use the larger exposure on both sides. Preflight assumes
possible weights from zero to the reciprocal of the smallest propensity when
forecasting the lower bound. It cannot know the actual candidate weights.
Rescaled zero-or-constant rewards retain their binary treatment.

**Traffic concentration.** Estimate the effective customer count h from
all bucket sizes including empty buckets. For fewer than 400 effective
customers, floor h at two and multiply the existing t critical value by
sqrt(h / Q), where Q is the lower a/2 quantile of chi-squared with h − 1
degrees of freedom. This stresses the variance using its upper endpoint
relative to the maximum likelihood estimate for equally sized Gaussian units.
The reference is approximate for uneven customers. Apply it consistently to
preflight, the overall estimate and individual groups, using each group's
own traffic and allocated risk.

These are sensitivity calculations. The extrapolation cap and 400-customer
cutoff are engineering choices. Neither supplies a distribution-free confidence
guarantee. The reported confidence is the requested nominal level. A missing
tail, a multimodal distribution without a majority, or incorrect propensities
may defeat this protection. The amount adjustment applies only to overall
single-action effects. Pairwise, list and numeric-choice intervals are unchanged.
See [experiments](statistical-validation.md).

The following support checks still prevent approval after interval assessment.
For a new rollout the saved approval must carry the current screen version
(`approval_screen = 2`). Earlier reports remain accessible for audit.

1. For nonbinary single-action outcomes, count nonzero, non-usual amounts per
   action on rows where the logged action gains probability. Let w be candidate
   probability divided by logged propensity. Estimate traffic gained per action
   by summing positive w − 1 contributions. If actions below
   `evidence.min_events` (default 20) together account for more than 10% of that
   estimated gain, withhold approval. Zero observed gains cannot establish
   support. This is a diagnostic minimum, with no nominal error guarantee.
2. For clustered observations, including lists and numeric choices, divide
   the row count by the estimated number of rows belonging to a typical row's
   customer. This approximates the reciprocal sum of squared customer traffic
   shares. Below 30, withhold approval. The threshold follows the existing
   minimum for occupied buckets. Bucket collisions make this estimate noisy.
   Equal counts do not demonstrate independence.
3. For an optional [bounded cost](GUIDE.md#check-exposure-to-large-costs),
   assume independent decisions, honest probabilities, complete feedback,
   full support, cost C in [0,B] and logged probabilities at least p everywhere.
   Conditional on context, X = C(1 − w) has expectation equal to logged cost
   minus candidate cost. Its range is [B(1 − 1/p), B]. With n decisions and
   one-sided candidate budget a = alpha / candidate_budget, Hoeffding gives
   a lower bound mean(X) − (B/p) sqrt(log(1/a)/(2n)). Require this to exceed
   the policy limit as well as the ordinary doubly robust lower bound. Requiring
   both cannot increase the bounded test's false approval probability. This
   reasoning concerns the aggregate cost metric only. It does not validate
   the other estimates or the probability of falsely blocking a good model.

The first two checks are heuristics. The third depends on enforceable external
guarantees. Do not apply any as evidence that unseen losses are impossible.

## Known limits

- **Hidden groups under 0.5% of decisions.** If the old system never explored for a tiny group and
  its logged propensities hide that, the harm to them can go unnoticed. Decisions logged with
  propensity 1 are always caught. Log honest propensities.
- **Costs or revenue that are larger, or differ more, under a new action than elsewhere.** If that action was rarely
  logged, a lucky log shows none of its largest amounts, and little hints at them. In the eight cases measured, up to
  about 360 amounts were seen under the new action, and a model exactly at its limit was judged wrongly in 8% to 20% of
  5,000 logs instead of 5%: approved for costs, blocked for revenue. Log such an action more often before you judge it,
  or set a stricter limit for the metric.
  The report warns if the actions that the new model prefers have fewer than 500 amounts each and get more than a tenth
  of the changed decisions together (`src/hindsight/amounts.py`). An amount is a result other than 0 and other than the
  metric's most frequent one. In 300 logs of each case, the warning appeared in 100% of the logs of the eight bad
  cases, and also in 92.3% of the logs of 26 sound cases with costs, revenue or counts.
  The 500-amount warning remains advisory. The separate approval checks above
  address more severe gaps. These historical rates predate the checks.
  **Above 500 it is no all-clear.** With 1,000 and 2,000 amounts that differ this much, 6% to 10% of the verdicts were
  still wrong. A rule that looks at how uneven the amounts are was tried and dropped: the logs that mislead look even
  (`python benchmarks/rare_amounts.py --trials 300`).
- **Three equally large customers with opposite tastes.** If each makes 16% of the decisions, and gains or loses 10 points
  under the new model, a model near its limit was approved in 10.6% of 3,000 logs and blocked in 10.5%, almost as
  often as with 2.9.0. So few customers cannot show how much customers differ. Look at the largest ones by themselves,
  for example as named groups.
- **Harm to every second decision of a small group.** If the log rarely shows it, a model exactly at its limit is blocked
  in 6.8% of the logs instead of 5%. It is not approved more often than it should be.
- **A named group that is harmed by its limit or somewhat more** can still pass, if the log does not prove the harm, and
  a group above the coverage minimums but below 200 decisions can still be unjudged. Require explicit evidence for important groups. The 5% concern
  the average, not about each group. In 66.6% of 3,000 logs, a model passed
  although the smallest of five countries lost exactly all that was allowed. With two points more it was 6.3%.
- **Costs and revenue in a rollout.** The rule for harm that nobody has met yet works only for yes/no metrics, because an
  amount has no largest value. If 1 user in 1,000 causes a huge cost, a rollout can complete before one was seen.
- **A model that learned from the log that judges it.** It has fitted the luck of these rows, so they praise it. In 60
  simulated logs, a model that sells to 2.2 fewer customers in 100 was approved 52 times when it had learned from the
  whole log, and never when it learned from one half of the users and was judged on the other (one log of this kind is in
  `tests/test_same_log.py`). The evidence checks pass,
  because the log looks the same as for a model that really is good. Judge on decisions that the model did not learn from.
  `improve` does this by itself.
- **Unlogged causes.** If the old system used information that its propensities do not reflect, all
  estimators can be wrong together.
- **Feedback effects.** A candidate that changes user behaviour over time (fatigue, learning,
  competition for stock) is outside what one-step replay can measure.
- **The budget is a guard, not a lock.** Reordering or converting a log does not reset it, but dropping
  rows does. The half that `improve` holds out keeps
  the budget of its log. Logs judged with version 0.1 count afresh after the upgrade.
- **Slight harm that begins late in a rollout** still shows slowly, and the later it begins, the stronger the evidence
  must be. A fall in conversion from 5% to 4% after 20,000 users of the new model was found in 87% of simulated
  rollouts, after 36,000 more users.
- **A new model that cannot be reached** is noticed only through `hindsight route` or nginx with the settings in
  `kits/nginx`. A router inside your own service cannot tell, and the page then says so. nginx reports only failures,
  so a request counts as reached after 10 seconds of silence. A fallback that takes longer, after a slow upload, is
  still counted, but late. Visitors who give up while nginx is still trying to connect count as reached; with
  `hindsight route` they do not. If the current model answers
  up to 5% of the new one's requests, harm is understated by up to a twentieth. After a completed rollout, while some
  users keep the old model, these requests are counted for each router but change nothing.
- **Rollouts that run during the upgrade to these rules** get their first later start with their next results. For
  them the allowed error of false rollbacks can be up to a fifth larger, once.
- **Combinations of groups** are checked only with `pairs = true`, and never three columns at once.
- **Time order.** The freshness check trusts that the log is in time order. A change that began in
  the last few percent of the log is diluted.
- **Suggested models are simple.** They are linear per action, so they can miss gains that need a
  richer model (in one non-linear simulation they kept 26% of what was possible).
- **`hindsight check` forecasts for a model that picks at random.** One that moves many decisions to an action the log
  rarely shows can need more data than it says. It forecasts the bound only, not whether the other evidence checks will
  pass. For costs and for many decisions per user it asks for a little more than needed
  ([measured](#before-there-is-a-model)).
- **Rows without a user column.** Units then come from the row number, so another order of the same rows moves the
  interval a little. In 240 shuffled logs exactly at the limit, one verdict changed (also without a kept
  script).
- **Memory.** Rows are streamed, but decision ids are held to detect duplicates.

An approval means "safe enough to start a gradual rollout", not "skip the A/B test".

## Sources

- Dudik, Langford, Li (2011), *Doubly Robust Policy Evaluation and Learning*
- Swaminathan, Joachims (2015), *The Self-Normalized Estimator for Counterfactual Learning* and
  *Counterfactual Risk Minimization*
- Li et al. (2018), *Offline Evaluation of Ranking Policies with Click Models*
- Kallus, Zhou (2018), *Policy Evaluation and Optimization with Continuous Treatments*
- Waudby-Smith et al., *Time-uniform central limit theory and asymptotic confidence sequences*,
  arXiv 2103.06476
- Lindon, Malek, *Anytime-Valid Inference for Multinomial Count Data*, arXiv 2011.03567
- Saito et al. (2021), *Open Bandit Dataset and Pipeline*
