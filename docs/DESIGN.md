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

## Uncertainty

Decisions by one user are correlated, so users are hashed into 200 buckets and the standard error
comes from a delete-one-bucket jackknife. Folds are made of whole buckets, so no user is split
between fitting and scoring. The jackknife treats the fitted `q` as fixed.

A metric passes when its one-sided lower bound beats `min_improvement`. Every metric must pass, so
having several metrics does not inflate false approvals.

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

## Who is helped or hurt

`[segments]` names text columns such as `device`. The effect in each group is a ratio of bucket sums
with the same jackknife. A group blocks the release only if its whole interval lies below
`segment_min_improvement`. The error rate is shared over every judged group and metric (Bonferroni),
so checking 50 groups does not produce false blocks. Small groups are shown but never judged, and
the report says how many were left out: silence would read as "every group is fine".

## How wrong could the logged probabilities be?

Suppose each true probability differs from the logged one by at most a factor *G*. The worst and best
self-normalised estimates under that assumption are solved exactly, and the report gives the *G* at
which the primary requirement stops being met. It covers wrong logging, not sampling noise.

## Several candidates on one log

Candidates judged on the same decisions share most of their noise. `hindsight compare` works on the
differences per bucket, so it can separate two models whose own intervals overlap. All pairs share
the error rate, and each candidate uses one slot of the budget. The recommendation goes to the best
guaranteed improvement (the lower bound), not the best estimate.

## Suggesting a better model

`hindsight improve` splits users in two halves. On the first it learns a softmax policy that
maximises a pessimistic estimate: the doubly robust value minus a penalty for uncertainty and for
each guardrail. The result is mixed with the live policy so it stays inside what the log can judge.
The normal gate then judges it on the second half, which the learner never saw. "No safe improvement
found" is a normal answer. The first half is never presented as evidence.
The budget and rules of the original log apply, so learning from a log does not make it new.

## Ranked lists and numbers

| `choice.kind` | Estimator | Assumption the log cannot test |
|---|---|---|
| `list`, outcome per position | item-position weights | the outcome at one position does not depend on the other items shown |
| `list`, one outcome per list | full-list weights | none beyond correct propensities, but it needs much more data |
| `number` | kernel-smoothed weights | outcomes change smoothly with the number, without a jump near the chosen values |

If one of these assumptions is false, the verdict can be confidently wrong, and simulations confirm
that no check notices. So the policy must state `accept_assumption = true`, and every report prints
the assumption next to the verdict.

## During the rollout

The candidate gets 1%, then 5%, 25% and 50% of traffic. People look at rollouts all the time, and a
normal significance test repeated many times will eventually raise a false alarm. Hindsight uses an
asymptotic confidence sequence instead: an interval that stays valid however often you look. It also
tests that traffic really is split as planned, with a sequential multinomial test.

Limits in the policy are per decision. Live results are totals per user (or whatever `cluster` names), so
the plan must state `decisions_per_unit`, and the limits are multiplied by it. Once the split was
wrong, the rollout can no longer advance or complete, because the bad units stay in the totals.

Harm beyond the limit rolls back at once, and that is final. Moving up a stage always needs a person
or your own automation to ask for it.

## The audit trail

Every event stores a hash of itself and of the event before it. `hindsight audit verify` finds edits,
insertions and deletions, and also compares saved verdicts, reports, keys and rollouts with what the
events recorded. Rollout totals are recalculated from the recorded observations. It cannot detect
someone who rewrites the whole database consistently: for that, copy the latest hash somewhere else.

## Known limits

- **Hidden groups under 0.5% of decisions.** If the old system never explored for a tiny group and
  its logged propensities hide that, the harm to them can go unnoticed. Decisions logged with
  propensity 1 are always caught. Log honest propensities.
- **Unlogged causes.** If the old system used information that its propensities do not reflect, all
  estimators can be wrong together.
- **Feedback effects.** A candidate that changes user behaviour over time (fatigue, learning,
  competition for stock) is outside what one-step replay can measure.
- **The budget is a guard, not a lock.** Reordering or converting a log does not reset it, but dropping
  rows does. The half that `improve` holds out keeps
  the budget of its log. Logs judged with version 0.1 count afresh after the upgrade.
- **Combinations of groups.** Tablet users and German users are checked; German tablet users are not.
- **Time order.** The freshness check trusts that the log is in time order. A change that began in
  the last few percent of the log is diluted.
- **Suggested models are simple.** They are linear per action, so they can miss gains that need a
  richer model (in one non-linear simulation they kept 26% of what was possible).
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
