# Request for a statistical review

For a statistician who knows causal inference or A/B testing. No statistician has reviewed Hindsight yet, and no company
uses it. Please try to break it.

## The method

An old system chose action *a* in situation *x* with a logged probability *p*, and we saw the result. A new model would
choose *a* with probability *c(a|x)*. Would it be better, or at least not worse than an agreed limit?

1. Each decision gets the weight *w = c(a|x) / p*.
2. A doubly robust estimate gives the average improvement over the old system. The outcome model is a ridge regression
   for each action, cross-fitted over five folds. All decisions of one user are in the same fold.
3. Users are hashed into 200 buckets. A delete-one-bucket jackknife gives the standard error *se*.
4. One-sided bounds decide, for each metric. The usual bound is `z · se` away from the estimate. Ours is the distance
   *d* that solves `d² = z² (se² + slope · d)`, plus a small term for very few events. *z* is a t quantile.
5. **Approve** if the lower bound of every metric is above its limit. **Block** if an upper bound is below its limit, or
   if a named group is harmed. Otherwise, or if a check of the log fails: **not enough evidence**.

The reason for step 4: a log that by luck holds few failures makes the model look good and its *se* look small, both at
once. The details are in [DESIGN.md](../DESIGN.md#uncertainty).

## What we promise

| Mistake | How often, at most | Rests on |
|---|---|---|
| A model at or beyond a limit is approved | About α = 5% for all candidates of one log together. Each gets α / `candidate_budget`, and the budget is 3 by default | An approximation, checked by [simulations](../../benchmarks/results) |
| A sound model is blocked | The same, but **for each metric**, so with several metrics it adds up | The same |
| A group is wrongly called harmed | The same, shared over all judged groups and metrics (Bonferroni) | The same |
| A gradual rollout is wrongly rolled back, or wrongly completed | About 5% each, however often one looks | An asymptotic confidence sequence, and [simulations](../DESIGN.md#during-the-rollout) |

**We know where the first two rows fail.** If costs or revenue are larger, or vary more, under an action that the log
rarely shows, verdicts in our simulations were wrong far more often than 5%: approved for costs, blocked for revenue.
Yes/no results failed too, until 2.10.0: with harm only where the log rarely showed the new action, and with a few very
large customers. Testers found that, not we. Two such cases are still wrong too often, and there may be more. The
measured rates are under [Known limits](../DESIGN.md#known-limits).

The conditions: the logged probabilities are the ones really used. Every action the new model may take had a chance in
the log. Users do not influence each other. Nobody gets around the budget. The future resembles the log. An approval
only means "safe enough to start a small rollout". The same list names more limits.

## The five weakest assumptions

**1. The bound in `skew.py`.** This is the newest and least proven part: an approximation, not a proof. Across logs, the
squared error should fall by *third cumulant / second cumulant* for each unit that the estimate is too good. We take
the larger of two guesses. One multiplies three factors: skew of the weights, skew of the outcomes, and clumping within
users. The other measures the ratio directly, as if the log had missed −log(α) results at its largest weight. Both
come from the same log whose luck is the problem, so amounts that it never showed are missing: that is the failure with
costs and revenue above. The outcome factor uses raw outcomes, the estimate residuals. *Code:*
[`skew.py`](../../src/hindsight/skew.py), `margin`, `outcome_skew`, `clumping`, `Skew.slopes` and, for very large
customers, `freedom`; for comparing two models, `between`.

**2. The logged probabilities are true.** Checks compare them with how often actions were taken, and test whether the
weights average 1. They ignore small gaps on purpose, and cannot see a cause that nobody logged. *Code:*
[`engine.py`](../../src/hindsight/engine.py), `_calibration`; [`gate.py`](../../src/hindsight/gate.py),
`_evidence_checks`; the tolerances are in [`config.py`](../../src/hindsight/config.py), `Evidence`.

**3. Users are independent, and the outcome model counts as fixed.** The jackknife does not refit the regression. Users
who share a household, a stock of goods or a busy day are treated as independent. *Code:*
[`engine.py`](../../src/hindsight/engine.py), `estimate`, `_jackknife` and `_RewardModel`.

**4. Ranked lists and prices need an assumption that no log can test.** For lists: the result at one position does not
depend on the other items. For prices: results change smoothly with the price. In our simulations of a broken assumption
the gate was [almost always confidently wrong](../CASE-STUDY.md#what-it-cannot-tell-you), so a person must accept the
assumption in the policy. *Code:* [`slates.py`](../../src/hindsight/slates.py), `judge_slates`;
[`continuous.py`](../../src/hindsight/continuous.py), `kernel_weights` and `bandwidth_for`;
[`weighted.py`](../../src/hindsight/weighted.py), `Accumulator`.

**5. The rollout bound is asymptotic, but used from 100 users in each group on.** It is weakest when events are rare. A
rollback needs no minimum number of events. *Code:* [`rollout.py`](../../src/hindsight/rollout.py), `_sequence`,
`judge_metrics` and `_late_harm`.

## What we most want to know, the first above all

1. Is the slope in `skew.py` a sound approximation, and is multiplying three separate factors defensible? Can the known
   failure be repaired, or at least noticed from the log? Which other case is missing from `CASES` in
   [`stress.py`](../../benchmarks/stress.py)?
2. For other costs with a few huge values the bound is stricter than it needs to be, so good models are refused
   ([tables](../DESIGN.md#uncertainty)). A milder bound that we tried broke the 5%. Is there a known method that does not?
3. Is it right to treat the cross-fitted regression as fixed, also when an action was rarely taken?
4. Do the later starting points of a rollout (`_late_harm`) really keep the total error below α?
5. Is the promise itself put well? What would you need to see before you trusted "at most about 5%"?

## Run the simulations again (Python 3.11 or newer)

```
git clone https://github.com/hamizmohd/Hindsight
cd Hindsight
python -m pip install -e .
python benchmarks/stress.py --trials 300 --workers 4
python benchmarks/calibration.py --trials 400 --workers 4
```

Together they take about 10 to 25 minutes, scaled up from small runs on one laptop. For a reliable answer to one case,
use `--trials 5000` and its name, as in `--only "yes/no, rare"`. Saved results with seeds are in
[`benchmarks/results/`](../../benchmarks/results).

## How to answer

[Open an issue](https://github.com/hamizmohd/Hindsight/issues/new/choose), as short as you like. "Assumption 1 fails
when …" is enough. We name you only if you want that.
