# Case study: can a log predict a launch?

## The problem

A shop wants to replace the model that picks offers. The usual options are to trust an offline score,
which says little about money, or to run an A/B test, which shows a possibly bad model to customers
for weeks. The log of past decisions holds a third answer, if it is read carefully.

The naive reading is wrong. The log only shows what happened after the *old* model's choices, so
averaging it answers the wrong question. Reweighting each decision by how much more often the new
model would have made it fixes that, but introduces new ways to be confidently wrong: too little
overlap, returning users, wrong probabilities, outdated logs, and trying many models until one passes.

Hindsight is built around the second half of that sentence. The estimator is textbook material. The
work went into knowing when not to answer.

Tests 1 and 2 were measured again with version 2.10.0, with one candidate per log. No verdict changed.

## Test 1: a fashion site's own logs

ZOZOTOWN ran two recommendation policies side by side for a week and published the logs: one random, one
learned. That gives a rare chance to check a prediction. Hindsight read only the random policy's log,
predicted the learned policy's click rate, and the published data then showed what really happened:

| Campaign | Random policy | Predicted | What really happened | Verdict |
|---|---|---|---|---|
| Men | 0.51% | 0.64% | 0.68% | Approve |
| Women | 0.48% | 0.67% | 0.64% | Approve |
| All | 0.35% | 0.50% | 0.50% | Approve |

The real improvement fell inside the predicted interval in all three campaigns.

The opposite direction is more interesting. Predicting the random policy from the learned one's log, with
up to 12.4 million decisions, was also accurate (at most 1.6 standard errors off). Yet the gate refused all
three times, because some items had been shown 5% to 36% less often than their logged probabilities said.
Without knowing the true answer, nobody could have told that those estimates were fine. Refusing cost an
answer here; in general it is what keeps a logging bug from becoming a launch.

## Test 2: an email experiment

In a public experiment 64,000 customers were randomly sent a men's email, a women's email or nothing.
Because assignment was random, the true result of any targeting rule can be measured on customers the
estimate never saw. Six rules, 25 random halves each:

| Rule | Predicted visit rate | Happened |
|---|---|---|
| Email nobody | 10.58% | 10.64% |
| Everyone gets the men's email | 18.26% | 18.29% |
| Match past purchases | 18.40% | 18.45% |

Across all rules 88% of results fell inside the 90% range, and "email nobody" was blocked 25 times
out of 25.

## Test 3: known answers

Simulation is the only place where the truth is exact, so it is where error rates are checked. With a
candidate placed exactly on the limit, the gate should approve at most 5% of the time. Over 2,000
trials it approved 4.8%, or 4.0% with ten decisions per user. By default the error is shared over three
candidates, and then it approved 1.2%.

Then came the search for situations where this fails: rare failures, a few huge costs, users with many
decisions, small groups, ranked lists. Version 2.8.0 broke its promise in many of them, by up to 33%
instead of 5%, because a lucky log hides its own uncertainty. After the fix, 98 cases were measured
with 2,000 to 5,000 logs each. In 90 of them, no unsound approval rate was above 5% by more than chance.
The other eight have costs or revenue that are larger, or differ more, under a rarely logged action than
elsewhere. There, 8% to 20% were approved wrongly for costs, and up to 16% blocked wrongly for revenue.
They are listed as a [known limit](DESIGN.md#known-limits).

Those cases missed something. Later, testers found models with yes/no results that 2.9.0 approved too often: up to 28.7%
if the harm was in a small group that rarely got the new action, and up to 12.2% with a few very large customers.
Version 2.10.0 repairs nearly all of these cases, and what is still wrong is listed at the same place.

Treating rows as independent is the common shortcut. With 30 decisions per user, textbook intervals
that claim 90% held the truth only 82–83% of the time. Hindsight's held it 89.8%.

## What went wrong on the way

These shaped the product more than the parts that worked.

- **Future information leaked in.** The fashion site's probabilities had to be rebuilt from how often
  each item was shown. The first version used the same hour, which includes what happened next, and
  overstated the women's result by three standard errors. It now uses the previous hour only.
- **Two stray values fooled a safety check.** "Was this metric recorded at all?" compared values with
  the minimum and maximum. A dead metric with two odd values passed. The check now looks for the most
  common value.
- **Live limits were in the wrong unit.** Limits are per decision, live results per user. For users
  with five decisions, a model could miss its target five-fold and still pass. The plan must now say
  how many decisions a user makes.
- **An alarm could fade.** If traffic was split wrongly early on, enough clean data later hid it. The
  alarm now stays.
- **Reordering a file reset the retry limit.** A log is now recognised by its decisions in any order.

Expert review found the last four after the test suite was already green. Each now has a test that
failed before the fix, in [tests/test_review_fixes.py](../tests/test_review_fixes.py).

## What it cannot tell you

If prices or ranked lists break the stated assumption, the verdict can be confidently wrong: in
simulations with a broken assumption the gate approved wrongly 99.6% of the time and no check noticed.
That is why such policies must accept the assumption in writing, and why the report repeats it.
Learned suggestions are simple models. They kept 65% of the possible gain when the truth was linear
and 26% when it was not. And one-step replay cannot see fatigue or other slow effects.

An approval is a reason to start a small rollout. It is not a replacement for one.

## Reproduce it

| Claim | Script in `benchmarks/` |
|---|---|
| Fashion site | `open_bandit.py` (free 413 MB dataset) |
| Email experiment | `email_experiment.py` (free dataset) |
| Error rates | `calibration.py --trials 2000` |
| Hard situations, one by one | `stress.py --trials 2000` |
| Rare failures, small groups | `rare_harm.py` |
| Textbook comparison | `textbook_comparison.py --trials 2000` |
| Lists and prices, suggestions, drift, rollouts | `choices_calibration.py`, `improve_calibration.py`, `drift_calibration.py`, `rollout_calibration.py` |
| Size, load and crashes | `scale.py size`, `crowd`, `crash` |
