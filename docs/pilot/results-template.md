# Results of a trial

Copy this page for your [four-week trial](pilot-guide.md). Fill in the first part **before** the first verdict. After
that, the rules on this page do not change any more.

## Before the trial

| | |
|---|---|
| Date | |
| Hindsight version, and the day you installed it | |
| Main metric, and its limit | |
| Other metrics, and their limits | |
| Named groups, and their limits | |
| Models that will be judged, all of them | |
| Who runs Hindsight, and who knows the A/B results | |

List every model now. A model that is left out later, for whatever reason, stays in the table with that reason.

## The table

One row per model. Effects are per decision, and positive is always better. Copy the prediction exactly as Hindsight
prints it. Write the columns up to "Predicted" before anyone who runs Hindsight sees the A/B result.

| Model | Verdict, and date | Predicted effect [interval] | Real effect [95% interval] | A/B result | Agreed |
|---|---|---|---|---|---|
| | | | | | |
| | | | | | |

The effects are those of the main metric. If the reason for a verdict was another metric or a group, add a row for it
below its model.

## What "agreed" means

**Step 1. Read the A/B test by the same limits.**

| A/B result | When |
|---|---|
| **Met** | For every metric, the whole 95% interval is above the limit |
| **Missed** | For at least one metric, the whole interval is below its limit. For a named group: the whole 99% interval is below the limit of that group, since many groups are looked at |
| **Unclear** | Everything else |

**Step 2. Does the prediction fit?** Only for the main metric. Take the difference between the predicted and the real
effect. Take the two half-widths that face each other: from the higher effect down to the lower end of its interval, and
from the lower effect up to the upper end of its interval. The prediction fits if

```
difference <= square root of (half-width 1 squared + half-width 2 squared)
```

An invented example: predicted +0.010 [+0.004, +0.017], real +0.006 [+0.001, +0.011]. The difference is 0.004. The
half-widths are 0.010 − 0.004 = 0.006 and 0.011 − 0.006 = 0.005. The square root is 0.0078, so the prediction fits.

**Step 3. Take the first line that applies.**

| Hindsight | A/B test | Agreed |
|---|---|---|
| Not enough evidence | any | **No answer** |
| Approve | Missed | **No**, a wrong approval |
| Block | Met | **No**, a wrong block |
| Approve or Block | any, but the prediction does not fit | **No** |
| Approve | Met | **Yes** |
| Block | Missed | **Yes** |
| Approve or Block | Unclear | **Cannot tell** |

There is no "almost". A good explanation goes into the notes and does not change the word.

## The count

| Yes | No, wrong approval | No, wrong block | No, did not fit | Cannot tell | No answer | Models in all |
|---|---|---|---|---|---|---|
| | | | | | | |

Always report all seven numbers. "It agreed in 3 of 3" is not honest if four other models got no answer.

## What these numbers cannot show

**A handful of models cannot prove a 5% error rate.** That rate is about models that should not be approved. Suppose you
had five of them, and Hindsight approved none. That would still fit a true error rate of up to 45%, because
0.55 × 0.55 × 0.55 × 0.55 × 0.55 is about 5%. To show with the same confidence that the rate is below 5%, you would need
59 such models, and not one wrong approval. Most teams do not have that many in years.

A trial can show something else: gross faults, wrong logs, and whether the tool is any use to you. The error rates rest
on [simulations](../EVIDENCE.md), where the true answer is known.

An A/B test can be wrong as well. Even if everything works as promised, a prediction can fail to fit in up to about one
of 20 models. If your log is also the old-system group of the A/B test, both sides share data. Then a fit means a little
less.

## Notes

What was different from the plan, and what you think caused each "No".
