# Does it work?

Every number here comes from a script in [benchmarks/](../benchmarks). The [case study](CASE-STUDY.md) names the script
for each and has the details, including what went wrong on the way.

## On a real shop

ZOZOTOWN, a fashion site, ran two recommendation policies side by side and published the logs. The table is in the
[README](../README.md#one-example): in all three campaigns the real improvement fell inside the predicted interval. The
probabilities of the policy that was judged were rebuilt from its own display log, by the hour before each decision. So
this shows that the method works, and not that such a rebuilt log is as good as logged probabilities.

In the opposite direction, with up to 12.4 million decisions, the estimates were also within 1.6 standard errors of the
truth, but the gate gave no verdict: some items were shown 5% to 36% less often than the logged probabilities said.

This test and the email experiment below were measured with version 2.10.0 and one candidate per log. No verdict differs
from 2.8.0, but the intervals are wider. In the opposite direction they now reach far above zero, because the log rarely
shows some items. Even with correct probabilities, Hindsight would not call the random policy worse there now; 2.8.0
would have.

## On a real email experiment

64,000 customers were randomly sent one of two emails or none. For six different targeting rules, Hindsight saw half of
the customers and predicted the visit rate of the other half, 25 times each. 88% of the results fell inside the 90%
range. Emailing nobody: 10.6% predicted, 10.6% happened. Emailing by past purchases: 18.4% predicted, 18.5% happened.

## On simulations with known answers

2,000 trials each, 10,000 decisions, 5% error rate requested, one candidate per log (`candidate_budget = 1`):

| Situation | Approve | Block | Refuse |
|---|---|---|---|
| Exactly on the limit (should approve at most 5%) | 4.8% | 4.8% | 90.5% |
| Same, 10 decisions per user | 4.0% | 4.9% | 91.1% |
| Same, policies overlap weakly | 4.2% | 3.4% | 92.5% |
| Clearly better | 99.7% | 0% | 0.3% |
| Clearly worse | 0% | 99.5% | 0.5% |
| Policies barely overlap | 0% | 0% | 100% |
| Log recorded wrong probabilities | 0% | 0% | 100% |

By default the 5% are shared over three candidates. A model exactly on the limit is then approved in 1.2% to 1.5% of
these logs, and a clearly better one still in 99.7%.

Rare failures, a few huge costs, small groups and ranked lists are harder. In all, 98 cases were tried with the model
exactly on the limit. In 90 of them, wrong approvals were not more frequent than 5%, beyond what chance explains. The
other eight have costs or revenue that are larger, or differ more, under a rarely logged action than elsewhere: there,
8% to 20% of the verdicts were wrong. Testers later found harder cases with yes/no results, which 2.9.0 approved in up
to 28.7% of the logs. 2.10.0 repairs nearly all of them. Some sound models need more data, above all when a few costs
are huge. [DESIGN.md](DESIGN.md#uncertainty) has both sides in numbers, and every result is saved in
[benchmarks/results/](../benchmarks/results).

## Against textbook methods

2,000 trials. A 90% interval should hold the truth 90% of the time:

| Decisions per user | Hindsight | IPS | SNIPS | Doubly robust |
|---|---|---|---|---|
| 1 | 89.6% | 89.5% | 88.8% | 89.1% |
| 10 | 90.8% | 87.2% | 87.8% | 88.0% |
| 30 | 89.8% | 82.4% | 82.8% | 82.5% |

The textbook versions were written for this comparison and treat every row as independent. That is
the usual shortcut, and it becomes overconfident when users return.

## Under load

On one Windows laptop: 3 million decisions judged in about 14 seconds with up to 650 MB of memory; 40 clients at once
with no failed request; about 8 minutes of steady traffic with flat memory; the server killed 20 times mid-work with no
acknowledged result lost and none counted twice. These come from single runs of an older version. Your computer will give
other numbers (`python benchmarks/scale.py size`, `crowd` and `crash`).

## What this does not show

These are public data, simulations and one laptop. No company uses Hindsight yet.
[DESIGN.md](DESIGN.md#known-limits) lists every known limit.
