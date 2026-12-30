# Where the release gate can make a confident mistake

**AI-simulated pilot using synthetic data. This is not a real customer deployment.**

Before the approval checks, a candidate exactly at the cost limit passed on
64 of 256 logs (25%). The new gate withheld all 64. With three dominant customers
the reported interval covered the population effect on just 77.7% of logs. Treat these cases
as unsafe for unattended decisions. A large number of rows alone cannot establish
how much an unseen loss could cost or how new large customers will respond.

## Approval checks and paired replay

The [replay](../benchmarks/results/approval-replay.json) used seeds 71000000–71000255.
In the small-shift world only about ten nonzero bills supported the changed action.
All 256 logs now give insufficient evidence. Zero observed false approvals has a
two-sided 95% Wilson upper endpoint of 1.48% under this generator. The original
interval coverage remains 74.6%. For three dominant customers, 29 approvals
became refusals and 28 blocks remained. For rare but real savings, 255 approvals
and one refusal stayed unchanged. The earlier blanket warning rule withheld
all 255 true approvals.

In the [fresh 12-case run](../benchmarks/results/approval-holdout.json) with
seeds 93000000–93000255, small-shift approvals fell from 57 to zero, short-shop
approvals from 38 to zero and dominant-customer approvals from 22 to zero.
All 256 rare-saving cases passed. Unresolved errors include 28 approvals in 256
360-cost boundary logs, 44 blocks in 256 rare-revenue logs and 31 blocks in 256
dominant-customer logs. These checks address specific routes to approval.
They do not correct the underlying uncertainty model or guarantee performance
on a different distribution. See [assumptions and formulas](DESIGN.md#approval-evidence).

The JSON field `previous_approve` uses the corrected threshold and the ordinary
evidence checks on exactly the same estimates. `approval_withheld` counts lost
approvals. The older `withheld` and `screen_*` fields describe the rejected
blanket rule. Cases reuse seeds. Do not pool their rates.

### Final independent seed range

The [final run](../benchmarks/results/approval-final.json) used 256 logs per
case, seeds 94000000–94000255, after correcting the treatment of rescaled
binary outcomes. Each row gives counts. The first eight rows put the limit
exactly at the population effect. The other six test a zero threshold.

| Case | Previous approvals | Approve | Block | Insufficient | Interval covers truth |
|---|---:|---:|---:|---:|---:|
| Higher costs | 27 | 27 | 4 | 225 | 225 |
| 60 costs | 34 | 34 | 2 | 220 | 220 |
| 360 costs | 29 | 29 | 2 | 225 | 225 |
| Rare revenue | 0 | 0 | 40 | 216 | 215 |
| Short shop | 43 | 0 | 2 | 254 | 211 |
| Small shift | 51 | 0 | 1 | 255 | 203 |
| Dominant | 15 | 0 | 22 | 234 | 219 |
| Balanced | 23 | 23 | 11 | 222 | 222 |
| Benefit | 256 | 256 | 0 | 0 | 224 |
| Harm | 0 | 0 | 256 | 0 | 230 |
| Rare saving | 255 | 254 | 0 | 2 | 236 |
| Common saving | 256 | 256 | 0 | 0 | 224 |
| Small shift harm | 3 | 0 | 23 | 233 | 203 |
| Small shift saving | 196 | 0 | 0 | 256 | 254 |

With the same small-shift losses and a zero threshold the candidate is truly
harmful. The screen prevented three erroneous approvals. Only 23 logs
established harm. A refusal must never be interpreted as a successful release.
For the last row the new action incurs a cost 1% of the time with log standard
deviation 0.5. The gain is about 0.00431 units per decision. With only about
two bills expected on that action in the changed contexts, the rule withheld
all 196 previously valid approvals. This is a substantial loss of power.
Collect more randomized observations in those contexts. Do not lower the
evidence floor in response to an observed refusal. Even 360 amounts can leave
material tail risk. The ordinary interval cannot certify an unknown cost ceiling.

## Reproduce

From a development installation, run

```sh
python benchmarks/statistical_validation.py --trials 256 --seed 71000000 --workers 1 --case "small shift" --case dominant --case "rare saving" --json replay.json
python benchmarks/statistical_validation.py --trials 256 --seed 93000000 --workers 2 --json fresh.json
python benchmarks/statistical_validation.py --trials 256 --seed 94000000 --workers 1 --json final.json
python -m pytest tests/test_stress_truth.py
```

The runner now includes the two additional small-shift controls, so the fresh
command also generates those rows when repeated. The [historical baseline](../benchmarks/results/statistical-validation.json) includes
the package version, source fingerprint at save time, runtime and pointwise
95% Wilson intervals for each rate. Timing includes data generation, checks
and process startup in the first case. This was a shared Windows development
machine. Timings should not be used for production capacity planning.
The fingerprint covers top-level Python package modules at run time. It excludes
the generator and runner and predates later changes to reporting and storage.

## Paired group experiment

Run `python benchmarks/required_groups.py --trials 64 --json groups.json`.
The [paired results](../benchmarks/results/required-groups.json) use 20,000
independent decisions per seed, 81000000 to 81000063, with the same logs for
both policies. The conversion floor is −2 points. Context integration over
400,000 draws estimates +5.07 points for the beneficial policy and −4.92
for the harmful one in the selected group. Membership is random. Cases reuse
seeds. These scenarios measure a decision tradeoff, not boundary calibration.

| Share | Group effect | Default | Required |
|---|---|---|---|
| 0.5% | Beneficial | 64 approvals | 64 refusals |
| 0.5% | Harmful | 64 approvals | 64 refusals |
| 12% | Beneficial | 64 approvals | 64 approvals |
| 12% | Harmful | 63 blocks, 1 refusal | 63 blocks, 1 refusal |

With roughly 100 observations, the smaller group fell below 500 decisions.
Requiring evidence prevented all observed approvals with hidden group harm
and withheld just as many beneficial ones. Zero approvals in 64 trials still
allows a rate up to about 5.7% by a two-sided 95% Wilson interval. Overall
metric estimates matched exactly in every pair. A required group can still
pass on misleading data or a miscalibrated interval.

## Historical baseline design and results

Each case has 256 independent synthetic logs using seeds 71000000 through 71000255.
Cases share seed numbers, so do not pool results. Development used seeds 900000
through 900127 and previously published stress runs. Evaluation seeds are fresh
but the difficult scenarios were selected deliberately. Reserve new seeds for
any future tuning. All logged actions have known positive probabilities.
Outcomes are complete. The same records feed the gate, a direct IPS calculation
checked to numerical tolerance, and an experimental refusal rule.

The estimand is the expected improvement per decision relative to the randomized
logging policy, with lower costs counted as better. One fixed candidate, one
metric, no groups, one evaluation per log. For approval the null is that improvement
is at or below the threshold. For blocking the null is that improvement is at or
above it. Each directional error target is 5%. At equality **both** are errors.
The doubly robust (DR) interval targets 90% coverage. Coverage counts every log,
even when evidence checks prevent a verdict. A refusal means insufficient evidence.

At 5%, simulation standard error is about 1.36 percentage points. This run
can identify large failures. Resolving a one-point difference would require
substantially more logs. As a conservative diagnostic, compare the one-sided
exact binomial tail under 5% against 0.05/16 for eight boundary cases and two
directions. This analysis does not certify any scenario as safe.

## Results

Rates are percentages. DR is the mean estimate. Users are distinct per log.
The first eight rows set the threshold to the true effect. The last four use
zero, so approval is power on benefit and savings, and blocking is power on harm.
The opposite verdict is an error. Power at the boundary is inapplicable.

| Case | Rows | Users | Truth | DR | Approve | Block | Refuse | Coverage | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Higher costs | 20000 | 20000 | -0.087618 | -0.083585 | 7.8 | 0.0 | 92.2 | 92.2 | 34.91 |
| 60 costs | 20000 | 20000 | -0.052594 | -0.050018 | 12.1 | 0.4 | 87.5 | 87.5 | 6.81 |
| 360 costs | 40000 | 40000 | -0.050161 | -0.052618 | 9.0 | 1.2 | 89.8 | 89.8 | 12.78 |
| Rare revenue | 20000 | 20000 | 0.042521 | 0.033497 | 0.0 | 18.0 | 82.0 | 82.0 | 9.46 |
| Short shop | 10000 | 10000 | -0.002117 | -0.002220 | 15.6 | 1.2 | 83.2 | 82.8 | 10.11 |
| Small shift | 40000 | 40000 | -0.009249 | -0.008458 | 25.0 | 0.0 | 75.0 | 74.6 | 11.53 |
| Dominant | 20000 | 300 | 0.000668 | 0.000487 | 11.3 | 10.9 | 77.7 | 77.7 | 7.15 |
| Balanced | 20000 | 300 | 0.000000 | 0.000344 | 5.9 | 5.5 | 88.7 | 88.7 | 7.42 |
| Benefit | 10000 | 10000 | 0.020000 | 0.020147 | 99.6 | 0.0 | 0.4 | 91.0 | 5.26 |
| Harm | 10000 | 10000 | -0.020000 | -0.020083 | 0.0 | 99.6 | 0.4 | 89.5 | 4.53 |
| Rare saving | 20000 | 20000 | 0.030595 | 0.030444 | 99.6 | 0.0 | 0.4 | 94.5 | 7.07 |
| Common saving | 10000 | 10000 | 0.056657 | 0.056313 | 99.6 | 0.0 | 0.4 | 87.9 | 7.80 |

The multiple-test diagnostic flagged false approvals for 60 costs, short shop,
small shift and dominant customers, plus false blocks for revenue and dominant
customers. Higher costs, 360 costs and balanced users remain inconclusive here.
The [earlier 5,000-log run](../benchmarks/results/stress-5000.json) provides
more precision on the monetary examples.

### Correcting the customer benchmark

The [generator](../benchmarks/stress.py) draws a baseline probability near
0.2 and adds a symmetric preference for the candidate action. Clipping to
the probability range removes more losses than gains. The old benchmark set
the expected difference to zero. The corrected target integrates the expected
lower overshoot minus the upper overshoot over the baseline distribution,
weighted by traffic share and the 70% of decisions that change. Three customers
each receive 16% of traffic and have preferences of plus or minus 0.1. The other
297 have normal preferences with standard deviation 0.1. The population is
redrawn for each log. The balanced control also changes the baseline to 0.5,
so the difference between cases does not isolate concentration alone.

The original zero threshold gave 30 approvals and 27 blocks on these same
dominant-customer logs. The corrected threshold gives 29 and 28. Other rows
were unchanged. The [historical customer run](../benchmarks/results/stress-large.json)
used zero. This correction improves the benchmark and leaves production inference
unchanged. Large errors persist after the correction.

### Why a blanket refusal fails

In the small shift case only 10% of decisions change policy. In those contexts
the preferred action was logged 5% of the time and incurs costs 5% of the time,
about ten observations per log. Its log-cost standard deviation rises from
0.5 to 1.5. Missing extreme costs makes both the estimated loss and its reported
uncertainty too small. The reverse risk arises with rare revenue. The short shop
case uses five actions with context-dependent probabilities and fourfold cost
on the rare action. The 60 and 360 labels refer to expected amounts observed
on the preferred action.

The experimental rule withheld verdicts on any few-amounts warning or when
clustered decisions divided by the estimated size of the average decision's
customer fell below 30. That cutoff is exploratory. It withheld every verdict
in the six monetary boundary cases and the dominant case. It also erased all
255 correct approvals on rare savings, far exceeding even a five-point loss
in power. Other controls and balanced users were unchanged. We rejected this
rule for default use. It would also suppress clear blocks.

Review amounts on the actions and contexts that change, collect additional
randomized observations where feasible, and examine results with dominant
customers individually excluded. For risks without defensible magnitude
bounds, require independent evidence before authorizing a rollout. These
simulations do not establish robustness to missing outcomes, incorrect
propensities, adaptive candidate selection, drift or hidden unsupported actions.
