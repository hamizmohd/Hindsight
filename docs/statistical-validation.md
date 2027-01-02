# Where the release gate can make a confident mistake

**AI-simulated pilot using synthetic data. This is not a real customer deployment.**

## Four follow-up checks

The [paired results](../benchmarks/results/four-problems.json) compare main
at `912e081` with the revised guards. The [generator](../benchmarks/four_problems.py)
uses identical draws for each comparison. Run once on the baseline with
`--json baseline.json` and again on the revised package with
`--reference baseline.json --json validation.json`.

Each cell shows approvals out of 128 synthetic logs before and after the
change. The rare group has 500 of 50,000 rows and only one expected example
of the target action in the sparse cases.

| Scenario | Three actions | Five actions |
| --- | --- | --- |
| Harm, binary feature | 19 → 0 | 33 → 0 |
| Harm, three feature values | 44 → 0 | 50 → 0 |
| At the policy limit, binary feature | 25 → 0 | 35 → 0 |
| Safe but sparse, binary feature | 24 → 0 | 29 → 0 |
| Well-supported benefit, each encoding | 128 → 128 | 128 → 128 |

All withheld cases returned insufficient evidence. This costs approvals
even when the sparse action is safe. Collect more observations in that
group before retrying. Encodings reuse draws and should be read separately.
Zero approvals in 128 trials still has a 95% Wilson upper bound of 2.91%.
The screen covers declared groups and numeric features with 2–50 levels.
Unrecorded groups and arbitrary interactions can escape this check.

With a synthetic prior approval and one subsequent batch, all 48 harmful
late stages changed from completion to rollback. All 48 harmful holdbacks
changed from good to aged. The corresponding beneficial cases retained
48 completions and 48 good ratings. For 100 users and 150 decisions,
squared counts of 226 and 248 now fail validation. Both versions accept
250 and 252. The integer checks can still miss gaps for large totals.

## Six failure scenarios

The [paired study](../benchmarks/results/six-problems.json) compares the
archived 2.10.2 package with the development code on identical synthetic
draws. Both carry the same version until release. The JSON records distinct
source fingerprints. This independent reconstruction uses explicit
assumptions because the original six-case report did not include its scripts.

### Offline approval

At exact equality the candidate must not be treated as having established
an improvement. Each row uses 256 logs, one candidate and one-sided alpha
0.05. The first two experiments draw 50,000 decisions including 500 from
the affected group. The third draws one action for each of 400 customers
and observes 100 decisions per customer. Five customers carry all the harm.
The logging chance of the proposed action is 25% for the customer study.

| Population | Previous approvals | New approvals |
|---|---:|---:|
| Renewal at limit, 2% exploration in group | 61 | 0 |
| Failures at limit, 0.2% exploration in group | 32 | 0 |
| Five customers at limit | 56 | 0 |
| Same three populations with no harm, respectively | 210, 26, 256 | 0, 0, 0 |
| Ordinary benefit | 254 | 254 |
| Customer benefit | 255 | 182 |

All refusals in the sparse cases were inconclusive. The pointwise 95% Wilson
upper endpoint for zero approvals in 256 trials is 1.48%. These observations
cannot prove a universal error bound. The cost is substantial when there
is little independent evidence. Preserve the refusal and plan a separate
study before collecting new data.

The [fresh power controls](../benchmarks/results/sparse-recovery.json)
keep the same group proportions, logging probabilities, zero treatment
effects and limits. All 16 renewal trials at 400,000 decisions and all 16
customer trials with 4,000 independent customers passed. The 0.2% action
remained inconclusive in 16 of 16 trials at one million decisions. A separate
exploratory follow-up with two million fresh decisions per trial passed
16 of 16. The follow-up size was chosen after seeing the first result.
These are illustrations of power, not universal sample requirements.
Run `python benchmarks/sparse_recovery.py --json recovery.json`.

### Live decisions

Each row uses 128 trials at one prespecified look with a 50/50 split.
The busy-customer study has 200,000 users. The others have 40,000.
These counts measure the decision at that look, not time to detection.

| Situation | Archived package | Development code |
|---|---|---|
| Busy customers, 2.6 point loss, 1 point allowed | 26 rollback, 102 hold | 128 rollback |
| Busy customers, benefit | 127 complete, 1 hold | 127 complete, 1 hold |
| Equal activity, loss or gain | 128 correct each | 128 correct each |
| Plan says ten decisions, live users have one | 128 complete | 128 hold |
| Correct window and same harm | 128 rollback | 128 rollback |
| 3% crashes missing from outcomes | 128 complete | 128 hold |
| Crashes reported | 128 rollback | 128 rollback |
| Correct window benefit and complete safe reports | 128 complete each | 128 complete each |

Missing results are detectable only when assignments survive. These tests
supply the new service with exposure counts from before the simulated
crashes. The archived package receives only surviving reports. Regression
tests also verify zero routing on pause, retries and audit reconstruction.

Run the same [generator](../benchmarks/six_problems.py) first against the
archived installation with `--legacy --json baseline.json`, then against
the checkout with `--reference baseline.json --json six-problems.json`.
Use the same NumPy version and keep the generator unchanged.

## Independent synthetic challenge

An independently written generator tested 16 scenarios on 128 fresh logs
each. It uses binary outcomes, randomized action probabilities that vary
with a feature and a candidate that always selects action one. The quota
reference group gains 5.4 percentage points on average. The target group
can lose even when the pooled effect is positive. Customer studies vary
baseline and treatment effect by customer. Three customers account for half
the decisions in the concentrated design. The one-sided error setting was
5% with one candidate. The two-sided aggregate intervals are nominally 90%.

| Scenario | Approve | Block | Inconclusive |
|---|---:|---:|---:|
| Equal quotas, target exactly at limit | 2 | 1 | 125 |
| Unequal quotas, target exactly at limit | 0 | 1 | 127 |
| Clear quota gain | 126 | 0 | 2 |
| Clear quota loss | 0 | 127 | 1 |
| Target loss masked by average gain | 0 | 31 | 97 |
| Replicated customer boundary | 0 | 0 | 128 |
| Replicated customer gain | 128 | 0 | 0 |
| Replicated customer loss | 0 | 126 | 2 |

Across the [16 scenarios](../benchmarks/results/independent-validation.json),
all four directional errors occurred at exact equality. In the equal-quota
case the pointwise Wilson 95% upper endpoint for 2 approvals in 128 is
about 5.5%. Only 7 of 128 small quota gains passed, and just 6 of 128
small losses were blocked. The sparse 2% exploration cases and concentrated
gain all remained inconclusive. Coverage of the true aggregate effect ranged
from 111 to 127 of 128 by scenario. These measurements cannot establish a
uniform error bound.

A [paired follow-up](../benchmarks/results/quota-confirmation.json) used
fresh seeds starting at 122000000. Each cell gives counts of approvals,
blocks and inconclusive results in that order.

| Target effect | Logs | Quotas alone | Quotas with replication |
|---|---:|---:|---:|
| Zero, equal quotas | 512 | 6 / 15 / 491 | 0 / 1 / 511 |
| Zero, unequal quotas | 512 | 0 / 4 / 508 | 0 / 0 / 512 |
| Clear gain | 128 | 126 / 0 / 2 | 123 / 0 / 5 |
| Clear loss | 128 | 0 / 128 / 0 | 0 / 128 / 0 |

At equal quotas the ordinary directional rates were 1.17% for approval
and 2.93% for blocking. Their pointwise Wilson 95% upper endpoints were
2.53% and 4.78%. Replication withheld three additional valid approvals and
still produced one false block at equality. No error rate is guaranteed
to be zero. Keep insufficient evidence separate from a finding of harm.

In the earlier 40,000-per-tier study, seed 114000045 yielded a mean weight
of 0.98871 in the large tier. Its absolute gap of 0.01129 exceeded both
0.005 and three estimated standard errors (observed 3.54). The simulator
used correct probabilities. Random variation can still trigger a refusal.
The retained regression checks both the verdict and its explanation.

Run `python benchmarks/independent_validation.py --json independent.json`
and `python benchmarks/quota_confirmation.py --json confirmation.json`.
The latter compares the optional replication rule on identical fresh rows.
Predeclare one rule before collecting real data. Selecting the more
convenient result after the fact invalidates the decision procedure.

## Follow-up confirmation

The [paired checks](../benchmarks/results/confirmation-checks.json) reproduce
the single balanced-customer false approval from seed 108000074. At a zero
limit the full doubly robust interval and both halves were positive. The
raw inverse-propensity estimate was 0.01555 with a lower bound of −0.000487.
The [replicated customer check](DESIGN.md#clustered-confirmation) now withholds
that approval. This is a retrospective diagnostic selected after seeing the
error. It does not change the ordinary, unreplicated decision.

| Population | Trials | Approve | Block | Insufficient |
|---|---:|---:|---:|---:|
| Balanced replay | 256 | 0 | 0 | 256 |
| Fresh balanced boundary | 512 | 0 | 0 | 512 |
| Customer gain of 4.2 points | 256 | 254 | 0 | 2 |
| Customer loss of 4.2 points | 256 | 0 | 255 | 1 |
| Beneficial tiers, 20,000 per tier | 128 | 126 | 0 | 2 |
| Harm to small tier, 20,000 per tier | 128 | 0 | 127 | 1 |

The fresh balanced seeds start at 111000000. No additional IPS veto was
needed on these runs. The observed zero directional errors each have a
pointwise 95% Wilson upper endpoint of 0.745%. This does not prove an
improvement over the prior rule on new data. Each log contains 20,000
decisions from 300 customers. For the power controls starting at 113000000,
replace 12% of action-one outcomes with successes or failures independently.
The logger takes that action 30% of the time, so the true effect is
±0.7 × 0.12 × 0.5 at the same zero threshold.

The [stratified study](GUIDE.md#confirm-a-rare-group-on-fresh-data) samples
the earlier rare-tier worlds directly within each group. Membership was
independent of context. Use fresh seeds starting at 112000000, paired across
beneficial and harmful candidates. The simulator draws 20,000 independent
observations per tier, irrespective of the production share. The original
20,000-row logs with 0.1% or 0.5% membership are still inadequate. There
is no retroactive approval. At 0.1% share, observing 20,000 rare decisions
in natural traffic would take about 20 million rows on average.

All tiers must independently demonstrate a conversion gain and limit complaint
increases to two points. The large tier failed propensity calibration at
112000063. The small tier failed estimator agreement at 112000097.
Those beneficial cases remain withheld. For each sample size, zero unsafe
approvals in 128 trials allows up to 2.91% by the pointwise Wilson interval.

In the [larger study](../benchmarks/results/confirmation-larger.json), 40,000
new decisions per group gave 127 approvals and one refusal for beneficial
candidates. All 128 harmful candidates were blocked. At seed 114000045 the
large tier failed the importance-weight balance check. Retain the refusal.
These runs start at seed 114000000 and are independent of the smaller
study. The difference of one approval cannot establish better power.
Neither design justifies repeated looks until a specific candidate passes.

```sh
python benchmarks/confirmation_checks.py --json confirmation-checks.json
python benchmarks/confirmation_checks.py --larger-study --json confirmation-larger.json
```

## Historical replication study

The following comparisons precede the clustered IPS veto.

## Checking both decisions on disjoint samples

The earlier gate could still approve or block candidates whose true gain
equalled the limit. On noisy samples either tail of a valid interval can
miss. For applications where a wrong verdict is more costly than waiting,
[replication](GUIDE.md#require-a-decision-to-repeat) asks whether a fixed
decision survives separate fits on disjoint units. It is off by default.
The acceptance target remains 5% in each direction. We flag losses greater
than five percentage points in power. We use pointwise 95% Wilson intervals
and report the count of withheld decisions. Runs share seeds across cases.

The [paired replay](../benchmarks/results/replication-paired.json) reran the
five boundary cases with errors from seeds 106000000–106000511. On the
same logs, 36 approvals and 24 blocks became insufficient evidence. The
[equal-cost replay](../benchmarks/results/replication-equal.json) on seeds
107000000–107000511 withheld three approvals and two blocks. All six cases
were inconclusive throughout. These are selected historical comparisons.

### Fresh trials

The [fresh run](../benchmarks/results/replication-new.json) used 256 logs
per case from seed 108000000. In the first ten rows, either verdict is an
error. The remaining rows test power at a zero limit. The four randomized
cases use 100,000 decisions each. Intervals and coverage stayed identical
in every pair. The final column counts full-log intervals covering truth.

| Case | Original approvals | Original blocks | Replicated approvals | Replicated blocks | Insufficient | Covered |
|---|---:|---:|---:|---:|---:|---:|
| Higher costs | 8 | 1 | 0 | 0 | 256 | 247 |
| 60 costs | 1 | 0 | 0 | 0 | 256 | 255 |
| 360 costs | 0 | 0 | 0 | 0 | 256 | 256 |
| Rare revenue | 0 | 0 | 0 | 0 | 256 | 256 |
| Short shop | 0 | 4 | 0 | 0 | 256 | 252 |
| Small shift | 0 | 0 | 0 | 0 | 256 | 250 |
| Dominant | 0 | 1 | 0 | 0 | 256 | 251 |
| Balanced | 9 | 8 | 1 | 0 | 255 | 239 |
| Randomized equal costs | 3 | 4 | 0 | 0 | 256 | 249 |
| Randomized wide equal costs | 0 | 0 | 0 | 0 | 256 | 256 |
| Benefit | 256 | 0 | 240 | 0 | 16 | 234 |
| Harm | 0 | 256 | 0 | 247 | 9 | 229 |
| Rare saving | 256 | 0 | 40 | 0 | 216 | 251 |
| Common saving | 256 | 0 | 255 | 0 | 1 | 243 |
| Small shift harm | 0 | 17 | 0 | 0 | 256 | 250 |
| Small shift saving | 0 | 0 | 0 | 0 | 256 | 255 |
| Randomized savings | 256 | 0 | 206 | 0 | 50 | 255 |
| Randomized harm | 0 | 151 | 0 | 11 | 245 | 253 |

The remaining false approval occurred with balanced customers. One in 256
is 0.39% with a pointwise 95% Wilson interval of approximately 0.07% to
2.18%. Zero observed errors in 256 trials still allows up to 1.48% by the
same method. No guarantee follows for other populations. Splitting the
same log cannot correct systematic bias or recover unobserved outcomes.

At fixed size, replication lost 16 true benefit approvals, nine true harm
blocks and 216 rare-saving approvals. It withheld all 17 sparse harm blocks
and 140 of 151 randomized harm blocks. These missed blocks still prohibit
deployment. Several losses exceed the power criterion. Replication is
unsuitable as a default replacement at these sample sizes.

### Planning a larger sample

The [double-size comparison](../benchmarks/results/replication-power.json)
used fresh seeds 109000000–109000255 and kept the same evidence thresholds.
The two columns compare the same larger logs. The earlier fixed-size trials
used different seeds, so comparisons across sizes are unpaired.

| Case | Rows per log | Correct without replication | Correct with replication |
|---|---:|---:|---:|
| Benefit | 20,000 | 255 | 251 |
| Harm | 20,000 | 255 | 252 |
| Rare saving | 40,000 | 256 | 252 |
| Common saving | 20,000 | 255 | 252 |

All four observed losses were below two percentage points. There were no
opposite verdicts. This does not establish a sufficient sample size for
other effects or populations.

For the [randomized confirmation](../benchmarks/results/replication-confirm.json)
we predeclared 200,000 decisions per new log and used seeds 110000000–110000255.
All 256 savings cases passed, including the 196 previously withheld. In the
harm control, 103 blocked, 153 remained inconclusive and none passed. The
full intervals covered the true effect 249 and 251 times respectively.
Even with extra data, replication gave fewer correct blocks than the earlier
100,000-row single evaluation on other seeds. The old logs with about two
informative bills per trial are still insufficient on their own.

### Reproduce the comparisons

The three comparisons above used the single-action gate at `5438e18`.
Subsequent review excluded frequency-pooled groups from confirming a block
and rejected unsupported list and numeric calls. These experiments have no
group rules or weighted-choice paths. Run from the checkout.

```sh
python benchmarks/replication.py --seed 106000000 --case "higher costs" --case "60 costs" --case "short shop" --case dominant --case balanced --json replication-paired.json
python benchmarks/replication.py --seed 107000000 --case equal --json replication-equal.json
python benchmarks/replication.py --seed 108000000 --trials 256 --json replication-new.json
python benchmarks/replication.py --seed 109000000 --trials 256 --case benefit --case harm --case "rare saving" --case "common saving" --multiplier 2 --json replication-power.json
python benchmarks/confirmation.py --replicate --rows 200000 --fresh 110000000 --trials 256 --case saving --case harm --json replication-confirm.json
```

## Revised aggregate intervals

Two questions matter independently. Does a candidate exactly on the limit
pass or fail too often? Can fresh evidence distinguish actual savings from
harm? The first experiment uses the same logs before and after widening the
interval. The second changes the logging design and collects independent data.
See [how the interval changes](DESIGN.md#approval-evidence).

### Matched comparison

On [the original 256 logs per case](../benchmarks/results/robust-paired.json)
the 60-cost and 360-cost cases went from 34 and 29 false approvals to seven
and zero, with no false blocks in either case. Rare revenue went from 40 false blocks
to zero. One dominant-customer log produced a false block and the other 255
were inconclusive. Balanced customers went from 23 approvals to 14 (5.47%),
still above 5% in this sample. In the matched sparse-saving case all 256 were still
inconclusive. The ordinary interval alone would have approved 196.

The following [second seed range](../benchmarks/results/robust-fresh.json)
uses 102000000 through 102000511. Each cell is a count out of 512. The first
eight limits are the true effect, so either direction is an error. The last
six test a zero improvement floor. The two columns under the old interval
use the same ordinary evidence checks before extra approval safeguards.
The JSON also records checkpoint refusals, interval endpoints averaged over
logs, coverage and pointwise 95% Wilson intervals. Cases share seeds.

| Case | Old pass | Old block | Approve | Block | Insufficient | Covers effect |
|---|---:|---:|---:|---:|---:|---:|
| Higher costs | 49 | 7 | 15 | 4 | 493 | 493 |
| 60 costs | 67 | 1 | 10 | 0 | 502 | 502 |
| 360 costs | 58 | 0 | 0 | 0 | 512 | 512 |
| Rare revenue | 0 | 83 | 0 | 0 | 512 | 512 |
| Short shop | 82 | 6 | 0 | 5 | 507 | 507 |
| Small shift | 101 | 1 | 0 | 0 | 512 | 494 |
| Dominant customers | 59 | 49 | 0 | 3 | 509 | 505 |
| Balanced customers | 24 | 26 | 14 | 22 | 476 | 476 |
| Benefit | 509 | 0 | 509 | 0 | 3 | 464 |
| Harm | 0 | 509 | 0 | 509 | 3 | 458 |
| Rare saving | 511 | 0 | 510 | 0 | 2 | 504 |
| Common saving | 509 | 0 | 509 | 0 | 3 | 479 |
| Small shift harm | 9 | 44 | 0 | 27 | 485 | 494 |
| Small shift saving | 400 | 0 | 0 | 0 | 512 | 511 |

Every observed boundary rate was below 5%. This is a conservative screen.
Three boundary rows gave no decisive answers. For actual sparse losses the
gate preserved 27 of 44 blocks and prevented all nine false approvals.
Protecting both interval endpoints cost 17 decisive blocks. The remaining
485 results were inconclusive. Never treat insufficient evidence
as permission to deploy. The largest observed directional rate, 22/512,
has a pointwise Wilson interval of approximately 2.85% to 6.42%. These
results cannot establish a universal error guarantee.

### Independent confirmation

The [confirmation runs](../benchmarks/results/robust-confirm.json) simulate
one fixed sample of 100,000 new independent decisions for each original seed.
The 10% changed-context share stays fixed in distribution. When a context
changes, the preferred action now has probability 0.525 instead of 0.05.
This gives about 52.5 nonzero preferred bills in the savings case, up from
two per original log. The [guide](GUIDE.md#when-the-log-contains-too-few-bills)
explains the 50/50 mixture. Doubling the estimated gain against this mixture
targets the original gain, by linearity of expected cost. The limit stays zero.

| Synthetic population | Approve | Block | Insufficient | Covers effect |
|---|---:|---:|---:|---:|
| Savings | 256 | 0 | 0 | 252 |
| Harm | 0 | 165 | 91 | 247 |
| Equal costs | 3 | 2 | 251 | 251 |
| Equal costs with wider tails | 0 | 0 | 256 | 256 |

Only the new sample determines each decision. The original seed identifies
the subgroup of 196 withheld approvals, all of which were confirmed. These
are repetitions of one beneficial population. They cannot validate individual
historical customers or create evidence from the original rows. The broader
512-log sparse experiment above did not receive additional observations.
An earlier correction focused on the cost of actions gaining traffic. It
blocked 14 of 256 ordinary equal-cost controls and 253 of 256 actually harmful
candidates. Protecting the other endpoint cut those counts to two and 165.
It preserved all 196 confirmed approvals. The simulator cannot establish live safety.

### Additional checks

The [larger balanced-customer check](../benchmarks/results/balanced-check.json)
used 1,024 fresh logs. It observed 36 false approvals (3.52%, pointwise 95%
Wilson interval 2.55–4.83%) and 35 false blocks (3.42%, 2.47–4.72%). This
check used the same cluster correction. The later adjustment for monetary
outcomes does not affect this binary simulation.

In a second paired test, the [first version](../benchmarks/results/equal-before.json)
blocked 54 of 1,024 equal-cost logs. It allowed for missing costs on actions
gaining traffic. The [two-sided correction](../benchmarks/results/equal-check.json)
also protects actions losing traffic. On those same logs, false blocks fell
to six. Both versions made 13 false approvals. The second test is a replay,
since the first result prompted the correction. Use the confirmation command
below with the indicated seeds to reproduce the current result. The earlier
result predates the directional fix in `fc193d2`.

### Held-out checks after the last code change

We froze the gate at `fc193d2` before drawing [eight boundary cases](../benchmarks/results/reserved-check.json)
from seeds 106000000–106000511 and an [equal-cost confirmation](../benchmarks/results/reserved-equal.json)
from seeds 107000000–107000511. Each row represents 512 logs. The boundary
cases share seeds, so compare their rates separately.

| Case | False approvals | False blocks | Insufficient |
|---|---:|---:|---:|
| Higher costs | 10 | 4 | 498 |
| 60 costs | 9 | 0 | 503 |
| 360 costs | 0 | 0 | 512 |
| Rare revenue | 0 | 0 | 512 |
| Short shop | 0 | 5 | 507 |
| Small shift | 0 | 0 | 512 |
| Dominant customers | 0 | 3 | 509 |
| Balanced customers | 17 | 12 | 483 |
| Equal-cost confirmation | 3 | 2 | 507 |

The largest observed directional error was 17/512 (3.32%). Three cases
returned insufficient evidence throughout. Zero approvals in those cases
provides no evidence of power. The nominal 5% target remains a hypothesis
to test for each new application.

Run from the checkout with development dependencies installed.

```sh
python benchmarks/statistical_validation.py --trials 256 --workers 2 --seed 94000000 --json robust-paired.json
python benchmarks/statistical_validation.py --trials 512 --workers 2 --seed 102000000 --json robust-fresh.json
python benchmarks/confirmation.py --workers 2 --trials 256 --json robust-confirm.json
python benchmarks/statistical_validation.py --case balanced --seed 104000000 --trials 1024 --workers 1 --json balanced-check.json
python benchmarks/confirmation.py --case equal --fresh 105000000 --trials 1024 --workers 2 --json equal-check.json
python benchmarks/statistical_validation.py --trials 512 --workers 1 --seed 106000000 --case "higher costs" --case "60 costs" --case "360 costs" --case "rare revenue" --case "short shop" --case "small shift" --case dominant --case balanced --json reserved-check.json
python benchmarks/confirmation.py --workers 1 --case equal --fresh 107000000 --trials 512 --json reserved-equal.json
```

## Historical checkpoint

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

### Earlier independent seed range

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

The [updated comparison](../benchmarks/results/group-coverage.json) repeats
the same seeds and adds a 0.1% group. Each observed group with a metric
limit now needs at least 30 occupied buckets and 100 effective decisions
for approval. At 0.1% and 0.5% both policies withheld all 64 harmful and
all 64 beneficial cases per share. At 12% both retained all 64 approvals
for benefit and 63 blocks for harm, with one inconclusive loss. The rule
costs power for small groups and cannot detect an absent group. Keep named
requirements for groups where positive evidence is essential.

### Historical comparison before minimum coverage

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
