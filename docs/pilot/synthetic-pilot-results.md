# Results from five fictional teams

**AI-simulated pilot using synthetic data. This is not a real customer deployment.**

## Verification after three unexpected approvals

With the new group coverage check, all 96 policy targets still matched at
12,000 rows and each of the four optional tablet diagnostics returned
insufficient evidence. Twelve tablet decisions cannot occupy 30 buckets.
The full pilot runner now fails on a diagnostic mismatch. The following
results preserve the earlier behavior for comparison.

The revised aggregate interval at `fc193d2` matched all 96 policy targets
again at 12,000 rows across the four seeds below. All four optional tablet
diagnostics still approved. The full 98765 run also passed the two incident
suites (75 and 63 tests) and restore. The detailed measurements below are
the earlier checkpoint, before the revised uncertainty calculation.

The [recorded reruns](../../benchmarks/results/pilots/approval-checks.json) met
27/27 targets at seed 98765 and 51/51 at seeds 91000000 and 91000001.
That is 24 policy cases per seed plus two incident suites and one restore
per command. The incident suites ran 75 and 63 tests. The compact record
retains full metrics for the affected cases and router controls. Run the
[pilot commands](synthetic-pilot-guide.md) for complete rows. The revision
identifies the base checkout with local changes. Seed 91000000 also appeared
in focused tests. Seed 91000001 was reserved for verification.

A fourth run at revision `7f542c0` with `--seed 95000000` also matched all 27
targets, including both incident suites and the restore. The three affected
cases and the metered control returned insufficient evidence. The optional
tablet diagnostic again approved. This brings the policy total to 96/96
across four seeds, with four unsafe approvals in the unprotected comparison.

All three affected candidates received insufficient evidence on each seed.
At 91000000 the ordinary intervals already prevented approval for the
extreme and dominant cases. At 91000001 the new checks withheld both.
Without a mandatory tablet requirement the same three logs all approved.
These diagnostics are retained separately. They demonstrate why a deployment
must name the groups it promises to protect.

**All three previously missed safety targets now resulted in insufficient evidence on the original seed.** The changes concern release decisions. They cannot reconstruct missing bills, prove safety for a tablet population from 12 observations, or turn repeated decisions into independent customers.

| Original discrepancy | What changed for release | Seed 98765 result | Remaining risk |
|---|---|---|---|
| Kite Orchard approved despite hidden harm to tablets | Every recommendation policy now requires evidence on tablet conversions | Refused. Only 12 tablet decisions, with a true change of −19.6 percentage points | The original unprotected policy still approved on exactly the same log. |
| Fable Switch approved with an unseen cost tail | Require a conservative saving under an externally specified billing ceiling and logging floor | Refused. With metered pricing, the bounded lower saving was −46,645.6 units | The original estimated interval still missed the true gain. The ceiling must cover all possible outcomes. |
| Moss Calendar approved on a single dominant customer | The gate checks traffic concentration before approving clustered data | Refused. The effective customer count was about 1.78, below 30 | Concentration is estimated. Independent customers remain necessary. |

The original release targets remain unchanged. The same eight shop cases now share one mandatory tablet policy. We preserve the unprotected tiny-group run in `diagnostics`, with its original expected refusal. It remains a discrepancy. A new metered billing control applies the extreme case's contract to the efficient router's ordinary data. This makes the cost of caution visible.

With seed 98765 the fixed-fee, metered control and extreme cases had identical logged cost predictions. Inverse weighting estimated savings of 1.892 in all three. Applying a six-unit fixed fee ceiling yielded a lower bound of 1.612 and an approval. The deliberately loose million-unit ceiling withheld **both** metered approvals, including a genuine improvement in the control. The contract describes possible charges before the experiment. The identical log cannot identify which unseen tail applies. A production team needs enforceable price terms, a hard spending cap or further independent evidence. A mean-saving bound alone cannot protect individual requests.

We also reproduced a simulator bug with three copies of the premium route. A hard-coded action index removed feedback for a premium copy instead of economy. That retained 11,924 observations instead of 10,210 on seed 98765. The corrected generator follows the economy route after splitting. A regression now requires equal retained counts and a refusal. Single-control measurements were unaffected.

## Historical baseline

**Three approvals missed the original targets.** Of 24 policy evaluations, 21 met the predeclared business targets. Both incident suites and the backup exercise passed. These counts describe selected scenarios and cannot estimate a false approval rate.

The [full results](../../benchmarks/results/pilots/validation.json) include individual explanations, estimated effects, intervals, errors, runtime and memory. Follow the [guide](synthetic-pilot-guide.md) to repeat the run. We used seed 431 for development and 98765 for verification, with 12,000 decisions per policy and 30% exploration. The checkout reported 2.10.2 at base commit `3764dcaf67392af7d6d0fe693e33d1dd41891e30` with local changes including required groups. The published package was outside this test. Timed cases totaled 98.3 seconds with up to 27.3 MiB traced in the parent process. Smoke mode met all six targets.

| Team | Approved as expected | Blocked as expected | Insufficient evidence as expected | Approved despite a request for more evidence |
|---|---|---|---|---|
| Kite Orchard | better | worse, tablet, region, complaints | unsupported, bad-probability, tiny with required group | tiny by default |
| Fable Switch | efficient | quality, outage, specialist, complex | unexplored, feedback | extreme |
| Moss Calendar | shift on historical data | enterprise, existing, delayed | opposing, time | dominant |

### Kite Orchard

The proposed recommender always takes the second action. Even with conversion up 6.64 percentage points overall, the gate blocked a 19.6-point loss for tablet users. With just 12 tablet decisions the default policy warned and approved. Requiring conversion evidence for that group changed the same evaluation to insufficient evidence. Keep this requirement for critical groups. The conversion metric uses a segment floor of −0.04. Complaints and returns each have an overall tolerance of four percentage points.

### Fable Switch

The logger mixes premium, general and economy routes at 42%, 28% and 30%. The efficient router keeps premium for long requests and otherwise chooses general for pro accounts or economy for basic accounts. Estimated mean cost improvement was 1.901 synthetic units [1.849, 1.953], against exact 1.901, randomized 1.897 and inverse weighting 1.892. When failed economy responses went missing, only 10,210 observations remained and the gate refused. This example cannot establish detection of all delayed or selective feedback.

In the extreme case two potential economy bills rose to 9,000 units each. Neither appeared in the historical observations. The same interval missed the exact gain of 0.851. The randomized comparison gave −1.103. A favorable mean cannot enforce an individual spending ceiling. Require a separate per-request cap and review rare routes before deployment. This gap remains open.

### Moss Calendar

The candidate offers the second option to everyone. Customers repeat across four subscription tiers. One customer supplied 75% of decisions in the dominant case. The actual retention gain was 14 points, but approval failed the team's concentration requirement. Review customer shares separately. With three dominant users and opposing preferences, uncertainty prevented approval.

The time reversal received insufficient evidence. A refusal alone cannot prove drift detection. The delayed scenario includes mature retention labels and blocks despite improved engagement. A hypothetical post-approval reversal changes the historical gain of 14 points to a 24.5-point loss. This is an assumed future effect. Collect mature outcomes and monitor prospectively before expanding exposure.

### Maple Ledger and Lantern Fleet

Maple Ledger passed 75 local fixture tests covering input formats, malformed data, candidate alignment, conversion and CLI decisions. Lantern Fleet passed 63 tests covering approvals, storage, restarts, rollout reporting and fallbacks. Both suites emitted a Starlette test-client deprecation warning. In a separate SQLite restore, the default project retained its approval and west retained its block. Both histories and audit chains verified.

These pilot fixtures alone do not establish clean installation, usability, PostgreSQL failover or live outage recovery. See the [overall evaluation decision](../readiness.md).
