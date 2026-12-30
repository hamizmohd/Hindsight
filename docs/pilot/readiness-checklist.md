# Before a supervised evaluation

**Current decision — limited technical evaluation only.** This is a future plan.
Use the [four-week protocol](pilot-guide.md), [results form](results-template.md)
and [independent review questions](review-request.md). Keep deployment and
rollout APIs disconnected. No decision may depend on the shadow verdict.

## Eligibility and data

- [ ] Assign a statistical reviewer, product owner, data steward and incident lead.
      Agree on a bounded, reversible decision with a stable action set, known costs,
      an independent randomized comparison and enough time for outcomes to mature.
- [ ] Generate local examples with `python -m hindsight demo better --out sample`.
      Inspect sample/logs.csv, sample/candidate.csv and sample/policy.toml alongside
      the [data requirements](../GUIDE.md#use-your-own-data).
- [ ] Join unique decisions exactly. Record actual randomized action probabilities
      after overrides, predecision features, independent unit IDs, mature outcomes
      and candidate probabilities for all actions. Verify support by group.
- [ ] Decline logs with unknown propensities, hidden overrides, unsupported choices,
      selected feedback, training overlap, unmodeled interference, severe drift,
      unbounded influential losses or too few independent customers. An unobserved
      outcome must never be imputed as a successful transaction.
- [ ] Keep files and identifiers inside the owner's environment. Replace direct IDs
      with stable random codes, isolate the mapping, minimize group detail and
      suppress small-cell exports. Restrict access, encrypt backups, set deletion
      dates for inputs, databases and copies, and obtain export approval.

## Plan and comparison

1. Week one — rehearse [recovery](../operational-readiness.md), freeze all candidates,
   limits, required groups, confidence allocation, experiment horizon, power target,
   exclusion rules and stop conditions. Review [known failures](../statistical-validation.md).
2. Week two — validate logs and seal predictions with version, policy, sample dates,
   audit head and timestamp before anyone with outcome access shares results.
3. Week three — collect independently randomized outcomes under existing controls.
   Match populations, randomization units, denominators, windows, signs and units.
   Record deviations, late feedback and inconclusive results without retuning.
4. Week four — compare each point estimate and interval with the experimental estimate
   and its uncertainty. Use a difference interval accounting for shared observations.
   Distinguish inconclusive comparisons from contradictions. Report every refusal,
   harmful approval and missed improvement. One agreement cannot prove calibration.

Stop for data exposure, missing support, policy changes, unsupported tails or material
disagreement. Preserve audit evidence and obtain independent review before resuming.

## Feedback form

Record role, date, task, elapsed time, assistance, first error, recovery steps and
the decision the reader believes is justified. Which groups remain uncertain?
Which warning changed your interpretation? What would you need before trusting
a deployment decision? Record operator effort, expected benefit, unresolved risk,
owner and due date. Collect no raw logs or customer identifiers here.
