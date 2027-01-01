# Engineering readiness review

**Ready for limited technical evaluation only.** Keep deployment decisions outside
Hindsight. In eight held-out synthetic boundary cases with 512 logs each, the largest
observed error in either direction was 17 of 512. Three cases returned no
decisive answers. Fresh randomized samples confirmed all 196 previously
withheld beneficial cases. Those historical logs alone remain insufficient.
There is no company endorsement or external validation.

The [six-scenario review](statistical-validation.md#six-failure-scenarios)
found no false approvals in three new sets of 256 boundary logs. It also
withheld all three corresponding sets of sparse safe controls. Repeated
customer benefit passed in 182 of 256 trials. Rollout reporting now needs
exposures and complete outcomes. Upgrade clients and reconcile durable
assignments before relying on a rollout. Unrecorded assignments remain
invisible.

The initial optional replication check withheld all 39 false approvals and 26 false
blocks on the selected boundary replays. On ten fresh boundary cases with
256 logs each, one balanced-customer log still passed incorrectly. No false
blocks remained in that sample. The other 2,559 decisions were inconclusive.
At the original sample sizes, replication also suppressed many correct
blocks and approvals. Plan for this cost before choosing the rule.

The [follow-up](statistical-validation.md#follow-up-confirmation) withheld
the remaining balanced-customer approval using raw IPS corroboration.
All 512 fresh boundary logs remained inconclusive. In separate fresh studies
with 20,000 and 40,000 observations per tier, 126 and 127 of 128 beneficial
trials passed respectively. No harmful candidate passed. These trials rely
on fresh representative samples within each group and fixed stopping rules.

A further [independent synthetic challenge](statistical-validation.md#independent-synthetic-challenge)
found two false approvals and two false blocks at exact group boundaries
in 2,048 logs. A separate paired check found one false block and no false
approvals with replication in 1,024 boundary logs. Replication also withheld
5 of 128 clear gains versus 2 without it. Sparse exploration and highly
concentrated traffic remain limitations. These are simulated checks only.

- [Statistical validation](statistical-validation.md) and [strict group policy](GUIDE.md#require-evidence-for-a-group)
- [Five synthetic teams](pilot/synthetic-pilot-results.md) and [repeatable scenarios](pilot/synthetic-pilot-guide.md)
- [Performance measurements](performance.md) and [operations](operational-readiness.md)
- [Shadow evaluation checklist](pilot/readiness-checklist.md) and [review questions](pilot/review-request.md)

## Scope and decision record

The baseline was main at `3764dca` after v2.10.2. The Windows suite passed
1,340 tests and skipped 43. The count fixture used platform-width integers.
Windows NumPy 1.26 overflowed before exercising valid large counts. Explicit
64-bit fixtures now reach the production limit check. This required no production
count change. An unrelated SQLite database could pass verification after implicit
initialization. Audit and copy now check the original schema before opening a store.
Recognition alone cannot verify data completeness.

A policy with optional segment checks can still approve despite weak group evidence.
Positive proof is now mandatory only for predeclared group and metric pairs.
Missing results, pooling and uncertain intervals prevent approval. Existing harm
tests keep priority. Historical reports stay unchanged. Reevaluate on fresh data
when adopting the requirement. The development version requires a new evaluation
before an earlier approval can be used for a new rollout.

## Acceptance gates

| Gate | Status | Evidence and open conditions |
|---|---|---|
| Statistical integrity | PARTIAL | All eight fresh boundary cases met the observed 5% directional target. The earlier balanced replay still measured 5.47%. Sparse losses often yielded no decision. The tail model needs independent validation. |
| Software correctness | PARTIAL | Windows Python 3.12 with nginx and Go passed 1,425 tests and skipped 25. Python 3.11 and 3.13 passed after targeted reruns. Combined local branch-inclusive coverage reached 96.07% against a 95% target. Hosted jobs remain unverified. |
| Installation and distribution | PASS | Local wheel checked on Windows Python 3.11 and 3.12. All 91 packaged files including 29 static files and type marker matched source in both local archives. |
| Operational readiness | PARTIAL | SQLite recovery and isolated PostgreSQL 14 and 18 recovery passed. Containers and production failover remain open. |
| Usability | PARTIAL | Local keyboard tour and public recording checked. Human and assistive technology trials remain open. |
| Performance | PARTIAL | Five sizes through ten million decisions and format comparisons. Sustained load and long-run memory growth remain unverified. |
| Synthetic pilots | PASS | All 24 policy targets matched on four seeds. The minimum group coverage check also withheld all four previously unsafe optional tablet approvals. |
| Independent AI review | PASS | Fresh statistical, engineering and onboarding reviews challenged results, recovery, regressions and product claims. Findings and follow-up below. |
| Documentation | PARTIAL | Link and example checks passed. The new policy is development-only. Unassisted onboarding and third-party runbook review remain open. |

The 25 skips comprised 23 PostgreSQL cases rerun separately on both server
versions, one fork case and one filesystem link permission case. FastAPI's
TestClient warned about the deprecated HTTPX integration. The expanded Windows
compatibility lane passed 186 local checks with NumPy 1.26.4, SciPy 1.12.0
and PyArrow 15.0.2. The extra file and rollout tests exposed two calls
unavailable on PyArrow 15, `concat_batches` and `RecordBatch.append_column`.
The readers now combine chunks and extend the schema using supported APIs.
Coverage combined the full Python 3.12 run and the two PostgreSQL runs. The server
coverage files were identical and counted once. Ruff lint and format checks
passed and mypy checked all 61 source modules. No hosted
workflow was triggered. The final tour and count wording received targeted
checks alongside the full run. Git Bash failed to initialize inside the sandbox.
The complete 3.12 rerun and 92 tests each on 3.11 and 3.13 ran outside it.
These reruns included three 3.11 regressions whose workers had loaded the
earlier implementation. PostgreSQL tests ran with the virtual environment's
interpreter after a system pandas and local NumPy incompatibility.

## AI review

The replication review found that frequency-pooled groups could have different
members in the two halves. Only identifiable groups can now confirm a block.
Direct list and numeric evaluations reject unsupported replication requests.
The reviewer also highlighted shared logging errors and the danger of treating
two disjoint samples as independent prospective confirmation.

A separate statistical reviewer independently integrated the dominant case,
reproduced the first seed of all 12 scenarios, and verified Wilson intervals,
six multiplicity flags and the lost approvals. The package fingerprint in the
recorded run predates later edits and excludes benchmark scripts. The reviewer
also identified outcome-dependent eligibility for group tests. The guide explains
why this limits error guarantees. Those 12 worlds cannot validate group coverage.

A fresh engineering reviewer reproduced a partial table that passed the first
database probe. Requiring the original columns and a real table resolved this
and a view impostor in tests. The same review caught misleading policy comparisons.
Adding mandatory pairs now reads as stricter and dropping them as looser.
Substitutions remain unranked. No new runtime dependencies or migrations.

A further review of the interval changes confirmed the randomized mixture
calculation and found two gaps. A single refund could disable the amount
adjustment. The second pass now counts the majority directly and protects
both sides when departures have mixed signs. The previous approval marker
could also bypass the revised gate. Starting a rollout now checks the screen
version. Historical decisions remain readable. Preflight now also flags a
log with many distinct customers when the effective count is below 30.

These are AI reviews. The business scenarios measure decisions under specified
costs and logging assumptions. They cannot measure adoption, avoided losses or
operator trust. A human statistician must challenge the estimand, tail bounds and
group design. An operator needs to rehearse restore with their own controls.
A new user should demonstrate an unaided import and explain a refusal.

## Installation and usability evidence

In two fresh Python 3.12 environments, the public `python -m pip install hindsight-gate`
and a wheel built from the working tree both passed `pip check`. All 91 installed
package files compared with the public tag matched after newline normalization.
The public and development builds share the version string until a release is
approved. Keep them isolated. The source archive built into the wheel and both
artifacts passed strict Twine checks. Both command entry points printed help,
and the dashboard, app script and report module returned HTTP 200 on loopback.
Each installation returned 0 for better, 1 for hidden harm, 2 for broken logging
and 3 for a missing input. Six audit events verified in each example database.

The first local bounded-cost CLI test failed on both Python versions. A NumPy
boolean could not be serialized to JSON. The gate now returns a Python boolean
and tests round-trip both outcomes through strict JSON. On 12,000 independent
synthetic decisions the rebuilt wheel approved with a guaranteed ceiling of 6,
withheld approval at 1,000,000 and rejected a ceiling of 1 below observed costs.
The two valid reports passed audit verification on Python 3.11.6 and 3.12.5.
The public package does not include these development changes.

A fresh AI onboarding reviewer reproduced the hidden-harm example and identified
overconfident tour text, repeated report link names and an apparent discrepancy
between 10,000 users in the file and 9,998 independent units. The latter comes
from estimating distinct units by hash occupancy. The tour now qualifies approval
and names each link, and the UI and check detail label the estimate.

Browser verification on the development checkout took about five seconds from
the first tour button to its report link, excluding installation and reading.
Keyboard activation for the next three steps yielded block, insufficient evidence
and insufficient evidence. Focus moved to each uniquely named report link.
Simulated good then harmful traffic triggered a rollback at 1%, with a 0% routing
instruction and an explicit lack of router confirmation. All 12 events verified.
The separate public v2.10.2 example showed its simulated read-only banner,
two of each verdict, a frozen recording time and an intentional rollback at 25%.
Screen reader, zoom, device, contrast and human completion-time testing remain open.

## Scorecard

Scores are reviewer judgments out of ten. No comparable numerical assessment was
recorded for these dimensions, so each prior score is unavailable. A 9 requires
repeatable evidence in the intended environments and no major open risk in that
area. A 7 allows bounded gaps. A 5 indicates a material gap affecting deployment.
The overall judgment weights decision risk above polish.

| Area | Prior | Now | Evidence | Weakness and next check |
|---|---|---:|---|---|
| Originality | — | 8 | Offline gate and rollout history together | Compare with alternatives on the same tasks |
| Architecture | — | 8 | Shared engine across CLI and API | Verify parity for every choice type |
| Code quality | — | 8 | Typed package and narrow changes | Reduce duplication of policy explanations |
| Statistical reliability | — | 5 | Rare-shift and concentration screens prevented unsafe approvals | Establish error control for other heavy tails and measure lost power |
| Mathematical transparency | — | 8 | Known targets and paired screens | Independently derive group error control |
| Test quality | — | 8 | Broad regression and property tests | Repeat multi-service CI and combined coverage |
| Security and operations | — | 6 | SQLite and PostgreSQL restore and access tests | Drill identity failures and database-host loss |
| Performance | — | 7 | Measured to ten million rows | Repeat under controlled contention |
| Scalability | — | 6 | Streaming reads, bounded group count | Measure larger ID joins and multi-host load |
| Documentation | — | 8 | Reproduction commands and failure examples | Test the guide with newcomers |
| User experience | — | 7 | Guided rollback and group warnings | Test assistive technology and strict policy discovery |
| Installation | — | 8 | Two clean environments and working entry points | Repeat on Linux and other supported Python versions |
| Maintainability | — | 7 | Reused group outcomes and set comparison | Keep visual policy builder aligned with TOML |
| Developer experience | — | 7 | Reusable CLI fixtures and local smoke tests | Simplify provisioning optional services |
| Reproducibility | — | 8 | Seeds, paired logs, compact JSON | Pin runner and dependency provenance together |
| Production readiness | — | 5 | Recovery and simulated rollback exercised | Establish operator objectives and statistical eligibility |
| Open-source maturity | — | 7 | Tagged package and manual publishing safeguards | Obtain external review and support evidence |
| Overall quality | — | 7 | Useful local technical evaluation | Require calibration and recovery evidence before expansion |

## Proposed 2.11.0 release

A minor version fits the additive policy syntax and more conservative approval rules. Draft release notes follow.

> Hindsight can now require evidence on named groups and a conservative lower
> bound on cost savings. Insufficient amounts on preferred actions or concentrated
> customer traffic can turn an approval into a refusal. Wider intervals can
> also change a block into insufficient evidence. A new rollout requires a
> new evaluation if the original approval used an earlier screen.
> Reports flag unresolved group safety, and SQLite audit and copy commands reject
> unrecognized sources. New synthetic benchmarks document where rare costs and
> customer concentration can lead to unreliable verdicts. Review these limitations
> before relying on an earlier approval.

Before release, resolve the outstanding gates, review the [changelog](../CHANGELOG.md),
set the same version in pyproject.toml and src/hindsight/__init__.py, date the
changelog, and run these checks in a clean checkout with development tools.

```sh
python -m pytest
ruff check .
ruff format --check .
mypy
python -m build
python -m twine check --strict dist/*
```

After explicit owner approval, require green hosted Windows, Linux, PostgreSQL,
SDK, example and coverage jobs for the release revision. Review the tag and
GitHub release. Manually dispatch Publish on PyPI at v2.11.0 with input 2.11.0.
Review the tagged README links and artifacts before approving the pypi environment.
Keep trusted publishing enabled. Verify a clean install using
`python -m pip install hindsight-gate==2.11.0` only after publication.
Repeat the README examples, check the served dashboard and audit a disposable DB.

Back up and verify before upgrading. Test on a restored copy. To roll back,
isolate writers, retain the current history, reinstall 2.10.2 in a new environment
and reconcile against the matching pre-upgrade snapshot. Older readers reject
required rules. Keep those releases paused until reviewed. Never drop protections
silently to restore compatibility.
