# Hindsight v2: build specification

Goal: cover the whole release. Log decisions correctly -> judge offline -> roll out safely -> keep
an audit trail. Free, local, no API keys, no CDN, no new runtime dependencies.

## Rules for everyone

- Edit only files you own. Need a change elsewhere? Say so in your report.
- Python 3.11+, `mypy --strict`, ruff config in pyproject.toml, 100 columns. Comments explain why.
- The PC has under 1 GB of free memory. Run only your own test files, without xdist, with
  `OPENBLAS_NUM_THREADS=1`. No test file may take over 40 seconds. Stop every process you start,
  and only those. Do not touch port 8321.
- No git commands, no package installs, no downloads. Interpreter: `.venv/Scripts/python.exe`.
- Refusing to answer beats guessing. Errors users can cause raise `ContractError` with a fix.
- Do not weaken, skip or delete an existing test to make it pass. Never claim an unrun check passed.

## Ownership

| Part | Files |
|---|---|
| A engine | `config.py data.py engine.py gate.py simulate.py demo.py segments.py sensitivity.py`, `tests/test_engine.py test_data.py test_segments.py test_sensitivity.py` |
| B rollout | `rollout.py`, `tests/test_rollout.py`, `benchmarks/rollout_calibration.py` |
| C platform | `store.py service.py api.py cli.py auth.py export.py`, `tests/test_product.py test_auth.py test_store.py test_rollout_api.py` |
| D developer kit | `sdk.py`, `tests/test_sdk.py`, `examples/`, `action.yml`, `docs/INTEGRATION.md` |
| E interface | `static/*` |

## A. Engine

Policy additions (all optional; v1 policies must still give identical verdicts):

```toml
[segments]
columns = ["device", "country"]   # up to 10 text columns of the decision log
min_decisions = 500               # smaller groups are reported but never judged

[[metrics]]
segment_min_improvement = -0.02   # optional, per metric: the worst any group may suffer
```

- At most 50 values per column are kept (the most frequent in the log); the rest become `(other)`.
- A group effect is the doubly robust improvement within the group, with the same bucket jackknife.
- Multiplicity: all judged group x metric tests share the effective alpha (Bonferroni or Holm).
- A group confidently below its limit makes the verdict `block`, naming the group. An uncertain
  group never blocks, but the summary must name every unproven group, and one that looks worse than its
  limit by more than half a standard error withholds the approval.
- `rules_id` must include the new fields, and must not change for policies that do not use them.

Sensitivity to wrong or incomplete propensities (primary metric): suppose each true weight may
differ from the logged one by a factor in `[1/G, G]`. Bound the self-normalised estimate for a grid
of G from 1 to 3 (outcome histogram, still streaming), and find the smallest G at which the primary
requirement is no longer met by the bound on the point estimate. Null if it is not met at G = 1 or
survives the entire grid (then `survives` is true).

`Report.to_dict()` gains:

```json
"segments": [{"column": "device", "value": "mobile", "decisions": 1200, "effective_sample": 800.0,
  "metrics": [{"name": "converted", "estimate": 0.01, "low": -0.01, "high": 0.03,
               "limit": -0.02, "outcome": "pass|fail|uncertain|not_judged"}]}],
"sensitivity": {"metric": "converted", "requirement": 0.0, "flips_at": 1.32, "survives": false,
  "curve": [{"factor": 1.0, "low": 0.02, "high": 0.02}]}
```

Improvements are signed so positive is better, as everywhere else. Demo logs gain a `device` and a
`country` column. Add demo scenario `hidden-harm`: better on average and approved without segments,
blocked with them because one group suffers. Existing scenarios keep their verdicts.

## B. Rollout (pure logic, no I/O)

`rollout.py` compares live traffic on the candidate with concurrent control traffic, peeking as
often as anyone likes. It needs anytime-valid confidence sequences, not repeated t-tests.

```python
@dataclass(frozen=True)
class ArmTotals:            # cumulative since the rollout began
    count: int              # independent units, e.g. users
    total: tuple[float, ...]          # per metric: sum of per-unit outcomes
    total_squares: tuple[float, ...]

@dataclass(frozen=True)
class StageTotals:          # traffic share changes between stages, so arms are compared per stage
    share: float
    candidate: ArmTotals
    control: ArmTotals

@dataclass(frozen=True)
class LiveMetric:
    name: str; sign: float; min_improvement: float

@dataclass(frozen=True)
class RolloutPlan:
    stages: tuple[float, ...] = (0.01, 0.05, 0.25, 0.5)   # strictly increasing, below 1
    min_units_per_stage: int = 500                        # in each arm
    alpha: float = 0.05
    max_split_imbalance_p: float = 0.0001                 # sample ratio mismatch alarm

class Action(StrEnum): HOLD, ADVANCE, ROLLBACK, COMPLETE

def decide(plan, metrics, history: Sequence[StageTotals]) -> Decision
```

`Decision` has `action, reason (plain English), stage (int), metrics` where each metric has
`estimate, low, high, outcome`; positive is better. History has one entry per stage reached; the
last is current. Rules: any metric confidently below its limit -> ROLLBACK. Sample ratio mismatch ->
HOLD with an explanation (use an anytime-valid test here too). Too few units -> HOLD. Otherwise
ADVANCE, and at the final stage COMPLETE only when every metric is confidently above its limit.
Pool stages by a valid method, so Simpson's paradox across shares cannot occur. Provide
`to_dict()`. Tests must show, by simulation, that the false rollback rate under continuous peeking
stays below alpha where repeated t-tests do not, and that real harm is caught.

## C. Platform

Projects: every evaluation and rollout belongs to one (`default` always exists). Candidate budget and
fixed rules still apply per log across all projects.

Access: roles `viewer < router < submitter < admin`. Keys look like `hsk_<id>_<secret>`; store only a SHA-256
of the secret, compare in constant time, show it once. `HINDSIGHT_TOKEN` stays valid as a bootstrap
admin. With no token configured and a loopback host, requests act as local admin, as in v1.
Viewers read; submitters also evaluate and operate rollouts; admins also manage projects and keys.

History: append-only `events` table where each row stores `hash = sha256(previous_hash + canonical JSON of the event)`.
Record evaluations, rollout changes, keys and projects, with the acting key's name. `hindsight audit verify` and `GET
/api/audit/verify` recompute the chain, name the first broken row, and compare the saved state with the events. State
plainly in the docs that this detects edits, but not a full rewrite of the file.

v1 databases must open and migrate (`PRAGMA user_version`).

| Method and path | Role | Notes |
|---|---|---|
| GET /api/me | viewer | `{"name","role","version","auth_required"}` |
| GET, POST /api/projects | viewer, admin | `{"slug","name","created_at","evaluations","approved","blocked","refused"}` |
| PATCH /api/projects/{slug} | admin | `{"approvals_needed","rollout_bounds"}`, either or both; bounds of null are the default |
| GET /api/evaluations?project=&verdict=&q=&limit=&before= | viewer | newest first; rows `{"id","seq","created_at","origin","project","name","status","verdict","actor","primary"}`; `primary` is `{"name","estimate","low","high","min_improvement"}` or null; `before` is a seq |
| POST /api/evaluations | submitter | multipart as v1 plus optional form field `project` |
| POST /api/demo/{scenario}?project= | submitter | |
| GET /api/evaluations/{id} | viewer | v1 fields plus `project`, `actor`, `rollout_id` (or null) |
| GET /api/evaluations/{id}/report.md, report.html | viewer | downloadable, self-contained, everything escaped |
| POST /api/rollouts | submitter | `{"evaluation_id","plan":{...}?}`; only an approved evaluation, one rollout each; else 409. `plan.decisions_per_unit` is required when the policy has a limit other than 0, or a yes/no metric while the log has no column for users |
| GET /api/rollouts?project=&limit=&offset= (without `history`), GET /api/rollouts/{id} | viewer | shape below |
| POST /api/rollouts/{id}/observations | submitter | `{"key","stage"?,"candidate":{"count","total":[],"total_squares":[],"assigned","decisions","reported","decision_squares","decision_products":[]},"control":{...}}`: an increment for the current stage. `key` makes retries safe; an optional `stage` refuses data gathered for a stage that has ended |
| POST /api/rollouts/{id}/advance | submitter | 409 unless the latest decision is `advance` |
| POST /api/rollouts/{id}/abort | submitter | `{"reason"}` |
| GET /api/models/{project}?name= | viewer | every evaluation, rollout, change of rules and event of one model |
| POST /ofrep/v1/evaluate/flags, .../flags/{rollout id} | viewer | OpenFeature Remote Evaluation Protocol; the key may also come as `X-API-Key` |
| POST /api/rollouts/{id}/end-watch | submitter | ends the holdback of a finished rollout: everyone gets the new model |
| GET /api/rechecks?project=&active= | viewer | models that are judged again on newer logs |
| POST /api/rechecks | submitter | `{"evaluation_id","every_days","folder"}` |
| GET /api/rechecks/{id} | viewer | one of them, with its newest results |
| POST /api/rechecks/{id}/logs | submitter | multipart `logs`, `candidate`, optional `recent` and `batch`; answers `{"id"}` of the evaluation |
| POST /api/rechecks/{id}/stop | submitter | takes no more logs |
| POST /api/rollouts/{id}/routers | router | `{"router","state","share","candidate","control","without_id","max_age","name","leaving"}`, requests since its last change; answers `{"id","state","stage","traffic_share"}` |
| POST /api/rollouts/{id}/router-checked | submitter | none; a person confirms that a stopped model gets no traffic |
| POST /api/rollouts/{id}/simulate | submitter | demo evaluations only: `{"effect":"good"|"harmful"}` adds one realistic increment |
| GET /api/keys, POST /api/keys, DELETE /api/keys/{id} | admin | `kind` is `person` or `service`; POST returns `secret` once |
| POST /api/keys/{id}/kind | admin | says once whose a key from before 2.10.0 is |
| GET /api/audit?limit=&before=, GET /api/audit/verify?max_age= | viewer | events `{"seq","at","actor","action","subject","detail","hash"}` |

Rollout: `{"id","evaluation_id","project","name","state":"running|rolled_back|completed|aborted",
"stage","plan":{...},"metrics":[{"name","direction","min_improvement"}],"decision":{...}|null,
"history":[{"at","stage","share","decision":{...}}],"traffic_share","updated_at","simulatable"}`.
A ROLLBACK decision is final, and `traffic_share` becomes 0 at once so callers can poll it.
COMPLETE sets it to 1. Hindsight advises and records; the caller's router moves traffic.

CLI: `evaluate --project --report out.html`, `keys create|list|kind|revoke`, `audit verify`,
`rollout start|observe|status|advance|abort`. Exit codes stay as v1; `rollout status` exits 0 for
running or completed, and 1 for rolled back or aborted.

Keep every v1 protection: guard before body parsing, host and origin checks, CSP, upload limits, one
server per database, queue slots, temp-file cleanup. The guard authenticates; role checks are
dependencies.

## D. Developer kit

`hindsight.sdk`, numpy only: `Explorer` (epsilon-greedy and softmax over scores, returning the action
and its exact probability, with a floor so every action stays possible), `DecisionLogger` (thread-
safe, append-only, crash-tolerant files; `log_decision` and later `log_outcome`; `export` joins them
into a valid decision log, with an explicit rule for outcomes that have not arrived),
`write_candidate` (scores a function over logged features, in the same order), `assign` (stable
hash-based arm for a rollout given unit id, salt and share; raising the share never moves a unit from
candidate back to control) and `RolloutReporter` (accumulates per-unit totals and posts increments
with stdlib urllib, retrying safely with the same key). `examples/offers.py` runs the whole journey
offline against `ContractError`-checked files. `action.yml` is a composite GitHub Action wrapping
`hindsight evaluate`; pass inputs through env, never by interpolating them into shell.

## E. Interface

Vanilla ES modules, no build step, strict CSP (no inline script or style attributes; CSSOM is fine),
text inserted only as text. Files are served from `/static/<name>`, `/` serves index.html.
Views: Overview, Evaluations, Evaluation report, Rollouts, Rollout, New evaluation, Audit, Settings.
It should look like a tool a release manager trusts at a glance: calm, dense, precise. Keyboard
accessible, light and dark, 375 px to 1440 px, honest empty, loading and error states.

## Advanced ML (stage 3, after A to E are integrated; do not build earlier)

- `improve.py`: learn a better policy from the log. Split by unit: one half learns, the other is a
  held-out log that the normal gate judges, so a suggestion never marks its own work. The learned
  policy mixes with the logging policy (safety floor) and stays inside logged support. "No safe
  improvement found" is a normal result. Needs the full logging distribution as an optional file.
- `compare.py`: judge several candidates on one log at once, sharing alpha, with paired intervals
  between them. Each uses a budget slot.
- `slates.py`: ranked lists, with the assumption the estimator relies on written into the report.
- `continuous.py`: number choices such as prices, by kernel smoothing around the candidate's choice.
- `drift.py`: is the log still like today's traffic? Refuse when it is too old to trust.

## References

- Open Bandit Dataset and Pipeline: arXiv 2008.07146
- Asymptotic confidence sequences in an A/B platform: arXiv 2302.10108
- Anytime-valid multinomial tests, sample ratio mismatch, canaries: arXiv 2011.03567
- High-confidence policy improvement with a held-out safety test: Thomas et al., 2015
