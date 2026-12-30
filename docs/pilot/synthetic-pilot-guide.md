# Five local pilots

**AI-simulated pilot using synthetic data. This is not a real customer deployment.**

Run from a Git checkout with the development dependencies installed. Use an unused output filename. The commands generate data locally, run the real gate and launch two subsets of the repository tests. They require no paid model, account or database server.

```sh
python -m benchmarks.pilots.run --quick --output smoke.json
python -m benchmarks.pilots.run --seed 98765 --output full.json
python -m benchmarks.pilots.run --seed 91000000 --trials 2 --output repeat.json
```

The quick run covers one policy per decision system, four incident tests and a concurrent restore. Both modes write their results before exiting nonzero on any mismatch in `runs`. Inspect `expected` and `verdict` for every record. Full runs separately record the original unprotected tablet policy in `diagnostics` and print its discrepancy count. A diagnostic cannot authorize release. See the [measured findings](synthetic-pilot-results.md).

## Fictional responsibilities and acceptance criteria

| Team | Engineers | Data scientist | Product manager | Operations owner | Acceptance checklist |
|---|---|---|---|---|---|
| Kite Orchard | Recommendations | Iris | Cal | Nia | Increase conversion, cap complaints and returns, reject demonstrated device or regional harm, demand evidence on tablets |
| Fable Switch | Inference | June | Tariq | Ana | Cut mean cost, protect quality, latency and failures, review expensive outliers, reject missing support |
| Moss Calendar | Offers | Raj | Emma | Leo | Increase retention, check engagement and customer concentration, protect existing and enterprise accounts, monitor changes |
| Maple Ledger | Imports | Sam | Yun | Flo | Import supported files, reject invalid evidence, align IDs, run the CLI and inspect the decision |
| Lantern Fleet | Reliability | Finn | Ada | Kit | Isolate projects, require approvals, handle rollout incidents and recover identical evaluations and valid audit chains |

## Fix the policy before drawing data

Kite Orchard requires a passing conversion result for tablets in **every** release evaluation. The optional diagnostic switches off only that requirement on the same log. In a real evaluation declare mandatory groups up front and use fresh evidence when rules change.

Fable Switch compares two synthetic billing contracts. The fixed tariff guarantees at most six units per request. A metered supplier can charge up to one million. Both contracts use nonnegative costs and a logging floor from the planned randomized mixture, 0.28 at default settings. The metered control uses the efficient router's data generator under the wider ceiling. The extreme case uses the same metered rules but has two unusually expensive potential bills. With sufficiently many rows those bills could exceed the ceiling, in which case the simulator rejects the design. The simulator never selects a ceiling from the observed bills.

For independent requests the bounded-cost check requires the inverse-weighted saving minus a Hoeffding margin to exceed the policy limit. With maximum cost B, propensity floor p, n requests and candidate-adjusted error level a, the margin is `(B/p) sqrt(log(1/a)/(2n))`. If a supplier cannot guarantee a ceiling, do not substitute the largest observed charge. Decline the evaluation or enforce a cap externally. The unexplored-route and missing-feedback scenarios deliberately violate data assumptions and must be refused independently of this calculation.

Moss Calendar keeps the customer as its independent unit. Compare `users`, `largest_user_share` and `effective_users`. The last field estimates how many equally active customers would produce similar traffic concentration. It is a diagnostic, not an exact customer count.

## Changing the experiment

The [scenario definitions](../../benchmarks/pilots/scenarios.py) predeclare conservative business targets for the default parameters. Change the seed, row count, number of sequential seeds, SaaS customer count, minority share and historical exploration probability, for example

```sh
python -m benchmarks.pilots.run --seed 302 --rows 24000 --customers 6000 --trials 3 --share 0.1 --exploration 0.2 --output sensitivity.json
```

Parameters affect the first three teams. Use `--controls 3` to split the first control into three identical arms, `--binary-scale 0.8` to scale binary event probabilities and `--adoption 0.7` to mix 70% candidate with 30% logger. Revisit targets **before** collecting a new sample. Trials share random streams across cases for paired comparisons. The two incident suites use their own fixed fixtures once per command. Budget a few minutes on CPU, space for temporary CSV files, pytest reports and SQLite databases, and memory for dense in-memory arrays proportional to decisions times actions and metrics. The restore always uses two concurrent 30,000-decision jobs. Run timings include generation. Python's traced peak excludes child processes and can miss native allocations. It cannot establish a system RAM limit.

## Reading a record

Use company, case, strict flag and seed as the identifier. Header fields record the base Git revision, package version, Python, NumPy and settings. For every metric, positive means improvement. The exact effect averages conditional candidate minus historical means over the generated contexts, reversing the sign for lower-is-better metrics. Historical actions follow the recorded mixture except in deliberate logging faults.

* `ab` uses a separate random stream for a 50/50 experiment on the same contexts. Assignment is per customer for repeated observations. Twice the mean signed outcome estimates the decision-weighted effect. A dominant customer can make this estimate extremely noisy.
* `ips` independently averages the observed outcome times the candidate-to-logged probability ratio minus one, with direction applied. Incorrect probabilities, missing outcomes or unsupported actions invalidate that reference.
* `dr`, `error` and `covered` describe Hindsight's interval, signed estimate minus truth and whether the interval contains truth. One interval hit is no calibration guarantee. Group records carry exact effects and observed sample sizes. Operational tests use pass counts and recovery assertions, for which effect intervals do not apply.

The [incident suites](../../benchmarks/pilots/operations.py) exercise existing import, CLI, approval, history, restart and rollout fixtures. The CLI and restore use the repository's [simulated action logs and release policy](../../src/hindsight/demo.py). The restore starts two projects with different actors, independently opens the database, runs a stronger offer and a hidden-harm offer concurrently, copies SQLite through its backup API, reopens the copy and checks verdicts, stored records, project membership and audit integrity.
