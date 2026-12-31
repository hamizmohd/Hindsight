# Deployment and recovery checklist

**Overall gate — PARTIAL.** This AI-assisted assessment used disposable synthetic data on
Windows with Python 3.12, starting from `3764dca` with local changes. It covers
SQLite and isolated PostgreSQL servers. Production capacity, uptime, data-loss limits and recovery
times depend on the deployment and remain unmeasured.

| Check | Status | Evidence and scope |
| --- | --- | --- |
| SQLite recovery | PASS | `tests/test_recovery.py` takes an online backup during an uncommitted write, compares saved tables and audit state, retries an observation, stops the restored rollout and reopens the database. |
| Source recognition and migration | PASS | The same suite rejects zero-byte, unrelated and damaged sources, checks explicit setup on an empty file and migrates a legacy database with two evaluations. |
| Concurrency and access | PARTIAL | `test_store.py`, `test_locked.py` and `test_auth.py` cover local transactions, contention and role checks. Projects share one access boundary. Sustained multi-host traffic was outside this drill. |
| PostgreSQL local recovery | PASS | PostgreSQL 14.25 and 18.7 each passed 33 migration, copy and server checks and an independent dump and restore drill. |
| Container recovery | BLOCKED | The Docker Desktop Linux daemon was unavailable. Repeat on the target infrastructure. |
| External integrations | NOT TESTED | No live identity provider, notification destination, customer router or production database participated. |

Run the local drill from a development checkout with
`python -m pytest tests/test_recovery.py tests/test_store.py tests/test_locked.py tests/test_moving.py tests/test_auth.py -ra`.
Review skipped cases separately.

### PostgreSQL verification

On each version a disposable loopback cluster used a random port and password.
The first run picked up system pandas compiled against a different NumPy ABI in
a server subprocess. Two requests failed. Running the servers directly with
the project interpreter in an isolated environment fixed those failures.
The targeted rerun included concurrent evaluations, killing a server and
verifying the survivor, migrations, copy conflicts and audit checks.

To reproduce, set `HINDSIGHT_TEST_POSTGRES` to a new empty disposable test
database and run `python -m pytest tests/test_postgres.py tests/test_servers.py tests/test_moving.py`.
These tests create and drop test schemas and terminate test sessions. Never
use a shared database. For the separate drill, seed a disposable database
using `fill` in tests/test_moving.py, record `everything(store)` and the
audit verification result, and use `pg_dump -Fc` followed by
`pg_restore --exit-on-error` into another blank database. Both versions
restored equal rows in all 17 application tables and the identical verified
audit state. This exercise did not use a replica or simulate losing a database host.

## Before admitting traffic

- Record the reviewed build revision, dependency versions, configuration and previous
  working artifact. Assign an incident lead and agree on maximum data loss and downtime.
  Rehearse upgrades on a restored copy first. Stop all servers for schema changes.
- Follow [team setup](TEAM.md). Use one SQLite server with persistent storage or a
  dedicated PostgreSQL database. In Docker, persist `/data`. For a local reverse proxy,
  bind the published port to loopback with `-p 127.0.0.1:8321:8321`. Terminate HTTPS,
  restrict accepted hosts and test authentication before opening ingress.
- Separate deployments and credentials for teams requiring isolation. Give each person
  and service a distinct least-privilege identity. Check approval rules and limits before
  accepting submissions. Keep secrets out of command history and logs. Store signing
  keys separately and follow the [security guidance](../SECURITY.md).
- Minimize uploaded data. Restrict access to reports, watched files, logs and encrypted
  backups. Set retention periods and test removal of expired copies.
- Monitor process health at `/healthz` and database readiness at `/readyz` with an
  allowed host. Drain unready instances. Alert on stalled jobs, lock errors, disk
  pressure, missed backups and failed delivery. Test notification deduplication.

## Restore and rollback rehearsal

1. Follow [backup and restore](TEAM.md#backup-and-restore). For PostgreSQL, restore a
   dump into a fresh isolated database and repeat the concurrency and failover checks.
   Record snapshot time, event count and audit head independently at a consistent point.
2. Pin routers to the known-good model and stop writers. Preserve the original data.
   Restore under a fresh name away from old SQLite sidecar files. Keep the snapshot
   untouched. Start with the matching application version on a disposable copy.
3. Run `hindsight audit verify --db restored.db` and compare against the trusted record.
   Check expected projects, evaluation counts, policies and approvals too. Source
   recognition requires an evaluations table with all original columns before initialization. A valid audit
   chain alone cannot establish freshness or completeness. Stop on any discrepancy.
4. Reconcile all later changes. In the drill, a rollout stopped after the snapshot was
   running in the restored copy. Abort uncertain rollouts, review outstanding approvals,
   reapply revocations and blocks, and check sessions before reconnecting. Reconcile
   submission and observation identifiers before retrying any missing work.
5. Validate readiness, access restrictions and a synthetic evaluation in isolation.
   Record elapsed recovery time and missing records. If an upgrade fails, restore the
   matching pre-upgrade snapshot with the previous build and repeat reconciliation.
   Resume traffic only after the incident lead checks the recovery objectives.
