# Run it for a team

- [Docker and access keys](#docker-and-access-keys)
- [Company sign-in](#company-sign-in)
- [PostgreSQL](#postgresql)
- [Several servers](#several-servers)
- [Backup and restore](#backup-and-restore)
- [Deployment and recovery checklist](operational-readiness.md)
- [Alerts](#alerts)

## Docker and access keys

In a copy of this repository:

```
docker build -t hindsight .
docker run -p 8321:8321 -v hindsight:/data -e HINDSIGHT_TOKEN=<long random value> hindsight
```

Hindsight will not listen on a network without a token or company sign-in. Put HTTPS in front of it, and set
`HINDSIGHT_ALLOWED_HOSTS` to the host name people will use. Then give each person and each program its own key:

```
hindsight keys create --name ana --role submitter --kind person
hindsight keys create --name ci --role submitter
```

Viewers read, submitters evaluate and run rollouts, admins manage projects and keys. **Only a person can approve a
model**, with their own key or by signing in with a company account. Several people can use the key of a program, so
nobody knows who submitted what it sends. Such a model needs one more approval.

Projects group evaluations and policies. Roles apply across the database. For teams that must never read
each other's reports, use separate deployments, databases and credentials.

Nobody knows whose a key from before version 2.10 is, so it cannot approve either, its earlier approvals do not count,
and a model submitted with it needs one more approval. An admin says it once for each key, under Settings or with
`hindsight keys kind <id> person`. This cannot be changed later. `hindsight keys list` shows the ids.

## How bold a rollout may be

An approval would say little if the submitter could then send nearly everyone to the new model at once. So a project
that asks for approvals also has limits for the plan of a rollout. Without other settings they are: a first step of at
most 5% of users, at least 500 users in each group per step, an alpha of at most 0.05, and at most 5% of calls to the
new model that fail. Whoever approves sees them. An admin can change them for each project, under Settings or here:

```
hindsight project bounds web --first-step 0.02 --users 1000
```

Limits that were widened after an approval count only once that approval is withdrawn and given again. A project without
approvals has no such limits until an admin sets them.

## Company sign-in

People can sign in with the account they already have, if your company's login service speaks
OpenID Connect. Pipelines go on using keys. Register Hindsight there as a web application with the return address
`https://hindsight.example/auth/callback`, and start the server with:

```
HINDSIGHT_URL=https://hindsight.example
HINDSIGHT_OIDC_ISSUER=https://login.example
HINDSIGHT_OIDC_CLIENT_ID=<from the login service>
HINDSIGHT_OIDC_CLIENT_SECRET=<from the login service>
HINDSIGHT_OIDC_ROLES=ml-team=submitter; ml-leads=admin; ana@example.com=admin; *@example.com=viewer
```

The last line says who may do what, by group or by email address. Whoever matches several rules gets the strongest
role, and whoever matches none is not let in. An address counts only if the login service says that it has checked it.

- [INTEGRATION.md](INTEGRATION.md#company-sign-in) lists the other settings and what to do when it does not work.
- A session lasts 8 hours. If someone leaves the company, block them in Settings or with `hindsight people block`:
  this works at once. Otherwise a session that is already open goes on until it ends.
- An account keeps the name of its first sign-in for good, so nobody can approve their own model under a new name.

## PostgreSQL

One file is enough for most teams, and nothing needs to be installed. If you already run PostgreSQL
(14 or newer) and want its backups, install the driver and give Hindsight an empty database or schema of its own:

```
python -m pip install "hindsight-gate[postgres]"
HINDSIGHT_DB=postgresql://hindsight@db.example/hindsight hindsight serve
```

Put the password in `PGPASSWORD` or a `.pgpass` file, so that it does not appear in the list of running programs.
Connect directly: a pooler such as PgBouncer in transaction mode breaks the locks that servers use to share the work.

To bring along what you already have, stop every server and copy the file:

```
hindsight copy hindsight.db postgresql://hindsight@db.example/hindsight
```

This copies everything, with the whole audit history. The copy is compared with the original before it is saved, and
the original is only read. Then set `HINDSIGHT_DB` for the server and for every command. It works in the other
direction too.

## Several servers

With PostgreSQL you can run several servers behind a load balancer, so that Hindsight
stays up when one of them stops. Start each with the same `HINDSIGHT_DB` and the same other settings. Any server can
answer any request. Each judges the logs that were sent to it, and a log in the folder for re-checks is judged once. An
alert is sent by one server. It can arrive twice only if that server dies between sending it and noting that down.

- If a server dies, another closes the evaluations it was working on and says so. Submit those again: the logs were
  only on the server that died. Logs from the folder for re-checks are judged again by themselves.
- Let the load balancer ask `/readyz`. It answers 503 when that server cannot reach the database. The question needs a
  host name from `HINDSIGHT_ALLOWED_HOSTS`, like any other.
- Keep the clocks of the servers in step, as most systems do by themselves.
- To upgrade, stop all servers if the changelog says that the database changes. Otherwise replace them one by one.

A file still has one server.

## Backup and restore

**An old backup knows nothing of what happened after it.** A rollout that was rolled back since then is running again in
it, and routers would send users to the harmful model. Revoked keys, blocked people and withdrawn approvals are valid
again too. So restore in this order:

1. Make every router send everyone to the current model, or stop it.
2. Stop every Hindsight server. Keep the present database if there still is one: it is the only record of what
   happened since the backup. If it can be read, note which rollouts it shows as stopped, and run
   `hindsight audit verify` on it.
3. Put the backup in place under a new name, or in an empty PostgreSQL database, and run `hindsight audit verify`.
4. Start one server that no router can reach yet. Stop every rollout that is not certainly still wanted, with
   `hindsight rollout abort <id> --reason "restored from a backup"`. If you cannot tell what happened since
   the backup, stop all of them. A stopped rollout never starts again, but stopping does not mark its model as harmful.
   Do not roll that model out again before it has passed on a newer log.
   **Look also at approved models without a rollout.** If the backup is older than the rollout, nothing in it says that
   the model was rolled back, so it could be started again. If you do not know what became of such a model, evaluate it
   on a newer log first.
5. Revoke the keys and block the people again that were removed since the backup, and look at the approvals.
6. Only then let the routers ask Hindsight again.

Results that were sent after the backup are missing, and so are the evaluations. Submit those again. Hindsight has also
forgotten how many models were tried on each log since then, so count them yourself before you trust a close result.

To back up a file while the server runs, use SQLite itself. Run this Python snippet in the database
directory, with a new destination name each time. It checks the source before reserving the destination.

```python
import sqlite3
from contextlib import closing
from pathlib import Path

source = Path("hindsight.db").resolve(strict=True)
target = Path("backup.db")
with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as live:
    live.execute("SELECT logs_fingerprint, candidate_sha256 FROM evaluations LIMIT 0")
    target.touch(exist_ok=False)
    with closing(sqlite3.connect(target)) as backup:
        live.backup(backup)
```

If any step fails, discard that attempt and check the paths before trying again under a fresh name.
Keep the last verified copy until the replacement passes a restore drill. An empty file or an unrelated
SQLite database is refused by `audit verify` and `copy` as a source. Use `audit verify` only on a
disposable copy of a backup since older schemas can be upgraded.

Do not just copy `hindsight.db` while the server runs: the newest changes are in the file `hindsight.db-wal` next to it.
For PostgreSQL use `pg_dump` or the backups that you already have. Keep the signing key and the settings apart from the
database, because a backup does not contain them.

`hindsight audit verify` prints the newest hash of the history. Run it on a copy of each backup, with `--db`, and write
the hash down with the date, in a place that the owner of the database cannot change. The hash of the running database
does not help: it goes on. If the restored database prints another hash, it is not the one you saved. Check with the
same version of Hindsight that made the backup: a newer one upgrades the file when it opens it, which adds an entry.

## Alerts

Set `HINDSIGHT_WEBHOOK_URL` and restart the server. It then sends a message when a model is rolled back, blocked or
approved, when the traffic split is wrong, and when something else needs a person. With `HINDSIGHT_WEBHOOK_SECRET` every
message is signed, so the receiver can tell that it is genuine. Settings has a test button.
