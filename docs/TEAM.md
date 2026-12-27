# Run it for a team

- [Docker and access keys](#docker-and-access-keys)
- [Company sign-in](#company-sign-in)
- [PostgreSQL](#postgresql)
- [Several servers](#several-servers)
- [Alerts](#alerts)

## Docker and access keys

In a copy of this repository:

```
docker build -t hindsight .
docker run -p 8321:8321 -v hindsight:/data -e HINDSIGHT_TOKEN=<long random value> hindsight
```

Hindsight will not listen on a network without a token or company sign-in. Put HTTPS in front of it, and set
`HINDSIGHT_ALLOWED_HOSTS` to the host name people will use. Then give each person or service its own
key with `hindsight keys create --name ci --role submitter`. Viewers read, submitters evaluate and
run rollouts, admins manage projects and keys.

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
pip install "hindsight-gate[postgres] @ git+https://github.com/hamizmohd/Hindsight"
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

## Alerts

Set `HINDSIGHT_WEBHOOK_URL` and restart the server. It then sends a message when a model is
rolled back, blocked or approved, when the traffic split is wrong, and when something else needs a person. With `HINDSIGHT_WEBHOOK_SECRET`
every message is signed, so the receiver can tell that it is genuine. Settings has a test button.
