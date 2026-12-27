# Security

## Report a problem

Please report it privately, not in a public issue:
**[Report a vulnerability](https://github.com/hamizmohd/Hindsight/security/advisories/new)**. You need a GitHub account.
Only you and the maintainers can see the report.

Say which version you use, what an attacker could do, and how to repeat it. Please do not send real customer data or
keys. No time for an answer is promised, and there is no reward. When it is fixed, the changelog says what was wrong and which
versions are affected, and names you if you want.

## Which versions get fixes

Only the newest [release](https://github.com/hamizmohd/Hindsight/releases). Older ones do not get fixes of their own.

## What counts

For example:

- someone without a key, or with a weaker role, can read or change something they should not
- a verdict, a signature or the audit trail can be changed without `hindsight verify` or `hindsight audit verify` noticing
- a prepared log, policy, address or header makes Hindsight run commands, read other files or contact another server
- a secret appears in a log, a report or an error message

A verdict that is statistically wrong is a serious fault too, but an ordinary one:
[open an issue](https://github.com/hamizmohd/Hindsight/issues/new/choose).

## Known limits

These are written down in [DESIGN.md](docs/DESIGN.md) and are not news:

- Without `HINDSIGHT_TOKEN` or company sign-in, everyone on the same computer is an admin. Hindsight then refuses to
  listen on a network.
- Whoever can write to the database can rewrite all of it. Copy the latest hash of the audit trail somewhere else to
  notice that.
- Whoever can read the signing key can sign.
- The limit on candidates per log is a guard, not a lock.
- Hindsight speaks plain HTTP. Put HTTPS in front of it, as [TEAM.md](docs/TEAM.md) says.
