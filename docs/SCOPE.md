# Scope

Hindsight has a small core and several extras. Start with the core. You can use all of it with one command, one file as
a database, and nothing else installed.

## Core

| Part | Question |
|---|---|
| `hindsight check` | Is my log good enough to judge a new model? |
| `hindsight evaluate` | May this model go live? |
| `hindsight rollout` | Is it going well with real users, or must it stop? |
| `hindsight audit` | Was anything in the record changed later? |

The dashboard (`hindsight serve`), the readers that prepare a log (`import`, `align`) and the Python kit
(`hindsight.sdk`, `hindsight.router`) belong to it, because the four parts need them.

**Support:** a verdict that is wrong, or a rollout that does not stop when it should, comes before all other work. Every
such fault gets a test that failed before the fix, and an entry in the [changelog](../CHANGELOG.md) that says who is
affected. New work goes here.

## Extras

They work without each other, and the core works without them.

| Extra | Use it if | Tested on every change |
|---|---|---|
| [Language kits](../kits) for JavaScript, Java and Go | your service is not in Python | Yes, all against the same cases |
| [PostgreSQL](TEAM.md#postgresql) and [several servers](TEAM.md#several-servers) | you run PostgreSQL already, or need a second server | Yes, with versions 14 and 18 |
| [Company sign-in](TEAM.md#company-sign-in) | people should not need a key of their own | Yes, but only against a login service written for the tests |
| [nginx settings](../kits/nginx/hindsight.conf) | nginx carries your traffic already | Yes, on Linux |
| [Signed verdicts](GUIDE.md#prove-who-issued-a-verdict) | someone must be able to check who issued a verdict | Yes |

**Support:** faults are fixed when time allows, security faults first. They get no new abilities for now.

## Also included

`compare`, `improve`, `replay`, `recheck`, watching a finished rollout, approvals by other people, saved policies,
alerts, `hindsight route`, answers for OpenFeature tools and the [GitHub Action](../action.yml). They build on the
core and are tested with it. Faults are fixed when time allows here too, and they get no new abilities for now either.

## No new extras

No new extras are added until a real team uses the core. No company uses Hindsight yet, so nobody can say which
extra is missing. Each one also has to be tested and kept safe for good, and that time is better spent on the core.

If you use the core and something stops you, [open an issue](https://github.com/hamizmohd/Hindsight/issues/new/choose).
That is what changes this rule. Nothing that exists today is removed by it.

## What nobody promises

There are no support contracts and no promised time for an answer. The [licence](../LICENSE) says that the software
comes without a warranty. For reporting a security problem, see [SECURITY.md](../SECURITY.md).
