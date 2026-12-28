# Contributing

Thank you for looking. The most useful things you can bring:

1. **A log that Hindsight judged wrongly, or refused without a good reason.** Describe it, or rebuild it with
   simulated data. Please do not post real customer data.
2. **The place where you got stuck** when you tried it for the first time.
3. **A claim in these pages that is not true.**

[Open an issue](https://github.com/hamizmohd/Hindsight/issues/new/choose) for each. For a security problem, follow
[SECURITY.md](SECURITY.md) instead.

Before you write code for something new, please open an issue first. New extras are not added at the moment, and
[SCOPE.md](docs/SCOPE.md) says why. Fixes are always welcome.

## Set up

You need Python 3.11 or newer.

```
git clone https://github.com/hamizmohd/Hindsight
cd Hindsight
python -m venv .venv
```

Activate it with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` elsewhere. Then:

```
pip install -e ".[dev]"
pytest -n auto
ruff check .
ruff format --check .
mypy
```

Tests that need Node.js, Java, Go, nginx or PostgreSQL are skipped if you do not have them. GitHub runs them all, on
Linux and Windows with Python 3.11 and 3.13, and builds and starts the Docker image on every change. To run everything
on PostgreSQL too, set `HINDSIGHT_TEST_POSTGRES` to the address of an empty database.

## Rules for a change

- **One topic per pull request**, in small commits that each pass the tests.
- **A bug fix starts with a test that fails.**
- **Do not weaken a test, a limit or a type check** to make something pass.
- **Refusing beats guessing.** If the data cannot support an answer, say so and say why.
- **A new number needs a source.** Error rates come from a script in [benchmarks/](benchmarks) that others can run.
- **No new runtime dependency**, no paid service, no outside key. Nothing is loaded from the internet.
- **Plain words**, in the pages and in messages. Say what is not known.

Your change is published under the [MIT licence](LICENSE).

## Where things are

| File in `src/hindsight` | Role |
|---|---|
| `config.py` | the release policy and its validation |
| `data.py` | streaming readers and the file contract |
| `engine.py`, `segments.py`, `sensitivity.py`, `drift.py` | the estimates behind a verdict |
| `slates.py`, `continuous.py`, `weighted.py` | ranked lists and numbers |
| `gate.py` | evidence checks and the verdict |
| `preflight.py`, `replay.py` | checking a log first; recomputing a verdict |
| `compare.py`, `improve.py` | several candidates; learning a better one |
| `rollout.py` | live decisions that stay valid however often you look |
| `router.py`, `proxy.py`, `upstream.py` | sending each user to the current or the new model |
| `following.py` | whether the routers followed a stop |
| `flags.py`, `models.py` | answers for flag tools; the page of one model |
| `store.py`, `audit.py`, `auth.py` | history, budget, audit trail, keys |
| `bounds.py` | how bold the plan of a rollout may be |
| `database.py`, `postgres.py` | the two places data can live, behind one interface |
| `moving.py` | copies everything to another database, and checks the copy |
| `rechecks.py` | the same model judged again on newer logs, within one error budget |
| `aging.py` | whether a finished model still beats the old one |
| `alerts.py` | messages to a webhook, sent at least once |
| `service.py`, `cli.py`, `api.py`, `static/`, `sdk.py` | ways to use it |

[DESIGN.md](docs/DESIGN.md) explains the methods and the reasons behind them.
