import hashlib
import os
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pytest
from ports import reserved_port

import hindsight.cli
import hindsight.database
import hindsight.moving
import hindsight.store
from hindsight.config import Metric, ReleasePolicy, Statistics

# With the address of an empty database here, every test that opens a file gets a schema in that
# database instead, so both engines must pass the same tests.
POSTGRES = os.environ.get("HINDSIGHT_TEST_POSTGRES")
_schemas: dict[str, str] = {}
_engines = []


def _postgres_for(target: Path | str) -> str:
    import psycopg

    name = "t_" + hashlib.sha256(str(Path(target).absolute()).encode()).hexdigest()[:24]
    if name not in _schemas:
        with psycopg.connect(POSTGRES, autocommit=True) as db:
            db.execute(f"CREATE SCHEMA IF NOT EXISTS {name}")
        _schemas[name] = f"{POSTGRES}?options=-csearch_path%3D{name}"
    return _schemas[name]


if POSTGRES:
    _engine_of = hindsight.database.engine_of

    def _redirected(target):
        given = target if hindsight.database.is_address(target) else _postgres_for(target)
        engine = _engine_of(given)
        _engines.append(engine)
        return engine

    for module in (hindsight.store, hindsight.cli, hindsight.moving):
        module.engine_of = _redirected


@pytest.fixture(autouse=True)
def _give_connections_back():
    yield
    for engine in _engines:
        engine.close()


def pytest_configure(config):
    config.addinivalue_line("markers", "sqlite: about the file itself, so not for PostgreSQL")


def pytest_collection_modifyitems(items):
    for item in items:
        if POSTGRES and item.get_closest_marker("sqlite"):
            item.add_marker(pytest.mark.skip(reason="about SQLite files"))


def pytest_sessionfinish():
    if _schemas:
        import psycopg

        with psycopg.connect(POSTGRES, autocommit=True) as db:
            for name in _schemas:
                db.execute(f"DROP SCHEMA IF EXISTS {name} CASCADE")


@pytest.fixture
def make_policy():
    def build(threshold=0.0, guardrail=-0.02, budget=1, **kw):
        return ReleasePolicy(
            name="test",
            metrics=(
                Metric(name="converted", role="primary", min_improvement=threshold),
                Metric(
                    name="complained",
                    role="guardrail",
                    direction="decrease",
                    min_improvement=guardrail,
                ),
            ),
            statistics=Statistics(candidate_budget=budget),
            **kw,
        )

    return build


@pytest.fixture
def offline_port():
    # If nginx takes the absent decider's port, it sends decision requests to itself.
    with reserved_port() as port:
        yield port
