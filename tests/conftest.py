import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pytest

from hindsight.config import Metric, ReleasePolicy, Statistics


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
