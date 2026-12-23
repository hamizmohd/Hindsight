import pytest

from hindsight.changes import _METRIC, _WORDS, changes
from hindsight.config import (
    Choice,
    Columns,
    Drift,
    Evidence,
    Metric,
    ReleasePolicy,
    Segments,
    Statistics,
)

GOAL = Metric(name="converted", role="primary", min_improvement=0)
GUARD = Metric(name="complained", role="guardrail", direction="decrease", min_improvement=-0.01)
BASE = ReleasePolicy(name="a", metrics=(GOAL, GUARD), segments=Segments(columns=("device",)))


def but(**parts):
    return ReleasePolicy(**{**dict(BASE), **parts})


def said(new, old=BASE):
    return [tuple(c) for c in changes(old, new)]


def test_the_name_alone_is_no_change():
    assert said(but(name="b")) == []


@pytest.mark.parametrize(
    ("part", "values", "effect"),
    [
        ("statistics", {"alpha": 0.1}, "looser"),
        ("statistics", {"candidate_budget": 9}, "other"),
        ("evidence", {"min_decisions": 5000}, "stricter"),
        ("evidence", {"max_weight_share": 0.5}, "looser"),
        ("evidence", {"restricted_actions": True}, "looser"),
        ("segments", {"columns": ()}, "looser"),
        ("segments", {"columns": ("device", "country")}, "stricter"),
        ("segments", {"columns": ("country",)}, "other"),
        ("segments", {"columns": ("device",), "min_decisions": 900}, "looser"),
        ("columns", {"cluster": "user_id"}, "stricter"),
        ("drift", {}, "stricter"),
    ],
)
def test_whether_approval_gets_easier(part, values, effect):
    kinds = {"statistics": Statistics, "evidence": Evidence, "segments": Segments}
    kinds |= {"columns": Columns, "drift": Drift}
    new = but(**{part: kinds[part](**values)})
    assert [c[3] for c in said(new)] == [effect]
    back = {"stricter": "looser", "looser": "stricter", "other": "other"}[effect]
    assert [c[3] for c in said(BASE, new)] == [back]


def test_metrics():
    limit = GUARD.model_copy(update={"min_improvement": -0.02})
    grouped = GOAL.model_copy(update={"segment_min_improvement": -0.05})
    assert said(but(metrics=(grouped, limit))) == [
        (
            "converted: smallest acceptable improvement in any group",
            "none",
            "-0.05",
            "stricter",
        ),
        ("complained: smallest acceptable improvement", "-0.01", "-0.02", "looser"),
    ]
    assert said(but(metrics=(GOAL,))) == [
        ("complained: requirement", "guardrail, decrease, at least -0.01", "none", "looser")
    ]
    assert said(but(metrics=(GUARD, GOAL)))[0][0] == "Order of the metrics"


def test_what_a_decision_is():
    plain = ReleasePolicy(name="a", metrics=(GOAL,))
    ranked = ReleasePolicy(name="a", metrics=(GOAL,), choice=Choice(kind="list", outcomes="list"))
    ((what, old, new, effect),) = said(ranked, plain)
    assert (what, old, effect) == ("What one decision is", "none", "other")
    assert "kind = list" in new


def test_every_setting_has_words():
    """A new setting must not appear to users under its internal name."""
    kinds = {"columns": Columns, "statistics": Statistics, "evidence": Evidence}
    kinds |= {"segments": Segments, "drift": Drift}
    assert set(ReleasePolicy.model_fields) == {"name", "metrics", "choice", *kinds}
    for part, kind in kinds.items():
        assert {f"{part}.{f}" for f in kind.model_fields} <= set(_WORDS)
    assert set(Metric.model_fields) == {"name", *_METRIC}
