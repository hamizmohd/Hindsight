"""The release policy: what a candidate must prove before it may ship."""

from __future__ import annotations

import hashlib
import json
import tomllib
from itertools import combinations
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .errors import ContractError

CROSS = " \u00d7 "  # a multiplication sign, which hardly any column name contains


class _Strict(BaseModel):
    # Unknown keys are errors: a misspelt guardrail must never be silently ignored.
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Columns(_Strict):
    id: str = "decision_id"
    action: str = "action"
    propensity: str = "propensity"
    cluster: str | None = Field(
        default=None,
        pattern=r"\S",
        description="Unit whose decisions are correlated (e.g. user_id). Omit only if independent.",
    )
    features: tuple[str, ...] = Field(default=(), max_length=64)


class BoundedCost(_Strict):
    """External guarantees for every possible action, never fitted from the log."""

    maximum: float = Field(gt=0)
    min_propensity: float = Field(gt=0, le=1)


class Metric(_Strict):
    name: str = Field(min_length=1, max_length=100)
    role: Literal["primary", "guardrail"]
    direction: Literal["increase", "decrease"] = "increase"
    bounded_cost: BoundedCost | None = None
    min_improvement: float = Field(
        description="Smallest acceptable improvement per decision, in the metric's units. "
        "Negative values tolerate that much harm."
    )
    segment_min_improvement: float | None = Field(
        default=None,
        description="The worst improvement any group may suffer. Needs [segments].columns.",
    )

    @property
    def sign(self) -> float:
        return 1.0 if self.direction == "increase" else -1.0


class Statistics(_Strict):
    alpha: float = Field(default=0.05, gt=0, lt=0.5, description="One-sided error rate.")
    candidate_budget: int = Field(
        default=3,
        ge=1,
        le=1000,
        description="Distinct candidates allowed per log file. Alpha is divided by this.",
    )
    replicate: bool = Field(
        default=False, strict=True, description="Require the verdict in both independent halves."
    )
    buckets: int = Field(default=200, ge=40, le=2000)
    folds: int = Field(default=5, ge=2, le=10)
    prior_strength: float = Field(default=50.0, gt=0)

    @property
    def effective_alpha(self) -> float:
        return self.alpha / self.candidate_budget


class Evidence(_Strict):
    min_decisions: int = Field(default=1000, ge=100)
    min_clusters: int = Field(default=100, ge=30)
    min_effective_sample: float = Field(default=500, ge=30)
    max_weight_share: float = Field(default=0.02, gt=0, le=1)
    max_unsupported_mass: float = Field(default=0.001, ge=0, le=1)
    max_balance_gap: float = Field(default=0.005, ge=0, le=0.05)
    min_events: int = Field(default=20, ge=5)
    max_calibration_error: float = Field(default=0.05, gt=0, le=1)
    restricted_actions: bool = Field(
        default=False,
        description="Some actions are impossible in some contexts, for example out of stock. An "
        "action taken less often than its propensities imply is then expected, not an error.",
    )


class RequiredGroup(_Strict):
    column: str = Field(min_length=1)
    value: str = Field(min_length=1)
    metrics: tuple[str, ...] = Field(min_length=1, max_length=20)


class Segments(_Strict):
    stratified: bool = Field(default=False, strict=True)
    required: tuple[RequiredGroup, ...] = Field(default=(), max_length=500)
    columns: tuple[str, ...] = Field(default=(), max_length=10)
    min_decisions: int = Field(
        default=500, ge=100, description="Smaller groups are reported but never judged."
    )
    pairs: bool = Field(
        default=False,
        description="Also check every combination of two columns, such as mobile users in the US.",
    )

    @property
    def crossed(self) -> tuple[tuple[int, int], ...]:
        """Positions of the two columns behind each combination."""
        return tuple(combinations(range(len(self.columns)), 2)) if self.pairs else ()

    @property
    def groupings(self) -> tuple[str, ...]:
        """The columns, then their combinations."""
        pairs = (f"{self.columns[a]}{CROSS}{self.columns[b]}" for a, b in self.crossed)
        return (*self.columns, *pairs)


class Choice(_Strict):
    """What one decision is, when it is not one action from a short list."""

    kind: Literal["list", "number"]
    outcomes: Literal["position", "list"] = Field(
        default="position", description="Whether a ranked list is scored per position or as one."
    )
    bounds: tuple[float, float] | None = Field(
        default=None, description="Smallest and largest number the live system could choose."
    )
    accept_assumption: bool = Field(
        default=False,
        description="Confirms the assumption that a log cannot test. See docs/DESIGN.md.",
    )

    @model_validator(mode="after")
    def _check(self) -> Choice:
        if self.kind == "list" and self.bounds is not None:
            raise ValueError("bounds apply to kind = 'number' only")
        if self.kind == "number" and "outcomes" in self.model_fields_set:
            raise ValueError("outcomes applies to kind = 'list' only")
        if self.bounds is not None and self.bounds[0] >= self.bounds[1]:
            raise ValueError("bounds must be (smallest, largest)")
        # When these assumptions fail, the verdict is confidently wrong and no check can tell.
        # So a person has to say they hold.
        if not self.accept_assumption:
            if self.kind == "number":
                raise ValueError(
                    "set accept_assumption = true to confirm that outcomes change smoothly with "
                    "the number, without a jump near the values the candidate picks"
                )
            if self.outcomes == "position":
                raise ValueError(
                    "set accept_assumption = true to confirm that the outcome at one position "
                    "does not depend on the other items shown, or use outcomes = 'list'"
                )
        return self


class Drift(_Strict):
    blocks: int = Field(
        default=8, ge=4, le=16, description="Time blocks the log is split into, in file order."
    )


class ReleasePolicy(_Strict):
    name: str = Field(min_length=1, max_length=200)
    columns: Columns = Columns()
    metrics: tuple[Metric, ...] = Field(min_length=1, max_length=20)
    statistics: Statistics = Statistics()
    evidence: Evidence = Evidence()
    segments: Segments = Segments()
    choice: Choice | None = None
    drift: Drift | None = None  # needs a log in time order, so it is opt-in

    @model_validator(mode="after")
    def _check(self) -> ReleasePolicy:
        names = [m.name for m in self.metrics]
        if len(set(names)) != len(names):
            raise ValueError("metric names must be unique")
        if sum(m.role == "primary" for m in self.metrics) != 1:
            raise ValueError("exactly one metric must have role = 'primary'")
        c = self.columns
        for cost_metric in self.metrics:
            if cost_metric.bounded_cost is not None:
                if cost_metric.direction != "decrease":
                    raise ValueError("bounded_cost needs direction = 'decrease'")
                if c.cluster is not None or self.choice or self.evidence.restricted_actions:
                    raise ValueError("bounded_cost needs independent decisions with full support")
        if len(set(c.features)) != len(c.features):
            raise ValueError("feature names must be unique")
        if set(names) & set(c.features):
            raise ValueError("a metric cannot also be a feature: that leaks the outcome")
        reserved = {c.id, c.action, c.propensity}
        if len(reserved) != 3:
            raise ValueError("id, action and propensity must be different columns")
        if reserved & (set(names) | set(c.features)):
            raise ValueError("metrics and features cannot reuse id, action or propensity columns")
        groups = self.segments.columns
        if len(set(groups)) != len(groups):
            raise ValueError("segment columns must be unique")
        if set(groups) & (reserved | set(names) | set(c.features)):
            raise ValueError(
                "segment columns are text: they cannot be an id, action, propensity, metric "
                "or feature column (copy the column under another name)"
            )
        if self.segments.pairs and not 2 <= len(groups) <= 5:
            raise ValueError("segments.pairs needs 2 to 5 segment columns")
        if self.segments.pairs and any(CROSS.strip() in column for column in groups):
            raise ValueError(
                "Rename segment columns containing the multiplication sign before crossing"
            )
        if self.choice and self.statistics.replicate:
            raise ValueError("replicate requires single-action decisions")
        if self.choice and (groups or self.drift or c.features):
            raise ValueError("features, segments and drift are not available for this choice kind")
        # A limit that can never be checked must not be silently ignored.
        if not groups and any(m.segment_min_improvement is not None for m in self.metrics):
            raise ValueError("segment_min_improvement needs [segments].columns")
        limited = {m.name for m in self.metrics if m.segment_min_improvement is not None}
        seen: set[tuple[str, str, str]] = set()
        for rule in self.segments.required:
            if rule.column not in groups or CROSS in rule.column:
                raise ValueError("segments.required needs a single declared segment column")
            if rule.value in {"(missing)", "(other)"}:
                raise ValueError("segments.required cannot target missing or pooled labels")
            for metric in rule.metrics:
                if metric not in limited:
                    raise ValueError(f"required metric {metric} needs segment_min_improvement")
                key = (rule.column, rule.value, metric)
                if key in seen:
                    raise ValueError("duplicate required group metric")
                seen.add(key)
        if self.segments.stratified:
            if len(groups) != 1 or not self.segments.required:
                raise ValueError("stratified confirmation needs one column and named strata")
            if self.drift or c.cluster or any(m.bounded_cost for m in self.metrics):
                raise ValueError(
                    "stratified confirmation requires independent decisions without drift "
                    "or aggregate bounded_cost checks"
                )
            values = {r.value for r in self.segments.required}
            if len(values) > 50 or len(seen) != len(values) * len(names):
                raise ValueError("require every metric in every stratum, up to 50 strata")
            if any(
                m.segment_min_improvement is None or m.segment_min_improvement < m.min_improvement
                for m in self.metrics
            ):
                raise ValueError("each stratum must meet at least the overall metric limit")
        return self


def rules_id(policy: ReleasePolicy) -> str:
    """Identity of everything that affects the verdict. The display name does not."""
    rules = policy.model_dump(mode="json", exclude={"name"})
    # Fields added after v1 are left out when unused, so existing logs keep their identity.
    if not policy.statistics.replicate:
        del rules["statistics"]["replicate"]
    if not policy.segments.stratified:
        del rules["segments"]["stratified"]
    if not policy.segments.required:
        del rules["segments"]["required"]
    if not policy.segments.columns:
        del rules["segments"]
    elif not policy.segments.pairs:
        del rules["segments"]["pairs"]
    if not policy.evidence.restricted_actions:
        del rules["evidence"]["restricted_actions"]
    for name in ("drift", "choice"):
        if rules[name] is None:
            del rules[name]
    for metric in rules["metrics"]:
        if metric["bounded_cost"] is None:
            del metric["bounded_cost"]
        if metric["segment_min_improvement"] is None:
            del metric["segment_min_improvement"]
    return hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest()


def parse_policy(text: str) -> ReleasePolicy:
    try:
        return ReleasePolicy.model_validate(tomllib.loads(text))
    except RecursionError as exc:
        raise ContractError("Policy is nested too deeply") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ContractError(f"Policy is not valid TOML: {exc}") from exc
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'policy'}: {e['msg']}" for e in exc.errors()
        )
        raise ContractError(f"Invalid release policy: {problems}") from exc


def load_policy(path: Path) -> ReleasePolicy:
    try:
        return parse_policy(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError) as exc:
        raise ContractError(f"Cannot read policy {path.name}: {exc}") from exc
