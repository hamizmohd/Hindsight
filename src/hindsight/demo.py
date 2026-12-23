"""Writes simulated decision logs so the product can be tried without real data."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .simulate import ACTIONS, FEATURES, Simulation, simulate, with_candidate

NAMES = ("no_offer", "free_shipping", "discount_5", "discount_10", "bundle", "loyalty_points")
DEVICES, DEVICE_SHARE = ("mobile", "desktop", "tablet"), (0.55, 0.33, 0.12)
COUNTRIES, COUNTRY_SHARE = ("US", "GB", "DE", "IN", "BR"), (0.35, 0.2, 0.18, 0.15, 0.12)

POLICY = """\
name = "{name}"

[columns]
id = "decision_id"
action = "action"
propensity = "propensity"
cluster = "user_id"
features = ["x0", "x1", "x2", "x3"]

# The candidate must raise conversions...
[[metrics]]
name = "converted"
role = "primary"
direction = "increase"
min_improvement = 0.0
segment_min_improvement = -0.02

# ...without adding more than 1 complaint per 100 decisions.
[[metrics]]
name = "complained"
role = "guardrail"
direction = "decrease"
min_improvement = -0.01
segment_min_improvement = -0.03

# No device or country may be left clearly worse off, even if the average improves.
[segments]
columns = ["device", "country"]
min_decisions = 500

[statistics]
alpha = 0.05
candidate_budget = 3

# The log is in time order: refuse to approve a gain that has since disappeared.
[drift]
blocks = 8
"""


@dataclass(frozen=True)
class Scenario:
    title: str
    description: str
    seed: int
    candidate_sharpness: float
    propensity_error: float = 0.0
    harmed_device: str | None = None  # the candidate favours poor offers on this device
    fades: bool = False  # offers stop mattering in the newest part of the log


SCENARIOS = {
    "better": Scenario(
        "Offer model v2 (better)", "Targets offers more accurately than today's model.", 111, 2.5
    ),
    "worse": Scenario(
        "Offer model v3 (worse)", "A sign error makes it favour poor offers.", 112, -1.0
    ),
    "broken-logging": Scenario(
        "Offer model v4 (broken logs)",
        "The model is good, but the log recorded the wrong probabilities.",
        113,
        2.5,
        1.0,
    ),
    "hidden-harm": Scenario(
        "Offer model v5 (hidden harm)",
        "Better on average, but much worse for tablet users.",
        114,
        2.5,
        harmed_device="tablet",
    ),
    "outdated": Scenario(
        "Offer model v6 (outdated log)",
        "A large gain on average, but it vanished in the newest quarter of the log.",
        115,
        2.5,
        fades=True,
    ),
}


def _groups(sim: Simulation, seed: int) -> dict[str, np.ndarray]:
    """One device and country per user, drawn apart from the simulation's own random stream."""
    rng = np.random.default_rng([seed, 1])
    users = int(sim.units[-1]) + 1
    drawn = {
        "device": rng.choice(DEVICES, users, p=DEVICE_SHARE),
        "country": rng.choice(COUNTRIES, users, p=COUNTRY_SHARE),
    }
    return {name: values[sim.units] for name, values in drawn.items()}


def _fade(sim: Simulation, seed: int) -> Simulation:
    """In the newest quarter every offer converts equally well, so no choice can be better."""
    rng = np.random.default_rng([seed, 2])
    outcomes = sim.data.outcomes.copy()
    start = len(outcomes) * 3 // 4
    outcomes[start:, 0] = rng.random(len(outcomes) - start) < outcomes[:, 0].mean()
    return replace(sim, data=replace(sim.data, outcomes=outcomes))


def _tables(sim: Simulation, groups: dict[str, np.ndarray]) -> tuple[pa.Table, pa.Table]:
    d = sim.data
    ids = [f"d{i:07d}" for i in range(len(d.action))]
    logs = pa.table(
        {
            "decision_id": ids,
            "user_id": [f"u{u}" for u in sim.units.tolist()],
            **{name: values.tolist() for name, values in groups.items()},
            "action": [NAMES[a] for a in d.action.tolist()],
            "propensity": d.propensity,
            **{f"x{j}": d.features[:, j] for j in range(FEATURES)},
            "converted": d.outcomes[:, 0].astype(int),
            "complained": d.outcomes[:, 1].astype(int),
        }
    )
    candidate = pa.table(
        {"decision_id": ids, **{f"p_{NAMES[a]}": d.candidate[:, a] for a in range(ACTIONS)}}
    )
    return logs, candidate


def write_demo(
    scenario: str, directory: Path, decisions: int = 30_000, fmt: str = "csv"
) -> tuple[Path, Path, Path]:
    s = SCENARIOS[scenario]
    sim = simulate(
        decisions,
        s.seed,
        candidate_sharpness=s.candidate_sharpness,
        propensity_error=s.propensity_error,
        decisions_per_unit=3,
    )
    groups = _groups(sim, s.seed)
    if s.harmed_device:
        # Same seed, so the same contexts and logged actions: only the candidate differs.
        bad = simulate(decisions, s.seed, candidate_sharpness=-1.0, decisions_per_unit=3)
        harmed = (groups["device"] == s.harmed_device)[:, None]
        sim = with_candidate(sim, np.where(harmed, bad.data.candidate, sim.data.candidate))
    if s.fades:
        sim = _fade(sim, s.seed)
    directory.mkdir(parents=True, exist_ok=True)
    logs, candidate, policy = (
        directory / f"logs.{fmt}",
        directory / f"candidate.{fmt}",
        directory / "policy.toml",
    )
    for table, path in zip(_tables(sim, groups), (logs, candidate), strict=True):
        if fmt == "parquet":
            pq.write_table(table, path)
        else:
            pacsv.write_csv(table, path)
    policy.write_text(POLICY.format(name=s.title), encoding="utf-8")
    return logs, candidate, policy
