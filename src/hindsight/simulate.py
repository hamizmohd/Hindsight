"""Synthetic worlds where the truth is known, used for demos, tests and calibration."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .data import Batch, Float, hash_ints

ACTIONS = 6
FEATURES = 4


def _softmax(z: Float) -> Float:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    out: Float = e / e.sum(axis=1, keepdims=True)
    return out


@dataclass(frozen=True)
class World:
    """A decision problem with conversions (good) and complaints (bad)."""

    theta: Float
    harm: Float

    @classmethod
    def create(cls, seed: int = 7) -> World:
        rng = np.random.default_rng(seed)
        return cls(rng.normal(0, 0.6, (FEATURES, ACTIONS)), rng.normal(0, 0.3, ACTIONS))

    def conversion(self, x: Float) -> Float:
        # tanh makes the linear reward model wrong on purpose
        out: Float = 1 / (1 + np.exp(1.7 - np.tanh(x @ self.theta) * 1.2))
        return out

    def complaint(self, x: Float) -> Float:
        out: Float = 1 / (1 + np.exp(3.2 - self.harm + 0.3 * x[:, :1]))
        return out

    def policy(self, x: Float, sharpness: float, explore: float) -> Float:
        """Positive sharpness prefers good actions, negative prefers bad ones."""
        greedy = _softmax(sharpness * np.tanh(x @ self.theta))
        return (1 - explore) * greedy + explore / ACTIONS


@dataclass(frozen=True)
class Simulation:
    data: Batch
    units: np.ndarray
    true_uplift: tuple[float, float]  # conversion, complaint; raw units


def simulate(
    n: int,
    seed: int,
    *,
    candidate_sharpness: float,
    logging_sharpness: float = 0.6,
    logging_explore: float = 0.3,
    candidate_explore: float = 0.05,
    decisions_per_unit: int = 1,
    propensity_error: float = 0.0,
    world: World | None = None,
) -> Simulation:
    world = world or World.create()
    rng = np.random.default_rng(seed)
    units = np.arange(n) // decisions_per_unit
    n_units = int(units[-1]) + 1
    x = rng.normal(size=(n_units, FEATURES))[units]
    if decisions_per_unit > 1:
        x = 0.9 * x + np.sqrt(1 - 0.81) * rng.normal(size=x.shape)
    logging = world.policy(x, logging_sharpness, logging_explore)
    candidate = world.policy(x, candidate_sharpness, candidate_explore)
    action = np.minimum((logging.cumsum(axis=1) < rng.random((n, 1))).sum(axis=1), ACTIONS - 1)
    rows = np.arange(n)
    conversion, complaint = world.conversion(x), world.complaint(x)
    outcomes = np.column_stack(
        [
            rng.random(n) < conversion[rows, action],
            rng.random(n) < complaint[rows, action],
        ]
    ).astype(float)
    recorded = logging
    if propensity_error:
        # A realistic bug: the service logs scores before the exploration mix-in.
        greedy = world.policy(x, logging_sharpness, 0.0)
        recorded = (1 - propensity_error) * logging + propensity_error * greedy
    change = candidate - logging
    return Simulation(
        Batch(x, action, recorded[rows, action], outcomes, candidate, hash_ints(units)),
        units,
        (
            float((change * conversion).sum(axis=1).mean()),
            float((change * complaint).sum(axis=1).mean()),
        ),
    )


def true_uplift(n: int = 400_000, **kwargs: float) -> tuple[float, float]:
    """Population uplift, integrated over a large sample of contexts."""
    return simulate(n, 12345, **kwargs).true_uplift  # type: ignore[arg-type]


def with_candidate(sim: Simulation, candidate: Float) -> Simulation:
    return replace(sim, data=replace(sim.data, candidate=candidate))
