"""How bold a rollout may be. Admins set it for each project, and approvers see it.

Without this, approving a model would say little: whoever submitted it could send it to nearly
everyone at once, or judge it with an error that nobody agreed to.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from .database import Database
from .errors import ContractError
from .rollout import MIN_SHARE, RolloutPlan


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _percent(share: float) -> str:
    return f"{share * 100:.6g}%"


@dataclass(frozen=True)
class Bounds:
    """The defaults allow the usual plan and anything more careful."""

    max_first_share: float = 0.05
    min_units_per_stage: int = RolloutPlan.min_units_per_stage
    max_alpha: float = RolloutPlan.alpha
    max_fallback_share: float = RolloutPlan.max_fallback_share

    def __post_init__(self) -> None:
        share, units = self.max_first_share, self.min_units_per_stage
        if not _number(share) or not MIN_SHARE <= share < 1:
            raise ContractError(
                f"The largest first step must be from {_percent(MIN_SHARE)} to below 100%"
            )
        if not isinstance(units, int) or isinstance(units, bool) or not 2 <= units <= 10**9:
            raise ContractError("The fewest users per step must be a whole number from 2 to 10^9")
        if not _number(self.max_alpha) or not 0 < self.max_alpha <= 0.25:
            raise ContractError("The largest alpha must be above 0 and at most 0.25")
        if not _number(self.max_fallback_share) or not 0 <= self.max_fallback_share <= 0.5:
            raise ContractError("The largest fallback share must be from 0 to 50%")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def says(self) -> str:
        return (
            f"a first step of at most {_percent(self.max_first_share)}, at least "
            f"{self.min_units_per_stage} users in each group per step, an alpha of at most "
            f"{self.max_alpha:g}, and fallbacks of at most {_percent(self.max_fallback_share)}"
        )

    def broken_by(self, plan: RolloutPlan) -> list[str]:
        """What this plan does that is not allowed, in words."""
        found = []
        if plan.stages[0] > self.max_first_share:
            found.append(
                f"a first step of at most {_percent(self.max_first_share)}, not "
                f"{_percent(plan.stages[0])}"
            )
        if plan.min_units_per_stage < self.min_units_per_stage:
            found.append(
                f"at least {self.min_units_per_stage} users in each group per step, not "
                f"{plan.min_units_per_stage}"
            )
        if plan.alpha > self.max_alpha:
            found.append(f"an alpha of at most {self.max_alpha:g}, not {plan.alpha:g}")
        if plan.max_fallback_share > self.max_fallback_share:
            found.append(
                f"fallbacks of at most {_percent(self.max_fallback_share)}, not "
                f"{_percent(plan.max_fallback_share)}"
            )
        if plan.max_split_imbalance_p < RolloutPlan.max_split_imbalance_p:
            found.append(
                "a max_split_imbalance_p of at least "
                f"{RolloutPlan.max_split_imbalance_p:g}, so that a wrong split is noticed, not "
                f"{plan.max_split_imbalance_p:g}"
            )
        return found


SAFE = Bounds()


def read(text: str | None) -> Bounds | None:
    return Bounds(**json.loads(text)) if text else None


def of(db: Database, project: str) -> Bounds | None:
    """What counts in this project now. None: anything goes."""
    row = db.execute(
        "SELECT rollout_bounds, approvals_needed FROM projects WHERE slug = ?", (project,)
    ).fetchone()
    return in_force(row["rollout_bounds"], row["approvals_needed"])


def in_force(saved: str | None, approvals_needed: int) -> Bounds | None:
    return read(saved) or (SAFE if approvals_needed else None)
