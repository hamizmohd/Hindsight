"""Is this log good enough to judge a new model, before one exists?

Nothing here spends the candidate budget, because no candidate is judged. The question is what a
typical candidate could prove. The reference is a model that changes a share `s` of all decisions,
each to an action picked at random. With `u = 1 / propensity`, K actions and the outcome's distance
`r` from its mean, one row then adds `J (I u - 1) r` to the improvement, where `J` (changed at all)
and `I` (the new action is the logged one) are independent with chances s and 1 / K. Its variance
follows from the log alone:

    V(s) = s^2 Var(sum (u / K - 1) r) + sum [s (u^2 / K - 2 u / K + 1) - s^2 (u / K - 1)^2] r^2

The first part comes from sums per bucket, so decisions of one person may be related. Models that
choose more cleverly, or features that explain the outcome, need less data than this.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from .config import ReleasePolicy
from .data import MAX_ACTIONS, Float, _columns_of, _missing, _read, _slices
from .engine import _calibration, _leave_one_out
from .errors import ContractError
from .majority import Majority
from .quantiles import norm_ppf, t_ppf
from .weighted import UniqueIds, first_true, numeric, require_text, unit_hashes

ROWS = 65_536
SHARES = (0.1, 0.25, 0.5, 1.0)
REFERENCE = 0.5  # the share of changed decisions that the verdict is about
POWER = 0.8
RARE = 0.01  # an action taken less often than this carries little evidence
CERTAIN = 1 - 1e-9


@dataclass(frozen=True)
class Finding:
    level: str  # good | weak | bad
    title: str
    detail: str


def check_log(logs: Path, policy: ReleasePolicy) -> dict[str, Any]:
    """Read the log once and say what it could prove under this policy."""
    if policy.choice is not None:
        raise ContractError("The log check works for single actions only")
    c, cfg, need = policy.columns, policy.statistics, policy.evidence
    names = [m.name for m in policy.metrics]
    columns = [c.id, c.action, c.propensity, *names]
    if c.cluster:
        columns.append(c.cluster)
    present = _columns_of(logs)
    wanted = [*columns, *c.features, *policy.segments.columns]
    if missing := [n for n in wanted if n not in present]:
        raise _missing("Decision log", missing, present)
    text = {c.id, c.action, c.cluster}
    types = {n: pa.string() if n in text else pa.float64() for n in columns}

    g, m, n = cfg.buckets, len(names), 0
    codes: dict[str, int] = {}
    count, plain, scaled = np.zeros(g), np.zeros((g, m)), np.zeros((g, m))  # 1, y and u y
    unit_sum = np.zeros(g)  # u
    inverse, taken = np.zeros((g, 0)), np.zeros(0)
    powers = np.zeros((3, 3, m))  # sum of u^i y^j
    majority, unique = Majority(m), UniqueIds(c.id)
    low, high = np.full(m, np.inf), np.full(m, -np.inf)
    at_low, at_high = np.zeros(m), np.zeros(m)
    certain, smallest = 0, 1.0
    units: list[Any] = []

    for batch in _slices(_read(logs, types), ROWS):
        require_text(batch, c.id, n, logs)
        require_text(batch, c.action, n, logs)
        unique.add(batch.column(c.id), np.arange(n, n + batch.num_rows))
        p = numeric(batch, [c.propensity], n, logs)[:, 0]
        wrong = (p <= 0) | (p > 1)
        if wrong.any():
            raise ContractError(f"Propensity at row {first_true(wrong, n)} is outside (0, 1]")
        y, u = numeric(batch, names, n, logs), 1 / p
        encoded = batch.column(c.action).dictionary_encode()
        found = [codes.setdefault(a, len(codes)) for a in encoded.dictionary.to_pylist()]
        if len(codes) > MAX_ACTIONS:
            raise ContractError(f"Column '{c.action}' has over {MAX_ACTIONS} different actions")
        action = np.asarray(found, np.int64)[encoded.indices.to_numpy()]
        unit = unit_hashes(batch, c.cluster, n, n, logs)
        units = [np.unique(np.concatenate([*units, unit]))]
        bucket = (unit % np.uint64(g)).astype(np.int64)

        k = len(codes)
        inverse = np.pad(inverse, ((0, 0), (0, k - inverse.shape[1])))
        taken = np.pad(taken, (0, k - len(taken)))
        inverse += np.bincount(bucket * k + action, u, g * k).reshape(g, k)
        taken += np.bincount(action, minlength=k)
        count += np.bincount(bucket, minlength=g)
        unit_sum += np.bincount(bucket, u, g)
        for j in range(m):
            plain[:, j] += np.bincount(bucket, y[:, j], g)
            scaled[:, j] += np.bincount(bucket, u * y[:, j], g)
            for a in range(3):
                for b in range(3):
                    powers[a, b, j] += float((u**a * y[:, j] ** b).sum())
        majority.add(y)
        lo, hi = np.minimum(low, y.min(axis=0)), np.maximum(high, y.max(axis=0))
        at_low = np.where(lo < low, 0, at_low) + (y == lo).sum(axis=0)
        at_high = np.where(hi > high, 0, at_high) + (y == hi).sum(axis=0)
        low, high = lo, hi
        certain += int((p >= CERTAIN).sum())
        smallest = min(smallest, float(p.min()))
        n += len(p)
    if n == 0:
        raise ContractError("Decision log is empty")
    unique.check()

    used = count > 0
    persons, k = len(units[0]), len(codes)
    events = np.minimum(np.minimum(n - at_low, n - at_high), majority.others())
    actions = tuple(codes)
    findings = [
        _finding(
            n >= need.min_decisions,
            "Enough decisions",
            f"{n:,} logged decisions; the policy asks for {need.min_decisions:,}.",
        ),
    ]
    if c.cluster:
        findings.append(
            _finding(
                persons >= need.min_clusters and int(used.sum()) >= 30,
                "Enough separate units",
                f"Decisions come from {persons:,} different values of {c.cluster}; "
                f"{need.min_clusters:,} required.",
            )
        )
    else:
        findings.append(
            Finding(
                "weak",
                "Decisions are not linked to a person",
                "Without a cluster column, repeated decisions about one person look like separate "
                "evidence. That can approve a bad model.",
            )
        )
    findings.append(_explored(k, certain / n, smallest))
    if k > 1 and int(used.sum()) > 1:
        wrong_actions = _calibration(
            actions, inverse[used], _leave_one_out(count[used]), taken, float(n), need
        )
        findings.append(
            _finding(
                not wrong_actions,
                "Recorded probabilities match reality",
                "Each action was taken about as often as its recorded probability says."
                if not wrong_actions
                else "Taken more or less often than recorded: "
                + ", ".join(f"{a} ({r:.2f}x)" for a, r in wrong_actions[:5])
                + ". Record the probability the live system really used. If rules sometimes make "
                "an action impossible, set evidence.restricted_actions.",
            )
        )
    quiet = [f"{x} ({int(e):,})" for x, e in zip(names, events, strict=True) if e < need.min_events]
    findings.append(
        _finding(
            not quiet,
            "Every outcome was seen",
            f"Each outcome has at least {need.min_events} informative rows."
            if not quiet
            else f"Too few informative rows: {', '.join(quiet)}; {need.min_events} required.",
        )
    )

    metrics = []
    if k > 1 and int(used.sum()) > 1:
        buckets = int(used.sum())
        z = float(t_ppf(1 - cfg.effective_alpha, buckets - 1) + norm_ppf(POWER))
        for j, metric in enumerate(policy.metrics):
            mean = powers[0, 1, j] / n
            inside = (scaled[used, j] - mean * unit_sum[used]) / k
            inside -= plain[used, j] - mean * count[used]
            shared = buckets / (buckets - 1) * float(((inside - inside.mean()) ** 2).sum())
            # sum of u^i r^2, with r = y - mean
            r2 = powers[:, 2, j] - 2 * mean * powers[:, 1, j] + mean**2 * powers[:, 0, j]

            def smallest_effect(s: float, shared: float = shared, r2: Float = r2) -> float:
                changed = r2[2] / k - 2 * r2[1] / k + r2[0]
                average = r2[2] / k**2 - 2 * r2[1] / k + r2[0]
                return z * math.sqrt(max(s**2 * shared + s * changed - s**2 * average, 0.0)) / n

            reach = smallest_effect(REFERENCE)
            limit = metric.min_improvement
            # A tolerated loss is proven to hold when the effect is really zero.
            enough = limit >= 0 or reach <= -limit
            metrics.append(
                {
                    "name": metric.name,
                    "role": metric.role,
                    "direction": metric.direction,
                    "min_improvement": limit,
                    "mean": mean,
                    "scale": "rate" if _is_rate(powers[0, :, j], low[j], high[j]) else None,
                    "detectable": [{"share": s, "effect": smallest_effect(s)} for s in SHARES],
                    "decisions_needed": None if enough else math.ceil(n * (reach / limit) ** 2),
                }
            )
            if not enough:
                findings.append(
                    Finding(
                        "weak",
                        f"Limit for {metric.name} is hard to prove",
                        f"A model without any harm would need about {metrics[-1]['decisions_needed']:,} "  # noqa: E501
                        f"decisions to prove it stays within {-limit:g}. This log has {n:,}.",
                    )
                )
    level = next((x for x in ("bad", "weak") if any(f.level == x for f in findings)), "good")
    rare = [a for a, t in zip(actions, taken, strict=True) if t / n < RARE]
    return {
        "level": level,
        "decisions": n,
        "units": persons,
        "reference_share": REFERENCE,
        "findings": [asdict(f) for f in findings],
        "metrics": metrics,
        "actions": [
            {"name": a, "share": float(t / n), "rare": a in rare}
            for a, t in sorted(zip(actions, taken, strict=True), key=lambda x: -x[1])[:50]
        ],
    }


def _finding(passed: bool, title: str, detail: str) -> Finding:
    return Finding("good" if passed else "bad", title, detail)


def _is_rate(sums: Float, low: float, high: float) -> bool:
    """Every value is 0 or 1 exactly when it equals its own square."""
    return bool(low >= 0 and high <= 1 and math.isclose(sums[1], sums[2], rel_tol=1e-12))


def _explored(actions: int, certain: float, smallest: float) -> Finding:
    title = "The live system tried alternatives"
    if actions < 2:
        return Finding("bad", title, "Only one action was ever taken, so no other can be judged.")
    if certain >= 0.5:
        return Finding(
            "bad",
            title,
            f"In {certain:.0%} of decisions the action was certain (probability 1). What another "
            "action would have done there cannot be known. Let the live system choose at random "
            "sometimes, and record the probability.",
        )
    if certain > 0:
        return Finding(
            "weak",
            title,
            f"In {certain:.1%} of decisions there was no alternative. A new model can only be "
            "judged if it agrees with the live one there.",
        )
    return Finding(
        "good",
        title,
        f"{actions} actions, each decision left to chance; the smallest probability is "
        f"{smallest:.2g}.",
    )
