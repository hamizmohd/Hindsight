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

The verdict allows for luck in its own standard error (skew.py), so the forecast has to as well. The
slope of that bound needs sums of powers of the candidate's weights. For the reference they too
follow from the log: a weight is u with chance s / K, 0 with chance s (1 - 1 / K), and otherwise 1.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from .amounts import is_amount, rarely_logged
from .config import ReleasePolicy
from .data import MAX_ACTIONS, Float, _columns_of, _missing, _read, _slices
from .engine import _calibration, _leave_one_out
from .errors import ContractError
from .gate import MIN_EFFECTIVE_UNITS
from .limits import HINT, in_words, never_missed
from .majority import Majority
from .quantiles import norm_ppf, t_ppf
from .skew import (
    ORDER,
    AmountStress,
    Skew,
    Weights,
    busy,
    clumping,
    cluster_scale,
    excess,
    freedom,
    margin,
    outcome_skew,
    powers,
    tail_padding,
)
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


@dataclass(frozen=True)
class _Reference:
    """What the log says about models that change a share of all decisions at random."""

    actions: int
    count: Float  # buckets
    plain: Float  # buckets x (metrics, then a 1), sums of the distance r from the mean
    scaled: Float  # the same for u r
    table: Float  # sums of u^i y^j, see skew.powers
    largest: float  # u

    def spread(self, share: float) -> tuple[Float, Float]:
        """The variance V(s) of the summed improvement, and what single rows would give alone."""
        k, buckets = self.actions, len(self.count)
        inside = self.scaled / k - self.plain
        shared = buckets / (buckets - 1) * ((inside - inside.mean(axis=0)) ** 2).sum(axis=0)
        ones, y, squares = self.table[:3, 0], self.table[:3, 1], self.table[:3, 2]
        mean = y[0] / ones[0]
        r2 = np.column_stack([squares - 2 * mean * y + mean**2 * ones, ones[:, 0]])
        changed = r2[2] / k - 2 * r2[1] / k + r2[0]
        average = r2[2] / k**2 - 2 * r2[1] / k + r2[0]
        single = share * changed
        return np.maximum(share**2 * shared + single - share**2 * average, 0.0), single

    def bound(self, share: float) -> tuple[Float, Skew, Weights]:
        """The standard error, and what the verdict would find for the slope of its bound."""
        n = float(self.count.sum())
        variance, single = self.spread(share)
        together = np.divide(variance, single, out=np.ones_like(single), where=single > 0)
        together = np.maximum(together, 1.0)
        expected = (1 - share) * self.table[0] + share / self.actions * self.table
        expected[0] = self.table[0]
        shifted = excess(expected)
        skew = Skew(
            *outcome_skew(self.table[0], shifted[2]),
            together=together[:-1],
            outcomes=clumping(self.plain[:, :-1], self.count, self.table[0, 2]),
            weights=np.repeat(together[-1:], len(together) - 1),
        )
        weights = Weights.of(shifted, self.table[0, 1] / n, self.largest)
        return np.sqrt(variance[:-1]) / n, skew, weights


def _provable(critical: float, se: float, slope: float) -> float:
    """The smallest effect whose lower bound is above the limit with the chance POWER.

    In the least lucky log that still has to pass, the estimate is `unlucky` too low. There the
    standard error is also larger: its square rises by the slope for each unit, see skew.py.
    """
    unlucky = float(norm_ppf(POWER)) * se
    return unlucky + margin(critical, math.sqrt(se**2 + slope * unlucky), slope)


def _times_larger(critical: float, se: float, slope: float, limit: float, pad: float = 0) -> float:
    """How many times as many decisions prove an effect of `limit`, if this log cannot."""
    # The squared error and the slope both fall with the size, so the effect falls at least with
    # its root. That gives a size which is always enough.
    low, high = 1.0, ((_provable(critical, se, slope) + pad) / limit) ** 2
    while high - low > 1e-6 * high:
        middle = (low + high) / 2
        if _provable(critical, se / math.sqrt(middle), slope / middle) + pad / middle > limit:
            low = middle
        else:
            high = middle
    return high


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

    stratum = policy.segments.columns[0] if policy.segments.stratified else None
    quotas = {rule.value: 0 for rule in policy.segments.required}
    unexpected = False
    if stratum is not None:
        types[stratum] = pa.string()

    g, m, n = cfg.buckets, len(names), 0
    codes: dict[str, int] = {}
    # Sums of y and u y. The last column has a 1 for y, which leaves the weights themselves.
    count, plain, scaled = np.zeros(g), np.zeros((g, m + 1)), np.zeros((g, m + 1))
    center: Float | None = None  # powers of large numbers would lose their digits
    inverse, taken = np.zeros((g, 0)), np.zeros(0)
    table = np.zeros((ORDER, ORDER, m))
    majority, unique = Majority(m), UniqueIds(c.id)
    stress = AmountStress(m)
    low, high = np.full(m, np.inf), np.full(m, -np.inf)
    at_low, at_high = np.zeros(m), np.zeros(m)
    rate = np.ones(m, dtype=bool)  # every value is 0 or 1
    amounts = np.zeros((0, m), dtype=np.int64)
    certain, smallest = 0, 1.0
    units: list[Any] = []

    for batch in _slices(_read(logs, types), ROWS):
        if stratum is not None:
            for item in batch.column(stratum).value_counts().to_pylist():
                value = item["values"]
                if value in quotas:
                    quotas[value] += item["counts"]
                else:
                    unexpected = True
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
        amounts = np.pad(amounts, ((0, k - len(amounts)), (0, 0)))
        inverse += np.bincount(bucket * k + action, u, g * k).reshape(g, k)
        taken += np.bincount(action, minlength=k)
        count += np.bincount(bucket, minlength=g)
        if center is None:
            center = y.mean(axis=0)
        near = np.column_stack([y - center, np.ones(len(y))])
        for j in range(m + 1):
            plain[:, j] += np.bincount(bucket, near[:, j], g)
            scaled[:, j] += np.bincount(bucket, u * near[:, j], g)
        table += powers(u, near[:, :m])
        rate &= ((y == 0) | (y == 1)).all(axis=0)
        majority.add(y)
        stress.add(y)
        for j, seen in enumerate(is_amount(y, majority.value).T):
            amounts[:, j] += np.bincount(action[seen], minlength=k)
        lo, hi = np.minimum(low, y.min(axis=0)), np.maximum(high, y.max(axis=0))
        at_low = np.where(lo < low, 0, at_low) + (y == lo).sum(axis=0)
        at_high = np.where(hi > high, 0, at_high) + (y == hi).sum(axis=0)
        low, high = lo, hi
        certain += int((p >= CERTAIN).sum())
        smallest = min(smallest, float(p.min()))
        n += len(p)
    if center is None:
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
        effective = n / busy(count)
        findings.append(
            _finding(
                persons >= need.min_clusters
                and int(used.sum()) >= 30
                and effective >= MIN_EFFECTIVE_UNITS,
                "Enough separate units",
                f"Decisions come from {persons:,} different values of {c.cluster}; "
                f"{need.min_clusters:,} required. With traffic concentration, the effective "
                f"count is about {effective:,.1f}. At least {MIN_EFFECTIVE_UNITS} are required.",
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

    findings += [
        Finding("bad", "A limit that can never be missed", f"{text} {HINT}")
        for text in never_missed(logs, policy)
    ]
    for i, name in enumerate(names):
        few = rarely_logged(name, [*codes], amounts[:, i].tolist(), float(majority.value[i]))
        if few and k > 1 and not rate[i]:
            findings.append(Finding("weak", f"Few amounts of {name} for some actions", few))

    if stratum is not None:
        minimum = max(need.min_decisions, policy.segments.min_decisions)
        smallest_quota = min(quotas.values())
        findings.append(
            Finding(
                "bad" if unexpected or smallest_quota < minimum else "weak",
                "Independent evidence required in every stratum",
                f"The smallest declared stratum has {smallest_quota:,} decisions. "
                f"Each needs at least {minimum:,} and must pass all checks independently. "
                + ("The log also contains undeclared strata. " if unexpected else "")
                + "A pooled power forecast cannot establish readiness.",
            )
        )
    if cfg.replicate and stratum is None:
        findings.append(
            Finding(
                "weak",
                "Replication required",
                "Power and sample sizes below describe the full log only. Each half "
                "must independently meet every evidence minimum and repeat the decision. "
                "Plan for more data.",
            )
        )
    metrics = []
    if stratum is None and k > 1 and int(used.sum()) > 1:
        off = table[0, 1] / n  # how far the first rows were from the mean
        away = np.append(off, 0.0)
        reference = _Reference(
            k,
            count[used],
            plain[used] - away * plain[used][:, -1:],
            scaled[used] - away * scaled[used][:, -1:],
            table,
            1 / smallest,
        )
        alpha = cfg.effective_alpha
        bounds = {s: reference.bound(s) for s in SHARES}
        scale = cluster_scale(count, alpha) if c.cluster else 1.0
        for j, metric in enumerate(policy.metrics):
            pad = 0.0
            varying = at_low[j] + at_high[j] < n or (low[j] != 0 and high[j] != 0)
            base = majority.value[j]
            if varying and np.isfinite(base):
                size = stress.size(j, n, high[j] - low[j], alpha)
                # The reference can avoid the logged action (weight zero)
                # or choose it with certainty (weight 1 / propensity).
                bad, good = low[j] < base, high[j] > base
                if metric.sign < 0:
                    bad, good = good, bad
                exposure = max(1 / smallest - 1 if bad else 0, 1 if good else 0)
                pad = tail_padding(size, exposure, n, alpha)
            proof = {
                s: (
                    -scale
                    * t_ppf(
                        alpha,
                        freedom(count[used], float(skew.together[j]), float(skew.weights[j])),
                    ),
                    float(se[j]),
                    skew.slopes(weights, float(n), metric.sign, j, alpha)[0],
                )
                for s, (se, skew, weights) in bounds.items()
            }
            reach = _provable(*proof[REFERENCE]) + pad
            limit = metric.min_improvement
            # A tolerated loss is proven to hold when the effect is really zero.
            enough = limit >= 0 or reach <= -limit
            metrics.append(
                {
                    "name": metric.name,
                    "role": metric.role,
                    "direction": metric.direction,
                    "min_improvement": limit,
                    "mean": float(center[j] + off[j]),
                    "scale": "rate" if rate[j] else None,
                    "asks": in_words(metric, float(center[j] + off[j]), bool(rate[j])),
                    "detectable": [
                        {"share": s, "effect": _provable(*proof[s]) + pad} for s in SHARES
                    ],
                    "decisions_needed": None
                    if enough
                    else math.ceil(n * _times_larger(*proof[REFERENCE], -limit, pad)),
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
