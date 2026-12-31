"""Effects inside groups of decisions, so an average cannot hide harm to some of them.

Pass 1 discovers the values of every segment column. Pass 2 reduces the doubly robust improvement
to bucket x group sums, from which each group gets the same delete-one-bucket jackknife as the
overall effect. All judged group x metric tests share the error rate (Bonferroni), so looking at
many groups does not by itself produce a block.

Few events must not hide harm. A small group shows few cases even when a problem has become a
hundred times as common, so harm may be reported on fewer events than "this group is fine".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ReleasePolicy
from .data import Batch, Float, Int
from .errors import ContractError
from .quantiles import t_ppf
from .skew import (
    ORDER,
    Skew,
    Weights,
    clumping,
    cluster_scale,
    excess,
    freedom,
    margin,
    outcome_skew,
)

MAX_VALUES = 50  # per column; the rest are pooled
OTHER = "(other)"
MIN_BUCKETS = 30  # a jackknife over fewer occupied buckets is not trustworthy
MIN_EFFECTIVE_SAMPLE = 100.0
MIN_HARM_EVENTS = 5  # to call a group harmed; calling it fine needs evidence.min_events
BALANCE_Z = 4.0
# How many standard errors beyond its limit an unproven group may look before that withholds an
# approval. Among many sound groups some are a little beyond by luck: with 0, a sound model lost up
# to 27 points of its approvals in benchmarks/group_rule.py, and with 0.5 up to 9.
SUSPECT = 0.5
# The same for a group with too little evidence to be judged, if it has so many decisions. There are
# often many such groups, so 0.5 would cost a sound model far more. Groups of a few decisions look
# terrible too often by luck: with 50 of them, sound models lost a third of their approvals.
SUSPECT_SMALL = 1.64
MIN_SUSPECT = 200
MAX_CELLS = 8_000_000  # buckets x groups x (metrics + 2) float64 values (64 MB)


@dataclass(frozen=True)
class GroupMetric:
    name: str
    estimate: float  # positive is better
    low: float | None  # None when the group occupies too few buckets for any interval
    high: float | None
    limit: float | None
    outcome: str  # pass | fail | uncertain | not_judged
    se: float | None = None
    suspect: bool = False  # neither harm nor safety is proven, but it looks clearly worse


@dataclass(frozen=True)
class Group:
    column: str
    value: str
    decisions: int
    effective_sample: float
    metrics: tuple[GroupMetric, ...]
    occupied_buckets: int = 0


class SegmentStats:
    """Streaming accumulator: `discover` in pass 1, `seal` once, then `add` in pass 2."""

    def __init__(self, policy: ReleasePolicy):
        self.policy = policy
        self.columns = policy.segments.groupings
        self._seen: list[Int] = [np.zeros(0, np.int64) for _ in self.columns]
        self._labels: list[list[str]] = [[] for _ in self.columns]
        self._lookup: list[Int] = []
        self.groups: list[tuple[str, str]] = []  # column, value

    def _codes(self, batch: Batch) -> Int:
        codes = batch.segments
        if codes is None or codes.shape != (len(batch.action), len(self.columns)):
            raise ContractError(
                "The policy has segment columns, but this data source provides no matching groups"
            )
        return codes

    def discover(self, batch: Batch) -> None:
        if not self.columns:
            return
        codes = self._codes(batch)
        for j in range(len(self.columns)):
            counts = np.bincount(codes[:, j], minlength=len(self._seen[j]))
            counts[: len(self._seen[j])] += self._seen[j]
            self._seen[j] = counts
            self._labels[j] = list(batch.segment_values[j][: len(counts)])

    def seal(self, buckets: int, metrics: int) -> None:
        """Keep the most frequent values of each column and allocate the sums."""
        for j, column in enumerate(self.columns):
            seen, labels = self._seen[j], self._labels[j]
            present = sorted(np.flatnonzero(seen), key=lambda c: (-seen[c], labels[c]))
            index: dict[str, int] = {}
            lookup = np.full(len(seen), -1, np.int64)
            for rank, code in enumerate(present):
                value = labels[code] if rank < MAX_VALUES else OTHER
                if value not in index:
                    index[value] = len(self.groups)
                    self.groups.append((column, value))
                lookup[code] = index[value]
            self._lookup.append(lookup)
        size = len(self.groups)
        if buckets * size * (metrics + 2) > MAX_CELLS:
            raise ContractError(
                "Too many groups to hold in memory; use fewer segment columns, metrics or buckets"
            )
        self._count = np.zeros((buckets, size))
        self._weight = np.zeros((buckets, size))
        self._gain = np.zeros((buckets, size, metrics))  # doubly robust minus observed
        self._weight_sq = np.zeros(size)
        self._gain_sq = np.zeros((size, metrics))
        self._table = np.zeros((ORDER, ORDER, size, metrics))  # sums of w^i y^j, y from its mean
        self._largest = np.zeros(size)
        self._differ = np.zeros((3, size, metrics))  # rows away from the low, high, usual value

    def add(
        self,
        batch: Batch,
        bucket: Int,
        w: Float,
        gain: Float,
        centered: Float,
        usual: tuple[Float, ...],
    ) -> None:
        """`usual` holds values per metric; a row equal to one of them may say nothing."""
        if not self.columns:
            return
        codes = self._codes(batch)
        buckets, size, metrics = self._gain.shape
        weights = [w**i for i in range(ORDER)]
        outcomes = [centered**i for i in range(ORDER)]
        for j, lookup in enumerate(self._lookup):
            column = codes[:, j]
            if column.max() >= len(lookup) or (group := lookup[column]).min() < 0:
                raise ContractError("The decision log changed while it was being read")
            cell = bucket * size + group
            shape = (buckets, size)
            self._count += np.bincount(cell, minlength=buckets * size).reshape(shape)
            self._weight += np.bincount(cell, w, buckets * size).reshape(shape)
            self._weight_sq += np.bincount(group, w * w, size)
            np.maximum.at(self._largest, group, w)
            for m in range(metrics):
                self._gain[:, :, m] += np.bincount(cell, gain[:, m], buckets * size).reshape(shape)
                self._gain_sq[:, m] += np.bincount(group, gain[:, m] ** 2, size)
                for i, power in enumerate(weights):
                    for k, result in enumerate(outcomes):
                        self._table[i, k, :, m] += np.bincount(group, power * result[:, m], size)
                for u, values in enumerate(usual):
                    self._differ[u, :, m] += np.bincount(
                        group, batch.outcomes[:, m] != values[m], size
                    )

    def _judgeable(self, g: int) -> bool:
        """Is there enough evidence in this group, before looking at any effect?"""
        used = self._count[:, g] > 0
        count, weight = self._count[used, g], self._weight[used, g]
        buckets, n, total = len(count), float(count.sum()), float(weight.sum())
        if n < self.policy.segments.min_decisions or buckets < MIN_BUCKETS:
            return False
        if self._weight_sq[g] <= 0 or total**2 / self._weight_sq[g] < MIN_EFFECTIVE_SAMPLE:
            return False
        # Weights that do not average 1 mean part of this group was never explored.
        gap = total / n - 1
        replicates = (total - weight) / (n - count)
        se = float(np.sqrt((buckets - 1) / buckets * ((replicates - replicates.mean()) ** 2).sum()))
        return bool(abs(gap) <= self.policy.evidence.max_balance_gap or abs(gap) <= BALANCE_Z * se)

    def results(self, overall: Skew, clustered: bool = False) -> tuple[Group, ...]:
        """`overall` is the skew in the whole log, as a small group may miss the large values."""
        if not self.columns:
            return ()
        policy = self.policy
        events = self._differ.min(axis=0)
        judged = np.zeros((len(self.groups), len(policy.metrics)), bool)
        for g in range(len(self.groups)):
            if self._judgeable(g):
                for m, metric in enumerate(policy.metrics):
                    judged[g, m] = metric.segment_min_improvement is not None and events[
                        g, m
                    ] >= min(MIN_HARM_EVENTS, policy.evidence.min_events)
        alpha = policy.statistics.effective_alpha / max(int(judged.sum()), 1)

        out = []
        for g, (column, value) in enumerate(self.groups):
            used = self._count[:, g] > 0
            count, gain = self._count[used, g], self._gain[used, g]
            buckets, n, total = len(count), count.sum(), gain.sum(axis=0)
            scale = cluster_scale(self._count[:, g], alpha) if clustered else 1.0
            if buckets > 1:
                replicates = (total - gain) / (n - count)[:, None]
                spread = ((replicates - replicates.mean(axis=0)) ** 2).sum(axis=0)
                se = np.sqrt((buckets - 1) / buckets * spread)
                shifted = excess(self._table[:, :, g])
                skew = Skew(
                    *outcome_skew(self._table[0, :, g], shifted[2]),
                    together=clumping(gain, count, self._gain_sq[g]),
                    outcomes=overall.outcomes,
                    weights=overall.weights,
                ).joined(overall)
                mean = self._table[0, 1, g] / n
                weights = Weights.of(shifted, mean, float(self._largest[g]))
            results = []
            for m, metric in enumerate(policy.metrics):
                point = float(metric.sign * total[m] / n)
                low = high = error = None
                if buckets > 1:
                    df = freedom(count, float(skew.together[m]), float(skew.weights[m]))
                    critical = -t_ppf(alpha, df) * scale
                    below, above = skew.slopes(weights, float(n), metric.sign, m, alpha)
                    error = float(se[m])
                    low = point - margin(critical, error, below)
                    high = point + margin(critical, error, above)
                # One customer shows no spread between customers, so take that of its decisions.
                across = self._gain_sq[g, m] / n - (total[m] / n) ** 2
                rough = error or float(np.sqrt(max(across, 0.0) / n))
                limit = metric.segment_min_improvement
                outcome = "not_judged"
                if judged[g, m] and limit is not None and low is not None and high is not None:
                    if high < limit:
                        outcome = "fail"
                    elif events[g, m] >= policy.evidence.min_events:
                        outcome = "pass" if low > limit else "uncertain"
                suspect = False
                if limit is not None and rough:
                    if outcome == "uncertain":
                        suspect = point < limit - SUSPECT * rough
                    elif outcome == "not_judged" and n >= MIN_SUSPECT:
                        suspect = point < limit - SUSPECT_SMALL * rough
                results.append(
                    GroupMetric(metric.name, point, low, high, limit, outcome, error, suspect)
                )
            weight_sq = self._weight_sq[g]
            effective = float(self._weight[:, g].sum() ** 2 / weight_sq) if weight_sq > 0 else 0.0
            out.append(Group(column, value, int(n), effective, tuple(results), buckets))
        return tuple(out)
