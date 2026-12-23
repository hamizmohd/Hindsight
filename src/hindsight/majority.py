"""How many rows say anything at all? A metric stuck at one value must not look observed."""

from __future__ import annotations

import numpy as np

from .data import Float


class Majority:
    """Finds each metric's most common value in one pass (Boyer-Moore voting, batch by batch).

    A dead metric with two stray values has an extreme minimum and maximum, so counting rows away
    from the extremes would call every dead row informative.
    """

    def __init__(self, metrics: int):
        self.value = np.full(metrics, np.nan)
        self.lead = np.zeros(metrics, dtype=np.int64)
        self.rows = 0

    def add(self, values: Float) -> None:
        """values: rows x metrics."""
        n = len(values)
        if not n:
            return
        self.rows += n
        middle = np.partition(values, n // 2, axis=0)[n // 2]  # a majority value is the median
        leads = 2 * (values == middle).sum(axis=0) - n
        for j, (value, lead) in enumerate(zip(middle, leads, strict=True)):
            if lead <= 0:
                continue
            if value == self.value[j]:
                self.lead[j] += lead
            elif lead > self.lead[j]:
                self.value[j], self.lead[j] = value, lead - self.lead[j]
            else:
                self.lead[j] -= lead

    def others(self) -> Float:
        """At least this many rows differ from the most common value; at most twice as many do."""
        out: Float = (self.rows - self.lead) / 2
        return out
