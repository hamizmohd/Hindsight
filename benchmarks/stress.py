"""Where does the promise "at most 5% wrong" fail? Many hard situations, each with a known answer.

python benchmarks/stress.py --trials 300                 # a quick look at everything
python benchmarks/stress.py --trials 5000 --only pair    # a reliable answer for some cases

Every candidate sits exactly on its limit. So an approval is wrong, and so is a block or a group
called harmed: each may happen in at most 5% of the logs. `compare` is given candidates that are
equally good, where naming any winner is wrong.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from saving import save

from hindsight.compare import Comparison, compare
from hindsight.config import Evidence, Metric, ReleasePolicy, Segments, Statistics
from hindsight.continuous import NumberBatch, bandwidth_for, judge_numbers
from hindsight.data import ArraySource, Batch, Float, hash_ints
from hindsight.gate import evaluate
from hindsight.slates import SlateBatch, judge_slates

ALPHA = 0.05


@dataclass(frozen=True)
class Outcome:
    """One result per decision. `rate` is how often it is not zero, `size` how large it is then."""

    rate: float
    kind: str = "yes/no"  # yes/no | count | money | few amounts
    spread: float = 1.0  # of the logarithm of an amount of money

    @property
    def mean(self) -> float:
        if self.kind == "count":
            return self.rate * 1.5
        if self.kind == "few amounts":
            return self.rate * 13.5
        return self.rate * (math.exp(self.spread**2 / 2) if self.kind == "money" else 1.0)

    def draw(self, rng: np.random.Generator, luck: Float) -> Float:
        happened = luck < self.rate
        if self.kind == "yes/no":
            return happened.astype(float)
        if self.kind == "count":
            return happened * rng.integers(1, 3, len(luck)).astype(float)
        if self.kind == "few amounts":
            return happened * rng.choice([5.0, 20.0, 100.0], len(luck), p=[0.7, 0.25, 0.05])
        return happened * np.exp(self.spread * rng.normal(size=len(luck)))


def policy_for(metric: Metric, *others: Metric, budget: int = 1, **kw: Any) -> ReleasePolicy:
    return ReleasePolicy(
        name="stress",
        metrics=(metric, *others),
        statistics=Statistics(alpha=ALPHA, candidate_budget=budget),
        **kw,
    )


def metric(direction: str, limit: float, name: str = "m0", **kw: Any) -> Metric:
    role = "primary" if name == "m0" else "guardrail"
    return Metric(name=name, role=role, direction=direction, min_improvement=limit, **kw)  # type: ignore[arg-type]


def fortune(rng: np.random.Generator, user: Any, alike: float) -> Float:
    """Uniform numbers, of which a share is the same for all decisions of one user."""
    n = len(user)
    shared = rng.random(int(user[-1]) + 1)[user]
    return np.where(rng.random(n) < alike, shared, rng.random(n))


@dataclass(frozen=True)
class Single:
    """The candidate moves a share of all decisions to one action, and leaves the others alone."""

    n: int
    logged: float  # how often the old system took the new action
    today: Outcome
    then: Outcome
    direction: str = "decrease"
    moved: float = 1.0
    per_user: int = 1
    alike: float = 0.0  # how far the decisions of one user share their luck
    sticky: bool = False  # the old system chose once for each user
    elsewhere: Outcome | None = None  # what happens where nothing moves, if not as today
    metrics: int = 1
    budget: int = 1
    groups: int = 0  # if any, only the groups have a limit
    evidence: Evidence = field(default_factory=Evidence)

    @property
    def truth(self) -> float:
        sign = 1.0 if self.direction == "increase" else -1.0
        return sign * self.moved * (1 - self.logged) * (self.then.mean - self.today.mean)

    def data(self, seed: int) -> tuple[Batch, ReleasePolicy]:
        rng = np.random.default_rng(seed)
        n = self.n
        user = np.arange(n) // self.per_user
        action = (fortune(rng, user, float(self.sticky)) < self.logged).astype(np.int64)
        moves = rng.random(n) < self.moved
        columns = []
        for _ in range(self.metrics):
            luck = fortune(rng, user, self.alike)
            old, new = self.today.draw(rng, luck), self.then.draw(rng, luck)
            other = self.elsewhere.draw(rng, luck) if self.elsewhere else old
            columns.append(np.where(moves, np.where(action == 1, new, old), other))
        # Where nothing moves, the new action does what the old one does.
        probability = np.array([1 - self.logged, self.logged])
        candidate = np.where(moves[:, None], [0.0, 1.0], probability)
        overall, group = (-1e6, {"segment_min_improvement": self.truth}) if self.groups else (
            self.truth, {})  # fmt: skip
        policy = policy_for(
            *(metric(self.direction, overall, f"m{j}", **group) for j in range(self.metrics)),
            budget=self.budget,
            segments=Segments(columns=("group",) if self.groups else ()),
            evidence=self.evidence,
        )
        batch = Batch(
            np.column_stack([rng.normal(size=n), moves]).astype(float),
            action,
            probability[action],
            np.column_stack(columns),
            candidate,
            hash_ints(user),
            rng.integers(self.groups, size=(n, 1)) if self.groups else None,
            (tuple(f"g{i}" for i in range(self.groups)),) if self.groups else (),
        )
        return batch, policy

    def run(self, seed: int) -> tuple[bool, bool, bool]:
        batch, policy = self.data(seed)
        report = evaluate(ArraySource(batch, clustered=self.per_user > 1), policy)
        sound = all(c.passed for c in report.checks)
        # A group at its limit is not proven harmed, so approving the model is right.
        return report.verdict == "approve" and not self.groups, report.verdict == "block", sound


@dataclass(frozen=True)
class Corner:
    """The new action does harm only in a small group, and there the old system rarely took it.

    So a few decisions with a large weight carry all of the harm, and a lucky log shows none of it.
    """

    rare: float  # how often the new action was taken in the group
    usual: float = 0.2  # and elsewhere
    today: float = 0.002
    then: float = 0.2  # of the new action in the group
    direction: str = "decrease"
    share: float = 0.01  # of the group
    n: int = 50_000
    known: bool = True  # whether the features show the group
    spread: float = 0.0  # of the logarithm of an amount with mean 1; 0 is a yes/no result
    named: bool = False  # the group is a named one, and only it has a limit

    @property
    def truth(self) -> float:
        sign = 1.0 if self.direction == "increase" else -1.0
        return sign * (1 - self.rare) * (self.then - self.today) * (1 if self.named else self.share)

    def data(self, seed: int) -> tuple[Batch, ReleasePolicy]:
        rng = np.random.default_rng(seed)
        n = self.n
        inside = rng.random(n) < self.share
        chance = np.where(inside, self.rare, self.usual)
        action = (rng.random(n) < chance).astype(np.int64)
        y = (rng.random(n) < np.where(inside & (action == 1), self.then, self.today)).astype(float)
        if self.spread:
            y *= np.exp(self.spread * rng.normal(size=n) - self.spread**2 / 2)
        limit, own = (-1e6, {"segment_min_improvement": self.truth}) if self.named else (
            self.truth, {})  # fmt: skip
        policy = policy_for(
            metric(self.direction, limit, **own),
            segments=Segments(columns=("group",) if self.named else (), min_decisions=100),
        )
        return Batch(
            np.column_stack([inside * self.known, rng.normal(size=n)]).astype(float),
            action,
            np.where(action == 1, chance, 1 - chance),
            y[:, None],
            np.tile([0.0, 1.0], (n, 1)),
            hash_ints(np.arange(n)),
            inside.astype(np.int64)[:, None] if self.named else None,
            (("others", "few"),) if self.named else (),
        ), policy

    def run(self, seed: int) -> tuple[bool, bool, bool]:
        batch, policy = self.data(seed)
        report = evaluate(ArraySource(batch), policy)
        sound = all(c.passed for c in report.checks)
        return report.verdict == "approve", report.verdict == "block", sound


@dataclass(frozen=True)
class Customers:
    """A few customers make most of the decisions, and have habits of their own.

    The size of the one in place r follows 1 / r^power. With 300 customers and a power of 1.2 the
    largest one makes about a quarter of all decisions.
    """

    power: float
    level: float = 0.05  # how much the result differs between customers, whatever is chosen
    effect: float = 0.0  # standard deviation of the action effect before clipping
    number: int = 300
    n: int = 20_000
    logged: float = 0.3
    same: bool = False  # a customer always got the same action
    rate: float = 0.2
    equal: int = 0  # this many make 16% each, receiving +/- effect before clipping

    @cached_property
    def truth(self) -> float:
        """Expected gain over new populations, after clipping probabilities to [0, 1].

        For symmetric preferences the mean changes by the expected overshoot below
        zero minus the overshoot above one. The large customers have two possible
        effects, the others have normal effects. Weight both by share of decisions.
        """
        if not self.effect or self.rate == 0.5:
            return 0.0
        from scipy.integrate import quad

        def density(z: float) -> float:
            return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)

        def overshoot(distance: float) -> float:
            share = 0.16 * self.equal
            z = distance / self.effect
            normal = self.effect * density(z) - distance * math.erfc(z / math.sqrt(2)) / 2
            return share * max(0, self.effect - distance) / 2 + (1 - share) * normal

        def gain(z: float) -> float:
            p = min(0.99, max(0.01, self.rate + self.level * z))
            return density(z) * (overshoot(p) - overshoot(1 - p))

        # Split at each kink from clipping the baseline and the two-point effects.
        cuts = [0.01, 0.99, self.effect, 1 - self.effect]
        points = [(x - self.rate) / self.level for x in cuts] if self.level else []
        return (1 - self.logged) * quad(gain, -10, 10, points=points, epsabs=1e-12)[0]

    def data(self, seed: int) -> tuple[Batch, ReleasePolicy]:
        rng = np.random.default_rng(seed)
        size = 1 / np.arange(1, self.number + 1) ** self.power
        if self.equal:
            size[: self.equal] = 0
            size *= (1 - 0.16 * self.equal) / size.sum()
            size[: self.equal] = 0.16
        user = rng.choice(self.number, self.n, p=size / size.sum())
        level = np.clip(self.rate + self.level * rng.normal(size=self.number), 0.01, 0.99)
        effect = self.effect * rng.normal(size=self.number)
        effect[: self.equal] = self.effect * rng.choice([-1, 1], size=self.equal)
        drawn = rng.random(self.number)[user] if self.same else rng.random(self.n)
        action = (drawn < self.logged).astype(np.int64)
        y = rng.random(self.n) < np.clip(level[user] + effect[user] * action, 0, 1)
        return Batch(
            rng.normal(size=(self.n, 2)),
            action,
            np.where(action == 1, self.logged, 1 - self.logged),
            y.astype(float)[:, None],
            np.tile([0.0, 1.0], (self.n, 1)),
            hash_ints(user + 1000 * seed),
        ), policy_for(metric(UP, self.truth))

    def run(self, seed: int) -> tuple[bool, bool, bool]:
        batch, policy = self.data(seed)
        report = evaluate(ArraySource(batch, clustered=True), policy)
        sound = all(c.passed for c in report.checks)
        return report.verdict == "approve", report.verdict == "block", sound


@dataclass(frozen=True)
class Pair:
    """Equally good candidates, each always taking its own action."""

    n: int
    logged: tuple[float, ...]  # how often each candidate's action was taken; the rest is another
    result: Outcome
    direction: str = "decrease"
    per_user: int = 1
    alike: float = 0.0
    moved: float = 1.0

    def compared(self, seed: int) -> tuple[Comparison, bool]:
        """What `compare` says, and whether every check accepted the log."""
        rng = np.random.default_rng(seed)
        n, k = self.n, len(self.logged)
        shares = np.array([*self.logged, 1 - sum(self.logged)])
        action = rng.choice(k + 1, size=n, p=shares)
        user = np.arange(n) // self.per_user
        y = self.result.draw(rng, fortune(rng, user, self.alike))
        moves = rng.random(n) < self.moved
        policy = policy_for(metric(self.direction, -1e6))
        x = np.column_stack([rng.normal(size=n), moves]).astype(float)
        reports = []
        for j in range(k):
            chosen = np.zeros(k + 1)
            chosen[j] = 1
            candidate = np.where(moves[:, None], chosen, shares)
            batch = Batch(x, action, shares[action], y[:, None], candidate, hash_ints(user))
            reports.append((f"c{j}", evaluate(ArraySource(batch, self.per_user > 1), policy)))
        return compare(reports), all(c.passed for _, r in reports for c in r.checks)

    def run(self, seed: int) -> tuple[bool, bool, bool]:
        """Did it name the rarely logged candidate as better, another one, was the log sound?"""
        result, sound = self.compared(seed)
        winners = [p.better for p in result.pairs if p.better]
        return "c0" in winners, any(w != "c0" for w in winners), sound


@dataclass(frozen=True)
class Lists:
    """Three positions. The candidate shows a new item, rarely shown before, at some of them."""

    n: int
    logged: float
    today: Outcome
    then: Outcome
    changed: int = 3  # positions with the new item
    direction: str = "decrease"
    whole: bool = False  # one yes/no outcome for the list, instead of one per position
    moved: float = 1.0

    def report(self, seed: int) -> tuple[dict[str, Any], float]:
        """The report, and the true improvement."""
        rng = np.random.default_rng(seed)
        n = self.n
        touched = np.arange(3) < self.changed
        moves = rng.random(n) < self.moved
        new = (rng.random((n, 3)) < self.logged) & touched
        weight = np.where(new, 1 / self.logged, np.where(touched, 0.0, 1.0))
        weight = np.where(moves[:, None], weight, 1.0)
        sign = 1.0 if self.direction == "increase" else -1.0
        truth = sign * self.moved * (1 - self.logged) * (self.then.mean - self.today.mean)
        if self.whole:
            # Each new item adds its part of the difference.
            part = (self.then.rate - self.today.rate) / self.changed
            rate = self.today.rate + part * (new & moves[:, None]).sum(axis=1)
            y = np.repeat((rng.random(n) < rate).astype(float)[:, None], 3, axis=1)
        else:
            old = self.today.draw(rng, rng.random(3 * n)).reshape(n, 3)
            then = self.then.draw(rng, rng.random(3 * n)).reshape(n, 3)
            y = np.where(new & moves[:, None], then, old)
            truth *= self.changed
        report = judge_slates(
            [
                SlateBatch(
                    weight,
                    y[:, :, None],
                    np.ones((n, 3), bool),
                    hash_ints(np.arange(n)),
                    0.0,
                    3 * n,
                )
            ],
            policy_for(metric(self.direction, truth)),
            outcomes="list" if self.whole else "position",
        )
        return report, truth

    def run(self, seed: int) -> tuple[bool, bool, bool]:
        return _read(self.report(seed)[0])


@dataclass(frozen=True)
class Numbers:
    """Prices from 0 to 10 at random. The result does not depend on them, so nothing changes."""

    n: int
    price: float
    result: Outcome
    direction: str = "decrease"

    def run(self, seed: int) -> tuple[bool, bool, bool]:
        rng = np.random.default_rng(seed)
        n = self.n
        action = rng.uniform(0, 10, n)
        y = self.result.draw(rng, rng.random(n))[:, None]
        report = judge_numbers(
            [
                NumberBatch(
                    action, np.full(n, 0.1), np.full(n, self.price), y, hash_ints(np.arange(n))
                )
            ],
            policy_for(metric(self.direction, 0.0)),
            bandwidth=bandwidth_for(float(action.std()), n),
            low=0.0,
            high=10.0,
        )
        return _read(report)


@dataclass(frozen=True)
class Shop:
    """Five actions and policies that differ from row to row, so every weight is another one.

    The candidate turns some customers towards an action that is rarely logged, and `hot` is how
    often something happens there for them.
    """

    n: int
    rate: float
    hot: float
    everyone: float = 0.0  # how far all customers are turned, on the scale of the logits
    some: float = 0.0  # how far the sixth of them with a high second feature is turned
    spread: float = 0.0  # of the logarithm of an amount of money; 0 is a yes/no result
    direction: str = "decrease"
    active: bool = False  # 3,000 users, a few of them with very many decisions and shared luck
    groups: int = 0
    larger: float = 1.0  # how many times as large an amount is under the rarely logged action
    rare: float = -1.2  # the logit of that action in the old system

    def policies(self, x: Float) -> tuple[Float, Float]:
        old = np.tile([1.2, 0.8, 0.5, -0.4, self.rare], (len(x), 1))
        old[:, 1] += 0.6 * x[:, 0]
        old[:, 3] -= 0.4 * x[:, 1]
        new = old.copy()
        new[:, 4] += self.everyone + self.some * (x[:, 1] > 1)
        logged, candidate = (np.exp(z) / np.exp(z).sum(axis=1, keepdims=True) for z in (old, new))
        return 0.97 * logged + 0.03 / 5, 0.97 * candidate + 0.03 / 5

    def chance(self, x: Float) -> Float:
        out = np.full((len(x), 5), self.rate)
        out[x[:, 1] > 1, 4] = self.hot
        return np.clip(out * np.exp(0.3 * x[:, [0]]), 0, 0.999)

    @property
    def truth(self) -> float:
        """By numerical integration over both features, split where the policies jump."""
        node, share = np.polynomial.hermite_e.hermegauss(60)
        step, width = np.polynomial.legendre.leggauss(80)
        second = np.concatenate([(step + 1) * 4.5 - 8, (step + 1) * 3.5 + 1])
        density = np.concatenate([width * 4.5, width * 3.5]) * np.exp(-(second**2) / 2)
        x = np.column_stack([np.repeat(node, 160), np.tile(second, 60)])
        logged, candidate = self.policies(x)
        amount = np.array([1, 1, 1, 1, self.larger])
        change = ((candidate - logged) * self.chance(x) * amount).sum(axis=1)
        size = math.exp(self.spread**2 / 2) if self.spread else 1.0
        sign = 1.0 if self.direction == "increase" else -1.0
        return sign * size * float(np.average(change, weights=np.outer(share, density).ravel()))

    def data(self, seed: int) -> tuple[Batch, ReleasePolicy]:
        rng = np.random.default_rng(seed)
        n, users = self.n, 3000
        x = rng.normal(size=(n, 2))
        logged, candidate = self.policies(x)
        action = np.minimum((rng.random((n, 1)) > logged.cumsum(axis=1)).sum(axis=1), 4)
        user, luck = np.arange(n), rng.random(n)
        if self.active:
            often = 1 / np.arange(1, users + 1) ** 0.7
            user = rng.choice(users, n, p=often / often.sum())
            luck = np.where(rng.random(n) < 0.8, rng.random(users)[user], luck)
        y = (luck < self.chance(x)[np.arange(n), action]).astype(float)
        if self.spread:
            y *= np.exp(self.spread * rng.normal(size=n)) * np.where(action == 4, self.larger, 1)
        overall, group = (-1e6, {"segment_min_improvement": self.truth}) if self.groups else (
            self.truth, {})  # fmt: skip
        policy = policy_for(
            metric(self.direction, overall, **group),
            segments=Segments(columns=("group",) if self.groups else ()),
        )
        batch = Batch(
            x,
            action,
            logged[np.arange(n), action],
            y[:, None],
            candidate,
            hash_ints(user),
            rng.integers(self.groups, size=(n, 1)) if self.groups else None,
            (tuple(f"g{i}" for i in range(self.groups)),) if self.groups else (),
        )
        return batch, policy

    def run(self, seed: int) -> tuple[bool, bool, bool]:
        batch, policy = self.data(seed)
        report = evaluate(ArraySource(batch, clustered=self.active), policy)
        sound = all(c.passed for c in report.checks)
        return report.verdict == "approve" and not self.groups, report.verdict == "block", sound


def _read(report: dict[str, Any]) -> tuple[bool, bool, bool]:
    sound = all(c["passed"] for c in report["checks"])
    return report["verdict"] == "approve", report["verdict"] == "block", sound


World = Single | Corner | Customers | Pair | Lists | Numbers | Shop


def money(rate: float, spread: float) -> Outcome:
    return Outcome(rate, "money", spread)


def yes(rate: float) -> Outcome:
    return Outcome(rate)


def count(rate: float) -> Outcome:
    return Outcome(rate, "count")


def few(rate: float) -> Outcome:
    return Outcome(rate, "few amounts")


UP = "increase"
CASES: dict[str, World] = {
    # One yes/no result, the whole candidate on one action.
    "yes/no, common": Single(10_000, 0.3, yes(0.2), yes(0.25)),
    "yes/no, rare": Single(10_000, 0.06, yes(0.003), yes(0.013)),
    "yes/no, very rare": Single(40_000, 0.05, yes(0.001), yes(0.003)),
    "yes/no, rare, unchanged": Single(20_000, 0.05, yes(0.008), yes(0.008)),
    "yes/no, rare conversion": Single(10_000, 0.06, yes(0.013), yes(0.013), UP),
    "yes/no, rare conversion falls": Single(10_000, 0.1, yes(0.02), yes(0.01), UP),
    "yes/no, near-certain success": Single(10_000, 0.06, yes(0.997), yes(0.987), UP),
    "yes/no, near-certain failure": Single(10_000, 0.06, yes(0.987), yes(0.987)),
    "yes/no, weak overlap": Single(40_000, 0.02, yes(0.01), yes(0.02)),
    # Only some decisions change, so harm sits where the weights are largest.
    "part moves, 50%": Single(10_000, 0.05, yes(0.003), yes(0.02), moved=0.5),
    "part moves, 20%": Single(20_000, 0.05, yes(0.003), yes(0.02), moved=0.2),
    "part moves, 10%": Single(40_000, 0.05, yes(0.003), yes(0.02), moved=0.1),
    "part moves, 10%, rarer action": Single(60_000, 0.02, yes(0.003), yes(0.03), moved=0.1),
    "part moves, 5%": Single(60_000, 0.05, yes(0.003), yes(0.03), moved=0.05),
    "part moves, 10%, conversion": Single(40_000, 0.05, yes(0.02), yes(0.02), UP, moved=0.1),
    "part moves, near-certain success": Single(40_000, 0.05, yes(0.997), yes(0.98), UP, moved=0.1),
    "part moves, common elsewhere": Single(
        40_000, 0.05, yes(0.003), yes(0.02), moved=0.1, elsewhere=yes(0.5)
    ),
    "part moves, larger costs there": Single(
        40_000, 0.05, money(0.05, 1.5), money(0.06, 1.5), moved=0.1, elsewhere=yes(0.5)
    ),
    # Decisions of one user share their luck.
    "users, 20 decisions": Single(20_000, 0.1, yes(0.01), yes(0.02), per_user=20, alike=0.9),
    "users, 100 decisions": Single(40_000, 0.1, yes(0.01), yes(0.02), per_user=100, alike=0.9),
    "users, 150 users": Single(30_000, 0.2, yes(0.05), yes(0.08), per_user=200, alike=0.9),
    "users, 400 users, common": Single(20_000, 0.3, yes(0.2), yes(0.25), per_user=50, alike=0.9),
    "users, 100 decisions, success": Single(
        40_000, 0.1, yes(0.99), yes(0.98), UP, per_user=100, alike=0.9
    ),
    "users, same action each time": Single(
        40_000, 0.1, yes(0.01), yes(0.02), per_user=20, alike=0.9, sticky=True
    ),
    "users, same action, luck apart": Single(
        20_000, 0.1, yes(0.01), yes(0.02), per_user=20, sticky=True
    ),
    "users, 20 decisions, cost": Single(
        40_000, 0.1, money(0.05, 1.0), money(0.06, 1.0), per_user=20, alike=0.9
    ),
    # More than two values.
    "count, rare": Single(10_000, 0.06, count(0.003), count(0.013)),
    "count, rare, part moves": Single(40_000, 0.05, count(0.003), count(0.02), moved=0.1),
    "money, cost, mild": Single(10_000, 0.1, money(0.3, 1.0), money(0.35, 1.0)),
    "money, cost, wide": Single(10_000, 0.1, money(0.1, 1.5), money(0.12, 1.5)),
    "money, cost, rare": Single(10_000, 0.06, money(0.01, 1.0), money(0.02, 1.0)),
    "money, cost, huge values": Single(20_000, 0.1, money(0.05, 2.0), money(0.06, 2.0)),
    "money, cost, part moves": Single(40_000, 0.05, money(0.05, 1.0), money(0.08, 1.0), moved=0.1),
    "money, revenue, mild": Single(10_000, 0.1, money(0.3, 1.0), money(0.27, 1.0), UP),
    "money, revenue, huge values": Single(20_000, 0.1, money(0.05, 2.0), money(0.05, 2.0), UP),
    "money, revenue, part moves": Single(
        40_000, 0.05, money(0.05, 1.5), money(0.05, 1.5), UP, moved=0.1
    ),
    "money, cost, weak overlap": Single(40_000, 0.02, money(0.05, 1.0), money(0.06, 1.0)),
    "money, cost of every decision, wide": Single(10_000, 0.1, money(1, 1.0), money(1, 1.0)),
    "money, cost of every decision, huge": Single(10_000, 0.1, money(1, 2.0), money(1, 2.0)),
    "money, few amounts": Single(20_000, 0.1, few(0.02), few(0.03)),
    "money, few amounts, part moves": Single(40_000, 0.05, few(0.02), few(0.04), moved=0.1),
    "users, 100 decisions, wide cost": Single(
        40_000, 0.1, money(0.02, 1.5), money(0.03, 1.5), per_user=100, alike=0.9
    ),
    "users, same action, cost": Single(
        40_000, 0.1, money(0.05, 1.0), money(0.06, 1.0), per_user=20, alike=0.9, sticky=True
    ),
    # Amounts are larger or differ more under the new action than anywhere else. These break the
    # promise, see "Known limits" in docs/DESIGN.md.
    "unseen, larger costs with the new action": Single(
        20_000, 0.1, money(0.05, 0.5), money(0.05, 1.5)
    ),
    "unseen, larger costs, part moves": Single(
        40_000, 0.05, money(0.05, 0.5), money(0.05, 1.5), moved=0.1
    ),
    "unseen, wider costs, 360 seen": Single(40_000, 0.3, money(0.03, 1.4), money(0.03, 1.8)),
    "unseen, wider costs, 60 seen": Single(20_000, 0.1, money(0.03, 1.0), money(0.03, 1.6)),
    "unseen, wider revenue": Single(20_000, 0.1, money(0.01, 1.4), money(0.01, 2.0), UP),
    "unseen, more and wider revenue, part moves": Single(
        10_000, 0.05, money(0.1, 0.7), money(0.15, 1.3), UP, moved=0.1
    ),
    "unseen, shop, costs 4 times larger, short log": Shop(
        10_000, 0.01, 0.005, everyone=2, spread=0.3, larger=4, rare=-2.2
    ),
    "unseen, shop, huge costs 6 times larger": Shop(
        40_000, 0.03, 0.015, everyone=2, spread=1.8, larger=6, rare=0.3
    ),
    # Weights that vary from row to row.
    "shop, rare failure, some customers": Shop(30_000, 0.004, 0.02, some=3.5),
    "shop, rare failure, everyone": Shop(20_000, 0.004, 0.008, everyone=1),
    "shop, very rare failure": Shop(60_000, 0.001, 0.004, 0.5, 3),
    "shop, failures, very active users": Shop(30_000, 0.01, 0.03, 0.3, 3, active=True),
    "shop, huge costs, some customers": Shop(30_000, 0.05, 0.08, some=3.5, spread=1.8),
    "shop, costs, very active users": Shop(30_000, 0.05, 0.07, 0.3, 3, spread=1, active=True),
    "shop, revenue, huge orders": Shop(30_000, 0.05, 0.05, 0.5, 3, spread=1.8, direction=UP),
    "shop, costs 4 times larger, some customers": Shop(
        30_000, 0.05, 0.05, some=3.5, spread=1, larger=4
    ),
    "shop, costs 4 times larger, everyone": Shop(30_000, 0.05, 0.05, 0.5, 2, spread=1, larger=4),
    "shop, costs 8 times larger, some customers": Shop(
        30_000, 0.05, 0.05, some=3.5, spread=1, larger=8
    ),
    "shop, costs 3 times larger, longer log": Shop(
        60_000, 0.05, 0.05, some=3.5, spread=1, larger=3
    ),
    "shop, rare conversions": Shop(20_000, 0.01, 0.015, 0.3, 3, direction=UP),
    "shop, common conversions": Shop(10_000, 0.2, 0.25, 0.3, 2, direction=UP),
    "shop, 10 groups, rare conversions": Shop(40_000, 0.02, 0.02, 0.3, 2, direction=UP, groups=10),
    # The new action does harm (or good) only where the log rarely shows it.
    "corner, logged 2%": Corner(0.02),
    "corner, logged 1%": Corner(0.01),
    "corner, logged 5%": Corner(0.05),
    "corner, harm in every second decision": Corner(0.02, then=0.5),
    "corner, no feature shows it": Corner(0.02, known=False),
    "corner, sales rise there": Corner(0.02, direction=UP),
    "corner, costs": Corner(0.02, spread=0.5),
    "corner, costs, a few huge": Corner(0.02, spread=1.8),
    "corner, costs, logged 5%": Corner(0.05, spread=1.0),
    # A few customers make most of the decisions.
    "large customers, one makes a quarter": Customers(1.2, effect=0.05),
    "large customers, each likes other models": Customers(1.2, effect=0.15, rate=0.5),
    "large customers, same action each time": Customers(1.2, same=True),
    "large customers, other tastes, same action each time": Customers(
        1.2, effect=0.15, same=True, rate=0.5
    ),
    "large customers, one makes 40%, other tastes, same action": Customers(
        1.5, effect=0.15, same=True, rate=0.5
    ),
    "large customers, 3,000 of them": Customers(1.2, effect=0.05, number=3000, n=30_000),
    "large customers, one makes 40%": Customers(1.5, effect=0.05),
    "large customers, one makes 9%": Customers(0.8, effect=0.05),
    "large customers, three of 16% who gain or lose 10 points": Customers(0, effect=0.1, equal=3),
    # Several metrics, several candidates.
    "metrics, 5 rare guardrails": Single(10_000, 0.06, yes(0.003), yes(0.013), metrics=5),
    "budget of 3, rare": Single(10_000, 0.06, yes(0.003), yes(0.013), budget=3),
    "budget of 3, part moves": Single(40_000, 0.05, yes(0.003), yes(0.02), moved=0.1, budget=3),
    "budget of 20, rare": Single(10_000, 0.06, yes(0.003), yes(0.013), budget=20),
    # Groups: a block is wrong, because no group is beyond its limit.
    "groups, 5 common": Single(20_000, 0.2, yes(0.2), yes(0.25), groups=5),
    "groups, 20 rare failures": Single(40_000, 0.1, yes(0.01), yes(0.02), groups=20),
    "groups, 20 rare conversions": Single(40_000, 0.1, yes(0.02), yes(0.02), UP, groups=20),
    "groups, 50 rare conversions": Single(60_000, 0.1, yes(0.01), yes(0.01), UP, groups=50),
    "groups, 20 revenue": Single(40_000, 0.1, money(0.05, 1.0), money(0.05, 1.0), UP, groups=20),
    "groups, 10, users, conversions": Single(
        60_000, 0.1, yes(0.05), yes(0.05), UP, per_user=20, alike=0.9, groups=10
    ),
    "groups, 20 near-certain failures": Single(40_000, 0.1, yes(0.98), yes(0.98), groups=20),
    # compare: the first candidate is the rarely logged one.
    "pair, rare": Pair(10_000, (0.06, 0.5), yes(0.013)),
    "pair, rarer": Pair(20_000, (0.05, 0.5), yes(0.008)),
    "pair, rare conversion": Pair(20_000, (0.05, 0.5), yes(0.008), UP),
    "pair, equally logged": Pair(20_000, (0.3, 0.3), yes(0.01)),
    "pair, common": Pair(10_000, (0.06, 0.5), yes(0.2)),
    "pair, near-certain": Pair(20_000, (0.05, 0.5), yes(0.992), UP),
    "pair, part moves": Pair(60_000, (0.05, 0.5), yes(0.01), moved=0.1),
    "pair, cost": Pair(20_000, (0.05, 0.5), money(0.05, 1.0)),
    "pair, revenue": Pair(20_000, (0.05, 0.5), money(0.05, 1.0), UP),
    "pair, users": Pair(40_000, (0.1, 0.4), yes(0.02), per_user=100, alike=0.9),
    "pair, five candidates": Pair(20_000, (0.06, 0.1, 0.2, 0.2, 0.3), yes(0.013)),
    # Ranked lists and prices.
    "lists, rare, all positions": Lists(10_000, 0.06, yes(0.003), yes(0.013)),
    "lists, rare, one position": Lists(20_000, 0.06, yes(0.003), yes(0.013), changed=1),
    "lists, rare, part moves": Lists(40_000, 0.06, yes(0.003), yes(0.02), changed=1, moved=0.1),
    "lists, rare clicks": Lists(10_000, 0.06, yes(0.013), yes(0.013), direction=UP),
    "lists, cost": Lists(10_000, 0.06, money(0.05, 1.0), money(0.06, 1.0)),
    "lists, whole, rare": Lists(20_000, 0.1, yes(0.003), yes(0.02), changed=1, whole=True),
    "lists, whole, two changes": Lists(40_000, 0.2, yes(0.003), yes(0.02), changed=2, whole=True),
    "prices, rare failure": Numbers(20_000, 5.0, yes(0.008)),
    # At the edge 20,000 decisions are too few: the gate refuses to answer.
    "prices, rare failure at the edge": Numbers(120_000, 0.0, yes(0.008)),
    "prices, rare conversion": Numbers(20_000, 5.0, yes(0.008), UP),
    "prices, cost": Numbers(20_000, 5.0, money(0.05, 1.0)),
}


def one(job: tuple[str, int]) -> tuple[bool, bool, bool]:
    return CASES[job[0]].run(job[1])


def error_of(rate: float, trials: int) -> float:
    """Half of a 95% interval around a measured share."""
    return 1.96 * math.sqrt(max(rate * (1 - rate), 1 / trials) / trials)


def measure(
    names: list[str], trials: int, seed: int, workers: int, show: Callable[[dict[str, Any]], None]
) -> list[dict[str, Any]]:
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for name in names:
            jobs = [(name, seed + i) for i in range(trials)]
            runs = np.array(list(pool.map(one, jobs, chunksize=max(trials // 100, 1))))
            first, second, sound = (float(v) for v in runs.mean(axis=0))
            row: dict[str, Any] = {"case": name, "log_accepted": sound}
            if isinstance(CASES[name], Pair):
                worst = float((runs[:, 0] | runs[:, 1]).mean())
                row |= {"wrong_winner": worst, "rarely_logged_wins": first}
            else:
                worst = max(first, second)
                row |= {"approved": first, "blocked": second}
            row["error"] = error_of(worst, trials)
            row["above"] = worst - row["error"] > ALPHA
            rows.append(row)
            show(row)
    return rows


def show(row: dict[str, Any]) -> None:
    if "wrong_winner" in row:
        text = f"wrong winner {row['wrong_winner']:.1%}, of these rarely logged "
        text += f"{row['rarely_logged_wins']:.1%}"
    else:
        text = f"approved {row['approved']:5.1%}  blocked {row['blocked']:5.1%}"
    print(
        f"  {row['case']:<34}{text:<48}+-{row['error']:.1%}  "
        f"log accepted {row['log_accepted']:4.0%}{'  <-- above 5%' if row['above'] else ''}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", default="", help="cases whose name contains this; '|' for or")
    parser.add_argument("--json", type=Path, help="save the results here")
    args = parser.parse_args()
    names = [c for c in CASES if any(part in c for part in args.only.split("|"))]
    print(f"{args.trials} logs per case, seeds from {args.seed}; at most {ALPHA:.0%} may be wrong")
    began = time.perf_counter()
    rows = measure(names, args.trials, args.seed, args.workers, show)
    save(args.json, "stress.py", rows, trials=args.trials, seed=args.seed, alpha=ALPHA)
    print(f"{time.perf_counter() - began:.0f} s, {args.workers} processes")


if __name__ == "__main__":
    main()
