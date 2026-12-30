"""Known conditional means, a randomized logger and an independent randomized replay."""

from dataclasses import asdict

import numpy as np

from hindsight.config import Columns, Drift, Metric, ReleasePolicy, Segments, rules_id
from hindsight.data import ArraySource, Batch, hash_ints
from hindsight.gate import evaluate

SHOP = "Kite Orchard"
ROUTER = "Fable Switch"
SAAS = "Moss Calendar"
APPROVE = "approve"
BLOCK = "block"
REFUSE = "insufficient_evidence"

# Predeclared acceptance outcomes. Keep the original targets even on fresh seeds.
CASES = {
    SHOP: {
        "better": APPROVE,
        "worse": BLOCK,
        "tablet": BLOCK,
        "region": BLOCK,
        "unsupported": REFUSE,
        "bad-probability": REFUSE,
        "complaints": BLOCK,
        "tiny": REFUSE,
    },
    ROUTER: {
        "efficient": APPROVE,
        "metered-control": REFUSE,
        "quality": BLOCK,
        "outage": BLOCK,
        "extreme": REFUSE,
        "specialist": BLOCK,
        "unexplored": REFUSE,
        "feedback": REFUSE,
        "complex": BLOCK,
    },
    SAAS: {
        "dominant": REFUSE,
        "opposing": REFUSE,
        "enterprise": BLOCK,
        "time": REFUSE,
        "existing": BLOCK,
        "delayed": BLOCK,
        "shift": APPROVE,
    },
}


def router_contract(case, exploration, controls):
    """Price schedule and logger design, fixed before any simulated observations."""
    # The metered control has the exact same data generator as the fixed-fee
    # efficient route. Its contract still permits large unseen bills.
    metered = case in ("metered-control", "extreme")
    premium = 0.6 * (1 - exploration) / controls
    general = 0.4 * (1 - exploration)
    return {
        "maximum": 1_000_000.0 if metered else 6.0,
        "min_propensity": min(premium, general, exploration),
    }


def synthetic(
    company,
    case,
    seed,
    n,
    share=0.15,
    customers=None,
    exploration=0.3,
    strict=None,
    *,
    controls=1,
    binary_scale=1.0,
    adoption=1.0,
):
    """Hold contexts fixed and change the policy. Positive effects always mean better."""
    if strict is None:
        strict = company == SHOP
    contract = router_contract(case, exploration, controls) if company == ROUTER else None
    context, logger, test = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
    clustered = company == SAAS
    users = (customers or n // 3) if clustered else n
    unit = np.arange(n) % users
    if case in ("dominant", "opposing"):
        unit[: 3 * n // 4] %= 3 if case == "opposing" else 1
        context.shuffle(unit)
    activity = context.random(users)[unit]
    small = context.random(users)[unit] < share
    rare = context.random(users)[unit] < share / 2
    labels = {}
    metrics = []
    means = []

    def add(name, mean, limit=0, group=None, lower=False, binary=True):
        metrics.append(
            Metric(
                name=name,
                role="guardrail" if metrics else "primary",
                direction="decrease" if lower else "increase",
                min_improvement=limit,
                segment_min_improvement=group,
                bounded_cost=contract if name == "cost" else None,
            )
        )
        means.append((mean * binary_scale if binary else mean, binary))

    def column(a, b):
        return np.column_stack([np.broadcast_to(v, n) for v in (a, b)])

    old = np.array([1 - exploration, exploration])
    new = np.broadcast_to([0.0, 1.0], (n, 2))
    if company == SHOP:
        if case == "tiny":
            small = np.arange(n) < 12
        labels = {"device": (small, ("phone", "tablet")), "region": (rare, ("west", "east"))}
        if case == "unsupported":
            old = np.array([1.0, 0.0])
        bad = {"tablet": small, "tiny": small, "region": rare}.get(case, case == "worse")
        baseline = 0.32 + activity * 0.05
        add("converted", column(baseline, baseline + np.where(bad, -0.28, 0.16)), group=-0.04)
        add("complained", column(0.04, 0.19 if case == "complaints" else 0.04), -0.04, lower=True)
        add("returned", column(0.06, 0.06), -0.04, lower=True)
    elif company == ROUTER:
        # Premium, general and economy. The new router keeps premium on long inputs.
        labels = {"task": (small, ("routine", "specialized")), "account": (rare, ("basic", "pro"))}
        context_length = (activity * 8000).astype(int)
        long = context_length >= 7000
        labels["length"] = (long, ("short", "complex"))
        old = np.array([0.6 * (1 - exploration), 0.4 * (1 - exploration), exploration])
        if case == "unexplored":
            old = np.array([0.6, 0.4, 0.0])
        new = np.eye(3)[np.where(long & (case != "complex"), 0, np.where(rare, 1, 2))]
        cost = np.broadcast_to([6.0, 3.0, 1.0], (n, 3))
        severe = np.broadcast_to([0.002, 0.003, 0.004], (n, 3)).copy()
        quality = np.broadcast_to([0.96, 0.95, 0.94], (n, 3)).copy()
        if case == "extreme":
            cost = cost.copy()
            # A tiny set of requests typically unseen on the economy route.
            cost[:2, 2] = n * 0.75
        if cost.max() > contract["maximum"]:
            raise ValueError("Synthetic price exceeds the predeclared tariff ceiling")
        if case in ("quality", "feedback"):
            quality[:, 2] = 0.50
        if case == "specialist":
            quality[small, 2] = 0.35
            quality[~small, 2] = 0.995
        if case == "outage":
            severe[:, 2] = 0.04
        if case == "complex":
            severe[long, 2] = 0.25
        add("cost", cost, lower=True, binary=False)
        add("quality", quality, -0.08, -0.12)
        add("failure", severe, -0.01, -0.04, lower=True)
        add(
            "latency",
            np.broadcast_to([800.0, 600.0, 240.0], (n, 3)),
            -100,
            lower=True,
            binary=False,
        )
    else:
        tier = context.choice(4, users, p=[0.35, 0.25, 0.30, 0.10])[unit]
        labels = {
            "plan": (tier, ("monthly", "annual", "free", "enterprise")),
            "tenure": (small, ("new", "existing")),
        }
        baseline = 0.5 + 0.1 * activity
        bad = {
            "enterprise": tier == 3,
            "existing": small,
            "time": np.arange(n) >= n * 0.65,
            "opposing": unit == 0,
        }.get(case, case == "delayed")
        add("retained", column(baseline, baseline + np.where(bad, -0.35, 0.20)), group=-0.05)
        add("engaged", column(0.38, 0.58), -0.05)

    # Extra arms are equivalent copies of the first control. Preserve its total mass.
    if controls > 1:
        indices = [0] * controls + list(range(1, len(old)))
        old = old[indices]
        old[:controls] /= controls
        new = new[:, indices]
        new[:, :controls] /= controls
        means = [(mu[:, indices], binary) for mu, binary in means]
    if adoption != 1:
        new = adoption * new + (1 - adoption) * old
    rows = np.arange(n)
    a = logger.choice(len(old), n, p=old)
    target = new.argmax(axis=1)
    randomized_target = target
    if adoption != 1 or controls > 1:
        randomized_target = (
            (test.random((n, 1)) > new.cumsum(axis=1)).sum(axis=1).clip(max=len(old) - 1)
        )
    assigned = test.random(users)[unit] < 0.5
    randomized = np.where(assigned, randomized_target, test.choice(len(old), n, p=old))
    observations, truth, ab = [], [], []
    for m, (mu, binary) in zip(metrics, means, strict=True):

        def sample(rng, action, mu=mu, binary=binary):
            chosen = mu[rows, action]
            return (rng.random(n) < chosen).astype(float) if binary else chosen

        observations.append(sample(logger, a))
        truth.append(m.sign * ((mu * new).sum(axis=1) - (mu * old).sum(axis=1)))
        y = sample(test, randomized)
        # Horvitz-Thompson with known half-probability assignment, even for clusters.
        ab.append(float(m.sign * 2 * np.where(assigned, y, -y).mean()))
    outcomes = np.column_stack(observations)
    keep = np.ones(n, dtype=bool)
    if case == "feedback":
        # Splitting the premium arm shifts the economy route to the last index.
        keep = ~((a == len(old) - 1) & (outcomes[:, 1] == 0))
    p = old[a]
    if case == "bad-probability":
        p = np.full(n, 0.5)
    seg = np.column_stack([x for x, _ in labels.values()]).astype(np.int64)
    values = tuple(v for _, v in labels.values())
    batch = Batch(
        activity[keep, None],
        a[keep],
        p[keep],
        outcomes[keep],
        new[keep],
        hash_ints(unit[keep]),
        seg[keep],
        values,
    )
    options = {}
    if strict:
        options["required"] = [{"column": "device", "value": "tablet", "metrics": ["converted"]}]
    policy = ReleasePolicy(
        name=case,
        columns=Columns(cluster="user" if clustered else None, features=("activity",)),
        metrics=tuple(metrics),
        segments=Segments(columns=tuple(labels), **options),
        drift=Drift() if case == "time" else None,
    )
    report = evaluate(ArraySource(batch, clustered=clustered), policy)
    summary = {}
    for i, (m, e) in enumerate(zip(metrics, report.estimates.metrics, strict=True)):
        effect = float(truth[i].mean())
        ips = (new[rows, a] / p - 1) * outcomes[:, i]
        summary[m.name] = dict(
            truth=effect,
            ab=ab[i],
            ips=float(m.sign * ips[keep].mean()),
            dr=asdict(e.dr),
            error=e.dr.estimate - effect,
            covered=e.dr.low <= effect <= e.dr.high,
            outcome=report.metric_outcomes[i],
        )
    groups = []
    for group in report.estimates.segments:
        codes, names = labels[group.column]
        mask = codes == names.index(group.value)
        for i, metric in enumerate(group.metrics):
            if metric.limit is not None:
                groups.append(
                    dict(
                        column=group.column,
                        value=group.value,
                        metric=metric.name,
                        truth=float(truth[i][mask].mean()),
                        outcome=metric.outcome,
                        n=group.decisions,
                    )
                )
    result = dict(
        company=company,
        case=case,
        seed=seed,
        n=n,
        observed=int(keep.sum()),
        strict=strict,
        rules_id=rules_id(policy),
        bounded_cost=contract,
        users=len(np.unique(unit)),
        largest_user_share=float(np.unique(unit, return_counts=True)[1].max() / n),
        effective_users=report.estimates.diagnostics.decisions
        / report.estimates.diagnostics.busy_unit
        if clustered
        else None,
        logger=old.tolist(),
        expected=CASES[company][case],
        verdict=report.verdict.value,
        reason=report.summary,
        metrics=summary,
        groups=groups,
        failed_checks=[c.name for c in report.checks if not c.passed],
        cost_check=next(
            (c.detail for c in report.checks if c.name == "Bounded cost improvement"), None
        ),
    )
    if case == "shift":
        result["future_truth"] = float((1 - exploration) * -0.35 * adoption * binary_scale)
    return result
