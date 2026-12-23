"""Learn a better policy from a decision log, then let the gate judge it on unseen decisions.

The log is split by unit. One part learns and chooses every setting; the other is written out as
an ordinary log plus candidate file, so a suggestion never marks its own work. Nothing measured
on the learning part is returned as an estimate of how good the suggestion is.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .config import ReleasePolicy, rules_id
from .data import PROB_PREFIX, Batch, FileSource, Float, Hash, Int, _read, hash_ints
from .engine import _RewardModel
from .errors import ContractError
from .gate import evaluate
from .quantiles import expit

FORMAT = "hindsight-policy/1"
HELD_LOG, CANDIDATE, ARTEFACT = "heldout_log.parquet", "candidate.parquet", "policy.json"
NO_IMPROVEMENT = "no safe improvement found"
# Fixed, and never derived from the seed: otherwise one could retry seeds until the held-out part
# happens to approve. It also keeps the candidate budget attached to the same held-out log.
SPLIT_SALT = np.uint64(0xA5C3_96E1_5B7D_2F49)
MIXES = (0.9, 0.75, 0.5, 0.25, 0.1)  # never 1: the live system always keeps a share
CV_FOLDS = 3
VARIANCE_PENALTY = 1.0  # standard errors subtracted from each estimated gain while learning
GUARDRAIL_PENALTY = 10.0
SOFTNESS = 0.002  # smooths the guardrail hinge, in outcome standard deviations
RIDGE = 1e-3
ITERATIONS = 60
MAX_WEIGHT = 100.0  # inverse propensities are clipped while learning only; the gate never clips
MAX_LEARN_CELLS = 3_000_000  # rows x actions x metrics held while learning (24 MB per array)
MIN_LEARN_ROWS = 200

Judge = Callable[[Path, Path], Mapping[str, Any]]
LiveScorer = Callable[[Mapping[str, float]], Mapping[str, float]]


@dataclass(frozen=True)
class _Sample:
    """The learning rows held in memory, with a doubly robust score for every action."""

    z: Float  # n x (features + 1)
    live: Float  # n x K
    gain: Float  # n x K x metrics, signed so that higher is better, raw units
    unit: Int  # n, dense codes


def _learning_side(unit: Hash, share: float) -> np.ndarray:
    # Rehashing makes the split independent of the engine's buckets (unit modulo) and sketch.
    out: np.ndarray = (hash_ints(unit ^ SPLIT_SALT) >> np.uint64(40)) % np.uint64(10_000) < (
        np.uint64(round(share * 10_000))
    )
    return out


def _probabilities(z: Float, weights: Float, live: Float, mix: float) -> Float:
    """(1 - mix) * live + mix * softmax of linear scores, only over actions live could take."""
    logits = np.where(live > 0, z @ weights.T, -np.inf)
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    out: Float = (1 - mix) * live + mix * e / e.sum(axis=1, keepdims=True)
    return out


def _mean_se(u: Float, unit: Int) -> tuple[float, float, Float]:
    """Mean, its cluster-robust standard error, and the error's gradient."""
    n = len(u)
    mean = float(u.mean())
    sums = np.bincount(unit, u - mean)
    root = math.sqrt(float(sums @ sums))
    if root < 1e-12:
        return mean, 0.0, np.zeros(n)
    counts = np.bincount(unit)
    return mean, root / n, (sums[unit] - float(sums @ counts) / n) / (root * n)


def _fit(s: _Sample, rows: np.ndarray, scale: Float, limits: Float, primary: int) -> Float:
    """Maximise the pessimistic gain of the softmax policy, minus guardrail shortfalls."""
    z, live = s.z[rows], s.live[rows]
    gain = s.gain[rows] / scale
    unit = np.unique(s.unit[rows], return_inverse=True)[1]
    bounds = limits / scale
    n, actions, metrics = gain.shape
    d = z.shape[1]

    def loss(flat: Float) -> tuple[float, Float]:
        weights = flat.reshape(actions, d)
        pi = _probabilities(z, weights, live, 1.0)
        own = np.einsum("nk,nkm->nm", pi, gain)
        u = own - np.einsum("nk,nkm->nm", live, gain)
        value = -RIDGE * float(flat @ flat)
        slope = np.zeros((n, actions))
        for m in range(metrics):
            mean, se, dse = _mean_se(u[:, m], unit)
            low = mean - VARIANCE_PENALTY * se
            if m == primary:
                value += low
                factor = 1.0
            else:
                short = (bounds[m] - low) / SOFTNESS
                value -= GUARDRAIL_PENALTY * SOFTNESS * float(np.logaddexp(0.0, short))
                factor = GUARDRAIL_PENALTY * float(expit(short))
            du = factor * (1 / n - VARIANCE_PENALTY * dse)
            slope += du[:, None] * pi * (gain[:, :, m] - own[:, m : m + 1])
        gradient = slope.T @ z - 2 * RIDGE * weights
        return -value, -gradient.ravel()

    from scipy.optimize import minimize  # slow to load, and only this function needs it

    result = minimize(
        loss, np.zeros(actions * d), jac=True, method="L-BFGS-B", options={"maxiter": ITERATIONS}
    )
    out: Float = result.x.reshape(actions, d)
    return out


def _sample(
    source: FileSource,
    policy: ReleasePolicy,
    masks: Sequence[np.ndarray],
    chosen: np.ndarray,
) -> tuple[_Sample, Float, Float, Float]:
    """Collect the chosen learning rows and score every action with a cross-fitted model."""
    parts: list[tuple[np.ndarray, ...]] = []
    seen = taken = 0
    for batch, mask in zip(source.batches(), masks, strict=True):
        index = np.flatnonzero(mask)
        keep = index[chosen[seen : seen + len(index)]]
        seen += len(index)
        taken += len(keep)
        parts.append(
            (
                batch.features[keep],
                batch.action[keep],
                batch.propensity[keep],
                batch.outcomes[keep],
                batch.candidate[keep],
                batch.unit[keep],
            )
        )
    x, action, propensity, outcomes, live, unit = (
        np.concatenate([p[i] for p in parts]) for i in range(6)
    )
    cfg = policy.statistics
    k, m = len(source.actions), len(policy.metrics)
    data = Batch(x, action, propensity, outcomes, live, unit)
    fold = (hash_ints(unit) % np.uint64(cfg.folds)).astype(np.int64)
    if cfg.folds * k * (x.shape[1] + 1) ** 2 > 40_000_000:
        raise ContractError("Too many features for this many actions; use fewer features")
    model = _RewardModel(cfg.folds, k, x.shape[1], m, cfg.prior_strength)
    model.update(data, fold)
    model.fit()
    q = model.predict(data, fold)
    rows = np.arange(taken)
    weight = np.minimum(1 / propensity, MAX_WEIGHT)
    q[rows, action] += weight[:, None] * (outcomes - q[rows, action])
    q *= np.array([metric.sign for metric in policy.metrics])
    codes = np.unique(unit, return_inverse=True)[1]
    sample = _Sample(model.design(data), live, q, codes)
    scale = np.maximum(outcomes.std(axis=0), 1e-9)
    return sample, scale, model.shift, model.scale


def _choose(
    s: _Sample,
    scale: Float,
    policy: ReleasePolicy,
    primary: int,
    heldout_rows: int,
    action_propensity: tuple[Int, Float],
    seed: int,
    screen_z: float | None,
) -> float | None:
    """Pick the mixing strength by cross-validation inside the learning part.

    Returns None when even the best setting does not look like a safe improvement.
    """
    limits = np.array([m.min_improvement for m in policy.metrics])
    n = len(s.unit)
    shuffled = np.random.default_rng(seed).permutation(int(s.unit.max()) + 1)
    fold = shuffled[s.unit] % CV_FOLDS
    learned = np.zeros_like(s.live)
    for f in range(CV_FOLDS):
        held = fold == f
        if not held.any() or held.all():
            return None
        weights = _fit(s, ~held, scale, limits, primary)
        learned[held] = _probabilities(s.z[held], weights, s.live[held], 1.0)
    shift = np.einsum("nk,nkm->nm", learned - s.live, s.gain)
    stats = [_mean_se(shift[:, j], s.unit)[:2] for j in range(len(policy.metrics))]

    # Effective sample size needs no outcomes: it is what the gate's overlap check will see.
    action, propensity = action_propensity
    rows = np.arange(n)
    need = 1.5 * policy.evidence.min_effective_sample
    for mix in MIXES:
        w = ((1 - mix) * s.live[rows, action] + mix * learned[rows, action]) / propensity
        overlap = heldout_rows * float(w.mean()) ** 2 / max(float((w * w).mean()), 1e-12)
        safe = overlap >= need
        if screen_z is not None:
            for j, (mean, se) in enumerate(stats):
                bar = limits[j] if j != primary else max(limits[j], 0.0)
                safe = safe and mix * (mean - screen_z * se) > bar
        if safe:
            return mix
    return MIXES[-1] if screen_z is None else None


def _write_heldout(
    logs: Path,
    source: FileSource,
    policy: ReleasePolicy,
    masks: Sequence[np.ndarray],
    weights: Float,
    shift: Float,
    spread: Float,
    mix: float,
    out_dir: Path,
) -> None:
    c = policy.columns
    held = ~np.concatenate(masks)
    text = [c.id, c.action, *([c.cluster] if c.cluster else []), *policy.segments.columns]
    numbers = [c.propensity, *[m.name for m in policy.metrics], *c.features]
    types = {n: pa.string() for n in text}
    types.update({n: pa.float64() for n in numbers if n not in types})
    schema = pa.schema(list(types.items()))
    ids: list[pa.Array] = []
    start = 0
    with pq.ParquetWriter(out_dir / HELD_LOG, schema) as writer:
        for record in _read(logs, types):
            part = record.filter(pa.array(held[start : start + record.num_rows]))
            start += record.num_rows
            writer.write_table(pa.Table.from_batches([part], schema=schema))
            ids.append(part.column(c.id))
    all_ids = pa.concat_arrays(ids)

    names = [PROB_PREFIX + a for a in source.actions]
    cand_schema = pa.schema([(c.id, pa.string()), *[(n, pa.float64()) for n in names]])
    offset = 0
    with pq.ParquetWriter(out_dir / CANDIDATE, cand_schema) as writer:
        for batch, mask in zip(source.batches(), masks, strict=True):
            other = ~mask
            x = (batch.features[other] - shift) / spread
            z = np.hstack([np.ones((len(x), 1)), x])
            probs = _probabilities(z, weights, batch.candidate[other], mix)
            columns = [all_ids.slice(offset, len(z)), *[pa.array(p) for p in probs.T]]
            writer.write_table(pa.Table.from_arrays(columns, schema=cand_schema))
            offset += len(z)


def improve(
    logs: Path,
    live: Path,
    policy: ReleasePolicy,
    out_dir: Path,
    *,
    seed: int = 0,
    learn_share: float = 0.5,
    max_learn_rows: int = 50_000,
    screen_z: float | None = 1.64,
    judge: Judge | None = None,
) -> dict[str, Any]:
    """Suggest a policy learned from `logs` and have the gate judge it on the held-out part.

    `live` has the candidate-file layout and holds the live system's probability of every action.
    `judge(heldout_log, candidate)` may replace the direct gate call, so that a caller can record
    the evaluation and charge the candidate budget. `screen_z` is how many standard errors of
    doubt a suggestion must survive on the learning part before held-out data is spent on it;
    None always spends it.
    """
    if not 0.1 <= learn_share <= 0.9:
        raise ContractError("learn_share must be between 0.1 and 0.9")
    if max_learn_rows < MIN_LEARN_ROWS:
        raise ContractError(f"max_learn_rows must be at least {MIN_LEARN_ROWS}")
    outputs = [out_dir / name for name in (HELD_LOG, CANDIDATE, ARTEFACT)]
    if {p.resolve() for p in outputs} & {logs.resolve(), live.resolve()}:
        raise ContractError("out_dir would overwrite an input file; choose another directory")

    for path in outputs:  # an earlier run's suggestion must not pass for this one's
        path.unlink(missing_ok=True)

    source = FileSource(logs, live, policy)
    masks: list[np.ndarray] = []
    start = 0
    for batch in source.batches():
        stated = batch.candidate[np.arange(len(batch.action)), batch.action]
        wrong = np.abs(stated - batch.propensity) > 0.01 * batch.propensity + 5e-5
        if wrong.any():
            row = int(np.argmax(wrong))
            raise ContractError(
                f"Live probabilities disagree with the logged propensity at row {start + row + 1}: "
                f"the file says {stated[row]:.4g}, the log says {batch.propensity[row]:.4g}. "
                "Export the probabilities the live system really used for these decisions"
            )
        start += len(batch.action)
        masks.append(_learning_side(batch.unit, learn_share))
    learn = int(sum(int(m.sum()) for m in masks))
    if learn < MIN_LEARN_ROWS or start - learn < MIN_LEARN_ROWS:
        raise ContractError(
            f"The split leaves {learn} rows to learn from and {start - learn} to judge on; both "
            f"need at least {MIN_LEARN_ROWS}. Collect more decisions from more users"
        )

    k, m = len(source.actions), len(policy.metrics)
    cap = min(max_learn_rows, max(MIN_LEARN_ROWS, MAX_LEARN_CELLS // (k * m)))
    chosen = np.ones(learn, dtype=bool)
    if learn > cap:
        chosen[:] = False
        chosen[np.random.default_rng(seed).choice(learn, cap, replace=False)] = True
    sample, scale, shift, spread = _sample(source, policy, masks, chosen)

    # The taken action and its propensity, in the sample's row order, for the overlap forecast.
    taken: list[tuple[np.ndarray, np.ndarray]] = []
    seen = 0
    for batch, mask in zip(source.batches(), masks, strict=True):
        index = np.flatnonzero(mask)
        keep = index[chosen[seen : seen + len(index)]]
        seen += len(index)
        taken.append((batch.action[keep], batch.propensity[keep]))
    pairs = (np.concatenate([a for a, _ in taken]), np.concatenate([p for _, p in taken]))

    primary = next(j for j, x in enumerate(policy.metrics) if x.role == "primary")
    mix = _choose(sample, scale, policy, primary, start - learn, pairs, seed, screen_z)
    settings: dict[str, Any] = {
        "seed": seed,
        "learn_share": learn_share,
        "learning_rows": learn,
        "learning_rows_used": len(sample.unit),
        "learning_row_cap": cap,
        "heldout_rows": start - learn,
        "mix": mix,
        "variance_penalty": VARIANCE_PENALTY,
        "guardrail_penalty": GUARDRAIL_PENALTY,
        "ridge": RIDGE,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    if mix is None:
        return {
            "status": "no_safe_improvement",
            "summary": f"{NO_IMPROVEMENT}. The held-out decisions were not used.",
            "settings": settings,
            "actions": [],
            "report": None,
            "files": None,
        }

    limits = np.array([x.min_improvement for x in policy.metrics])
    weights = _fit(sample, np.ones(len(sample.unit), dtype=bool), scale, limits, primary)
    suggested = _probabilities(sample.z, weights, sample.live, mix)
    shares = sorted(
        (
            {
                "action": name,
                "live_share": float(before),
                "suggested_share": float(after),
                "change": float(after - before),
            }
            for name, before, after in zip(
                source.actions, sample.live.mean(axis=0), suggested.mean(axis=0), strict=True
            )
        ),
        key=lambda row: -abs(float(row["change"])),  # type: ignore[arg-type]
    )

    _write_heldout(logs, source, policy, masks, weights, shift, spread, mix, out_dir)
    held_log, candidate, artefact = outputs
    if judge is None:
        report: Mapping[str, Any] = evaluate(
            FileSource(held_log, candidate, policy), policy
        ).to_dict()
    else:
        report = judge(held_log, candidate)
    # Written last and with its verdict, so a blocked suggestion cannot be deployed by mistake.
    artefact.write_text(
        json.dumps(
            {
                "format": FORMAT,
                "verdict": report["verdict"],
                "actions": list(source.actions),
                "features": list(policy.columns.features),
                "shift": shift.tolist(),
                "scale": spread.tolist(),
                "weights": weights.tolist(),
                "mix": mix,
                "rules_id": rules_id(policy),
                "settings": settings,
            },
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    moves = [r for r in shares if abs(float(r["change"])) >= 0.005]  # type: ignore[arg-type]
    described = ", ".join(
        f"{r['action']} {r['live_share']:.1%} -> {r['suggested_share']:.1%}" for r in moves[:6]
    )
    return {
        "status": "suggested",
        "summary": (
            f"Suggested policy (mix {mix:.0%} learned): "
            f"{described or 'shares barely move; choices differ by context'}. "
            f"Gate verdict on unseen decisions: {report['verdict']}. {report['summary']}"
        ),
        "settings": settings,
        "actions": shares,
        "report": dict(report),
        "files": {
            "heldout_log": str(held_log),
            "candidate": str(candidate),
            "policy": str(artefact),
        },
    }


def load_scorer(
    artefact: Path, live: LiveScorer, *, allow_unapproved: bool = False
) -> Callable[[Mapping[str, float]], dict[str, float]]:
    """Return `score(features) -> {action: probability}` for a saved suggestion.

    `live(features)` must return the live system's probabilities: the suggestion is a mixture with
    them, and only they say which actions are possible in this context. A suggestion the gate did
    not approve is refused unless `allow_unapproved` is set.
    """
    try:
        saved = json.loads(artefact.read_text(encoding="utf-8"))
        if saved["format"] != FORMAT:
            raise ContractError(f"{artefact.name}: unknown format {saved['format']!r}")
        if saved["verdict"] != "approve" and not allow_unapproved:
            raise ContractError(f"{artefact.name}: the gate said {saved['verdict']}, not approve")
        actions: list[str] = saved["actions"]
        names: list[str] = saved["features"]
        shift = np.asarray(saved["shift"], dtype=float)
        spread = np.asarray(saved["scale"], dtype=float)
        weights = np.asarray(saved["weights"], dtype=float)
        mix = float(saved["mix"])
        if weights.shape != (len(actions), len(names) + 1) or not 0 <= mix < 1:
            raise ContractError(f"{artefact.name}: inconsistent policy file")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ContractError(f"Cannot read policy file {artefact.name}: {exc}") from exc

    def score(features: Mapping[str, float]) -> dict[str, float]:
        missing = [n for n in names if n not in features]
        if missing:
            raise ContractError(f"Missing features: {', '.join(missing)}")
        x = np.array([float(features[n]) for n in names])
        given = live(features)
        unknown = sorted(set(given) - set(actions))
        if unknown:
            raise ContractError(f"Live system offers actions the policy never saw: {unknown[:5]}")
        mu = np.array([float(given.get(a, 0.0)) for a in actions])
        if not (np.isfinite(x).all() and (mu >= 0).all() and abs(mu.sum() - 1) <= 1e-3):
            raise ContractError(
                "Features must be finite, and live probabilities non-negative with sum 1"
            )
        z = np.r_[1.0, (x - shift) / spread][None, :]
        probs = _probabilities(z, weights, (mu / mu.sum())[None, :], mix)[0]
        return {a: float(p) for a, p in zip(actions, probs, strict=True)}

    return score
