// Pure scale and tick maths for the charts.

import { isNum } from "./format.js";

export function linear([d0, d1], [r0, r1]) {
  const span = d1 - d0 || 1;
  return (v) => r0 + ((v - d0) / span) * (r1 - r0);
}

/** A domain covering every finite value, with breathing room. Never zero width. */
export function paddedDomain(values, pad = 0.1) {
  const finite = values.filter(isNum);
  if (!finite.length) return [-1, 1];
  const lo = Math.min(...finite), hi = Math.max(...finite);
  const room = (hi - lo) * pad || Math.abs(hi) * pad || 1;
  return [lo - room, hi + room];
}

/** Round tick values (1, 2 or 5 times a power of ten), at most about `most` of them. */
export function niceTicks(lo, hi, most = 5) {
  if (!(hi > lo)) return { ticks: [lo], step: 1 };
  const raw = (hi - lo) / Math.max(1, most);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw * (1 - 1e-9));
  const ticks = [];
  for (let i = Math.ceil(lo / step - 1e-9); i * step <= hi + step * 1e-6; i++) {
    ticks.push(i === 0 ? 0 : i * step);
  }
  return { ticks, step };
}

export const decimalsForStep = (step) =>
  Math.min(10, Math.max(0, -Math.floor(Math.log10(step) + 1e-9)));

/** Enough decimals to tell apart values that differ by a hundredth of the span. */
export const decimalsForSpan = (span) =>
  Math.min(8, Math.max(2, Math.ceil(-Math.log10(Math.abs(span) || 1)) + 2));

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

/**
 * Early confidence sequences can be thousands of times wider than later ones, which would flatten
 * everything else. Scale to the later half and let the chart cut off what falls outside.
 */
export function historyDomain(points, limit) {
  const later = points.slice(Math.floor(points.length / 2));
  return paddedDomain([
    0, limit, ...points.map((p) => p.estimate), ...later.flatMap((p) => [p.low, p.high]),
  ]);
}
