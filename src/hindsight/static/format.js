// Pure formatting. No DOM access, so it can be exercised outside a browser.

import { decimalsForSpan } from "./scale.js";

export const isNum = (v) => typeof v === "number" && Number.isFinite(v);

/** Signed with a true minus sign; a value that rounds to zero never shows as negative. */
export function signed(v, digits = 4) {
  if (!isNum(v)) return "–";
  const s = Math.abs(v).toFixed(digits);
  if (Number(s) === 0) return s;
  return (v < 0 ? "−" : "+") + s;
}

export const fixed = (v, digits = 4) => (isNum(v) ? v.toFixed(digits).replace("-", "−") : "–");

export const count = (v) => (isNum(v) ? thousands.format(Math.round(v)) : "–");

/** A traffic share or probability given as a fraction. */
export function percent(fraction) {
  if (!isNum(fraction)) return "–";
  const p = fraction * 100;
  let digits = p === 0 || Math.abs(p - Math.round(p)) < 1e-9 ? 0 : p < 1 ? 2 : 1;
  while (p < 100 && digits < 8 && Number(p.toFixed(digits)) === 100) digits++; // almost certain is not certain
  return `${p.toFixed(digits)}%`;
}

// Building a formatter is slow and using it is fast, so each is built once.
const built = new Map();
export function dated(date, options) {
  const key = JSON.stringify(options);
  if (!built.has(key)) built.set(key, new Intl.DateTimeFormat(undefined, options));
  return built.get(key).format(date);
}
const thousands = new Intl.NumberFormat("en-US");
let lists = null;
export const listed = (names) => (lists ??= new Intl.ListFormat("en")).format(names);

export function dateTime(iso) {
  const d = new Date(iso);
  if (!iso || Number.isNaN(d.getTime())) return "–";
  return dated(d, { dateStyle: "medium", timeStyle: "short" });
}

export function clip(text, max) {
  const s = String(text);
  return s.length <= max ? s : `${s.slice(0, Math.max(1, max - 1))}…`;
}

const plain = (v) => String(Number(v.toPrecision(10))).replace("-", "−");

/**
 * Writes the effects of one metric. Effects are signed so that positive is better.
 * A yes/no metric reads in percentage points ("+4.7 pts"), anything else in its own units.
 * For a metric that should go down, a sign would mislead, so it says better or worse.
 * `per` replaces the unit, for example " per 100 users". `values` decide how many decimals.
 */
export function reader({ scale, direction, min_improvement: limit }, values = [], per) {
  const k = scale === "rate" ? 100 : 1;
  const unit = per ?? (scale === "rate" ? " pts" : "");
  const known = values.filter(isNum).map((v) => v * k);
  const span = known.length > 1 ? Math.max(...known) - Math.min(...known) : Math.abs(known[0] ?? 1);
  let digits = Math.min(8, Math.max(scale === "rate" ? 1 : 2, decimalsForSpan(span || 1) - 1));
  // Never round a value onto its limit: that would hide which side it is on.
  if (isNum(limit)) {
    while (digits < 10 && known.some((v) => v !== limit * k && v.toFixed(digits) === (limit * k).toFixed(digits))) digits++;
  }
  const words = direction === "decrease";
  const bare = (v) => {
    if (!isNum(v)) return "–";
    const size = Math.abs(v * k).toFixed(digits);
    if (!words) return Number(size) === 0 ? size : (v < 0 ? "−" : "+") + size;
    return size;
  };
  const side = (v) => (!words || !isNum(v) || Number(bare(v)) === 0 ? "" : v < 0 ? " worse" : " better");
  const effect = (v) => (isNum(v) ? `${bare(v)}${unit}${side(v)}` : "–");
  return {
    k, unit, digits, effect,
    range(low, high) {
      if (!isNum(low) && !isNum(high)) return "no range yet";
      const from = isNum(low) ? `${bare(low)}${side(low) === side(high) ? "" : side(low)}` : "unbounded"; // "0.32 to 0.34 better"
      const to = isNum(high) ? effect(high) : "unbounded";
      return `${from} to ${to}`;
    },
    /** What the policy asks, as a sentence fragment. */
    need(v = limit) {
      if (!isNum(v)) return "no limit";
      if (v === 0) return "must be better than today";
      return v > 0 ? `must improve by more than ${plain(v * k)}${unit}` : `may be at most ${plain(-v * k)}${unit} worse`;
    },
    /** The same for a narrow column. */
    asks: (v = limit) => (!isNum(v) ? "None" : v === 0 ? "Better than today" : v > 0 ? `More than ${plain(v * k)}${unit} better`
      : `At most ${plain(-v * k)}${unit} worse`),
    limit: (v = limit) => (isNum(v) ? (v === 0 ? "0" : `${v > 0 ? "+" : "−"}${plain(Math.abs(v * k))}`) : "–"),
    level: (v) => (!isNum(v) ? "–" : scale === "rate" ? `${(v * 100).toFixed(Math.max(1, Math.min(digits, 2)))}%` : fixed(v, digits)),
  };
}

/** "user_id" is a column; people say "user". A word that merely ends in "id", such as "uuid" or "paid", stays whole. */
export function unitName(column) {
  if (!column) return "decision";
  const bare = column.replace(/[_\s-]id$/i, "").replace(/I[dD]$/, "").replace(/^(user|customer|client|account|visitor|member|patient|session)id$/i, "$1");
  return /^(id|uuid|guid|key|hash)$/i.test(bare) ? "record" : bare.replaceAll("_", " ");
}

export const plural = (noun) => (/person$/i.test(noun) ? noun.replace(/person$/i, "people")
  : /[^aeiou]y$/i.test(noun) ? `${noun.slice(0, -1)}ies` : /(s|x|z|ch|sh)$/i.test(noun) ? `${noun}es` : `${noun}s`);
/** "1 event", "2 events". */
export const counted = (n, noun) => `${count(n)} ${n === 1 ? noun : plural(noun)}`;

export function ago(iso, now = Date.now()) {
  const t = new Date(iso).getTime();
  if (!iso || Number.isNaN(t)) return "–";
  const minutes = Math.floor((now - t) / 60000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  if (minutes < 60 * 24) return `${Math.floor(minutes / 60)} h ago`;
  if (minutes < 60 * 24 * 7) return `${Math.floor(minutes / 60 / 24)} d ago`;
  return dated(t, { day: "numeric", month: "short", year: "numeric" });
}

/** Stage shares typed as percentages, such as "1, 5, 25, 50". Returns fractions or an error. */
export function parseStages(text) {
  const parts = String(text).split(",").map((s) => s.trim()).filter(Boolean);
  const values = parts.map((s) => Number(s.replace(/%$/, "")));
  const ok = values.length > 0 && values.every((v, i) =>
    Number.isFinite(v) && v > 0 && v < 100 && (i === 0 || v > values[i - 1]));
  if (!ok) return { error: "Give rising percentages between 0 and 100, such as 1, 5, 25, 50." };
  return { stages: values.map((v) => Number((v / 100).toFixed(10))) };
}
