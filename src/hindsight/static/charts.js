// SVG charts drawn at their real width, so text keeps its size on any screen.
// Every chart has keyboard and hover tooltips and a table alternative.

import { el, outcomeWord, showTip, svg, table } from "./dom.js";
import { clip, count, isNum, percent, signed } from "./format.js";
import { clamp, decimalsForStep, historyDomain, linear, niceTicks, paddedDomain }
  from "./scale.js";

const observers = new Map(); // observer -> the element it watches

export function releaseCharts() {
  for (const o of observers.keys()) o.disconnect();
  observers.clear();
}

/** One tab stop per chart; arrow keys move between its marks. */
function roving(root) {
  const marks = [...root.querySelectorAll(".hit")];
  const go = (i) => {
    marks.forEach((m, j) => m.setAttribute("tabindex", j === i ? "0" : "-1"));
    marks[i].focus();
  };
  marks.forEach((mark, i) => {
    mark.setAttribute("tabindex", i === 0 ? "0" : "-1");
    mark.addEventListener("keydown", (e) => {
      const next = { ArrowRight: i + 1, ArrowDown: i + 1, ArrowLeft: i - 1, ArrowUp: i - 1,
        Home: 0, End: marks.length - 1 }[e.key];
      if (next === undefined) return;
      e.preventDefault();
      go(clamp(next, 0, marks.length - 1));
    });
  });
}

/** One scale per project and metric, so comparable runs in a list share theirs. Takes list rows. */
export function miniScales(rows) {
  const seen = new Map();
  for (const { project, primary: p } of rows) {
    if (!p) continue;
    const key = scaleKey(project, p.name);
    if (!seen.has(key)) seen.set(key, [0]);
    seen.get(key).push(p.low, p.high, p.estimate, p.min_improvement);
  }
  const domains = new Map([...seen].map(([key, values]) => [key, paddedDomain(values)]));
  return (row) => domains.get(scaleKey(row.project, row.primary.name));
}
const scaleKey = (project, name) => JSON.stringify([project ?? "default", name]);

/**
 * The product's signature: a range against its limit, with the forbidden side hatched.
 * Decorative, so the same numbers always stand beside it.
 */
export function miniInterval(p, domain, muted = false, W = 160, H = 20) {
  const x = linear(domain, [4, W - 4]), mid = H / 2;
  const at = (v, fallback) => (isNum(v) ? x(clamp(v, ...domain)) : fallback);
  const lx = at(p.min_improvement, 0);
  const tone = muted ? "muted-mark" : isNum(p.low) && p.low > p.min_improvement ? "clears"
    : isNum(p.high) && p.high < p.min_improvement ? "misses" : "straddles";
  let a = at(p.low, 2), b = at(p.high, W - 2);
  if (b - a < 6) { const c = (a + b) / 2; a = c - 3; b = c + 3; } // stay visible when very narrow
  return svg("svg", { class: "mini", viewBox: `0 0 ${W} ${H}`, width: W, height: H, "aria-hidden": "true" },
    svg("rect", { fill: "url(#hatch)", x: 0, y: 2, width: Math.max(0, lx), height: H - 4 }),
    line("track", 0, mid, W, mid), isNum(p.min_improvement) ? line("limit", lx, 0, lx, H) : null,
    isNum(p.low) || isNum(p.high) ? line(`range ${tone}`, a, mid, b, mid) : null,
    isNum(p.estimate) ? line("tick", at(p.estimate), mid - 6, at(p.estimate), mid + 6) : null);
}

/** Traffic share of the candidate. The caller states the same number in words. */
export const splitBar = (share) => svg("svg", { class: "split-bar", viewBox: "0 0 100 8",
  preserveAspectRatio: "none", "aria-hidden": "true" },
svg("rect", { class: "rest", width: 100, height: 8 }),
svg("rect", { class: "share", width: share > 0 ? Math.max(1, share * 100) : 0, height: 8 }));

/** draw(width) returns the SVG contents and height. `key` keeps state across re-renders. */
function chart(label, key, draw, alternative) {
  const host = el("div", { class: "plot" });
  let width = 0;
  const redraw = () => {
    const w = Math.floor(host.clientWidth);
    if (!w || w === width) return;
    width = w;
    const { height, nodes } = draw(Math.max(220, w));
    const focused = [...host.querySelectorAll(".hit")].indexOf(document.activeElement);
    const node = svg("svg", { width: Math.max(220, w), height, viewBox: `0 0 ${Math.max(220, w)} ${height}`,
      role: "group", "aria-label": `${label}. Use arrow keys to read values.` }, nodes);
    host.replaceChildren(node);
    roving(node);
    const figure = host.parentElement;
    const wanted = figure.dataset.refocus ?? (focused >= 0 ? focused : null);
    delete figure.dataset.refocus;
    if (wanted != null) {
      const marks = [...node.querySelectorAll(".hit")];
      const mark = marks[Math.min(Number(wanted), marks.length - 1)];
      if (mark) {
        marks.forEach((m) => m.setAttribute("tabindex", m === mark ? "0" : "-1"));
        mark.focus({ preventScroll: true });
      }
    }
  };
  const observer = new ResizeObserver(() => {
    if (!host.isConnected && width) { // replaced by a live update
      observer.disconnect();
      observers.delete(observer);
    } else redraw();
  });
  // A chart inside a closed part is never drawn, so nothing would tell us that it was replaced.
  setTimeout(() => {
    for (const [o, watched] of observers) if (!watched.isConnected) { o.disconnect(); observers.delete(o); }
  });
  observer.observe(host);
  observers.set(observer, host);
  return el("figure", { class: "chart", "data-key": key }, host,
    el("details", { "data-key": `${key}-table` }, el("summary", {}, "View as table"), alternative));
}

function hit(attrs, text) {
  const node = svg("rect", { class: "hit", role: "img", "aria-label": text, ...attrs });
  showTip(node, text);
  return node;
}

const text = (x, y, value, anchor = "start", cls = false) =>
  svg("text", { x, y, "text-anchor": anchor, class: cls }, value);
const line = (cls, x1, y1, x2, y2) => svg("line", { class: cls, x1, y1, x2, y2 });
const tickLabel = (v, step, k) => (v === 0 ? "0" : signed(v * k, decimalsForStep(step * k)));

const MARKS = { pass: "✓", fail: "✕", uncertain: "?", not_judged: "–" };
const TONES = { fail: "t-bad", uncertain: "t-warn" };

/**
 * Ranges on a shared scale, with the limit as a line and the forbidden side hatched.
 * rows: [{label, outcome, estimate, low, high, muted, tip}]. `read` is a reader from format.js.
 */
export function intervalChart({ label, key, rows, limit, read, columns, tableRows }) {
  const named = rows.some((r) => r.label);
  const draw = (W) => {
    const side = !named || W < 560 ? 0 : W >= 760 ? 290 : 240;
    const above = named && !side;
    const rowH = above ? 46 : 32, top = 24;
    const L = side + 28, R = 28;
    const domain = paddedDomain([0, limit, ...rows.flatMap((r) => [r.low, r.high, r.estimate])]);
    const x = linear(domain, [L, W - R]);
    const { ticks, step } = niceTicks(...domain, Math.max(2, Math.floor((W - L - R) / 90)));
    const base = top + rows.length * rowH;
    const at = (v, fallback) => (isNum(v) ? x(clamp(v, ...domain)) : fallback);
    const nodes = isNum(limit) ? [svg("rect", { fill: "url(#hatch)", x: L, y: top, height: base - top,
      width: Math.max(0, x(limit) - L) })] : [];
    nodes.push(...ticks.map((v) => [
      line(v === 0 ? "axis" : "gridline", x(v), top, x(v), base),
      text(x(v), base + 16, tickLabel(v, step, read.k), "middle"),
    ]));
    if (isNum(limit)) {
      const lx = x(limit), right = lx > (L + W - R) / 2;
      nodes.push(line("limit", lx, above ? top : top - 6, lx, base),
        text(lx + (right ? -6 : 6), 14, `Limit ${read.limit(limit)}${read.unit}`,
          right ? "end" : "start", "limit-text"));
    }
    rows.forEach((r, i) => {
      const y0 = top + i * rowH, y = y0 + (above ? 32 : rowH / 2);
      if (r.label) {
        const mark = r.outcome ? `${MARKS[r.outcome] ?? ""} ${outcomeWord(r.outcome, r.limit ?? limit)}` : "";
        if (side) {
          nodes.push(text(0, y + 4, clip(r.label, mark ? (side > 240 ? 27 : 20) : 31), "start", "strong"),
            text(side, y + 4, mark, "end", TONES[r.outcome] ?? false));
        } else {
          nodes.push(svg("rect", { x: 0, y: y0 + 2, width: W, height: 18, class: "back" }),
            text(0, y0 + 16, clip(r.label, Math.floor((W - 110) / 8)), "start", "strong"),
            text(W, y0 + 16, mark, "end", TONES[r.outcome] ?? false));
        }
      }
      const tone = r.muted ? " muted-mark" : r.outcome === "fail" ? " misses" : r.outcome === "uncertain" ? " straddles" : "";
      // One missing end means unbounded on that side; both missing means there is no interval.
      if (isNum(r.low) || isNum(r.high)) {
        const from = at(r.low, L), to = at(r.high, W - R), pad = Math.max(0, 3 - (to - from) / 2);
        nodes.push(line(`range${tone}`, from - pad, y, to + pad, y));
      }
      if (isNum(r.estimate)) {
        nodes.push(line("tick", at(r.estimate), y - 7, at(r.estimate), y + 7));
      }
      nodes.push(hit({ x: L - 8, y: y - 12, width: W - L - R + 16, height: 24 }, r.tip));
    });
    return { height: base + 24, nodes };
  };
  return chart(label, key, draw, table(label, columns, tableRows));
}

/**
 * A line with its interval band over an ordered x axis, against a horizontal requirement.
 * points: [{x, low, estimate, high, tip}]
 */
export function bandChart({ label, key, points, limit, marker, xTick, centre, read, columns, tableRows, note }) {
  const draw = (W) => {
    const L = 52, R = 14, top = 22, H = W < 560 ? 190 : 220, base = H - 26;
    const domain = historyDomain(points, limit);
    const xs = points.map((p) => p.x);
    const span = [Math.min(...xs), Math.max(...xs)];
    if (span[0] === span[1]) { span[0] -= 1; span[1] += 1; }
    const x = linear(span, [L + 6, W - R]);
    const y = linear(domain, [base, top]);
    const yy = (v, fallback) => (isNum(v) ? y(clamp(v, ...domain)) : fallback);
    const { ticks, step } = niceTicks(...domain, 5);
    const path = (pick, fallback) =>
      points.map((p, i) => `${i ? "L" : "M"}${x(p.x)} ${yy(pick(p), fallback)}`).join("");
    const nodes = isNum(limit) ? [svg("rect", { fill: "url(#hatch)", x: L, y: y(limit), width: W - R - L,
      height: Math.max(0, base - y(limit)) })] : [];
    nodes.push(...ticks.map((v) => [
      line(v === 0 ? "axis" : "gridline", L, y(v), W - R, y(v)),
      text(L - 8, y(v) + 4, tickLabel(v, step, read.k), "end"),
    ]));
    const lowPath = [...points].reverse()
      .map((p) => `L${x(p.x)} ${yy(p.low, base)}`).join("");
    nodes.push(svg("path", { class: "band", d: `${path((p) => p.high, top)}${lowPath}Z` }));
    const known = points.filter((p) => isNum(p.estimate));
    if (centre && known.length) {
      nodes.push(svg("path", { class: "series",
        d: known.map((p, i) => `${i ? "L" : "M"}${x(p.x)} ${yy(p.estimate, base)}`).join("") }));
    }
    if (points.length === 1) {
      const p = points[0];
      nodes.push(line("range", x(p.x), yy(p.low, base), x(p.x), yy(p.high, top)));
    }
    const last = points.at(-1);
    if (isNum(last.estimate)) {
      nodes.push(svg("circle", { class: "dot", cx: x(last.x), cy: yy(last.estimate), r: 4 }));
    }
    if (isNum(limit)) {
      // Put the label at the end of the line where the data keeps further away from it.
      const gap = (p) => Math.abs(yy(p.estimate ?? p.low, base) - y(limit));
      const labelLeft = gap(points[0]) > gap(last);
      nodes.push(line("limit", L, y(limit), W - R, y(limit)),
        text(labelLeft ? L + 6 : W - R, y(limit) - 5,
          `Limit ${read.limit(limit)}${read.unit}`,
          labelLeft ? "start" : "end", "limit-text"));
    }
    if (marker && marker.x >= span[0] && marker.x <= span[1]) {
      const mx = x(marker.x), right = mx > W / 2;
      nodes.push(line("flip", mx, top, mx, base),
        text(mx + (right ? -6 : 6), top - 6, marker.label, right ? "end" : "start", "strong"));
    }
    const shown = xTick(points, span, Math.max(2, Math.floor((W - L - R) / 100)));
    shown.forEach(([v, name]) => {
      const px = x(v);
      nodes.push(text(px, base + 16, name,
        px > W - R - 30 ? "end" : px < L + 30 ? "start" : "middle"));
    });
    points.forEach((p, i) => {
      const from = i ? (x(points[i - 1].x) + x(p.x)) / 2 : L;
      const to = i < points.length - 1 ? (x(p.x) + x(points[i + 1].x)) / 2 : W - R;
      nodes.push(hit({ x: from, y: top, width: Math.max(1, to - from), height: base - top }, p.tip));
    });
    return { height: H, nodes };
  };
  return chart(label, key, draw, note
    ? el("div", { class: "stack" }, el("p", { class: "muted" }, note), table(label, columns, tableRows))
    : table(label, columns, tableRows));
}

export function weightChart(diagnostics) {
  const e = diagnostics.histogram_edges, total = diagnostics.decisions;
  const last = diagnostics.weight_histogram.reduce((keep, v, i) => (v > 0 ? i : keep), 0);
  const h = diagnostics.weight_histogram.slice(0, last + 1);
  const names = h.map((_, i) =>
    i === 0 ? `<${e[0]}` : i === e.length ? `${e[i - 1]}+` : `${e[i - 1]}–${e[i]}`);
  const tips = h.map((v, i) => `Weight ${names[i]}: ${count(v)} decisions (${percent(v / total)})`);
  const max = Math.max(1, ...h);
  const draw = (W) => {
    // Bars run horizontally so that every bin label stays readable on a narrow screen.
    const L = 76, R = 80, rowH = 26;
    const x = linear([0, max], [0, Math.max(40, W - L - R)]);
    const nodes = h.map((v, i) => {
      const y = i * rowH, width = v ? Math.max(1.5, x(v)) : 0;
      return [
        text(L - 8, y + 17, names[i], "end"),
        svg("rect", { class: "count-bar", x: L, y: y + 7, width, height: 12 }),
        text(L + width + 6, y + 17, count(v)),
        hit({ x: 0, y, width: W, height: rowH }, tips[i]),
      ];
    });
    nodes.push(line("axis", L, 0, L, h.length * rowH));
    return { height: h.length * rowH + 4, nodes };
  };
  return chart("Decisions by weight", "weights", draw,
    table("Decisions by weight", [{ label: "Weight", row: true }, { label: "Decisions", num: true },
      { label: "Share", num: true }],
    h.map((v, i) => [names[i], count(v), percent(v / total)])));
}
