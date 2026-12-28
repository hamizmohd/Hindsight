// The report's "who is affected" and "how fragile" sections.

import { bandChart, intervalChart } from "./charts.js";
import { el, empty, field, outcome, outcomeWord, section, select, status, table } from "./dom.js";
import { count, fixed, isNum, percent, reader } from "./format.js";

const SHOWN = 20;

const unreliable = (report) => (report.checks.some((c) => !c.passed)
  ? el("p", {}, status("warn", "The data checks failed, so do not rely on what follows.")) : null);

/** Groups beyond their limit, worst first. None when the data checks failed. */
export function hurtGroups(report) {
  if (report.checks.some((c) => !c.passed)) return [];
  return (report.segments ?? []).flatMap((g) => g.metrics
    .filter((m) => m.outcome === "fail").map((m) => ({ g, m })))
    .sort((a, b) => a.m.high - a.m.limit - (b.m.high - b.m.limit));
}

const named = (g) => `${g.column}: ${g.value}`;
const open = (m) => m.outcome === "uncertain" && isNum(m.limit);

/** Judged groups for which neither harm nor safety is proven, by name. */
export const unprovenGroups = (report) => (report.segments ?? []).filter((g) => g.metrics.some(open)).map(named);
/** Groups with too little evidence to be judged in full, by name. */
export const smallGroups = (report) => (report.segments ?? [])
  .filter((g) => g.metrics.some((m) => m.outcome === "not_judged" && isNum(m.limit))).map(named);
/** Those of either kind that look clearly worse than their limit, see segments.py. They withhold an approval. */
export const doubtfulGroups = (report) => (report.segments ?? [])
  .filter((g) => g.metrics.some((m) => m.suspect)).map(named);

export function segmentSection(item) {
  const report = item.report;
  const title = "Results by group";
  const groups = report.segments ?? [];
  if (!groups.length) {
    return section(title, null, empty("No groups were examined",
      "Choose group columns, such as device or country, when you set up an evaluation. Then you see whether the " +
      "average hides a group that loses."));
  }
  const names = [...new Set(groups.flatMap((g) => g.metrics.map((m) => m.name)))];
  const host = el("div", { class: "stack" });
  let metric = names[0], all = false;
  // Start on a metric that harms a group, so the problem is visible without searching.
  metric = names.find((n) => groups.some((g) => g.metrics.some((m) => m.name === n && m.outcome === "fail"))) ?? metric;

  const draw = () => {
    const rows = groups
      .map((g) => ({ group: g, m: g.metrics.find((x) => x.name === metric) }))
      .filter((r) => r.m)
      .sort((a, b) => (a.m.outcome === "not_judged") - (b.m.outcome === "not_judged") ||
        a.m.estimate - b.m.estimate);
    const limit = rows.find((r) => isNum(r.m.limit) && r.m.outcome !== "not_judged")?.m.limit;
    const of = report.metrics.find((x) => x.name === metric);
    const read = (m) => reader({ ...of, scale: item.scales?.[metric], min_improvement: m.limit }, [m.estimate, m.low, m.high]);
    const tally = (o) => rows.filter((r) => r.m.outcome === o).length;
    const shown = all ? rows : rows.slice(0, SHOWN);
    const describe = ({ group: g, m }) =>
      `${g.column}: ${g.value}. ${read(m).effect(m.estimate)}, likely ${read(m).range(m.low, m.high)}. ` +
      `${outcomeWord(m.outcome, m.limit)}. ${count(g.decisions)} decisions.`;
    const more = rows.length > SHOWN
      ? el("button", { type: "button", class: "button small", "data-key": "segments-more",
        onclick: () => { all = !all; draw(); host.querySelector("[data-key=segments-more]").focus(); } },
      all ? `Show only the worst ${SHOWN}` : `Show all ${rows.length} groups`)
      : null;
    host.replaceChildren(
      el("p", {}, `Of ${rows.length} ${rows.length === 1 ? "group" : "groups"}: ` + [["fail", "beyond the limit"],
        ["uncertain", "not clear yet"], ["pass", "within it"], ["not_judged", "too small to judge"]]
        .filter(([o]) => tally(o)).map(([o, words]) => `${tally(o)} ${words}`).join(", ") + "."),
      intervalChart({
        label: `Improvement in ${metric} by group, worst first`,
        key: "segments",
        limit,
        read: reader({ ...of, scale: item.scales?.[metric], min_improvement: limit }),
        rows: shown.map((r) => ({ label: `${r.group.column}: ${r.group.value}`, outcome: r.m.outcome,
          muted: r.m.outcome === "not_judged", estimate: r.m.estimate, low: r.m.low, high: r.m.high,
          tip: describe(r) })),
        columns: [{ label: "Group", row: true }, { label: "Decisions", num: true },
          { label: "Decisions that count", num: true }, { label: "Change", num: true },
          { label: "Likely range", num: true }, { label: "Limit" }, { label: "Result" }],
        tableRows: rows.map(({ group: g, m }) => [`${g.column}: ${g.value}`, count(g.decisions),
          count(g.effective_sample), read(m).effect(m.estimate), read(m).range(m.low, m.high),
          read(m).need(), outcome(m.outcome, m.limit)]),
      }),
      ...(more ? [el("div", {}, more)] : []));
  };

  const picker = select(names.map((n) => [n, n]), metric);
  picker.addEventListener("change", () => { metric = picker.value; all = false; draw(); });
  draw();
  // The engine splits the error rate over every group and metric it judges.
  const judged = groups.flatMap((g) => g.metrics).filter((m) => m.outcome !== "not_judged").length;
  const level = 1 - (1 - report.confidence) / Math.max(1, judged);
  return section(title, `Worst first; further right is better. Ranges here are at ${percent(level)} confidence, stricter than ` +
    "the main result because many groups are checked at once.",
    unreliable(report), names.length > 1 ? field("segment-metric", "Metric", picker) : null, host);
}

export function driftSection(item) {
  const report = item.report;
  const time = report.drift?.over_time, recent = report.drift?.recent;
  const title = "Log freshness";
  if (!time && !recent) {
    return section(title, null, empty("Not checked",
      "When you set up an evaluation, say that the log is in time order to see whether the gain has faded, or add a " +
      "file of recent traffic to see whether today's users still look like it."));
  }
  const charts = (time?.metrics ?? []).map((m, i) => {
    const of = report.metrics.find((x) => x.name === m.metric);
    const widest = m.blocks.reduce((a, b) => (b.high - b.low > a.high - a.low ? b : a), m.blocks[0] ?? {});
    const read = reader({ ...of, scale: item.scales?.[m.metric] }, [widest.estimate, widest.low, widest.high]);
    return el("div", { class: "stack" }, el("h3", {}, m.metric), outcome(m.outcome),
      m.blocks.length ? bandChart({
        label: `Improvement in ${m.metric} from the oldest to the newest decisions`,
        key: `drift-${i}`,
        limit: of?.min_improvement,
        read,
        note: m.finding,
        centre: true,
        points: m.blocks.map((b, n) => ({ x: n + 1, estimate: b.estimate, low: b.low, high: b.high,
          tip: `Decisions ${count(b.first_row)} to ${count(b.last_row)}: ${read.effect(b.estimate)}, ` +
            `likely ${read.range(b.low, b.high)}` })),
        xTick: (_, [lo, hi]) => [[lo, "Oldest decisions"], [hi, "Newest"]],
        columns: [{ label: "Decisions", row: true }, { label: "Change", num: true },
          { label: "Likely range", num: true }],
        tableRows: m.blocks.map((b) => [`${count(b.first_row)} to ${count(b.last_row)}`,
          read.effect(b.estimate), read.range(b.low, b.high)]),
      }) : null);
  });
  return section(title,
    "A verdict only helps if traffic still behaves like the log. A vanished gain or a large change withholds approval. " +
    "Ranges here are at 95% confidence, for one part of the log at a time.",
    charts.length ? el("div", { class: "columns" }, charts) : null,
    recent ? el("div", { class: "stack" }, el("h3", {}, "Compared with recent traffic"),
      outcome(recent.level),
      ...[...recent.findings, ...recent.notes].map((t) => el("p", {}, t)),
      recent.features.length ? table("Inputs compared with recent traffic", [{ label: "Input", row: true },
        { label: "Result" }, { label: "Shift score", num: true }, { label: "Finding" }],
      recent.features.map((f) => [f.name, outcome(f.level), fixed(f.psi, 3), f.finding]),
      { stack: true }) : null) : null);
}

const METHODS = {
  doubly_robust: ["Doubly robust", "Decides the verdict: an outcome model, corrected by the logged results."],
  clipped: ["Weighting, limited", "Large weights are cut, which is steadier but slightly off."],
  switch: ["Switching", "Uses the outcome model where a weight is too large."],
  shrinkage: ["Doubly robust, limited", "Large weights count less, which is steadier but slightly off."],
  snips: ["Weighting, normalised", "Logged results only, with weights that sum to one."],
  ips: ["Weighting", "Logged results only, the simplest method."],
  outcome_model: ["Outcome model alone", "Predictions only, without a correction."],
};

export function opinionsSection(item) {
  const report = item.report, views = report.opinions;
  if (!views) return null; // saved before version 2
  const of = report.metrics.find((m) => m.name === views.metric);
  const main = views.opinions[0];
  const read = reader({ ...of, scale: item.scales?.[views.metric], min_improvement: views.requirement },
    [main.estimate, main.low, main.high]);
  const range = (o) => (isNum(o.low) ? read.range(o.low, o.high) : "No reliable range");
  const name = (o) => METHODS[o.method]?.[0] ?? o.method;
  return section("Second opinions",
    `Other ways to calculate the change in ${views.metric} from the same log. Only the first one decides. Methods that ` +
    "accept a small error on purpose are shown as a point, because a range would promise too much.",
    unreliable(report), el("div", {}, status(views.agree ? "good" : "warn", views.finding)),
    intervalChart({
      label: `The change in ${views.metric} by seven methods`,
      key: "opinions",
      limit: views.requirement,
      read,
      rows: views.opinions.map((o) => ({ label: name(o), estimate: o.estimate, low: o.low, high: o.high,
        muted: o !== main, tip: `${name(o)}: ${read.effect(o.estimate)}${isNum(o.low) ? `, likely ${range(o)}` : ""}. ` +
          (METHODS[o.method]?.[1] ?? "") })),
      columns: [{ label: "Method", row: true }, { label: "Change", num: true }, { label: "Likely range", num: true },
        { label: "Compared with the first" }, { label: "How it works" }],
      tableRows: views.opinions.map((o) => [name(o), read.effect(o.estimate), range(o),
        o === main ? "" : o.differs ? "Differs" : "Agrees", METHODS[o.method]?.[1] ?? ""]),
    }));
}

export function sensitivitySection(item) {
  const report = item.report;
  const title = "Sensitivity to logging errors";
  const s = report.sensitivity;
  if (!s?.curve?.length) {
    return section(title, null, el("p", { class: "muted" },
      "No sensitivity analysis was recorded for this run."));
  }
  const of = report.metrics.find((m) => m.name === s.metric);
  const read = reader({ ...of, scale: item.scales?.[s.metric], min_improvement: s.requirement }, [s.curve[0].low, s.curve.at(-1).low]);
  const off = (factor) => (factor - 1 < 0.01 ? "less than 1%" : `about ${Math.round((factor - 1) * 100)}%`);
  let headline;
  if (of?.outcome !== "pass") {
    headline = status("neutral", `${s.metric} is not proven even with exact probabilities, so this does not decide the verdict.`);
  } else if (s.survives) {
    headline = status("good", `The estimate for ${s.metric} stays on the right side of its limit even if every recorded probability ` +
      `is off by a factor of ${fixed(s.curve.at(-1).factor, 1)}.`);
  } else if (isNum(s.flips_at)) {
    headline = status("warn", `This rests on accurate logging. If recorded probabilities are off by ${off(s.flips_at)}, the ` +
      `estimate for ${s.metric} could fall below its limit.`);
  } else {
    headline = status("warn", `A simpler second estimate for ${s.metric} is already below its limit, so treat this result with care.`);
  }
  return section(title,
    "The band runs from the worst to the best result that wrong logging could hide. Ask your engineers whether the " +
    "logged probability is exactly the one the live system used.",
    unreliable(report), el("div", {}, headline),
    bandChart({
      label: `Sensitivity of ${s.metric} to wrong probabilities`,
      key: "sensitivity",
      limit: s.requirement,
      read,
      marker: isNum(s.flips_at) && of?.outcome === "pass" ? { x: s.flips_at, label: "Crosses the limit" } : null,
      points: s.curve.map((p) => ({ x: p.factor, low: p.low, high: p.high,
        tip: `Off by a factor of ${fixed(p.factor, 2)}: worst ${read.effect(p.low)}, best ${read.effect(p.high)}` })),
      xTick: (_, [lo, hi], most) => Array.from({ length: Math.min(most, 5) }, (_, i) => {
        const v = lo + ((hi - lo) * i) / (Math.min(most, 5) - 1);
        return [v, i ? `×${fixed(v, 1)}` : "exact"];
      }),
      columns: [{ label: "Factor", row: true }, { label: "Worst case", num: true }, { label: "Best case", num: true }],
      tableRows: s.curve.map((p) => [fixed(p.factor, 2), read.effect(p.low), read.effect(p.high)]),
    }));
}
