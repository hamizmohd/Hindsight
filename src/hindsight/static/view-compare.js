import { id } from "./api.js";
import { intervalChart } from "./charts.js";
import { crumbs, el, errorBox, facts, outcome, outcomeWord, pageHead, roleText, section, status, table, verdict }
  from "./dom.js";
import { checkTitle } from "./advice.js";
import { count, counted, dateTime, reader } from "./format.js";
import { hurtGroups } from "./report-parts.js";
import { reportHref } from "./shared.js";
import { plainReason } from "./view-report.js";

export async function compareView(ctx) {
  const items = await Promise.all(ctx.parts.slice(1, 3).map((run) => ctx.api(`/api/evaluations/${id(run)}`)));
  if (items.some((i) => i.status !== "done" || !i.report)) {
    ctx.main.replaceChildren(pageHead("Comparison"),
      errorBox("Only finished evaluations can be compared."),
      el("a", { href: "#/evaluations" }, "Back to evaluations"));
    return;
  }
  const [a, b] = items;
  const quotas = items.some((item) => item.report.policy?.segments?.stratified);
  const sameLog = a.logs_sha256 === b.logs_sha256;
  const names = [...new Set(items.flatMap((i) => i.report.metrics.map((m) => m.name)))];

  ctx.main.replaceChildren(
    el("div", { class: "stack tight" }, crumbs("#/evaluations", "Evaluations"), pageHead("Comparison")),
    el("div", { class: `note ${sameLog && !quotas ? "neutral" : "warn"}` }, el("p", {}, quotas
      ? "Quota estimates reflect the sampled groups. Their proportions can differ in deployment, so these averages cannot identify a deployment winner."
      : sameLog
      ? "Both were judged on the same log. Ranges that overlap do not prove the two are equal; for that, run hindsight compare."
      : "These were judged on different logs, so a difference may come from the data and not from the models.")),
    el("div", { class: "columns cards" }, items.map((item, i) => {
      const r = item.report;
      return el("section", { class: "card stack" },
        el("h2", {}, `${"AB"[i]}: `, el("a", { href: reportHref(item.id) }, item.name)),
        el("p", { class: "sub" }, `Run ${item.id.slice(0, 8)} · ${dateTime(item.created_at)}`),
        el("div", {}, verdict(r.verdict)), el("p", { class: "muted" }, plainReason(item, hurtGroups(r),
          (m, values) => reader({ ...m, scale: item.scales?.[m.name] }, values))),
        facts([["Decisions", count(r.diagnostics.decisions)],
          ["Decisions that count", count(r.diagnostics.effective_sample)]]));
    })),
    groupsSection(items),
    ...names.map((name) => {
      const found = items.map((i) => judged(i.report).find((m) => m.name === name));
      const present = found.filter(Boolean);
      const read = (m) => reader({ ...m, scale: items[found.indexOf(m)].scales?.[name] }, [m.dr.estimate, m.dr.low, m.dr.high]);
      const limits = new Set(present.map((m) => m.min_improvement));
      const describe = (m) => (m ? `${read(m).effect(m.dr.estimate)}, likely ${read(m).range(m.dr.low, m.dr.high)}, ` +
        `${read(m).need()}, ${outcomeWord(m.outcome, m.min_improvement)}` : "not measured");
      return section(name, `${roleText(present[0])}. ` + (limits.size > 1
        ? "The two policies ask for different limits, so none is drawn. See the table."
        : "Further right is better."),
      intervalChart({
        label: `${name}, A against B`,
        key: `compare-${name}`,
        read: read(present[0]),
        limit: limits.size === 1 ? present[0].min_improvement : undefined,
        rows: found.map((m, i) => ({ label: `${"AB"[i]} · ${items[i].name}`, outcome: m?.outcome, limit: m?.min_improvement, estimate: m?.dr.estimate,
          low: m?.dr.low, high: m?.dr.high, tip: `${"AB"[i]}: ${describe(m)}` })),
        columns: [{ label: "Run", row: true }, { label: "Change", num: true }, { label: "Likely range", num: true },
          { label: "Limit" }, { label: "Result" }],
        tableRows: found.map((m, i) => (m
          ? ["AB"[i], read(m).effect(m.dr.estimate), read(m).range(m.dr.low, m.dr.high), read(m).need(), outcome(m.outcome, m.min_improvement)]
          : ["AB"[i], "–", "–", "–", "Not measured"])),
      }));
    }),
    checksSection(items));
}

/** What usually separates two candidates with similar averages: who would be hurt. */
function groupsSection(items) {
  const title = "Groups beyond their limit";
  const found = items.map((i) => hurtGroups(i.report));
  const judgeable = items.map((i) => i.report.checks.every((c) => c.passed) && (i.report.segments ?? []).length > 0);
  const rows = new Map();
  found.forEach((list, i) => list.forEach(({ g, m }) => {
    const key = JSON.stringify([g.column, g.value, m.name]);
    if (!rows.has(key)) rows.set(key, { name: `${g.column}: ${g.value}`, metric: m.name, cells: [null, null] });
    const of = items[i].report.metrics.find((x) => x.name === m.name);
    rows.get(key).cells[i] = [m, reader({ ...of, scale: items[i].scales?.[m.name], min_improvement: m.limit }, [m.estimate, m.low, m.high])];
  }));
  const missing = judgeable.map((ok, i) => (ok ? null : `Groups were not judged for ${"AB"[i]}.`)).filter(Boolean).join(" ");
  const small = new Set(items.flatMap((i) => (i.report.segments ?? []).filter((g) => g.metrics.some((m) => m.outcome === "not_judged" && m.limit != null))
    .map((g) => `${g.column}: ${g.value}`))).size;
  if (!rows.size) {
    return section(title, null, el("p", {}, missing || (small ? `No harm found, but ${counted(small, "group")} could not be judged in full.` : "Neither model harms a group beyond its limit.")));
  }
  const cell = (row, i) => {
    const m = row.cells[i];
    if (m) return status("bad", `${m[1].effect(m[0].estimate)}, beyond its limit`);
    const same = judgeable[i] && items[i].report.segments.find((g) => `${g.column}: ${g.value}` === row.name)?.metrics.find((x) => x.name === row.metric);
    if (!same || same.outcome === "not_judged") return "Not judged";
    const of = items[i].report.metrics.find((x) => x.name === row.metric);
    return `${reader({ ...of, scale: items[i].scales?.[row.metric] }, [same.estimate, same.low, same.high]).effect(same.estimate)}, ` +
      outcomeWord(same.outcome, same.limit).toLowerCase();
  };
  return section(title, missing || null, table(title, [{ label: "Group", row: true }, { label: "Metric" },
    { label: "A" }, { label: "B" }], [...rows.values()].map((r) => [r.name, r.metric, cell(r, 0), cell(r, 1)]),
  { stack: true }));
}

function checksSection(items) {
  const names = [...new Set(items.flatMap((i) => i.report.checks.map((c) => c.name)))];
  const rows = names.map((name) => [name, ...items.map((i) => i.report.checks.find((c) => c.name === name)?.passed)]);
  const show = (list) => table("Data checks", [{ label: "Check", row: true }, { label: "A" }, { label: "B" }],
    list.map(([name, ...passed]) => [checkTitle({ name, passed: passed.every((p) => p !== false) }), ...passed.map((p) =>
      (p === undefined ? "–" : status(p ? "good" : "bad", p ? "Passed" : "Failed")))]));
  const telling = rows.filter(([, a, b]) => !a || !b);
  return section("Data checks", null,
    telling.length ? show(telling) : el("p", {}, status("good", `All ${rows.length} data checks passed for both`)),
    telling.length < rows.length
      ? el("details", {}, el("summary", {}, `Show all ${rows.length} checks`), show(rows)) : null);
}

// Outcomes mean nothing when the log could not judge that candidate.
const judged = (r) => (r.checks.some((c) => !c.passed)
  ? r.metrics.map((m) => ({ ...m, outcome: "not_judged" })) : r.metrics);
