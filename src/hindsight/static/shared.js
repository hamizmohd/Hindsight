// Pieces used by more than one view.

import { id } from "./api.js";
import { miniInterval, miniScales, splitBar } from "./charts.js";
import { busy, el, rowVerdict, state, status, when } from "./dom.js";
import { isNum, percent, reader } from "./format.js";

export const reportHref = (run) => `#/evaluations/${id(run)}`;
export const rolloutHref = (rollout) => `#/rollouts/${id(rollout)}`;

/** A list of evaluations. `extra(row)` may put a control in front of each. */
export function evaluationList(rows, { projects = [], extra } = {}) {
  const scales = miniScales(rows);
  return el("ul", { class: "list" }, rows.map((r) => {
    const p = r.primary, read = p && reader(p, [p.estimate, p.low, p.high]);
    const where = projects.length > 1 ? `${projects.find((x) => x.slug === r.project)?.name ?? r.project} · ` : "";
    return el("li", { class: "item" }, extra?.(r),
      el("div", { class: "name" }, el("a", { href: reportHref(r.id), title: r.name, "data-key": `run-${r.id}` }, r.name),
        el("div", { class: "sub" }, `${where}${r.id.slice(0, 8)}`)),
      el("div", { class: "state" }, rowVerdict(r)),
      p ? el("div", { class: "effect" }, miniInterval(p, scales(r), r.verdict === "insufficient_evidence"),
        el("div", {}, el("strong", {}, read.effect(p.estimate)), el("span", { class: "muted" }, ` ${p.name}`),
          el("div", { class: "sub" }, `likely ${read.range(p.low, p.high)}`)))
        : el("div", { class: "effect muted" }, r.status === "running" ? "Being judged now" : "No result"),
      el("div", { class: "when" }, when(r.created_at)));
  }));
}

export const HOURS = 3600e3;
/** A running rollout that stopped reporting looks calm, so it has to be named. */
export const silent = (r, now = Date.now()) => r.state === "running" && r.decision != null &&
  now - new Date(r.updated_at).getTime() > 6 * HOURS;

/** Metrics that look poor although nothing is proven: a goal below today, or most of an allowed loss used up. */
export const weakSpots = (r) => (r.metrics ?? []).filter((m) => {
  const now = r.decision?.metrics?.find((x) => x.name === m.name)?.estimate;
  return isNum(now) && now < Math.min(0, 0.7 * m.min_improvement);
});

/** What one rollout needs from a person now, as [tone, words]. */
export function advice(r) {
  if (r.state !== "running") return null;
  if (r.decision?.split_mismatch) return ["bad", "Traffic split is wrong"];
  if (silent(r)) return ["warn", "No new results"];
  const next = percent(r.plan.stages[r.stage + 1] ?? 1);
  return { advance: weakSpots(r).length ? ["warn", `Allowed to go to ${next}, but results look weak`] : ["good", `Safe to go to ${next}`],
    hold: ["neutral", "Collecting evidence"] }[r.decision?.action] ?? ["info", "Waiting for traffic"];
}

export const rolloutList = (rows, projects = []) => el("ul", { class: "list" }, rows.map((r) => {
  const now = advice(r);
  return el("li", { class: "item" },
    el("div", { class: "name" }, el("a", { href: rolloutHref(r.id), title: r.name, "data-key": `rollout-${r.id}` }, r.name),
      el("div", { class: "sub" }, `${projects.length > 1 ? `${r.project} · ` : ""}${r.id.slice(0, 8)}`)),
    el("div", { class: "state" }, state(r.state)),
    r.state === "running"
      ? el("div", { class: "share stack tight" }, now ? status(...now) : null, splitBar(r.traffic_share),
        el("div", { class: "sub" }, `${percent(r.traffic_share)} of traffic`))
      : el("div", { class: "says" }, rolloutReason(r, "")),
    el("div", { class: "when" }, when(r.updated_at)));
}));

/** Demos to run. Each starts an evaluation and opens its report. */
export async function demoButtons(ctx, problem, project) {
  const scenarios = await ctx.api("/api/scenarios");
  return el("ul", { class: "rows" }, scenarios.map((s) => {
    const button = el("button", { type: "button", class: "button small", "aria-label": `Run demo: ${s.title}` }, "Run");
    button.addEventListener("click", () => busy(button, problem, async () => {
      const q = project?.() ? `?project=${id(project())}` : "";
      const made = await ctx.api(`/api/demo/${id(s.id)}${q}`, { method: "POST" });
      location.hash = reportHref(made.id);
    }));
    return el("li", {}, el("div", {}, el("strong", {}, s.title), el("p", { class: "sub" }, s.description)), button);
  }));
}

/** Why a rollout is where it is. An aborted one keeps its last advice, which no longer applies. */
export const rolloutReason = (r, waiting) => r.state === "aborted"
  ? "Stopped by a person. Your router should send no traffic to the new model."
  : r.state === "rolled_back" && failedNames(r).length ? `${failedNames(r).join(" and ")} got clearly worse than allowed on live traffic.`
    : plain(r.decision?.reason ?? waiting);

export const failedNames = (r) => (r.decision?.metrics ?? []).filter((m) => m.outcome === "fail").map((m) => m.name);

/** The advice stands next to the reason, so the reason need not repeat it. */
export const plain = (reason) => reason.replace(/^(Roll back|Hold|Complete|Advance to [^:]*): /, "")
  .replace(/^(this|enough|not|every|sample)\b/, (word) => word[0].toUpperCase() + word.slice(1)); // never a metric's name
