// Pieces used by more than one view.

import { id } from "./api.js";
import { miniInterval, miniScales, splitBar } from "./charts.js";
import { busy, el, rowVerdict, state, status, table, when } from "./dom.js";
import { count, counted, isNum, percent, reader } from "./format.js";

export const approvalCount = (r) => `${r.given.length} of ${r.needed} approvals`;
/** Not rounded: whoever approves must see what will count. */
const exactly = (share) => `${Number((share * 100).toPrecision(6))}%`;
/** How bold a rollout may be, in the order of bounds.py. */
export const boundsText = (b) => `a first step of at most ${exactly(b.max_first_share)}, at least ${count(b.min_units_per_stage)} users in each group per step, ` +
  `an alpha of at most ${exactly(b.max_alpha)}, and fallbacks of at most ${exactly(b.max_fallback_share)}`;
export const policyHref = (p) => `#/policies/${id(p.project)}/${id(p.name)}`;
export const modelHref = (m) => `#/models/${id(m.project ?? "default")}/${id(m.name)}`;
export const reportHref = (run) => `#/evaluations/${id(run)}`;
export const rolloutHref = (rollout) => `#/rollouts/${id(rollout)}`;

/** A list of evaluations. `extra(row)` may put a control in front of each. */
export function evaluationList(rows, { projects = [], extra } = {}) {
  const scales = miniScales(rows);
  return listOf("evaluations", ["Name", "Verdict", "Main metric", "Change", "Likely range", "Against its limit", "Created"], rows.map((r) => {
    const p = r.primary, read = p && reader(p, [p.estimate, p.low, p.high]);
    const where = projects.length > 1 ? `${projects.find((x) => x.slug === r.project)?.name ?? r.project} · ` : "";
    return el("li", { class: "item" }, extra?.(r),
      el("div", { class: "name" }, el("a", { href: reportHref(r.id), title: r.name, "data-key": `run-${r.id}` }, r.name),
        el("div", { class: "sub mono" }, `${where}${r.id.slice(0, 8)}`)),
      el("div", { class: "state" }, rowVerdict(r)),
      ...(p ? [el("div", { class: "metric", title: p.name }, p.name), el("div", { class: "effect", "data-metric": p.name }, read.effect(p.estimate)),
        el("div", { class: "span" }, read.range(p.low, p.high)), miniInterval(p, scales(r), r.verdict === "insufficient_evidence", 140, 18)]
        : [el("div", { class: "metric muted" }, r.status === "running" ? "Evaluating" : "No result")]),
      el("div", { class: "when" }, when(r.created_at)));
  }));
}

/** Rows with headings above them. The headings only help the eye: every cell also makes sense alone. */
const listOf = (kind, heads, items) => el("div", { class: `list ${kind}` },
  el("div", { class: "list-head", "aria-hidden": "true" }, heads.map((h) => el("span", {}, h))), el("ul", {}, items));

/** The columns every table of results ends with: the change, its range drawn and written, the limit and the result. */
export const EFFECT = [{ label: "Change", num: true }, { label: "Likely range" }, { label: "Requirement" }, { label: "Result" }];
export const effect = (say, p, scale, muted) => [el("strong", {}, say.effect(p.estimate)),
  el("div", { class: "drawn" }, miniInterval(p, scale, muted, 180, 18), el("div", { class: "sub" }, say.range(p.low, p.high))),
  el("span", { class: "asked" }, say.asks(p.min_improvement))];
export const results = (caption, columns, rows) => {
  const node = table(caption, columns, rows, { stack: true });
  node.classList.add("results");
  return node;
};

export const HOURS = 3600e3;
/** A running rollout that stopped reporting looks calm, so it has to be named. */
export const silent = (r, now = Date.now()) => r.state === "running" && r.decision != null &&
  now - new Date(r.updated_at).getTime() > 6 * HOURS;

const routers = (n) => (n === 1 ? "1 router" : `${n} routers`);

/** What the routers of a stopped rollout still leave open: a tone and a sentence, or null without routers. */
export function unconfirmed(r) {
  const many = (word) => (r.routers ?? []).filter((x) => x.status === word).length;
  if (many("ignoring")) return ["bad", `${routers(many("ignoring"))} still sent traffic after being told to stop. Take the new model out of service by hand.`];
  if (many("silent")) return ["bad", `${routers(many("silent"))} went silent before confirming the stop. Check that the new model gets no traffic.`];
  if (many("waiting")) return ["warn", `Waiting for ${routers(many("waiting"))} to confirm that no more traffic goes to the new model.`];
  return null;
}

/** How often the current model had to answer for the new one: a tone and a sentence. Not measured is never zero. */
export function fallbacks(r) {
  const { requests, answered, recent, limit, unmeasured, too_high: tooHigh } = r.fallbacks ?? {};
  const mute = unmeasured > 0, open = (r.routers ?? []).some((x) => x.pending);
  if (answered == null) {
    const why = mute ? "These routers do not report it." : open ? "The first requests have only just been sent." : r.routers?.length ? "No request was meant for it yet." : "No router reports to Hindsight.";
    return ["neutral", `Not measured: how often the new model could not be reached. ${why}`];
  }
  const more = mute ? " Some routers do not report this." : "";
  const share = requests ? answered / requests : 0;
  if (mute && !tooHigh) {
    // A few good requests must not speak for many that nobody measured.
    return ["neutral", `Measured for only ${count(requests)} of ${counted(requests + unmeasured, "request")} to the new model in this step. ` +
      (answered ? `Of those, ${count(answered)} (${percent(share)}) could not reach it, so the current model answered them.` : "Those all reached it.") + " The other routers do not report this."];
  }
  const lately = tooHigh && share <= limit; // a long good time before it went away
  const said = lately ? `The new model could not be reached for ${percent(recent)} of its latest requests, so the current model answered them.`
    : `The new model could not be reached for ${count(answered)} of its ${counted(requests, "request")} in this step (${percent(share)}), so the current model answered them.`;
  return tooHigh ? ["bad", said + more] : answered ? ["neutral", said + more]
    : open ? ["neutral", `The new model could be reached for all ${counted(requests, "request")} in this step of which that is known so far.`]
      : ["good", `The new model could be reached for all of its ${counted(requests, "request")} in this step.`];
}

/** Metrics that look poor although nothing is proven: a goal below today, or most of an allowed loss used up. */
export const weakSpots = (r) => (r.metrics ?? []).filter((m) => {
  const now = r.decision?.metrics?.find((x) => x.name === m.name)?.estimate;
  return isNum(now) && now < Math.min(0, 0.7 * m.min_improvement);
});

/** Metrics that nothing has been proven about yet. Going further is allowed then, but it is no all-clear. */
export const unproven = (r) => (r.decision?.metrics ?? []).filter((m) => m.outcome === "uncertain").map((m) => m.name);

/** What one rollout needs from a person now, as [tone, words]. */
export function advice(r) {
  if (r.watching) {
    return { aged: ["bad", "The new model has aged"], mismatch: ["bad", "Traffic split is wrong"], good: ["good", "Completed, and still better"] }[r.health?.word] ??
      ["neutral", "Completed, still being watched"];
  }
  if (r.state !== "running") return null;
  if (r.decision?.paused) return ["bad", "Paused at zero traffic"];
  if (r.decision?.split_mismatch) return ["bad", "Traffic split is wrong"];
  if (r.fallbacks?.too_high) return ["bad", "The new model cannot be reached"];
  if (r.decision?.waiting) return ["info", "Good results, waiting for the routers"];
  if (silent(r)) return ["warn", "No new results"];
  const next = percent(r.plan.stages[r.stage + 1] ?? 1);
  return { advance: weakSpots(r).length ? ["warn", `Allowed to go to ${next}, but results look weak`]
    : unproven(r).length ? ["info", `Allowed to go to ${next}, not proven yet`] : ["good", `Safe to go to ${next}`],
    hold: ["neutral", "Collecting evidence"] }[r.decision?.action] ?? ["info", "Waiting for traffic"];
}

export const rolloutList = (rows, projects = []) => listOf("rollouts", ["Name", "State", "Traffic", "Status", "Updated"], rows.map((r) => {
  const now = advice(r);
  return el("li", { class: "item" },
    el("div", { class: "name" }, el("a", { href: rolloutHref(r.id), title: r.name, "data-key": `rollout-${r.id}` }, r.name),
      el("div", { class: "sub mono" }, `${projects.length > 1 ? `${r.project} · ` : ""}${r.id.slice(0, 8)}`)),
    el("div", { class: "state" }, state(r.state)),
    el("div", { class: "share" }, el("span", {}, percent(r.traffic_share)), splitBar(r.traffic_share)),
    el("div", { class: "says" }, now ? status(...now) : rolloutReason(r, "")),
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
  : r.state === "rolled_back" && failedNames(r).length ? `${failedNames(r).join(" and ")} got clearly worse than allowed on live traffic.` +
    (r.decision.metrics.some((m) => m.since) ? " The newest results show it, all results together do not yet." : "")
    : r.watching && r.health ? r.health.reason : plain(r.decision?.reason ?? waiting);

export const failedNames = (r) => (r.decision?.metrics ?? []).filter((m) => m.outcome === "fail").map((m) => m.name);

/** The advice stands next to the reason, so the reason need not repeat it. */
export const plain = (reason) => reason.replace(/^(Roll back|Hold|Complete|Advance to [^:]*): /, "")
  .replace(/^(this|enough|not|every|sample|the)\b/, (word) => word[0].toUpperCase() + word.slice(1)); // never a metric's name
