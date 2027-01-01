import { el, empty, pageHead, section, status, swap, when } from "./dom.js";
import { count, percent } from "./format.js";
import { recheckNeed } from "./rechecks.js";
import { advice, approvalCount, demoButtons, evaluationList, fallbacks, reportHref, rolloutHref, rolloutList, modelHref, silent, unconfirmed } from "./shared.js";

/** Rollouts that wait for a person, most urgent first. */
function urgent(rollouts, waiting, series, canConfirm) {
  const found = waiting.map((e) => [4, { id: e.id, name: e.name, updated_at: e.created_at }, "warn", "Waiting for approval",
    `${approvalCount(e)}. ${e.refusal ?? "You can approve it."}`, "Review", reportHref(e.id)]);
  for (const c of series) {
    const need = recheckNeed(c);
    if (need) found.push([need[0] === "bad" ? 1 : 3, { id: c.id, name: c.name, updated_at: c.checks[0]?.created_at ?? c.created_at }, ...need, "Open", modelHref(c)]);
  }
  for (const r of rollouts) {
    const open = r.state !== "running" && !r.router_checked ? unconfirmed(r) : null;
    if (r.state === "rolled_back" && !r.router_checked) {
      const next = canConfirm ? "Check that your router sends the new model no traffic." : "Traffic to the new model should now be 0%.";
      found.push([0, r, "bad", "Rolled back", `Stopped at ${percent(r.plan.stages[r.stage])}. ${open?.[1] ?? next}`,
        canConfirm ? "Open and confirm" : "View rollout"]);
    } else if (r.state === "aborted" && open) {
      found.push([0, r, open[0], "Stop not confirmed", open[1], "Open"]);
    } else if (r.state === "running" && r.decision?.paused) {
      found.push([0, r, ...advice(r), r.decision.reason, "Review"]);
    } else if (r.state === "running" && r.decision?.split_mismatch) {
      found.push([1, r, "bad", "Traffic split is wrong", "The comparison cannot be trusted until this is fixed.", "Look into it"]);
    } else if (r.fallbacks?.too_high) {
      found.push([1, r, ...advice(r), fallbacks(r)[1], "Look into it"]);
    } else if (silent(r)) {
      found.push([2, r, "warn", "No new results", "Check the job that reports live results.", "Open"]);
    } else if (r.state === "running" && r.decision?.action === "advance") {
      found.push([3, r, ...advice(r), `Now at ${percent(r.traffic_share)} of traffic.`, "Review"]);
    }
  }
  return found.sort((a, b) => a[0] - b[0]);
}

const REFRESH = 15e3;

export async function overviewView(ctx) {
  const shown = await draw(ctx);
  if (!shown) return;
  let last = shown;
  ctx.poll(async () => {
    if (document.querySelector("dialog[open]")) return true; // never change the page under an open dialog
    last = await draw(ctx, last);
    return Boolean(last);
  }, REFRESH);
}

/** Draws the page unless nothing changed since `before`. Returns what it shows, or null on the first run. */
async function draw(ctx, before) {
  const [projects, recent, running, stopped, aborted, waiting, series] = await Promise.all([
    ctx.api("/api/projects"), ctx.api("/api/evaluations?limit=6"),
    ctx.api("/api/rollouts?state=running&limit=200"), ctx.api("/api/rollouts?state=rolled_back&limit=200"),
    ctx.api("/api/rollouts?state=aborted&limit=200"),
    ctx.api("/api/approvals"), ctx.api("/api/rechecks?active=true"),
  ]);
  if (!recent.length) {
    if (!before) await firstRun(ctx);
    return null;
  }
  const now = JSON.stringify([projects, recent, running, stopped, aborted, waiting, series, new Date().getHours()]);
  if (now === before) return now;
  const sum = (key) => projects.reduce((total, p) => total + (p[key] ?? 0), 0);
  const needs = urgent([...stopped, ...aborted, ...running], waiting, series, ctx.can("submitter"));
  const calm = running.filter((r) => !needs.some(([, n]) => n.id === r.id));
  const stat = (tone, word, key, verdict) => el("li", {},
    el("a", { href: `#/evaluations?verdict=${verdict}` }, el("b", {}, count(sum(key))), status(tone, word)));
  swap(ctx.main, ...[
    pageHead("Overview", null, ...(ctx.can("submitter") ? [el("a", { class: "button", href: "#/tour" }, "Take the tour")] : [])),
    needs.length ? el("section", { class: "stack" }, el("h2", {}, "Needs attention"),
      el("ul", { class: "needs" }, needs.slice(0, 5).map(([, r, tone, title, text, go, href = rolloutHref(r.id)]) => el("li", { class: tone },
        status(tone, title), el("div", {}, el("div", { class: "needs-name" }, el("strong", {}, r.name), el("span", { class: "sub mono" }, r.id.slice(0, 8)),
          el("span", { class: "sub" }, when(r.updated_at))), el("p", { class: "muted" }, text)),
        el("a", { class: "button small", href, "data-key": `need-${r.id}`, "aria-label": `${go}: ${r.name}` }, go)))),
      needs.length > 5 ? el("a", { href: "#/rollouts" }, `and ${needs.length - 5} more`) : null) : null,
    el("section", { class: "stack" }, el("h2", {}, "Verdicts"),
      el("ul", { class: "stats" }, stat("good", "Approved", "approved", "approve"),
        stat("bad", "Blocked", "blocked", "block"), stat("warn", "Not enough evidence", "refused", "insufficient_evidence"))),
    calm.length ? el("section", { class: "stack" }, el("div", { class: "row-between" }, el("h2", {}, "Active rollouts"),
      el("a", { href: "#/rollouts" }, "All rollouts")), rolloutList(calm.slice(0, 3), projects)) : null,
    el("section", { class: "stack" }, el("div", { class: "row-between" }, el("h2", {}, "Recent evaluations"),
      el("a", { href: "#/evaluations" }, "All evaluations")), evaluationList(recent, { projects })),
  ].filter(Boolean));
  return now;
}

async function firstRun(ctx) {
  const problem = el("div");
  const head = pageHead("Judge a new model before customers see it",
    "Hindsight replays decisions you already logged, says whether the new model may ship, and then watches it go live.");
  if (!ctx.can("submitter")) {
    ctx.main.replaceChildren(head, empty("No evaluations yet",
      "Your role can read results. Ask a submitter to run the first evaluation."));
    return;
  }
  const demos = await demoButtons(ctx, problem);
  ctx.main.replaceChildren(head,
    el("div", { class: "actions" }, el("a", { class: "button primary", href: "#/tour" }, "Take the 5-minute tour"),
      el("a", { class: "button", href: "#/new" }, "Use my own data")),
    section("Or run one demo", "Simulated data, a few seconds each. They end in different answers.", problem, demos));
}
