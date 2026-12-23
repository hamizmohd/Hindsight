import { el, empty, pageHead, section, status, when } from "./dom.js";
import { count, percent } from "./format.js";
import { HOURS, advice, demoButtons, evaluationList, rolloutHref, rolloutList, silent } from "./shared.js";

/** Rollouts that wait for a person, most urgent first. */
function urgent(rollouts, now = Date.now()) {
  const found = [];
  for (const r of rollouts) {
    if (r.state === "rolled_back" && now - new Date(r.updated_at).getTime() < 7 * 24 * HOURS && !r.router_checked) {
      found.push([0, r, "bad", "Rolled back", `Stopped at ${percent(r.plan.stages[r.stage])}. Check that your router sends the new model no traffic.`, "Open and confirm"]);
    } else if (r.state === "running" && r.decision?.split_mismatch) {
      found.push([1, r, "bad", "Traffic split is wrong", "The comparison cannot be trusted until this is fixed.", "Look into it"]);
    } else if (silent(r)) {
      found.push([2, r, "warn", "No new results", "Check the job that reports live results.", "Open"]);
    } else if (r.state === "running" && r.decision?.action === "advance") {
      found.push([3, r, ...advice(r), `Now at ${percent(r.traffic_share)} of traffic.`, "Review"]);
    }
  }
  return found.sort((a, b) => a[0] - b[0]);
}

export async function overviewView(ctx) {
  const [projects, recent, running, stopped] = await Promise.all([
    ctx.api("/api/projects"), ctx.api("/api/evaluations?limit=6"),
    ctx.api("/api/rollouts?state=running&limit=100"), ctx.api("/api/rollouts?state=rolled_back&limit=5"),
  ]);
  if (!recent.length) return firstRun(ctx);
  const sum = (key) => projects.reduce((total, p) => total + (p[key] ?? 0), 0);
  const needs = urgent([...stopped, ...running]);
  const calm = running.filter((r) => !needs.some(([, n]) => n.id === r.id));
  const stat = (tone, word, key, verdict) => el("li", {},
    el("a", { href: `#/evaluations?verdict=${verdict}` }, el("b", {}, count(sum(key))), status(tone, word)));
  ctx.main.replaceChildren(...[
    pageHead("Overview", null, ...(ctx.can("submitter") ? [el("a", { class: "button", href: "#/tour" }, "Take the tour")] : [])),
    needs.length ? el("section", { class: "stack" }, el("h2", {}, "Needs you"),
      el("ul", { class: "needs" }, needs.slice(0, 5).map(([, r, tone, title, text, go]) => el("li", { class: tone },
        el("div", {}, el("div", { class: "needs-name" }, el("strong", {}, r.name), el("span", { class: "sub mono" }, r.id.slice(0, 8))), status(tone, title),
          el("p", { class: "muted" }, text, " ", when(r.updated_at))),
        el("a", { class: "button", href: rolloutHref(r.id), "aria-label": `${go}: ${r.name}` }, go)))),
      needs.length > 5 ? el("a", { href: "#/rollouts" }, `and ${needs.length - 5} more`) : null) : null,
    el("section", { class: "stack" }, el("h2", {}, "Decisions so far"),
      el("ul", { class: "stats" }, stat("good", "Approved", "approved", "approve"),
        stat("bad", "Blocked", "blocked", "block"), stat("warn", "No clear answer", "refused", "insufficient_evidence"))),
    calm.length ? el("section", { class: "stack" }, el("div", { class: "row-between" }, el("h2", {}, "Running normally"),
      el("a", { href: "#/rollouts" }, "All rollouts")), rolloutList(calm.slice(0, 3), projects)) : null,
    el("section", { class: "stack" }, el("div", { class: "row-between" }, el("h2", {}, "Recent evaluations"),
      el("a", { href: "#/evaluations" }, "All evaluations")), evaluationList(recent, { projects })),
  ].filter(Boolean));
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
