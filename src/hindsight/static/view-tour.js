// A guided demo on simulated data. Each step ends in a different decision.

import { id } from "./api.js";
import { busy, el, pageHead, rowVerdict } from "./dom.js";
import { reader } from "./format.js";
import { reportHref, rolloutHref } from "./shared.js";

const STEPS = [
  { scenario: "better", expect: "approve", title: "Approve a better model",
    before: "Today's model made 30,000 logged decisions. Hindsight works out how many customers a new model would have " +
      "converted on those same decisions, without showing it to anyone.",
    after: "The release rules passed. Review any groups with too little evidence before considering a gradual rollout." },
  { scenario: "hidden-harm", expect: "block", title: "Catch harm that the average hides",
    before: "This model also converts more customers on average. A dashboard with one number would ship it.",
    after: "The average gain is real, but tablet users would lose far more than the allowed limit." },
  { scenario: "outdated", expect: "insufficient_evidence", title: "Refuse to answer from an old log", hide: true,
    before: "Over the whole log, this model looks like a clear win.",
    after: "The log suggests a gain, but it has gone from the newest data. Refusing is safer than approving the past." },
  { scenario: "broken-logging", expect: "insufficient_evidence", title: "Notice that the log itself is wrong", hide: true,
    before: "This model is good, but the live system recorded the wrong probabilities.",
    after: "The recorded probabilities do not match what happened, so no number from this log can be trusted." },
];

// Kept while the page stays open, so opening a report does not lose the visitor's place.
const runs = {};
let rollout = null; // {id, evaluation}

export async function tourView(ctx) {
  if (!ctx.can("submitter")) {
    ctx.main.replaceChildren(pageHead("Guided tour", "Your role can read results. Running the tour needs a submitter."),
      el("div", {}, el("a", { class: "button", href: "#/evaluations" }, "See the evaluations instead")));
    return;
  }
  if (rollout) await ctx.api(`/api/rollouts/${id(rollout.id)}`).then((r) => { rollout.view = r; }).catch((e) => {
    if (e.stale) throw e;
    rollout = null;
  });
  const say = el("p", { class: "sr", role: "status" }), list = el("ol", { class: "steps" }), progress = el("p", { class: "sub" });

  const finished = (run) => new Promise((resolve, reject) => {
    ctx.poll(async () => {
      try {
        const item = await ctx.api(`/api/evaluations/${id(run)}`);
        if (item.status === "running") return true;
        resolve(item);
      } catch (e) {
        reject(e);
      }
      return false;
    }, 350);
  });

  async function run(s, n, button, problem) {
    await busy(button, problem, async () => {
      button.textContent = say.textContent = "Replaying 30,000 decisions…";
      try {
        const made = await ctx.api(`/api/demo/${id(s.scenario)}`, { method: "POST" });
        const item = await finished(made.id);
        if (item.status !== "done") throw new Error(item.error ?? "The evaluation failed.");
        const primary = item.report.metrics.find((m) => m.role === "primary");
        runs[s.scenario] = { id: item.id, status: item.status, verdict: item.report.verdict, primary, scale: item.scales?.[primary.name] };
        draw();
        list.children[n].querySelector("a").focus({ preventScroll: true });
        say.textContent = list.children[n].querySelector(".status").textContent;
      } finally {
        button.textContent = "Run this step";
      }
    });
  }

  function step(s, n, now) {
    const done = runs[s.scenario], problem = el("div");
    if (!done && n !== now) return el("li", {}, el("h2", { class: "muted" }, s.title));
    const button = el("button", { type: "button", class: "button primary", "aria-label": `Run this step: ${s.title}` }, "Run this step");
    button.addEventListener("click", () => run(s, n, button, problem));
    const m = done?.primary, read = m && reader({ ...m, scale: done.scale }, [m.dr.estimate, m.dr.low, m.dr.high]);
    return el("li", { class: done ? "done" : "now" }, el("div", { class: "stack" }, el("h2", {}, s.title),
      done ? el("div", { class: "outcome" }, rowVerdict(done),
        el("p", {}, done.verdict === s.expect ? s.after : "This run ended differently from usual. The report says why."),
        s.hide ? null : el("p", { class: "sub" }, `On average: ${read.level(m.logged_mean)} of customers convert today, ` +
          `${read.level(m.candidate_mean)} with the new model.`),
        el("a", { href: reportHref(done.id), "aria-label": `Open the full report — ${s.title}` }, "Open the full report"))
        : [el("p", {}, s.before), el("div", { class: "actions" }, button), problem]));
  }

  function live(now) {
    const approved = runs.better, problem = el("div"), title = "Watch it go live, then break it";
    const view = rollout?.evaluation === approved?.id ? rollout?.view : null;
    if (!view && now !== STEPS.length) return el("li", {}, el("h2", { class: "muted" }, title));
    if (view) {
      const did = [["Add good traffic", (view.history ?? []).length > 0], ["Go to the next step", view.stage > 0],
        ["Add harmful traffic until it stops itself", view.state === "rolled_back"]];
      return el("li", { class: did.every(([, ok]) => ok) ? "done" : "now" }, el("div", { class: "stack" }, el("h2", {}, title),
        el("ul", { class: "rows" }, did.map(([words, ok]) => el("li", {}, el("div", {}, words),
          el("span", { class: ok ? "status good" : "sub" }, ok ? "Done" : "To do")))),
        el("div", {}, el("a", { class: "button", href: rolloutHref(rollout.id) }, "Open the rollout"))));
    }
    const go = el("button", { type: "button", class: "button primary" }, "Start its rollout");
    go.addEventListener("click", () => busy(go, problem, async () => {
      const made = await ctx.api("/api/rollouts", { method: "POST", // the simulation gives every user three decisions
        json: { evaluation_id: approved.id, plan: { decisions_per_unit: 3 } } });
      rollout = { id: made.id, evaluation: approved.id };
      location.hash = rolloutHref(made.id);
    }));
    return el("li", { class: "now" }, el("div", { class: "stack" }, el("h2", {}, title),
      el("p", {}, "A replay is a prediction. When a model goes live step by step, Hindsight watches the real results and says " +
        "go on, wait, or stop. On the next page, add good traffic and go to the next step. Then add harmful traffic."),
      el("div", { class: "actions" }, go), problem));
  }

  function draw() {
    const first = STEPS.findIndex((s) => !runs[s.scenario]), now = first < 0 ? STEPS.length : first;
    progress.textContent = `${Object.keys(runs).length + (rollout?.view?.state === "rolled_back" ? 1 : 0)} of ${STEPS.length + 1} done`;
    list.replaceChildren(...STEPS.map((s, n) => step(s, n, now)), live(now));
  }
  draw();
  ctx.main.replaceChildren(say, pageHead("Guided tour", "Five short steps on simulated data. Nothing leaves this computer.", progress),
    el("div", { class: "card" }, list),
    el("div", { class: "card stack" }, el("h2", {}, "Ready for your own model?"),
      el("p", { class: "muted" }, "Your live system must sometimes choose at random and record the probability it used. Without " +
        "that, no tool can answer this question. Then you need that log and what the new model would have done."),
      el("div", { class: "actions" }, el("a", { class: "button", href: "#/new" }, "Set up my evaluation"))));
}
