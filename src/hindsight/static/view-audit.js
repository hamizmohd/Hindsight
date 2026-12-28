import { query } from "./api.js";
import { busy, el, empty, loading, pageHead, status } from "./dom.js";
import { counted, dated, dateTime } from "./format.js";
import { policyHref, reportHref, rolloutHref } from "./shared.js";

const PAGE = 50;
export const WORDS = {
  "evaluation.started": "Evaluation started", "evaluation.finished": "Evaluation finished",
  "evaluation.failed": "Evaluation failed", "rollout.started": "Rollout started",
  "rollout.router_checked": "Router confirmed: no traffic to the stopped model",
  "rollout.router_followed": "Routers confirmed: no traffic to the stopped model",
  "rollout.router_problem": "A router did not confirm the stop",
  "rollout.observed": "Live results added", "rollout.advanced": "Rollout moved to the next step", "rollout.confirmed": "Routers said how often the new model was reached",
  "rollout.rolled_back": "Rolled back", "rollout.completed": "Rollout completed", "rollout.aborted": "Rollout stopped",
  "rollout.split_mismatch": "Wrong traffic split found", "rollout.unreachable": "The new model could not be reached too often", "rollout.watched": "Results since the rollout added",
  "rollout.aged": "The new model has aged", "rollout.watch_mismatch": "Wrong traffic split since the rollout",
  "rollout.watch_ended": "The new model given to everyone",
  "recheck.started": "Re-checks started", "recheck.late": "No new log for a re-check",
  "recheck.refused": "New log not usable", "recheck.stopped": "Re-checks stopped",
  "key.created": "Access key created", "key.revoked": "Access key revoked", "key.kind_set": "Said whose an access key is", "project.created": "Project created",
  "project.approvals_changed": "Approvals needed changed", "project.bounds_changed": "Limits for rollouts changed", "policy.saved": "Policy saved", "release.approved": "Approved for rollout",
  "release.withdrawn": "Approval withdrawn",
  "person.added": "First sign-in with a company account", "person.blocked": "Person blocked", "person.allowed": "Person allowed again",
  "session.started": "Signed in", "session.ended": "Signed out",
  "log.derived": "Log derived from another", "database.migrated": "Database upgraded", "database.sealed": "Older data sealed during an upgrade",
};
export const VERDICTS = { approve: ": approved", block: ": blocked", insufficient_evidence: ": not enough evidence" };

function subject(e) {
  const [kind] = e.action.split("."), text = String(e.subject ?? "–");
  if (kind === "evaluation" || kind === "release") return el("a", { href: reportHref(text) }, `Evaluation ${text.slice(0, 8)}`);
  if (kind === "policy") {
    const [project, name] = text.split("/");
    return el("a", { href: policyHref({ project, name }) }, `Policy ${name}, version ${e.detail?.version ?? "?"}`);
  }
  if (kind === "rollout") return el("a", { href: rolloutHref(text) }, `Rollout ${text.slice(0, 8)}`);
  return el("span", {}, text.length > 20 ? `${text.slice(0, 8)}…` : text);
}

export async function auditView(ctx) {
  let events = await ctx.api(`/api/audit?limit=${PAGE}`);
  let more = events.length === PAGE;
  const chain = el("div", { role: "status" }), problem = el("div"), list = el("div", { class: "stack" });

  async function verify() {
    chain.replaceChildren(loading("Checking the history…"));
    try {
      const result = await ctx.api("/api/audit/verify");
      chain.replaceChildren(result.ok ? status("good", `History is intact, ${counted(result.checked, "event")} checked`)
        : el("div", {}, status("bad", "The history was altered"), el("p", {}, result.message)));
    } catch (e) {
      if (!e.stale) chain.replaceChildren(status("warn", "Could not check the history"), el("p", {}, e.message));
    }
  }

  const row = (e) => el("li", { class: "event" },
    el("time", { class: "sub", datetime: e.at, title: dateTime(e.at) },
      dated(new Date(e.at), { hour: "2-digit", minute: "2-digit" })),
    el("div", {}, el("strong", {}, (WORDS[e.action] ?? e.action) + (VERDICTS[e.detail?.verdict] ?? "")),
      el("p", { class: "sub" }, subject(e), ` by ${e.actor || "–"}`)),
    el("details", {}, el("summary", {}, `Record ${e.seq}`),
      el("pre", {}, typeof e.detail === "string" ? e.detail : JSON.stringify(e.detail, null, 2)),
      el("pre", {}, `action ${e.action}\nsubject ${e.subject ?? "–"}\nhash ${e.hash}`)));

  const draw = () => {
    if (!events.length) {
      list.replaceChildren(empty("No events yet", "Evaluations, rollouts, keys and projects are recorded here."));
      return;
    }
    const days = new Map();
    for (const e of events) {
      const day = dated(new Date(e.at), { weekday: "long", day: "numeric", month: "long", year: "numeric" });
      if (!days.has(day)) days.set(day, []);
      days.get(day).push(e);
    }
    const older = el("button", { type: "button", class: "button" }, "Load older");
    older.addEventListener("click", () => busy(older, problem, async () => {
      const had = events.length;
      const page = await ctx.api(`/api/audit${query({ limit: PAGE, before: events.at(-1).seq })}`);
      events = [...events, ...page];
      more = page.length === PAGE;
      draw();
      list.querySelectorAll(".event summary")[had]?.focus();
    }));
    list.replaceChildren(...[...days].map(([day, rows]) => el("section", { class: "stack tight" },
      el("h2", { class: "day" }, day), el("ul", { class: "list" }, rows.map(row)))), ...(more ? [el("div", {}, older)] : []));
  };

  draw();
  ctx.main.replaceChildren(pageHead("Audit", "Who did what, and when. Newest first."),
    el("div", { class: "card stack" }, el("div", { class: "row-between" }, chain,
      el("button", { type: "button", class: "button small", onclick: verify }, "Check again")),
    el("details", {}, el("summary", {}, "How this works"), el("p", { class: "muted" }, "Each event is sealed together with the one " +
      "before it, so an edited or missing event shows. Someone who rewrites the whole database file could still hide it."))),
    problem, list);
  void verify();
}
