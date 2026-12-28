// Judging a model again on newer logs: the series on the model page, and what the report says about it.

import { id } from "./api.js";
import { busy, confirmDialog, el, facts, field, section, status, table, toast, verdictTone, verdictWord, when } from "./dom.js";
import { dateTime, reader } from "./format.js";
import { modelHref, reportHref, rolloutHref } from "./shared.js";

const SHOWN = 6;
const every = (days) => (days === 1 ? "every day" : `every ${days} days`);
export const judging = (series) => series.checks.some((c) => c.status === "running");

/** What a series needs from a person now, as [tone, title, text], or null. */
export function recheckNeed(c) {
  if (c.stopped_at) return null;
  const newest = c.checks[0], [problem] = c.problems.filter((p) => !newest || p.at >= newest.created_at);
  if (c.verdict === "block") return ["bad", "Blocked on a newer log", "The model no longer meets its requirements."];
  if (problem) return ["warn", "New log not usable", `The log “${problem.batch}” could not be judged.`];
  if (newest?.status === "failed") return ["warn", "Re-check failed", `The log “${newest.batch}” could not be judged.`];
  if (c.late) return ["warn", "No new log", `One was expected ${every(c.every_days)}. Check the job that writes it.`];
  return null;
}

function standing(c) {
  const need = recheckNeed(c);
  if (need) return need;
  if (c.verdict === "approve") return ["good", "Still passes on newer logs", "The newest log confirms the model."];
  if (c.checks.find((k) => k.verdict === "approve" || k.verdict === "block")?.verdict === "block")
    return ["bad", "Still blocked", "The newest log gives no clear answer, so the block before it stands."];
  if (c.verdict) return ["neutral", "No clear answer from the newest log", "Neither confirmed nor refuted. The next logs may settle it."];
  return ["neutral", "Waiting for the first new log", "Each one is judged by the rules of the first evaluation."];
}

/** `m` is what the server knows about the model. `changed` draws the page again. */
export function recheckSection(ctx, m, changed) {
  const active = m.rechecks.find((c) => !c.stopped_at), old = m.rechecks.filter((c) => c !== active && c.checks.length);
  const first = m.evaluations.find((e) => e.status === "done" && e.look == null);
  if (!active && !old.length && !(first && ctx.can("submitter"))) return null;
  const note = "A verdict describes one log. Re-checks repeat it on newer ones and stay strict enough that judging often does not lead to a wrong answer by luck.";
  return section("Checked again on newer logs", note, active ? running(ctx, active, changed) : null,
    !active && first && ctx.can("submitter") ? startForm(ctx, first, changed) : null,
    old.length ? el("details", { "data-key": "old-rechecks" }, el("summary", {}, "Earlier, stopped re-checks"), checksTable(old.flatMap((c) => c.checks))) : null);
}

function running(ctx, c, changed) {
  const [tone, title, text] = standing(c), problem = el("div");
  const post = (label, path, options, done, before) => {
    const button = el("button", { type: "button", class: "button small", "data-key": `recheck-${path}-${label}` }, label);
    button.addEventListener("click", async () => {
      if (before && (await before()) == null) return;
      await busy(button, problem, async () => {
        await ctx.api(`/api/rechecks/${id(c.id)}/${path}`, { method: "POST", ...options });
        toast(done);
        await changed(true);
      });
    });
    return button;
  };
  const sure = () => confirmDialog({ title: "Stop checking this model?", confirm: "Stop checking",
    body: "New logs are no longer judged. You can start again later, and it stays as strict as if you had not stopped." });
  const may = ctx.can("submitter");
  return el("div", { class: "stack" }, el("div", { class: "stack tight" }, status(judging(c) ? "info" : tone, judging(c) ? "Judging a new log" : title), el("p", {}, text)),
    facts([["New log expected", every(c.every_days)], ["Next one by", dateTime(c.due_at)],
      ["Comes from", c.folder ? `folder ${c.folder}` : "you or a script"]]),
    el("p", {}, "Rules from ", el("a", { href: reportHref(c.evaluation_id) }, "the first evaluation"), "."),
    c.problems.length ? table("Logs that could not be used", [{ label: "Log", row: true }, { label: "Why" }, { label: "Found" }],
      c.problems.map((p) => [p.batch, p.error, when(p.at)]), { stack: true }) : null,
    c.checks.length ? checksTable(c.checks.slice(0, SHOWN)) : null,
    c.checks.length > SHOWN ? el("details", { "data-key": "more-rechecks" }, el("summary", {}, `Show ${c.checks.length - SHOWN} earlier`), checksTable(c.checks.slice(SHOWN))) : null,
    may && !c.simulatable ? sendForm(ctx, c, changed) : null,
    may ? el("div", { class: "actions" },
      c.simulatable ? [post("Add a good log", "simulate", { json: { effect: "good" } }, "A simulated log was added."),
        post("Add a log where it got worse", "simulate", { json: { effect: "harmful" } }, "A simulated log was added.")] : null,
      post("Stop checking", "stop", {}, "This model is no longer checked again.", sure)) : null,
    problem);
}

function checksTable(checks) {
  return table("Re-checks", [{ label: "Log", row: true }, { label: "Result" }, { label: "Main metric" }, { label: "Change", num: true }, { label: "Judged" }],
    checks.map((k) => {
      const p = k.primary, read = p && reader(p, [p.estimate, p.low, p.high]);
      return [el("a", { href: reportHref(k.id) }, k.batch),
        k.verdict ? status(verdictTone(k.verdict), verdictWord(k.verdict)) : k.status === "running" ? status("info", "Judging") : status("bad", "Failed"),
        p?.name ?? "–", p ? el("div", {}, read.effect(p.estimate), el("div", { class: "sub" }, read.range(p.low, p.high))) : "–", when(k.created_at)];
    }), { stack: true });
}

/** A form that marks itself as in use, so that news from the server does not wipe what was typed. */
const formOf = (key, title, words, submit, ...inside) => {
  const problem = el("div"), button = el("button", { class: "button primary" }, words);
  const form = el("form", { class: "form" }, ...inside, el("div", {}, button), problem);
  form.addEventListener("input", () => { form.dataset.dirty = "yes"; });
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    return busy(button, problem, async () => {
      await submit();
      delete form.dataset.dirty;
    });
  });
  return el("details", { "data-key": key }, el("summary", {}, title), form);
};

function startForm(ctx, first, changed) {
  const days = el("input", { type: "number", value: "7", min: "1", max: "365", step: "1", required: true });
  const folder = ctx.me.inbox ? el("input", { type: "text", maxlength: "63", pattern: "[a-z0-9][a-z0-9\\-]*", placeholder: "offers" }) : null;
  return formOf("start-recheck", "Check this model again on newer logs", "Start checking", async () => {
    await ctx.api("/api/rechecks", { method: "POST", json: { evaluation_id: first.id, every_days: Number(days.value),
      ...(folder?.value ? { folder: folder.value } : {}) } });
    toast("This model will be checked again on every new log.");
    await changed(true);
  }, field("recheck-days", "A new log arrives every … days", days, "If none comes in time, Hindsight says so."),
  folder ? field("recheck-folder", "Folder with new logs", folder, "Inside the server's folder for logs. Leave it empty to send logs yourself.") : null);
}

function sendForm(ctx, c, changed) {
  const file = (key, required) => el("input", { type: "file", accept: ".csv,.parquet", required, "data-key": key });
  const logs = file("again-logs", true), candidate = file("again-candidate", true), recent = file("again-recent", false);
  const name = el("input", { type: "text", maxlength: "100", placeholder: "For example its week" });
  return formOf("send-log", "Add a new log now", "Judge this log", async () => {
    const form = new FormData();
    form.append("logs", logs.files[0]);
    form.append("candidate", candidate.files[0]);
    if (recent.files[0]) form.append("recent", recent.files[0]);
    if (name.value.trim()) form.append("batch", name.value.trim());
    await ctx.api(`/api/rechecks/${id(c.id)}/logs`, { method: "POST", form });
    toast("The new log is being judged.");
    ctx.main.querySelector('[data-key="send-log"]').open = false;
    await changed(true);
  }, field("again-logs", "Newer decision log", logs, "Decisions of your live system, in the same columns as before."),
  field("again-candidate", "The same model's probabilities for these decisions", candidate),
  field("again-recent", "Recent traffic (optional)", recent), field("again-name", "Name of this log (optional)", name));
}

/** On the report: which re-check this is, and whether a newer one says no. */
export function recheckNotes(ctx, item) {
  const about = item.rechecks, blocked = about?.blocked_by, notes = [];
  if (blocked) notes.push(el("div", { class: "row-between card" }, el("div", {}, status("bad", "A newer log blocked this model"),
    el("p", {}, `The re-check “${blocked.batch}” came to another answer than this report, so this one can no longer start a rollout.`)),
  el("a", { href: reportHref(blocked.id) }, "Open the newer report")));
  const harm = item.rollout_id ? null : about?.rolled_back;
  if (harm) notes.push(el("div", { class: "row-between card" }, el("div", {}, status("bad", "This model was rolled back on live traffic"),
    el("p", {}, "Live results showed harm that this log did not. It needs an approval on a newer log before it can start a rollout again.")),
  el("a", { href: rolloutHref(harm.id) }, "Open that rollout")));
  if (item.look != null) notes.push(el("p", { class: "sub" }, `Re-check ${item.look + 1} of this model, on the log “${item.batch}”. `,
    el("a", { href: modelHref(item) }, "All re-checks")));
  else if (!about?.active && ctx.can("submitter")) notes.push(el("p", { class: "sub" }, "This verdict describes one log. ",
    el("a", { href: `${modelHref(item)}?recheck` }, "Check the model again on newer logs")));
  return notes;
}

export const strictness = (r) => (r.inputs?.recheck == null ? "" : ` This is re-check ${r.inputs.recheck + 1} of the same model, and each one asks for a little more, so that all together stay within the allowed error.`);
