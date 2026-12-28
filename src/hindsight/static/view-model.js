// Everything about one model: where it stands, its results over time, and what happened to it.

import { id } from "./api.js";
import { bandChart } from "./charts.js";
import { bigState, bigVerdict, crumbs, el, facts, pageHead, section, stateTone, status, swap, table, verdictTone, verdictWord } from "./dom.js";
import { ago, counted, dated, dateTime, isNum, listed, percent, reader } from "./format.js";
import { evaluationList, plain, reportHref, rolloutHref, rolloutList, rolloutReason, unconfirmed } from "./shared.js";
import { VERDICTS, WORDS } from "./view-audit.js";
import { judging, recheckSection } from "./rechecks.js";
import { changeTable } from "./view-policy.js";

const SHOWN = 8;
const SAID = { approve: "approved", block: "blocked", insufficient_evidence: "not enough evidence" };

export async function modelView(ctx) {
  const [, project, name] = ctx.parts;
  const load = () => ctx.api(`/api/models/${id(project)}?name=${id(name)}`);
  let m = await load(), looks = 0;
  const refresh = async (now) => {
    const next = await load();
    const typing = !now && (ctx.main.querySelector("form[data-dirty]") || document.querySelector("dialog[open]"));
    if (typing || JSON.stringify(next) === JSON.stringify(m)) return;
    m = next;
    swap(ctx.main, ...page(ctx, m, refresh));
  };
  ctx.main.replaceChildren(...page(ctx, m, refresh));
  if (ctx.params.has("recheck")) {
    const form = ctx.main.querySelector('[data-key="start-recheck"]');
    if (form) form.open = true;
    setTimeout(() => form?.scrollIntoView({ block: "center" })); // a new page first goes to its top
  }
  ctx.poll(async () => { // often while a log is being judged, otherwise now and then
    const active = m.rechecks.find((c) => !c.stopped_at);
    if (active && (judging(active) || ++looks % 10 === 0)) await refresh();
    return true;
  }, 1500);
}

function page(ctx, m, refresh) {
  const passed = m.evaluations.filter((e) => e.verdict === "approve").length;
  return [
    crumbs("#/evaluations", "Evaluations"),
    pageHead(m.name, `${counted(m.total, "evaluation")} and ${counted(m.rollouts.length, "rollout")} since ${dateTime(m.since)}, in project ${m.project}.`),
    now(m, passed),
    trend(m),
    m.rollouts.length ? section("Rollouts", null, rolloutList(m.rollouts)) : null,
    recheckSection(ctx, m, refresh),
    section("Evaluations", m.total > m.evaluations.length ? `The newest ${m.evaluations.length} of ${m.total}.` : null, evaluationList(m.evaluations)),
    rules(m),
    timeline(m),
  ].filter(Boolean);
}

/** The one fact that matters most: a rollout if there is one, otherwise the newest verdict. */
function now(m, passed) {
  const [newest] = m.evaluations, [rollout] = m.rollouts;
  const judged = m.evaluations.filter((e) => e.verdict).length;
  const later = rollout && newest.id !== rollout.evaluation_id && newest.verdict;
  const open = rollout && !rollout.router_checked ? unconfirmed(rollout) : null;
  const said = rollout ? rolloutReason(rollout, "Waiting for the first live results.")
    : newest.status === "running" ? "The newest evaluation is still running."
      : newest.verdict ? `Judged ${ago(newest.created_at)}. It has never been in a rollout.` : "The newest evaluation failed.";
  const count = (state) => m.rollouts.slice(1).filter((r) => r.state === state).length;
  const others = [["running", "still running"], ["completed", "completed"]].filter(([s]) => count(s))
    .map(([s, words]) => `${counted(count(s), "earlier rollout")} ${words}`);
  return el("div", { class: `slip ${rollout ? stateTone(rollout.state) : verdictTone(newest.verdict)}` },
    el("div", {}, el("h2", { class: "verdict" }, rollout ? bigState(rollout.state) : bigVerdict(newest.verdict)),
      el("p", { class: "reason" }, said),
      open ? el("p", {}, status(...open)) : null,
      m.blocked_by ? el("p", {}, status("bad", `Cannot start a rollout: the re-check “${m.blocked_by.batch}” blocked it on a newer log`)) : null,
      later ? el("p", {}, `A newer evaluation, ${ago(newest.created_at)}: ${SAID[newest.verdict]}.`) : null,
      el("div", { class: "actions" }, el("a", { class: "button", href: rollout ? rolloutHref(rollout.id) : reportHref(newest.id) },
        rollout ? "Open the rollout" : "Open the report"))),
    el("div", { class: "proof" }, el("p", { class: "muted" }, rollout ? "Traffic the newest rollout should get" : "Traffic from rollouts"),
      el("p", { class: "value" }, percent(rollout?.traffic_share ?? 0)),
      others.length ? el("p", {}, `Also: ${listed(others)}.`) : null,
      facts([["Approved", `${passed} of ${counted(judged, "verdict")}`],
        ["Stopped on live traffic", counted(m.rollouts.filter((r) => r.state === "rolled_back").length, "time")]])));
}

/** The main metric from one evaluation to the next. Only results in the same unit can share a line. */
function trend(m) {
  const latest = m.evaluations.find((e) => e.primary)?.primary;
  const points = m.evaluations.filter((e) => e.primary && e.primary.name === latest.name && e.primary.scale === latest.scale &&
    e.primary.direction === latest.direction && isNum(e.primary.low) && isNum(e.primary.high)).reverse();
  if (points.length < 2) return null;
  const read = reader(latest, points.flatMap((e) => [e.primary.estimate, e.primary.low, e.primary.high]));
  const day = (iso) => dated(new Date(iso), { day: "numeric", month: "short" });
  const limits = new Set(points.map((e) => e.primary.min_improvement));
  return section(`Change in ${latest.name}, evaluation by evaluation`, "Each point is one evaluation, oldest first. The band is the likely range." +
    (limits.size > 1 ? " The limit changed on the way. The line shows the newest one." : ""),
  bandChart({
    label: `Change in ${latest.name} from one evaluation to the next`, key: "model-trend", read, limit: latest.min_improvement, centre: true,
    points: points.map((e, i) => ({ x: i, estimate: e.primary.estimate, low: e.primary.low, high: e.primary.high,
      tip: `${dateTime(e.created_at)}, ${verdictWord(e.verdict).toLowerCase()}: ${read.effect(e.primary.estimate)}, likely ${read.range(e.primary.low, e.primary.high)}` })),
    xTick: () => [[0, day(points[0].created_at)], [points.length - 1, day(points.at(-1).created_at)]],
    columns: [{ label: "Evaluated", row: true }, { label: "Verdict" }, { label: "Change", num: true }, { label: "Likely range", num: true }],
    tableRows: points.map((e) => [dateTime(e.created_at), verdictWord(e.verdict), read.effect(e.primary.estimate), read.range(e.primary.low, e.primary.high)]),
  }));
}

function rules(m) {
  if (!m.rules.length) return null;
  const easier = m.rules.filter((r) => r.changes.some((c) => c.effect === "looser")).length;
  return section("Rules that changed", "Between one evaluation of this model and the next.",
    easier ? el("p", {}, status("warn", `Approval was made easier ${easier === 1 ? "once" : `${easier} times`}`)) : null,
    el("ul", { class: "versions" }, m.rules.map((r, i) => el("li", {}, el("details", { open: i === 0 },
      el("summary", {}, `${dateTime(r.at)}${r.by ? `, by ${r.by}` : ""}`),
      r.changes.length ? changeTable(r.changes) : el("p", { class: "muted" }, "The rules of an older version cannot be compared."),
      el("p", {}, el("a", { href: reportHref(r.id) }, "First evaluation with these rules")))))));
}

const TONES = { "rollout.rolled_back": "bad", "rollout.split_mismatch": "bad", "rollout.unreachable": "bad", "rollout.router_problem": "bad", "rollout.aged": "bad", "rollout.watch_mismatch": "bad", "recheck.late": "warn", "recheck.refused": "warn", "evaluation.failed": "bad",
  "rollout.completed": "good", "release.approved": "good", "rollout.router_followed": "good", "rollout.router_checked": "good" };

function timeline(m) {
  if (!m.timeline.length) return null;
  const row = (e) => {
    const tone = e.action === "evaluation.finished" ? verdictTone(e.detail.verdict) : TONES[e.action] ?? "neutral";
    const words = `${WORDS[e.action] ?? e.action}${VERDICTS[e.detail.verdict] ?? ""}${isNum(e.detail.share) ? `: ${percent(e.detail.share)} of traffic` : ""}`;
    const about = m.rechecks.find((c) => c.id === e.subject);
    const href = about ? reportHref(about.evaluation_id) : e.action.startsWith("rollout.") ? rolloutHref(e.subject) : reportHref(e.subject);
    return [dateTime(e.at), el("div", {}, status(tone, words), e.detail.reason ? el("div", { class: "sub" }, plain(e.detail.reason)) : null), e.actor, el("a", { href, "aria-label": `Open: ${words}` }, "Open")];
  };
  const show = (events, caption) => table(caption, [{ label: "When", row: true }, { label: "What" }, { label: "By" }, { label: "" }],
    events.map(row), { stack: true });
  return section("What happened", "Newest first, from the audit log.", show(m.timeline.slice(0, SHOWN), "What happened"),
    m.timeline.length > SHOWN ? el("details", {}, el("summary", {}, `Show ${m.timeline.length - SHOWN} earlier`),
      show(m.timeline.slice(SHOWN), "What happened earlier")) : null);
}
