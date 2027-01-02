import { id } from "./api.js";
import { bandChart, miniScales } from "./charts.js";
import { action, bigState, busy, confirmDialog, crumbs, el, errorBox, facts, outcome, outcomeWord, roleText, section,
  stateTone, stateWord, status, swap, table, toast, when } from "./dom.js";
import { ago, count, counted, dateTime, isNum, percent, plural, reader, unitName, dated, listed } from "./format.js";
import { EFFECT, advice, effect, failedNames, fallbacks, modelHref, plain, results, reportHref, rolloutReason, silent, unconfirmed, unproven, weakSpots } from "./shared.js";

const POLL_MS = 5000;

export async function rolloutView(ctx) {
  const path = `/api/rollouts/${id(ctx.parts[1])}`;
  const body = el("div", { class: "stack rollout page" });
  const problem = el("div");
  const announce = el("p", { class: "sr", role: "status" });
  let seen = "", summary = "", polling = false, sequence = 0, stale = null;

  const render = (r) => {
    const text = JSON.stringify(r) + ago(r.updated_at); // the age moves on even when nothing else does
    if (text === seen) return;
    seen = text;
    const now = `${stateWord(r.state)}. ${rolloutReason(r, "")}`;
    if (summary && now !== summary) {
      announce.textContent = r.state === "rolled_back"
        ? `Rolled back. Your router should now send the new model no traffic. ${plain(r.decision?.reason ?? "")}`
        : `Rollout update: ${now}`;
    }
    summary = now;
    swap(body, view(ctx, r, controls));
  };

  async function refresh() {
    const mine = ++sequence;
    const r = await ctx.api(path);
    // Never redraw under an open confirmation, and never let an older response win.
    if (mine !== sequence || document.querySelector("dialog.confirm[open]")) return { ...r, held: true };
    stale?.remove();
    stale = null;
    render(r);
    return r;
  }

  function startPolling() {
    if (polling) return;
    polling = true;
    ctx.poll(async () => {
      try {
        const r = await refresh();
        polling = r.held || open(r); // an update held back by a dialog still has to be drawn
        return polling;
      } catch (e) {
        if (!e.stale && !stale) {
          stale = errorBox(`Live updates paused: ${e.message} Retrying.`);
          body.before(stale);
        }
        throw e;
      }
    }, POLL_MS);
  }

  const controls = {
    async send(button, what, json, done) {
      await busy(button, problem, async () => {
        try {
          await ctx.api(`${path}/${what}`, { method: "POST", json });
          if (done) toast(done);
        } finally {
          if (ctx.alive()) await refresh(); // a refusal usually means the page was out of date
        }
      });
    },
  };

  const first = await ctx.api(path);
  ctx.main.replaceChildren(announce, problem, body);
  render(first);
  if (open(first)) startPolling();
}

/** Whether anything may still change: live results, or routers that have not confirmed a stop. */
const open = (r) => r.state === "running" || r.watching || (r.routers.length > 0 && r.state !== "completed" && !r.router_checked);

const people = (r) => unitName(r.unit ?? "user_id");

/** Live results are totals per user, so rates read "per 100 users", never percentage points. */
const reads = (r, m, values) => reader({ ...m, scale: r.scales?.[m.name] }, values,
  r.scales?.[m.name] === "rate" ? ` per 100 ${plural(people(r))}` : ` per ${people(r)}`);

/** The change of some metrics in one phrase, such as "converted −1.0 and complained +2.9 per 100 users". */
const figures = (r, names) => listed(names.map((n) => {
  const m = r.metrics.find((x) => x.name === n), at = metricOf(r.decision, n);
  return `${n} ${reads(r, m, [at.estimate, at.low, at.high]).effect(at.estimate)}${at.since ? ` among ${newest(r, at)}` : ""}`;
}));

/** Harm that began late is judged from the newest users alone, so its figures are about them. */
const newest = (r, at) => `the newest ${count(at.since)} ${plural(people(r))}`;

const metricOf = (decision, name) => decision?.metrics?.find((m) => m.name === name);

function stageTrack(r) {
  const stages = [...r.plan.stages, r.watching || r.state === "running" ? 1 - (r.plan.holdback ?? 0) : 1];
  const current = r.state === "completed" || r.decision?.action === "complete" ? stages.length - 1 : Math.min(r.stage, stages.length - 1);
  return el("ol", { class: "stages", "aria-label": "Rollout steps" }, stages.map((share, i) => {
    let phase = i < current ? "done" : i === current ? "current" : "next";
    let word = { done: "Passed", current: "Now", next: "Next" }[phase];
    if (phase === "next" && i > current + 1) word = "Later";
    if (r.state === "completed") { phase = "done"; word = "Passed"; }
    if (i === current && (r.state === "rolled_back" || r.state === "aborted")) {
      phase = "stopped";
      word = "Stopped here";
    }
    if (phase === "next" && r.state !== "running") word = "Not reached";
    return el("li", { "data-phase": phase, "aria-current": phase === "current" ? "step" : false },
      percent(share), el("span", {}, word));
  }));
}

/** Whether the traffic really stopped, or null when only a person can tell. */
function followed(r) {
  const left = r.router_checked ? null : unconfirmed(r);
  if (left) return el("p", {}, status(...left));
  if (!r.router_checked) return null;
  const sent = r.routers.reduce((n, x) => n + x.control, 0);
  return el("p", {}, r.router_checked.automatic ? `${sent ? `Since the stop, 0 of ${counted(sent, "request")} went to the new model. ` : ""}Hindsight sees only routers that ` +
    "report to it. This rollout cannot restart." : "This rollout cannot restart.");
}

/** What the page says first, in words that also make sense at 2 a.m. */
function story(r, canConfirm) {
  const at = r.plan.stages[r.stage], one = people(r);
  if (r.state === "rolled_back") {
    const failed = failedNames(r);
    const why = failed.length ? `Clearly worse than allowed: ${figures(r, failed)}.` : plain(r.decision?.reason ?? "");
    return [`Stopped ${ago(r.updated_at)}, at ${percent(at)} of traffic. ${why}`,
      followed(r) ?? (canConfirm
        ? el("p", {}, el("strong", {}, "Check now: "), "Hindsight has told your router to send 0% to the new model. No router reports back, " +
          "so confirm it in your own traffic dashboard. This rollout cannot restart.")
        : el("p", {}, "No router has confirmed the stop. A submitter or admin can verify that traffic has stopped. This rollout cannot restart."))];
  }
  if (r.state === "aborted") {
    const by = r.aborted;
    return [by ? `Stopped by ${by.by} ${ago(r.updated_at)}: ${by.reason}` : `Stopped by a person ${ago(r.updated_at)}.`,
      followed(r) ?? el("p", {}, "Your router should send everyone to the current model. This rollout cannot restart.")];
  }
  if (r.watching) {
    const held = percent(r.plan.holdback), word = r.health?.word;
    if (!word) return [`The gain is proven. ${held} of ${plural(one)} keep the old model, so that Hindsight can tell when the new one ages.`, el("p", {}, "No results since the rollout yet.")];
    return [r.health.reason, word === "aged" ? el("p", {}, el("strong", {}, "Next: "), "evaluate a newer model on decisions that it did not learn from. If the old model is safer until then, stop this one.") : null];
  }
  if (r.state === "completed") {
    return [plain(r.decision?.reason ?? "Every requirement held on live traffic."),
      el("p", {}, "Your router can send everyone to the new model.")];
  }
  if (r.decision?.paused) {
    return [r.decision.reason, el("p", {}, "Verify that your router sends no candidate traffic. Abort this rollout before starting a new evaluation.")];
  }
  if (r.decision?.reason?.includes("per-decision evidence")) return [r.decision.reason];
  if (r.fallbacks.too_high && !r.decision?.split_mismatch) {
    return [`${fallbacks(r)[1]} Live results cannot show how good the new model is, so the rollout does not go on.`,
      el("p", {}, el("strong", {}, "Next: "), `check that the new model runs and that your router can reach it. The rollout can go on once at most ${percent(r.fallbacks.limit)} ` +
        "of its requests in this step, and of the latest ones, fall back. After a long outage it can be faster to start again with a new evaluation.")];
  }
  if (!r.decision) return [`Waiting for the first live results. Your router should send ${percent(at)} of ${plural(one)} to the new model.`];
  if (r.decision.split_mismatch) {
    return ["The traffic split is wrong: users are being lost or sent to the wrong model. The comparison cannot be trusted.", el("p", {}, "Stop this rollout, fix the router or the logging, and start again.")];
  }
  if (r.decision.waiting) return [plain(r.decision.reason)];
  if (silent(r)) {
    return [`The last results came ${ago(r.updated_at)}. Check the job that reports live results before you go any further. ` +
      "Harm that nobody reports cannot be seen here."];
  }
  const fewest = Math.min(r.units.candidate, r.units.control), need = r.plan.min_units_per_stage;
  const weak = weakSpots(r).map((m) => m.name);
  if (r.decision.action === "advance" && weak.length) {
    return [`Nothing is proven harmful, but this does not look good: ${figures(r, weak)}.`,
      el("p", {}, el("strong", {}, "Better: "), `stay at ${percent(at)} until more ${plural(one)} have been seen.`)];
  }
  if (r.decision.action === "advance") {
    const open = unproven(r);
    return [`Enough ${plural(one)} so far, and no metric is confidently worse than its limit.${open.length ? ` Not proven yet: ${open.join(", ")}.` : ""}`];
  }
  if (fewest < need) {
    const small = r.units.candidate <= r.units.control ? "new model" : "current model";
    return [`${count(fewest)} of ${count(need)} ${plural(one)} so far in the ${small} group. Nothing looks harmful.`];
  }
  const [, ...unmet] = (r.decision.reason ?? "").split(" Not met yet: ");
  return ["Nothing looks harmful, but the gain is not proven yet. Keep collecting results.",
    ...unmet.map((why) => el("p", {}, el("strong", {}, "Why it takes longer: "), why))];
}

function view(ctx, r, controls) {
  const [reason, ...more] = story(r, ctx.can("submitter"));
  const now = advice(r);
  return [
    el("div", { class: "page-head" }, el("div", {}, crumbs("#/rollouts", "Rollouts"), el("h1", { "data-key": "title", tabindex: -1 }, r.name),
      el("p", { class: "sub" }, "Last update ", when(r.updated_at), " · ", el("a", { href: modelHref(r), "data-key": "model" }, "All about this model"))),
    el("a", { class: "button", href: reportHref(r.evaluation_id), "data-key": "report" }, "Evaluation report")),
    el("div", { class: `slip ${now?.[0] ?? stateTone(r.state)}${r.state === "rolled_back" ? " rolled-back" : ""}` },
      el("div", {}, el("h2", { class: "verdict" }, now ? status(...now) : bigState(r.state)),
        el("p", { class: "reason" }, reason), more, buttons(ctx, r, controls)),
      el("div", { class: "proof" }, el("p", { class: "muted" }, "Traffic your router should send to the new model"),
        el("p", { class: "value" }, percent(r.traffic_share)), stageTrack(r))),
    since(r),
    metrics(r),
    routers(r),
    history(r),
    el("details", { class: "card", "data-key": "plan" }, el("summary", {}, "Rollout settings"), settings(r)),
    simulation(ctx, r, controls),
  ].filter(Boolean);
}

const DOING = { following: ["good", "Following"], changing: ["info", "Changing"], stopped: ["good", "Stopped"], waiting: ["warn", "Not confirmed yet"],
  silent: ["bad", "Silent"], ignoring: ["bad", "Ignores the stop"] };

function routers(r) {
  const known = r.fallbacks.answered != null, line = r.state === "running" || known ? el("p", {}, status(...fallbacks(r))) : null;
  if (!r.routers.length) return line && section("Routers", null, line);
  const all = r.routers.reduce((n, x) => n + x.candidate + x.control, 0), nameless = r.routers.reduce((n, x) => n + x.without_id, 0);
  return section("Routers", "What each router says it did since its last change of share. These are requests, not people.",
    nameless ? el("p", {}, status(nameless === all ? "bad" : "warn", `${count(nameless)} of ${counted(all, "request")} had no usable user id. They get the current model and do not count.`)) : null,
    line,
    table("Routers", [{ label: "Router", row: true }, { label: "Status" }, { label: "Share", num: true }, { label: "To the new model", num: true },
      { label: "Of these, not reached", num: true },
      { label: "To the current model", num: true }, { label: "Last report" }], r.routers.map((x) => [x.name, status(...DOING[x.status]), percent(x.share),
      count(x.candidate), x.fallbacks != null ? count(x.fallbacks) + (x.pending ? ` (${count(x.pending)} not known yet)` : "") : x.candidate ? "Not measured" : "–", count(x.control), when(x.at)]), { stack: true }));
}

function settings(r) {
  const times = r.plan.decisions_per_unit ?? 1, limit = limitTimes(r), one = people(r);
  return el("div", { class: "stack" },
    facts([[`Fewest ${plural(one)} per group and step`, count(r.plan.min_units_per_stage)],
      ["Risk of stopping a good model", percent(r.plan.alpha)],
      ["Requests that may fail to reach the new model", `At most ${percent(r.fallbacks.limit)}`],
      ["Kept on the old model afterwards", r.plan.holdback ? percent(r.plan.holdback) : "Nobody"], ["Project", r.project]]),
    times !== 1 ? el("p", { class: "sub" }, `The policy sets limits per decision. One ${one} makes ${times} decisions during this ` +
      `rollout. The limits here are ${limit === 1 ? "" : `${limit} times `}those in the evaluation report.` +
      (limit < times ? " Approvals cover no more than the log showed." : "")) : null);
}

/** How many times the limit of one decision a user may lose. With approvals, not more than the log shows. */
function limitTimes(r) {
  const m = r.metrics.find((x) => x.min_improvement < 0 && x.min_improvement_per_decision) ?? r.metrics.find((x) => x.min_improvement_per_decision);
  return m ? Number((m.min_improvement / m.min_improvement_per_decision).toPrecision(3)) : r.plan.decisions_per_unit ?? 1;
}

/** `key` names the button across redraws, so it keeps the focus. */
function control(key, label, cls, run) {
  const node = el("button", { type: "button", class: `button ${cls}`, "data-key": key }, label);
  node.addEventListener("click", () => {
    if (node.getAttribute("aria-disabled") !== "true") run(node);
  });
  return node;
}

/** The page may already warn against going further. The last question before doing it must not hide that. */
function caution(r) {
  const weak = weakSpots(r).map((m) => m.name);
  return [
    silent(r) ? status("warn", `The last results came ${ago(r.updated_at)}. Harm since then would not show here.`) : null,
    weak.length ? status("warn", `This does not look good yet: ${figures(r, weak)}.`) : null,
  ].filter(Boolean).map((s) => el("div", {}, s));
}

function buttons(ctx, r, controls) {
  if (r.state === "rolled_back" || r.state === "aborted") {
    if (r.router_checked?.automatic) return status("good", `Confirmed by ${counted(r.routers.length, "router")}, ${ago(r.router_checked.at)}`);
    if (r.router_checked) return status("good", `Router confirmed by ${r.router_checked.by}, ${ago(r.router_checked.at)}`);
    return ctx.can("submitter") ? el("div", {}, control("checked", "I checked: it gets no traffic", "primary",
      (node) => controls.send(node, "router-checked", undefined, "Recorded in the audit log."))) : null;
  }
  if (r.watching && ctx.can("submitter")) return watchButtons(r, controls);
  if (r.state !== "running") return null;
  if (!ctx.can("submitter")) return el("p", { class: "muted" }, "Your role can watch this rollout but not operate it.");
  const from = percent(r.plan.stages[r.stage]), next = percent(r.plan.stages[r.stage + 1] ?? 1);
  const last = r.stage + 1 >= r.plan.stages.length, ready = r.decision?.action === "advance";
  const advance = control("advance", `Go to ${next}`, silent(r) || weakSpots(r).length ? "" : "primary", async (node) => {
    const answer = await confirmDialog({ title: `Raise the new model from ${from} to ${next}?`, confirm: `Go to ${next}`, body: [
      ...caution(r),
      `A router that reads Hindsight changes by itself. Otherwise change it yourself to ${next}.`,
      `Results still missing from the ${from} step will no longer be accepted. You can stop later, but not go back to ${from}.`] });
    if (answer != null) await controls.send(node, "advance", undefined, `Now at ${next}.`);
  });
  const abort = control("abort", "Stop rollout", "", async (node) => {
    const reason = await confirmDialog({ title: "Stop this rollout?", confirm: "Stop rollout", danger: true, input: "Reason",
      suggest: ["Alert from monitoring", "Problem in the new model", "Wrong setup"],
      body: "Your router should then send everyone to the current model. This rollout cannot restart; you would need a new evaluation." });
    if (reason) await controls.send(node, "abort", { reason }, "Rollout stopped.");
  });
  return el("div", { class: "stack tight" }, el("div", { class: "actions" }, ready && !last ? advance : null, abort),
    last ? el("p", { class: "sub" }, "Last step: it completes by itself once the gain is proven.") : null);
}

function watchButtons(r, controls) {
  const held = percent(r.plan.holdback), one = people(r), aged = r.health?.word === "aged";
  const end = control("end-watch", "Give it to everyone", "", async (node) => {
    const answer = await confirmDialog({ title: `Give the new model to the last ${held} too?`, confirm: "Give it to everyone", body: [
      ...(aged ? [el("div", {}, status("warn", "The newest results say that this model has aged."))] : []),
      "Hindsight can then no longer tell whether the model ages, because nobody is left to compare with. This cannot be undone."] });
    if (answer != null) await controls.send(node, "end-watch", undefined, "Everyone gets the new model.");
  });
  const stop = control("abort", "Stop the new model", aged ? "primary" : "", async (node) => {
    const reason = await confirmDialog({ title: "Stop the new model?", confirm: "Stop the new model", danger: true, input: "Reason",
      suggest: ["It has aged", "Alert from monitoring", "Problem in the new model"],
      body: `Your router should then send everyone to the old model. Make sure it can serve all ${plural(one)}: now it serves ${held}. This cannot be undone.` });
    if (reason) await controls.send(node, "abort", { reason }, "The new model is stopped.");
  });
  return el("div", { class: "actions" }, stop, end);
}

const WORDS = { good: ["good", "Still better"], aged: ["bad", "Aged"], mismatch: ["bad", "Check monitoring"], unclear: ["neutral", "Not clear"] };

/** After the rollout: every period on its own, newest first, so that a late decline is not averaged away. */
function since(r) {
  const seen = r.health?.periods ?? [];
  if (!seen.length) return null;
  const one = people(r), rows = seen.map((p, i) => [`Period ${i + 1}${p.full ? "" : ", open"}`, status(...WORDS[p.word]),
    ...r.metrics.map((m) => {
      const at = metricOf(p, m.name), read = reads(r, m, [at.estimate, at.low, at.high]);
      const rate = p.per_decision?.find((v) => v.name === m.name);
      const unitValue = isNum(at.estimate) ? el("div", {}, read.effect(at.estimate), el("div", { class: "sub" }, read.range(at.low, at.high))) : "Unavailable";
      if (!rate) return unitValue;
      const detail = isNum(rate.estimate) ? read.effect(rate.estimate) + " " + read.range(rate.low, rate.high) : "Inconclusive";
      return el("div", {}, unitValue, el("div", { class: "sub" }, "Per decision ", detail));
    }), `${count(r.periods[i].candidate)} / ${count(r.periods[i].control)}`]).reverse();
  const show = (some, caption) => table(caption, [{ label: "Period", row: true }, { label: "Result" }, ...r.metrics.map((m) => ({ label: m.name, num: true })),
    { label: `New / old, ${plural(one)}`, num: true }], some, { stack: true });
  return section("Since the rollout", `Each period is judged on its own ${plural(one)} against those who kept the old model. ` +
    `The next one begins once ${count(r.period_units)} ${plural(one)} have been seen in the smaller group.`,
  show(rows.slice(0, 6), "Periods since the rollout"), rows.length > 6 ? el("details", { "data-key": "periods" },
    el("summary", {}, `Show ${rows.length - 6} earlier`), show(rows.slice(6), "Earlier periods")) : null);
}

function simulation(ctx, r, controls) {
  if (r.decision?.paused || !r.simulatable || !(r.state === "running" || r.watching) || !ctx.can("submitter")) return null;
  const simulate = (effect, label) =>
    control(`simulate-${effect}`, label, "small", (node) => controls.send(node, "simulate", { effect }));
  return section("Simulated traffic", "This rollout comes from a demo, so you can invent its live results.",
    el("div", { class: "actions" }, simulate("good", "Add good traffic"), simulate("harmful", "Add harmful traffic")));
}

/** During a rollout an unproven gain is normal, so it must not look like a warning. */
function liveOutcome(r, m, latest) {
  if (latest.outcome !== "uncertain" || r.state !== "running") return outcome(latest.outcome, m.min_improvement);
  if (weakSpots(r).includes(m)) return status("warn", "Looks weak, not clear yet");
  return status("neutral", isNum(latest.low) && latest.low > m.min_improvement ? "Within limit" : "Not clear yet");
}

function metrics(r) {
  const entries = r.history ?? [], times = r.plan.decisions_per_unit ?? 1, limit = limitTimes(r);
  return section(r.watching || r.periods?.length ? "Results during the rollout" : "Live results", `Change per ${people(r)} compared with the current model. You can look as often as you like without ` +
    "raising the chance of a false alarm." + (limit > 1 && r.metrics.some((m) => m.min_improvement) ? ` One ${people(r)} makes ${times} ` +
      `decisions here, so limits are ${limit} times those in the report.` : ""),
  results("Live results", [{ label: "Metric", row: true }, ...EFFECT], r.metrics.map((m) => {
    const latest = metricOf(r.decision, m.name), name = el("div", {}, m.name, el("div", { class: "sub" }, roleText(m)),
      latest?.since ? el("div", { class: "sub" }, `Only ${newest(r, latest)}`) : null);
    if (!latest) return [name, "–", el("span", { class: "muted" }, "No results yet"), el("span", { class: "asked" }, reads(r, m, []).asks()), "–"];
    const p = { name: m.name, ...latest, min_improvement: m.min_improvement };
    return [name, ...effect(reads(r, m, [latest.estimate, latest.low, latest.high]), p, miniScales([{ primary: p }])({ primary: p })), liveOutcome(r, m, latest)];
  })),
  entries.length < 2 ? null : el("details", { "data-key": "trend", open: innerWidth >= 760 }, el("summary", {}, "Over time"), el("div", { class: "columns" }, r.metrics.map((m, i) => {
    const latest = metricOf(r.decision, m.name);
    const points = entries.map((h, n) => ({ h, n, value: metricOf(h.decision, m.name) })).filter((p) => p.value);
    if (points.length < 2 || !latest) return null;
    const read = reads(r, m, [latest.estimate, latest.low, latest.high]);
    return el("div", { class: "stack tight" }, el("h3", {}, m.name), bandChart({
      label: `${m.name}, ${outcomeWord(latest.outcome, m.min_improvement)}, over time`, key: `live-${i}`, read,
      limit: m.min_improvement, centre: true,
      points: points.map((q) => ({ x: q.n + 1, estimate: q.value.estimate, low: q.value.low, high: q.value.high,
        tip: `${dateTime(q.h.at)}, ${percent(q.h.share)} of traffic: ${read.effect(q.value.estimate)}, likely ${read.range(q.value.low, q.value.high)}${q.value.since ? `, only ${newest(r, q.value)}` : ""}` })),
      xTick: () => [[points[0].n + 1, clock(points[0].h.at)], ...(points.length > 1 ? [[points.at(-1).n + 1, clock(points.at(-1).h.at)]] : [])],
      columns: [{ label: "Time", row: true }, { label: "Traffic", num: true }, { label: "Change", num: true }, { label: "Likely range", num: true }],
      tableRows: points.map((q) => [dateTime(q.h.at), percent(q.h.share), read.effect(q.value.estimate), read.range(q.value.low, q.value.high)]),
    }));
  }))));
}

const clock = (iso) => dated(new Date(iso), { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

function history(r) {
  // The same finding twice in a row says nothing new, so only its latest entry is listed.
  const entries = (r.history ?? []).filter((h, i, all) => !all[i + 1] || all[i + 1].share !== h.share ||
    all[i + 1].decision?.reason !== h.decision?.reason).reverse();
  if (!entries.length) return null;
  const row = (h) => el("li", {}, el("div", {}, el("p", {}, rolloutReason({ state: h.decision?.action === "rollback" ? "rolled_back" : "running", decision: h.decision }, "–")),
    el("p", { class: "sub" }, `${dateTime(h.at)} · ${percent(h.share)} of traffic`)), h.decision ? action(h.decision.action) : null);
  return section("History", null, el("ul", { class: "rows" }, entries.slice(0, 3).map(row)),
    entries.length > 3 ? el("details", { "data-key": "history" }, el("summary", {}, `Show ${entries.length - 3} earlier`),
      el("ul", { class: "rows" }, entries.slice(3).map(row))) : null);
}
