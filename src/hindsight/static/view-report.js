import { download, id, saveBlob } from "./api.js";
import { checkTitle, nextSteps, UNSEEN, warnings } from "./advice.js";
import { miniInterval, miniScales, weightChart } from "./charts.js";
import { bigVerdict, busy, confirmDialog, crumbs, el, errorBox, facts, field, loading, outcome, pageHead, roleText, section,
  status, table, tabs, toast, verdictTone, verdictWord, when } from "./dom.js";
import { count, dateTime, fixed, isNum, parseStages, percent, plural, reader, unitName } from "./format.js";
import { driftSection, hurtGroups, opinionsSection, segmentSection, sensitivitySection, smallGroups, unprovenGroups } from "./report-parts.js";
import { approvalCount, boundsText, EFFECT, effect, modelHref, policyHref, results, rolloutHref } from "./shared.js";
import { recheckNotes, strictness } from "./rechecks.js";
import { saveForm } from "./view-policy.js";

export async function reportView(ctx) {
  const path = `/api/evaluations/${id(ctx.parts[1])}`;
  const item = await ctx.api(path);
  if (item.status !== "running") return draw(ctx, item);
  const problem = el("div"), say = el("p", { class: "sr", role: "status" });
  ctx.main.replaceChildren(pageHead(item.name),
    el("div", { class: "card stack" }, loading("Replaying past decisions…"),
      el("p", { class: "muted" }, "The answer appears here as soon as it is ready. You can leave and come back.")), problem, say);
  ctx.poll(async () => {
    let next;
    try {
      next = await ctx.api(path);
      problem.replaceChildren();
    } catch (e) {
      if (!e.stale && !problem.firstChild) problem.replaceChildren(errorBox(`${e.message} Retrying.`));
      throw e;
    }
    if (next.status === "running") return true;
    draw(ctx, next);
    document.title = `${next.name} · Hindsight`;
    ctx.main.prepend(say);
    setTimeout(() => { // screen readers only notice a change after the element is in place
      say.textContent = next.report ? `Finished: ${verdictWord(next.report.verdict)} for ${next.name}` : `Finished: ${next.name}`;
    }, 100);
    if (document.activeElement === document.body) ctx.main.focus({ preventScroll: true });
    return false;
  }, 500);
}

function draw(ctx, item) {
  if (item.status !== "done" || !item.report) {
    ctx.main.replaceChildren(crumbs("#/evaluations", "Evaluations"), pageHead(item.name, `Run ${dateTime(item.created_at)}`),
      errorBox(item.error ?? "The evaluation failed without a message."),
      el("div", {}, ctx.can("submitter")
        ? el("a", { class: "button", href: "#/new" }, item.origin === "api" ? "Go back to your files and settings" : "New evaluation")
        : el("a", { href: "#/evaluations" }, "Back to evaluations")));
    return;
  }
  const r = item.report, hurt = hurtGroups(r);
  const failed = r.checks.filter((c) => !c.passed);
  const read = (m, values) => reader({ ...m, scale: item.scales?.[m.name] }, values);
  const summary = el("div", { class: "stack page" });
  const parts = [
    ["summary", "Results", summary],
    ...(r.kind ? [] : [
      ["groups", "Groups", segmentSection(item), new Set(hurt.map(({ g }) => `${g.column}: ${g.value}`)).size],
      ["trust", "Reliability", el("div", { class: "stack page" }, driftSection(item), opinionsSection(item),
        sensitivitySection(item)), outdated(r) || r.opinions?.agree === false ? 1 : 0]]),
    ["evidence", "Evidence", evidence(r), failed.length],
    ["record", "Record", record(ctx, item)],
  ];
  const bar = tabs(ctx, "Report sections", parts, failed.length ? "evidence" : "summary");
  summary.append(...[current(r, bar), measures(r, read, failed.length), r.kind ? section("Not checked for this kind of decision",
    "Groups, changes over time, wrong probabilities and rarely logged amounts are analysed only for single actions. Their " +
    "absence here does not mean they are fine.") : worst(r, read, hurt, () => bar.open("groups")), trust(r, bar)].filter(Boolean));
  ctx.main.replaceChildren(head(item), slip(ctx, item, hurt, read), ...recheckNotes(ctx, item), ...next(item), bar, ...parts.map(([, , node]) => node));
}

function head(item) {
  const short = item.id.slice(0, 8), problem = el("div");
  const save = (label, kind) => {
    const button = el("button", { type: "button", class: "button small" }, label);
    button.addEventListener("click", () => busy(button, problem, () => (kind === "json"
      ? saveBlob(new Blob([JSON.stringify({ ...item, release: undefined, saved_policy: undefined, rechecks: undefined }, null, 2)], { type: "application/json" }), `hindsight-${short}.json`)
      : download(`/api/evaluations/${id(item.id)}/report.${kind}`, `hindsight-${short}.${kind}`))));
    return button;
  };
  return el("div", { class: "page-head" },
    el("div", {}, crumbs("#/evaluations", "Evaluations"), el("h1", {}, item.name),
      el("p", { class: "sub" }, `${dateTime(item.created_at)} · ${item.project ?? "default"} · `, el("span", { class: "mono" }, short), " · ",
        el("a", { href: modelHref(item) }, "All about this model"))),
    el("details", {}, el("summary", {}, "Download report"),
      el("div", { class: "actions", role: "group", "aria-label": "Download as" },
        save("HTML", "html"), save("Markdown", "md"), save("JSON", "json"))),
    problem);
}

/** The number that decided the verdict, not simply the first one. */
function deciding(r, hurt) {
  const primary = r.metrics.find((m) => m.role === "primary") ?? r.metrics[0];
  if (r.checks.some((c) => !c.passed)) return { m: primary };
  if (r.verdict === "block") {
    const missed = r.metrics.find((m) => m.outcome === "fail");
    return missed ? { m: missed } : { m: r.metrics.find((x) => x.name === hurt[0]?.m.name) ?? primary, group: hurt[0] };
  }
  if (r.verdict === "insufficient_evidence") return { m: r.metrics.find((m) => m.outcome === "uncertain") ?? primary };
  return { m: primary };
}

function slip(ctx, item, hurt, read) {
  const r = item.report, failed = r.checks.some((c) => !c.passed);
  const { m, group } = deciding(r, hurt);
  const p = group ? { ...group.m, min_improvement: group.m.limit } : { ...m.dr, min_improvement: m.min_improvement };
  const n = read({ ...m, min_improvement: p.min_improvement }, [p.estimate, p.low, p.high]);
  const drifted = r.verdict === "insufficient_evidence" && !failed && m.outcome === "pass" &&
    Boolean(gone(r).length || ["major", "not_judged"].includes(r.drift?.recent?.level));
  return el("div", { class: `slip ${verdictTone(r.verdict)}` },
    el("div", {}, el("h2", { class: "verdict" }, bigVerdict(r.verdict)),
      el("p", { class: "reason" }, plainReason(item, hurt, read)),
      r.verdict === "approve" ? el("p", {}, UNSEEN) : null,
      warnings(item).map((text) => el("div", {}, status("warn", "Few amounts were logged"), el("p", { class: "sub" }, text))),
      r.assumption ? el("p", {}, el("strong", {}, "This rests on an assumption the log cannot test: "), r.assumption) : null,
      launch(ctx, item)),
    el("div", { class: "proof" },
      el("p", { class: "muted" }, group ? `Change in ${m.name} for ${group.g.column}: ${group.g.value}` : `Change in ${m.name}`),
      el("p", { class: "value" }, n.effect(p.estimate)),
      !group && isNum(m.logged_mean) && isNum(m.candidate_mean)
        ? el("p", {}, `${n.level(m.logged_mean)} today, ${n.level(m.candidate_mean)} with the new model`) : null,
      miniInterval(p, miniScales([{ primary: { ...p, name: m.name } }])({ primary: { name: m.name } }), failed || drifted, 320, 30),
      el("p", { class: "sub" }, `Likely ${n.range(p.low, p.high)}. It ${n.need()}.`),
      group ? el("p", { class: "sub" }, `Across everyone: ${read(m, [m.dr.estimate, m.dr.low, m.dr.high]).effect(m.dr.estimate)}.`) : null,
      failed ? status("warn", "Do not rely on this number") : null,
      drifted ? status("warn", r.drift?.recent?.level === "not_judged" && !gone(r).length
        ? "Recent traffic could not be checked" : "True for the whole log, but not for now") : null));
}

/** The verdict in everyday words. The engine's exact sentence stays in the record. */
export function plainReason(item, hurt, read) {
  const r = item.report, failed = r.checks.filter((c) => !c.passed);
  if (r.policy?.segments?.stratified) return r.summary;
  if (failed.length) {
    const why = [...new Set(failed.map(checkTitle))].map((t) => t[0].toLowerCase() + t.slice(1));
    return `This log cannot answer the question: ${why.join("; ")}.`;
  }
  if (r.verdict === "approve") {
    if (unprovenGroups(r).length || smallGroups(r).length) {
      return "Overall requirements passed. Safety remains unproven for some groups. Review their limits before rollout.";
    }
    return `The new model meets every requirement, each with ${percent(r.confidence)} confidence.`;
  }
  if (r.required_group_gaps?.length) return r.summary;
  if (r.verdict === "block") {
    const missed = r.metrics.filter((m) => m.outcome === "fail").map((m) => m.name);
    if (missed.length) return `The new model would miss its requirement for ${missed.join(" and ")}.`;
    const names = [...new Set(hurt.map(({ g }) => `${g.column}: ${g.value}`))];
    return names.length ? `The average looks acceptable, but it would hurt ${names.slice(0, 3).join(", ")}` +
      `${names.length > 3 ? ` and ${names.length - 3} more groups` : ""}.` : r.summary;
  }
  const [faded] = gone(r);
  if (faded) return `Over the whole log it looks better, but the gain in ${faded.metric} has gone from the newest data.`;
  const open = r.metrics.filter((m) => m.outcome === "uncertain");
  if (!open.length) return r.summary;
  const claim = (m) => `${m.name} ${read(m).need().replace(/^(must|may) be/, "is").replace("must improve", "improves")}`;
  return `We cannot tell yet whether ${open.map(claim).join(" and ")}.`;
}

const gone = (r) => (r.drift?.over_time?.metrics ?? []).filter((m) => m.outcome === "gone");

function next(item) {
  const steps = nextSteps(item);
  return steps.length ? [el("section", { class: "next" }, el("h2", {}, "Next steps"),
    el("ul", {}, steps.map((s) => el("li", {}, s))))] : [];
}

function measures(r, read, failed) {
  const scales = miniScales(r.metrics.map((m) => ({ project: m.name,
    primary: { name: m.name, ...m.dr, min_improvement: m.min_improvement } })));
  const n = r.policy?.statistics?.candidate_budget;
  return section("Requirements", failed ? "Data checks failed, so do not rely on these numbers."
    : `Ranges are at ${percent(r.confidence)} confidence${n > 1 ? `, stricter than usual because this log may judge ${n} models` : ""}.${strictness(r)}`,
  results("Requirements", [{ label: "Metric", row: true }, { label: "Today", num: true }, { label: "New model", num: true },
    ...EFFECT], r.metrics.map((m) => {
    const say = read(m, [m.dr.estimate, m.dr.low, m.dr.high]);
    return [el("div", {}, m.name, el("div", { class: "sub" }, roleText(m))), say.level(m.logged_mean), say.level(m.candidate_mean),
      ...effect(say, { ...m.dr, min_improvement: m.min_improvement }, scales({ project: m.name, primary: m }), failed),
      outcome(failed ? "not_judged" : m.outcome, m.min_improvement)];
  })));
}

/** The three groups furthest beyond, or closest to, their limit. */
function worst(r, read, hurt, open) {
  if (r.checks.some((c) => !c.passed)) return null;
  const all = (r.segments ?? []).flatMap((g) => g.metrics
    .filter((m) => m.outcome !== "not_judged" && isNum(m.limit)).map((m) => ({ g, m })));
  const small = smallGroups(r);
  if (!all.length) {
    return small.length ? section("Groups not proven safe", `Too little evidence to judge in full, so harm there can go unseen: ${small.join(", ")}.`,
      el("div", {}, el("button", { type: "button", class: "link", onclick: open }, "All groups"))) : null;
  }
  const room = ({ m }) => (m.low - m.limit) / (m.high - m.low || 1);
  const rest = all.filter((x) => !hurt.some((h) => h.m === x.m)).sort((a, b) => room(a) - room(b));
  const scales = miniScales(all.map(({ m }) => ({ primary: { ...m, min_improvement: m.limit } })));
  const unproven = unprovenGroups(r), unsure = unproven.length > 0;
  return section(hurt.length ? "Groups beyond their limit" : unsure ? "Groups not proven safe" : "Groups closest to their limit",
    (hurt.length ? "Worst first." : unsure ? "No harm is proven, but it cannot be ruled out for all of them." : "Every group that could be judged stays within its limit.") +
    (unsure ? ` Not proven safe: ${unproven.join(", ")}.` : "") +
    (small.length ? ` Too little evidence to judge in full, so harm there can go unseen: ${small.join(", ")}.` : ""),
    results("Groups", [{ label: "Group", row: true }, { label: "Metric" }, { label: "Decisions", num: true }, ...EFFECT],
      [...hurt, ...rest].slice(0, 5).map(({ g, m }) => {
      const say = read({ ...r.metrics.find((x) => x.name === m.name), min_improvement: m.limit }, [m.estimate, m.low, m.high]);
      return [`${g.column}: ${g.value}`, m.name, count(g.decisions),
        ...effect(say, { ...m, min_improvement: m.limit }, scales({ primary: m })), outcome(m.outcome, m.limit)];
    })), el("div", {}, el("button", { type: "button", class: "link", onclick: open }, "All groups")));
}

/** Why the log no longer speaks for today, in words, or null. */
function outdated(r) {
  if (r.checks.some((c) => !c.passed)) return null;
  const lost = gone(r).map((m) => m.metric);
  if (lost.length) return `The gain in ${lost.join(" and ")} has gone from the newest data. The ranges below cover the whole log, so they look better than today is.`;
  return r.drift?.recent?.level === "major" ? "Today's traffic no longer looks like this log, so the ranges below may not hold for today's users." : null;
}

function current(r, bar) {
  const why = outdated(r);
  return why ? section("Log freshness", null, el("div", { class: "row-between" }, el("div", {}, status("bad", "The log is out of date"), el("p", {}, why)),
    el("button", { type: "button", class: "link", onclick: () => bar.open("trust") }, "See how it changed"))) : null;
}

function trust(r, bar) {
  const passed = r.checks.filter((c) => c.passed).length, all = passed === r.checks.length;
  return el("div", { class: "row-between card" }, status(all ? "good" : "bad", all
    ? `All ${passed} data checks passed${!r.kind && !r.drift?.over_time ? ". Not checked: whether the gain has faded" : ""}` : `${r.checks.length - passed} of ${r.checks.length} data checks failed`),
  el("button", { type: "button", class: "link", onclick: () => bar.open("evidence") }, "Details"));
}

function launch(ctx, item) {
  if (item.rollout_id) {
    return el("div", { class: "actions" }, el("a", { class: "button primary", href: rolloutHref(item.rollout_id) }, "Open its rollout"));
  }
  if (item.report.verdict !== "approve" || item.rechecks?.blocked_by || item.rechecks?.rolled_back) return null;
  if (item.release && !item.release.ready) return approval(ctx, item);
  if (!ctx.can("submitter")) return el("p", { class: "muted" }, "A submitter or admin can start the rollout.");
  const r = item.report, d = r.diagnostics;
  const cluster = r.policy.columns.cluster, unit = unitName(cluster ?? "user_id");
  // Limits are per decision. And a user with many decisions can fail many times, which only the log or a person can say.
  const needed = r.metrics.some((m) => m.min_improvement !== 0) || (!cluster && r.metrics.some((m) => item.scales?.[m.name] === "rate"));
  const loose = r.metrics.filter((m) => m.min_improvement < 0);
  const logged = cluster ? Number(Math.max(1, d.decisions / Math.max(1, d.independent_units)).toPrecision(3)) : 1;
  const stages = el("input", { type: "text", value: "1, 5, 25, 50" });
  const units = el("input", { type: "number", value: "500", min: "2", step: "1", required: true });
  const alpha = el("input", { type: "number", value: "0.05", min: "0.001", max: "0.25", step: "0.001", required: true });
  const kept = el("input", { type: "number", value: "0", min: "0", max: "50", step: "any", required: true });
  // This multiplies every tolerated loss, so a guess taken from a long log could excuse real harm.
  const each = el("input", { type: "number", value: loose.length && logged > 1.5 ? "" : String(logged), min: "1", step: "any", required: true });
  const effect = el("p", { class: "sub", role: "status" });
  const explain = () => {
    // Where people approve, they agreed to losses per decision. More decisions than in the log do not raise them.
    const times = item.release ? Math.min(Number(each.value), Math.max(1, d.decisions / Math.max(1, cluster ? d.independent_units : d.decisions))) : Number(each.value);
    effect.textContent = times >= 1 ? loose.map((m) => {
      const scale = item.scales?.[m.name], per = scale === "rate" ? ` per 100 ${plural(unit)}` : ` per ${unit}`;
      return `${m.name} ${reader({ ...m, scale, min_improvement: m.min_improvement * times }, [], per).need()}.`;
    }).join(" ") : "";
  };
  each.addEventListener("input", explain);
  explain();
  const summary = el("summary", {});
  const steps = () => {
    const { stages: typed } = parseStages(stages.value);
    summary.textContent = typed ? `Steps: ${[...typed, 1 - Number(kept.value) / 100].map(percent).join(" → ")}` : "Steps: not valid yet";
  };
  stages.addEventListener("input", steps);
  kept.addEventListener("input", steps);
  steps();
  const problem = el("div"), start = el("button", { class: "button primary" }, "Start rollout");
  const form = el("form", { class: "form launch" },
    needed ? el("div", { class: "stack tight" }, field("plan-each", `How many decisions will one ${unit} make while you watch them?`, each,
      cluster ? `The whole log shows ${logged}. ${item.release && r.metrics.some((m) => m.min_improvement > 0) ? `Watch each ${unit} for as long as in the log, because a gain per decision was approved.`
        : `If you watch each ${unit} for a shorter time, enter less: a high number allows more harm.`}`
        : "Usually 1 when each row is a different person."),
    each.value ? null : el("div", {}, el("button", { type: "button", class: "button small", onclick: (e) => {
      each.value = String(logged);
      explain();
      e.currentTarget.parentNode.remove();
      each.focus();
    } }, `Use ${logged}, as in the log`)), effect) : null,
    el("details", {}, summary,
      el("div", { class: "form" }, field("plan-stages", "Traffic steps, in percent", stages, "Rising values below 100."),
        field("plan-units", `Fewest ${plural(unit)} in each group per step`, units),
        field("plan-alpha", "Risk of stopping a good model", alpha, "0.05 means 5%."),
        field("plan-holdback", `Afterwards, percent of ${plural(unit)} who keep the old model`, kept,
          "0 gives everyone the new model. With 5, for example, Hindsight can tell when the new model ages."))),
    start);
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const parsed = parseStages(stages.value);
    if (parsed.error) return busy(start, problem, () => { throw new Error(parsed.error); });
    const first = percent(parsed.stages[0]), held = Number(kept.value) / 100;
    const answer = await confirmDialog({ title: `Start the rollout at ${first}?`, confirm: "Start rollout", body: [
      `Your router should then send ${first} of ${plural(unit)} to the new model.`,
      `Steps: ${[...parsed.stages, 1 - held].map(percent).join(" → ")}, with at least ${count(Number(units.value))} ${plural(unit)} in each group per step.`,
      "An approval can be used for one rollout only, and these settings cannot change later."] });
    if (answer == null) return undefined;
    return busy(start, problem, async () => {
      const made = await ctx.api("/api/rollouts", { method: "POST", json: { evaluation_id: item.id,
        plan: { stages: parsed.stages, min_units_per_stage: Number(units.value), alpha: Number(alpha.value),
          ...(held ? { holdback: held } : {}),
          ...(needed ? { decisions_per_unit: Number(each.value) } : {}) } } });
      location.hash = rolloutHref(made.id);
    });
  });
  return el("div", { class: "stack" }, item.release ? approval(ctx, item) : null, form, problem);
}

/** Who agreed to the rollout, and who still has to. */
function approval(ctx, item) {
  const { release: state } = item, problem = el("div");
  const act = (label, method, done, primary) => {
    const button = el("button", { type: "button", class: primary ? "button primary" : "button small" }, label);
    button.addEventListener("click", () => busy(button, problem, async () => {
      await ctx.api(`/api/evaluations/${id(item.id)}/approval`, { method, ...(method === "POST" ? { json: { bounds: state.bounds } } : {}) });
      draw(ctx, await ctx.api(`/api/evaluations/${id(item.id)}`));
      ctx.main.focus({ preventScroll: true });
      toast(done);
    }));
    return button;
  };
  const may = ctx.can("submitter");
  return el("div", { class: "stack tight" },
    status(state.ready ? "good" : "warn", `${state.ready ? "Approved for rollout" : "Waiting for approval"}: ${approvalCount(state)}`),
    state.given.length ? el("p", { class: "sub" }, "Approved by ", state.given.map((g, i) => [i ? ", " : "", g.by, " ", when(g.at)]).flat(), ".") : null,
    state.bounds ? el("p", { class: "sub" }, `Whoever approves agrees to a rollout with ${boundsText(state.bounds)}.`) : null,
    state.submitter_unknown ? el("p", { class: "sub" }, "One more than usual is needed, because it is not known who submitted this model.") : null,
    state.mine ? el("div", {}, act("Withdraw my approval", "DELETE", "Approval withdrawn."))
      : state.ready ? null
        : state.refusal || !may ? el("p", {}, `${may ? state.refusal : "A submitter or admin has to approve it"}.`)
          : el("div", {}, act("Approve for rollout", "POST", "Approved.", true)),
    problem);
}

const checkRows = (list) => el("ul", { class: "rows checks" }, list.map((c) => el("li", {},
  status(c.passed ? "good" : "bad", c.passed ? "Passed" : "Failed"),
  el("div", {}, el("strong", {}, checkTitle(c)), el("p", { class: "sub" }, c.detail)))));

function evidence(r) {
  const d = r.diagnostics, cluster = r.policy?.columns?.cluster;
  const failed = r.checks.filter((c) => !c.passed), passed = r.checks.filter((c) => c.passed);
  return el("div", { class: "stack page" },
    section("Data checks", "One failed check is enough to withhold an answer.",
      facts([["Logged decisions", count(d.decisions)], ["Decisions that count", count(d.effective_sample)],
        [cluster ? `Separate ${plural(unitName(cluster))} (estimated)` : "Independent decisions (estimated)", count(d.independent_units)]]),
      failed.length ? checkRows(failed) : status("good", `All ${passed.length} data checks passed`),
      passed.length ? el("details", {}, el("summary", {}, `Show the ${passed.length} passed checks`), checkRows(passed)) : null),
    section("Overlap of the two models", "How much each past decision counts. Near 1 means the new model behaves like today's. " +
      `A few large values mean a shaky result; the largest here is ${fixed(d.max_weight, 1)}.`,
    weightChart(d)));
}

function record(ctx, item) {
  const saved = item.saved_policy;
  return el("div", {}, section("Record", "Enough to repeat this evaluation and to prove which files it used.",
    table("Record", [{ label: "Field", row: true }, { label: "Value" }],
      [["Run", item.id], ["Started", dateTime(item.created_at)], ["Submitted by", item.actor || "–"], ["Submitted through", item.origin],
        ["Rules", saved ? el("a", { href: policyHref(saved) }, `${saved.name}, version ${saved.version}${saved.version < saved.newest ? ` (newest is ${saved.newest})` : ""}`) : "Not a saved policy"],
        ["Decision log SHA-256", item.logs_sha256], ["Candidate SHA-256", item.candidate_sha256],
        ["Signed with", item.signature?.fingerprint ?? "Not signed"],
        ["Engine version", item.report.version], ["Technical summary", item.report.summary]]
        .map(([k, v]) => [k, el("span", { class: k === "Technical summary" ? false : "hash" }, v instanceof Node ? v : String(v ?? "–"))])),
    item.report.inputs ? el("details", {}, el("summary", {}, "Reproduce this verdict"), el("div", { class: "stack tight" },
      el("p", {}, "Download the JSON report above. With it and the original files, anyone can recompute every number, without this server:"),
      el("pre", {}, `hindsight replay hindsight-${item.id.slice(0, 8)}.json --logs LOG --candidate CANDIDATE${item.report.inputs.recent_sha256 ? " --recent RECENT" : ""}`))) : null,
    item.signature ? el("details", {}, el("summary", {}, "Prove who issued this verdict"), el("div", { class: "stack tight" },
      el("p", {}, "Download the JSON report above. Anyone with your team's public key can check that it came from you and was not changed:"),
      el("pre", {}, `hindsight verify hindsight-${item.id.slice(0, 8)}.json --public-key KEY.pub`),
      el("p", {}, "Get the public key from someone you trust, not from the person who sent the report."))) : null,
    item.policy_toml ? el("details", {}, el("summary", {}, "Release policy used"), el("pre", {}, item.policy_toml)) : null,
    ctx.can("submitter") && item.policy_toml && !saved ? saveForm(ctx, { project: () => item.project, rules: () => item.policy_toml }) : null,
    ctx.can("submitter") ? el("div", {}, el("a", { class: "button small", href: `#/new?from=${id(item.id)}` },
      "Judge another model with these rules")) : null));
}
