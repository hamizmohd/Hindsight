import { id, saveBlob } from "./api.js";
import { busy, confirmDialog, el, field, pageHead, section, select, status, swap, table } from "./dom.js";
import { count, counted, percent, reader } from "./format.js";
import { actionsOf, canPair, describing, emptyDraft, fileProblem, gaps, groupable, guess, inWords, likelyOutcome, notYesNo, outcomes, problems, readCsv,
  spoilt, toToml } from "./policy.js";
import { foreign, otherOrder, readable } from "./prepare.js";
import { demoButtons, reportHref } from "./shared.js";
import { saveForm } from "./view-policy.js";
import { ACCEPT, preparePanel } from "./view-prepare.js";

const HEAD = 512 * 1024; // enough rows to recognise columns without reading a huge file
const FILES = {
  logs: ["Past decisions", "One row per decision: its id, the action taken, the probability of that action, and what happened. CSV, JSON lines, Parquet, SQLite or Vowpal Wabbit; one file or several."],
  candidate: ["What the new model would do", "The same ids in the same order, with one probability column per action, such as p_a and p_b. Use decisions that this model did not learn from: otherwise a harmful model can be approved, and no check can see it."],
  recent: ["Recent traffic (optional)", "New decisions without outcomes, to check that the log is not out of date."],
};

// Kept while the page stays open: a refused upload must not cost anyone their work.
let kept = null;
const fresh = () => ({ raw: {}, notes: {}, files: {}, heads: {}, faults: {}, form: emptyDraft(), touched: false, named: false, scanned: false, check: null, policy: null, policyName: "", renames: false, from: null, project: "default" });

export async function newView(ctx) {
  if (!ctx.can("submitter")) {
    ctx.main.replaceChildren(pageHead("New evaluation"),
      el("p", {}, "Your role can read results but not submit evaluations. Ask an admin for a submitter key."));
    return;
  }
  const wanted = ctx.params.get("policy"), from = ctx.params.get("from") ?? wanted;
  const [projects, policies, earlier] = await Promise.all([ctx.api("/api/projects"), ctx.api("/api/policies"),
    from && !wanted ? ctx.api(`/api/evaluations/${id(from)}`) : null]);
  if (!kept || (from && kept.from !== from)) kept = fresh();
  const s = kept;
  if (earlier && s.from !== from) {
    Object.assign(s, { from, project: earlier.project ?? "default" }, earlier.policy_toml
      ? { policy: earlier.policy_toml, policyName: `Rules of “${earlier.name}”` } : {});
  }

  /** Take the rules of a saved policy, the newest version unless one is named. */
  async function load(project, name, version) {
    const versions = await ctx.api(`/api/policies/${id(project)}/${id(name)}`);
    const found = version ? versions.find((v) => String(v.version) === version) : versions[0];
    if (!found) throw new Error(`Policy ${name} has no version ${version}.`);
    Object.assign(s, { policy: found.policy_toml, policyName: `${name}, version ${found.version}`, renames: true });
  }
  if (wanted && s.from !== from) {
    const [project, name, version] = wanted.split("/");
    await load(project, name, version);
    Object.assign(s, { from, project });
  }

  const problem = el("div"), files = el("div", { class: "stack" }), rules = el("div", { class: "stack page" });
  const project = select(projects.map((p) => [p.slug, p.name]), s.project);
  project.addEventListener("change", () => { s.project = project.value; draw(); });

  const ready = () => s.files.logs && s.files.candidate && !s.faults.logs && !s.faults.candidate && !s.faults.recent;

  // A messy file waits here until it is prepared. The panels belong to this visit of the page.
  const panels = {}, turns = {}; // a turn is the newest choice, so that a slower earlier one cannot replace it
  function preparing(kind, files) {
    s.raw[kind] = files;
    s.files[kind] = s.heads[kind] = s.faults[kind] = s.notes[kind] = null;
    if (kind === "logs") Object.assign(s, { scanned: false, check: null });
    panels[kind] = preparePanel(ctx, { kind, files, done: (file, note) => s.raw[kind] === files && take(kind, [file], note), cancel: () => {
      delete s.raw[kind];
      draw();
    } });
    draw();
  }

  async function take(kind, given, note = null) {
    const files = [...given], [file] = files, turn = turns[kind] = {};
    if (!readable(files)) return preparing(kind, files);
    if (/\.csv$/i.test(file.name) && !note) {
      const text = await file.slice(0, HEAD).text(), { names } = readCsv(text, file.size <= HEAD);
      if (turns[kind] !== turn) return;
      if (foreign(text, names)) return preparing(kind, files);
    }
    delete s.raw[kind];
    s.notes[kind] = note;
    s.files[kind] = file;
    s.heads[kind] = s.faults[kind] = null;
    if (kind === "logs") Object.assign(s, { scanned: false, check: null });
    if (kind === "candidate" && !s.named) s.form.name = nameOf(file);
    if (/\.csv$/i.test(file.name)) {
      const head = readCsv(await file.slice(0, HEAD).text(), file.size <= HEAD);
      if (turns[kind] !== turn) return;
      s.heads[kind] = head;
      s.faults[kind] = fileProblem(head);
      if (kind === "candidate" && !s.faults.candidate && actionsOf(head).length < 2) {
        s.faults.candidate = "This file needs one probability column per action, named p_ and the action, such as p_a.";
      }
    } else if (!/\.parquet$/i.test(file.name)) {
      s.faults[kind] = "Use a .csv or .parquet file.";
    }
    if (kind !== "recent" && s.heads.logs && !s.faults.logs) {
      const names = new Set(s.heads.logs.names), used = [s.form.id, s.form.action, s.form.propensity, s.form.cluster, s.form.goal.name].filter(Boolean);
      if (!s.touched || used.some((n) => !names.has(n))) {
        const g = guess(s.heads.logs, s.faults.candidate ? null : s.heads.candidate);
        s.form = { ...emptyDraft(), name: s.form.name || nameOf(s.files.candidate), id: g.id, action: g.action,
          propensity: g.propensity, cluster: g.cluster };
        s.form.goal.name = g.goal;
        s.touched = false;
      }
    }
    draw();
  }

  function drop(kind) {
    const raw = s.raw[kind], [title, hint] = FILES[kind], file = s.files[kind], head = s.heads[kind];
    const input = el("input", { type: "file", accept: ACCEPT, multiple: true, "data-key": `file-${kind}`, id: `file-${kind}`,
      "aria-describedby": `file-${kind}-hint`, onchange: (e) => e.target.files.length && take(kind, e.target.files) });
    const box = el("div", { class: `drop${file || raw ? " has" : ""}` },
      el("label", { for: `file-${kind}` }, title),
      el("p", { class: "hint", id: `file-${kind}-hint` }, raw ? raw.map((f) => f.name).slice(0, 3).join(", ") + (raw.length > 3 ? ` and ${raw.length - 3} more` : "") : !file ? hint
        : `${file.name}, ${size(file.size)}${head?.names.length ? `, ${count(head.names.length)} columns` : ""}`),
      el("span", { class: "pick", "aria-hidden": "true" }, file || raw ? "Change" : "Choose file"), input);
    for (const type of ["dragenter", "dragover"]) box.addEventListener(type, () => box.classList.add("over"));
    for (const type of ["dragleave", "drop"]) box.addEventListener(type, () => box.classList.remove("over"));
    return el("div", { class: "stack tight" }, box, s.faults[kind] ? el("div", { role: "alert" }, status("bad", s.faults[kind])) : null,
      raw ? panels[kind] : null, file ? after(kind, file) : null);
  }

  /** What can still be done with a chosen file: change it, keep a copy, or put it in the log's order. */
  function after(kind, file) {
    const wrong = kind === "candidate" && !s.faults.candidate && otherOrder(s.heads.logs, s.heads.candidate, s.form.id), fault = el("div");
    const sorted = () => busy(sort, fault, async () => {
      const data = new FormData();
      data.set("logs", s.files.logs);
      data.set("candidate", file);
      data.set("column", s.form.id);
      let extra = 0;
      const blob = await ctx.api("/api/import/align", { method: "POST", form: data, blob: true, headers: (h) => { extra = Number(h.get("X-Left-Out")); } });
      if (s.files[kind] !== file) return;
      await take(kind, [new File([blob], file.name.replace(/\.[^.]+$/, ".csv"), { type: "text/csv" })],
        `Put in the order of the log${extra ? `, without ${counted(extra, "decision")} that the log does not have` : ""}.`);
    });
    const sort = el("button", { type: "button", class: "button small", "data-key": "align", onclick: sorted }, "Put it in the log's order");
    return el("div", { class: "stack tight" },
      wrong ? el("div", { class: "row-between" }, status("warn", "These decisions are not in the order of the log"), sort) : null, fault,
      s.notes[kind] ? el("p", { class: "sub" }, `${s.notes[kind]} Keep a copy: the verdict is about this file, and repeating it needs the same one. `,
        el("button", { type: "button", class: "link", "data-key": `copy-${kind}`, onclick: () => saveBlob(file, file.name) }, "Save a copy")) : null,
      el("div", {}, el("button", { type: "button", class: "link", "data-key": `change-${kind}`, onclick: () => preparing(kind, [file]) },
        /\.parquet$/i.test(file.name) ? "Look inside, to set the rules here" : "Change its columns")));
  }

  const savedOnes = () => {
    const mine = policies.filter((p) => p.project === s.project);
    if (!mine.length) return null;
    const pick = select([["", "Choose a policy"], ...mine.map((p) => [p.name, `${p.name}, version ${p.version}`])], "", { "data-key": "saved-policy" });
    pick.addEventListener("change", () => pick.value && busy(pick, problem, async () => { await load(s.project, pick.value); draw(); }));
    return field("saved-policy", "Use a saved policy", pick);
  };

  const own = () => {
    const input = el("input", { type: "file", accept: ".toml", id: "file-policy", "data-key": "file-policy", onchange: async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      Object.assign(s, { policy: await file.text(), policyName: file.name, renames: false });
      draw();
    } });
    return el("div", { class: "drop" }, el("label", { for: "file-policy" }, "Release policy file"),
      el("p", { class: "hint" }, "A .toml file with the rules, as used on the command line."),
      el("span", { class: "pick", "aria-hidden": "true" }, "Choose file"), input);
  };

  function draw() {
    swap(files, drop("logs"), drop("candidate"), drop("recent"));
    swap(rules, ...rulesParts());
    if (document.activeElement !== nameBox) nameBox.value = s.form.name;
    refresh();
  }

  let said = null, uploading = false, drawn = null;
  const issues = el("div", { role: "status" });
  const preview = el("div", { class: "stack" });
  const go = el("button", { type: "button", class: "button primary" }, "Evaluate");
  const test = el("button", { type: "button", class: "button", "aria-describedby": "test-hint" }, "Check the log only");
  const checked = el("div", { role: "status" });

  function rulesParts() {
    if (s.policy != null) {
      return [section("The rules", null, el("div", { class: "row-between" }, status("good", s.policyName),
        el("button", { type: "button", class: "link", "data-key": "drop-policy", onclick: () => { s.policy = null; draw(); } }, "Choose rules here instead")),
      el("details", { "data-key": "policy-text" }, el("summary", {}, "Show the rules"), el("pre", {}, s.policy)))];
    }
    const log = s.heads.logs;
    if (!s.files.logs) {
      return [section("The rules", "Choose the past decisions first. Then you say here what the new model must achieve.",
        savedOnes(), el("details", { "data-key": "own" }, el("summary", {}, "I already have a policy file"), own()))];
    }
    if (!log || s.faults.logs || (s.files.candidate && !s.heads.candidate) || s.faults.candidate) {
      return [section("The rules", s.faults.logs || s.faults.candidate ? "Fix the file above first."
        : "A browser cannot look inside Parquet files. Choose “Look inside” at each file above to set the rules here, or add a policy file.", savedOnes(), own())];
    }
    return builder(log);
  }

  /** Inputs write straight into the draft; only choices that change other choices redraw. */
  const typed = (target, key, attrs) => {
    const box = el("input", { type: "text", inputmode: "decimal", ...attrs, oninput: () => { target[key] = box.value; s.touched = true; refresh(); } });
    box.value = target[key];
    return box;
  };
  const chosen = (target, key, options, attrs, redraw = false) => {
    const box = select(options, target[key], attrs);
    box.addEventListener("change", () => { target[key] = box.value; s.touched = true; if (redraw) draw(); else refresh(); });
    return box;
  };
  const tick = (label, checked, key, change) => {
    const box = el("input", { type: "checkbox", "data-key": key });
    box.checked = checked;
    box.addEventListener("change", () => { change(box.checked); s.touched = true; draw(); });
    return el("label", { class: "tick-label" }, box, el("span", {}, label));
  };
  const toggle = (list, name, on) => (on ? [...list, name] : list.filter((n) => n !== name));

  function builder(log) {
    const d = s.form, names = log.names.map((n) => [n, n]), none = ["", "Choose a column"];
    const unit = (name) => (log.columns.find((c) => c.name === name)?.yesNo ? "percentage points" : "per decision, in its own units");
    const possible = outcomes(log, d);
    if (d.goal.name && !possible.some((c) => c.name === d.goal.name)) d.goal.name = "";
    delete d.guards[d.goal.name];
    for (const n of Object.keys(d.guards)) if (!possible.some((c) => c.name === n)) delete d.guards[n];
    d.groups = d.groups.filter((n) => groupable(log, { ...d, groups: [] }).some((c) => c.name === n));
    d.features = d.features.filter((n) => describing(log, d).some((c) => c.name === n));
    const column = (key, label, hint, optional) => field(`col-${key}`, label,
      chosen(d, key, [optional ? ["", "None: every row is separate"] : none, ...names], { "data-key": `col-${key}` }, true), hint);
    const way = (m, key, name) => chosen(m, "direction", [["increase", "Higher is better"], ["decrease", "Lower is better"]],
      { "data-key": `way-${key}`, "aria-label": `Better direction for ${name}` });
    const groups = groupable(log, d), spoiled = spoilt(log, d);
    const rest = possible.filter((c) => c.name !== d.goal.name);
    const likely = rest.filter(likelyOutcome), others = rest.filter((c) => !likelyOutcome(c));
    const guard = (c, i) => {
      const g = d.guards[c.name];
      return el("div", { class: "guard" }, tick(c.name, Boolean(g), `guard-${c.name}`, (on) => {
        if (on) d.guards[c.name] = { direction: "decrease", limit: "", group: "" };
        else delete d.guards[c.name];
      }), g ? el("div", { class: "inline" }, way(g, `guard-${c.name}`, c.name), el("span", {}, "at most"),
        typed(g, "limit", { class: "short", "data-key": `limit-${c.name}`, "aria-label": `How much worse ${c.name} may get`,
          "aria-describedby": `unit-guard-${i}` }), el("span", { class: "muted", id: `unit-guard-${i}` }, `${unit(c.name)} worse`)) : null);
    };
    const measured = [[d.goal.name, d.goal], ...Object.entries(d.guards)].filter(([n]) => n);
    const saved = savedOnes();
    return [
      saved ? section("The rules", "Use rules your team saved, or set them below.", saved) : null,
      section("What the columns mean", "Filled in from the column names. Please check them.", el("div", { class: "columns fields" },
        column("id", "Decision id"), column("action", "Action taken"),
        column("propensity", "Probability of that action", "What the live system used, from 0 to 1."),
        column("cluster", "Person or customer", "Decisions about one person are linked. Leaving this out can approve a bad model.", true),
        field("ordered", "Are the rows in time order?", chosen(d, "ordered", [["", "Choose an answer"], ["yes", "Yes, oldest first"],
          ["no", "No, or I do not know"]], { "data-key": "ordered" }), "If so, we also check that the gain has not faded."))),
      section("What the new model must achieve", null,
        field("goal", "Main goal", chosen(d.goal, "name", [["", "Choose an outcome"], ...possible.map((c) => [c.name, c.name])],
          { "data-key": "goal" }, true)),
        spoiled.length ? el("p", { class: "hint" }, "Not offered, because an outcome must be a number in every row: " +
          `${spoiled.slice(0, 4).map((c) => `“${c.name}” ${c.flaw}`).join("; ")}${spoiled.length > 4 ? `; and ${spoiled.length - 4} more` : ""}.`) : null,
        d.goal.name ? el("div", { class: "inline" }, way(d.goal, "goal", d.goal.name), el("label", { for: "goal-limit" }, "must improve by more than"),
          typed(d.goal, "limit", { id: "goal-limit", class: "short", "data-key": "goal-limit", "aria-describedby": "goal-unit" }), el("span", { class: "muted", id: "goal-unit" }, unit(d.goal.name))) : null,
        el("fieldset", { class: "stack tight" }, el("legend", {}, "Must not get worse"),
          el("p", { class: "hint" }, "Tick what must be protected, such as complaints or cost, and say how much worse it may get at most."),
          likely.map(guard), others.length ? el("details", { "data-key": "other-outcomes", open: others.some((c) => d.guards[c.name]) },
            el("summary", {}, `Other number columns (${others.length})`), others.map((c, i) => guard(c, i + likely.length))) : null)),
      section("No group may be hurt", "An average can hide that one group loses. Choose the groups to check, such as device or country.",
        groups.length ? el("div", { class: "inline" }, groups.map((c) => tick(`${c.name} (${c.distinct})`, d.groups.includes(c.name), `group-${c.name}`,
          (on) => { d.groups = toggle(d.groups, c.name, on); }))) : el("p", { class: "muted" }, "This log has no column that looks like a group."),
        canPair(d) ? tick(`Also check every combination, such as one ${d.groups[0]} within one ${d.groups[1]}`, d.pairs, "pairs", (on) => { d.pairs = on; }) : null,
        d.groups.length ? measured.map(([name, m], i) => el("div", { class: "inline" }, el("label", { for: `in-${name}` }, `${name} may get worse in a group by at most`),
          typed(m, "group", { id: `in-${name}`, class: "short", placeholder: "no limit", "data-key": `in-${name}`,
            "aria-describedby": `unit-group-${i}` }), el("span", { class: "muted", id: `unit-group-${i}` }, unit(name)))) : null),
      el("details", { class: "card", "data-key": "more" }, el("summary", {}, "More settings"), el("div", { class: "stack" },
        el("div", { class: "columns" },
          field("budget", "How many models will you judge with this log?", typed(d, "budget", { "data-key": "budget", inputmode: "numeric" }),
            "More models need stronger evidence, because trying often finds luck."),
          field("error", "Risk of approving a bad model, in percent", typed(d, "error", { "data-key": "error" }))),
        tick("Some actions are not always possible, for example out of stock", d.restricted, "restricted", (on) => { d.restricted = on; }),
        describing(log, d).length ? el("fieldset", { class: "stack tight" }, el("legend", {}, "Numbers known before the decision"),
          el("p", { class: "hint" }, "They sharpen the result. Never tick something that was only known afterwards."),
          el("div", { class: "inline" }, describing(log, d).map((c) => tick(c.name, d.features.includes(c.name), `feature-${c.name}`,
            (on) => { d.features = toggle(d.features, c.name, on); })))) : null,
        el("details", { "data-key": "own" }, el("summary", {}, "Use a policy file instead"), own()))),
    ];
  }

  const building = () => s.policy == null && ready() && s.heads.logs && s.heads.candidate;
  function faults() {
    const out = [];
    if (Object.keys(s.raw).length) return ["Prepare the file above, or cancel it."];
    if (!s.files.logs) out.push("Add the past decisions.");
    if (!s.files.candidate) out.push("Add the new model's file.");
    if (out.length) return out;
    if (!ready()) return ["Fix the file marked above."];
    if (!building()) return s.policy == null ? ["Add a policy file."] : [];
    out.push(...problems(s.form, s.heads.logs, s.heads.candidate));
    if (s.files.recent && !s.form.groups.length && !s.form.features.length) {
      out.push("Recent traffic can only be compared by groups or by numbers known before the decision. Tick at least one.");
    }
    return out;
  }

  const unchecked = () => gaps(s.form, s.heads.logs).map((t) => el("div", {}, status("warn", t)));

  function refresh() {
    const list = uploading ? ["Uploading…"] : faults(), done = !list.length;
    const key = done ? "ready" : list.join("|");
    if (key !== said) issues.replaceChildren(...(done ? [status("good", "Ready to evaluate")]
      : [el("p", { class: "muted" }, "Still needed:"), el("ul", {}, list.slice(0, 4).map((t) => el("li", {}, t)))]));
    said = key; // unchanged problems are not read out again at every key press
    go.setAttribute("aria-disabled", String(!done));
    const able = !uploading && logRules() != null;
    test.setAttribute("aria-disabled", String(!able));
    if (s.check && s.check.rules !== logRules()) s.check = null;
    if (drawn !== s.check) swap(checked, s.check ? checkResult(s.check.result) : null); // read out once, not at every key press
    drawn = s.check;
    restart.hidden = !Object.keys(s.files).length && !Object.keys(s.raw).length && s.policy == null;
    nameField.hidden = s.policy != null && !s.renames;
    keep.hidden = !(done && building());
    const open = preview.querySelector("details")?.open;
    preview.replaceChildren(...(done && building() ? [el("ul", {}, inWords(s.form, s.heads.logs).map((t) => el("li", {}, t))),
      ...unchecked(),
      el("details", { open: Boolean(open) }, el("summary", {}, "Show as a policy file"), el("pre", {}, toToml(s.form, s.heads.logs)))] : []));
  }

  const keep = saveForm(ctx, { project: () => s.project, rules: () => toToml(s.form, s.heads.logs) });
  const nameBox = el("input", { type: "text", maxlength: 200, oninput: () => { s.form.name = nameBox.value; s.named = Boolean(nameBox.value.trim()); refresh(); } });
  const nameField = field("eval-name", "Name", nameBox, "So that others recognise it, for example “Offer model, March”.");

  /** The rules as far as the log alone decides them, or null while they are incomplete. */
  function logRules() {
    if (!s.files.logs || s.faults.logs || s.raw.logs) return null;
    if (s.policy != null) return s.policy;
    if (!s.heads.logs) return null;
    const draft = { ...s.form, name: "Log check", ordered: s.form.ordered || "no" };
    return problems(draft, s.heads.logs, null).length ? null : toToml(draft, s.heads.logs);
  }

  /** Limits depend on which outcomes are yes or no, so a large file is read to the end once. */
  async function scan() {
    const log = s.heads.logs, file = s.files.logs;
    if (s.scanned || s.policy != null || !log || file.size <= HEAD) return true;
    const used = [[s.form.goal.name, s.form.goal], ...Object.entries(s.form.guards)].filter(([n]) => log.columns.find((c) => c.name === n)?.yesNo);
    const wrong = await notYesNo(file.stream().pipeThrough(new TextDecoderStream()), log, used.map(([n]) => n));
    for (const [name, m] of used.filter(([n]) => wrong.includes(n))) {
      log.columns.find((c) => c.name === name).yesNo = false;
      Object.assign(m, { limit: "", group: "" });
    }
    if (!wrong.length) { s.scanned = true; return true; }
    draw();
    problem.replaceChildren(el("div", { role: "alert" }, status("warn", `Further down, ${wrong.join(" and ")} holds other values than 0 and 1. ` +
      "Its limits are in its own units, not in percentage points. Please enter them again.")));
    return false;
  }

  /** What the log could prove, before any model is judged. */
  function checkResult(r) {
    const [tone, title] = { good: ["good", "This log can judge a new model"], weak: ["warn", "This log can judge some models"],
      bad: ["bad", "This log cannot judge a new model yet"] }[r.level];
    const notes = r.findings.filter((f) => f.level !== "good"), fine = r.findings.filter((f) => f.level === "good");
    const row = (f) => el("li", {}, status({ good: "good", weak: "warn", bad: "bad" }[f.level], f.title), el("p", { class: "sub" }, f.detail));
    return el("div", { class: "stack log-check", "data-key": "log-check", role: "group", "aria-label": "Result of the log check" },
      el("h3", {}, status(tone, title)),
      notes.length ? el("ul", { class: "rows" }, notes.map(row)) : null,
      r.metrics.length ? el("p", {}, "What the rules ask. Is the direction right, and is the limit what you mean?") : null,
      r.metrics.length ? el("ul", { class: "rows" }, r.metrics.map((m) => el("li", {}, el("strong", {}, m.name), el("span", {}, m.asks[0].toUpperCase() + m.asks.slice(1))))) : null,
      r.metrics.length ? el("p", {}, "The smallest real improvement it would probably recognise, or the smallest allowed loss it could confirm:") : null,
      r.metrics.length ? table("Smallest change this log could prove", [{ label: "If the new model changes", row: true },
        ...r.metrics.map((m) => ({ label: m.name, num: true }))], r.metrics[0].detectable.map((d, i) => [d.share === 1 ? "Every decision" : `${percent(d.share)} of decisions`,
        ...r.metrics.map((m) => reader({ scale: m.scale, direction: "increase" }, m.detectable.map((x) => x.effect)).effect(m.detectable[i].effect).replace(/^\+/, ""))]),
      { stack: true }) : null,
      r.metrics.length ? el("p", { class: "hint" }, "Anything smaller would probably end in “Not enough evidence”. More decisions make the numbers smaller.") : null,
      fine.length ? el("details", { "data-key": "check-fine" }, el("summary", {}, `${fine.length} checks passed`), el("ul", { class: "rows" }, fine.map(row))) : null);
  }

  test.addEventListener("click", () => {
    if (test.getAttribute("aria-disabled") === "true") return;
    busy(test, problem, async () => {
      test.textContent = "Checking the log…";
      try {
        if (!(await scan())) return;
        const rules = logRules(), data = new FormData();
        data.set("logs", s.files.logs);
        data.set("policy", new Blob([rules], { type: "application/toml" }), "policy.toml");
        s.check = { rules, result: await ctx.api("/api/check", { method: "POST", form: data }) };
        refresh();
        checked.scrollIntoView({ block: "nearest" });
      } finally {
        test.textContent = "Check the log only";
      }
    });
  });

  go.addEventListener("click", async () => {
    if (go.getAttribute("aria-disabled") === "true") return;
    let settled = false;
    await busy(go, problem, async () => { settled = await scan(); });
    if (!settled) return;
    const words = building() ? inWords(s.form, s.heads.logs) : null;
    const answer = await confirmDialog({ title: "Evaluate with these rules?", confirm: "Evaluate", body: [
      words ? el("ul", {}, words.map((t) => el("li", {}, t))) : `Rules: ${s.policyName}.`,
      ...(words ? unchecked() : []),
      "The first result fixes these rules for this log. Changing them later on the same log leads to no approval, because rules " +
      "chosen after seeing a result prove nothing."] });
    if (answer == null) return;
    await busy(go, problem, async () => {
      go.textContent = "Uploading…";
      uploading = true;
      try {
        const data = new FormData();
        data.set("logs", s.files.logs);
        data.set("candidate", s.files.candidate);
        if (s.files.recent) data.set("recent", s.files.recent);
        data.set("policy", new Blob([building() ? toToml(s.form, s.heads.logs) : s.renames ? renamed(s.policy, s.form.name) : s.policy], { type: "application/toml" }), "policy.toml");
        data.set("project", s.project);
        const made = await ctx.api("/api/evaluations", { method: "POST", form: data });
        s.named = false; // the next model gets its own name
        location.hash = reportHref(made.id);
      } finally {
        uploading = false;
        go.textContent = "Evaluate";
      }
    });
    refresh();
  });

  const restart = el("button", { type: "button", class: "button", onclick: () => {
    kept = null;
    if (location.hash === "#/new") ctx.reload();
    else location.hash = "#/new";
  } }, "Start over");
  const demoProblem = el("div");
  const demos = await demoButtons(ctx, demoProblem, () => project.value);
  ctx.main.replaceChildren(
    pageHead("New evaluation", "Judge a new model on decisions you already logged. Your files stay on this server.",
      restart),
    section("Files", null, files),
    rules,
    el("section", { class: "card stack" }, el("h2", {}, "Check and start"),
      el("div", { class: "columns" }, nameField, field("new-project", "Project", project)),
      issues, preview, keep, problem, el("div", { class: "actions" }, go, test),
      el("p", { class: "hint", id: "test-hint" }, "The log check works without a new model. It shows what this log could prove, records nothing and uses up no attempt."), checked),
    el("details", { class: "card" }, el("summary", {}, "No files yet? Try simulated data"), el("div", { class: "stack" }, demoProblem, demos)));
  for (const [kind, files] of Object.entries(s.raw)) preparing(kind, files); // left unfinished on an earlier visit
  draw();
}

/** A saved policy judges many models, so each evaluation gets the model's name. The rules stay the same. */
function renamed(toml, name) {
  const top = toml.split(/^\s*\[/m)[0], line = /^[ \t]*name[ \t]*=[ \t]*("(?:[^"\\\n]|\\.)*"|'[^'\n]*')/m;
  return name.trim() && line.test(top) ? toml.replace(line, () => `name = ${JSON.stringify(name.trim())}`) : toml;
}

const nameOf = (file) => (file ? file.name.replace(/\.[^.]+$/, "").replaceAll(/[_-]+/g, " ") : "");
const size = (bytes) => (bytes < 1e6 ? `${Math.max(1, Math.round(bytes / 1e3))} KB` : `${(bytes / 1e6).toFixed(1)} MB`);
