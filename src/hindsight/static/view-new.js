import { id } from "./api.js";
import { busy, confirmDialog, el, field, pageHead, section, select, status, swap } from "./dom.js";
import { count } from "./format.js";
import { actionsOf, describing, emptyDraft, fileProblem, gaps, groupable, guess, inWords, likelyOutcome, outcomes, problems, readCsv,
  toToml } from "./policy.js";
import { demoButtons, reportHref } from "./shared.js";

const HEAD = 512 * 1024; // enough rows to recognise columns without reading a huge file
const FILES = {
  logs: ["Past decisions", "One row per decision: its id, the action taken, the probability of that action, and what happened."],
  candidate: ["What the new model would do", "The same ids in the same order, with one probability column per action, such as p_a and p_b."],
  recent: ["Recent traffic (optional)", "New decisions without outcomes, to check that the log is not out of date."],
};

// Kept while the page stays open: a refused upload must not cost anyone their work.
let kept = null;
const fresh = () => ({ files: {}, heads: {}, faults: {}, form: emptyDraft(), touched: false, policy: null, policyName: "", from: null, project: "default" });

export async function newView(ctx) {
  if (!ctx.can("submitter")) {
    ctx.main.replaceChildren(pageHead("New evaluation"),
      el("p", {}, "Your role can read results but not submit evaluations. Ask an admin for a submitter key."));
    return;
  }
  const from = ctx.params.get("from");
  const [projects, earlier] = await Promise.all([ctx.api("/api/projects"), from ? ctx.api(`/api/evaluations/${id(from)}`) : null]);
  if (!kept || (from && kept.from !== from)) kept = fresh();
  const s = kept;
  if (earlier?.policy_toml && s.from !== from) {
    Object.assign(s, { from, policy: earlier.policy_toml, policyName: `Rules of “${earlier.name}”`, project: earlier.project ?? "default" });
  }

  const problem = el("div"), files = el("div", { class: "stack" }), rules = el("div", { class: "stack page" });
  const project = select(projects.map((p) => [p.slug, p.name]), s.project);
  project.addEventListener("change", () => { s.project = project.value; });

  const ready = () => s.files.logs && s.files.candidate && !s.faults.logs && !s.faults.candidate && !s.faults.recent;

  async function take(kind, file) {
    s.files[kind] = file;
    s.heads[kind] = s.faults[kind] = null;
    if (/\.csv$/i.test(file.name)) {
      const head = readCsv(await file.slice(0, HEAD).text(), file.size <= HEAD);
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
    const [title, hint] = FILES[kind], file = s.files[kind], head = s.heads[kind];
    const input = el("input", { type: "file", accept: ".csv,.parquet", "data-key": `file-${kind}`, id: `file-${kind}`,
      "aria-describedby": `file-${kind}-hint`, onchange: (e) => e.target.files[0] && take(kind, e.target.files[0]) });
    const box = el("div", { class: `drop${file ? " has" : ""}` },
      el("label", { for: `file-${kind}` }, title),
      el("p", { class: "hint", id: `file-${kind}-hint` }, !file ? hint
        : `${file.name}, ${size(file.size)}${head?.names.length ? `, ${count(head.names.length)} columns` : ""}`),
      el("span", { class: "pick", "aria-hidden": "true" }, file ? "Change" : "Choose file"), input);
    for (const type of ["dragenter", "dragover"]) box.addEventListener(type, () => box.classList.add("over"));
    for (const type of ["dragleave", "drop"]) box.addEventListener(type, () => box.classList.remove("over"));
    return el("div", { class: "stack tight" }, box, s.faults[kind] ? el("div", { role: "alert" }, status("bad", s.faults[kind])) : null);
  }

  const own = () => {
    const input = el("input", { type: "file", accept: ".toml", id: "file-policy", "data-key": "file-policy", onchange: async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      Object.assign(s, { policy: await file.text(), policyName: file.name });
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

  let said = null;
  const issues = el("div", { role: "status" });
  const preview = el("div", { class: "stack" });
  const go = el("button", { type: "button", class: "button primary" }, "Evaluate");

  function rulesParts() {
    if (s.policy != null) {
      return [section("The rules", null, el("div", { class: "row-between" }, status("good", s.policyName),
        el("button", { type: "button", class: "link", "data-key": "drop-policy", onclick: () => { s.policy = null; draw(); } }, "Choose rules here instead")),
      el("details", { "data-key": "policy-text" }, el("summary", {}, "Show the rules"), el("pre", {}, s.policy)))];
    }
    const log = s.heads.logs;
    if (!s.files.logs || !s.files.candidate) {
      return [section("The rules", "Choose both files first. Then you say here what the new model must achieve.",
        el("details", { "data-key": "own" }, el("summary", {}, "I already have a policy file"), own()))];
    }
    if (!log || s.faults.logs || !s.heads.candidate || s.faults.candidate) {
      return [section("The rules", s.faults.logs || s.faults.candidate ? "Fix the file above first."
        : "A browser cannot look inside Parquet files, so add a policy file, or choose CSV files to set the rules here.", own())];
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
    const groups = groupable(log, d);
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
    return [
      section("What the columns mean", "Filled in from the column names. Please check them.", el("div", { class: "columns fields" },
        column("id", "Decision id"), column("action", "Action taken"),
        column("propensity", "Probability of that action", "What the live system used, from 0 to 1."),
        column("cluster", "Person or customer", "Decisions about one person are linked. Leaving this out can approve a bad model.", true),
        field("ordered", "Are the rows in time order?", chosen(d, "ordered", [["", "Choose an answer"], ["yes", "Yes, oldest first"],
          ["no", "No, or I do not know"]], { "data-key": "ordered" }), "If so, we also check that the gain has not faded."))),
      section("What the new model must achieve", null,
        field("goal", "Main goal", chosen(d.goal, "name", [["", "Choose an outcome"], ...possible.map((c) => [c.name, c.name])],
          { "data-key": "goal" }, true)),
        d.goal.name ? el("div", { class: "inline" }, way(d.goal, "goal", d.goal.name), el("label", { for: "goal-limit" }, "must improve by more than"),
          typed(d.goal, "limit", { id: "goal-limit", class: "short", "data-key": "goal-limit", "aria-describedby": "goal-unit" }), el("span", { class: "muted", id: "goal-unit" }, unit(d.goal.name))) : null,
        el("fieldset", { class: "stack tight" }, el("legend", {}, "Must not get worse"),
          el("p", { class: "hint" }, "Tick what must be protected, such as complaints or cost, and say how much worse it may get at most."),
          likely.map(guard), others.length ? el("details", { "data-key": "other-outcomes", open: others.some((c) => d.guards[c.name]) },
            el("summary", {}, `Other number columns (${others.length})`), others.map((c, i) => guard(c, i + likely.length))) : null)),
      section("No group may be hurt", "An average can hide that one group loses. Choose the groups to check, such as device or country.",
        groups.length ? el("div", { class: "inline" }, groups.map((c) => tick(`${c.name} (${c.distinct})`, d.groups.includes(c.name), `group-${c.name}`,
          (on) => { d.groups = toggle(d.groups, c.name, on); }))) : el("p", { class: "muted" }, "This log has no column that looks like a group."),
        d.groups.length ? measured.map(([name, m], i) => el("div", { class: "inline" }, el("label", { for: `in-${name}` }, `${name} may get worse in a group by at most`),
          typed(m, "group", { id: `in-${name}`, class: "short", placeholder: "no limit", "data-key": `in-${name}`,
            "aria-describedby": `unit-group-${i}` }), el("span", { class: "muted", id: `unit-group-${i}` }, unit(name)))) : null),
      el("details", { class: "card", "data-key": "more" }, el("summary", {}, "More settings"), el("div", { class: "stack" },
        el("div", { class: "columns" },
          field("budget", "How many models will you judge with this log?", typed(d, "budget", { "data-key": "budget", inputmode: "numeric" }),
            "More models need stronger evidence, because trying often finds luck."),
          field("error", "Accepted chance of a wrong approval, in percent", typed(d, "error", { "data-key": "error" }))),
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
    const list = faults(), done = !list.length;
    const key = done ? "ready" : list.join("|");
    if (key !== said) issues.replaceChildren(...(done ? [status("good", "Ready to evaluate")]
      : [el("p", { class: "muted" }, "Still needed:"), el("ul", {}, list.slice(0, 4).map((t) => el("li", {}, t)))]));
    said = key; // unchanged problems are not read out again at every key press
    go.setAttribute("aria-disabled", String(!done));
    restart.hidden = !Object.keys(s.files).length && s.policy == null;
    nameField.hidden = s.policy != null;
    const open = preview.querySelector("details")?.open;
    preview.replaceChildren(...(done && building() ? [el("ul", {}, inWords(s.form, s.heads.logs).map((t) => el("li", {}, t))),
      ...unchecked(),
      el("details", { open: Boolean(open) }, el("summary", {}, "Show as a policy file"), el("pre", {}, toToml(s.form, s.heads.logs)))] : []));
  }

  const nameBox = el("input", { type: "text", maxlength: 200, oninput: () => { s.form.name = nameBox.value; refresh(); } });
  const nameField = field("eval-name", "Name", nameBox, "So that others recognise it, for example “Offer model, March”.");

  go.addEventListener("click", async () => {
    if (go.getAttribute("aria-disabled") === "true") return;
    const words = building() ? inWords(s.form, s.heads.logs) : null;
    const answer = await confirmDialog({ title: "Evaluate with these rules?", confirm: "Evaluate", body: [
      words ? el("ul", {}, words.map((t) => el("li", {}, t))) : `Rules: ${s.policyName}.`,
      ...(words ? unchecked() : []),
      "The first result fixes these rules for this log. Changing them later on the same log leads to no approval, because rules " +
      "chosen after seeing a result prove nothing."] });
    if (answer == null) return;
    await busy(go, problem, async () => {
      go.textContent = "Uploading…";
      try {
        const data = new FormData();
        data.set("logs", s.files.logs);
        data.set("candidate", s.files.candidate);
        if (s.files.recent) data.set("recent", s.files.recent);
        data.set("policy", new Blob([building() ? toToml(s.form, s.heads.logs) : s.policy], { type: "application/toml" }), "policy.toml");
        data.set("project", s.project);
        const made = await ctx.api("/api/evaluations", { method: "POST", form: data });
        location.hash = reportHref(made.id);
      } finally {
        go.textContent = "Evaluate";
      }
    });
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
    section("Your files", null, files),
    rules,
    el("section", { class: "card stack" }, el("h2", {}, "Check and start"),
      el("div", { class: "columns" }, nameField, field("new-project", "Project", project)),
      issues, preview, problem, el("div", {}, go)),
    el("details", { class: "card" }, el("summary", {}, "No files yet? Try simulated data"), el("div", { class: "stack" }, demoProblem, demos)));
  draw();
}

const nameOf = (file) => (file ? file.name.replace(/\.[^.]+$/, "").replaceAll(/[_-]+/g, " ") : "");
const size = (bytes) => (bytes < 1e6 ? `${Math.max(1, Math.round(bytes / 1e3))} KB` : `${(bytes / 1e6).toFixed(1)} MB`);
