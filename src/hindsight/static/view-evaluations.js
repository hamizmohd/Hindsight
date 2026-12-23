import { query } from "./api.js";
import { el, empty, errorBox, pageHead, select, skeleton, swap } from "./dom.js";
import { counted, dateTime } from "./format.js";
import { evaluationList } from "./shared.js";

const PAGE = 25;

export async function evaluationsView(ctx) {
  const projects = await ctx.api("/api/projects");
  const filters = { project: ctx.params.get("project") ?? "", verdict: ctx.params.get("verdict") ?? "",
    q: ctx.params.get("q") ?? "" };
  let shown = "", rows = [], more = false, request = 0, timer = 0, picking = false;
  const chosen = new Map(); // id -> name, kept while filters change
  ctx.cleanup(() => clearTimeout(timer));

  const results = el("div", { class: "stack" });
  const announce = el("p", { class: "sr", role: "status" });
  const picked = el("p", { role: "status" });
  const go = el("button", { type: "button", class: "button primary small" }, "Compare");
  go.addEventListener("click", () => {
    if (chosen.size !== 2) return;
    const [a, b] = [...chosen.keys()].map(encodeURIComponent);
    location.hash = `#/compare/${a}/${b}`;
  });
  const bar = el("div", { class: "bar", hidden: true, role: "group", "aria-label": "Comparison" }, picked,
    el("button", { type: "button", class: "button small", onclick: () => pick(false) }, "Cancel"), go);
  const start = el("button", { type: "button", class: "button", onclick: () => pick(true) }, "Compare two");

  function pick(on) {
    picking = on;
    if (!on) chosen.clear();
    results.classList.toggle("picking", on);
    bar.hidden = !on;
    start.hidden = on;
    for (const box of results.querySelectorAll("input[type=checkbox]")) box.checked = chosen.has(box.value);
    sync();
    (on ? results.querySelector("input[type=checkbox]:not(:disabled)") : start)?.focus();
  }
  function sync() {
    picked.textContent = chosen.size ? `${chosen.size} of 2: ${[...chosen.values()].join(", ")}` : "Choose two evaluations.";
    go.setAttribute("aria-disabled", String(chosen.size !== 2));
    for (const box of results.querySelectorAll("input[type=checkbox]")) {
      box.disabled = box.dataset.done !== "true" || (chosen.size === 2 && !box.checked);
    }
  }
  const checkbox = (r) => {
    const box = el("input", { type: "checkbox", value: r.id, "data-done": String(r.status === "done"), "data-key": `pick-${r.id}`,
      "aria-label": `Compare ${r.name}, ${dateTime(r.created_at)}` });
    box.checked = chosen.has(r.id);
    box.addEventListener("change", () => {
      if (box.checked) chosen.set(r.id, r.name);
      else chosen.delete(r.id);
      sync();
    });
    return el("label", { class: "pick-box" }, box);
  };

  const draw = () => {
    if (!rows.length) {
      const filtered = filters.project || filters.verdict || filters.q;
      results.replaceChildren(filtered
        ? empty("No matches", "No evaluation fits this search.")
        : empty("No evaluations yet", "Take the tour to see how it works, or judge your own model.",
          ...(ctx.can("submitter") ? [el("a", { class: "button primary", href: "#/tour" }, "Take the tour"),
            el("a", { class: "button", href: "#/new" }, "New evaluation")] : [])));
    } else {
      const older = el("button", { type: "button", class: "button", "data-key": "older" }, "Load older");
      older.addEventListener("click", () => load(true));
      swap(results, evaluationList(rows, { projects, extra: checkbox }), more ? el("div", {}, older) : null);
    }
    announce.textContent = more ? `${rows.length} or more evaluations, newest first.` : `${counted(rows.length, "evaluation")}, newest first.`;
    start.hidden = picking || rows.filter((r) => r.status === "done").length < 2;
    sync();
  };

  async function load(next) {
    const mine = ++request, key = query(filters);
    const older = next && key === shown; // a filter may have changed since this button was drawn
    if (!older && !rows.length) results.replaceChildren(skeleton());
    const before = older ? rows.at(-1)?.seq : undefined;
    try {
      const page = await ctx.api(`/api/evaluations${query({ ...filters, limit: PAGE, before })}`);
      if (mine !== request) return;
      const had = older ? rows.length : 0;
      rows = older ? [...rows, ...page] : page;
      more = page.length === PAGE;
      shown = key;
      draw();
      if (older) results.querySelectorAll(".item")[had]?.querySelector("a")?.focus();
    } catch (e) {
      if (!e.stale && mine === request) results.replaceChildren(errorBox(e.message, () => load(older)));
    }
  }

  /** Runs that were still being judged when this list was drawn get their answer without a reload. */
  async function refresh() {
    const mine = request, key = shown;
    if (key !== query(filters) || !rows.some((r) => r.status === "running")) return;
    const page = await ctx.api(`/api/evaluations${query({ ...filters, limit: Math.min(200, Math.max(PAGE, rows.length)) })}`);
    if (mine !== request || document.querySelector("dialog[open]")) return;
    const fresh = new Map(page.map((r) => [r.id, r]));
    if (!rows.some((r) => fresh.has(r.id) && fresh.get(r.id).status !== r.status)) return;
    rows = rows.map((r) => fresh.get(r.id) ?? r);
    draw();
  }

  const change = (key, value) => {
    filters[key] = value;
    history.replaceState(null, "", `#/evaluations${query(filters)}`);
    load(false);
  };
  const project = select([["", "All projects"], ...projects.map((p) => [p.slug, p.name])], filters.project,
    { "aria-label": "Project" });
  project.addEventListener("change", () => change("project", project.value));
  const verdictBox = select([["", "All verdicts"], ["approve", "Approved"], ["block", "Blocked"],
    ["insufficient_evidence", "Not enough evidence"]], filters.verdict, { "aria-label": "Verdict", id: "filter-verdict" });
  verdictBox.addEventListener("change", () => change("verdict", verdictBox.value));
  const search = el("input", { type: "search", maxlength: 200, placeholder: "Name or id",
    "aria-label": "Search by name or id", id: "filter-text" });
  search.value = filters.q;
  search.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(() => change("q", search.value.trim()), 200);
  });

  const several = projects.length > 1 || filters.project;
  ctx.main.replaceChildren(announce, pageHead("Evaluations", null, start),
    el("form", { class: `filters${several ? " wrap" : ""}`, role: "search", onsubmit: (e) => e.preventDefault() },
      el("div", { class: "field" }, search), el("div", { class: "field" }, verdictBox),
      several ? el("div", { class: "field" }, project) : null),
    results, bar);
  await load(false);
  ctx.poll(refresh, 3000);
}
