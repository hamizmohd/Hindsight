import { query } from "./api.js";
import { el, empty, errorBox, pageHead, select, skeleton } from "./dom.js";
import { counted } from "./format.js";
import { rolloutList } from "./shared.js";

const PAGE = 50;

export async function rolloutsView(ctx) {
  const projects = await ctx.api("/api/projects");
  const results = el("div", { class: "stack" }, skeleton());
  const filters = { state: ctx.params.get("state") ?? "", project: ctx.params.get("project") ?? "" };
  const said = el("p", { class: "sr", role: "status" });
  let request = 0, rows = [];

  async function load(next = false) {
    const mine = ++request, had = next ? rows.length : 0;
    try {
      const page = await ctx.api(`/api/rollouts${query({ ...filters, limit: PAGE, offset: had })}`);
      if (mine !== request) return;
      const known = new Set(next ? rows.map((r) => r.id) : []); // one may have started since the last page
      rows = next ? [...rows, ...page.filter((r) => !known.has(r.id))] : page;
      said.textContent = `${counted(rows.length, "rollout")} shown`;
      const older = page.length === PAGE ? el("div", {}, el("button", { type: "button", class: "button", onclick: () => load(true) }, "Load older")) : "";
      results.replaceChildren(...(rows.length ? [rolloutList(rows, projects), older]
        : [filters.state || filters.project ? empty("No matches", "No rollout fits this filter.")
          : empty("No rollouts", "A rollout starts from the report of an approved evaluation.",
            el("a", { class: "button", href: "#/evaluations?verdict=approve" }, "See approved evaluations"))]));
      if (next) results.querySelectorAll(".item")[had]?.querySelector("a")?.focus();
    } catch (e) {
      if (!e.stale && mine === request) results.replaceChildren(errorBox(e.message, () => load(next)));
    }
  }
  const pick = (key, label, options) => {
    const box = select(options, filters[key], { "aria-label": label });
    box.addEventListener("change", () => {
      filters[key] = box.value;
      history.replaceState(null, "", `#/rollouts${query(filters)}`);
      load();
    });
    return el("div", { class: "field" }, box);
  };
  ctx.main.replaceChildren(pageHead("Rollouts", "Approved models meeting live traffic, one step at a time."),
    el("div", { class: "filters" },
      pick("state", "State", [["", "All states"], ["running", "Running"], ["rolled_back", "Rolled back"],
        ["completed", "Completed"], ["aborted", "Stopped"]]),
      projects.length > 1 ? pick("project", "Project", [["", "All projects"], ...projects.map((p) => [p.slug, p.name])]) : null),
    said, results);
  await load();
}
