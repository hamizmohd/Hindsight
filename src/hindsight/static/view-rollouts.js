import { query } from "./api.js";
import { el, empty, errorBox, pageHead, select, skeleton } from "./dom.js";
import { rolloutList } from "./shared.js";

export async function rolloutsView(ctx) {
  const projects = await ctx.api("/api/projects");
  const results = el("div", { class: "stack" }, skeleton());
  const filters = { state: ctx.params.get("state") ?? "", project: ctx.params.get("project") ?? "" };
  const said = el("p", { class: "sr", role: "status" });
  let request = 0;

  async function load() {
    const mine = ++request;
    try {
      const rows = await ctx.api(`/api/rollouts${query({ ...filters, limit: 200 })}`);
      if (mine !== request) return;
      said.textContent = `${rows.length} rollouts shown`;
      results.replaceChildren(rows.length ? rolloutList(rows, projects)
        : filters.state || filters.project ? empty("No matches", "No rollout fits this filter.")
          : empty("No rollouts", "A rollout starts from the report of an approved evaluation.",
            el("a", { class: "button", href: "#/evaluations?verdict=approve" }, "See approved evaluations")));
    } catch (e) {
      if (!e.stale && mine === request) results.replaceChildren(errorBox(e.message, load));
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
        ["completed", "Completed"], ["aborted", "Aborted"]]),
      projects.length > 1 ? pick("project", "Project", [["", "All projects"], ...projects.map((p) => [p.slug, p.name])]) : null),
    said, results);
  await load();
}
