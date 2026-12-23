// The steps between a messy file and the form: what the file holds, and what each column becomes.

import { busy, el, errorBox, field, loading, select, status, table } from "./dom.js";
import { count, counted } from "./format.js";
import { chanceName, firstChoices, inGroup, obstacle, recipe, stem } from "./prepare.js";

const KINDS = { whole: "Whole numbers", number: "Numbers", text: "Text", empty: "Empty" };
const SHOWN = 200; // columns; more would make the page slow, and nobody reads them
export const ACCEPT = [".csv", ".tsv", ".txt", ".json", ".jsonl", ".ndjson", ".log", ".parquet", ".db", ".sqlite", ".sqlite3", ".gz", ".bz2", ".zst"].join(",");

/** `done(file, note)` gets the clean file; `cancel()` drops the messy one. */
export function preparePanel(ctx, { kind, files, done, cancel }) {
  const host = el("div", { class: "prepare stack", role: "group", "aria-label": "Prepare this file", "data-key": `prepare-${kind}` });
  const reading = { encoding: "utf-8" };
  const send = (path, how, options) => {
    const data = new FormData();
    for (const f of files) data.append("files", f);
    data.set("how", JSON.stringify(how));
    return ctx.api(path, { method: "POST", form: data, ...options });
  };
  const give = () => el("button", { type: "button", class: "button", onclick: cancel }, "Cancel");

  async function look() {
    host.replaceChildren(loading("Reading the file…"));
    try {
      const seen = await send("/api/import/inspect", reading);
      if (seen.tables.length) pickTable(seen.tables);
      else show(seen);
    } catch (e) {
      if (!e.stale) failed(e.message);
    }
  }

  function failed(message) {
    const pick = select([["utf-8", "UTF-8 (usual)"], ["windows-1252", "Western European (Windows)"], ["utf-16", "UTF-16"]], reading.encoding);
    pick.addEventListener("change", () => { reading.encoding = pick.value; look(); });
    host.replaceChildren(errorBox(message), field(`encoding-${kind}`, "Text encoding", pick, "Try another one if letters such as é or ü are the problem."),
      el("div", { class: "actions" }, el("button", { type: "button", class: "button", onclick: look }, "Try again"), give()));
  }

  function pickTable(tables) {
    const pick = select([["", "Choose a table"], ...tables.map((t) => [t, t])], "");
    pick.addEventListener("change", () => { if (pick.value) { reading.table = pick.value; look(); } });
    host.replaceChildren(field(`table-${kind}`, "Which table holds the log?", pick), el("div", {}, give()));
    pick.focus();
  }

  function show(seen) {
    const choices = firstChoices(seen, kind), problem = el("div"), issue = el("p", { class: "muted", role: "status" });
    const go = el("button", { type: "button", class: "button primary" }, "Prepare this file"), columns = el("div");
    const refresh = () => {
      const why = obstacle(seen, choices);
      if (issue.textContent !== (why ?? "")) issue.textContent = why ?? "";
      go.setAttribute("aria-disabled", String(Boolean(why)));
    };
    const draw = () => {
      columns.replaceChildren(table("Columns", [{ label: "Column", row: true }, { label: "Holds" }, { label: "Becomes" }, { label: "New name" }],
        seen.columns.filter((c) => !inGroup(choices.group, c.name)).slice(0, SHOWN).map((c) => row(c)), { stack: true }));
      refresh();
    };
    const row = (c) => {
      const mine = choices.columns[c.name];
      const name = el("input", { type: "text", maxlength: 200, autocomplete: "off", spellcheck: "false", "aria-label": `New name for ${c.name}`,
        oninput: () => { mine.name = name.value; refresh(); } });
      name.value = mine.name;
      name.disabled = mine.use === "drop";
      const use = select([["keep", "Unchanged"], ...(c.yes_no ? [["yes_no", "1 for yes, 0 for no"]] : []),
        ...(c.kind === "text" && c.values ? [["one_hot", `One 0/1 column per value (${c.values})`]] : []),
        ...(kind === "candidate" && c.chance ? [["chance", "Probability of an action"]] : []), ["drop", "Leave out"]], mine.use, { "aria-label": `What ${c.name} becomes` });
      use.addEventListener("change", () => {
        if (use.value === "chance") mine.name = chanceName(c.name);
        else if (mine.use === "chance") mine.name = c.name;
        mine.use = use.value;
        name.value = mine.name;
        name.disabled = mine.use === "drop";
        refresh();
      });
      return [c.name, el("div", {}, KINDS[c.kind], el("div", { class: "sub example" }, c.examples.length ? `such as ${c.examples.map((v) => (c.kind === "number" && v.length > 8 ? String(Number(Number(v).toPrecision(4))) : v)).join(", ")}` : "nothing",
        c.missing ? `; ${count(c.missing)} missing` : "")), use, name];
    };

    const left = Object.entries(seen.skipped);
    const bad = el("input", { type: "checkbox", onchange: () => { choices.skipBad = bad.checked; refresh(); } });
    const group = seen.probabilities.length && kind === "candidate"
      ? select([["", "None of these"], ...seen.probabilities.map((g) => [g, `Inside “${g}”`])], choices.group) : null;
    group?.addEventListener("change", () => { choices.group = group.value; draw(); });
    const sort = select([["", "Keep the order of the file"], ...seen.columns.map((c) => [c.name, c.name])], "");
    sort.addEventListener("change", () => { choices.sort = sort.value; });

    go.addEventListener("click", () => {
      if (go.getAttribute("aria-disabled") === "true") return;
      busy(go, problem, async () => {
        go.textContent = "Preparing…";
        try {
          if (choices.sort && choices.columns[choices.sort].use === "drop") throw new Error(`Keep the column “${choices.sort}”, because it gives the order.`);
          const blob = await send("/api/import", { ...reading, ...recipe(seen, choices) }, { blob: true });
          const from = files.length > 1 ? `${files.length} files` : files[0].name;
          const out = seen.damaged ? `, without ${counted(seen.damaged, "unreadable line")}` : "";
          done(new File([blob], `${stem(files[0].name)}.csv`, { type: "text/csv" }), `Prepared from ${from}: ${counted(seen.rows, "row")}${out}.`);
        } finally {
          go.textContent = "Prepare this file";
        }
      });
    });

    host.replaceChildren(...[
      status("good", `${counted(seen.rows, "row")} and ${counted(seen.columns.length, "column")} found`),
      left.length ? el("ul", {}, left.map(([why, n]) => el("li", {}, `Cannot be used: ${why} (${count(n)})`))) : null,
      seen.damaged ? el("label", { class: "tick-label" }, bad, el("span", {}, `Leave out the ${counted(seen.damaged, "line")} that cannot be read`)) : null,
      group ? field(`group-${kind}`, "Where are the new model's probabilities?", group, "Each part becomes one column, such as p_a and p_b. An action missing from a row counts as probability 0.") : null,
      columns, seen.columns.length > SHOWN ? el("p", { class: "muted" }, `The other ${count(seen.columns.length - SHOWN)} columns stay unchanged.`) : null,
      kind === "logs" ? field(`sort-${kind}`, "Put the rows in order of", sort, "Choose the time of the decision if there is one. Dates must look like 2026-12-31.") : null,
      issue, problem, el("div", { class: "actions" }, go, give()),
    ].filter(Boolean));
    draw();
  }

  void look();
  return host;
}
