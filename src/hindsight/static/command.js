// Search and jump anywhere with Ctrl K, or the Search button.

import { query } from "./api.js";
import { ago, counted } from "./format.js";
import { el, stateWord, verdictWord } from "./dom.js";
import { policyHref, reportHref, rolloutHref } from "./shared.js";

export function openCommand(ctx) {
  if (document.querySelector("dialog[open]")) return;
  const places = [
    ...(ctx.can("submitter") ? [["New evaluation", "#/new", "Judge a model"], ["Take the tour", "#/tour", "Learn"]] : []),
    ["Overview", "#/", "Go to"], ["Evaluations", "#/evaluations", "Go to"], ["Rollouts", "#/rollouts", "Go to"],
    ["Audit", "#/audit", "Go to"], ["Settings", "#/settings", "Go to", "projects access keys alerts policies"],
    ["Approved evaluations", "#/evaluations?verdict=approve", "Go to"], ["Blocked evaluations", "#/evaluations?verdict=block", "Go to"],
    ["Rolled back rollouts", "#/rollouts?state=rolled_back", "Go to"], ["Running rollouts", "#/rollouts?state=running", "Go to"],
  ];
  const input = el("input", { type: "text", role: "combobox", "aria-expanded": "true", "aria-controls": "command-list",
    "aria-autocomplete": "list", "aria-label": "Search evaluations and rollouts, or go to a page", placeholder: "Search evaluations and rollouts, or go to a page",
    autocomplete: "off", spellcheck: "false" });
  const list = el("ul", { id: "command-list", role: "listbox", "aria-label": "Results" });
  const said = el("p", { class: "sr", role: "status" });
  const dialog = el("dialog", { class: "command", "aria-label": "Search and commands" }, input, list, said);
  const policies = ctx.api("/api/policies").catch(() => []);
  const rollouts = ctx.api("/api/rollouts?limit=200").catch(() => []); // once per search box, then filtered here
  let options = [], at = 0, timer = 0, request = 0;

  const mark = (i) => {
    at = Math.max(0, Math.min(i, options.length - 1));
    [...list.children].forEach((li, n) => li.setAttribute("aria-selected", String(n === at)));
    if (options.length) input.setAttribute("aria-activedescendant", `command-${at}`);
    else input.removeAttribute("aria-activedescendant");
    list.children[at]?.scrollIntoView({ block: "nearest" });
  };
  const choose = (i) => {
    if (!options[i]) return;
    dialog.close();
    location.hash = options[i][1];
  };
  const show = (found, searching = false) => {
    const none = searching ? "Searching…" : "Nothing found";
    options = found;
    said.textContent = found.length ? counted(found.length, "result") : searching ? "" : none;
    list.replaceChildren(...(found.length ? found.map(([label, , note], i) => el("li", { role: "option", id: `command-${i}`,
      onclick: () => choose(i), onpointermove: () => at !== i && mark(i) }, el("span", {}, label), el("span", { class: "sub" }, note)))
      : [el("li", { role: "presentation" }, none)]));
    mark(0);
  };
  const search = () => {
    const text = input.value.trim(), mine = ++request;
    const matching = places.filter(([label, , , more = ""]) => `${label} ${more}`.toLowerCase().includes(text.toLowerCase()));
    if (!text) return show(places);
    show(matching, true);
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const [runs, live, saved] = await Promise.all([ctx.api(`/api/evaluations${query({ q: text, limit: 6 })}`).catch(() => []), rollouts, policies]);
      const word = (r) => stateWord(r.state), wanted = text.toLowerCase();
      const found = live.filter((r) => `${r.name} ${r.id} ${word(r)}`.toLowerCase().includes(wanted)).slice(0, 4);
      if (mine !== request || !dialog.open) return;
      show([...matching, ...saved.filter((p) => p.name.includes(wanted)).slice(0, 3).map((p) => [p.name, policyHref(p), `Policy, version ${p.version}`]),
        ...found.map((r) => [r.name, rolloutHref(r.id), `Rollout ${r.id.slice(0, 8)}: ${word(r)}, ${ago(r.updated_at)}`]), ...runs.map((r) => [r.name, reportHref(r.id),
        `${r.id.slice(0, 8)}: ${r.status === "done" ? verdictWord(r.verdict) : r.status === "running" ? "Running" : "Error"}, ${ago(r.created_at)}`])]);
    }, 120);
    return undefined;
  };
  input.addEventListener("input", search);
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      mark(at + (e.key === "ArrowDown" ? 1 : -1));
    } else if (e.key === "Enter") {
      e.preventDefault();
      choose(at);
    }
  });
  dialog.addEventListener("click", (e) => { if (e.target === dialog) dialog.close(); });
  dialog.addEventListener("close", () => { clearTimeout(timer); dialog.remove(); });
  document.body.append(dialog);
  dialog.showModal();
  show(places);
  input.focus();
}
