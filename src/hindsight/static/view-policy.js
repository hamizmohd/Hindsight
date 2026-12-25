// One saved policy: its versions, and what each of them changed.

import { id } from "./api.js";
import { busy, crumbs, el, field, pageHead, section, select, status, table, toast, when } from "./dom.js";
import { counted } from "./format.js";
import { policyHref } from "./shared.js";

const EFFECT = { stricter: ["good", "Stricter"], looser: ["warn", "Easier to approve"], other: ["neutral", "Different"] };

export const changeTable = (found) => (found.length
  ? table("What changed", [{ label: "Setting", row: true }, { label: "Before" }, { label: "After" }, { label: "Effect" }],
    found.map((c) => [c.what, c.old, c.new, status(...EFFECT[c.effect])]), { stack: true })
  : el("p", { class: "muted" }, "Both ask for the same."));

/** One sentence: how many settings changed, and in which direction. */
function summary(found) {
  const easier = found.filter((c) => c.effect === "looser").length;
  const which = found.length === 1 ? "which makes" : `${easier} of them ${easier === 1 ? "makes" : "make"}`;
  return status(easier ? "warn" : "neutral", `${counted(found.length, "change")}${easier ? `, ${which} approval easier` : ""}`);
}

export async function policyView(ctx) {
  const [, project, name] = ctx.parts;
  const path = `/api/policies/${id(project)}/${id(name)}`;
  const versions = await ctx.api(path), [newest] = versions;

  const row = (v, i) => el("li", { class: "stack tight" },
    el("div", { class: "row-between" }, el("div", {}, el("h3", {}, `Version ${v.version}`),
      el("p", { class: "sub" }, `Saved by ${v.actor} `, when(v.created_at))),
    ctx.can("submitter") ? el("a", { class: "button small", href: `#/new?policy=${id(`${project}/${name}/${v.version}`)}`,
      "aria-label": `Judge a model with version ${v.version}` }, "Judge a model with it") : null),
    v.note ? el("p", {}, v.note) : null,
    v.version === 1 ? el("p", { class: "muted" }, "The first version.")
      : el("details", { open: i === 0 }, el("summary", {}, summary(v.changes)), changeTable(v.changes)),
    el("details", {}, el("summary", {}, "Policy file"), el("pre", {}, v.policy_toml)));

  ctx.main.replaceChildren(crumbs("#/settings", "Settings"),
    pageHead(name, `Saved policy in project ${project}. A version never changes; new rules become the next one.`),
    ...(versions.length > 2 ? [compare(ctx, path, versions)] : []),
    section("Versions", null, el("ul", { class: "versions" }, versions.map(row))),
    ...(ctx.can("submitter") ? [edit(ctx, project, name, newest)] : []));
}

function compare(ctx, path, versions) {
  const options = versions.map((v) => [String(v.version), `Version ${v.version}`]);
  const old = select(options, String(versions.at(-1).version)), now = select(options, String(versions[0].version));
  const result = el("div", { role: "status" }), problem = el("div");
  let asked = 0;
  const show = async () => {
    const mine = ++asked; // a slow answer must not replace a newer one
    try {
      const found = await ctx.api(`${path}/changes?old=${old.value}&new=${now.value}`);
      if (mine === asked) { result.replaceChildren(changeTable(found)); problem.replaceChildren(); }
    } catch (e) {
      if (!e.stale && mine === asked) problem.replaceChildren(status("bad", e.message));
    }
  };
  for (const box of [old, now]) box.addEventListener("change", show);
  void show();
  return section("Compare two versions", null, el("div", { class: "filters wrap" }, field("compare-old", "From", old), field("compare-new", "To", now)),
    problem, result);
}

function edit(ctx, project, name, newest) {
  const text = el("textarea", { rows: 18, spellcheck: "false", required: true }, newest.policy_toml);
  const note = el("input", { type: "text", maxlength: 200, autocomplete: "off" });
  const save = el("button", { class: "button primary" }, "Save as next version"), problem = el("div");
  const form = el("form", { class: "form" }, field("policy-text", "Rules", text), field("policy-note", "Why it changed (optional)", note), problem, el("div", {}, save));
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    busy(save, problem, async () => {
      const made = await ctx.api("/api/policies", { method: "POST", json: { project, name, policy: text.value, note: note.value } });
      ctx.reload();
      toast(`Version ${made.version} saved.`);
    });
  });
  return el("details", { class: "card" }, el("summary", {}, "Change the rules"), form);
}

/** A small form that saves rules under a name. `rules()` returns the policy file, `project()` its project. */
export function saveForm(ctx, { project, rules }) {
  const name = el("input", { type: "text", required: true, maxlength: 63, pattern: "[a-z0-9][a-z0-9\\-]*", autocomplete: "off", list: "policy-names" });
  const note = el("input", { type: "text", maxlength: 200, autocomplete: "off" });
  const names = el("datalist", { id: "policy-names" });
  const save = el("button", { class: "button" }, "Save"), problem = el("div");
  const form = el("form", { class: "form" }, field("save-name", "Policy name", name, "Small letters, digits and “-”. A name that exists gets its next version."),
    field("save-note", "Why it changed (optional)", note), names, problem, el("div", {}, save));
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    busy(save, problem, async () => {
      const made = await ctx.api("/api/policies", { method: "POST", json: { project: project(), name: name.value, policy: rules(), note: note.value } });
      toast(`Saved as ${made.name}, version ${made.version}.`);
      problem.replaceChildren(el("p", {}, el("a", { href: policyHref(made) }, `Open ${made.name}, version ${made.version}`)));
      form.reset();
    });
  });
  const box = el("details", { "data-key": "save-policy" }, el("summary", {}, "Save these rules for later"), form);
  box.addEventListener("toggle", async () => {
    if (!box.open) return;
    const saved = await ctx.api(`/api/policies?project=${id(project())}`).catch(() => []);
    names.replaceChildren(...saved.map((p) => el("option", { value: p.name })));
  });
  return box;
}
