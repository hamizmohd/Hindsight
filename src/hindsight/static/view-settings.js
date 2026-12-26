import { id } from "./api.js";
import { busy, confirmDialog, el, empty, facts, field, pageHead, section, select, status, table, toast, when } from "./dom.js";
import { count, dateTime } from "./format.js";
import { policyHref } from "./shared.js";

export async function settingsView(ctx) {
  const { me } = ctx;
  const admin = ctx.can("admin");
  const [projects, policies, keys, alerts, people, way] = await Promise.all([
    ctx.api("/api/projects"), ctx.api("/api/policies"), admin ? ctx.api("/api/keys") : [], admin ? ctx.api("/api/alerts") : null,
    admin ? ctx.api("/api/people") : [], ctx.api("/auth/options"),
  ]);
  ctx.main.replaceChildren(
    pageHead("Settings"),
    section("Your access", me.auth_required
      ? "Viewers read. Submitters also evaluate and run rollouts. Admins also manage projects, keys and alerts."
      : "No access token is configured, so requests from this computer act as local admin.",
    facts([["Name", me.name], ["Role", me.role]])),
    ...(alerts ? [alertSection(ctx, alerts)] : []),
    policySection(policies, projects),
    projectSection(ctx, projects, admin),
    ...(admin && (way.account || people.length) ? [peopleSection(ctx, people)] : []),
    admin ? keySection(ctx, keys) : section("Access keys", null,
      el("p", { class: "muted" }, "Only admins can see and manage access keys.")));
}

function alertSection(ctx, initial) {
  const host = el("div", { class: "stack" }), problem = el("div");
  const draw = (a) => {
    if (!a.configured) {
      host.replaceChildren(status("warn", "Alerts are off"), el("p", {}, "Set the address of a webhook, then restart the server. " +
        "You are told when a model is rolled back, blocked or approved, or when a traffic split is wrong."),
      el("pre", {}, "HINDSIGHT_WEBHOOK_URL=https://…\nHINDSIGHT_WEBHOOK_SECRET=…   (optional, signs every message)"));
      return;
    }
    const test = el("button", { type: "button", class: "button" }, "Send a test alert");
    test.addEventListener("click", () => busy(test, problem, async () => {
      draw(await ctx.api("/api/alerts/test", { method: "POST" }));
      host.querySelector("button")?.focus();
      toast("Test alert sent.");
    }));
    host.replaceChildren(a.last_error ? status("bad", `The last alert did not arrive: ${a.last_error}`) : status("good", `Alerts go to ${a.host}`),
      el("p", { class: "sub" }, a.elsewhere ? "Another server sends them at the moment. This one takes over if it stops." : a.last_sent ? "Last sent " : "Nothing sent since the server started.", a.last_sent && !a.elsewhere ? when(a.last_sent) : null),
      el("div", {}, test));
  };
  draw(initial);
  return section("Alerts", null, host, problem);
}

const policySection = (policies, projects) => section("Saved policies", "Release rules kept under a name. Every change becomes a new version.",
  policies.length ? table("Saved policies", [{ label: "Policy", row: true }, { label: "Project" }, { label: "Version", num: true }, { label: "Last change" }, { label: "By" }],
    policies.map((p) => [el("a", { href: policyHref(p) }, p.name), projects.find((x) => x.slug === p.project)?.name ?? p.project, p.version,
      el("span", {}, when(p.created_at), p.note ? `: ${p.note}` : ""), p.actor]), { stack: true })
    : empty("No saved policies", "Save the rules of an evaluation from its Record tab, or while you set up a new one."));

function projectSection(ctx, initial, admin) {
  const list = el("div"), problem = el("div");
  const words = (n) => (n ? `${n} other ${n === 1 ? "person" : "people"}` : "None");
  const needed = (p) => {
    if (!admin) return words(p.approvals_needed);
    const pick = select([0, 1, 2, 3, 4, 5].map((n) => [String(n), words(n)]), String(p.approvals_needed));
    pick.setAttribute("aria-label", `Approvals needed in ${p.name}`);
    pick.addEventListener("change", () => busy(pick, problem, async () => {
      try {
        await ctx.api(`/api/projects/${id(p.slug)}`, { method: "PATCH", json: { approvals_needed: Number(pick.value) } });
        p.approvals_needed = Number(pick.value);
        toast(`Saved for ${p.name}.`);
      } finally {
        pick.value = String(p.approvals_needed); // never show a setting that was refused
      }
    }));
    return pick;
  };
  const about = "Approvals needed: how many people besides the submitter must agree before a model's rollout can start.";
  const draw = (projects) => list.replaceChildren(table("Projects",
    [{ label: "Project", row: true }, { label: "Short name" }, { label: "Evaluations", num: true },
      { label: "Approved", num: true }, { label: "Blocked", num: true }, { label: "Not enough evidence", num: true },
      { label: "Approvals needed" }, { label: "Created" }],
    projects.map((p) => [el("a", { href: `#/evaluations?project=${id(p.slug)}` }, p.name), p.slug,
      count(p.evaluations), count(p.approved), count(p.blocked), count(p.refused), needed(p), dateTime(p.created_at)]),
    { stack: true }));
  draw(initial);
  if (!admin) return section("Projects", about, list);

  const slug = el("input", { type: "text", required: true, maxlength: 63, pattern: "[a-z0-9][a-z0-9\\-]*",
    autocomplete: "off" });
  const name = el("input", { type: "text", required: true, maxlength: 100, autocomplete: "off" });
  const add = el("button", { class: "button" }, "Add project");
  const form = el("form", { class: "filters wrap rule" },
    field("project-name", "Name", name), field("project-slug", "Short name for addresses", slug), add);
  let typed = false;
  slug.addEventListener("input", () => { typed = slug.value !== ""; });
  name.addEventListener("input", () => {
    if (!typed) slug.value = name.value.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 63);
  });
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    busy(add, problem, async () => {
      await ctx.api("/api/projects", { method: "POST", json: { slug: slug.value, name: name.value.trim() } });
      toast(`Project ${name.value.trim()} added.`);
      form.reset();
      typed = false;
      draw(await ctx.api("/api/projects"));
    });
  });
  return section("Projects", about, problem, list, form);
}

function peopleSection(ctx, initial) {
  const list = el("div"), problem = el("div");
  const change = (p, block) => {
    const button = el("button", { type: "button", class: "button small", "aria-label": `${block ? "Block" : "Allow"} ${p.name}` }, block ? "Block" : "Allow");
    button.addEventListener("click", async () => {
      if (block && await confirmDialog({ title: `Block ${p.name}?`,
        body: "This person is signed out at once and cannot sign in again until you allow it.", confirm: "Block", danger: true }) == null) return;
      await busy(button, problem, async () => {
        await ctx.api(`/api/people/${id(p.id)}/${block ? "block" : "allow"}`, { method: "POST" });
        draw(await ctx.api("/api/people"));
      });
    });
    return button;
  };
  const draw = (people) => list.replaceChildren(people.length
    ? table("People", [{ label: "Name", row: true }, { label: "State" }, { label: "Role" }, { label: "First sign-in" }, { label: "Access" }],
      people.map((p) => [p.name, p.blocked_at ? status("bad", "Blocked") : status(p.sessions ? "good" : "neutral", p.sessions ? "Signed in" : "Signed out"),
        p.role ?? "None now", dateTime(p.created_at), change(p, !p.blocked_at)]), { stack: true })
    : empty("Nobody has signed in yet", "People appear here after their first sign-in with a company account."));
  draw(initial);
  return section("People", "Everyone who has signed in with a company account. The role comes from the company's groups at each sign-in.", problem, list);
}

function keySection(ctx, initial) {
  const list = el("div");
  const problem = el("div");
  const reveal = el("div");

  const reload = async () => draw(await ctx.api("/api/keys"));
  const draw = (keys) => {
    list.replaceChildren(keys.length
      ? table("Access keys", [{ label: "Name", row: true }, { label: "Key id" }, { label: "Role" },
        { label: "Created" }, { label: "State" }],
      keys.map((k) => {
        if (k.revoked_at || k.revoked) return [k.name, k.id, k.role, dateTime(k.created_at), status("neutral", "Revoked")];
        const revoke = el("button", { type: "button", class: "button small",
          "aria-label": `Revoke key ${k.name}` }, "Revoke");
        revoke.addEventListener("click", async () => {
          const answer = await confirmDialog({ title: `Revoke ${k.name}?`,
            body: "Anything using this key loses access at once. This cannot be undone.",
            confirm: "Revoke key", danger: true });
          if (answer == null) return;
          await busy(revoke, problem, async () => {
            await ctx.api(`/api/keys/${id(k.id)}`, { method: "DELETE" });
            reveal.replaceChildren();
            await reload();
            nameBox.focus();
          });
        });
        return [k.name, k.id, k.role, dateTime(k.created_at), revoke];
      }), { stack: true })
      : empty("No access keys", "Create one for each person or pipeline that needs access."));
  };

  const nameBox = el("input", { type: "text", required: true, maxlength: 100, autocomplete: "off" });
  const role = select([["viewer", "Viewer"], ["router", "Router"], ["submitter", "Submitter"], ["admin", "Admin"]], "viewer");
  const create = el("button", { class: "button" }, "Create key");
  const form = el("form", { class: "filters wrap rule" },
    field("key-name", "Key name", nameBox), field("key-role", "Role", role), create);
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    busy(create, problem, async () => {
      const made = await ctx.api("/api/keys", { method: "POST",
        json: { name: nameBox.value.trim(), role: role.value } });
      form.reset();
      showSecret(made.secret);
      await reload();
    });
  });

  function showSecret(secret) {
    const box = el("input", { type: "text", readonly: true, spellcheck: "false" });
    box.value = secret;
    const copied = el("span", { role: "status" });
    const copy = el("button", { type: "button", class: "button primary" }, "Copy");
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(secret);
        copied.textContent = "Copied.";
      } catch {
        box.select(); // no clipboard outside a secure context
        copied.textContent = "Press Ctrl+C to copy the selected key.";
      }
    });
    const hide = el("button", { type: "button", class: "button",
      onclick: () => { reveal.replaceChildren(); nameBox.focus(); } }, "Done, hide it");
    reveal.replaceChildren(el("div", { class: "secret" },
      field("key-secret", "New access key", box, "Copy it now. It is not shown again."),
      el("div", { class: "actions" }, copy, hide, copied)));
    box.focus();
  }

  draw(initial);
  return section("Access keys", null, reveal, list, form, problem);
}
