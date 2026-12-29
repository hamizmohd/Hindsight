import { id } from "./api.js";
import { busy, confirmDialog, el, empty, facts, field, pageHead, section, select, status, table, toast, when } from "./dom.js";
import { count, dateTime } from "./format.js";
import { boundsText, policyHref } from "./shared.js";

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
    policySection(policies, projects, ctx.can("submitter")),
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

const policySection = (policies, projects, canSave) => section("Saved policies", "Release rules kept under a name. Every change becomes a new version.",
  policies.length ? table("Saved policies", [{ label: "Policy", row: true }, { label: "Project" }, { label: "Version", num: true }, { label: "Last change" }, { label: "By" }],
    policies.map((p) => [el("a", { href: policyHref(p) }, p.name), projects.find((x) => x.slug === p.project)?.name ?? p.project, p.version,
      el("span", {}, when(p.created_at), p.note ? `: ${p.note}` : ""), p.actor]), { stack: true })
    : empty("No saved policies", canSave
      ? "Save the rules of an evaluation from its Record tab, or while you set up a new one."
      : "You can read the rules used for each evaluation on its Record tab."));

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
  const about = "Approvals needed: how many people besides the submitter must agree before a model's rollout can start. " +
    "Limits for rollouts: how bold its plan may be. Approvers see them.";
  const limits = (p) => el("div", { class: "stack tight" }, el("span", { class: "sub" }, p.rollout_bounds ? `At most ${boundsText(p.rollout_bounds).replace(/^a first step of at most /, "a first step of ")}` : "Any plan"),
    admin ? el("div", {}, el("button", { type: "button", class: "button small", "aria-label": `Change the limits for rollouts in ${p.name}`,
      onclick: () => editBounds(p) }, "Change")) : null);
  const editor = el("div");
  const editBounds = (p) => {
    const b = p.rollout_bounds ?? { max_first_share: 0.05, min_units_per_stage: 500, max_alpha: 0.05, max_fallback_share: 0.05 };
    const number = (value, attrs) => el("input", { type: "number", value: String(Number(value.toPrecision(12))), step: "any", required: true, ...attrs });
    const first = number(b.max_first_share * 100, { max: "99.99" }), users = number(b.min_units_per_stage, { min: "2", step: "1" });
    const alpha = number(b.max_alpha, { max: "0.25" }), away = number(b.max_fallback_share * 100, { min: "0", max: "50" });
    const save = el("button", { class: "button primary" }, "Save"), reset = el("button", { type: "button", class: "button" }, "Use the default");
    const send = (button, rollout_bounds) => busy(button, problem, async () => {
      await ctx.api(`/api/projects/${id(p.slug)}`, { method: "PATCH", json: { rollout_bounds } });
      editor.replaceChildren();
      toast(`Saved for ${p.name}.`);
      draw(await ctx.api("/api/projects"));
    });
    reset.addEventListener("click", () => send(reset, null));
    const share = (box) => Number((Number(box.value) / 100).toPrecision(12));
    const form = el("form", { class: "form rule" }, el("h3", {}, `Limits for rollouts in ${p.name}`),
      field("bound-first", "Largest first step, in percent of users", first), field("bound-users", "Fewest users in each group per step", users),
      field("bound-alpha", "Largest alpha", alpha, "The risk of stopping a good model, and of completing one that misses its limit."),
      field("bound-fallbacks", "Largest share of failed calls to the new model, in percent", away),
      el("div", { class: "actions" }, save, reset, el("button", { type: "button", class: "button", onclick: () => editor.replaceChildren() }, "Cancel")));
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      send(save, { max_first_share: share(first), min_units_per_stage: Number(users.value), max_alpha: Number(alpha.value), max_fallback_share: share(away) });
    });
    editor.replaceChildren(form);
    first.focus();
  };
  const draw = (projects) => list.replaceChildren(table("Projects",
    [{ label: "Project", row: true }, { label: "Short name" }, { label: "Evaluations", num: true },
      { label: "Approved", num: true }, { label: "Blocked", num: true }, { label: "Not enough evidence", num: true },
      { label: "Approvals needed" }, { label: "Limits for rollouts" }, { label: "Created" }],
    projects.map((p) => [el("a", { href: `#/evaluations?project=${id(p.slug)}` }, p.name), p.slug,
      count(p.evaluations), count(p.approved), count(p.blocked), count(p.refused), needed(p), limits(p), dateTime(p.created_at)]),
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
  return section("Projects", about, problem, list, editor, form);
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
  const whose = (k) => {
    if (k.kind !== "unknown") return k.kind === "person" ? "A person" : "A program";
    const say = (kind, label) => {
      const button = el("button", { type: "button", class: "button small", "aria-label": `${k.name} belongs to a ${label.toLowerCase()}` }, label);
      button.addEventListener("click", async () => {
        const answer = await confirmDialog({ title: `${k.name} belongs to a ${label.toLowerCase()}?`, confirm: `Yes, a ${label.toLowerCase()}`,
          body: kind === "person" ? "Its owner can then approve models, and counts as the submitter of what was sent with it. This cannot change later."
            : "It cannot approve models then, and what was sent with it needs one more approval. This cannot change later." });
        if (answer == null) return;
        await busy(button, problem, async () => {
          await ctx.api(`/api/keys/${id(k.id)}/kind`, { method: "POST", json: { kind } });
          await reload();
          nameBox.focus();
        });
      });
      return button;
    };
    return el("div", { class: "stack tight" }, status("warn", "Not known"), el("div", { class: "actions" }, say("person", "Person"), say("service", "Program")));
  };
  const draw = (keys) => {
    list.replaceChildren(keys.length
      ? table("Access keys", [{ label: "Name", row: true }, { label: "Key id" }, { label: "Role" }, { label: "Belongs to" },
        { label: "Created" }, { label: "State" }],
      keys.map((k) => {
        if (k.revoked_at || k.revoked) return [k.name, k.id, k.role, whose(k), dateTime(k.created_at), status("neutral", "Revoked")];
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
        return [k.name, k.id, k.role, whose(k), dateTime(k.created_at), revoke];
      }), { stack: true })
      : empty("No access keys", "Create one for each person or pipeline that needs access."));
  };

  const nameBox = el("input", { type: "text", required: true, maxlength: 100, autocomplete: "off" });
  const role = select([["viewer", "Viewer"], ["router", "Router"], ["submitter", "Submitter"], ["admin", "Admin"]], "viewer");
  const kind = select([["person", "A person"], ["service", "A program"]], "person");
  const suit = () => { // a router is always a program
    kind.disabled = role.value === "router";
    if (kind.disabled) kind.value = "service";
  };
  role.addEventListener("change", suit);
  const create = el("button", { class: "button" }, "Create key");
  const form = el("form", { class: "filters wrap rule" },
    field("key-name", "Key name", nameBox), field("key-role", "Role", role), field("key-kind", "Belongs to", kind), create);
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    busy(create, problem, async () => {
      const made = await ctx.api("/api/keys", { method: "POST",
        json: { name: nameBox.value.trim(), role: role.value, kind: kind.value } });
      form.reset();
      suit();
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
  return section("Access keys", "Only the key of a person can approve a model. What a program submits needs one more approval, because nobody knows who sent it.", reveal, list, form, problem);
}
