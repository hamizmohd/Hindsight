// Element builders and the shared interface pieces. Text is only ever set as text.

import { ago, dateTime } from "./format.js";

const SVG = "http://www.w3.org/2000/svg";

function build(node, attrs, children) {
  for (const [k, v] of Object.entries(attrs)) {
    if (v === false || v == null) continue;
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  node.append(...children.flat(Infinity).filter((c) => c != null && c !== false));
  return node;
}

export const el = (tag, attrs = {}, ...children) =>
  build(document.createElement(tag), attrs, children);
export const svg = (tag, attrs = {}, ...children) =>
  build(document.createElementNS(SVG, tag), attrs, children);

const ICONS = {
  good: "M3 8.5l3.2 3.2L13 4.8",
  bad: "M4 4l8 8M12 4l-8 8",
  warn: "M8 2.5L14.5 13.5h-13zM8 6.5v3.2M8 11.6v.2",
  info: "M8 3a5 5 0 1 0 0 10a5 5 0 1 0 0-10zM8 6v2.5h2",
  neutral: "M3.5 8h9",
};

/** Status always carries an icon and a word, never colour alone. */
export const status = (kind, word) =>
  el("span", { class: `status ${kind}` },
    svg("svg", { viewBox: "0 0 16 16", width: 16, height: 16, "aria-hidden": "true" },
      svg("path", { d: ICONS[kind] })),
    el("span", {}, word));

const VERDICTS = {
  approve: ["good", "Approve"],
  block: ["bad", "Block"],
  insufficient_evidence: ["warn", "Not enough evidence"],
};
const STATES = {
  running: ["info", "Running"],
  rolled_back: ["bad", "Rolled back"],
  completed: ["good", "Completed"],
  aborted: ["neutral", "Stopped"],
};
const ACTIONS = {
  hold: ["neutral", "Waiting"],
  advance: ["good", "Next step allowed"],
  rollback: ["bad", "Rolled back"],
  complete: ["good", "Completed"],
};
const OUTCOMES = {
  pass: ["good", "Met"],
  fail: ["bad", "Missed"],
  uncertain: ["warn", "Not clear yet"],
  not_judged: ["neutral", "Not judged"],
  stable: ["good", "Holds"],
  varies: ["warn", "Varies"],
  faded: ["warn", "Fading"],
  gone: ["bad", "Gone"],
  none: ["good", "Little changed"],
  moderate: ["warn", "Some change"],
  major: ["bad", "Large change"],
};
export const pill = (kind, word) => {
  const node = status(kind, word);
  node.classList.add("pill");
  return node;
};
const lookup = (table, key) => pill(...(table[key] ?? ["neutral", String(key ?? "–")]));

export const verdictTone = (v) => VERDICTS[v]?.[0] ?? "neutral";
export const verdictWord = (v) => VERDICTS[v]?.[1] ?? "No verdict";
export const stateTone = (s) => STATES[s]?.[0] ?? "neutral";
export const stateWord = (s) => STATES[s]?.[1] ?? String(s);
export const verdict = (v) => lookup(VERDICTS, v);
/** The same in large type, for the one decision a page is about. */
export const bigVerdict = (v) => status(...(VERDICTS[v] ?? ["neutral", "No verdict"]));
export const bigState = (s) => status(...(STATES[s] ?? ["neutral", String(s)]));
export const state = (s) => lookup(STATES, s);
export const action = (a) => lookup(ACTIONS, a);
// A negative limit is a loss that is tolerated, so "meets it" would overstate what was shown.
const LIMITS = { pass: ["good", "Within limit"], fail: ["bad", "Beyond limit"] };
const outcomes = (limit) => (limit < 0 ? { ...OUTCOMES, ...LIMITS } : OUTCOMES);
export const outcome = (o, limit) => lookup(outcomes(limit), o);
export const outcomeWord = (o, limit) => outcomes(limit)[o]?.[1] ?? String(o);
export const roleText = (m) => `${m.role === "primary" ? "Main goal" : m.role ? "Must not get worse" : "Watched"}, ` +
  `${m.direction === "decrease" ? "lower" : "higher"} is better`;

/** The verdict of a list row, which may still be running or have failed. */
export function rowVerdict(row) {
  if (row.status === "running") return pill("info", "Running");
  if (row.status && row.status !== "done") return pill("bad", "Error");
  return verdict(row.verdict);
}

export const section = (title, note, ...body) =>
  el("section", { class: "card stack" },
    el("div", { class: "card-head" }, el("h2", {}, title), note ? el("p", { class: "sub" }, note) : null),
    body);

export const crumbs = (href, label) =>
  el("nav", { class: "crumbs", "aria-label": "Breadcrumb" },
    el("a", { href, "data-key": "crumb" }, svg("svg", { class: "icon", viewBox: "0 0 16 16", "aria-hidden": "true" },
      svg("path", { d: "M10 3.5L5.5 8l4.5 4.5" })), label));

export const when = (iso) => el("time", { datetime: iso, title: dateTime(iso) }, ago(iso));

export const skeleton = () => el("div", { class: "skeleton", role: "status", "aria-label": "Loading" },
  el("i"), el("i"), el("i"), el("i"));

export function toast(message) {
  document.querySelector(".toast")?.remove();
  const node = el("div", { class: "toast", role: "status" });
  document.body.append(node);
  requestAnimationFrame(() => { node.textContent = message; }); // set later, so screen readers notice it
  setTimeout(() => node.remove(), 5000);
}

export const pageHead = (title, note, ...actions) =>
  el("div", { class: "page-head" },
    el("div", {}, el("h1", {}, title), note ? el("p", { class: "muted" }, note) : null),
    actions.length ? el("div", { class: "actions" }, actions) : null);

export const loading = (text = "Loading…") => el("p", { class: "loading", role: "status" }, text);

export const errorBox = (message, retry) =>
  el("div", { class: "error", role: "alert" }, el("p", {}, message),
    retry ? el("button", { type: "button", class: "button small", onclick: retry }, "Try again")
      : null);

export const empty = (title, text, ...actions) =>
  el("div", { class: "empty" }, el("h3", {}, title), el("p", {}, text),
    actions.length ? el("div", { class: "actions" }, actions) : null);

/**
 * columns: [{label, num, row}] where `row` marks the row header cell. rows: arrays of cell contents.
 * On narrow screens `stack` turns rows into labelled blocks; the roles keep it a table for screen readers.
 */
export function table(caption, columns, rows, { stack = false } = {}) {
  const role = (name) => (stack ? name : false);
  return el("div", { class: "scroll", tabindex: 0, role: "region", "aria-label": caption,
    "data-key": `region-${caption}` },
    el("table", { class: stack ? "stacking" : false, role: role("table") },
      el("caption", { class: "sr" }, caption),
      el("thead", { role: role("rowgroup") }, el("tr", { role: role("row") }, columns.map((c) =>
        el("th", { scope: "col", role: role("columnheader"), class: c.num ? "num" : false }, c.label)))),
      el("tbody", { role: role("rowgroup") }, rows.map((cells) => el("tr", { role: role("row") }, cells.map((value, i) => {
        const c = columns[i];
        return el(c.row ? "th" : "td", { scope: c.row ? "row" : false, role: role(c.row ? "rowheader" : "cell"),
          "data-label": c.label, class: c.num ? "num" : false }, value);
      }))))));
}

export const facts = (pairs) =>
  el("dl", { class: "facts" }, pairs.map(([k, v]) => el("div", {}, el("dt", {}, k), el("dd", {}, v))));

export function field(id, label, control, hint) {
  control.id = id;
  if (hint) control.setAttribute("aria-describedby", `${id}-hint`);
  return el("div", { class: "field" }, el("label", { for: id }, label),
    hint ? el("p", { class: "hint", id: `${id}-hint` }, hint) : null, control);
}

export const select = (options, value, attrs = {}) => {
  const node = el("select", attrs, options.map(([v, text]) => el("option", { value: v }, text)));
  node.value = value;
  return node;
};

/** Runs a server action from a button, reporting failures next to it. */
export async function busy(button, problem, work) {
  if (button.getAttribute("aria-disabled") === "true") return;
  button.setAttribute("aria-disabled", "true"); // unlike `disabled`, this keeps focus in place
  problem.replaceChildren();
  try {
    await work();
  } catch (e) {
    if (!e.stale) {
      problem.replaceChildren(errorBox(e.message));
      problem.scrollIntoView({ block: "nearest" });
    }
  } finally {
    button.removeAttribute("aria-disabled");
  }
}

/** Replace content without losing keyboard focus or which disclosures are open. */
export function swap(host, ...nodes) {
  const active = host.contains(document.activeElement) ? document.activeElement : null;
  const key = active?.closest("[data-key]")?.dataset.key;
  const mark = active?.matches(".hit")
    ? [...active.closest("svg").querySelectorAll(".hit")].indexOf(active) : -1;
  document.querySelector("#tip").hidden = true;
  const open = new Map([...host.querySelectorAll("details[data-key]")].map((d) => [d.dataset.key, d.open]));
  host.replaceChildren(...nodes.flat().filter((n) => n != null));
  for (const d of host.querySelectorAll("details[data-key]")) if (open.has(d.dataset.key)) d.open = open.get(d.dataset.key);
  if (!active) return;
  if (mark >= 0) { // the chart is not drawn yet, so it takes focus once it is
    const figure = host.querySelector(`figure[data-key="${CSS.escape(key)}"]`);
    if (figure) figure.dataset.refocus = String(mark);
  }
  const target = key && host.querySelector(`[data-key="${CSS.escape(key)}"]`);
  const focusable = target?.matches("button, a, input, select, summary, [tabindex]")
    ? target : target?.querySelector("button, a, input, select, summary, [tabindex]");
  // When the control itself is gone, go to the part that replaced it, not to nowhere.
  const heading = focusable ? null : host.querySelector("h2");
  heading?.setAttribute("tabindex", "-1");
  (focusable ?? heading ?? host.closest("main"))?.focus({ preventScroll: true });
}

/** Tabs over the parts of a page. parts: [[key, label, node, problems]]. The address keeps the open one. */
export function tabs(ctx, label, parts, start) {
  const wanted = ctx.params.get("tab");
  const buttons = parts.map(([key, name, node, problems]) => {
    node.setAttribute("role", "tabpanel");
    node.setAttribute("aria-labelledby", `tab-${key}`);
    node.id = `panel-${key}`;
    return el("button", { type: "button", role: "tab", id: `tab-${key}`, "aria-controls": `panel-${key}`,
      onclick: () => show(key, true) }, name,
    problems ? [" ", el("span", { class: "count" }, String(problems), el("span", { class: "sr" }, problems === 1 ? " problem" : " problems"))] : null);
  });
  const bar = el("div", { class: "tabs", role: "tablist", "aria-label": label, onkeydown: (e) => {
    const now = buttons.indexOf(document.activeElement), last = buttons.length - 1;
    const next = { ArrowRight: now === last ? 0 : now + 1, ArrowLeft: now ? now - 1 : last, Home: 0, End: last }[e.key];
    if (next === undefined || now < 0) return;
    e.preventDefault();
    buttons[next].focus();
    show(parts[next][0], true);
  } }, buttons);
  function show(key, save) {
    parts.forEach(([k, , node], i) => {
      node.hidden = k !== key;
      buttons[i].setAttribute("aria-selected", String(k === key));
      buttons[i].tabIndex = k === key ? 0 : -1;
      if (save && k === key) buttons[i].scrollIntoView({ block: "nearest", inline: "nearest" });
    });
    if (!save) return;
    history.replaceState(null, "", `${location.hash.split("?")[0]}?tab=${key}`);
    const top = bar.getBoundingClientRect().top, rest = parseFloat(getComputedStyle(bar).top) || 0;
    if (top <= rest + 1) { // the bar is stuck, so start the new part from its top
      const panel = parts.find(([k]) => k === key)[2];
      scrollBy(0, panel.getBoundingClientRect().top - rest - bar.offsetHeight - 16);
    }
  }
  show(parts.some(([k]) => k === wanted) ? wanted : start ?? parts[0][0], false);
  bar.open = (key) => show(key, true);
  return bar;
}

/** Modal confirmation. Resolves to null when cancelled, otherwise to the typed text (or ""). */
export function confirmDialog({ title, body, confirm, danger = false, input, suggest = [] }) {
  return new Promise((done) => {
    const box = input ? el("input", { type: "text", required: true, maxlength: 500 }) : null;
    let answer = null;
    const dialog = el("dialog", { class: "confirm", "aria-labelledby": "confirm-title", "aria-describedby": "confirm-body" },
      el("form", {
        class: "form",
        onsubmit: (e) => {
          e.preventDefault();
          answer = box ? box.value.trim() : "";
          if (box && !answer) return box.focus();
          dialog.close();
        },
      },
      el("h2", { id: "confirm-title" }, title),
      el("div", { class: "stack tight", id: "confirm-body" }, [body].flat().map((b) => (typeof b === "string" ? el("p", {}, b) : b))),
      suggest.length ? el("div", { class: "actions" }, suggest.map((words) => el("button", { type: "button",
        class: "button small", onclick: () => { box.value = words; box.focus(); } }, words))) : null,
      input ? field("confirm-input", input, box) : null,
      el("div", { class: "actions" },
        el("button", { type: "button", class: "button", autofocus: !box, onclick: () => dialog.close() },
          "Cancel"),
        el("button", { class: `button ${danger ? "danger" : "primary"}` }, confirm))));
    dialog.addEventListener("close", () => {
      dialog.remove();
      done(answer);
    });
    document.body.append(dialog);
    dialog.showModal();
  });
}

export function showTip(node, text) {
  const box = document.querySelector("#tip");
  const show = (e) => {
    box.textContent = text;
    box.hidden = false;
    const r = node.getBoundingClientRect();
    const x = e.clientX ?? r.x + r.width / 2, y = e.clientY ?? r.y;
    box.style.left = `${Math.max(8, Math.min(x + 12, document.documentElement.clientWidth - box.offsetWidth - 8))}px`;
    const above = y - box.offsetHeight - 10;
    box.style.top = `${above < 8 ? y + 18 : above}px`;
  };
  const hide = () => { box.hidden = true; };
  node.addEventListener("pointermove", show);
  node.addEventListener("pointerdown", show);
  node.addEventListener("pointerleave", hide);
  node.addEventListener("focus", show);
  node.addEventListener("blur", hide);
  node.addEventListener("keydown", (e) => { if (e.key === "Escape") hide(); });
}
