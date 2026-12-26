// Router and shell. Each navigation gets a context; anything that arrives after it is discarded.

import { hasToken, request, signOut } from "./api.js";
import { releaseCharts } from "./charts.js";
import { openCommand } from "./command.js";
import { el, errorBox, pageHead, skeleton, toast } from "./dom.js";
import { counted, dateTime, listed } from "./format.js";
import { auditView } from "./view-audit.js";
import { compareView } from "./view-compare.js";
import { evaluationsView } from "./view-evaluations.js";
import { newView } from "./view-new.js";
import { overviewView } from "./view-overview.js";
import { modelView } from "./view-model.js";
import { policyView } from "./view-policy.js";
import { reportView } from "./view-report.js";
import { rolloutView } from "./view-rollout.js";
import { rolloutsView } from "./view-rollouts.js";
import { settingsView } from "./view-settings.js";
import { tourView } from "./view-tour.js";

const main = document.querySelector("#main");
const RANK = { viewer: 0, router: 1, submitter: 2, admin: 3 };
let generation = 0;
let cleanups = [];
let me = null;

class Stale extends Error {
  stale = true;
}

function context(parts, params) {
  const mine = generation;
  const alive = () => mine === generation;
  return {
    main, parts, params, me, alive,
    reload: () => route({}),
    can: (role) => (RANK[me.role] ?? 0) >= RANK[role],
    cleanup: (fn) => cleanups.push(fn),
    async api(path, options) {
      try {
        const result = await request(path, options);
        if (!alive()) throw new Stale();
        return result;
      } catch (e) {
        if (!alive()) throw new Stale();
        throw e;
      }
    },
    /** Calls `work` repeatedly, never while the tab is hidden, until it returns false. */
    poll(work, delay) {
      let timer = 0, running = false, done = false;
      const stop = () => {
        done = true;
        clearTimeout(timer);
        document.removeEventListener("visibilitychange", wake);
      };
      const schedule = (ms) => {
        clearTimeout(timer);
        if (!done && !document.hidden) timer = setTimeout(tick, ms);
      };
      const tick = async () => {
        if (running || done) return;
        running = true;
        let wait = delay;
        try {
          if ((await work()) === false) stop();
        } catch {
          wait = delay * 4; // back off while the server is unwell
        }
        running = false;
        schedule(wait);
      };
      const wake = () => (document.hidden ? clearTimeout(timer) : schedule(0));
      document.addEventListener("visibilitychange", wake);
      cleanups.push(stop);
      schedule(delay);
    },
  };
}

function resolve(parts) {
  const [head, a, b] = parts;
  if (!head) return ["overview", overviewView];
  if (head === "tour") return ["overview", tourView];
  if (head === "evaluations") return ["evaluations", a ? reportView : evaluationsView];
  if (head === "compare" && a && b) return ["evaluations", compareView];
  if (head === "rollouts") return ["rollouts", a ? rolloutView : rolloutsView];
  if (head === "models" && a && b) return ["evaluations", modelView];
  if (head === "policies" && a && b) return ["settings", policyView];
  if (head === "new") return ["new", newView];
  if (head === "audit") return ["audit", auditView];
  if (head === "settings") return ["settings", settingsView];
  return [null, null];
}

function leave() {
  generation++;
  for (const fn of cleanups.splice(0)) fn();
  releaseCharts();
  document.querySelector("#tip").hidden = true;
  for (const d of document.querySelectorAll("dialog.confirm, dialog.command")) d.close();
}

async function identify() {
  me = await request("/api/me");
  document.querySelector("#who").textContent = me.auth_required ? `${me.name} (${me.role})` : `Local admin, version ${me.version}`;
  document.querySelector("#signout").hidden = !hasToken() && !me.account;
  document.querySelector("#new-link").hidden = (RANK[me.role] ?? 0) < RANK.submitter;
}

async function route(event) {
  leave();
  const mine = generation;
  const [path, search = ""] = location.hash.replace(/^#\/?/, "").split("?");
  let parts;
  try {
    parts = path.split("/").filter(Boolean).map(decodeURIComponent);
  } catch {
    parts = ["unknown"];
  }
  const [name, view] = resolve(parts);
  for (const link of document.querySelectorAll("[data-nav]")) {
    if (link.dataset.nav === name) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  // Keep showing the old page while the new one loads. Most arrive before a placeholder would help.
  const before = main.firstChild;
  let fresh = false;
  const arrived = () => {
    if (fresh || mine !== generation) return;
    fresh = true;
    if (event) scrollTo(0, 0);
  };
  const watch = new MutationObserver(arrived);
  watch.observe(main, { childList: true });
  cleanups.push(() => watch.disconnect());
  const waiting = setTimeout(() => {
    if (mine === generation && main.firstChild === before) main.replaceChildren(skeleton());
  }, before ? 250 : 0);
  cleanups.push(() => clearTimeout(waiting));
  main.setAttribute("aria-busy", "true");
  if (event) main.focus({ preventScroll: true });
  try {
    if (!me) await identify();
    if (mine !== generation) return;
    if (!view) {
      document.title = "Page not found · Hindsight";
      main.replaceChildren(pageHead("Page not found", "This address does not match a page."),
        el("div", {}, el("a", { class: "button", href: "#/" }, "Open the overview")));
      return;
    }
    await view(context(parts, new URLSearchParams(search)));
    if (mine !== generation) return;
    const heading = main.querySelector("h1");
    document.title = heading ? `${heading.textContent} · Hindsight` : "Hindsight";
    if (event && heading && document.activeElement === main) {
      heading.setAttribute("tabindex", "-1");
      heading.focus({ preventScroll: true });
    }
  } catch (e) {
    if (mine === generation && !e.stale) {
      document.title = "Error · Hindsight";
      main.replaceChildren(errorBox(e.message, () => {
        main.focus({ preventScroll: true });
        route();
      }));
    }
  } finally {
    if (mine === generation) main.removeAttribute("aria-busy");
  }
}

/** The audit seal: checked at most every five minutes, and never in the way of the page itself. */
let sealing = 0;
async function checkSeal(now) {
  const seal = document.querySelector("#seal"), words = seal.querySelector("span");
  try {
    const result = await request(`/api/audit/verify?max_age=${now ? 1 : 300}`);
    seal.classList.toggle("broken", !result.ok);
    words.textContent = result.ok ? `History intact, ${counted(result.checked, "event")}` : "History was altered";
    seal.title = words.textContent;
    seal.hidden = false;
  } catch {
    seal.hidden = true; // the audit page explains what went wrong
  }
}

const themeButton = document.querySelector("#theme");
const THEMES = ["system", "light", "dark"];
function showTheme() {
  themeButton.querySelector("span").textContent = `Theme: ${document.documentElement.dataset.theme ?? "system"}`;
}
themeButton.addEventListener("click", () => {
  const root = document.documentElement;
  const next = THEMES[(THEMES.indexOf(root.dataset.theme ?? "system") + 1) % THEMES.length];
  if (next === "system") delete root.dataset.theme;
  else root.dataset.theme = next;
  try {
    localStorage.setItem("hindsight-theme", next);
  } catch {
    // Storage can be blocked; the choice then lasts until the page closes.
  }
  showTheme();
  toast(`Theme: ${next}`);
});
showTheme();

const command = () => me && openCommand(context([], new URLSearchParams()));
document.querySelector("#find").addEventListener("click", command);
addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === "k") {
    e.preventDefault();
    command();
  }
  if (e.key === "Escape") document.querySelector("#tip").hidden = true;
});
document.querySelector("#skip").addEventListener("click", (e) => {
  e.preventDefault(); // the hash belongs to the router
  main.focus();
});
document.querySelector("#signout").addEventListener("click", async () => {
  try {
    await signOut(me.account);
    location.reload();
  } catch {
    toast("You are still signed in, because the server did not answer. Try again.");
  }
});
document.querySelector("#login").addEventListener("cancel", (e) => e.preventDefault());
addEventListener("hashchange", route);
route().then(() => {
  checkSeal();
  // The first use of these loads language data. Done now, while nobody is waiting.
  (window.requestIdleCallback ?? setTimeout)(() => { dateTime(new Date().toISOString()); listed(["a", "b"]); });
});
addEventListener("hindsight-changed", () => { clearTimeout(sealing); sealing = setTimeout(checkSeal, 1500, true); });
setInterval(() => { if (!document.hidden && me) checkSeal(); }, 300e3);
