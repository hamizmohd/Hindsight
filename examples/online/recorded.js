// Answers the dashboard from a recording. It runs before every other script.
(() => {
  const real = window.fetch.bind(window);
  const recording = real("recording.json").then((r) => {
    if (!r.ok) throw new Error(`The recording did not load (HTTP ${r.status})`);
    return r.json();
  }).then((data) => {
    // Time stands still at the recording. Otherwise its running rollout would soon look forgotten.
    const recorded = Date.parse(data.recorded);
    Date.now = () => recorded;
    return data.answers;
  });
  recording.catch(() => {}); // each request reports it

  const has = (text, part) => String(text ?? "").toLowerCase().includes(part.toLowerCase());
  const same = (ask, name) => (row) => !ask.get(name) || row[name] === ask.get(name);
  const older = (ask) => (row) => !ask.get("before") || row.seq < Number(ask.get("before"));
  const page = (ask, rows) => rows.slice(Number(ask.get("offset") ?? 0)).slice(0, Number(ask.get("limit") ?? 50));

  /** Lists are recorded once and whole; filters and pages are worked out here. */
  const LISTS = {
    "/api/evaluations": (ask, rows) => rows.filter(same(ask, "project")).filter(same(ask, "verdict")).filter(older(ask))
      .filter((r) => !ask.get("q") || has(r.name, ask.get("q")) || r.id.startsWith(ask.get("q").toLowerCase())),
    "/api/rollouts": (ask, rows) => rows.filter(same(ask, "project")).filter(same(ask, "state")),
    "/api/audit": (ask, rows) => rows.filter(older(ask)),
  };

  function find(answers, path, ask) {
    if (LISTS[path]) {
      const whole = answers[`${path}?limit=200`];
      return whole && { ...whole, body: page(ask, LISTS[path](ask, whole.body)) };
    }
    // Compared part by part, because a space can be written as + or %20.
    const wanted = [...ask].filter(([key]) => key !== "max_age").sort().join("&");
    const key = Object.keys(answers).find((k) => {
      const [p, q = ""] = k.split("?");
      return p === path && [...new URLSearchParams(q)].sort().join("&") === wanted;
    });
    return answers[key];
  }

  const reply = (status, type, body) => new Response(typeof body === "string" ? body : JSON.stringify(body),
    { status, headers: { "Content-Type": type } });

  window.fetch = async (address, options = {}) => {
    const url = new URL(address, location.href);
    if (!/^\/(api|auth)\//.test(url.pathname)) return real(address, options);
    if ((options.method ?? "GET") !== "GET") {
      return reply(403, "application/json", { detail: "This is a recording, so nothing can be changed. Get Hindsight to try it." });
    }
    const found = find(await recording, url.pathname, url.searchParams);
    return found ? reply(found.status, found.type, found.body)
      : reply(404, "application/json", { detail: "This recording does not contain that." });
  };

  const show = () => {
    const path = location.hash.split("?")[0].replace(/\/$/, "");
    document.documentElement.classList.toggle("first-page", !path || path === "#");
    for (const part of document.querySelectorAll("[data-only]")) part.hidden = path !== part.dataset.only;
  };
  addEventListener("hashchange", show);
  addEventListener("DOMContentLoaded", show);
  show();
})();
