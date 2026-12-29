// Asks the recorded example what the dashboard asks a server: node recorded_check.mjs <site>
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import vm from "node:vm";

const site = process.argv[2];
const text = await readFile(`${site}/recording.json`, "utf8");
const note = { dataset: { only: "#/rollouts/x" } }, heard = {}; // a note for one page only
let wallTime = Date.now();
const page = { URL, URLSearchParams, Response, Date: class extends Date { static now() { return wallTime; } },
  addEventListener(name, act) { heard[name] = act; },
  location: { href: "https://someone.github.io/Hindsight/#/", hash: "" },
  document: { documentElement: { classList: { toggle() {} } }, querySelectorAll: () => [note] } };
page.window = page;
page.fetch = async (address) => {
  assert.equal(String(address), "recording.json", "only the recording may be fetched");
  return new Response(text);
};
vm.runInNewContext(await readFile(`${site}/static/recorded.js`, "utf8"), page);

assert.equal(note.hidden, true);
page.location.hash = "#/rollouts/x";
heard.hashchange();
assert.equal(note.hidden, false);
page.location.hash = "#/rollouts/x/?source=demo";
heard.hashchange();
assert.equal(note.hidden, false);
page.location.hash = "";
heard.hashchange();
assert.equal(note.hidden, true);

async function ask(path, status = 200, options) {
  const answer = await page.fetch(path, options);
  assert.equal(answer.status, status, path);
  return answer.headers.get("content-type").includes("json") ? answer.json() : answer.text();
}
const runs = await ask("/api/evaluations?limit=50"), rollouts = await ask("/api/rollouts?limit=50&offset=0");
assert.equal(runs.length, 6);
assert.deepEqual(rollouts.map((r) => r.state).sort(), ["rolled_back", "running"]);

// Every page a visitor can open.
for (const path of ["/api/me", "/auth/options", "/api/projects", "/api/policies", "/api/approvals", "/api/rechecks?active=true",
  "/api/audit/verify?max_age=300", "/api/audit/verify"]) await ask(path);
for (const r of rollouts) await ask(`/api/rollouts/${r.id}`);
for (const r of runs) {
  const item = await ask(`/api/evaluations/${r.id}`);
  assert.equal(item.id, r.id);
  assert.match(await ask(`/api/evaluations/${r.id}/report.html`), /<!doctype html>/);
  assert.match(await ask(`/api/evaluations/${r.id}/report.md`), /^# /);
  await ask(`/api/models/default?${new URLSearchParams({ name: r.name })}`); // a space as +
  await ask(`/api/models/default?name=${encodeURIComponent(r.name)}`);
}

// Filters and pages give what a server would.
const verdicts = async (v) => (await ask(`/api/evaluations?verdict=${v}&limit=50`)).length;
assert.deepEqual([await verdicts("approve"), await verdicts("block"), await verdicts("insufficient_evidence")], [2, 2, 2]);
assert.equal((await ask("/api/evaluations?q=ROUTER&limit=6")).length, 1);
assert.equal((await ask(`/api/evaluations?q=${runs[2].id.slice(0, 8)}`))[0].id, runs[2].id);
assert.deepEqual((await ask(`/api/evaluations?limit=2&before=${runs[1].seq}`)).map((r) => r.id), [runs[2].id, runs[3].id]);
assert.equal((await ask("/api/rollouts?state=running&limit=200")).length, 1);
assert.equal((await ask("/api/rollouts?limit=50&offset=1")).length, 1);
const events = await ask("/api/audit?limit=5");
assert.equal((await ask(`/api/audit?limit=5&before=${events[4].seq}`))[0].seq, events[4].seq - 1);

// Nothing can be changed, and time stands still.
assert.match((await ask("/api/demo/better", 403, { method: "POST" })).detail, /recording/);
await ask("/api/evaluations/unknown", 404);
const recorded = Date.parse(JSON.parse(text).recorded);
assert.equal(page.Date.now(), recorded);
wallTime += 7 * 60 * 60 * 1000; // a real rollout goes silent after six hours
assert.equal(page.Date.now(), recorded, "leaving the demo open must not age the recorded rollout");
