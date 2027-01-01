import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { ContractError, DecisionLogger, Explorer, ReportError, RolloutReporter, Router, assign } from "../src/index.js";

const cases = (name) => JSON.parse(readFileSync(new URL(`../../cases/${name}.json`, import.meta.url), "utf8"));
const users = Array.from({ length: 400 }, (_, i) => `u${i}`);
const above = (x) => x + 2 ** -53; // positions are multiples of this

/** `answer(request, body)` returns a status or an object. */
async function serve(t, answer) {
  const asked = [];
  const server = createServer(async (request, response) => {
    let body = "";
    for await (const piece of request) body += piece;
    asked.push({ method: request.method, url: request.url, key: request.headers.authorization, text: body, body: body && JSON.parse(body) });
    const said = answer(asked.at(-1));
    response.writeHead(typeof said === "number" ? said : 200, { "Content-Type": "application/json", Location: "http://127.0.0.1:1/" });
    response.end(JSON.stringify(typeof said === "number" ? { detail: `no, hsk_1_topsecret, ${said}` } : said));
  });
  await new Promise((done) => server.listen(0, "127.0.0.1", done));
  t.after(() => { server.closeAllConnections(); server.close(); });
  return { url: `http://127.0.0.1:${server.address().port}`, asked };
}

test("assigns every unit as the Python kit does", () => {
  for (const { unit, salt, position } of cases("assign")) {
    assert.equal(assign(unit, salt, position), "control", unit);
    assert.equal(assign(unit, salt, above(position)), "candidate", unit);
  }
  assert.equal(assign("u", "s", 0), "control");
  assert.equal(assign("u", "s", 1), "candidate");
  for (const wrong of [["", "s", 1], ["\ud800", "s", 1], [5, "s", 1], ["u", "s", 1.1], ["u", "s", NaN], ["u", "", 1]]) {
    assert.throws(() => assign(...wrong), ContractError);
  }
});

test("explores with the same probabilities, and draws with them", () => {
  for (const { actions, scores, options, allowed, probabilities } of cases("explorer")) {
    const explorer = new Explorer(actions, options), found = explorer.probabilities(scores, { allowed: allowed ?? undefined });
    for (const a of actions) assert.ok(Math.abs(found[a] - probabilities[a]) < 1e-15, `${a}: ${found[a]}`);
    assert.deepEqual(explorer.probabilities(Object.fromEntries(actions.map((a, i) => [a, scores[i]])), { allowed: allowed ?? undefined }), found);
  }
  const at = (random) => new Explorer(["a", "b", "c"], { epsilon: 0, floor: 0.1, random: () => random }).choose([1, 0, 0], { allowed: ["a", "c"] });
  assert.equal(at(0).action, "a");
  assert.equal(at(0.95).action, "c");
  assert.equal(at(1 - 2 ** -53).action, "c");
  assert.equal(at(0.95).propensity, at(0.95).probabilities.c);
  for (const wrong of [[["a"]], [["a", "a"]], ["ab"], [["a", "b"], { floor: 0.6 }], [["a", "b"], { epsilon: 2 }]]) {
    assert.throws(() => new Explorer(...wrong), ContractError);
  }
  const explorer = new Explorer(["a", "b"]);
  for (const wrong of [[1], [1, NaN], { a: 1 }, { a: 1, c: 2 }]) assert.throws(() => explorer.choose(wrong), ContractError);
  assert.throws(() => explorer.choose([1, 2], { allowed: ["z"] }), ContractError);
  assert.throws(() => explorer.choose([1, 2], { allowed: [] }), ContractError);
});

for (const { name, steps } of cases("router")) {
  test(`router: ${name}`, async (t) => {
    let step = steps[0], now = 1000;
    const { url, asked } = await serve(t, ({ method }) => {
      if (method === "POST" && step.refuse) return step.refuse;
      return typeof step.answer === "number" ? step.answer : { id: "r1", ...step.answer };
    });
    const router = await Router.start(url, "r1", { refresh: 30, maxAge: 60, warn() {}, clock: () => [now, now] });
    t.after(() => router.close());
    for (const [i, next] of steps.entries()) {
      step = next;
      now += next.wait ?? 0;
      const before = i ? asked.length : 0;
      if (i) await router.look();
      assert.equal(router.state, next.state, `step ${i}`);
      assert.equal(router.share, next.share, `step ${i}`);
      const routes = users.map((u) => router.route(u));
      assert.ok(routes.every((r) => r.counts === next.counts), `step ${i}`);
      assert.deepEqual(routes.map((r) => r.arm), users.map((u) => assign(u, "r1", next.share)));
      if (next.reports) assert.deepEqual(asked.slice(before).filter((a) => a.method === "POST").map((a) => a.body.state), next.reports);
    }
  });
}

test("a look after the goodbye asks nothing", async (t) => {
  const { url, asked } = await serve(t, () => ({ id: "r1", state: "running", traffic_share: 0.5 }));
  const router = await Router.start(url, "r1", { warn() {} });
  await router.close();
  const before = asked.length;
  await router.look();
  assert.equal(asked.length, before);
});

test("the router tells what it did, and no user ids", async (t) => {
  const { url, asked } = await serve(t, () => ({ id: "r1", state: "running", traffic_share: 0.5 }));
  const said = [], router = await Router.start(url, "r1", { key: "hsk_1_topsecret", name: "shop", warn: (m) => said.push(m) });
  const fresh = users.filter((u) => router.route(u).arm === "candidate").length;
  assert.deepEqual(router.route(undefined), { arm: "control", counts: false });
  assert.deepEqual(router.route("\ud800"), { arm: "control", counts: false });
  await router.close();
  await router.close();
  const last = asked.at(-1);
  assert.deepEqual([last.body.candidate, last.body.control, last.body.without_id, last.body.leaving], [fresh, 402 - fresh, 2, true]);
  assert.equal(last.key, "Bearer hsk_1_topsecret");
  assert.deepEqual(asked.map((a) => a.body.leaving), [false, false, true]);
  assert.ok(!asked.some((a) => a.text.includes("u399")) && said.length === 2);
});

test("refuses unsafe or wrong settings, and never shows the key", async (t) => {
  for (const [url, options] of [["ftp://x", {}], ["http://example.com", { key: "abcd" }], ["https://x", { key: "a b" }],
    ["https://x", { refresh: 40 }], ["https://x", { maxAge: 1e6 }], ["https://x", { name: "\n" }]]) {
    await assert.rejects(Router.start(url, "r1", options), ContractError);
  }
  const { url, asked } = await serve(t, () => 302);
  const reporter = new RolloutReporter(url, "r1", ["m"], { window: 0, key: "hsk_1_topsecret" });
  await assert.rejects(reporter.flush(), (e) => e instanceof ReportError && e.status === 302 && !e.message.includes("topsecret"));
  assert.equal(asked.length, 1); // it did not follow
});

test("the reporter sends each unit once, also after a lost answer", async (t) => {
  let fail = 0, now = 0, view = { state: "running", stage: 0, traffic_share: 0.5, metrics: [{ name: "b" }, { name: "a" }] };
  const { url, asked } = await serve(t, ({ method }) => (method === "POST" && fail-- > 0 ? 500 : view));
  const reporter = new RolloutReporter(url, "r1", ["a", "b"], { window: 10, retries: 1, backoff: 0, clock: () => now });
  reporter.expose("x", "candidate");
  reporter.expose("y", "control");
  reporter.expose("both", "control");
  reporter.expose("both", "candidate");
  reporter.add("x", { a: 1, b: true });
  reporter.add("x", { a: 2 });
  reporter.add("nobody", { a: 1 });
  assert.equal(reporter.ignored, 2);
  assert.throws(() => reporter.add("x", { c: 1 }), ContractError);
  assert.throws(() => reporter.add("x", { a: 1e51 }), ContractError);
  assert.equal((await reporter.flush()).pending, 2);
  now = 10;
  fail = 3;
  await assert.rejects(reporter.flush(), ReportError);
  const done = await reporter.flush();
  assert.deepEqual([done.sentCandidate, done.sentControl, done.pending, done.discarded], [1, 1, 0, 0]);
  const sent = asked.filter((a) => a.method === "POST");
  assert.equal(new Set(sent.map((a) => a.text)).size, 1); // the same text every time, so it counts once
  assert.deepEqual(sent[0].body.candidate, { count: 1, total: [1, 3], total_squares: [1, 9] });
  assert.deepEqual(sent[0].body.control, { count: 1, total: [0, 0], total_squares: [0, 0] });
  reporter.expose("z", "control");
  view = { ...view, stage: 1 };
  assert.equal((await reporter.flush()).discarded, 1);
  reporter.expose("z", "control");
  assert.equal(reporter.ignored, 3);
  view = { ...view, metrics: [{ name: "a" }] };
  await assert.rejects(reporter.flush(), ContractError);
});

test("decision counts keep missing outcomes visible", async (t) => {
  const view = { decision_counts: true, state: "running", stage: 0, traffic_share: 0.5, metrics: [{ name: "a" }] };
  const { url, asked } = await serve(t, () => view);
  const reporter = new RolloutReporter(url, "r1", ["a"], { window: 0 });
  reporter.expose("x", "candidate");
  reporter.add("x", { a: 1 });
  reporter.expose("x", "candidate");
  reporter.add("x", { a: 2 });
  reporter.expose("y", "control");
  await reporter.flush();
  const body = asked.find((a) => a.method === "POST").body;
  assert.deepEqual(body.candidate, {
    count: 1, assigned: 1, total: [3], total_squares: [9],
    decisions: 2, decision_squares: 4, decision_products: [6], reported: 2,
  });
  assert.equal(body.control.decisions, 1);
  assert.equal(body.control.reported, 0);
});

test("a refused report does not hold up the next one", async (t) => {
  const refused = [422];
  const view = { state: "running", stage: 0, traffic_share: 0.5, metrics: [{ name: "a" }] };
  const { url } = await serve(t, ({ method }) => (method === "POST" ? refused.pop() ?? view : view));
  const reporter = new RolloutReporter(url, "r1", ["a"], { window: 0 });
  reporter.expose("x", "candidate");
  await assert.rejects(reporter.flush(), ReportError);
  reporter.expose("y", "control");
  const done = await reporter.flush();
  assert.deepEqual([done.sentCandidate, done.sentControl, done.discarded], [0, 1, 1]);
});

test("the logger refuses what could not be used later", (t) => {
  const folder = mkdtempSync(join(tmpdir(), "kit-"));
  const logger = new DecisionLogger(folder);
  t.after(() => { logger.close(); rmSync(folder, { recursive: true }); });
  for (const wrong of [["a", 0], ["a", 1.1], ["", 0.5], ["a", 0.5, { x: null }], ["a", 0.5, { x: NaN }], ["a", 0.5, { x: "\ud800" }]]) {
    assert.throws(() => logger.logDecision(...wrong), ContractError);
  }
  assert.throws(() => logger.logOutcome("x", {}), ContractError);
  assert.deepEqual(readdirSync(folder), []);
});
