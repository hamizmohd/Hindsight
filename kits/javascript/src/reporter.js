import { randomUUID } from "node:crypto";
import { ContractError, ReportError, number, sum, text } from "./common.js";
import { Connection } from "./connection.js";

const LARGEST = 1e50; // its square must still be a finite number

/** The stage that wants results now, or null. Servers before 2.2 do not say. */
const reportStage = (view) => (view.report_stage === undefined ? (view.state === "running" ? view.stage : null) : view.report_stage);

/**
 * Adds up what each unit did in each arm and posts it to a running rollout. Each unit is sent once,
 * `window` seconds after it was first seen. Keep a single reporter per rollout. State is in memory.
 * It goes on after a rollout that keeps a holdback. Then each unit counts once per period.
 */
export class RolloutReporter {
  #server; #url; #clock; #pending = new Map(); #sent = new Set(); #outbox = null; #stage = null; #period = null; #discarded = 0;
  #flushing = Promise.resolve();
  /** Records for units already sent, discarded or never exposed. */
  ignored = 0;

  constructor(baseUrl, rolloutId, metrics, { window, key, timeout, retries, backoff, allowHttp, clock } = {}) {
    if (!Array.isArray(metrics) || !metrics.length || new Set(metrics).size !== metrics.length) {
      throw new ContractError("metrics must list the rollout's metric names, each once");
    }
    this.metrics = metrics.map((m) => text(m, "A metric name"));
    this.window = number(window, "window");
    if (window < 0) throw new ContractError("window must be >= 0");
    this.#server = new Connection(baseUrl, { key, timeout, retries, backoff, allowHttp });
    this.#url = this.#server.rolloutUrl(rolloutId);
    this.#clock = clock ?? (() => performance.now() / 1000);
  }

  /** Call for every routed unit, also those who then do nothing. They count as zero. */
  expose(unitId, arm) {
    if (arm !== "candidate" && arm !== "control") throw new ContractError("arm must be 'candidate' or 'control'");
    text(unitId, "unitId");
    const unit = this.#pending.get(unitId);
    if (this.#sent.has(unitId)) this.ignored++;
    else if (!unit) this.#pending.set(unitId, { arm, since: this.#clock(), totals: new Map() });
    else if (unit.arm !== arm) { // saw both models, so it belongs to neither
      this.#pending.delete(unitId);
      this.#sent.add(unitId);
      this.ignored++;
    }
  }

  /** Add to an exposed unit's totals. */
  add(unitId, outcomes) {
    const given = Object.entries(outcomes), unknown = given.map(([k]) => k).filter((k) => !this.metrics.includes(k));
    if (unknown.length) throw new ContractError(`Unknown metrics: ${unknown.join(", ")}`);
    const unit = this.#pending.get(unitId);
    const sums = given.map(([k, v]) => [k, (unit?.totals.get(k) ?? 0) + number(v, `Outcome '${k}'`)]);
    if (!unit) return void this.ignored++;
    if (sums.some(([, v]) => Math.abs(v) > LARGEST)) throw new ContractError(`A unit's total may be at most ${LARGEST}`);
    for (const [k, v] of sums) unit.totals.set(k, v);
  }

  #discard() {
    let count = this.#pending.size;
    for (const unit of this.#pending.keys()) this.#sent.add(unit);
    this.#pending.clear();
    if (this.#outbox) count += this.#outbox.candidate + this.#outbox.control;
    this.#outbox = null;
    this.#discarded += count;
  }

  /** After the rollout, a new period counts every unit afresh. */
  #renew(view) {
    if (!view.watching || view.period == null || view.period === this.#period) return;
    this.#sent.clear();
    this.#period = view.period;
  }

  #take(order, stage) {
    const cutoff = this.#clock() - this.window, ready = [...this.#pending].filter(([, u]) => u.since <= cutoff);
    if (!ready.length) return null;
    for (const [unitId] of ready) {
      this.#pending.delete(unitId);
      this.#sent.add(unitId);
    }
    const counts = {}, payload = { key: randomUUID().replaceAll("-", ""), stage };
    for (const arm of ["candidate", "control"]) {
      const units = ready.filter(([, u]) => u.arm === arm).map(([, u]) => u);
      const values = order.map((m) => units.map((u) => u.totals.get(m) ?? 0));
      counts[arm] = units.length;
      payload[arm] = { count: units.length, total: values.map(sum), total_squares: values.map((v) => sum(v.map((x) => x * x))) };
    }
    return { ...counts, body: JSON.stringify(payload) }; // kept as text, so a retry can never count twice
  }

  /** Send units whose window has closed. Safe to call again after any failure. Call it once at start too. */
  flush() {
    const mine = this.#flushing.then(() => this.#flush());
    this.#flushing = mine.catch(() => {});
    return mine;
  }

  async #flush() {
    let view = await this.#server.request(this.#url);
    const { metrics } = view;
    if (typeof view.state !== "string" || !Number.isInteger(view.stage) || !Array.isArray(metrics) || typeof view.traffic_share !== "number") {
      throw new ReportError("The server's rollout description is not understood");
    }
    const order = metrics.map((m) => m.name);
    if (order.length !== this.metrics.length || order.some((m) => !this.metrics.includes(m))) {
      throw new ContractError(`The rollout measures ${order.join(", ")}, not ${this.metrics.join(", ")}`);
    }
    const now = reportStage(view), stage = now ?? view.stage;
    if (now === null || (this.#stage !== null && stage !== this.#stage)) this.#discard();
    this.#stage = stage;
    this.#renew(view);
    const sent = { candidate: 0, control: 0 };
    let fresh = false;
    while (reportStage(view) === stage) {
      if (!this.#outbox) {
        if (fresh) break;
        fresh = true;
        this.#outbox = this.#take(order, stage);
        if (!this.#outbox) break;
      }
      try {
        view = { ...view, ...(await this.#server.request(`${this.#url}/observations`, this.#outbox.body)) };
      } catch (e) {
        if (e.status === 409) this.#discard(); // the rollout closed or moved on; the next flush reports it
        else if ([400, 413, 422].includes(e.status)) { // never accepted, and it must not block what comes after it
          this.#discarded += this.#outbox.candidate + this.#outbox.control;
          this.#outbox = null;
        }
        throw e;
      }
      sent.candidate += this.#outbox.candidate;
      sent.control += this.#outbox.control;
      this.#outbox = null;
      this.#renew(view);
    }
    const discarded = this.#discarded;
    this.#discarded = 0;
    return { state: view.state, stage, trafficShare: view.traffic_share, decision: view.decision?.action ?? null,
      sentCandidate: sent.candidate, sentControl: sent.control, pending: this.#pending.size, discarded };
  }
}
