import { randomUUID } from "node:crypto";
import { closeSync, fsyncSync, mkdirSync, openSync, writeSync } from "node:fs";
import { join } from "node:path";
import { ContractError, number, text } from "./common.js";

const fresh = () => randomUUID().replaceAll("-", "");
const values = (given, what) => {
  const entries = Object.entries(given);
  for (const [name] of entries) text(name, what);
  return entries;
};

/**
 * Append-only JSON-lines files in a folder, the same as those of the Python kit, whose
 * `DecisionLogger.export` joins them. Every logger writes its own files, so processes never mix.
 */
export class DecisionLogger {
  #open = new Map();
  #started = 0n;

  constructor(directory, { fsync = false } = {}) {
    this.directory = text(directory, "directory");
    this.fsync = fsync;
    mkdirSync(directory, { recursive: true });
  }

  close() {
    for (const kind of [...this.#open.keys()]) this.#drop(kind);
  }

  #drop(kind) {
    const file = this.#open.get(kind);
    this.#open.delete(kind);
    if (file !== undefined) closeSync(file);
  }

  #append(kind, record) {
    let data = Buffer.from(`${JSON.stringify(record)}\n`);
    if (!this.#open.has(kind)) {
      // Names sort in the order of writing, even if the clock stands still or goes back.
      const now = BigInt(Date.now()) * 1000000n;
      this.#started = now > this.#started ? now : this.#started + 1n;
      const name = `${kind}-${String(this.#started).padStart(20, "0")}-${process.pid}-${fresh().slice(0, 8)}.jsonl`;
      this.#open.set(kind, openSync(join(this.directory, name), "ax", 0o600));
    }
    const file = this.#open.get(kind);
    try {
      while (data.length) data = data.subarray(writeSync(file, data));
      if (this.fsync) fsyncSync(file);
    } catch (e) {
      this.#drop(kind); // it may end in half a line, so the next record starts a new file
      throw e;
    }
  }

  /** Returns the decision's id, which `logOutcome` needs. `features` holds only what was known before. */
  logDecision(action, propensity, features = {}, { unit, decisionId, at } = {}) {
    const p = number(propensity, "propensity");
    if (!(p > 0 && p <= 1)) throw new ContractError("propensity must be in (0, 1]: log the probability actually used");
    const x = Object.fromEntries(values(features, "A feature name").map(([k, v]) =>
      [k, typeof v === "string" ? text(v, `Feature '${k}'`, true) : number(v, `Feature '${k}'`)]));
    const id = decisionId === undefined ? fresh() : text(decisionId, "decisionId");
    this.#append("decisions", { id, at: at === undefined ? Date.now() / 1000 : number(at, "at"), action: text(action, "action"), p, x,
      ...(unit === undefined ? {} : { unit: text(unit, "unit") }) });
    return id;
  }

  /** What happened. Metrics may arrive one at a time and in any process. */
  logOutcome(decisionId, outcomes, { at } = {}) {
    const y = Object.fromEntries(values(outcomes, "A metric name").map(([k, v]) => [k, number(v, `Outcome '${k}'`)]));
    if (!Object.keys(y).length) throw new ContractError("outcomes is empty");
    this.#append("outcomes", { id: text(decisionId, "decisionId"), at: at === undefined ? Date.now() / 1000 : number(at, "at"), y });
  }
}
