import { ContractError, number, text } from "./common.js";

/** Chooses an action at random and reports the exact probability it was drawn with. */
export class Explorer {
  constructor(actions, { strategy = "epsilon_greedy", epsilon = 0.1, temperature = 1, floor, random = Math.random } = {}) {
    if (!Array.isArray(actions)) throw new ContractError("actions must be a list of names");
    this.actions = actions.map((a) => text(a, "An action name"));
    const count = actions.length;
    if (count < 2 || count > 1000) throw new ContractError(`Give 2 to 1000 actions, not ${count}`);
    if (new Set(actions).size !== count) throw new ContractError("Action names must be unique");
    if (!["epsilon_greedy", "softmax"].includes(strategy)) throw new ContractError("strategy must be 'epsilon_greedy' or 'softmax'");
    this.strategy = strategy;
    this.epsilon = number(epsilon, "epsilon");
    if (epsilon < 0 || epsilon > 1) throw new ContractError("epsilon must be between 0 and 1");
    this.temperature = number(temperature, "temperature");
    if (temperature <= 0) throw new ContractError("temperature must be above 0");
    this.floor = floor === undefined ? Math.min(0.01, 0.5 / count) : number(floor, "floor");
    if (!(this.floor > 0 && this.floor <= 1 / count)) {
      throw new ContractError(`floor must be above 0 and at most 1/${count}, or some actions could never happen`);
    }
    this.random = random;
  }

  #distribution(scores, allowed) {
    const given = Array.isArray(scores) ? scores : Object.keys(scores).length === this.actions.length
      ? this.actions.map((a) => (Object.hasOwn(scores, a) ? scores[a] : undefined)) : [];
    if (given.length !== this.actions.length || given.includes(undefined)) throw new ContractError("scores must have exactly one entry per action");
    const values = given.map((v) => number(v, "A score"));
    const may = allowed === undefined ? null : new Set(allowed);
    const unknown = may ? [...may].filter((a) => !this.actions.includes(a)) : [];
    if (unknown.length) throw new ContractError(`Unknown allowed actions: ${unknown.slice(0, 5).join(", ")}`);
    const open = this.actions.map((a) => !may || may.has(a));
    const kept = values.filter((_, i) => open[i]);
    if (!kept.length) throw new ContractError("No action is allowed");
    const top = kept.reduce((a, b) => Math.max(a, b));
    const weights = kept.map((v) => (this.strategy === "softmax" ? Math.exp((v - top) / this.temperature) : Number(v === top)));
    const whole = weights.reduce((a, b) => a + b);
    const explore = this.strategy === "softmax" ? 0 : this.epsilon;
    const base = weights.map((w) => explore / kept.length + (1 - explore) * w / whole);
    let next = 0;
    const out = open.map((o) => (o ? this.floor + Math.max(0, 1 - kept.length * this.floor) * base[next++] : 0));
    const total = out.reduce((a, b) => a + b);
    return out.map((p) => p / total); // removes rounding only; the draw uses these same numbers
  }

  probabilities(scores, { allowed } = {}) {
    return Object.fromEntries(this.#distribution(scores, allowed).map((p, i) => [this.actions[i], p]));
  }

  /** Apply business rules through `allowed`. Changing the action afterwards makes the logged number false. */
  choose(scores, { allowed } = {}) {
    const p = this.#distribution(scores, allowed), draw = this.random() * p.reduce((a, b) => a + b);
    let reached = 0, index = -1;
    for (let i = 0; i < p.length; i++) {
      if (!p[i]) continue;
      index = i; // stays at the last possible action if rounding leaves a gap at the top
      if (draw < (reached += p[i])) break;
    }
    return { action: this.actions[index], propensity: p[index], probabilities: Object.fromEntries(p.map((v, i) => [this.actions[i], v])) };
  }
}
