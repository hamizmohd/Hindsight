import { randomUUID } from "node:crypto";
import { assign } from "./assign.js";
import { ContractError, ReportError, number, text } from "./common.js";
import { Connection } from "./connection.js";

const ENDED = ["rolled_back", "aborted"];
const AFTER = 600; // seconds of reports after the end, to show that no request went the wrong way
const CANNOT_REPORT = [403, 404, 405, 501]; // a key that may only read, or an older server

/** Whether nothing can change any more. A holdback can still end, and so can its model. */
const isFinal = (seen) => ENDED.includes(seen.state) || (seen.state === "completed" && seen.share === 1);

/** The share and the state, or an error. A strange answer is no answer. */
function understand(view, rolloutId) {
  const { id, state, traffic_share: share } = view;
  if (id !== rolloutId) throw new ReportError("The server described another rollout");
  if (ENDED.includes(state)) return { share: 0, state };
  if (typeof share !== "number" || !(share >= 0 && share <= 1)) throw new ReportError("The server gave no usable traffic share");
  if (state === "running" || (state === "completed" && share >= 0.5)) return { share, state }; // half is the largest holdback
  throw new ReportError("The server's rollout description is not understood");
}

/**
 * Follows one rollout in the background and says which model each unit meets. When in doubt, the
 * current one. `route` never throws and never waits for the network.
 */
export class Router {
  #server; #url; #clock; #timer; #seen = null; #told = null; #warned = false; #reports = true; #closed = false;
  #id = randomUUID().replaceAll("-", ""); #epoch = { state: "unknown", share: 0 }; #sent = {};
  #looking = Promise.resolve();

  /** Use `await Router.start(...)`, which waits for the first answer, at most `timeout` seconds. */
  static async start(baseUrl, rolloutId, options) {
    const router = new Router(baseUrl, rolloutId, options);
    await router.look();
    router.#follow();
    return router;
  }

  constructor(baseUrl, rolloutId, { key, refresh = 10, maxAge = 60, name, timeout = 5, allowHttp, warn = console.warn, clock } = {}) {
    this.#server = new Connection(baseUrl, { key, timeout, retries: 0, allowHttp });
    this.#url = this.#server.rolloutUrl(rolloutId);
    this.rolloutId = rolloutId;
    this.refresh = number(refresh, "refresh");
    this.maxAge = number(maxAge, "maxAge");
    if (refresh <= 0 || maxAge < 2 * refresh) throw new ContractError("refresh must be above 0, and maxAge at least twice as long");
    if (maxAge > 86400) throw new ContractError("maxAge may be at most a day");
    if (name !== undefined && !/^[^\p{Cc}]{1,100}$/u.test(text(name, "name"))) throw new ContractError("name must have 1 to 100 printable characters");
    this.name = name;
    this.warn = warn;
    // Some systems stop the first clock while they sleep, and people can change the second.
    this.#clock = clock ?? (() => [performance.now() / 1000, Date.now() / 1000]);
  }

  #age(seen) {
    const [ticks, wall] = this.#clock();
    return Math.max(ticks - seen.at[0], wall - seen.at[1]);
  }

  #trusted() {
    const seen = this.#seen; // a finished rollout keeps its share: the old model may not be ready for everyone
    return seen && (seen.state !== "running" || this.#age(seen) <= this.maxAge) ? seen : null;
  }

  /** The share of units that meet the new model now. */
  get share() { return this.#trusted()?.share ?? 0; }

  /** running, completed, rolled_back or aborted; or unknown, without a recent answer. */
  get state() { return this.#trusted()?.state ?? "unknown"; }

  route(unitId) {
    const seen = this.#trusted();
    this.#enter(seen);
    let arm = "control", counts = false;
    if (seen) {
      try {
        arm = assign(unitId, this.rolloutId, seen.share);
        counts = !isFinal(seen);
      } catch (e) {
        if (unitId && !this.#warned) {
          this.#warned = true;
          this.warn(`Hindsight router: ${e.message}. Such requests get the current model`);
        }
        this.#sent.without_id = (this.#sent.without_id ?? 0) + 1;
      }
    }
    this.#sent[arm] = (this.#sent[arm] ?? 0) + 1;
    return { arm, counts };
  }

  /** Counts belong to one state and share, and start again with the next. */
  #enter(seen) {
    const state = seen?.state ?? "unknown", share = seen?.share ?? 0;
    if (state !== this.#epoch.state || share !== this.#epoch.share) {
      this.#epoch = { state, share };
      this.#sent = {};
    }
  }

  #report(leaving = false) {
    this.#enter(this.#trusted());
    const { candidate = 0, control = 0, without_id = 0 } = this.#sent;
    return [this.#epoch, JSON.stringify({ router: this.#id, ...this.#epoch, candidate, control, without_id,
      max_age: this.maxAge, name: this.name ?? null, leaving })];
  }

  /** What the server says, and what it was told in the same request. */
  async #ask() {
    let refused = null;
    if (this.#reports) {
      const [epoch, body] = this.#report();
      try {
        return [await this.#server.request(`${this.#url}/routers`, body), epoch];
      } catch (e) {
        if (e.status == null) throw e; // no answer at all, so asking again would only take longer
        refused = e.status;
      }
    }
    // A report that is refused, for whatever reason, must not keep a stop from arriving.
    const view = await this.#server.request(this.#url);
    if (CANNOT_REPORT.includes(refused)) {
      this.#reports = false;
      this.warn("Hindsight router: cannot report what it does. Give it a key with the role 'router', and a server of the " +
        "same version. It follows the rollout all the same");
    }
    return [view, null];
  }

  /** Asks the server now. Happens by itself every `refresh` seconds. Never throws. */
  look() {
    return (this.#looking = this.#looking.then(() => this.#look()));
  }

  async #look() {
    if (this.#closed) return; // the goodbye must stay the last word
    let problem = "";
    for (let i = 0; i < 2; i++) { // once more after a change, so that the server hears it was followed
      const at = this.#clock(); // a slow answer is as old as its question
      let told;
      try {
        const [view, epoch] = await this.#ask();
        const heard = understand(view, this.rolloutId);
        if (!this.#seen || !isFinal(this.#seen)) this.#seen = { ...heard, at }; // a stop stays a stop
        told = epoch;
      } catch (e) {
        problem = ` (${e.message})`;
        break;
      }
      if (!told || (told.state === this.state && told.share === this.share)) break;
    }
    const now = `${this.state}, ${Number((this.share * 100).toPrecision(4))}% new model`;
    if (now === this.#told) return;
    this.#told = now;
    this.warn(this.state === "unknown" ? `Hindsight router: no recent answer${problem}. All get the old model` : `Hindsight router: ${now}`);
  }

  #follow() {
    const seen = this.#seen, final = seen && isFinal(seen);
    if (this.#closed || (final && (!this.#reports || this.#age(seen) > AFTER))) return;
    this.#timer = setTimeout(() => this.look().then(() => this.#follow()), this.refresh * 1000);
    this.#timer.unref?.(); // following alone must not keep a program running
  }

  /** Stop following and say goodbye. After `maxAge` seconds everyone gets the current model. */
  async close() {
    if (this.#closed) return;
    this.#closed = true;
    clearTimeout(this.#timer);
    await this.#looking;
    if (this.#reports) await this.#server.request(`${this.#url}/routers`, this.#report(true)[1]).catch(() => {});
  }
}
