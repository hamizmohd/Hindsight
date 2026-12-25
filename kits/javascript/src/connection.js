import { ContractError, ReportError, number, text } from "./common.js";

const pause = (ms) => new Promise((done) => setTimeout(done, ms));

/** Requests to one Hindsight server, which never leak the access key. */
export class Connection {
  #key;
  constructor(baseUrl, { key, timeout = 10, retries = 3, backoff = 0.5, allowHttp = false } = {}) {
    let parts;
    try { parts = new URL(baseUrl); } catch { /* said below */ }
    if (!parts || !["http:", "https:"].includes(parts.protocol) || parts.username) throw new ContractError("baseUrl must look like https://host[:port]");
    if (key !== undefined && !/^[!-~]+$/.test(key)) throw new ContractError("The access key has spaces, line breaks or non-ASCII characters");
    const local = ["127.0.0.1", "localhost", "[::1]"].includes(parts.hostname);
    if (key && parts.protocol === "http:" && !local && !allowHttp) {
      throw new ContractError("Refusing to send the access key over plain http; use https or allowHttp: true");
    }
    this.timeout = number(timeout, "timeout");
    if (timeout <= 0 || !(retries >= 0) || !(backoff >= 0)) throw new ContractError("retries and backoff must be >= 0, and timeout > 0");
    Object.assign(this, { retries, backoff, base: String(baseUrl).replace(/\/+$/, "") });
    this.#key = key;
  }

  rolloutUrl(rolloutId) {
    return `${this.base}/api/rollouts/${encodeURIComponent(text(rolloutId, "rolloutId"))}`;
  }

  #scrub(message) {
    for (const secret of this.#key ? [this.#key, this.#key.split("_").at(-1)] : []) {
      if (secret.length >= 4) message = message.replaceAll(secret, "***");
    }
    return message;
  }

  /** GET, or POST when there is a body. A body is sent again byte for byte. */
  async request(url, body) {
    let problem = "", status = null;
    for (let attempt = 0; attempt <= this.retries; attempt++) {
      if (attempt) await pause(this.backoff * 1000 * 2 ** (attempt - 1));
      try {
        const answer = await fetch(url, {
          method: body === undefined ? "GET" : "POST", body, signal: AbortSignal.timeout(this.timeout * 1000),
          redirect: "manual", // a redirect could carry the access key to another host
          headers: { "Content-Type": "application/json", ...(this.#key ? { Authorization: `Bearer ${this.#key}` } : {}) },
        });
        status = answer.status;
        if (answer.ok) {
          const result = await answer.json();
          if (result === null || typeof result !== "object" || Array.isArray(result)) throw new TypeError("not a JSON object");
          return result;
        }
        const detail = await answer.json().then((v) => String(v.detail).slice(0, 300), () => answer.statusText);
        problem = `the server answered ${status}: ${detail}`;
        if (![408, 425, 429].includes(status) && status < 500) break; // asking again would get the same answer
      } catch (e) {
        status = null;
        problem = `${e.name}: ${e.cause?.code ?? e.message}`;
      }
    }
    throw new ReportError(this.#scrub(`Rollout request failed, ${problem}`), status);
  }
}
