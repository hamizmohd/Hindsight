/** Wrong input. The message says what to change. */
export class ContractError extends Error {
  name = "ContractError";
}

/** The server could not be reached or refused. Nothing secret is in the message. */
export class ReportError extends ContractError {
  name = "ReportError";
  /** @param {string} message @param {number | null} status */
  constructor(message, status = null) {
    super(message);
    this.status = status;
  }
}

export function number(value, what) {
  if (typeof value === "boolean") return Number(value);
  if (typeof value !== "number") throw new ContractError(`${what} must be a number, not ${value === null ? "null" : typeof value}`);
  if (!Number.isFinite(value)) throw new ContractError(`${what} must be finite, not ${value}`);
  return value;
}

export function text(value, what, empty = false) {
  if (typeof value !== "string" || (!value && !empty)) throw new ContractError(`${what} must be a non-empty string`);
  if (!value.isWellFormed()) throw new ContractError(`${what} is not valid Unicode`);
  return value;
}

/** Adds without losing small numbers next to large ones. */
export function sum(values) {
  let total = 0, lost = 0;
  for (const v of values) {
    const next = total + v;
    lost += Math.abs(total) >= Math.abs(v) ? total - next + v : v - next + total;
    total = next;
  }
  return total + lost;
}
