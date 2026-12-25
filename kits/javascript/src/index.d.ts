export type Arm = "candidate" | "control";
export type State = "running" | "completed" | "rolled_back" | "aborted";
export type Scores = readonly number[] | Readonly<Record<string, number>>;

/** Wrong input. The message says what to change. */
export class ContractError extends Error {}
/** The server could not be reached or refused. */
export class ReportError extends ContractError {
  constructor(message: string, status?: number | null);
  readonly status: number | null;
}

/** The model a unit meets. A larger share only ever moves units from control to candidate. */
export function assign(unitId: string, salt: string, share: number): Arm;

export interface ServerOptions {
  /** An access key. `hindsight keys create` makes one. */
  key?: string;
  /** Seconds. */
  timeout?: number;
  /** Allow a key over plain http to another computer. */
  allowHttp?: boolean;
}

export interface RouterOptions extends ServerOptions {
  /** Seconds between two looks at the rollout. 10 unless given. */
  refresh?: number;
  /** Seconds after which an unconfirmed share is no longer used. 60 unless given. */
  maxAge?: number;
  /** What Hindsight calls this router. */
  name?: string;
  /** Receives one sentence per change. `console.warn` unless given. */
  warn?: (message: string) => void;
  /** For tests: a steady and a wall clock, in seconds. */
  clock?: () => [number, number];
}

export interface Route {
  arm: Arm;
  /** Whether this request is part of the comparison and should be reported. */
  counts: boolean;
}

export class Router {
  /** Waits for the first answer, then follows the rollout in the background. */
  static start(baseUrl: string, rolloutId: string, options?: RouterOptions): Promise<Router>;
  private constructor();
  readonly rolloutId: string;
  readonly share: number;
  readonly state: State | "unknown";
  /** Never throws and never waits for the network. */
  route(unitId: string | null | undefined): Route;
  look(): Promise<void>;
  close(): Promise<void>;
}

export interface ReporterOptions extends ServerOptions {
  /** Seconds after which a unit's totals are sent. */
  window: number;
  retries?: number;
  backoff?: number;
  clock?: () => number;
}

export interface FlushResult {
  state: State;
  stage: number;
  trafficShare: number;
  decision: "hold" | "advance" | "rollback" | "complete" | null;
  sentCandidate: number;
  sentControl: number;
  /** Units still inside their window. */
  pending: number;
  /** Units dropped because the stage or state changed under them. */
  discarded: number;
}

export class RolloutReporter {
  constructor(baseUrl: string, rolloutId: string, metrics: readonly string[], options: ReporterOptions);
  readonly ignored: number;
  expose(unitId: string, arm: Arm): void;
  add(unitId: string, outcomes: Readonly<Record<string, number | boolean>>): void;
  flush(): Promise<FlushResult>;
}

export interface ExplorerOptions {
  strategy?: "epsilon_greedy" | "softmax";
  epsilon?: number;
  temperature?: number;
  /** The lowest probability any allowed action can have. */
  floor?: number;
  /** A number from 0 up to but not including 1. */
  random?: () => number;
}

export interface Choice {
  action: string;
  /** Log exactly this number. */
  propensity: number;
  probabilities: Record<string, number>;
}

export class Explorer {
  constructor(actions: readonly string[], options?: ExplorerOptions);
  probabilities(scores: Scores, options?: { allowed?: Iterable<string> }): Record<string, number>;
  choose(scores: Scores, options?: { allowed?: Iterable<string> }): Choice;
}

export class DecisionLogger {
  constructor(directory: string, options?: { fsync?: boolean });
  /** Returns the decision's id. */
  logDecision(action: string, propensity: number, features?: Readonly<Record<string, number | boolean | string>>,
    options?: { unit?: string; decisionId?: string; at?: number }): string;
  logOutcome(decisionId: string, outcomes: Readonly<Record<string, number | boolean>>, options?: { at?: number }): void;
  close(): void;
}
