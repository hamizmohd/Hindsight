// Turns choices made in the form into a release policy. No DOM access, so tests can run it.

const PREFIX = "p_";
const BLANK = /^\s*$/;
const isNumber = (v) => !BLANK.test(v) && Number.isFinite(Number(v));

/** Cuts CSV text into rows. The text may arrive in pieces that end anywhere. */
function splitter(onRow) {
  let row = [], cell = "", quoted = false, started = false, closed = false, first = true;
  const endRow = () => { row.push(cell); onRow(row); row = []; cell = ""; started = false; };
  return {
    push(text) {
      const body = first ? text.replace(/^\uFEFF/, "") : text;
      first = false;
      if (!quoted && !body.includes('"')) { // nearly every file, and many times faster
        closed = false;
        const lines = (body.includes("\r") ? body.replaceAll("\r", "") : body).split("\n"), rest = lines.pop();
        for (const line of lines) {
          if (!started && !row.length && !cell && !line) continue;
          const cells = line.split(",");
          cells[0] = cell + cells[0];
          onRow(row.length ? row.concat(cells) : cells);
          row = []; cell = ""; started = false;
        }
        if (rest) {
          const cells = rest.split(",");
          cells[0] = cell + cells[0];
          cell = cells.pop();
          row.push(...cells);
          started = true;
        }
        return;
      }
      for (const c of body) {
        const twice = closed && c === '"'; // a doubled quote inside quotes stands for one
        closed = false;
        if (twice) { cell += '"'; quoted = true; }
        else if (quoted) { if (c === '"') { quoted = false; closed = true; } else cell += c; }
        else if (c === '"' && !cell) { quoted = started = true; }
        else if (c === ",") { row.push(cell); cell = ""; started = true; }
        else if (c === "\n") { if (started || cell || row.length) endRow(); }
        else if (c !== "\r") { cell += c; started = true; }
      }
    },
    end() { if (started || cell || row.length) endRow(); },
  };
}

/**
 * The form reads only the start of a large file. A column that holds 0 and 1 there may count
 * higher further down, and its limits would then be 100 times too small. Reads the whole file and
 * returns the names in `wanted` that hold anything else. `chunks` gives the text piece by piece.
 */
export async function notYesNo(chunks, log, wanted) {
  const at = wanted.map((name) => [name, log.names.indexOf(name)]), wrong = new Set();
  let header = true;
  const parser = splitter((row) => {
    if (header) { header = false; return; }
    if (row.length !== log.names.length) return;
    for (const [name, i] of at) if (row[i] !== "0" && row[i] !== "1" && ![0, 1].includes(BLANK.test(row[i]) ? NaN : Number(row[i]))) wrong.add(name);
  });
  let since = performance.now();
  for await (const text of chunks) {
    parser.push(text);
    if (performance.now() - since > 10) { // let the page draw and answer clicks
      await new Promise((go) => { setTimeout(go); });
      since = performance.now();
    }
  }
  parser.end();
  return [...wrong];
}

/** Reads the first rows of a CSV file. `whole` says whether the text is the complete file. */
export function readCsv(text, whole = true) {
  const rows = [], parser = splitter((row) => rows.push(row));
  parser.push(text);
  if (whole) parser.end(); // a cut-off last row would mislead
  const [names = [], ...data] = rows;
  const same = data.filter((r) => r.length === names.length);
  return { names, rows: same.length, columns: names.map((name, i) => describe(name, same.map((r) => r[i]))) };
}

function describe(name, values) {
  const numeric = values.length > 0 && values.every(isNumber);
  const distinct = [...new Set(values)];
  return { name, numeric, yesNo: numeric && distinct.every((v) => Number(v) === 0 || Number(v) === 1),
    unique: distinct.length === values.length, distinct: distinct.length, values: distinct.slice(0, 200),
    flaw: numeric ? null : flawOf(values) };
}

/** Why a column that looks like an outcome cannot be used as one, or null. */
function flawOf(values) {
  if (!values.length) return null;
  const words = values.every((v) => /^\s*(true|false|yes|no|)\s*$/i.test(v)) && values.some((v) => !BLANK.test(v));
  if (!words && values.filter(isNumber).length < values.length / 2) return null;
  const at = values.findIndex((v) => !isNumber(v));
  return words ? "holds words. Write 1 and 0 instead" : BLANK.test(values[at]) ? `is empty in row ${at + 1}` : `holds “${values[at]}” in row ${at + 1}`;
}

/** What is wrong with a file before anything else can be asked about it. */
export function fileProblem(file) {
  if (!file.names.length) return "This file is empty.";
  if (file.names.length === 1 && file.names[0].includes(";")) {
    return "This file separates columns with semicolons. Save it again as a CSV with commas.";
  }
  if (!file.rows) return "This file has column names but no complete rows.";
  const twice = file.names.find((n, i) => file.names.indexOf(n) !== i);
  return twice === undefined ? null : `Two columns are called “${twice}”. Rename one.`;
}

export const actionsOf = (candidate) => candidate.names.filter((n) => n.startsWith(PREFIX)).map((n) => n.slice(PREFIX.length));

/** First guesses for the form. A person sees and can change every one of them. */
export function guess(log, candidate) {
  const cols = log.columns, taken = new Set();
  const first = (...tests) => {
    for (const test of tests) {
      const hit = cols.find((c) => !taken.has(c.name) && test(c));
      if (hit) { taken.add(hit.name); return hit.name; }
    }
    return "";
  };
  const actions = new Set(candidate ? actionsOf(candidate) : []);
  const shared = new Set(candidate?.names.filter((n) => !n.startsWith(PREFIX)) ?? []);
  const id = first((c) => c.name === "decision_id", (c) => shared.has(c.name) && c.unique,
    (c) => /^(request|event|row|impression)?_?id$/i.test(c.name) && c.unique);
  const propensity = first((c) => c.numeric && /propens|pscore|probab|^prob|^p$/i.test(c.name));
  const action = first((c) => /^(action|arm|treatment|variant|choice|decision|offer)$/i.test(c.name),
    (c) => actions.size > 0 && c.values.every((v) => actions.has(v)));
  const who = (c) => /(user|customer|visitor|account|client|member|patient|person)/i.test(c.name) && !c.yesNo;
  const cluster = first((c) => who(c) && /id$/i.test(c.name), (c) => who(c) && !c.numeric && c.distinct > 50); // not user_age or user_type
  const goal = first((c) => c.numeric && /(convert|conversion|click|purchase|bought|success|reward|revenue|sales|profit)/i.test(c.name));
  return { id, action, propensity, cluster, goal };
}

export const emptyDraft = () => ({
  name: "", id: "", action: "", propensity: "", cluster: "",
  goal: { name: "", direction: "increase", limit: "0", group: "" },
  guards: Object.create(null), // a column may be called "constructor": name -> {direction, limit, group}
  groups: [], pairs: false, features: [], ordered: "", restricted: false, budget: "3", error: "5",
});

/** Columns that by their name tell what happened afterwards. As a group or as known-before they would mislead. */
const result = (c) => c.yesNo && /(^|_)(convert|convers|click|purchas|bought|complain|churn|refund|cancel|unsubscri|success|reward|fraud|default)/i.test(c.name);
export const likelyOutcome = (c) => c.yesNo || /(^|_)(revenue|sales|profit|cost|spend|reward|value|amount|minutes|seconds|latency)/i.test(c.name);

export const spoilt = (log, d) => log.columns.filter((c) => c.flaw && !reserved(d).has(c.name) && !d.groups.includes(c.name));
export const canPair = (d) => d.groups.length >= 2 && d.groups.length <= 5;
const reserved = (d) => new Set([d.id, d.action, d.propensity, d.cluster]);
/** Columns that can be an outcome: numbers that do not already have another job. */
export const outcomes = (log, d) => log.columns.filter((c) => c.numeric && !reserved(d).has(c.name));
export const groupable = (log, d) => log.columns.filter((c) => !reserved(d).has(c.name) && c.name !== d.goal.name &&
  !(c.name in d.guards) && !d.features.includes(c.name) && !result(c) && c.distinct <= 50 && (!c.numeric || c.distinct <= 12));
export const describing = (log, d) => outcomes(log, d).filter((c) => c.name !== d.goal.name && !(c.name in d.guards) &&
  !d.groups.includes(c.name) && !result(c));

const number = (text) => (isNumber(String(text)) ? Number(text) : NaN);
const yesNo = (log, name) => Boolean(log.columns.find((c) => c.name === name)?.yesNo);
/** People give limits for yes/no outcomes in percentage points; the policy wants a fraction. */
const scaled = (log, name, value) => (yesNo(log, name) ? Number((value / 100).toPrecision(12)) : value);

/** Everything that would make the server refuse, in words a person can act on. */
export function problems(d, log, candidate) {
  const out = [];
  if (!d.name.trim()) out.push("Give the evaluation a name.");
  for (const [key, what] of [["id", "identifies each decision"], ["action", "holds the action that was taken"],
    ["propensity", "holds the probability of that action"]]) {
    if (!d[key]) out.push(`Choose the column that ${what}.`);
  }
  const jobs = [d.id, d.action, d.propensity, d.cluster].filter(Boolean);
  const twice = jobs.find((n, i) => jobs.indexOf(n) !== i);
  if (twice) out.push(`“${twice}” is used for two things. Each needs its own column.`);
  const p = log.columns.find((c) => c.name === d.propensity);
  if (p && !p.numeric) out.push(`“${p.name}” must hold numbers.`);
  else if (p?.values.some((v) => Number(v) <= 0 || Number(v) > 1)) {
    out.push(`“${p.name}” must be above 0 and at most 1. Write 25% as 0.25.`);
  }
  if (candidate) {
    const actions = actionsOf(candidate);
    if (d.id && !candidate.names.includes(d.id)) out.push(`The new model's file needs the column “${d.id}” too.`);
    if (actions.length < 2) out.push("The new model's file needs one probability column per action, named p_ and the action, such as p_a.");
    const taken = log.columns.find((c) => c.name === d.action);
    const strange = actions.length > 1 && taken?.values.find((v) => !actions.includes(v));
    if (strange) out.push(`The log contains the action “${strange}”, but the new model's file has no column “p_${strange}”.`);
  }
  if (!d.ordered) out.push("Say whether the rows are in time order.");
  if (!d.goal.name) out.push("Choose the main goal.");
  else if (!(number(d.goal.limit) >= 0)) out.push(`Say how much ${d.goal.name} must improve. 0 means any real improvement.`);
  for (const [name, g] of Object.entries(d.guards)) {
    if (!(number(g.limit) > 0)) out.push(`Say how much worse ${name} may get. It must be above 0, because “no change at all” cannot be proven.`);
  }
  if (d.groups.length) {
    const all = [[d.goal.name, d.goal], ...Object.entries(d.guards)];
    if (!all.some(([, m]) => String(m.group).trim())) out.push("Say how much worse a group may get, for at least one outcome.");
    for (const [name, m] of all) {
      if (String(m.group).trim() && !(number(m.group) > 0)) out.push(`The group limit for ${name} must be a number above 0.`);
    }
  }
  if (!(Number.isInteger(number(d.budget)) && number(d.budget) >= 1 && number(d.budget) <= 1000)) {
    out.push("The number of models must be a whole number from 1 to 1000.");
  }
  if (!(number(d.error) > 0 && number(d.error) < 50)) out.push("The risk of approving a bad model must be above 0% and below 50%.");
  if (1 + Object.keys(d.guards).length > 20) out.push("Choose at most 20 outcomes.");
  if (d.groups.length > 10) out.push("Choose at most 10 group columns.");
  if (d.features.length > 64) out.push("Choose at most 64 describing columns.");
  return out;
}

const text = (s) => JSON.stringify(String(s)).replaceAll("\u007F", "\\u007F");
const list = (names, log) => `[${log.names.filter((n) => names.includes(n)).map(text).join(", ")}]`;

/** Writes the policy file. Unused tables are left out, so equal choices always give equal rules. */
export function toToml(d, log) {
  const metric = (name, role, m, floor) => ["", "[[metrics]]", `name = ${text(name)}`, `role = "${role}"`,
    `direction = "${m.direction}"`, `min_improvement = ${scaled(log, name, floor)}`,
    ...(d.groups.length && String(m.group).trim() ? [`segment_min_improvement = ${scaled(log, name, -number(m.group))}`] : [])];
  return [
    `name = ${text(d.name.trim())}`, "", "[columns]", `id = ${text(d.id)}`, `action = ${text(d.action)}`,
    `propensity = ${text(d.propensity)}`,
    ...(d.cluster ? [`cluster = ${text(d.cluster)}`] : []),
    ...(d.features.length ? [`features = ${list(d.features, log)}`] : []),
    ...metric(d.goal.name, "primary", d.goal, number(d.goal.limit)),
    ...log.names.filter((n) => n in d.guards).flatMap((n) => metric(n, "guardrail", d.guards[n], -number(d.guards[n].limit))),
    ...(d.groups.length ? ["", "[segments]", `columns = ${list(d.groups, log)}`, ...(d.pairs && canPair(d) ? ["pairs = true"] : [])] : []),
    "", "[statistics]", `alpha = ${Number((number(d.error) / 100).toPrecision(12))}`, `candidate_budget = ${number(d.budget)}`,
    ...(d.restricted ? ["", "[evidence]", "restricted_actions = true"] : []),
    ...(d.ordered === "yes" ? ["", "[drift]", "blocks = 8"] : []),
  ].join("\n") + "\n";
}

/** What these rules leave unchecked. Allowed, but the first result fixes the rules, so it must be seen before. */
export function gaps(d, log) {
  const out = [];
  if (!Object.keys(d.guards).length) out.push("Nothing is protected from getting worse.");
  if (!d.groups.length && groupable(log, d).length) out.push("No group is checked, so harm to one group could go unseen.");
  if (!d.cluster) out.push("Decisions about the same person are not linked.");
  if (d.ordered === "no") out.push("Whether the gain has faded over time is not checked.");
  return out;
}

/** The same policy in plain sentences, to check before sending. */
export function inWords(d, log) {
  const unit = (name) => (yesNo(log, name) ? (v) => ` percentage ${v === 1 ? "point" : "points"}` : () => "");
  const way = (m) => (m.direction === "decrease" ? "fall" : "rise");
  const worse = (m) => (m.direction === "decrease" ? "rise" : "fall");
  const out = [number(d.goal.limit) === 0 ? `${d.goal.name} must ${way(d.goal)}, by any real amount.`
    : `${d.goal.name} must ${way(d.goal)} by more than ${number(d.goal.limit)}${unit(d.goal.name)(number(d.goal.limit))}.`];
  for (const [n, g] of Object.entries(d.guards)) out.push(`${n} may ${worse(g)} by at most ${number(g.limit)}${unit(n)(number(g.limit))}.`);
  if (d.groups.length) {
    for (const [n, m] of [[d.goal.name, d.goal], ...Object.entries(d.guards)]) {
      if (String(m.group).trim()) out.push(`In no ${d.groups.join(" or ")} group may ${n} ${worse(m)} by more than ${number(m.group)}${unit(n)(number(m.group))}.`);
    }
    if (d.pairs && canPair(d)) out.push("The same holds for every combination of two of these groups.");
  }
  return out;
}
