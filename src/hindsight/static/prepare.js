// Decides how a messy file becomes a clean one. No DOM access, so tests can run it.

const PREFIX = "p_";

/** The file's name without its endings: "log.jsonl.gz" becomes "log". */
export const stem = (name) => name.replace(/(\.(gz|bz2|zst))?$/i, "").replace(/\.[a-z0-9]+$/i, "") || "log";

/** Whether the form can read a file itself, or the server has to look at it first. */
export const readable = (files) => files.length === 1 && /\.(csv|parquet)$/i.test(files[0].name);

/** Whether a CSV file uses another separator or alphabet than the form can read. */
export const foreign = (text, names) => (names.length === 1 && /[;\t|]/.test(names[0])) || /\uFFFD|\0/.test(text.slice(0, -4)); // the cut may split a letter

/** "prob_a" and "probs.a" both speak about action "a". */
const actionIn = (name) => name.replace(/^.*\./, "").replace(/^(p|prob|probability|score|pi)[_ -]+/i, "") || name;

/** First answers for every column. A person sees and can change all of them. */
export function firstChoices(seen, kind) {
  const model = kind === "candidate";
  const group = model ? seen.probabilities[0] ?? "" : "";
  const chances = seen.columns.filter((c) => c.chance);
  const named = seen.columns.some((c) => c.name.startsWith(PREFIX));
  const guess = model && !group && !named && chances.length > 1;
  return { group, sort: "", skipBad: false, columns: Object.fromEntries(seen.columns.map((c) => [c.name,
    guess && c.chance ? { use: "chance", name: PREFIX + actionIn(c.name) } : { use: c.yes_no ? "yes_no" : "keep", name: c.name }])) };
}

export const chanceName = (name) => (name.startsWith(PREFIX) ? name : PREFIX + actionIn(name));

/** Columns inside the chosen group become probabilities together, so they are not asked about. */
export const inGroup = (group, name) => Boolean(group) && name.startsWith(`${group}.`);

/** What still stops this file from being prepared, in words, or null. */
export function obstacle(seen, choices) {
  const kept = seen.columns.filter((c) => !inGroup(choices.group, c.name) && choices.columns[c.name].use !== "drop");
  const names = [...kept.map((c) => choices.columns[c.name].name.trim()),
    ...seen.columns.filter((c) => inGroup(choices.group, c.name)).map((c) => PREFIX + c.name.slice(choices.group.length + 1))];
  if (!names.length) return "Keep at least one column.";
  if (names.includes("")) return "Every column needs a name.";
  const twice = names.find((n, i) => names.indexOf(n) !== i);
  if (twice) return `Two columns are called “${twice}”. Give one another name.`;
  if (seen.damaged && !choices.skipBad) return "Say whether the unreadable lines may be left out.";
  return null;
}

/** The answers as the server wants them. It leaves columns out, then renames, so all other lists use the new names. */
export function recipe(seen, choices) {
  const asked = seen.columns.filter((c) => !inGroup(choices.group, c.name)).map((c) => [c.name, choices.columns[c.name]]);
  const kept = asked.filter(([, c]) => c.use !== "drop").map(([old, c]) => [old, c.use, c.name.trim()]);
  const names = (use) => kept.filter(([, u]) => u === use).map(([, , name]) => name);
  return {
    rename: Object.fromEntries(kept.filter(([old, , name]) => old !== name).map(([old, , name]) => [old, name])),
    ...(choices.group ? { probabilities: choices.group } : {}), yes_no: names("yes_no"), one_hot: names("one_hot"),
    drop: asked.filter(([, c]) => c.use === "drop").map(([old]) => old),
    ...(choices.sort ? { sort: kept.find(([old]) => old === choices.sort)?.[2] } : {}), skip_bad: choices.skipBad,
  };
}

/** Whether the first rows of both files name different decisions. Later rows are checked by the server. */
export function otherOrder(log, candidate, column) {
  const [a, b] = [log, candidate].map((file) => file?.columns.find((c) => c.name === column));
  if (!a?.unique || !b?.unique) return false;
  const shared = Math.min(a.values.length, b.values.length);
  return a.values.slice(0, shared).some((v, i) => v !== b.values[i]);
}
