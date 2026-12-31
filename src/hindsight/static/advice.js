// What a person should do after a verdict. Pure text, chosen from what the report recorded.

import { count, reader } from "./format.js";
import { doubtfulGroups, hurtGroups } from "./report-parts.js";

/** Goes with every advice to judge a changed model: on the log that it was changed to suit, any model looks good. */
export const FRESH = "Use decisions that it did not learn from. If it learned from this log, or was changed to do better on it, collect a new one.";
const CLOSER = `Let the live system explore more before logging again, or test a model closer to today's. ${FRESH}`;

/** Reports name each check by its good state. This is what it means when the check fails. */
const FAILED = {
  "Enough independent traffic": ["Traffic is concentrated in too few customers"],
  "Group coverage": ["Some groups have too few independent observations"],
  "Sampling strata match": ["The sample does not match the declared groups"],
  "Within-stratum confirmation": ["A group did not pass its separate evaluation"],
  "Clustered IPS confirmation": ["Raw inverse weighting did not confirm the improvement"],
  "Independent halves agree": ["The two samples did not confirm the full decision"],
  "Enough amounts on preferred actions": ["Too few amounts where the model changes actions"],
  "Bounded cost improvement": ["Cost savings remain uncertain under the declared ceiling"],
  "Enough decisions": ["Too few logged decisions", "Keep logging, then evaluate again."],
  "Enough independent units": ["Too few separate users", "Keep logging until more different users are covered."],
  "Enough overlap": ["Too few past decisions resemble the new model", CLOSER],
  "No dominant decision": ["One decision counts for too much", CLOSER],
  "Candidate actions were tried": ["The new model picks actions the live system never tried",
    "Let the live system try those actions sometimes, then log again."],
  "Every metric was observed": ["An outcome almost never happened",
    "Log for longer. A safety metric that never fires proves nothing."],
  "Weights balance": ["The sample weights are out of balance",
    "Check logged probabilities and action support. Chance can also cause imbalance. Collect fresh independent evidence."],
  "Propensities match reality": ["The recorded probabilities look wrong",
    "Check that you log the probability actually used, and that nothing changes the action afterwards."],
  "Estimators agree": ["Two ways of calculating the answer disagree",
    "Treat this log as unreliable. Check the logging, then collect a new one."],
  "Rules unchanged": ["The rules changed after the first result on this log",
    "This log keeps its first rules. Use them, or collect a new log."],
  "Candidate budget": ["Too many models were tried on this log",
    "Trying again and again passes a bad model by luck. Collect a new log."],
};
/** Shown with every approval, in the same words as in export.py. */
export const UNSEEN = "This approval counts only if the new model did not learn from this log. The files cannot show that, so ask whoever trained it.";
/** What the log cannot rule out, whatever the verdict. Older reports and those of lists have none. */
export const warnings = (item) => (item.report.warnings ?? []).map((w) => w.finding);
export const checkTitle = (c) => (c.passed ? c.name : FAILED[c.name]?.[0] ?? c.name);

export function nextSteps(item) {
  const r = item.report;
  const failed = r.checks.filter((c) => !c.passed);
  if (failed.length) return [...new Set(failed.map((c) => FAILED[c.name]?.[1] ?? c.detail))];
  if (r.verdict === "approve") return [];
  if (r.required_group_gaps?.length) {
    return ["Check group labels and collect fresh independent decisions with enough events and action coverage for each required group."];
  }
  const read = (m) => reader({ ...m, scale: item.scales?.[m.name] });
  if (r.verdict === "block") {
    const missed = r.metrics.filter((m) => m.outcome === "fail");
    const hurt = hurtGroups(r);
    const steps = missed.map((m) => `Do not ship this version. ${m.name} ${read(m).need()}, and it does not.`);
    if (hurt.length) {
      const names = [...new Set(hurt.map(({ g }) => `${g.column}: ${g.value}`))];
      steps.push(`Do not ship this version as it is. Retrain it for ${names.slice(0, 3).join(", ")}` +
        `${names.length > 3 ? " and others" : ""}, or keep today's model for them.`);
    }
    return [...steps, `Then evaluate the changed model. ${FRESH} Changing the limits will not help: this log keeps its first rules.`];
  }
  if (r.drift?.over_time?.metrics?.some((m) => m.outcome === "gone")) {
    return ["Collect a recent log and evaluate again."];
  }
  if (r.drift?.recent?.level === "not_judged" && r.metrics.every((m) => m.outcome === "pass")) {
    return ["The file of recent traffic is too small to judge. Add more recent decisions and evaluate again."];
  }
  if (r.drift?.recent?.level === "major") {
    return ["Today's traffic no longer looks like this log. Collect a recent log and evaluate again."];
  }
  const doubtful = doubtfulGroups(r);
  if (doubtful.length && r.metrics.every((m) => m.outcome === "pass")) {
    return [`These groups look clearly worse than their limit allows: ${doubtful.join(", ")}. Log more decisions of them until ` +
      `that is clear, or keep today's model for them and judge the changed model. ${FRESH}`];
  }
  if (r.metrics.every((m) => m.outcome === "pass")) { // a re-check whose limit protects nothing, see service.judge_job
    return ["Start a new evaluation with a limit that can be missed. A re-check keeps the rules it began with."];
  }
  return [r.decisions_needed
    ? `Keep logging. About ${count(r.decisions_needed)} decisions would probably settle it; this log has ${count(r.diagnostics.decisions)}.`
    : "More data alone is unlikely to lead to approval. Treat this as no proven gain."];
}
