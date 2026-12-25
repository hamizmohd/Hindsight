// Run by test_kits.py: logs decisions into the folder it is given.
import { DecisionLogger, Explorer } from "../kits/javascript/src/index.js";

const logger = new DecisionLogger(process.argv[2]), explorer = new Explorer(["a", "b"]);
for (let i = 0; i < 50; i++) {
  const chosen = explorer.choose([i % 3, 1]);
  const id = logger.logDecision(chosen.action, chosen.propensity, { big: 2 ** 60, half: i / 2, city: "Zürich" }, { unit: `u${i}`, at: 100 + i });
  logger.logOutcome(id, { clicked: i % 2 === 0 }, { at: 101 + i });
}
logger.close();
