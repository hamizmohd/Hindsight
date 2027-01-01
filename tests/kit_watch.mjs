// Run by test_watching.py: the same people come back in two periods after a rollout with a holdback.
import { RolloutReporter, Router } from "../kits/javascript/src/index.js";

const [url, id, metric, other, routerKey, key] = process.argv.slice(2);
const router = await Router.start(url, id, { key: routerKey, name: "js", warn() {} });
const reporter = new RolloutReporter(url, id, [metric, other], { window: 0, key });
const sent = [];
for (let visit = 0; visit < 3; visit++) {
  for (let i = 0; i < 2500; i++) {
    const { arm, counts } = router.route(`u${i}`);
    if (!counts) throw new Error("not counted");
    reporter.expose(`u${i}`, arm);
    reporter.add(`u${i}`, { [metric]: 0, [other]: 0 });
  }
  const { sentCandidate, sentControl, stage } = await reporter.flush();
  sent.push([sentCandidate, sentControl, stage]);
}
await router.close();
console.log(JSON.stringify({ sent, share: router.share }));
