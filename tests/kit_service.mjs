// Run by test_kits.py: a service that follows a rollout on a real server, which is then stopped.
import { RolloutReporter, Router } from "../kits/javascript/src/index.js";

const [url, id, metric, other, routerKey, key] = process.argv.slice(2);
// A busy test computer may answer late. If no answer comes at all, the test shows why.
const router = await Router.start(url, id, { key: routerKey, name: "js", timeout: 30, warn: console.error });
const reporter = new RolloutReporter(url, id, [metric, other], { window: 0, key });
await reporter.flush();
const arms = { candidate: 0, control: 0 };
for (let i = 0; i < 1000; i++) {
  const { arm, counts } = router.route(`u${i}`);
  if (!counts) throw new Error("not counted");
  arms[arm]++;
  reporter.expose(`u${i}`, arm);
  reporter.add(`u${i}`, { [metric]: i % 2, [other]: 0 });
}
const sent = await reporter.flush();
await router.look();
const stop = await fetch(`${url}/api/rollouts/${id}/abort`, {
  method: "POST", body: '{"reason":"x"}', headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` },
});
if (!stop.ok) throw new Error(await stop.text());
await router.look();
if (router.route("u1").arm !== "control") throw new Error("still routed");
await router.close();
console.log(JSON.stringify({ arms, sent, state: router.state }));
