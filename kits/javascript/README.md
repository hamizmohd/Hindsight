# Hindsight for JavaScript and TypeScript

The same kit as `hindsight.sdk` and `hindsight.router` in Python, for Node.js 20 or newer. It has no dependencies.
It is not on npm. Copy this folder into your project and install it from there:

```
npm install ./hindsight/kits/javascript
```

```js
import { DecisionLogger, Explorer, RolloutReporter, Router } from "hindsight-kit";

// Before a new model exists: log every decision with its true probability.
const explorer = new Explorer(["small", "large"], { epsilon: 0.1 });
const logger = new DecisionLogger("decisions");
const { action, propensity } = explorer.choose({ small: 0.2, large: 0.7 });
const id = logger.logDecision(action, propensity, { basket: 41.5 }, { unit: user.id });
logger.logOutcome(id, { converted: 1 }); // when it happens

// During a rollout: send each user to a model, and report what happened.
const router = await Router.start("https://hindsight.example.com", rolloutId, { key: process.env.ROUTER_KEY, name: "shop" });
const reporter = new RolloutReporter("https://hindsight.example.com", rolloutId, ["converted"],
  { window: 86400, key: process.env.REPORTER_KEY });
const { arm, counts } = router.route(user.id); // never throws, never waits
if (counts) reporter.expose(user.id, arm);
reporter.add(user.id, { converted: 1 });
await reporter.flush(); // every few minutes
await router.close(); // when the service ends
```

`DecisionLogger` writes the files that the Python kit reads. Join them into a log with
`hindsight.sdk.DecisionLogger("decisions").export(...)`.

A user meets the same model in every kit. `kits/cases` holds the cases that each kit must pass:
`node --test` runs them here.

For servers advertising `decision_counts`, record every counted exposure
before executing the model. Send one complete result for each, including
known zeros for every metric. Reconcile against durable assignments before
flushing. Missing results can pause traffic. See the
[reporting contract](../../docs/INTEGRATION.md#6-roll-out-gradually).
