# Hindsight and the alternatives

Checked on 27 December 2026 against each product's own pages, which are [listed below](#sources). "Not stated" means that the page we
read does not mention it, not that it is impossible. "Not checked" means that we did not look it up. Please correct this page if something changed.

## In short

- **Choose Hindsight** if you want a yes or no *before* customers see a new decision model, from
  decisions you already logged, on your own machine and for free.
- **Choose GrowthBook, LaunchDarkly or Statsig** if you mainly need to switch features on and off for
  live traffic, in many programming languages, with support.
- **Choose Argo Rollouts** if you release containers on Kubernetes and already have metrics there.
- **Choose Open Bandit Pipeline** if you research new estimators.
- **Look at [ai-decision-system][d]** if you already have A/B test totals and want a decision record that others
  can check.
- **Look at [sortition][r]** if language-model routing is all you need.

## Side by side

| | Hindsight | [skdr-eval][s] | [Open Bandit Pipeline][o] | [GrowthBook][g] | [LaunchDarkly][l] | [Argo Rollouts][a] |
|---|---|---|---|---|---|---|
| Judges a model from past logs, without showing it to anyone | Yes | Yes | Yes, as a research library | No | No | No |
| Gives a verdict a pipeline can act on | Yes | Yes | Not stated | During rollout | During rollout | During rollout |
| Blocks a model that hurts one group | Yes, for groups you name and with enough evidence | Not stated | Not stated | Not checked | Not checked | Not stated |
| Limits how often people can retry until something passes | Three candidates per log by default. A [guard, not a lock](DESIGN.md#known-limits) | Not stated | Not stated | Does not apply | Does not apply | Does not apply |
| Watches the live rollout and says stop | Yes | No | No | Yes | Yes | Yes |
| **Moves the live traffic itself** | For one rollout, with its own router or an OpenFeature tool | No | No | Yes | Yes | Yes |
| Web dashboard | Yes | Not stated, HTML reports | Not stated | Yes | Yes | Yes |
| Ready-made kits for many languages | Python, JavaScript, Java and Go, others through OpenFeature | Python | Python | Yes | Yes | Does not apply |
| Company sign-in | Yes, OpenID Connect | No | No | Yes, with your own login service in Enterprise | Yes | Not stated |
| Support contracts | No | No | No | Yes | Yes | Not stated |
| Price of the part compared here | Free, MIT | Free, MIT | Free, Apache 2.0 | Safe rollouts from $40 per person and month | Guarded rollouts on "select plans" | Free |

Azure Personalizer, which could also evaluate from past data, was
[retired on 25 August 2026](https://learn.microsoft.com/en-us/azure/ai-services/personalizer/).
`hindsight import` reads the logs it left behind.

## Where Hindsight is stronger

1. **Both halves in one place.** Of the products in the table, only Hindsight both judges a model from
   logs and watches its rollout under the same limits. An approval can start one rollout, not more.
2. **It refuses.** Up to eleven checks must pass before a verdict counts. They look for wrong probabilities, too little
   overlap and changed rules, for example. If the policy asks for it, a gain that has already faded also stops an
   approval.
3. **Groups count.** A good average does not hide a clear loss in a group that you named.
4. **It tells you early.** `hindsight check` says what a log could prove before a model exists, and what is
   missing if the answer is nothing.
5. **Verdicts can be recomputed** by someone else from the files alone, with `hindsight replay`, and **signed**, so
   that anyone with the public key can tell who issued them.
6. **Its error rate is published and repeatable.** Scripts in [benchmarks/](../benchmarks) measure how
   often it approves a model that is exactly on the limit: 4.8% in an ordinary log, with 5% allowed. **It is not always
   that good.** In 8 of 98 harder cases, 11% to 20% of the verdicts are wrong, all with costs or revenue that are
   larger, or vary more, under an action that the log rarely showed. Versions up to 2.9.0 were also wrong too often with
   yes/no results, if the harm was in a small group, and with a few very large customers. One case still is: three
   equally large customers with opposite tastes, 10.6% approved ([measured](DESIGN.md#uncertainty)).
7. **Your logs stay with you.** Hindsight sends nothing out unless you set up something that needs it: alerts, company
   sign-in, or a database or router on another computer. No account with anyone, no outside key.

## Where the others are stronger

- They **move traffic** everywhere: many flags, many languages, many regions. Hindsight has one small router. If you use your own and it ignores a stop,
  the bad model stays live and Hindsight cannot see it.
- They run in **many companies**: GrowthBook speaks of more than 4,000, and Argo Rollouts lists about 90 by name.
  Hindsight has not been used by a company yet.
- They scale out much further. Several Hindsight servers can share a PostgreSQL database, but its changes are saved
  **one after another**, and a log is judged by the server that got it.
- Open Bandit Pipeline has **more estimators** to choose from. For single choices, Hindsight shows seven, and one
  decides.
- skdr-eval also gives a verdict from logs and fits scikit-learn workflows closely.

## They also work together

Judge the model with Hindsight first. Then release it with the feature-flag tool you already have, and
let that tool read the share from `GET /api/rollouts/{id}`.

## Sources

| Product | Pages |
|---|---|
| Hindsight | This repository: [the checks](../src/hindsight/gate.py), [the limits](DESIGN.md#known-limits), [the tests](EVIDENCE.md) |
| skdr-eval | [Its README][s]: verdicts, exit codes, HTML reports, MIT |
| Open Bandit Pipeline | [Its README][o]: list of estimators, Apache 2.0 |
| GrowthBook | [Prices and plans][g]: safe rollouts in Pro, own OpenID Connect in Enterprise, 24+ SDKs, support |
| LaunchDarkly | [Guarded rollouts][l], [prices](https://launchdarkly.com/pricing/), [sign-in](https://launchdarkly.com/docs/home/account/sso), [SDKs](https://launchdarkly.com/docs/sdk) |
| Argo Rollouts | [Documentation][a], [dashboard](https://argo-rollouts.readthedocs.io/en/stable/dashboard/), [users](https://github.com/argoproj/argo-rollouts/blob/master/USERS.md) |
| Statsig | [Prices and features](https://www.statsig.com/pricing), [SDKs](https://docs.statsig.com/sdks/getting-started) |
| ai-decision-system | [Its README][d]: decisions from exported A/B totals. Signing was not in a release yet |
| sortition | [Its README][r]: judging and running language-model routers |

[d]: https://github.com/BichengWang/ai-decision-system
[r]: https://github.com/gojiplus/sortition
[s]: https://github.com/dgenio/skdr-eval
[o]: https://github.com/st-tech/zr-obp
[g]: https://www.growthbook.io/pricing
[l]: https://launchdarkly.com/docs/home/releases/guarded-rollouts
[a]: https://argo-rollouts.readthedocs.io/en/stable/
