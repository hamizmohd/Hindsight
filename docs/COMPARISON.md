# Hindsight and the alternatives

Checked on 23 December 2026 against each product's own pages. "Not stated" means that the page we
read does not mention it, not that it is impossible. "Not checked" means that we did not look it up. Please correct this page if something changed.

## In short

- **Choose Hindsight** if you want a yes or no *before* customers see a new decision model, from
  decisions you already logged, on your own machine and for free.
- **Choose GrowthBook, LaunchDarkly or Statsig** if you mainly need to switch features on and off for
  live traffic, in many programming languages, with support.
- **Choose Argo Rollouts** if you release containers on Kubernetes and already have metrics there.
- **Choose Open Bandit Pipeline** if you research new estimators.
- **Look at [ai-decision-system][d]** if you already have A/B test totals and want a signed decision record.
- **Look at [sortition][r]** if language-model routing is all you need.

## Side by side

| | Hindsight | [skdr-eval][s] | [Open Bandit Pipeline][o] | [GrowthBook][g] | [LaunchDarkly][l] | [Argo Rollouts][a] |
|---|---|---|---|---|---|---|
| Judges a model from past logs, without showing it to anyone | Yes | Yes | Yes, as a research library | No | No | No |
| Gives a verdict a pipeline can act on | Yes | Yes | Not stated | During rollout | During rollout | During rollout |
| Blocks a model that hurts one group | Yes | Not stated | Not stated | Not checked | Not checked | Not stated |
| Stops people from retrying until something passes | Yes | Not stated | Not stated | Does not apply | Does not apply | Does not apply |
| Watches the live rollout and says stop | Yes | No | No | Yes | Yes | Yes |
| **Moves the live traffic itself** | For one rollout, with its own router or an OpenFeature tool | No | No | Yes | Yes | Yes |
| Web dashboard | Yes | Not stated, HTML reports | Not stated | Yes | Yes | Yes |
| Ready-made kits for many languages | Python, JavaScript, Java and Go, others through OpenFeature | Python | Python | Yes | Yes | Does not apply |
| Company sign-in | Yes, OpenID Connect | No | No | Yes | Yes | Not stated |
| Support contracts | No | No | No | Yes | Yes | Not stated |
| Price of the part compared here | Free, MIT | Free, MIT | Free, Apache 2.0 | Safe rollouts from $40 per person and month | "Select plans" | Free |

Azure Personalizer, which could also evaluate from past data, was
[retired on 25 August 2026](https://learn.microsoft.com/en-us/azure/ai-services/personalizer/).
`hindsight import` reads the logs it left behind.

## Where Hindsight is stronger

1. **Both halves in one place.** Of the products we reviewed, only Hindsight both judged a model from
   logs and watched its rollout under the same limits. An approval starts exactly one rollout.
2. **It refuses.** Eleven checks look for logs that cannot answer the question, such as wrong
   probabilities, too little overlap or a gain that has already faded.
3. **Groups count.** A good average does not hide a group that loses.
4. **It tells you early.** `hindsight check` says what a log could prove before a model exists, and what is
   missing if the answer is nothing.
5. **Verdicts can be recomputed** by someone else from the files alone, with `hindsight replay`, and **signed**, so
   that anyone with the public key can tell who issued them.
6. **Its error rate is published and repeatable.** Scripts in [benchmarks/](../benchmarks) measure how
   often it approves a model that is exactly on the limit: 4.8%, with 5% allowed.
7. **Nothing leaves your computer** unless you switch on alerts. No account, no key, no upload.

## Where the others are stronger

- They **move traffic** everywhere: many flags, many languages, many regions. Hindsight has one small router. If you use your own and it ignores a stop,
  the bad model stays live and Hindsight cannot see it.
- They have run in **many companies for years**. Hindsight has not been used by a company yet.
- They scale out much further. Several Hindsight servers can share a PostgreSQL database, but its changes are saved
  **one after another**, and a log is judged by the server that got it.
- Open Bandit Pipeline has **more estimators** to choose from. Hindsight shows seven, and one decides.
- skdr-eval also gives a verdict from logs and fits scikit-learn workflows closely.

## They also work together

Judge the model with Hindsight first. Then release it with the feature-flag tool you already have, and
let that tool read the share from `GET /api/rollouts/{id}`.

[d]: https://github.com/BichengWang/ai-decision-system
[r]: https://github.com/gojiplus/sortition
[s]: https://github.com/dgenio/skdr-eval
[o]: https://github.com/st-tech/zr-obp
[g]: https://www.growthbook.io/pricing
[l]: https://launchdarkly.com/docs/home/releases/guarded-rollouts
[a]: https://argo-rollouts.readthedocs.io/en/stable/
