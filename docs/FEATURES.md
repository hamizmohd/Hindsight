# Everything Hindsight can do

[SCOPE.md](SCOPE.md) says which of these are the core and which are extras.

| Question | Where |
|---|---|
| Can it read the logs I already have? | `hindsight import`: JSON lines, SQLite, folders, Vowpal Wabbit, Azure Personalizer |
| Is my log good enough, before I build a model? | `hindsight check` |
| Is the new model better, on every metric that matters? | `hindsight evaluate` |
| Does it hurt one group while the average improves? | segments in the policy, also combined (`pairs = true`) |
| Is the log still like today's traffic? | freshness check, `--recent` |
| How wrong may the logged probabilities be before the answer flips? | every report on single choices |
| Would another method say the same? | second opinions, every report on single choices |
| Which of these candidates should ship? | `hindsight compare`. For more than three, raise `candidate_budget` before the log is first used |
| Is there a better policy hiding in the log? | `hindsight improve` |
| Is it going well in production? May I look every hour? | `hindsight rollout`, Rollouts page |
| Has the new model aged since everyone got it? | `--holdback`, Rollouts page |
| Does the verdict still hold on this week's log? | `hindsight recheck`, or the model's page |
| Our service is not in Python | Kits for [JavaScript and TypeScript](../kits/javascript), for [Java](../kits/java) and for [Go](../kits/go), OpenFeature, or `hindsight route` for the rest |
| What happened to this model so far? | Its own page: every verdict, rollout and change of rules |
| Did the traffic really stop? | The rollout page, from what each router reports |
| Who sends the users to the right model? | `hindsight route`, `hindsight.router` in Python, or your nginx with [ready settings](../kits/nginx/hindsight.conf) |
| Can someone else confirm the verdict from the files alone? | `hindsight replay` |
| Did our team really issue this verdict? | `hindsight verify`, with the public key alone |
| Who approved what, and was it changed later? | `hindsight audit verify`, Audit page |

It handles single choices, ranked lists and numbers such as prices. That includes routers that choose a
language model per request: `hindsight demo llm-router` asks whether sending easy requests to a small
model saves money without worse answers.

In a deployment pipeline the exit code is the decision: 0 approve, 1 block, 2 not enough evidence. 3 means an error,
never a verdict. [action.yml](../action.yml) wraps this as a GitHub Action, and
[INTEGRATION.md](INTEGRATION.md#in-github-actions) shows how to use it.
