# Hindsight for Go

The same kit as `hindsight.sdk` and `hindsight.router` in Python, for Go 1.22 or newer. It needs nothing but the
standard library.

```
go get github.com/hamizmohd/Hindsight/kits/go/v2@v2.10.2
```

```go
import hindsight "github.com/hamizmohd/Hindsight/kits/go/v2"

// Before a new model exists: log every decision with its true probability.
explorer, err := hindsight.NewExplorer([]string{"small", "large"}, hindsight.WithEpsilon(0.1))
logger, err := hindsight.NewDecisionLogger("decisions")
choice, err := explorer.Choose(map[string]float64{"small": 0.2, "large": 0.7})
id, err := logger.LogDecision(hindsight.Decision{Action: choice.Action, Propensity: choice.Propensity,
	Features: map[string]any{"basket": 41.5}, Unit: user.ID})
err = logger.LogOutcome(id, map[string]float64{"converted": 1}) // when it happens

// During a rollout: send each user to a model, and report what happened.
router, err := hindsight.StartRouter("https://hindsight.example.com", rolloutID,
	hindsight.RouterOptions{Key: os.Getenv("ROUTER_KEY"), Name: "shop"}) // once, when the service starts
reporter, err := hindsight.NewRolloutReporter("https://hindsight.example.com", rolloutID, []string{"converted"},
	24*time.Hour, hindsight.ReporterOptions{Key: os.Getenv("REPORTER_KEY")})
route := router.Route(user.ID) // never waits for the network
if route.Counts {
	err = reporter.Expose(user.ID, route.Arm)
}
err = reporter.Add(user.ID, map[string]float64{"converted": 1})
flushed, err := reporter.Flush(ctx) // every few minutes
router.Close()                      // when the service ends
```

- Many goroutines can share each of these. Make one of each when the service starts.
- `Flush` waits for the server. After an error, call it again. Only results that the server refused as
  impossible are lost, and count as discarded.
- `ChooseFrom` draws only from the actions that your business rules allow. With none allowed it returns an error.
- The router writes one line per change with `log/slog`, unless you set `Warn`.

`DecisionLogger` writes the files that the Python kit reads. Join them into a log with
`hindsight.sdk.DecisionLogger("decisions").export(...)`.

A user meets the same model in every kit. `kits/cases` holds the cases that each kit must pass: `go test` runs them here.

For servers advertising `decision_counts`, record every counted exposure
before executing the model. Send one complete result for each, including
known zeros for every metric. Reconcile against durable assignments before
flushing. Missing results can pause traffic. See the
[reporting contract](../../docs/INTEGRATION.md#6-roll-out-gradually).
