// Run by test_kits.py and test_watching.py: the Go kit in the places that real services use it.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"strings"
	"time"

	hindsight "github.com/hamizmohd/Hindsight/kits/go/v2"
)

func must[T any](value T, err error) T {
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	return value
}

func done(err error) { must(0, err) }

func main() {
	if os.Args[1] == "log" {
		record(os.Args[2])
		return
	}
	url, id, metrics, keys := os.Args[2], os.Args[3], os.Args[4:6], os.Args[6:8]
	options := hindsight.RouterOptions{Key: keys[0], Name: "go", Warn: func(string) {}}
	if os.Args[1] == "service" { // A busy test computer may answer late. If no answer comes at all, the test shows why.
		options.Timeout, options.Warn = 30*time.Second, func(m string) { fmt.Fprintln(os.Stderr, m) }
	}
	router := must(hindsight.StartRouter(url, id, options))
	reporter := must(hindsight.NewRolloutReporter(url, id, metrics, 0, hindsight.ReporterOptions{Key: keys[1]}))
	said := map[string]any{}
	if os.Args[1] == "service" {
		service(router, reporter, url+"/api/rollouts/"+id+"/abort", metrics, keys[1], said)
	} else {
		watch(router, reporter, metrics, said)
	}
	router.Close()
	said["state"], said["share"], said["arm"] = router.State(), router.Share(), router.Route("u1").Arm
	fmt.Println(string(must(json.Marshal(said))))
}

func record(folder string) {
	explorer := must(hindsight.NewExplorer([]string{"a", "b"}))
	logger := must(hindsight.NewDecisionLogger(folder))
	for i := 0; i < 50; i++ {
		chosen := must(explorer.Choose(map[string]float64{"a": float64(i % 3), "b": 1}))
		id := must(logger.LogDecision(hindsight.Decision{
			Action: chosen.Action, Propensity: chosen.Propensity, Unit: fmt.Sprint("u", i), At: time.Unix(int64(100+i), 0),
			Features: map[string]any{"big": 1 << 60, "half": float64(i) / 2, "city": "Zürich"},
		}))
		done(logger.LogOutcomeAt(time.Unix(int64(101+i), 0), id, map[string]float64{"clicked": float64((i + 1) % 2)}))
	}
	done(logger.Close())
}

func expose(router *hindsight.Router, reporter *hindsight.RolloutReporter, unit string) {
	route := router.Route(unit)
	if !route.Counts {
		panic("not counted")
	}
	done(reporter.Expose(unit, route.Arm))
}

func service(router *hindsight.Router, reporter *hindsight.RolloutReporter, abort string, metrics []string, key string, said map[string]any) {
	ctx := context.Background()
	must(reporter.Flush(ctx))
	for i := 0; i < 1000; i++ {
		unit := fmt.Sprint("u", i)
		expose(router, reporter, unit)
		done(reporter.Add(unit, map[string]float64{metrics[0]: float64(i % 2), metrics[1]: 0}))
	}
	sent := must(reporter.Flush(ctx))
	said["candidate"], said["control"] = sent.SentCandidate, sent.SentControl
	router.Look()
	stop := must(http.NewRequest("POST", abort, strings.NewReader(`{"reason":"x"}`)))
	stop.Header.Set("Content-Type", "application/json")
	stop.Header.Set("Authorization", "Bearer "+key)
	if answer := must(http.DefaultClient.Do(stop)); answer.StatusCode != 200 {
		panic(answer.Status)
	}
	router.Look()
}

func watch(router *hindsight.Router, reporter *hindsight.RolloutReporter, metrics []string, said map[string]any) {
	var sent [][]int
	for visit := 0; visit < 3; visit++ {
		for i := 0; i < 2500; i++ {
			unit := fmt.Sprint("u", i)
			expose(router, reporter, unit)
			done(reporter.Add(unit, map[string]float64{metrics[0]: 0, metrics[1]: 0}))
		}
		flushed := must(reporter.Flush(context.Background()))
		sent = append(sent, []int{flushed.SentCandidate, flushed.SentControl, int(flushed.Stage)})
	}
	said["sent"] = sent
}
