package hindsight

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const secret = "hsk_1_topsecret"

var users = func() (out []string) {
	for i := 0; i < 400; i++ {
		out = append(out, fmt.Sprintf("u%d", i))
	}
	return out
}()

func same(t *testing.T, want, got any, where string) {
	t.Helper()
	if !reflect.DeepEqual(want, got) {
		t.Fatalf("%s: want %v, got %v", where, want, got)
	}
}

func good[T any](value T, err error) func(*testing.T) T {
	return func(t *testing.T) T {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return value
	}
}

func refuses(t *testing.T, err error, what string) {
	t.Helper()
	var problem *ContractError
	if !errors.As(err, &problem) {
		t.Fatalf("%s: want a ContractError, got %v", what, err)
	}
}

// cases are shared by all kits. They are not part of the module, so a copy of it does without.
func cases(t *testing.T, name string, into any) {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("..", "cases", name+".json"))
	if errors.Is(err, os.ErrNotExist) && os.Getenv("HINDSIGHT_CASES") == "" {
		t.Skip("the shared cases are not here")
	}
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, into); err != nil {
		t.Fatal(err)
	}
}

type asked struct {
	method, key, text string
	body              map[string]any
}

type fake struct {
	*httptest.Server
	mu  sync.Mutex
	all []asked
}

// serve answers with a status or an object.
func serve(t *testing.T, answer func(asked) any) *fake {
	f := &fake{}
	f.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		text, _ := io.ReadAll(r.Body)
		one := asked{method: r.Method, key: r.Header.Get("Authorization"), text: string(text)}
		_ = json.Unmarshal(text, &one.body)
		f.mu.Lock()
		f.all = append(f.all, one)
		f.mu.Unlock()
		said := answer(one)
		w.Header().Set("Location", "http://127.0.0.1:1/")
		if status, ok := said.(int); ok {
			w.WriteHeader(status)
			said = map[string]any{"detail": fmt.Sprintf("no, %s, %d", secret, status)}
		}
		_ = json.NewEncoder(w).Encode(said)
	}))
	t.Cleanup(f.Close)
	return f
}

func (f *fake) requests() []asked {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]asked(nil), f.all...)
}

func (f *fake) posts() (out []asked) {
	for _, a := range f.requests() {
		if a.method == http.MethodPost {
			out = append(out, a)
		}
	}
	return out
}

func running(share float64) map[string]any {
	return map[string]any{"id": "r1", "state": "running", "traffic_share": share}
}

func quiet(string) {}

func TestAssignsEveryUnitAsThePythonKitDoes(t *testing.T) {
	var all []struct {
		Unit, Salt string
		Position   float64
	}
	cases(t, "assign", &all)
	for _, c := range all {
		same(t, Control, good(Assign(c.Unit, c.Salt, c.Position))(t), c.Unit)
		same(t, Candidate, good(Assign(c.Unit, c.Salt, c.Position+1.0/(1<<53)))(t), c.Unit) // positions are multiples
	}
	same(t, Control, good(Assign("u", "s", 0))(t), "0")
	same(t, Candidate, good(Assign("u", "s", 1))(t), "1")
	for _, wrong := range []struct {
		unit, salt string
		share      float64
	}{{"", "s", 1}, {"\xff", "s", 1}, {"u", "", 1}, {"u", "s", 1.1}, {"u", "s", -0.1}, {"u", "s", math.NaN()}} {
		arm, err := Assign(wrong.unit, wrong.salt, wrong.share)
		refuses(t, err, fmt.Sprint(wrong))
		same(t, Control, arm, "arm")
	}
}

func TestExploresWithTheSameProbabilities(t *testing.T) {
	var all []struct {
		Actions, Allowed []string
		Scores           []float64
		Options          struct {
			Strategy                    string
			Epsilon, Temperature, Floor *float64
		}
		Probabilities map[string]float64
	}
	cases(t, "explorer", &all)
	for i, c := range all {
		var options []ExplorerOption
		if c.Options.Strategy == "softmax" {
			options = append(options, WithSoftmax(*c.Options.Temperature))
		} else if c.Options.Epsilon != nil {
			options = append(options, WithEpsilon(*c.Options.Epsilon))
		}
		if c.Options.Floor != nil {
			options = append(options, WithFloor(*c.Options.Floor))
		}
		explorer, scores := good(NewExplorer(c.Actions, options...))(t), map[string]float64{}
		for i, action := range c.Actions {
			scores[action] = c.Scores[i]
		}
		found := map[string]float64{}
		if c.Allowed == nil {
			found = good(explorer.Probabilities(scores))(t)
		} else {
			found = good(explorer.ChooseFrom(c.Allowed, scores))(t).Probabilities
		}
		for action, want := range c.Probabilities {
			if math.Abs(found[action]-want) > 1e-15 {
				t.Fatalf("case %d, %s: want %v, got %v", i, action, want, found[action])
			}
		}
	}
}

func TestDrawsWithTheseProbabilities(t *testing.T) {
	scores := map[string]float64{"a": 1, "b": 0, "c": 0}
	for _, c := range []struct {
		drawn   float64
		allowed []string
		want    string
	}{{0, []string{"a", "c"}, "a"}, {0.95, []string{"a", "c"}, "c"}, {1, []string{"a", "b"}, "b"}} {
		explorer := good(NewExplorer([]string{"a", "b", "c"}, WithEpsilon(0), WithFloor(0.1),
			WithRandom(func() float64 { return c.drawn })))(t)
		choice := good(explorer.ChooseFrom(c.allowed, scores))(t)
		same(t, c.want, choice.Action, "drawn")
		same(t, choice.Probabilities[c.want], choice.Propensity, "propensity")
	}
	explorer := good(NewExplorer([]string{"a", "b"}))(t)
	drawn := 0
	for i := 0; i < 4000; i++ {
		if good(explorer.Choose(map[string]float64{"a": 1, "b": 0}))(t).Action == "b" {
			drawn++
		}
	}
	if drawn < 140 || drawn > 320 { // 236 expected: 5.9%, give or take 6 standard errors
		t.Fatalf("b was drawn %d times", drawn)
	}
	for _, scores := range []map[string]float64{{"a": 1}, {"a": 1, "c": 2}, {"a": 1, "b": math.NaN()}} {
		_, err := explorer.Choose(scores)
		refuses(t, err, fmt.Sprint(scores))
	}
	for _, allowed := range [][]string{nil, {}, {"z"}} { // nothing allowed is not the same as everything
		_, err := explorer.ChooseFrom(allowed, map[string]float64{"a": 1, "b": 0})
		refuses(t, err, fmt.Sprint(allowed))
	}
	for _, actions := range [][]string{nil, {"a"}, {"a", "a"}, {"a", ""}} {
		_, err := NewExplorer(actions)
		refuses(t, err, fmt.Sprint(actions))
	}
	for i, option := range []ExplorerOption{WithEpsilon(2), WithSoftmax(0), WithSoftmax(math.NaN()), WithFloor(0.6), WithFloor(0)} {
		_, err := NewExplorer([]string{"a", "b"}, option)
		refuses(t, err, fmt.Sprint("option ", i))
	}
}

func TestRouterCases(t *testing.T) {
	type step struct {
		Answer  any
		Refuse  int
		Wait    float64
		State   State
		Share   float64
		Counts  bool
		Reports []string
	}
	var all []struct {
		Name  string
		Steps []step
	}
	cases(t, "router", &all)
	for _, c := range all {
		t.Run(c.Name, func(t *testing.T) {
			current, at := c.Steps[0], 1000.0
			f := serve(t, func(a asked) any {
				if a.method == http.MethodPost && current.Refuse != 0 {
					return current.Refuse
				}
				if status, ok := current.Answer.(float64); ok {
					return int(status)
				}
				view := map[string]any{"id": "r1"}
				for k, v := range current.Answer.(map[string]any) {
					view[k] = v
				}
				return view
			})
			router := good(StartRouter(f.URL, "r1", RouterOptions{Refresh: 30 * time.Second, Warn: quiet,
				clock: func() times { return times{at, at} }}))(t)
			defer router.Close()
			for i, next := range c.Steps {
				where, before := fmt.Sprint("step ", i), 0
				current = next
				at += next.Wait
				if i > 0 {
					before = len(f.posts())
					router.Look()
				}
				same(t, next.State, router.State(), where)
				same(t, next.Share, router.Share(), where)
				for _, user := range users {
					same(t, Route{good(Assign(user, "r1", next.Share))(t), next.Counts}, router.Route(user), where)
				}
				if next.Reports != nil {
					said := []string{}
					for _, a := range f.posts()[before:] {
						said = append(said, a.body["state"].(string))
					}
					same(t, next.Reports, said, where)
				}
			}
		})
	}
}

func TestRouterTellsWhatItDidAndNoUserIDs(t *testing.T) {
	f, said := serve(t, func(asked) any { return running(0.5) }), []string{}
	router := good(StartRouter(f.URL, "r1", RouterOptions{Key: secret, Name: "shop", Warn: func(m string) { said = append(said, m) }}))(t)
	candidate := 0
	for _, user := range users {
		if router.Route(user).Arm == Candidate {
			candidate++
		}
	}
	for _, nobody := range []string{"", "\xff"} {
		same(t, Route{Control, false}, router.Route(nobody), "nobody")
	}
	router.Close()
	router.Close()
	all := f.requests()
	last := all[len(all)-1]
	same(t, []any{float64(candidate), float64(402 - candidate), 2.0, true, "shop", 60.0}, []any{last.body["candidate"],
		last.body["control"], last.body["without_id"], last.body["leaving"], last.body["name"], last.body["max_age"]}, "report")
	same(t, "Bearer "+secret, last.key, "key")
	same(t, 3, len(all), "requests")
	same(t, 2, len(said), "warnings")
	for _, a := range all {
		if strings.Contains(a.text, "u399") {
			t.Fatal("a user id was sent")
		}
	}
}

func together(count int, work func(int)) {
	var all sync.WaitGroup
	for i := 0; i < count; i++ {
		all.Add(1)
		go func() {
			defer all.Done()
			work(i)
		}()
	}
	all.Wait()
}

func TestManyGoroutinesShareARouter(t *testing.T) {
	var full atomic.Bool
	f := serve(t, func(asked) any {
		if full.Load() {
			return running(1)
		}
		return running(0.5)
	})
	router := good(StartRouter(f.URL, "r1", RouterOptions{Warn: quiet}))(t)
	var routed atomic.Int64
	together(8, func(int) {
		for i := 0; i < 20000; i++ {
			if router.Route(users[i%400]).Counts {
				routed.Add(1)
			}
			if i%5000 == 0 {
				router.Look()
			}
		}
	})
	router.Look()
	same(t, int64(160000), routed.Load(), "routed")
	all := f.requests()
	last := all[len(all)-1].body
	same(t, 160000.0, last["candidate"].(float64)+last["control"].(float64), "counted")
	full.Store(true)
	router.Look()
	router.Route("u1")
	router.Close()
	all = f.requests()
	last = all[len(all)-1].body
	same(t, []any{1.0, 0.0}, []any{last["candidate"], last["control"]}, "counts anew")
}

func TestALateRequestDoesNotWipeTheNewCounts(t *testing.T) {
	share, change := 0.5, false
	f := serve(t, func(asked) any { return running(share) })
	var router *Router
	router = good(StartRouter(f.URL, "r1", RouterOptions{Warn: quiet, clock: func() times {
		if change { // the share changes while a request is on its way
			change, share = false, 1
			router.Look()
			for _, user := range users[:3] {
				router.Route(user)
			}
		}
		return times{}
	}}))(t)
	change = true
	router.Route("late")
	router.Close()
	all := f.requests()
	last := all[len(all)-1].body
	same(t, []any{3.0, 0.0}, []any{last["candidate"], last["control"]}, "the new counts")
}

func TestAListenerThatPanicsDoesNotStopTheRouter(t *testing.T) {
	f := serve(t, func(asked) any { return running(1) })
	router := good(StartRouter(f.URL, "r1", RouterOptions{Warn: func(string) { panic("listener") }}))(t)
	defer router.Close()
	same(t, Candidate, router.Route("u").Arm, "arm")
	same(t, Route{Control, false}, router.Route("\xff"), "not UTF-8")
}

func TestFollowsByItselfAndStopsWhenClosed(t *testing.T) {
	var stopped atomic.Bool
	f := serve(t, func(asked) any {
		if stopped.Load() {
			return map[string]any{"id": "r1", "state": "rolled_back", "traffic_share": 0}
		}
		return running(1)
	})
	router := good(StartRouter(f.URL, "r1", RouterOptions{Refresh: 20 * time.Millisecond, Warn: quiet}))(t)
	same(t, Running, router.State(), "at first")
	stopped.Store(true)
	for i := 0; i < 500 && router.State() != RolledBack; i++ {
		time.Sleep(10 * time.Millisecond)
	}
	same(t, Route{Control, false}, router.Route("u1"), "after the stop")
	router.Close()
	before := len(f.requests())
	time.Sleep(150 * time.Millisecond)
	same(t, before, len(f.requests()), "requests after closing")
}

func TestALookThatWaitedForTheGoodbyeAsksNothing(t *testing.T) {
	f := serve(t, func(asked) any {
		return map[string]any{"id": "r1", "state": "rolled_back", "traffic_share": 0}
	})
	var started atomic.Pointer[Router]
	var once sync.Once
	reached, goOn := make(chan struct{}), make(chan struct{})
	router := good(StartRouter(f.URL, "r1", RouterOptions{Refresh: 20 * time.Millisecond, Warn: quiet, clock: func() times {
		// After a stop, the follower reads the clock once without the lock, just before it looks. Hold it there.
		if r := started.Load(); r != nil && r.looking.TryLock() {
			r.looking.Unlock()
			once.Do(func() {
				close(reached)
				<-goOn
			})
		}
		return times{}
	}}))(t)
	started.Store(router)
	<-reached
	router.Close()
	before := len(f.requests())
	close(goOn)
	time.Sleep(150 * time.Millisecond)
	same(t, before, len(f.requests()), "requests after the goodbye")
}

func TestRefusesUnsafeOrWrongSettings(t *testing.T) {
	for _, c := range []struct {
		url, id string
		options RouterOptions
	}{
		{"ftp://x", "r1", RouterOptions{}}, {"", "r1", RouterOptions{}}, {"https://me:pw@x", "r1", RouterOptions{}},
		{"http://example.com", "r1", RouterOptions{Key: "abcd"}}, {"https://x", "r1", RouterOptions{Key: "a b"}},
		{"https://x", "", RouterOptions{}}, {"https://x", "r1", RouterOptions{Refresh: 40 * time.Second}},
		{"https://x", "r1", RouterOptions{Refresh: -1}}, {"https://x", "r1", RouterOptions{MaxAge: 25 * time.Hour}},
		{"https://x", "r1", RouterOptions{Name: "\n"}}, {"https://x", "r1", RouterOptions{Name: strings.Repeat("x", 101)}},
		{"https://x", "r1", RouterOptions{Timeout: -1}},
	} {
		_, err := StartRouter(c.url, c.id, c.options)
		refuses(t, err, fmt.Sprint(c.url, c.id, c.options.Key, c.options.Name))
	}
	for _, metrics := range [][]string{nil, {""}, {"m", "m"}} {
		_, err := NewRolloutReporter("https://x", "r1", metrics, 0, ReporterOptions{})
		refuses(t, err, fmt.Sprint(metrics))
	}
	_, err := NewRolloutReporter("https://x", "r1", []string{"m"}, -1, ReporterOptions{})
	refuses(t, err, "window")
}

func TestNeverShowsTheKeyAndFollowsNoRedirect(t *testing.T) {
	f := serve(t, func(asked) any { return 302 })
	reporter := good(NewRolloutReporter(f.URL, "r1", []string{"m"}, 0, ReporterOptions{Key: secret}))(t)
	_, err := reporter.Flush(context.Background())
	var problem *ReportError
	if !errors.As(err, &problem) || problem.Status != 302 || strings.Contains(err.Error(), "topsecret") || !strings.Contains(err.Error(), "***") {
		t.Fatal(err)
	}
	same(t, 1, len(f.requests()), "requests")
}

func TestGivesUpOnAnAnswerThatNeverEnds(t *testing.T) {
	listener := good(net.Listen("tcp", "127.0.0.1:0"))(t)
	defer listener.Close()
	go func() {
		for {
			one, err := listener.Accept()
			if err != nil {
				return
			}
			_, _ = one.Write([]byte("HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{"))
		}
	}()
	before := time.Now()
	router := good(StartRouter("http://"+listener.Addr().String(), "r1", RouterOptions{Timeout: 200 * time.Millisecond, Warn: quiet}))(t)
	if time.Since(before) > 5*time.Second {
		t.Fatal("waited too long")
	}
	same(t, Route{Control, false}, router.Route("u"), "unknown")
	router.Close()
	reporter := good(NewRolloutReporter("http://"+listener.Addr().String(), "r1", []string{"m"}, 0, ReporterOptions{}))(t)
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	if _, err := reporter.Flush(ctx); !errors.Is(err, context.DeadlineExceeded) || time.Since(before) > 5*time.Second {
		t.Fatal(err)
	}
}

func TestACancelledFlushDoesNotWaitForTheNextTry(t *testing.T) {
	f := serve(t, func(asked) any { return 500 })
	reporter := good(NewRolloutReporter(f.URL, "r1", []string{"m"}, 0, ReporterOptions{Backoff: 10 * time.Second}))(t)
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	before := time.Now()
	if _, err := reporter.Flush(ctx); !errors.Is(err, context.DeadlineExceeded) || time.Since(before) > 5*time.Second {
		t.Fatal(err, time.Since(before))
	}
	same(t, 1, len(f.requests()), "tries")
}

func described(stage int, metrics ...string) map[string]any {
	names := []map[string]any{}
	for _, metric := range metrics {
		names = append(names, map[string]any{"name": metric})
	}
	return map[string]any{"state": "running", "stage": stage, "traffic_share": 0.5, "metrics": names}
}

func TestReporterDecisionCounts(t *testing.T) {
	view := described(0, "a")
	view["decision_counts"] = true
	f := serve(t, func(a asked) any { return view })
	r := good(NewRolloutReporter(f.URL, "r1", []string{"a"}, 0, ReporterOptions{}))(t)
	for _, err := range []error{
		r.Expose("x", Candidate), r.Add("x", map[string]float64{"a": 1}),
		r.Expose("x", Candidate), r.Add("x", map[string]float64{"a": 2}),
		r.Expose("y", Control),
	} {
		if err != nil {
			t.Fatal(err)
		}
	}
	good(r.Flush(context.Background()))(t)
	body := f.posts()[0].body
	same(t, map[string]any{
		"count": 1.0, "assigned": 1.0, "total": []any{3.0}, "total_squares": []any{9.0},
		"decisions": 2.0, "decision_squares": 4.0, "decision_products": []any{6.0}, "reported": 2.0,
	}, body["candidate"], "repeat decisions")
	control := body["control"].(map[string]any)
	same(t, 1.0, control["decisions"], "exposed")
	same(t, 0.0, control["reported"], "missing")
}

func TestReporterSendsEachUnitOnce(t *testing.T) {
	ctx, at, view := context.Background(), 0.0, any(described(0, "b", "a"))
	var fail atomic.Int64
	f := serve(t, func(a asked) any {
		if a.method == http.MethodPost && fail.Add(-1) >= 0 {
			return 500
		}
		return view
	})
	reporter := good(NewRolloutReporter(f.URL, "r1", []string{"a", "b"}, 10*time.Second,
		ReporterOptions{Retries: 1, Backoff: 1, clock: func() float64 { return at }}))(t)
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	must(reporter.Expose("x", Candidate))
	must(reporter.Expose("y", Control))
	must(reporter.Expose("both", Control))
	must(reporter.Expose("both", Candidate))
	must(reporter.Add("x", map[string]float64{"a": 1, "b": 1}))
	must(reporter.Add("x", map[string]float64{"a": 2}))
	must(reporter.Add("nobody", map[string]float64{"a": 1}))
	same(t, int64(2), reporter.Ignored(), "ignored")
	refuses(t, reporter.Expose("x", "other"), "arm")
	refuses(t, reporter.Expose("", Control), "no id")
	refuses(t, reporter.Add("x", map[string]float64{"c": 1}), "metric")
	refuses(t, reporter.Add("x", map[string]float64{"a": 1e51}), "large")
	refuses(t, reporter.Add("x", map[string]float64{"a": math.NaN()}), "NaN")
	same(t, 2, good(reporter.Flush(ctx))(t).Pending, "pending")
	at = 10
	fail.Store(3)
	_, err := reporter.Flush(ctx)
	var problem *ReportError
	if !errors.As(err, &problem) || problem.Status != 500 {
		t.Fatal(err)
	}
	same(t, Flushed{State: Running, TrafficShare: 0.5, SentCandidate: 1, SentControl: 1}, good(reporter.Flush(ctx))(t), "flushed")
	sent := f.posts()
	same(t, 4, len(sent), "tries")
	for _, one := range sent {
		same(t, sent[0].text, one.text, "the same text every time, so it counts once")
	}
	same(t, map[string]any{"count": 1.0, "total": []any{1.0, 3.0}, "total_squares": []any{1.0, 9.0}}, sent[0].body["candidate"], "candidate")
	same(t, map[string]any{"count": 1.0, "total": []any{0.0, 0.0}, "total_squares": []any{0.0, 0.0}}, sent[0].body["control"], "control")
	must(reporter.Expose("x", Candidate))
	same(t, int64(3), reporter.Ignored(), "comes back after it was sent")
	same(t, 0, good(reporter.Flush(ctx))(t).Pending, "not sent twice")
	must(reporter.Expose("z", Control))
	view = described(1, "b", "a")
	same(t, 1, good(reporter.Flush(ctx))(t).Discarded, "discarded")
	must(reporter.Expose("z", Control))
	same(t, int64(4), reporter.Ignored(), "ignored")
	view = described(1, "a")
	_, err = reporter.Flush(ctx)
	refuses(t, err, "other metrics")
	view = map[string]any{"state": "running"}
	if _, err = reporter.Flush(ctx); !errors.As(err, &problem) {
		t.Fatal(err)
	}
}

func TestAClosedRolloutDropsWhatWasNotSent(t *testing.T) {
	f := serve(t, func(a asked) any {
		if a.method == http.MethodPost {
			return 409
		}
		return described(0, "a")
	})
	reporter := good(NewRolloutReporter(f.URL, "r1", []string{"a"}, 0, ReporterOptions{}))(t)
	_ = reporter.Expose("x", Candidate)
	if _, err := reporter.Flush(context.Background()); err == nil {
		t.Fatal("no error")
	}
	same(t, 1, good(reporter.Flush(context.Background()))(t).Discarded, "discarded")
	same(t, 1, len(f.posts()), "sent only once")
}

func TestARefusedReportDoesNotHoldUpTheNextOne(t *testing.T) {
	var refused atomic.Bool
	f := serve(t, func(a asked) any {
		if a.method == http.MethodPost && !refused.Swap(true) {
			return 422
		}
		return described(0, "a")
	})
	reporter := good(NewRolloutReporter(f.URL, "r1", []string{"a"}, 0, ReporterOptions{}))(t)
	_ = reporter.Expose("x", Candidate)
	if _, err := reporter.Flush(context.Background()); err == nil {
		t.Fatal("no error")
	}
	_ = reporter.Expose("y", Control)
	done := good(reporter.Flush(context.Background()))(t)
	same(t, 1, done.Discarded, "discarded")
	same(t, 1, done.SentControl, "sent")
}

func TestManyGoroutinesUseAReporterWhileItSends(t *testing.T) {
	f := serve(t, func(asked) any { return described(0, "a") })
	reporter := good(NewRolloutReporter(f.URL, "r1", []string{"a"}, 0, ReporterOptions{}))(t)
	together(8, func(me int) {
		for i := 0; i < 2000; i++ {
			id := fmt.Sprintf("%d-%d", me, i)
			_ = reporter.Expose(id, []Arm{Candidate, Control}[i%2])
			_ = reporter.Add(id, map[string]float64{"a": 1})
			if i%500 == 0 {
				_, _ = reporter.Flush(context.Background())
			}
		}
	})
	good(reporter.Flush(context.Background()))(t)
	sent := 0.0
	for _, one := range f.posts() {
		for _, arm := range []string{"candidate", "control"} {
			sent += one.body[arm].(map[string]any)["count"].(float64)
		}
	}
	same(t, 16000.0, sent, "units sent")
}

func TestLoggerRefusesWhatCouldNotBeUsedLater(t *testing.T) {
	folder := t.TempDir()
	logger := good(NewDecisionLogger(folder))(t)
	for _, d := range []Decision{
		{Action: "a"}, {Action: "a", Propensity: 1.1}, {Action: "a", Propensity: math.NaN()}, {Propensity: 0.5},
		{Action: "a", Propensity: 0.5, Unit: "\xff"}, {Action: "a", Propensity: 0.5, Features: map[string]any{"": 1}},
		{Action: "a", Propensity: 0.5, Features: map[string]any{"x": nil}},
		{Action: "a", Propensity: 0.5, Features: map[string]any{"x": math.Inf(1)}},
		{Action: "a", Propensity: 0.5, Features: map[string]any{"x": "\xff"}},
		{Action: "a", Propensity: 0.5, Features: map[string]any{"x": []int{1}}},
	} {
		_, err := logger.LogDecision(d)
		refuses(t, err, fmt.Sprint(d))
	}
	refuses(t, logger.LogOutcome("x", nil), "no outcomes")
	refuses(t, logger.LogOutcome("", map[string]float64{"y": 1}), "no id")
	refuses(t, logger.LogOutcome("x", map[string]float64{"y": math.NaN()}), "NaN")
	same(t, 0, len(good(os.ReadDir(folder))(t)), "files")
}

func TestManyGoroutinesShareALogger(t *testing.T) {
	folder := t.TempDir()
	logger := good(NewDecisionLogger(folder))(t)
	together(8, func(int) {
		for i := 0; i < 200; i++ {
			id, err := logger.LogDecision(Decision{Action: "a", Propensity: 0.5, Features: map[string]any{"n": int64(1) << 60, "f": float32(0.5), "b": true}})
			if err == nil {
				err = logger.LogOutcome(id, map[string]float64{"y": 1})
			}
			if err != nil {
				t.Error(err)
			}
		}
	})
	if err := logger.Close(); err != nil {
		t.Fatal(err)
	}
	files := good(os.ReadDir(folder))(t)
	same(t, 2, len(files), "one file per kind")
	lines := strings.Split(strings.TrimSpace(string(good(os.ReadFile(filepath.Join(folder, files[0].Name())))(t))), "\n")
	same(t, 1600, len(lines), "decisions")
	for _, line := range lines {
		if !json.Valid([]byte(line)) || !strings.Contains(line, `"x":{"b":1,"f":0.5,"n":1152921504606846976}`) {
			t.Fatal(line)
		}
	}
}
