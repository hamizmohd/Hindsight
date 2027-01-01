package hindsight

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"slices"
	"sync"
	"time"
)

const largest = 1e50 // its square must still be a finite number

// ReporterOptions may all be left out.
type ReporterOptions struct {
	Key       string        // an access key; `hindsight keys create --role submitter` makes one
	Timeout   time.Duration // for one request to the server; 10 seconds
	Retries   int           // how often a request is repeated; 3, and none if negative
	Backoff   time.Duration // the pause before the first repetition, which then doubles; half a second
	AllowHTTP bool          // allow a key over plain http to another computer

	clock func() float64
}

type unit struct {
	arm                  Arm
	since                float64
	totals               map[string]float64
	decisions, reported  int64
	switched, incomplete bool
}

type batch struct {
	candidate, control int
	body               []byte // kept, so that a retry can never count twice
}

// RolloutReporter adds up what each unit did in each arm and posts it to a running rollout. Each unit
// is sent once, a window after it was first seen. Keep a single reporter per rollout. Flush does not
// hold up the others. State is in memory. It goes on after a rollout that keeps a holdback. Then each
// unit counts once per period.
type RolloutReporter struct {
	server  *connection
	url     string
	metrics []string
	window  float64
	clock   func() float64

	flushing sync.Mutex
	stage    *int64 // guarded by flushing, like the next two
	period   int64
	outbox   *batch

	mu        sync.Mutex
	pending   map[string]*unit // guarded by mu, like the rest
	sent      map[string]bool
	discarded int
	ignored   int64
}

// NewRolloutReporter needs the names that the rollout measures, and how long after a unit is first
// seen its totals are sent.
func NewRolloutReporter(baseURL, rolloutID string, metrics []string, window time.Duration, options ReporterOptions) (*RolloutReporter, error) {
	if len(metrics) == 0 {
		return nil, wrong("metrics must list the rollout's metric names, each once")
	}
	for i, metric := range metrics {
		if err := text(metric, "a metric name"); err != nil {
			return nil, err
		}
		if slices.Contains(metrics[:i], metric) {
			return nil, wrong("metrics must list the rollout's metric names, each once")
		}
	}
	if window < 0 {
		return nil, wrong("window must not be negative")
	}
	if options.Timeout == 0 {
		options.Timeout = 10 * time.Second
	}
	if options.Retries == 0 {
		options.Retries = 3
	}
	if options.Backoff == 0 {
		options.Backoff = 500 * time.Millisecond
	}
	if options.clock == nil {
		options.clock = func() float64 { return time.Since(began).Seconds() }
	}
	server, err := connect(baseURL, options.Key, options.Timeout, max(0, options.Retries), options.Backoff, options.AllowHTTP)
	if err != nil {
		return nil, err
	}
	address, err := server.rolloutURL(rolloutID)
	if err != nil {
		return nil, err
	}
	return &RolloutReporter{
		server: server, url: address, metrics: slices.Clone(metrics), window: window.Seconds(), clock: options.clock,
		period: -1, pending: map[string]*unit{}, sent: map[string]bool{},
	}, nil
}

// Ignored counts records for units already sent, discarded or never exposed.
func (r *RolloutReporter) Ignored() int64 {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.ignored
}

// Expose registers every routed decision, including repeated users.
func (r *RolloutReporter) Expose(unitID string, arm Arm) error {
	if arm != Candidate && arm != Control {
		return wrong("arm must be Candidate or Control")
	}
	if err := text(unitID, "unitID"); err != nil {
		return err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	u := r.pending[unitID]
	switch {
	case r.sent[unitID]:
		r.ignored++
	case u == nil:
		r.pending[unitID] = &unit{arm: arm, since: r.clock(), totals: map[string]float64{}, decisions: 1}
	default:
		u.decisions++
		if u.arm != arm {
			u.switched = true
			r.ignored++
		}
	}
	return nil
}

// Add supplies every metric once for one exposed decision, including known zeros.
func (r *RolloutReporter) Add(unitID string, outcomes map[string]float64) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	u := r.pending[unitID]
	for name, value := range outcomes {
		if !slices.Contains(r.metrics, name) {
			return wrong("unknown metric %q", name)
		}
		if err := finite(value, "outcome "+name); err != nil {
			return err
		}
		if u != nil && math.Abs(u.totals[name]+value) > largest {
			return wrong("a unit's total may be at most %g", largest)
		}
	}
	if u == nil {
		r.ignored++
		return nil
	}
	for name, value := range outcomes {
		u.totals[name] += value
	}
	if len(outcomes) != len(r.metrics) || u.reported >= u.decisions {
		u.incomplete = true
	} else {
		u.reported++
	}
	return nil
}

// view is what the server says about a rollout.
type view struct {
	DecisionCounts bool            `json:"decision_counts"`
	State          State           `json:"state"`
	Stage          *int64          `json:"stage"`
	Share          *float64        `json:"traffic_share"`
	ReportStage    json.RawMessage `json:"report_stage"`
	Watching       bool            `json:"watching"`
	Period         *int64          `json:"period"`
	Metrics        []struct {
		Name string `json:"name"`
	} `json:"metrics"`
	Decision *struct {
		Action string `json:"action"`
	} `json:"decision"`
}

// reportStage is the stage that wants results now, or nil. Servers before 2.2 do not say.
func (v *view) reportStage() *int64 {
	if v.ReportStage != nil {
		var stage *int64
		_ = json.Unmarshal(v.ReportStage, &stage) // null and nonsense are both nil
		return stage
	}
	if v.State == Running {
		return v.Stage
	}
	return nil
}

func (r *RolloutReporter) discard() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.discarded += len(r.pending)
	for unitID := range r.pending {
		r.sent[unitID] = true
	}
	clear(r.pending)
	if r.outbox != nil {
		r.discarded += r.outbox.candidate + r.outbox.control
		r.outbox = nil
	}
}

// renew counts every unit afresh when a new period begins after the rollout.
func (r *RolloutReporter) renew(v *view) {
	if v.Watching && v.Period != nil && *v.Period != r.period {
		r.mu.Lock()
		clear(r.sent)
		r.mu.Unlock()
		r.period = *v.Period
	}
}

type total struct {
	sum, lost float64
}

// add does not lose small numbers next to large ones.
func (t *total) add(v float64) {
	next := t.sum + v
	if math.Abs(t.sum) >= math.Abs(v) {
		t.lost += t.sum - next + v
	} else {
		t.lost += v - next + t.sum
	}
	t.sum = next
}

type part struct {
	*coverage
	Count   int       `json:"count"`
	Total   []float64 `json:"total"`
	Squares []float64 `json:"total_squares"`
}

type coverage struct {
	Assigned         int       `json:"assigned"`
	Decisions        int64     `json:"decisions"`
	Reported         int64     `json:"reported"`
	DecisionSquares  int64     `json:"decision_squares"`
	DecisionProducts []float64 `json:"decision_products"`
}

func (r *RolloutReporter) take(order []string, stage int64, decisionCounts bool) *batch {
	ready := map[Arm][]*unit{}
	r.mu.Lock()
	cutoff := r.clock() - r.window
	for unitID, u := range r.pending {
		if decisionCounts || !u.switched {
			if u.since > cutoff {
				continue
			}
			ready[u.arm] = append(ready[u.arm], u)
		}
		delete(r.pending, unitID)
		r.sent[unitID] = true
	}
	r.mu.Unlock()
	if len(ready) == 0 {
		return nil
	}
	parts := map[Arm]part{}
	for _, arm := range []Arm{Candidate, Control} {
		p := part{Count: len(ready[arm])}
		if decisionCounts {
			p.coverage = &coverage{Assigned: p.Count}
			for _, u := range ready[arm] {
				p.Decisions += u.decisions
				p.DecisionSquares += u.decisions * u.decisions
				if !u.switched && !u.incomplete {
					p.Reported += u.reported
				}
			}
		}
		for _, metric := range order {
			var sum, squares, products total
			for _, u := range ready[arm] {
				sum.add(u.totals[metric])
				squares.add(u.totals[metric] * u.totals[metric])
				if decisionCounts {
					products.add(float64(u.decisions) * u.totals[metric])
				}
			}
			if decisionCounts {
				p.DecisionProducts = append(p.DecisionProducts, products.sum+products.lost)
			}
			p.Total = append(p.Total, sum.sum+sum.lost)
			p.Squares = append(p.Squares, squares.sum+squares.lost)
		}
		parts[arm] = p
	}
	body, err := json.Marshal(map[string]any{
		"key": fresh(), "stage": stage, "candidate": parts[Candidate], "control": parts[Control],
	})
	if err != nil {
		panic(err) // only finite numbers get this far
	}
	return &batch{parts[Candidate].Count, parts[Control].Count, body}
}

// Flushed says what a Flush did.
type Flushed struct {
	State         State
	Stage         int64
	TrafficShare  float64
	Decision      string // hold, advance, rollback or complete; empty if nothing was decided
	SentCandidate int
	SentControl   int
	Pending       int // units still inside their window
	Discarded     int // units dropped: the stage or state changed, or the server refused their sums
}

// Flush sends units whose window has closed. It is safe to call again after any failure: nothing is
// counted twice, and what the server did not get is sent again. Only sums that it refused as wrong
// are dropped and count as discarded. Call it once at start too. A *ReportError means that the
// server could not be reached or refused.
func (r *RolloutReporter) Flush(ctx context.Context) (Flushed, error) {
	r.flushing.Lock()
	defer r.flushing.Unlock()
	var v view
	read := func(address string, body []byte) error {
		answer, err := r.server.request(ctx, address, body)
		if err != nil {
			return err
		}
		// Over the older answer, because the one to a report is shorter.
		if json.Unmarshal(answer, &v) != nil || v.State == "" || v.Stage == nil || v.Share == nil || v.Metrics == nil {
			return &ReportError{message: "the server's rollout description is not understood"}
		}
		return nil
	}
	if err := read(r.url, nil); err != nil {
		return Flushed{}, err
	}
	var order []string
	for _, metric := range v.Metrics {
		order = append(order, metric.Name)
		if len(v.Metrics) != len(r.metrics) || !slices.Contains(r.metrics, metric.Name) {
			return Flushed{}, wrong("the rollout does not measure exactly %q", r.metrics)
		}
	}
	wanted, stage := v.reportStage(), *v.Stage
	if wanted != nil {
		stage = *wanted
	}
	if wanted == nil || (r.stage != nil && *r.stage != stage) {
		r.discard()
	}
	r.stage = &stage
	r.renew(&v)
	done, taken := Flushed{}, false
	for now := wanted; now != nil && *now == stage; now = v.reportStage() {
		if r.outbox == nil {
			if taken {
				break
			}
			taken = true
			if r.outbox = r.take(order, stage, v.DecisionCounts); r.outbox == nil {
				break
			}
		}
		if err := read(r.url+"/observations", r.outbox.body); err != nil {
			var problem *ReportError
			if errors.As(err, &problem) && problem.Status == 409 {
				r.discard() // the rollout closed or moved on; the next flush reports it
			} else if problem != nil && slices.Contains([]int{400, 413, 422}, problem.Status) {
				// Never accepted, and it must not block what comes after it.
				r.mu.Lock()
				r.discarded += r.outbox.candidate + r.outbox.control
				r.mu.Unlock()
				r.outbox = nil
			}
			return Flushed{}, err
		}
		done.SentCandidate += r.outbox.candidate
		done.SentControl += r.outbox.control
		r.outbox = nil
		r.renew(&v)
	}
	done.State, done.Stage, done.TrafficShare = v.State, stage, *v.Share
	if v.Decision != nil {
		done.Decision = v.Decision.Action
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	done.Pending, done.Discarded, r.discarded = len(r.pending), r.discarded, 0
	return done, nil
}
