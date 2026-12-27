package hindsight

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"
)

const after = 600 // seconds of reports after the end, to show that no request went the wrong way

// Route says where a request goes.
type Route struct {
	Arm Arm
	// Counts says whether it is part of the comparison and should be reported.
	Counts bool
}

// RouterOptions may all be left out.
type RouterOptions struct {
	Key       string        // an access key; `hindsight keys create --role router` makes one
	Name      string        // what Hindsight calls this router
	Refresh   time.Duration // between two looks at the rollout; 10 seconds
	MaxAge    time.Duration // after this long, a share that was not confirmed is no longer used; a minute
	Timeout   time.Duration // for one request to the server; 5 seconds
	AllowHTTP bool          // allow a key over plain http to another computer
	Warn      func(string)  // receives one sentence per change; the default logger of log/slog

	clock func() times
}

// Some systems stop the first clock while they sleep, and people can change the second.
type times struct{ ticks, wall float64 }

var began = time.Now()

func now() times {
	return times{time.Since(began).Seconds(), float64(time.Now().UnixNano()) / 1e9}
}

type epoch struct {
	state State
	share float64
}

type seen struct {
	epoch
	at times
}

// final means that nothing can change any more. A holdback can still end, and so can its model.
func (s *seen) final() bool {
	return s.state == RolledBack || s.state == Aborted || (s.state == Completed && s.share == 1)
}

type counts struct{ candidate, control, withoutID int64 }

// Router follows one rollout in the background and says which model each unit meets. When in doubt,
// the current one.
type Router struct {
	server            *connection
	url, rolloutID    string
	id                string
	name              *string
	refresh           time.Duration
	maxAge            float64
	warn              func(string)
	clock             func() times
	stop              chan struct{}
	last              atomic.Pointer[seen]
	warned, readsOnly atomic.Bool

	looking sync.Mutex
	told    string // guarded by looking, like the next one
	closed  bool

	counting sync.Mutex
	epoch    epoch // guarded by counting, like the next one
	sent     counts
}

// StartRouter waits for the first answer, but not longer than the timeout, then follows the rollout
// in the background. Only wrong input is an error: without an answer, everyone gets the current
// model until there is one.
func StartRouter(baseURL, rolloutID string, options RouterOptions) (*Router, error) {
	or := func(given, usual time.Duration) time.Duration {
		if given == 0 {
			return usual
		}
		return given
	}
	server, err := connect(baseURL, options.Key, or(options.Timeout, 5*time.Second), 0, 0, options.AllowHTTP)
	if err != nil {
		return nil, err
	}
	address, err := server.rolloutURL(rolloutID)
	if err != nil {
		return nil, err
	}
	refresh, maxAge := or(options.Refresh, 10*time.Second), or(options.MaxAge, time.Minute)
	if refresh <= 0 || maxAge < 2*refresh {
		return nil, wrong("Refresh must be above 0, and MaxAge at least twice as long")
	}
	if maxAge > 24*time.Hour {
		return nil, wrong("MaxAge may be at most a day")
	}
	r := &Router{
		server: server, url: address, rolloutID: rolloutID, id: fresh(), refresh: refresh,
		maxAge: maxAge.Seconds(), warn: options.Warn, clock: options.clock, stop: make(chan struct{}),
		epoch: epoch{state: Unknown},
	}
	if options.Name != "" {
		for _, c := range options.Name {
			if c < ' ' || (c >= 0x7f && c < 0xa0) {
				return nil, wrong("Name must have only printable characters")
			}
		}
		if err := unicode(options.Name, "Name"); err != nil || utf8.RuneCountInString(options.Name) > 100 {
			return nil, wrong("Name must have at most 100 characters, in valid UTF-8")
		}
		r.name = &options.Name
	}
	if r.warn == nil {
		r.warn = func(message string) { slog.Warn(message) }
	}
	if r.clock == nil {
		r.clock = now
	}
	r.Look()
	go r.follow()
	return r, nil
}

func (r *Router) age(s *seen) float64 {
	at := r.clock()
	return math.Max(at.ticks-s.at.ticks, at.wall-s.at.wall)
}

func (r *Router) trusted() *seen {
	s := r.last.Load() // a finished rollout keeps its share: the old model may not be ready for everyone
	if s == nil || (s.state == Running && r.age(s) > r.maxAge) {
		return nil
	}
	return s
}

func (r *Router) current() epoch {
	if s := r.trusted(); s != nil {
		return s.epoch
	}
	return epoch{state: Unknown}
}

// Share is the share of units that meet the new model now.
func (r *Router) Share() float64 { return r.current().share }

// State is Unknown without a recent answer.
func (r *Router) State() State { return r.current().state }

// Route says which model this unit meets. Someone without an id, which is empty, gets the current
// one. It never waits for the network.
func (r *Router) Route(unitID string) Route {
	route, at, nameless := Route{Arm: Control}, epoch{state: Unknown}, false
	if s := r.trusted(); s != nil {
		at = s.epoch
		arm, err := Assign(unitID, r.rolloutID, s.share)
		if err == nil {
			route = Route{arm, !s.final()}
		} else {
			nameless = true
			if unitID != "" && r.warned.CompareAndSwap(false, true) {
				r.say(err.Error() + ". Such requests get the current model")
			}
		}
	}
	r.counting.Lock()
	defer r.counting.Unlock()
	// Late by a moment, just as the share changed? Then it belongs to a count that is over.
	if at == r.current() {
		r.enter(at)
		if route.Arm == Candidate {
			r.sent.candidate++
		} else {
			r.sent.control++
		}
		if nameless {
			r.sent.withoutID++
		}
	}
	return route
}

func (r *Router) say(message string) {
	defer func() { _ = recover() }() // a listener that fails must not stop the traffic
	r.warn("Hindsight router: " + message)
}

// enter starts the counts again, because they belong to one state and share.
func (r *Router) enter(at epoch) {
	if at != r.epoch {
		r.epoch, r.sent = at, counts{}
	}
}

func (r *Router) report(leaving bool) (epoch, []byte) {
	r.counting.Lock()
	r.enter(r.current())
	at, sent := r.epoch, r.sent
	r.counting.Unlock()
	body, err := json.Marshal(map[string]any{
		"router": r.id, "state": at.state, "share": at.share, "candidate": sent.candidate, "control": sent.control,
		"without_id": sent.withoutID, "max_age": r.maxAge, "name": r.name, "leaving": leaving,
	})
	if err != nil {
		panic(err) // nothing in it can fail
	}
	return at, body
}

// ask returns what the server says, and what it was told in the same request.
func (r *Router) ask() ([]byte, *epoch, error) {
	refused := 0
	if !r.readsOnly.Load() {
		at, body := r.report(false)
		view, err := r.server.request(context.Background(), r.url+"/routers", body)
		if err == nil {
			return view, &at, nil
		}
		var problem *ReportError
		if errors.As(err, &problem); problem.Status == 0 {
			return nil, nil, err // no answer at all, so asking again would only take longer
		}
		refused = problem.Status
	}
	// A report that is refused, for whatever reason, must not keep a stop from arriving.
	view, err := r.server.request(context.Background(), r.url, nil)
	if err != nil {
		return nil, nil, err
	}
	switch refused {
	case 403, 404, 405, 501: // a key that may only read, or an older server
		r.readsOnly.Store(true)
		r.say("cannot report what it does. Give it a key with the role 'router', and a server of the same " +
			"version. It follows the rollout all the same")
	}
	return view, nil, nil
}

// understand returns the share and the state, or an error. A strange answer is no answer.
func (r *Router) understand(body []byte) (epoch, error) {
	var view struct {
		ID    string   `json:"id"`
		State State    `json:"state"`
		Share *float64 `json:"traffic_share"`
	}
	if err := json.Unmarshal(body, &view); err != nil {
		if view.State != RolledBack && view.State != Aborted {
			return epoch{}, errors.New("the server's rollout description is not understood")
		}
	}
	if view.ID != r.rolloutID {
		return epoch{}, errors.New("the server described another rollout")
	}
	if view.State == RolledBack || view.State == Aborted {
		return epoch{state: view.State}, nil
	}
	if view.Share == nil || !(*view.Share >= 0 && *view.Share <= 1) {
		return epoch{}, errors.New("the server gave no usable traffic share")
	}
	if view.State == Running || (view.State == Completed && *view.Share >= 0.5) { // half is the largest holdback
		return epoch{view.State, *view.Share}, nil
	}
	return epoch{}, errors.New("the server's rollout description is not understood")
}

// Look asks the server now. It happens by itself after every Refresh, and no more after Close.
func (r *Router) Look() {
	r.looking.Lock()
	defer r.looking.Unlock()
	if r.closed { // while this waited. A report after the goodbye would call the router alive again
		return
	}
	problem := ""
	for i := 0; i < 2; i++ { // once more after a change, so that the server hears it was followed
		at := r.clock() // a slow answer is as old as its question
		view, told, err := r.ask()
		var heard epoch
		if err == nil {
			heard, err = r.understand(view)
		}
		if err != nil {
			problem = " (" + err.Error() + ")"
			break
		}
		if s := r.last.Load(); s == nil || !s.final() { // a stop stays a stop
			r.last.Store(&seen{heard, at})
		}
		if told == nil || *told == r.current() {
			break
		}
	}
	at := r.current()
	said := fmt.Sprintf("%s, %s%% new model", at.state, strconv.FormatFloat(at.share*100, 'g', 4, 64))
	if said == r.told {
		return
	}
	r.told = said
	if at.state == Unknown {
		said = "no recent answer" + problem + ". All get the old model"
	}
	r.say(said)
}

func (r *Router) follow() {
	ticker := time.NewTicker(r.refresh)
	defer ticker.Stop()
	for {
		select {
		case <-r.stop:
			return
		case <-ticker.C:
		}
		if s := r.last.Load(); s != nil && s.final() && (r.readsOnly.Load() || r.age(s) > after) {
			return
		}
		r.Look()
	}
}

// Close stops following and says goodbye. After MaxAge everyone gets the current model.
func (r *Router) Close() {
	r.looking.Lock() // waits for a look that is on its way
	defer r.looking.Unlock()
	if r.closed {
		return
	}
	r.closed = true
	close(r.stop)
	if !r.readsOnly.Load() {
		_, body := r.report(true)
		// Without an answer, the server will call it silent instead.
		_, _ = r.server.request(context.Background(), r.url+"/routers", body)
	}
}
