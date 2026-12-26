package hindsight

import (
	"math"
	"math/rand/v2"
)

// Explorer chooses an action at random and reports the exact probability it was drawn with.
type Explorer struct {
	actions                     []string
	index                       map[string]int
	softmax                     bool
	epsilon, temperature, floor float64
	random                      func() float64
}

// ExplorerOption changes how an Explorer chooses.
type ExplorerOption func(*Explorer)

// WithEpsilon takes the best action, except in this share of all decisions, when any action can
// come. This is the default, with 0.1.
func WithEpsilon(share float64) ExplorerOption {
	return func(e *Explorer) { e.softmax, e.epsilon = false, share }
}

// WithSoftmax takes better actions more often, by their score. The higher the temperature, the more even.
func WithSoftmax(temperature float64) ExplorerOption {
	return func(e *Explorer) { e.softmax, e.temperature = true, temperature }
}

// WithFloor sets the lowest probability that any allowed action can have.
func WithFloor(lowest float64) ExplorerOption {
	return func(e *Explorer) { e.floor = lowest }
}

// WithRandom sets the source of numbers from 0 up to but not including 1. For tests.
func WithRandom(source func() float64) ExplorerOption {
	return func(e *Explorer) { e.random = source }
}

// NewExplorer needs 2 to 1000 different action names.
func NewExplorer(actions []string, options ...ExplorerOption) (*Explorer, error) {
	count := len(actions)
	if count < 2 || count > 1000 {
		return nil, wrong("give 2 to 1000 actions, not %d", count)
	}
	e := &Explorer{
		actions: append([]string(nil), actions...), index: make(map[string]int, count),
		epsilon: 0.1, temperature: 1, floor: math.Min(0.01, 0.5/float64(count)), random: rand.Float64,
	}
	for i, action := range e.actions {
		if err := text(action, "an action name"); err != nil {
			return nil, err
		}
		if _, twice := e.index[action]; twice {
			return nil, wrong("action names must be unique")
		}
		e.index[action] = i
	}
	for _, option := range options {
		option(e)
	}
	if !(e.epsilon >= 0 && e.epsilon <= 1) {
		return nil, wrong("epsilon must be between 0 and 1")
	}
	if !(e.temperature > 0) || math.IsInf(e.temperature, 0) {
		return nil, wrong("temperature must be above 0")
	}
	if !(e.floor > 0 && e.floor <= 1/float64(count)) {
		return nil, wrong("floor must be above 0 and at most 1/%d, or some actions could never happen", count)
	}
	return e, nil
}

// Choice is an action and how likely it was. Log exactly this Propensity.
type Choice struct {
	Action        string
	Propensity    float64
	Probabilities map[string]float64
}

func (e *Explorer) distribution(scores map[string]float64, open []bool) ([]float64, error) {
	if len(scores) != len(e.actions) {
		return nil, wrong("scores must have exactly one entry per action")
	}
	out, kept, top := make([]float64, len(e.actions)), 0.0, math.Inf(-1)
	for i, action := range e.actions {
		score, found := scores[action]
		if !found {
			return nil, wrong("scores must have exactly one entry per action")
		}
		if err := finite(score, "a score"); err != nil {
			return nil, err
		}
		if open[i] {
			kept++
			top = math.Max(top, score)
		}
	}
	if kept == 0 {
		return nil, wrong("no action is allowed")
	}
	whole := 0.0
	for i, action := range e.actions {
		if !open[i] {
			continue
		}
		if e.softmax {
			out[i] = math.Exp((scores[action] - top) / e.temperature)
		} else if scores[action] == top {
			out[i] = 1
		}
		whole += out[i]
	}
	explore, total := e.epsilon, 0.0
	if e.softmax {
		explore = 0
	}
	for i := range out {
		if open[i] {
			base := explore/kept + (1-explore)*out[i]/whole
			out[i] = e.floor + math.Max(0, 1-kept*e.floor)*base
			total += out[i]
		}
	}
	for i := range out {
		out[i] /= total // removes rounding only; the draw uses these same numbers
	}
	return out, nil
}

func (e *Explorer) all() []bool {
	open := make([]bool, len(e.actions))
	for i := range open {
		open[i] = true
	}
	return open
}

func (e *Explorer) only(allowed []string) ([]bool, error) {
	open := make([]bool, len(e.actions))
	for _, action := range allowed {
		i, found := e.index[action]
		if !found {
			return nil, wrong("unknown allowed action %q", action)
		}
		open[i] = true
	}
	return open, nil
}

func (e *Explorer) named(p []float64) map[string]float64 {
	out := make(map[string]float64, len(p))
	for i, action := range e.actions {
		out[action] = p[i]
	}
	return out
}

func (e *Explorer) draw(scores map[string]float64, open []bool) (Choice, error) {
	p, err := e.distribution(scores, open)
	if err != nil {
		return Choice{}, err
	}
	total := 0.0
	for _, v := range p {
		total += v
	}
	drawn, reached, index := e.random()*total, 0.0, -1
	for i, v := range p {
		if v == 0 {
			continue
		}
		index = i // stays at the last possible action if rounding leaves a gap at the top
		if reached += v; drawn < reached {
			break
		}
	}
	return Choice{e.actions[index], p[index], e.named(p)}, nil
}

// Probabilities says how likely each action is.
func (e *Explorer) Probabilities(scores map[string]float64) (map[string]float64, error) {
	p, err := e.distribution(scores, e.all())
	if err != nil {
		return nil, err
	}
	return e.named(p), nil
}

// Choose draws one of all actions.
func (e *Explorer) Choose(scores map[string]float64) (Choice, error) {
	return e.draw(scores, e.all())
}

// ChooseFrom draws one of the allowed actions, and fails if there are none. Apply business rules
// here: changing the action afterwards makes the logged number false.
func (e *Explorer) ChooseFrom(allowed []string, scores map[string]float64) (Choice, error) {
	open, err := e.only(allowed)
	if err != nil {
		return Choice{}, err
	}
	return e.draw(scores, open)
}
