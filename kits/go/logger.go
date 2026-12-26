package hindsight

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// DecisionLogger appends to JSON-lines files in a folder, the same as those of the Python kit, whose
// DecisionLogger.export joins them. Every logger writes its own files, so programs never mix.
type DecisionLogger struct {
	// Sync puts each record on the disk before the call returns. This is slow. Set it before use.
	Sync bool

	directory string
	mu        sync.Mutex
	open      map[string]*os.File
	started   int64
}

// NewDecisionLogger creates the folder if needed.
func NewDecisionLogger(directory string) (*DecisionLogger, error) {
	if err := text(directory, "directory"); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(directory, 0o777); err != nil {
		return nil, err
	}
	return &DecisionLogger{directory: directory, open: map[string]*os.File{}}, nil
}

func (l *DecisionLogger) add(kind string, record any) error {
	line, err := json.Marshal(record)
	if err != nil {
		return err
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	file := l.open[kind]
	if file == nil {
		// Names sort in the order of writing, even if the clock stands still or goes back.
		l.started = max(time.Now().UnixNano(), l.started+1)
		name := fmt.Sprintf("%s-%020d-%d-%s.jsonl", kind, l.started, os.Getpid(), fresh()[:8])
		file, err = os.OpenFile(filepath.Join(l.directory, name), os.O_CREATE|os.O_EXCL|os.O_WRONLY|os.O_APPEND, 0o600)
		if err != nil {
			return err
		}
		l.open[kind] = file
	}
	_, err = file.Write(append(line, '\n'))
	if err == nil && l.Sync {
		err = file.Sync()
	}
	if err != nil {
		delete(l.open, kind) // it may end in half a line, so the next record starts a new file
		file.Close()
	}
	return err
}

func seconds(at time.Time) float64 {
	if at.IsZero() {
		at = time.Now()
	}
	return float64(at.UnixMicro()) / 1e6
}

// Decision is what LogDecision writes. Action and Propensity are needed.
type Decision struct {
	Action string
	// Propensity is the probability that this action was drawn with.
	Propensity float64
	// Features are numbers, booleans and strings: only what was known before the decision.
	Features map[string]any
	Unit     string    // who it was about, or empty
	ID       string    // an id of your own, or empty for a new one
	At       time.Time // zero for now
}

// LogDecision returns the decision's id, which LogOutcome needs.
func (l *DecisionLogger) LogDecision(d Decision) (string, error) {
	if !(d.Propensity > 0 && d.Propensity <= 1) {
		return "", wrong("Propensity must be in (0, 1]: log the probability actually used")
	}
	if err := text(d.Action, "Action"); err != nil {
		return "", err
	}
	if err := unicode(d.Unit+d.ID, "Unit or ID"); err != nil {
		return "", err
	}
	x := make(map[string]any, len(d.Features))
	for name, value := range d.Features {
		if err := text(name, "a feature name"); err != nil {
			return "", err
		}
		what, err := fmt.Sprintf("feature %q", name), error(nil)
		if s, ok := value.(string); ok {
			x[name], err = s, unicode(s, what)
		} else {
			x[name], err = number(value, what)
		}
		if err != nil {
			return "", err
		}
	}
	if d.ID == "" {
		d.ID = fresh()
	}
	return d.ID, l.add("decisions", struct {
		ID     string         `json:"id"`
		At     float64        `json:"at"`
		Action string         `json:"action"`
		P      float64        `json:"p"`
		X      map[string]any `json:"x"`
		Unit   string         `json:"unit,omitempty"`
	}{d.ID, seconds(d.At), d.Action, d.Propensity, x, d.Unit})
}

// LogOutcome says what happened. Metrics may arrive one at a time and in any program.
func (l *DecisionLogger) LogOutcome(decisionID string, outcomes map[string]float64) error {
	return l.LogOutcomeAt(time.Time{}, decisionID, outcomes)
}

// LogOutcomeAt is LogOutcome for something that happened earlier.
func (l *DecisionLogger) LogOutcomeAt(at time.Time, decisionID string, outcomes map[string]float64) error {
	if err := text(decisionID, "decisionID"); err != nil {
		return err
	}
	if len(outcomes) == 0 {
		return wrong("outcomes is empty")
	}
	for name, value := range outcomes {
		if err := text(name, "a metric name"); err != nil {
			return err
		}
		if err := finite(value, fmt.Sprintf("outcome %q", name)); err != nil {
			return err
		}
	}
	return l.add("outcomes", struct {
		ID string             `json:"id"`
		At float64            `json:"at"`
		Y  map[string]float64 `json:"y"`
	}{decisionID, seconds(at), outcomes})
}

// Close closes the files. A record logged later starts new ones.
func (l *DecisionLogger) Close() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	var first error
	for kind, file := range l.open {
		if err := file.Close(); err != nil && first == nil {
			first = err
		}
		delete(l.open, kind)
	}
	return first
}
