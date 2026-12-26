// Package hindsight logs decisions, follows a rollout and reports its results to a Hindsight server.
// It does the same as the kits for Python, JavaScript and Java, and needs nothing but Go.
//
// Everything here can be shared by many goroutines.
package hindsight

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"math"
	"reflect"
	"unicode/utf8"
)

// Arm is the model that a unit meets.
type Arm string

const (
	Candidate Arm = "candidate" // the new model
	Control   Arm = "control"   // the current model
)

// State says where a rollout stands.
type State string

const (
	Running    State = "running"
	Completed  State = "completed"
	RolledBack State = "rolled_back"
	Aborted    State = "aborted"
	Unknown    State = "unknown" // the router has no recent answer from the server
)

// ContractError means wrong input. The message says what to change.
type ContractError struct{ message string }

func (e *ContractError) Error() string { return "hindsight: " + e.message }

func wrong(format string, args ...any) error {
	return &ContractError{fmt.Sprintf(format, args...)}
}

// ReportError means that the server could not be reached or refused. Nothing secret is in the message.
type ReportError struct {
	Status  int // the HTTP status of the answer, or 0 if there was none
	message string
	cause   error
}

func (e *ReportError) Error() string { return "hindsight: " + e.message }

// Unwrap gives the reason, such as context.Canceled.
func (e *ReportError) Unwrap() error { return e.cause }

func text(value, what string) error {
	if value == "" {
		return wrong("%s must not be empty", what)
	}
	return unicode(value, what)
}

func unicode(value, what string) error {
	if !utf8.ValidString(value) {
		return wrong("%s is not valid UTF-8", what)
	}
	return nil
}

func finite(value float64, what string) error {
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return wrong("%s must be finite, not %v", what, value)
	}
	return nil
}

// number accepts any kind of number, and true and false as 1 and 0. Whole numbers stay exact.
func number(value any, what string) (any, error) {
	v := reflect.ValueOf(value)
	switch {
	case v.Kind() == reflect.Bool:
		if v.Bool() {
			return 1, nil
		}
		return 0, nil
	case v.Kind() == reflect.Float32 || v.Kind() == reflect.Float64:
		return v.Float(), finite(v.Float(), what)
	case v.CanInt():
		return v.Int(), nil
	case v.CanUint():
		return v.Uint(), nil
	}
	return nil, wrong("%s must be a number, not %T", what, value)
}

func fresh() string {
	b := make([]byte, 16)
	if _, err := rand.Read(b); err != nil {
		panic(err) // the system has no randomness, so nothing here could work
	}
	return hex.EncodeToString(b)
}
