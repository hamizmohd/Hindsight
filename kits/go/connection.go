package hindsight

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

const largestAnswer = 16 << 20

// connection sends requests to one Hindsight server and never leaks the access key.
type connection struct {
	base, key string
	retries   int
	backoff   time.Duration
	client    *http.Client
}

func connect(baseURL, key string, timeout time.Duration, retries int, backoff time.Duration, allowHTTP bool) (*connection, error) {
	parts, err := url.Parse(baseURL)
	if err != nil || (parts.Scheme != "http" && parts.Scheme != "https") || parts.Hostname() == "" || parts.User != nil {
		return nil, wrong("baseURL must look like https://host[:port]")
	}
	for _, c := range []byte(key) {
		if c < '!' || c > '~' {
			return nil, wrong("the access key has spaces, line breaks or non-ASCII characters")
		}
	}
	host := parts.Hostname()
	local := host == "localhost" || host == "127.0.0.1" || host == "::1"
	if key != "" && parts.Scheme == "http" && !local && !allowHTTP {
		return nil, wrong("refusing to send the access key over plain http; use https or AllowHTTP")
	}
	if timeout < 0 || backoff < 0 {
		return nil, wrong("Timeout and Backoff must not be negative")
	}
	client := &http.Client{
		Timeout: timeout, // covers the whole answer
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse // a redirect could carry the access key to another host
		},
	}
	return &connection{strings.TrimRight(baseURL, "/"), key, retries, backoff, client}, nil
}

func (c *connection) rolloutURL(rolloutID string) (string, error) {
	return c.base + "/api/rollouts/" + url.PathEscape(rolloutID), text(rolloutID, "rolloutID")
}

func (c *connection) scrub(message string) string {
	for _, secret := range []string{c.key, c.key[strings.LastIndex(c.key, "_")+1:]} {
		if len(secret) >= 4 {
			message = strings.ReplaceAll(message, secret, "***")
		}
	}
	return message
}

// request sends GET, or POST when there is a body, and returns a JSON object. A body is sent again
// byte for byte.
func (c *connection) request(ctx context.Context, address string, body []byte) ([]byte, error) {
	var problem *ReportError
	for attempt := 0; attempt <= c.retries; attempt++ {
		if attempt > 0 {
			select {
			case <-time.After(c.backoff << min(attempt-1, 20)):
			case <-ctx.Done():
			}
		}
		if ctx.Err() != nil {
			problem = &ReportError{message: ctx.Err().Error(), cause: ctx.Err()}
			break
		}
		var answer []byte
		if answer, problem = c.once(ctx, address, body); problem == nil {
			return answer, nil
		}
		s := problem.Status
		if s != 0 && s < 500 && s != 408 && s != 425 && s != 429 {
			break // asking again would get the same answer
		}
	}
	problem.message = c.scrub("rollout request failed: " + problem.message)
	return nil, problem
}

func (c *connection) once(ctx context.Context, address string, body []byte) ([]byte, *ReportError) {
	method := http.MethodGet
	if body != nil {
		method = http.MethodPost
	}
	request, err := http.NewRequestWithContext(ctx, method, address, bytes.NewReader(body))
	if err != nil {
		return nil, &ReportError{message: err.Error(), cause: err}
	}
	request.Header.Set("Content-Type", "application/json")
	if c.key != "" {
		request.Header.Set("Authorization", "Bearer "+c.key)
	}
	answer, err := c.client.Do(request)
	if err != nil {
		return nil, &ReportError{message: err.Error(), cause: err}
	}
	defer answer.Body.Close()
	said, err := io.ReadAll(io.LimitReader(answer.Body, largestAnswer+1))
	if err == nil && len(said) > largestAnswer {
		err = errors.New("the answer is too large")
	}
	if err != nil {
		return nil, &ReportError{message: err.Error(), cause: err}
	}
	if answer.StatusCode < 200 || answer.StatusCode > 299 {
		var why struct{ Detail any }
		if json.Unmarshal(said, &why) != nil || why.Detail == nil {
			why.Detail = "no reason given"
		}
		message := fmt.Sprintf("the server answered %d: %.300v", answer.StatusCode, why.Detail)
		return nil, &ReportError{Status: answer.StatusCode, message: message}
	}
	if trimmed := bytes.TrimSpace(said); !json.Valid(said) || trimmed[0] != '{' {
		return nil, &ReportError{message: "the answer is not a JSON object"}
	}
	return said, nil
}
