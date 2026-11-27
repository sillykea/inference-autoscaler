package mockvllm

import (
	"bufio"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

func newTest(t *testing.T, cfg Config) (*Server, *httptest.Server) {
	t.Helper()
	s := New(cfg)
	ts := httptest.NewServer(s.Handler())
	t.Cleanup(ts.Close)
	return s, ts
}

func post(t *testing.T, url, body string) *http.Response {
	t.Helper()
	resp, err := http.Post(url+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

func TestHealthFailsWhileLoading(t *testing.T) {
	s, ts := newTest(t, Config{LoadTime: time.Hour})
	resp, _ := http.Get(ts.URL + "/health")
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("health while loading = %d, want 503", resp.StatusCode)
	}
	if r := post(t, ts.URL, `{"messages":[{"role":"user","content":"hi"}]}`); r.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("chat while loading = %d, want 503", r.StatusCode)
	}

	s.now = func() time.Time { return s.started.Add(time.Hour) }
	resp, _ = http.Get(ts.URL + "/health")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("health once loaded = %d, want 200", resp.StatusCode)
	}
}

func TestChatCompletion(t *testing.T) {
	_, ts := newTest(t, Config{TokensPerSec: 10000})
	resp := post(t, ts.URL, `{"model":"mock/llama-3.1-8b-instruct","max_tokens":5,
		"messages":[{"role":"user","content":"twelve chars"}]}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d", resp.StatusCode)
	}
	var out struct {
		Choices []struct {
			Message struct{ Content string } `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	if out.Usage.CompletionTokens != 5 || out.Usage.PromptTokens != 3 {
		t.Fatalf("usage = %+v, want 3 prompt and 5 completion tokens", out.Usage)
	}
	if got := strings.Count(out.Choices[0].Message.Content, "tok"); got != 5 {
		t.Fatalf("content has %d tokens, want 5", got)
	}
}

func TestStreamingEndsWithUsageAndDone(t *testing.T) {
	_, ts := newTest(t, Config{TokensPerSec: 10000})
	resp := post(t, ts.URL, `{"max_tokens":3,"stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
		t.Fatalf("content type %q", ct)
	}
	var events []string
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		if line := sc.Text(); strings.HasPrefix(line, "data: ") {
			events = append(events, strings.TrimPrefix(line, "data: "))
		}
	}
	if len(events) != 5 { // 3 tokens, a final chunk with usage, [DONE]
		t.Fatalf("got %d events: %v", len(events), events)
	}
	if events[4] != "[DONE]" || !strings.Contains(events[3], `"completion_tokens":3`) {
		t.Fatalf("bad ending: %v", events[3:])
	}
}

func TestUnknownModelIsRejected(t *testing.T) {
	_, ts := newTest(t, Config{})
	if r := post(t, ts.URL, `{"model":"gpt-4o","messages":[]}`); r.StatusCode != http.StatusNotFound {
		t.Fatalf("status %d, want 404", r.StatusCode)
	}
	if r := post(t, ts.URL, `not json`); r.StatusCode != http.StatusBadRequest {
		t.Fatalf("status %d, want 400", r.StatusCode)
	}
}

// With one batch slot, a second request waits, and the waiting gauge that
// KEDA scales on shows it.
func TestWaitingQueueIsVisibleInMetrics(t *testing.T) {
	s, ts := newTest(t, Config{MaxSeqs: 1, TokensPerSec: 10000})
	release := make(chan struct{})
	entered := make(chan struct{}, 2)
	s.sleep = func(time.Duration) { entered <- struct{}{}; <-release }

	var wg sync.WaitGroup
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			resp := post(t, ts.URL, `{"max_tokens":1,"messages":[{"role":"user","content":"hi"}]}`)
			resp.Body.Close()
		}()
	}
	<-entered // one request is generating
	deadline := time.Now().Add(2 * time.Second)
	for s.waiting.Load() != 1 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	m := scrape(t, ts.URL)
	if !strings.Contains(m, `vllm:num_requests_running{model_name="mock/llama-3.1-8b-instruct"} 1`) ||
		!strings.Contains(m, `vllm:num_requests_waiting{model_name="mock/llama-3.1-8b-instruct"} 1`) {
		t.Fatalf("expected 1 running and 1 waiting:\n%s", m)
	}
	close(release)
	wg.Wait()

	m = scrape(t, ts.URL)
	for _, want := range []string{
		`vllm:num_requests_running{model_name="mock/llama-3.1-8b-instruct"} 0`,
		`vllm:generation_tokens_total{model_name="mock/llama-3.1-8b-instruct"} 2`,
		`vllm:request_success_total{model_name="mock/llama-3.1-8b-instruct"} 2`,
		`vllm:time_to_first_token_seconds_count{model_name="mock/llama-3.1-8b-instruct"} 2`,
	} {
		if !strings.Contains(m, want) {
			t.Errorf("metrics missing %q", want)
		}
	}
}

func scrape(t *testing.T, url string) string {
	t.Helper()
	resp, err := http.Get(url + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return string(b)
}

func TestHistogramBucketsAreCumulative(t *testing.T) {
	h := newHistogram(1, 2)
	h.observe(0.5)
	h.observe(1.5)
	h.observe(3)
	var b strings.Builder
	h.write(&b, "x", "x", `a="b"`)
	for _, want := range []string{`x_bucket{a="b",le="1"} 1`, `x_bucket{a="b",le="2"} 2`, `x_bucket{a="b",le="+Inf"} 3`, `x_count{a="b"} 3`} {
		if !strings.Contains(b.String(), want) {
			t.Errorf("missing %q in\n%s", want, b.String())
		}
	}
}
