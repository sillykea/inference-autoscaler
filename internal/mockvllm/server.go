// Package mockvllm is a stand-in for vLLM's OpenAI-compatible server. It
// has the parts the autoscaling setup depends on and nothing else: a batch
// limit with a waiting queue, a loading phase during which /health fails,
// token-by-token generation, and the Prometheus metrics vLLM exports under
// the same names. That is enough to test KEDA triggers, the cost rules and
// the gateway's fallback on a laptop or in CI, without a GPU.
package mockvllm

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Config controls how the mock behaves.
type Config struct {
	Model         string        // served model name
	MaxSeqs       int           // like --max-num-seqs: sequences generated at once
	TokensPerSec  float64       // decode speed of one sequence
	DefaultTokens int           // output length when the request sets no max_tokens
	LoadTime      time.Duration // how long "loading weights" takes; /health fails until then
}

// Server is the mock. Create it with New.
type Server struct {
	cfg     Config
	started time.Time
	slots   chan struct{}
	now     func() time.Time
	sleep   func(time.Duration)

	running, waiting atomic.Int64
	promptTokens     atomic.Int64
	genTokens        atomic.Int64
	success          atomic.Int64
	ttft, e2e        *histogram
}

// New returns a server that starts "loading" now.
func New(cfg Config) *Server {
	if cfg.MaxSeqs <= 0 {
		cfg.MaxSeqs = 64
	}
	if cfg.TokensPerSec <= 0 {
		cfg.TokensPerSec = 40
	}
	if cfg.DefaultTokens <= 0 {
		cfg.DefaultTokens = 64
	}
	if cfg.Model == "" {
		cfg.Model = "mock/llama-3.1-8b-instruct"
	}
	return &Server{
		cfg:     cfg,
		started: time.Now(),
		slots:   make(chan struct{}, cfg.MaxSeqs),
		now:     time.Now,
		sleep:   time.Sleep,
		ttft:    newHistogram(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
		e2e:     newHistogram(0.5, 1, 2.5, 5, 10, 30, 60, 120),
	}
}

// Handler serves the API, /health and /metrics.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", s.health)
	mux.HandleFunc("GET /v1/models", s.models)
	mux.HandleFunc("POST /v1/chat/completions", s.chat)
	mux.HandleFunc("GET /metrics", s.metrics)
	return mux
}

// Loaded reports whether the model has finished loading.
func (s *Server) Loaded() bool { return s.now().Sub(s.started) >= s.cfg.LoadTime }

func (s *Server) health(w http.ResponseWriter, _ *http.Request) {
	if !s.Loaded() {
		http.Error(w, "loading model", http.StatusServiceUnavailable)
		return
	}
	w.WriteHeader(http.StatusOK)
}

func (s *Server) models(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, map[string]any{
		"object": "list",
		"data":   []map[string]any{{"id": s.cfg.Model, "object": "model", "owned_by": "vllm"}},
	})
}

type chatRequest struct {
	Model    string `json:"model"`
	Messages []struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	} `json:"messages"`
	MaxTokens int  `json:"max_tokens"`
	Stream    bool `json:"stream"`
}

func (s *Server) chat(w http.ResponseWriter, r *http.Request) {
	if !s.Loaded() {
		http.Error(w, "loading model", http.StatusServiceUnavailable)
		return
	}
	var req chatRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
		apiError(w, http.StatusBadRequest, "invalid JSON body")
		return
	}
	if req.Model != "" && req.Model != s.cfg.Model {
		apiError(w, http.StatusNotFound, fmt.Sprintf("model %q is not served here", req.Model))
		return
	}
	prompt := 0
	for _, m := range req.Messages {
		prompt += estimateTokens(m.Content)
	}
	n := req.MaxTokens
	if n <= 0 {
		n = s.cfg.DefaultTokens
	}

	// Wait for a batch slot, like a request in vLLM's waiting queue.
	start := s.now()
	s.waiting.Add(1)
	select {
	case s.slots <- struct{}{}:
		s.waiting.Add(-1)
	case <-r.Context().Done():
		s.waiting.Add(-1)
		return
	}
	s.running.Add(1)
	defer func() {
		s.running.Add(-1)
		<-s.slots
	}()
	s.promptTokens.Add(int64(prompt))

	id := fmt.Sprintf("chatcmpl-mock-%d", start.UnixNano())
	perToken := time.Duration(float64(time.Second) / s.cfg.TokensPerSec)
	var flusher http.Flusher
	if req.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		flusher, _ = w.(http.Flusher)
	}

	generated := 0
	for i := 0; i < n; i++ {
		if r.Context().Err() != nil {
			s.genTokens.Add(int64(generated))
			return
		}
		s.sleep(perToken)
		generated++
		if i == 0 {
			s.ttft.observe(s.now().Sub(start).Seconds())
		}
		if req.Stream {
			fmt.Fprintf(w, "data: %s\n\n", mustJSON(chunk(id, s.cfg.Model, "tok ", "")))
			if flusher != nil {
				flusher.Flush()
			}
		}
	}
	s.genTokens.Add(int64(generated))
	s.success.Add(1)
	s.e2e.observe(s.now().Sub(start).Seconds())

	usage := map[string]int{"prompt_tokens": prompt, "completion_tokens": generated, "total_tokens": prompt + generated}
	if req.Stream {
		final := chunk(id, s.cfg.Model, "", "length")
		final["usage"] = usage
		fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", mustJSON(final))
		return
	}
	writeJSON(w, map[string]any{
		"id":      id,
		"object":  "chat.completion",
		"created": start.Unix(),
		"model":   s.cfg.Model,
		"choices": []map[string]any{{
			"index":         0,
			"message":       map[string]string{"role": "assistant", "content": strings.TrimSpace(strings.Repeat("tok ", generated))},
			"finish_reason": "length",
		}},
		"usage": usage,
	})
}

func chunk(id, model, content, finish string) map[string]any {
	choice := map[string]any{"index": 0, "delta": map[string]string{}}
	if content != "" {
		choice["delta"] = map[string]string{"content": content}
	}
	if finish != "" {
		choice["finish_reason"] = finish
	}
	return map[string]any{"id": id, "object": "chat.completion.chunk", "model": model, "choices": []any{choice}}
}

// metrics writes vLLM's metric names in the Prometheus text format.
func (s *Server) metrics(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	label := fmt.Sprintf(`model_name=%q`, s.cfg.Model)
	gauge := func(name, help string, v int64) {
		fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s gauge\n%s{%s} %d\n", name, help, name, name, label, v)
	}
	counter := func(name, help string, v int64) {
		fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s counter\n%s{%s} %d\n", name, help, name, name, label, v)
	}
	gauge("vllm:num_requests_running", "Number of requests in the model execution batch.", s.running.Load())
	gauge("vllm:num_requests_waiting", "Number of requests waiting to be processed.", s.waiting.Load())
	counter("vllm:prompt_tokens_total", "Number of prefill tokens processed.", s.promptTokens.Load())
	counter("vllm:generation_tokens_total", "Number of generation tokens processed.", s.genTokens.Load())
	counter("vllm:request_success_total", "Count of successfully processed requests.", s.success.Load())
	s.ttft.write(w, "vllm:time_to_first_token_seconds", "Histogram of time to first token in seconds.", label)
	s.e2e.write(w, "vllm:e2e_request_latency_seconds", "Histogram of end to end request latency in seconds.", label)
}

// estimateTokens is the usual four-characters-per-token rule of thumb.
func estimateTokens(s string) int { return (len(s) + 3) / 4 }

func apiError(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{"message": msg, "type": "invalid_request_error", "code": code}})
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

func mustJSON(v any) string {
	b, _ := json.Marshal(v)
	return string(b)
}

type histogram struct {
	mu      sync.Mutex
	bounds  []float64
	counts  []int64
	sum     float64
	samples int64
}

func newHistogram(bounds ...float64) *histogram {
	return &histogram{bounds: bounds, counts: make([]int64, len(bounds))}
}

func (h *histogram) observe(v float64) {
	h.mu.Lock()
	defer h.mu.Unlock()
	for i, b := range h.bounds {
		if v <= b {
			h.counts[i]++
		}
	}
	h.sum += v
	h.samples++
}

func (h *histogram) write(w io.Writer, name, help, label string) {
	h.mu.Lock()
	defer h.mu.Unlock()
	fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s histogram\n", name, help, name)
	for i, b := range h.bounds {
		fmt.Fprintf(w, "%s_bucket{%s,le=\"%g\"} %d\n", name, label, b, h.counts[i])
	}
	fmt.Fprintf(w, "%s_bucket{%s,le=\"+Inf\"} %d\n", name, label, h.samples)
	fmt.Fprintf(w, "%s_sum{%s} %g\n%s_count{%s} %d\n", name, label, h.sum, name, label, h.samples)
}
