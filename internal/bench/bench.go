// Package bench measures an OpenAI-compatible server the way the simulator
// models it: aggregate decode throughput at each batch size, and time to
// first token. Fit turns the measurements into the simulator's two
// throughput parameters, so cmd/simulate can run on measured numbers
// instead of assumed ones.
package bench

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"
)

// Config is one benchmark run.
type Config struct {
	URL         string // base URL, such as http://localhost:8000
	Model       string
	APIKey      string
	Concurrency []int         // batch sizes to measure, such as 1, 4, 16, 64
	Duration    time.Duration // per level
	MaxTokens   int           // output tokens per request
	PromptWords int           // prompt length, roughly
	Client      *http.Client
}

// Level is what one concurrency level measured.
type Level struct {
	Concurrency  int
	Requests     int
	Errors       int
	OutputTokens int
	Seconds      float64
	TTFT50       time.Duration
	TTFT95       time.Duration
}

// TokensPerSec is aggregate decode throughput across the batch.
func (l Level) TokensPerSec() float64 {
	if l.Seconds == 0 {
		return 0
	}
	return float64(l.OutputTokens) / l.Seconds
}

// Run measures each concurrency level in turn.
func Run(ctx context.Context, cfg Config) ([]Level, error) {
	if cfg.Client == nil {
		cfg.Client = &http.Client{Timeout: 5 * time.Minute}
	}
	var out []Level
	for _, c := range cfg.Concurrency {
		l, err := runLevel(ctx, cfg, c)
		if err != nil {
			return out, err
		}
		out = append(out, l)
	}
	return out, nil
}

func runLevel(ctx context.Context, cfg Config, concurrency int) (Level, error) {
	ctx, cancel := context.WithTimeout(ctx, cfg.Duration)
	defer cancel()
	var (
		mu     sync.Mutex
		l      = Level{Concurrency: concurrency}
		ttfts  []time.Duration
		wg     sync.WaitGroup
		prompt = strings.TrimSpace(strings.Repeat("Explain how continuous batching works. ", max(1, cfg.PromptWords/5)))
	)
	start := time.Now()
	for w := 0; w < concurrency; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := 0; ctx.Err() == nil; i++ {
				// A different prompt each time, so no prefix cache makes it free.
				tokens, ttft, err := one(ctx, cfg, fmt.Sprintf("[%d.%d] %s", w, i, prompt))
				mu.Lock()
				switch {
				case err != nil && ctx.Err() != nil:
					// cut off by the end of the level: not an error
				case err != nil:
					l.Errors++
				default:
					l.Requests++
					l.OutputTokens += tokens
					ttfts = append(ttfts, ttft)
				}
				mu.Unlock()
			}
		}(w)
	}
	wg.Wait()
	l.Seconds = time.Since(start).Seconds()
	if l.Requests == 0 {
		return l, fmt.Errorf("no request completed at concurrency %d (%d errors)", concurrency, l.Errors)
	}
	sort.Slice(ttfts, func(i, j int) bool { return ttfts[i] < ttfts[j] })
	l.TTFT50 = ttfts[(len(ttfts)-1)*50/100]
	l.TTFT95 = ttfts[(len(ttfts)-1)*95/100]
	return l, nil
}

// one sends a streaming request and returns the output tokens and the
// time to the first token.
func one(ctx context.Context, cfg Config, prompt string) (int, time.Duration, error) {
	body, _ := json.Marshal(map[string]any{
		"model":          cfg.Model,
		"max_tokens":     cfg.MaxTokens,
		"stream":         true,
		"stream_options": map[string]any{"include_usage": true},
		"messages":       []map[string]string{{"role": "user", "content": prompt}},
	})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(cfg.URL, "/")+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return 0, 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	if cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+cfg.APIKey)
	}
	start := time.Now()
	resp, err := cfg.Client.Do(req)
	if err != nil {
		return 0, 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return 0, 0, fmt.Errorf("status %d", resp.StatusCode)
	}

	var ttft time.Duration
	chunks, usage := 0, 0
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 64<<10), 1<<20)
	for sc.Scan() {
		data, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok || data == "[DONE]" {
			continue
		}
		var ev struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
			Usage *struct {
				CompletionTokens int `json:"completion_tokens"`
			} `json:"usage"`
		}
		if json.Unmarshal([]byte(data), &ev) != nil {
			continue
		}
		if len(ev.Choices) > 0 && ev.Choices[0].Delta.Content != "" {
			if chunks == 0 {
				ttft = time.Since(start)
			}
			chunks++
		}
		if ev.Usage != nil {
			usage = ev.Usage.CompletionTokens
		}
	}
	if err := sc.Err(); err != nil {
		return 0, 0, err
	}
	if chunks == 0 {
		return 0, 0, errors.New("no tokens in the response")
	}
	if usage > 0 {
		return usage, ttft, nil // exact, when the server reports it
	}
	return chunks, ttft, nil
}

// Fit finds the simulator's throughput curve, aggregate(n) = peak * n / (n + half),
// from measured levels: 1/aggregate is linear in 1/n, so it is a least-squares
// line through (1/n, 1/aggregate). It needs at least two levels.
func Fit(levels []Level) (peak, half float64, err error) {
	var xs, ys []float64
	for _, l := range levels {
		if t := l.TokensPerSec(); t > 0 && l.Concurrency > 0 {
			xs = append(xs, 1/float64(l.Concurrency))
			ys = append(ys, 1/t)
		}
	}
	if len(xs) < 2 {
		return 0, 0, errors.New("need at least two concurrency levels with throughput")
	}
	n := float64(len(xs))
	var sx, sy, sxx, sxy float64
	for i := range xs {
		sx, sy, sxx, sxy = sx+xs[i], sy+ys[i], sxx+xs[i]*xs[i], sxy+xs[i]*ys[i]
	}
	den := n*sxx - sx*sx
	if den == 0 {
		return 0, 0, errors.New("concurrency levels must differ")
	}
	slope := (n*sxy - sx*sy) / den
	intercept := (sy - slope*sx) / n
	if intercept <= 0 {
		// Throughput still growing linearly at the largest batch measured:
		// the GPU is not saturated yet. Measure larger batches.
		return 0, 0, errors.New("throughput did not level off; measure higher concurrency")
	}
	peak = 1 / intercept
	half = math.Max(0, slope/intercept)
	return peak, half, nil
}
