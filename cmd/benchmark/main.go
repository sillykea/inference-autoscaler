// Command benchmark measures a vLLM (or any OpenAI-compatible) server at
// increasing concurrency and prints the simulator flags that match it.
//
//	go run ./cmd/benchmark -url http://localhost:8000 -model qwen2.5-7b
//
// See docs/gpu-benchmark.md for running it on a real GPU instance.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/sillykea/inference-autoscaler/internal/bench"
)

func main() {
	cfg := bench.Config{}
	flag.StringVar(&cfg.URL, "url", "http://localhost:8000", "server base URL")
	flag.StringVar(&cfg.Model, "model", "", "served model name")
	flag.StringVar(&cfg.APIKey, "api-key", "", "bearer token, if the server needs one")
	levels := flag.String("concurrency", "1,4,8,16,32,64", "comma-separated concurrency levels")
	flag.DurationVar(&cfg.Duration, "duration", 60*time.Second, "time per level")
	flag.IntVar(&cfg.MaxTokens, "max-tokens", 350, "output tokens per request (the simulator's mean)")
	flag.IntVar(&cfg.PromptWords, "prompt-words", 700, "prompt length in words (~900 tokens, the simulator's mean)")
	flag.Parse()
	if cfg.Model == "" {
		fmt.Fprintln(os.Stderr, "-model is required")
		os.Exit(2)
	}
	for _, s := range strings.Split(*levels, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil || n < 1 {
			fmt.Fprintf(os.Stderr, "bad concurrency %q\n", s)
			os.Exit(2)
		}
		cfg.Concurrency = append(cfg.Concurrency, n)
	}

	fmt.Printf("Benchmarking %s at %s, %s per level, %d output tokens per request\n\n", cfg.Model, cfg.URL, cfg.Duration, cfg.MaxTokens)
	results, err := bench.Run(context.Background(), cfg)
	w := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(w, "concurrency\trequests\terrors\ttokens/s\tper sequence\tTTFT p50\tTTFT p95\t")
	for _, l := range results {
		fmt.Fprintf(w, "%d\t%d\t%d\t%.0f\t%.1f\t%s\t%s\t\n", l.Concurrency, l.Requests, l.Errors,
			l.TokensPerSec(), l.TokensPerSec()/float64(l.Concurrency), l.TTFT50.Round(time.Millisecond), l.TTFT95.Round(time.Millisecond))
	}
	w.Flush()
	if err != nil {
		fmt.Fprintln(os.Stderr, "\n"+err.Error())
		os.Exit(1)
	}

	peak, half, err := bench.Fit(results)
	if err != nil {
		fmt.Fprintln(os.Stderr, "\nfit:", err)
		os.Exit(1)
	}
	best := 0.0
	for _, l := range results {
		best = max(best, l.TokensPerSec())
	}
	fmt.Printf("\nFitted curve: %.0f tokens/s at a full batch, half of that at %.0f sequences.\n", peak, half)
	if peak > 1.5*best {
		// A hard batch limit (like --max-num-seqs) flattens throughput
		// abruptly, which the smooth curve extrapolates past. Trust what
		// was measured instead.
		fmt.Printf("The fit is %.1fx the best measured (%.0f tokens/s): throughput hit a hard limit rather than levelling off.\n", peak/best, best)
		fmt.Printf("Using the measured maximum, with the batch size that reached half of it.\n")
		peak = best
		for _, l := range results {
			if l.TokensPerSec() >= best/2 {
				half = float64(l.Concurrency)
				break
			}
		}
	}
	fmt.Printf("Rerun the simulation on these numbers (add your measured cold start and price):\n\n")
	fmt.Printf("  go run ./cmd/simulate -tokens-per-sec %.0f -half-batch %.0f -cold-start <seconds> -gpu-hourly <usd>\n", peak, half)
}
