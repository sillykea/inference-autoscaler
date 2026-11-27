// Command mockvllm runs a fake vLLM server for testing the autoscaling setup
// without a GPU. See internal/mockvllm.
//
//	go run ./cmd/mockvllm -load-time 20s -max-seqs 8 -tokens-per-sec 30
package main

import (
	"context"
	"flag"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/sillykea/inference-autoscaler/internal/mockvllm"
)

func main() {
	var cfg mockvllm.Config
	addr := flag.String("listen", ":8000", "listen address")
	flag.StringVar(&cfg.Model, "model", "mock/llama-3.1-8b-instruct", "served model name")
	flag.IntVar(&cfg.MaxSeqs, "max-seqs", 64, "sequences generated at once (vLLM --max-num-seqs)")
	flag.Float64Var(&cfg.TokensPerSec, "tokens-per-sec", 40, "decode speed of one sequence")
	flag.IntVar(&cfg.DefaultTokens, "default-tokens", 64, "output tokens when a request sets no max_tokens")
	flag.DurationVar(&cfg.LoadTime, "load-time", 0, "time before /health passes, as if loading weights")
	drain := flag.Duration("drain", 60*time.Second, "how long to let in-flight requests finish on SIGTERM")
	flag.Parse()

	log := slog.New(slog.NewJSONHandler(os.Stdout, nil))
	srv := &http.Server{Addr: *addr, Handler: mockvllm.New(cfg).Handler(), ReadHeaderTimeout: 10 * time.Second}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	go func() {
		log.Info("listening", "addr", *addr, "model", cfg.Model, "load_time", cfg.LoadTime.String())
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Error("server failed", "err", err)
			os.Exit(1)
		}
	}()
	<-ctx.Done()

	// Kubernetes stops sending traffic once the pod is terminating; finish
	// what is in flight, as vLLM does, so a scale-down drops no requests.
	log.Info("draining", "timeout", drain.String())
	shutdown, cancel := context.WithTimeout(context.Background(), *drain)
	defer cancel()
	if err := srv.Shutdown(shutdown); err != nil {
		log.Error("drain incomplete", "err", err)
	}
}
