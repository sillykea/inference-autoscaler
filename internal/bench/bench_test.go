package bench

import (
	"context"
	"math"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/sillykea/inference-autoscaler/internal/mockvllm"
)

func TestRunAgainstTheMock(t *testing.T) {
	srv := httptest.NewServer(mockvllm.New(mockvllm.Config{Model: "m", MaxSeqs: 4, TokensPerSec: 2000}).Handler())
	defer srv.Close()
	levels, err := Run(context.Background(), Config{
		URL: srv.URL, Model: "m", Concurrency: []int{1, 4, 8}, Duration: 300 * time.Millisecond, MaxTokens: 10, PromptWords: 20,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(levels) != 3 {
		t.Fatalf("%d levels", len(levels))
	}
	for _, l := range levels {
		if l.Requests == 0 || l.Errors != 0 || l.OutputTokens != 10*l.Requests || l.TTFT50 <= 0 {
			t.Errorf("level %+v", l)
		}
	}
	// The mock batches at most 4: 8 concurrent clients get no more than 4 do.
	if levels[2].TokensPerSec() > levels[1].TokensPerSec()*1.3 {
		t.Errorf("throughput above max-num-seqs: %.0f at 8 vs %.0f at 4", levels[2].TokensPerSec(), levels[1].TokensPerSec())
	}
	if levels[2].TTFT95 <= levels[1].TTFT95 {
		t.Error("clients beyond the batch limit should wait longer for the first token")
	}
}

func TestFitRecoversTheCurve(t *testing.T) {
	peak, half := 1400.0, 24.0
	var levels []Level
	for _, n := range []int{1, 4, 16, 64} {
		agg := peak * float64(n) / (float64(n) + half)
		levels = append(levels, Level{Concurrency: n, OutputTokens: int(math.Round(agg * 100)), Seconds: 100})
	}
	p, h, err := Fit(levels)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(p-peak)/peak > 0.01 || math.Abs(h-half)/half > 0.02 {
		t.Fatalf("fit peak %.1f half %.2f, want %.0f and %.0f", p, h, peak, half)
	}
}

func TestFitNeedsSaturation(t *testing.T) {
	// Perfectly linear: no batch limit reached, no peak to report.
	levels := []Level{{Concurrency: 1, OutputTokens: 100, Seconds: 1}, {Concurrency: 2, OutputTokens: 200, Seconds: 1}}
	if _, _, err := Fit(levels); err == nil {
		t.Fatal("want an error for throughput that never levels off")
	}
	if _, _, err := Fit(levels[:1]); err == nil {
		t.Fatal("want an error for a single level")
	}
}
