// Command simulate replays a synthetic week of traffic against a GPU pool
// under several autoscaling policies and prints a comparison table.
//
//	go run ./cmd/simulate
//	go run ./cmd/simulate -peak-rps 8 -cold-start 240 -gpu-hourly 0.8
//
// The defaults are assumptions, not measurements. Replace them with numbers
// from your own load test and your cloud bill before deciding anything.
package main

import (
	"flag"
	"fmt"
	"os"
	"text/tabwriter"

	"github.com/sillykea/inference-autoscaler/internal/sim"
)

func main() {
	tr := sim.DefaultTrace()
	pool := sim.DefaultPool()
	seed := flag.Uint64("seed", 1, "random seed for the traffic trace")
	flag.IntVar(&tr.Days, "days", tr.Days, "days of traffic, starting on a Monday")
	flag.Float64Var(&tr.PeakRPS, "peak-rps", tr.PeakRPS, "weekday peak requests per second")
	flag.Float64Var(&tr.NightRPS, "night-rps", tr.NightRPS, "background requests per second outside working hours")
	flag.Float64Var(&pool.ColdStart, "cold-start", pool.ColdStart, "seconds from scale-up to a ready replica")
	flag.Float64Var(&pool.GPUHourly, "gpu-hourly", pool.GPUHourly, "USD per replica-hour")
	flag.Float64Var(&pool.PeakTokensPerSec, "tokens-per-sec", pool.PeakTokensPerSec, "aggregate decode tokens/s of one replica with a full batch")
	flag.Float64Var(&pool.HalfBatch, "half-batch", pool.HalfBatch, "batch size that reaches half of -tokens-per-sec (cmd/benchmark fits both)")
	markdown := flag.Bool("markdown", false, "print a Markdown table")
	flag.Parse()

	reqs := sim.Generate(tr, *seed)
	var results []sim.Result
	for _, p := range sim.Policies() {
		results = append(results, sim.Run(reqs, pool, p))
	}

	fmt.Printf("%d days, %d requests, peak %.1f req/s, cold start %.0fs, $%.2f per GPU-hour\n\n",
		tr.Days, len(reqs), tr.PeakRPS, pool.ColdStart, pool.GPUHourly)
	if *markdown {
		printMarkdown(results)
		return
	}
	w := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(w, "policy\tGPU-hours\tGPU $\thosted $\ttotal $\tpool $/1M tok\tnot on pool\tPII refused\tTTFT p50\tp95\tp99\tcold starts\tmax\t")
	for _, r := range results {
		fmt.Fprintf(w, "%s\t%.0f\t%.0f\t%.2f\t%.0f\t%.3f\t%.2f%%\t%d\t%.2fs\t%.2fs\t%.2fs\t%d\t%d\t\n",
			r.Policy, r.GPUHours, r.GPUCost, r.HostedCost, r.TotalCost(), r.PoolCostPer1K()*1000,
			100*r.FallbackShare(), r.Failed, r.TTFT50, r.TTFT95, r.TTFT99, r.ColdStarts, r.MaxReplicas)
	}
	w.Flush()
}

func printMarkdown(results []sim.Result) {
	fmt.Println("| Policy | GPU-hours | Total $ | Pool $ per 1M tokens | Not served by pool | PII refused | TTFT p95 | Cold starts | Max replicas |")
	fmt.Println("|---|---|---|---|---|---|---|---|---|")
	for _, r := range results {
		fmt.Printf("| %s | %.0f | %.0f | %.3f | %.2f%% | %d | %.2fs | %d | %d |\n",
			r.Policy, r.GPUHours, r.TotalCost(), r.PoolCostPer1K()*1000,
			100*r.FallbackShare(), r.Failed, r.TTFT95, r.ColdStarts, r.MaxReplicas)
	}
}
