// Package sim replays a week of chat traffic against a GPU pool under
// different autoscaling policies and reports what each one costs and how
// long users wait. It models the parts that decide the answer: Poisson
// arrivals with a working-day shape, vLLM-style continuous batching, cold
// starts, the gateway's fallback while the pool is empty, and the HPA
// algorithm that KEDA drives.
//
// Everything is deterministic for a given seed, so a change in the numbers
// always means a change in the model or its inputs.
package sim

import (
	"math"
	"math/rand/v2"
)

// Request is one chat completion.
type Request struct {
	Arrive       float64 // seconds since the start of the trace
	PromptTokens int
	OutputTokens int
	Personal     bool // contains personal data, so the gateway may only use local models
}

// TraceConfig shapes the traffic.
type TraceConfig struct {
	Days          int     // a trace starts on a Monday
	PeakRPS       float64 // weekday early-afternoon peak
	NightRPS      float64 // background rate outside working hours
	WeekendShare  float64 // weekend daytime traffic as a share of a weekday's
	PersonalShare float64 // share of requests the PII scanner flags
	Bursts        int     // short 3x spikes per weekday (a batch job, a demo)
	MeanPrompt    int
	MeanOutput    int
}

// DefaultTrace is an internal assistant used by a few hundred people in one
// time zone: busy in working hours, nearly silent at night and at weekends.
func DefaultTrace() TraceConfig {
	return TraceConfig{
		Days:          7,
		PeakRPS:       4,
		NightRPS:      0.01,
		WeekendShare:  0.1,
		PersonalShare: 0.1,
		Bursts:        2,
		MeanPrompt:    900,
		MeanOutput:    350,
	}
}

// Rate is the expected arrival rate at time t (seconds), before bursts.
func (c TraceConfig) Rate(t float64) float64 {
	day := int(t / 86400)
	hour := math.Mod(t, 86400) / 3600
	weekend := day%7 >= 5

	// Working hours 08:00-19:00: a ramp in, a lunch dip, a peak around 14:00
	// and a ramp out. Outside them, the night rate.
	work := 0.0
	if hour >= 8 && hour < 19 {
		x := (hour - 8) / 11 // 0..1 across the working day
		work = math.Sin(math.Pi*x) * (1 - 0.25*math.Exp(-math.Pow((hour-12.5)/0.6, 2)))
		work *= 0.85 + 0.15*math.Exp(-math.Pow((hour-14)/1.5, 2))
	}
	rate := c.PeakRPS * work
	if weekend {
		rate *= c.WeekendShare
	}
	return math.Max(rate, c.NightRPS)
}

// Generate draws the requests for the whole trace.
func Generate(c TraceConfig, seed uint64) []Request {
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	seconds := c.Days * 86400

	// Bursts: start times on weekdays, inside working hours, two minutes each.
	burstAt := map[int]bool{}
	for d := 0; d < c.Days; d++ {
		if d%7 >= 5 {
			continue
		}
		for b := 0; b < c.Bursts; b++ {
			start := d*86400 + (9+rng.IntN(9))*3600 + rng.IntN(3600)
			for s := start; s < start+120; s++ {
				burstAt[s] = true
			}
		}
	}

	var reqs []Request
	for s := 0; s < seconds; s++ {
		rate := c.Rate(float64(s))
		if burstAt[s] {
			rate *= 3
		}
		for i := poisson(rng, rate); i > 0; i-- {
			reqs = append(reqs, Request{
				Arrive:       float64(s) + rng.Float64(),
				PromptTokens: lognormal(rng, c.MeanPrompt, 0.8),
				OutputTokens: lognormal(rng, c.MeanOutput, 0.7),
				Personal:     rng.Float64() < c.PersonalShare,
			})
		}
	}
	return reqs
}

// poisson draws a Poisson count. Knuth's method is exact and fast enough for
// the small per-second rates here; past 30 a normal approximation is used.
func poisson(rng *rand.Rand, lambda float64) int {
	if lambda <= 0 {
		return 0
	}
	if lambda > 30 {
		n := int(math.Round(lambda + math.Sqrt(lambda)*rng.NormFloat64()))
		return max(n, 0)
	}
	l, k, p := math.Exp(-lambda), 0, 1.0
	for {
		p *= rng.Float64()
		if p <= l {
			return k
		}
		k++
	}
}

// lognormal draws a token count with the given mean and log-space spread,
// which gives the long tail real prompts and answers have.
func lognormal(rng *rand.Rand, mean int, sigma float64) int {
	mu := math.Log(float64(mean)) - sigma*sigma/2
	return max(1, int(math.Exp(mu+sigma*rng.NormFloat64())))
}
