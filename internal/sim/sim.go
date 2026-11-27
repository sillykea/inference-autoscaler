package sim

import (
	"math"
	"sort"
)

// Pool describes the GPU replicas and the gateway in front of them. The
// defaults are assumptions for an 8B model on one 24 GB GPU per replica; put
// your own measurements in before trusting a cost figure.
type Pool struct {
	MaxSeqs          int     // vLLM --max-num-seqs: sequences batched at once
	PeakTokensPerSec float64 // aggregate decode throughput with a full batch
	HalfBatch        float64 // batch size that reaches half of the peak
	PrefillPerSec    float64 // prompt tokens processed per second per sequence
	SaturationBatch  int     // running sequences at which the GPU reads ~100% busy
	ColdStart        float64 // new node + image pull + weights into GPU memory, seconds
	GPUHourly        float64 // price of one replica's node per hour, USD
	Timeout          float64 // gateway gives up on the pool after this long without a first token
	PollInterval     float64 // KEDA polling and HPA sync period, seconds

	// Hosted model the gateway falls back to while the pool is empty or slow.
	HostedInputPer1K  float64
	HostedOutputPer1K float64
}

// DefaultPool is an L4/A10G-class node serving an 8B model, with a hosted
// small model (priced like gpt-4o-mini) as the fallback.
func DefaultPool() Pool {
	return Pool{
		MaxSeqs:           64,
		PeakTokensPerSec:  1400,
		HalfBatch:         24,
		PrefillPerSec:     6000,
		SaturationBatch:   4,
		ColdStart:         150,
		GPUHourly:         1.00,
		Timeout:           30,
		PollInterval:      15,
		HostedInputPer1K:  0.00015,
		HostedOutputPer1K: 0.0006,
	}
}

// Signal is what the autoscaler scales on.
type Signal int

const (
	// QueueDepth is running plus waiting requests per replica, from vLLM's
	// vllm:num_requests_running and vllm:num_requests_waiting.
	QueueDepth Signal = iota
	// GPUUtil is the share of time the GPU was busy, as DCGM reports it.
	GPUUtil
)

// Policy is one autoscaling setup.
type Policy struct {
	Name string

	// Fixed > 0 means an always-on pool of that size and no autoscaler.
	Fixed int

	Min, Max int
	// BusinessHoursMin is a floor on weekdays 08:00-19:00, which a KEDA cron
	// trigger provides. It keeps a warm replica while people are working.
	BusinessHoursMin int

	Signal Signal
	Target float64 // per replica: requests for QueueDepth, 0..1 for GPUUtil

	ActivationRPS   float64 // wake from zero when gateway demand goes above this
	Cooldown        float64 // seconds without demand before scaling to zero
	ScaleDownWindow float64 // HPA scale-down stabilisation window, seconds
}

// Result is what a policy did over the whole trace.
type Result struct {
	Policy   string
	Requests int

	Served   int // answered by the pool
	Fallback int // answered by the hosted model (pool empty, warming or too slow)
	Failed   int // personal-data requests with no local replica to take them

	TTFT50, TTFT95, TTFT99 float64 // seconds, pool-served requests only

	GPUHours    float64
	GPUCost     float64
	HostedCost  float64
	PoolTokens  int // prompt + output tokens the pool processed
	ColdStarts  int
	MaxReplicas int
}

// TotalCost is GPU time plus hosted fallback spend.
func (r Result) TotalCost() float64 { return r.GPUCost + r.HostedCost }

// PoolCostPer1K is what a thousand tokens cost on the pool alone.
func (r Result) PoolCostPer1K() float64 {
	if r.PoolTokens == 0 {
		return 0
	}
	return r.GPUCost / float64(r.PoolTokens) * 1000
}

// FallbackShare is the share of requests that the pool did not answer.
func (r Result) FallbackShare() float64 {
	if r.Requests == 0 {
		return 0
	}
	return float64(r.Fallback+r.Failed) / float64(r.Requests)
}

type active struct {
	prefill   float64 // seconds of prompt processing left
	remaining float64 // output tokens left
	tokens    int
}

type replica struct {
	readyAt  float64
	draining bool
	running  []*active
}

func (r *replica) ready(t float64) bool { return t >= r.readyAt }

type queued struct {
	req      Request
	enqueued float64
}

type recommendation struct {
	at      float64
	desired int
}

// Run replays reqs against the pool under the policy. Requests must be
// sorted by arrival time, as Generate returns them.
func Run(reqs []Request, pool Pool, pol Policy) Result {
	const dt = 0.25
	res := Result{Policy: pol.Name, Requests: len(reqs)}

	var reps []*replica
	if pol.Fixed > 0 {
		for i := 0; i < pol.Fixed; i++ {
			reps = append(reps, &replica{readyAt: 0})
		}
	}

	var (
		queue      []queued
		ttfts      []float64
		history    []recommendation
		next       int     // next request to arrive
		lastActive = -1e18 // last poll that saw demand above the activation threshold
		nextPoll   = 0.0
		arrivals   []float64 // arrival times in the last minute, for activation
	)
	end := 0.0
	if len(reqs) > 0 {
		end = reqs[len(reqs)-1].Arrive
	}

	for t := 0.0; ; t += dt {
		if t > end && next == len(reqs) && len(queue) == 0 && busy(reps) == 0 {
			break
		}

		// Arrivals. With no ready replica the Service has no endpoints, the
		// connection is refused and the gateway moves to the next target.
		readyCount := 0
		for _, r := range reps {
			if r.ready(t) && !r.draining {
				readyCount++
			}
		}
		for next < len(reqs) && reqs[next].Arrive < t+dt {
			req := reqs[next]
			next++
			arrivals = append(arrivals, req.Arrive)
			if readyCount == 0 {
				res.missed(req, pool)
				continue
			}
			queue = append(queue, queued{req: req, enqueued: req.Arrive})
		}

		// Requests that waited past the gateway's timeout go elsewhere.
		for len(queue) > 0 && t-queue[0].enqueued > pool.Timeout {
			res.missed(queue[0].req, pool)
			queue = queue[1:]
		}

		// Fill free batch slots, least-loaded replica first.
		for len(queue) > 0 {
			r := leastLoaded(reps, t, pool.MaxSeqs)
			if r == nil {
				break
			}
			q := queue[0]
			queue = queue[1:]
			prefill := float64(q.req.PromptTokens) / pool.PrefillPerSec
			ttfts = append(ttfts, math.Max(0, t-q.req.Arrive)+prefill)
			r.running = append(r.running, &active{
				prefill:   prefill,
				remaining: float64(q.req.OutputTokens),
				tokens:    q.req.PromptTokens + q.req.OutputTokens,
			})
			res.Served++
		}

		// Decode: continuous batching shares the replica's throughput across
		// the sequences it is running.
		for _, r := range reps {
			n := len(r.running)
			if n == 0 {
				continue
			}
			perSeq := pool.PeakTokensPerSec * float64(n) / (float64(n) + pool.HalfBatch) / float64(n)
			kept := r.running[:0]
			for _, a := range r.running {
				if a.prefill > 0 {
					a.prefill -= dt
				} else {
					a.remaining -= perSeq * dt
				}
				if a.remaining > 0 {
					kept = append(kept, a)
				} else {
					res.PoolTokens += a.tokens
				}
			}
			r.running = kept
		}

		// A draining replica disappears once its last request finishes.
		kept := reps[:0]
		for _, r := range reps {
			if !(r.draining && len(r.running) == 0) {
				kept = append(kept, r)
			}
		}
		reps = kept

		res.GPUHours += float64(len(reps)) * dt / 3600 // draining replicas still bill
		serving := 0
		for _, r := range reps {
			if !r.draining {
				serving++
			}
		}
		res.MaxReplicas = max(res.MaxReplicas, serving)

		// Autoscaler.
		if pol.Fixed == 0 && t >= nextPoll {
			nextPoll = t + pool.PollInterval
			for len(arrivals) > 0 && arrivals[0] < t-60 {
				arrivals = arrivals[1:]
			}
			demand := float64(len(arrivals)) / 60
			if demand > pol.ActivationRPS {
				lastActive = t
			}
			current := 0
			for _, r := range reps {
				if !r.draining {
					current++
				}
			}
			desired := decide(pol, pool, t, current, demand, lastActive, len(queue), reps, &history)
			reps = scale(reps, current, desired, t, pool, &res)
		}
	}

	res.GPUCost = res.GPUHours * pool.GPUHourly
	sort.Float64s(ttfts)
	res.TTFT50 = percentile(ttfts, 0.50)
	res.TTFT95 = percentile(ttfts, 0.95)
	res.TTFT99 = percentile(ttfts, 0.99)
	return res
}

// missed records a request the pool did not take.
func (res *Result) missed(req Request, pool Pool) {
	if req.Personal {
		res.Failed++ // route_local: only local models may see personal data
		return
	}
	res.Fallback++
	res.HostedCost += float64(req.PromptTokens)/1000*pool.HostedInputPer1K +
		float64(req.OutputTokens)/1000*pool.HostedOutputPer1K
}

// decide returns the replica count the autoscaler wants: KEDA handles 0 and
// 1, the HPA algorithm handles the rest.
func decide(pol Policy, pool Pool, t float64, current int, demand, lastActive float64, waiting int, reps []*replica, history *[]recommendation) int {
	floor := pol.Min
	if businessHours(t) {
		floor = max(floor, pol.BusinessHoursMin)
	}

	if current == 0 {
		if demand > pol.ActivationRPS || floor > 0 {
			return max(1, floor)
		}
		return 0
	}

	running := 0
	for _, r := range reps {
		running += len(r.running)
	}

	// Scale to zero, as KEDA does: demand at or below the activation
	// threshold for the whole cooldown, and nothing in flight.
	if floor == 0 && t-lastActive > pol.Cooldown && running == 0 && waiting == 0 {
		*history = (*history)[:0]
		return 0
	}

	desired := current
	switch pol.Signal {
	case QueueDepth:
		ratio := float64(running+waiting) / float64(current) / pol.Target
		if math.Abs(ratio-1) > 0.1 { // HPA's default 10% tolerance
			desired = int(math.Ceil(float64(running+waiting) / pol.Target))
		}
	case GPUUtil:
		util, n := 0.0, 0
		for _, r := range reps {
			if r.ready(t) && !r.draining {
				util += math.Min(1, float64(len(r.running))/float64(pool.SaturationBatch))
				n++
			}
		}
		if n > 0 {
			ratio := util / float64(n) / pol.Target
			if math.Abs(ratio-1) > 0.1 {
				desired = int(math.Ceil(float64(current) * ratio))
			}
		}
	}
	desired = clamp(desired, max(1, floor), pol.Max)

	// HPA default scale-up limit: double, or add four, per period.
	desired = min(desired, max(current*2, current+4))

	// Scale-down stabilisation: use the highest recommendation in the window.
	*history = append(*history, recommendation{at: t, desired: desired})
	keep := (*history)[:0]
	highest := desired
	for _, h := range *history {
		if t-h.at <= pol.ScaleDownWindow {
			keep = append(keep, h)
			highest = max(highest, h.desired)
		}
	}
	*history = keep
	if desired < current {
		desired = min(current, highest)
	}
	return desired
}

// scale adds cold replicas or drains the least useful ones.
func scale(reps []*replica, current, desired int, t float64, pool Pool, res *Result) []*replica {
	for ; current < desired; current++ {
		reps = append(reps, &replica{readyAt: t + pool.ColdStart})
		res.ColdStarts++
	}
	for ; current > desired; current-- {
		// Drain a replica that is still starting, otherwise the least busy.
		var pick *replica
		for _, r := range reps {
			if r.draining {
				continue
			}
			if pick == nil || (!r.ready(t) && pick.ready(t)) ||
				(r.ready(t) == pick.ready(t) && len(r.running) < len(pick.running)) {
				pick = r
			}
		}
		if pick == nil {
			break
		}
		pick.draining = true
	}
	return reps
}

func leastLoaded(reps []*replica, t float64, maxSeqs int) *replica {
	var best *replica
	for _, r := range reps {
		if !r.ready(t) || r.draining || len(r.running) >= maxSeqs {
			continue
		}
		if best == nil || len(r.running) < len(best.running) {
			best = r
		}
	}
	return best
}

func busy(reps []*replica) int {
	n := 0
	for _, r := range reps {
		n += len(r.running)
	}
	return n
}

// businessHours is weekdays 08:00-19:00, matching the KEDA cron trigger.
func businessHours(t float64) bool {
	day := int(t / 86400)
	hour := math.Mod(t, 86400) / 3600
	return day%7 < 5 && hour >= 8 && hour < 19
}

func clamp(v, lo, hi int) int { return max(lo, min(v, hi)) }

func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	i := int(math.Ceil(p*float64(len(sorted)))) - 1
	return sorted[clamp(i, 0, len(sorted)-1)]
}
