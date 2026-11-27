package sim

import (
	"math"
	"testing"
)

func TestGenerateIsDeterministic(t *testing.T) {
	tr := DefaultTrace()
	tr.Days = 1
	a, b := Generate(tr, 7), Generate(tr, 7)
	if len(a) != len(b) {
		t.Fatalf("same seed, different lengths: %d vs %d", len(a), len(b))
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("request %d differs: %+v vs %+v", i, a[i], b[i])
		}
	}
	if c := Generate(tr, 8); len(c) == len(a) && c[0] == a[0] {
		t.Fatal("different seeds produced the same trace")
	}
}

func TestGenerateMatchesTheRateCurve(t *testing.T) {
	tr := DefaultTrace()
	tr.Days, tr.Bursts = 1, 0
	want := 0.0
	for s := 0; s < 86400; s++ {
		want += tr.Rate(float64(s))
	}
	got := float64(len(Generate(tr, 1)))
	if math.Abs(got-want)/want > 0.02 {
		t.Fatalf("got %.0f requests in a day, the curve expects %.0f", got, want)
	}
}

func TestRateShape(t *testing.T) {
	tr := DefaultTrace()
	hour := func(day int, h float64) float64 { return tr.Rate(float64(day)*86400 + h*3600) }
	if r := hour(0, 3); r != tr.NightRPS {
		t.Errorf("03:00 Monday = %.3f, want the night rate %.3f", r, tr.NightRPS)
	}
	if hour(0, 14) < 0.9*tr.PeakRPS {
		t.Errorf("14:00 Monday = %.2f, want close to the peak %.2f", hour(0, 14), tr.PeakRPS)
	}
	if hour(0, 12.5) >= hour(0, 13.5) {
		t.Error("no lunch dip")
	}
	if hour(5, 14) > tr.WeekendShare*tr.PeakRPS*1.01 {
		t.Errorf("Saturday 14:00 = %.2f, want at most %.2f", hour(5, 14), tr.WeekendShare*tr.PeakRPS)
	}
}

func TestEveryRequestIsAccountedFor(t *testing.T) {
	tr := DefaultTrace()
	tr.Days = 2
	reqs := Generate(tr, 3)
	for _, p := range Policies() {
		r := Run(reqs, DefaultPool(), p)
		if r.Served+r.Fallback+r.Failed != r.Requests {
			t.Errorf("%s: served %d + fallback %d + failed %d != %d requests",
				p.Name, r.Served, r.Fallback, r.Failed, r.Requests)
		}
	}
}

func steady(rps float64, seconds int) []Request {
	var reqs []Request
	gap := 1 / rps
	for t := 0.0; t < float64(seconds); t += gap {
		reqs = append(reqs, Request{Arrive: t, PromptTokens: 500, OutputTokens: 200})
	}
	return reqs
}

func TestFixedPoolWithHeadroomNeverFallsBack(t *testing.T) {
	r := Run(steady(1, 3600), DefaultPool(), Policy{Name: "fixed", Fixed: 2})
	if r.Fallback != 0 || r.Failed != 0 {
		t.Fatalf("fallback %d, failed %d; want none", r.Fallback, r.Failed)
	}
	if r.ColdStarts != 0 {
		t.Fatalf("a fixed pool had %d cold starts", r.ColdStarts)
	}
	if math.Abs(r.GPUHours-2) > 0.1 {
		t.Fatalf("GPU-hours = %.2f, want about 2 for two replicas over an hour", r.GPUHours)
	}
}

func TestScalesFromZeroAndBackDown(t *testing.T) {
	pool := DefaultPool()
	pol := Policy{Name: "zero", Max: 4, Signal: QueueDepth, Target: 24,
		ActivationRPS: 0.05, Cooldown: 300, ScaleDownWindow: 120}

	// Ten minutes of traffic, then silence.
	r := Run(steady(1, 600), pool, pol)
	if r.ColdStarts == 0 {
		t.Fatal("never scaled up from zero")
	}
	if r.Fallback == 0 {
		t.Fatal("requests during the cold start should fall back to the hosted model")
	}
	if r.Served == 0 {
		t.Fatal("the pool served nothing once warm")
	}
	// Up for the traffic, the cold start and the cooldown, then off: well
	// under the hour a min-1 pool would bill for the same trace.
	if r.GPUHours > 0.5 {
		t.Fatalf("GPU-hours = %.2f; the pool did not scale back to zero", r.GPUHours)
	}
}

func TestTrickleBelowActivationStaysOnHosted(t *testing.T) {
	pol := Policy{Name: "zero", Max: 4, Signal: QueueDepth, Target: 24,
		ActivationRPS: 0.05, Cooldown: 300, ScaleDownWindow: 120}
	r := Run(steady(0.01, 7200), DefaultPool(), pol) // one request every 100 s
	if r.ColdStarts != 0 || r.GPUHours != 0 {
		t.Fatalf("a trickle below the threshold woke the pool: %d cold starts, %.2f GPU-hours", r.ColdStarts, r.GPUHours)
	}
	if r.Fallback != r.Requests {
		t.Fatalf("fallback %d of %d", r.Fallback, r.Requests)
	}
}

func TestPersonalDataIsNeverSentToTheHostedModel(t *testing.T) {
	reqs := steady(1, 300)
	for i := range reqs {
		reqs[i].Personal = true
	}
	pol := Policy{Name: "zero", Max: 2, Signal: QueueDepth, Target: 24, ActivationRPS: 0.05, Cooldown: 300}
	r := Run(reqs, DefaultPool(), pol)
	if r.Fallback != 0 || r.HostedCost != 0 {
		t.Fatalf("personal requests reached the hosted model: %d, $%.4f", r.Fallback, r.HostedCost)
	}
	if r.Failed == 0 {
		t.Fatal("requests during the cold start should be refused, not silently dropped")
	}
}

// GPU utilisation saturates at a small batch, so a utilisation target keeps
// adding replicas long after the queue is empty. This is ADR 1 as a test.
func TestGPUUtilOverProvisionsComparedToQueueDepth(t *testing.T) {
	reqs := steady(2, 3*3600)
	queue := Run(reqs, DefaultPool(), Policy{Name: "queue", Min: 1, Max: 8, Signal: QueueDepth, Target: 24, ScaleDownWindow: 300})
	gpu := Run(reqs, DefaultPool(), Policy{Name: "gpu", Min: 1, Max: 8, Signal: GPUUtil, Target: 0.7, ScaleDownWindow: 300})
	if gpu.GPUHours < 2*queue.GPUHours {
		t.Fatalf("GPU util used %.1f GPU-hours, queue depth %.1f; expected at least double", gpu.GPUHours, queue.GPUHours)
	}
	if queue.TTFT95 > 2 {
		t.Fatalf("queue depth p95 TTFT %.2fs: saving money should not cost latency here", queue.TTFT95)
	}
}

func TestDecideRespectsToleranceAndScaleUpLimit(t *testing.T) {
	pool := DefaultPool()
	pol := Policy{Max: 20, Signal: QueueDepth, Target: 10, ScaleDownWindow: 300}
	running := func(n int) []*replica {
		r := &replica{}
		for i := 0; i < n; i++ {
			r.running = append(r.running, &active{})
		}
		return []*replica{r}
	}
	var h []recommendation

	// 10.5 per replica against a target of 10 is inside the 10% tolerance.
	if d := decide(pol, pool, 0, 2, 1, 0, 1, running(20), &h); d != 2 {
		t.Errorf("within tolerance: got %d, want 2", d)
	}
	// 200 in flight wants 20 replicas, but one step may only double or add four.
	h = nil
	if d := decide(pol, pool, 0, 2, 1, 0, 180, running(20), &h); d != 6 {
		t.Errorf("scale-up limit: got %d, want 6", d)
	}
	// Load drops right after: the stabilisation window holds the higher count.
	if d := decide(pol, pool, 15, 6, 1, 15, 0, running(5), &h); d != 6 {
		t.Errorf("scale-down window: got %d, want 6", d)
	}
}

func TestPercentile(t *testing.T) {
	s := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	if p := percentile(s, 0.5); p != 5 {
		t.Errorf("p50 = %v", p)
	}
	if p := percentile(s, 0.95); p != 10 {
		t.Errorf("p95 = %v", p)
	}
	if p := percentile(nil, 0.5); p != 0 {
		t.Errorf("empty p50 = %v", p)
	}
}

func BenchmarkWeek(b *testing.B) {
	reqs := Generate(DefaultTrace(), 1)
	pol := Policies()[3]
	for i := 0; i < b.N; i++ {
		Run(reqs, DefaultPool(), pol)
	}
}
