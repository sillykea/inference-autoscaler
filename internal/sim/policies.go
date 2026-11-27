package sim

// Policies are the setups the README compares. "queue, scale to zero" is
// the one deploy/keda/scaledobject.yaml implements; "zero at night" adds the
// working-hours floor that ADR 2 tested and decided against.
func Policies() []Policy {
	base := Policy{
		Max:             8,
		Signal:          QueueDepth,
		Target:          24,   // ~40% of max-num-seqs: room to absorb a burst while a replica starts
		ActivationRPS:   0.05, // 3 req/min: a trickle stays on the hosted model
		Cooldown:        600,
		ScaleDownWindow: 300,
	}

	alwaysOn := Policy{Name: "always on (3)", Fixed: 3}

	minOne := base
	minOne.Name = "queue, min 1"
	minOne.Min = 1

	toZero := base
	toZero.Name = "queue, scale to zero"

	night := base
	night.Name = "queue, zero at night"
	night.BusinessHoursMin = 1

	gpu := base
	gpu.Name = "GPU util 70%, min 1"
	gpu.Min = 1
	gpu.Signal = GPUUtil
	gpu.Target = 0.7

	return []Policy{alwaysOn, minOne, gpu, toZero, night}
}
