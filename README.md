# inference-autoscaler

[![ci](https://github.com/sillykea/inference-autoscaler/actions/workflows/ci.yml/badge.svg)](https://github.com/sillykea/inference-autoscaler/actions/workflows/ci.yml)
[![e2e](https://github.com/sillykea/inference-autoscaler/actions/workflows/e2e.yml/badge.svg)](https://github.com/sillykea/inference-autoscaler/actions/workflows/e2e.yml)

Self-hosted LLM inference on Kubernetes that costs nothing when nobody is using it. vLLM serves the model on GPU nodes, KEDA scales it from zero to eight replicas on queue depth, Karpenter adds and removes the GPU nodes underneath, and [llm-gateway](https://github.com/sillykea/llm-gateway) sends requests to a hosted model while the pool is asleep or warming up. A Prometheus rule turns all of it into one number: what a thousand tokens actually cost.

The hard part of self-hosting isn't serving the model, it's the bill. A GPU node left on all week for an internal assistant that people use from nine to six is idle most of the time you pay for it. Scaling to zero fixes the bill, but brings three new problems: the first request of the morning waits for a node, the autoscaler can't read metrics from a pool that doesn't exist, and requests with personal data can't just go to a hosted API instead. This repo handles all three and measures what each choice costs.

```mermaid
flowchart LR
    A[Apps] --> G[llm-gateway]
    G -->|chat-default, pool up| V[vLLM pods<br/>GPU nodes]
    G -->|pool empty or warming| H[Hosted model]
    G -. demand .-> P[(Prometheus)]
    V -. queue depth, tokens .-> P
    P --> K[KEDA] -->|0..8 replicas| V
    V --> N[Karpenter<br/>g6 / g5 nodes]
    P --> D[Cost dashboard]
```

## How it works

**Wake on demand from the gateway.** At zero replicas vLLM exports no metrics, so nothing in the pool can say "I'm needed". The gateway can: every request for the pool counts towards `llm_gateway_requests_total{provider="vllm"}`, and once its circuit breaker opens, towards `llm_gateway_breaker_skips_total`. KEDA wakes the pool when that demand passes 3 requests a minute. Below that, a stray request at 2 a.m. goes to the hosted model instead of paying for a 150-second cold start.

**Scale on queue depth, not GPU utilisation.** Once awake, KEDA scales on vLLM's running plus waiting requests, aiming for 24 per replica, which is about 40% of `--max-num-seqs`. GPU utilisation is the obvious signal and the wrong one: it reads close to 100% with only a handful of sequences in the batch, so a utilisation target keeps adding replicas long after the queue is empty ([ADR 1](docs/adr/0001-scale-on-queue-depth.md)).

**Fall back while warming.** With no ready pod, the Service has no endpoints, the connection is refused, and the gateway moves on to the next target for the alias. Requests flagged as personal data are the exception: `route_local` only allows local models, so they get a 503 until the pool is up. The simulator counts them, and [ADR 2](docs/adr/0002-scale-to-zero.md) covers when that trade isn't worth it.

**Nodes follow pods.** A Karpenter NodePool launches a one-GPU g6 node (L4), or g5 (A10G) if L4 is short, when a vLLM pod is pending, and removes the node a minute after it empties. A PodDisruptionBudget lets it consolidate one node at a time, and the 120-second termination grace period lets a replica finish what it's generating before the node goes.

**Cost per token, live.** Recording rules divide the GPU spend (replicas × hourly price, counted from node launch, not readiness) by the tokens the pool processed, and track what the gateway spent on hosted fallback separately ([ADR 3](docs/adr/0003-cost-per-token.md)). The Grafana dashboard puts both next to the replica count and the time to first token.

## What the policies cost

`cmd/simulate` replays a synthetic week of traffic against the pool under five policies. The traffic is a team assistant used in working hours: 466,681 requests, peaking at 4 req/s with a lunch dip, two 3× bursts a day, quiet weekends and a trickle at night, with 10% of requests flagged as personal data. A replica is modelled as continuous batching with 1,400 tokens/s at a full batch, a 150 s cold start and $1.00 an hour. **These are assumptions, not measurements**: replace them with your own load test and bill (see the flags) before deciding anything.

| Policy | GPU-hours | Total $/week | Pool $ per 1M tokens | Not served by pool | PII refused | TTFT p95 | Cold starts |
|---|---|---|---|---|---|---|---|
| Always on, 3 replicas | 504 | 504 | 0.864 | 0.03% | 13 | 0.79s | 0 |
| Queue depth, min 1 | 221 | 222 | 0.380 | 0.21% | 100 | 0.80s | 152 |
| GPU util 70%, min 1 | 503 | 503 | 0.862 | 0.00% | 0 | 0.75s | 161 |
| **Queue depth, scale to zero** | **136** | **138** | **0.236** | **0.91%** | **409** | **0.80s** | **194** |
| Queue depth, zero at night only | 136 | 138 | 0.236 | 0.90% | 404 | 0.80s | 194 |

Scaling to zero cuts the weekly bill by 73% against an always-on pool, for under 1% of requests answered by the hosted model ($1.31 of fallback spend). The GPU utilisation policy spends as much as the always-on pool to buy a slightly better tail. A working-hours floor (a KEDA cron trigger) changes almost nothing for this traffic, because the pool is never empty during the day anyway, so it isn't in the manifests.

Two things the simulation changed about the design:

- **Without an activation threshold the pool never sleeps.** At 0.01 req/s a request arrives every 100 s on average, so a 10-minute cooldown never ends. The first version of the trigger woke on any traffic. Now a trickle below 3 req/min stays on the hosted model.
- **Self-hosting isn't automatically cheaper.** At $0.86 per million tokens, the always-on pool costs about three times the hosted fallback at the prices in the gateway config ($0.15 in and $0.60 out per million, about $0.28 blended for this traffic). Self-hosting pays for itself only when replicas are busy when they're up, which is the whole point of this repo. The other reason to self-host is the personal data that can't leave.

Sensitivity, same week: with a 300 s cold start, scale-to-zero still costs $139 and serves 99.06% on the pool. At 10 req/s peak, the fixed pool of three is overwhelmed (p95 TTFT 29.8 s, 3.8% on the hosted model), while scale-to-zero spends $238 and keeps p95 under a second.

```bash
go run ./cmd/simulate                                 # the table above
go run ./cmd/simulate -cold-start 300 -gpu-hourly 0.8 # your numbers
```

## Validation without a GPU

**On a real cluster, in CI.** [test/e2e](test/e2e/run.sh) runs the ScaledObject, rules and ServiceMonitor from `deploy/` on kind against real KEDA, Prometheus Operator and llm-gateway, with the mock vLLM as the pool and a second mock as the hosted model. Each run checks the whole cycle; on the first passing run (cooldown shortened to 30 s for CI, triggers and thresholds unchanged):

| Step | Result |
|---|---|
| No traffic | KEDA scaled the pool to zero |
| Traffic while asleep | answered by the hosted model |
| Gateway demand | woke the pool 53 s after traffic started; a replica was ready 21 s later |
| Pool ready | the gateway moved traffic to it |
| Cost rules | recorded a cost per 1,000 tokens |
| Traffic stops | back to zero after 171 s: the 2-minute rate window, then the cooldown |

Writing it found a bug in the test, not the setup: Kubernetes omits `status.replicas` at zero, so the first version never saw the pool reach the zero KEDA had already scaled it to.

**Offline, on every push:**

| What | How |
|---|---|
| Every manifest, including KEDA, Karpenter and Prometheus Operator objects | `kubeconform -strict` against the upstream schemas |
| Every PromQL expression in the rules, KEDA triggers and dashboard | `promtool check rules` |
| Cost rules, alerts and the KEDA queries on known input | `promtool test rules`: [test/promql](test/promql/rules_test.yml) runs the exact query KEDA will run |
| Scaling behaviour | the simulator's tests: scale from zero and back, the activation threshold, personal data never reaching the hosted model, HPA tolerance and stabilisation |
| The serving contract | `cmd/mockvllm`, a fake vLLM with the same API, batch limit, loading phase and metric names |

The PromQL tests found a real bug before any cluster did: the demand query first used `rate(...[1m])`, which returns nothing when the window holds only one scrape, so KEDA would have read zero demand and left the pool asleep. It now uses a 2-minute window, and each half of the sum defaults to zero on its own, because the breaker metric doesn't exist until the breaker first opens.

**Not yet run on GPUs.** The manifests, rules and scaling logic are validated as above, and the cost figures come from the simulator's assumptions. `cmd/benchmark` measures a real vLLM server at increasing concurrency and fits the simulator's throughput curve to it; [docs/gpu-benchmark.md](docs/gpu-benchmark.md) is the hour-long run on a g6.xlarge that replaces the assumptions with measurements.

## Run it

Requires Kubernetes 1.30+ (for the `preStop` sleep action), KEDA 2.x, kube-prometheus-stack, and on EKS, Karpenter v1 and the NVIDIA device plugin.

```bash
kubectl apply -f deploy/karpenter/nodepool.yaml   # once per cluster; set the role and discovery tags
kubectl create secret generic huggingface -n inference --from-literal=token=hf_...
kubectl apply -k deploy/
```

Point the gateway at the pool with [deploy/gateway/gateway.json](deploy/gateway/gateway.json): `chat-default` tries vLLM first and falls back to the hosted model, and `chat-private` is local only.

**Without a GPU** (kind or minikube, with KEDA and kube-prometheus-stack installed), apply `deploy/local/mockvllm.yaml` in place of `deploy/vllm`. The mock takes 20 s to "load", allows 8 sequences at once and exports vLLM's metrics, so the triggers, the fallback and the dashboard all behave as they would on GPUs.

```bash
make test      # Go tests with the race detector
make promql    # promtool checks and rule tests (needs promtool and PyYAML)
make manifests # kubeconform
make simulate
test/e2e/run.sh # on a kind cluster: needs kind, kubectl, helm, docker
```

## Layout

```
cmd/simulate        policy comparison over a week of traffic
cmd/mockvllm        fake vLLM for CPU-only clusters and tests
cmd/benchmark       measures a real server and prints the simulator flags that match it
internal/sim        traffic model, continuous batching, cold starts, KEDA and HPA logic
deploy/             vLLM, KEDA, Karpenter, monitoring, gateway config
dashboards/         Grafana: scaling and cost
test/promql         rule and trigger tests for promtool
docs/adr            why queue depth, why scale to zero, how cost is counted
docs/runbook.md     one section per alert
```

Related: [llm-gateway](https://github.com/sillykea/llm-gateway) (the gateway in front), [llm-gateway-platform](https://github.com/sillykea/llm-gateway-platform) (the EKS platform it runs on), [llm-operator](https://github.com/sillykea/llm-operator) (generates this setup from one `LLMDeployment` resource per model).
