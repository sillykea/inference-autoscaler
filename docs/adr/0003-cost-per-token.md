# 3. How cost per token is counted

Status: accepted

## Context

"What does a thousand tokens cost on our GPUs?" is the question that decides
whether self-hosting is worth it. The answer depends on what is counted.

## Decision

```
pool cost per 1k tokens = replicas × hourly price / 3600
                          / (prompt tokens/s + generated tokens/s) × 1000
```

- **Replicas, not ready replicas.** A node is billed from launch, through the
  image pull and the weight load, and while a replica drains. The rule uses
  `kube_deployment_status_replicas`, which counts all of them, so cold starts
  show up as cost.
- **Prompt and generated tokens together.** Hosted providers price them
  separately, but on a GPU both use the same hardware. Comparing against a
  hosted price means blending its input and output prices at your ratio of
  prompt to output tokens.
- **No sample while idle.** With no tokens the cost per token is undefined.
  The rule returns nothing rather than infinity or zero, so averages over a
  day are not distorted. Idle cost still shows in `inference:gpu_cost_usd_per_hour`.
- **The hourly price is a recording rule** (`inference:gpu_hourly_price_usd`)
  holding a constant. Set it from your bill: on-demand, savings plan or spot.
- **Hosted fallback is separate** (`inference:hosted_cost_usd_per_hour`, from
  the gateway's `llm_gateway_cost_usd_total`), because the choice of
  autoscaling policy moves money between the two.

## Consequences

- Cost per token is per pool, not per team. Per-team spend is the gateway's
  job: it already attributes tokens and cost to API keys.
- It excludes the control plane, Prometheus and the gateway, which cost the
  same whatever the pool does.
- `test/promql/rules_test.yml` checks the arithmetic against a worked example.
