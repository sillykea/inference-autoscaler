# Runbook

One section per alert in `deploy/monitoring/rules.yaml`. Each starts with
what the alert means and what to check first.

## Pool at max with a backlog

`InferencePoolAtMaxWithBacklog`: eight replicas and more than 32 requests
still waiting, for 10 minutes. Users see slow first tokens and some fall back.

1. Check traffic: `sum(rate(llm_gateway_requests_total{provider="vllm"}[5m]))`.
   A step change usually has a cause, such as a batch job on the wrong alias.
2. Check per-replica throughput on the dashboard. If tokens/s per replica has
   dropped, longer prompts or a new client with large `max_tokens` is the
   usual reason, not traffic.
3. To add capacity, raise `maxReplicaCount` and the NodePool's
   `nvidia.com/gpu` limit together. Raising only one does nothing.

## Replicas not starting

`InferenceReplicasNotStarting`: KEDA wants more replicas than are available,
for 10 minutes. A normal cold start takes about 150 s.

```bash
kubectl -n inference get pods -l app.kubernetes.io/name=vllm
kubectl -n inference describe pod <pending-pod>
kubectl get nodeclaims
```

- **Pending, no node**: Karpenter could not get a GPU instance. `kubectl
  describe nodeclaim` shows `InsufficientInstanceCapacity` when the region is
  out of g6/g5 capacity. Add another family to the NodePool or another AZ to
  the subnet selector. Requests fall back to the hosted model meanwhile.
- **Running, not ready**: the startup probe is still failing. `kubectl logs`
  shows a download in progress, a missing `HF_TOKEN` (403 from Hugging Face)
  or `CUDA out of memory` (lower `--gpu-memory-utilization` or
  `--max-model-len`).
- **ImagePullBackOff**: the node disk is full or the registry is rate-limiting.
  Each cold node pulls about 10 GB.

Slow cold starts are mostly the weight download. Caching the weights in S3
and loading them with vLLM's `--load-format runai_streamer`, or on EFS,
removes the dependency on Hugging Face at scale-up time.

## Slow first token

`InferenceTTFTHigh`: p95 time to first token over 5 s for 10 minutes.

- With a waiting queue: the pool is short of replicas. Check whether KEDA is
  scaling (`kubectl -n inference get hpa keda-hpa-vllm`) and whether it is
  already at max (see above).
- Without a waiting queue: prompts got longer, because prefill time grows
  with prompt length. Compare `rate(vllm:prompt_tokens_total[5m])` with last
  week.

## High fallback

`InferenceFallbackHigh`: more than 20% of requests meant for the pool went
to the hosted model for 30 minutes while replicas were up. Some fallback is
expected around cold starts; this much means the pool is failing requests.

1. `llm_gateway_requests_total{provider="vllm", status!="ok"}` by status:
   timeouts point at a long queue, errors at vLLM itself.
2. Check the gateway's breaker: `llm_gateway_breaker_open{provider="vllm"}`.
   A breaker that keeps opening means vLLM is returning 5xx; check its logs.
3. Check the timeout: the gateway gives up after `timeout_seconds` (30) without
   a response. Long answers can exceed it under load; streaming clients get
   the first token sooner.

## The pool never scales to zero

Not an alert, but the usual question. KEDA scales to zero when every trigger
is at or below its activation threshold for `cooldownPeriod`.

- Check the demand query in Prometheus. Steady traffic above 3 requests a
  minute keeps the pool up, which is by design. A health check or synthetic
  monitor pointed at `chat-default` is a common cause: point it at the
  gateway's `/healthz` instead.
- `kubectl -n inference describe scaledobject vllm` shows each trigger's
  value and whether it is active.
