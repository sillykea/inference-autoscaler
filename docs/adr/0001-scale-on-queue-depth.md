# 1. Scale on queue depth, not GPU utilisation

Status: accepted

## Context

The autoscaler needs one number that says whether the pool has enough
replicas. Two are available without extra instrumentation:

- **GPU utilisation** from the DCGM exporter (`DCGM_FI_DEV_GPU_UTIL`): the
  share of time a kernel was running on the GPU.
- **Queue depth** from vLLM: `vllm:num_requests_running` plus
  `vllm:num_requests_waiting`.

GPU utilisation is the default in most autoscaling examples, because that is
how CPU workloads are scaled.

## Decision

Scale on queue depth, with a target of 24 requests per replica.

## Why not GPU utilisation

Utilisation measures whether the GPU is busy, not whether users are waiting.
With continuous batching, a handful of sequences is enough to keep a kernel
running nearly all the time, so the metric reads close to 100% at 4 sequences
and at 60. It can't tell "lightly used" from "saturated", and an HPA target of
70% sees every replica as over target and keeps adding more.

The simulator models exactly that (utilisation saturates at 4 running
sequences) and the result is in the README: the utilisation policy used 503
GPU-hours in the week, the same as an always-on pool of three, and the
queue-depth policy with the same floor used 221. `TestGPUUtilOverProvisionsComparedToQueueDepth`
keeps that true.

Queue depth is what users experience. Running requests share the replica's
throughput, so more of them means slower tokens. Waiting requests have not
started at all.

## Why 24

`--max-num-seqs` is 64. Scaling at 24, about 40% of it, leaves the existing
replicas room for a burst while a new one spends 150 s starting. A higher
target saves GPU-hours and costs latency during bursts; a lower one does the
opposite. Rerun `cmd/simulate` with your traffic before changing it.

## Consequences

- The scaling metric only exists while the pool is up. Waking from zero needs
  a separate signal: see ADR 2.
- The queue-depth metric names belong to vLLM and have changed between
  releases. The image is pinned, and `test/promql` fails if the trigger query
  stops matching what the rules expect.
- Utilisation is still worth watching from the DCGM exporter, as a health
  signal rather than a scaling one: a pool with a long queue and low
  utilisation has a problem that more replicas won't fix.
