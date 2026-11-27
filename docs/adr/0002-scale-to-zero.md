# 2. Scale to zero, woken by the gateway, with fallback while warming

Status: accepted

## Context

The pool serves a team assistant used in working hours. An always-on pool
pays for nights and weekends: in the simulated week, 504 GPU-hours for
traffic that keeps three replicas busy for a fraction of that.

Going to zero brings three problems:

1. **Nothing to scale on.** At zero replicas vLLM exports no metrics, so the
   queue-depth trigger reads nothing.
2. **Cold starts.** A new replica needs a node, a 10 GB image and 16 GB of
   weights: about 150 s, during which requests have nowhere to go.
3. **Personal data.** The gateway's `route_local` mode only lets requests
   with personal data reach local models, so they can't use the fallback.

## Decision

- `minReplicaCount: 0`, with a second KEDA trigger on **gateway demand**:
  attempts on the `vllm` provider plus requests the breaker skipped. The
  gateway is always up, so this signal exists when the pool doesn't.
- **Activation threshold of 3 requests a minute**, with a 10-minute cooldown
  below it before scaling to zero.
- While the pool is empty or warming, the gateway answers from the **hosted
  model** listed after vLLM under the same alias. Personal-data requests get
  a 503 and the client retries.

## The activation threshold

The first version woke on any demand. The simulator showed the pool then never
went to zero: a background rate of 0.01 req/s means a request every 100 s, so
the 10-minute cooldown never completed. With the threshold, that trickle goes
to the hosted model (about $1 a week) and the GPU node goes away.

## Alternatives considered

- **A warm replica in working hours** (a KEDA cron trigger, min 1 from 08:00
  to 19:00 on weekdays). Simulated as "zero at night": it changed almost
  nothing, because the pool is never empty during a working day with this
  traffic. Worth adding if your traffic starts slowly in the morning, or if
  most of it is personal data.
- **KEDA's HTTP add-on** to hold requests while the pool starts. It adds a
  proxy in the request path and makes users wait 150 s, where the gateway
  answers from the hosted model instead.
- **Min 1 replica.** Simulated: $222 a week against $138, for 0.7 percentage
  points more requests on the pool. If 409 refused personal-data requests a
  week (0.9% of them) is too many, this is the setting to choose.

## Consequences

- About 1% of requests are answered by a different model. Clients using
  `chat-default` must not depend on which model answered; the gateway sets
  `X-Gateway-Provider` and `X-Gateway-Model` so they can see it.
- The pool's scaling now depends on the gateway's metrics. If Prometheus
  can't scrape the gateway, the pool stays at whatever size it is.
  `InferenceFallbackHigh` catches a pool that should be up and isn't.
- The demand query needs care: `rate()` over a window with one scrape
  returns nothing, and so does a sum with a missing series. Both are covered
  by `test/promql`.
