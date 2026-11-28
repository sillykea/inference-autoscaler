#!/usr/bin/env bash
# End-to-end test on a kind cluster: the real KEDA, Prometheus Operator and
# llm-gateway, with cmd/mockvllm standing in for vLLM. It checks the claims
# the README makes:
#
#   1. with no traffic the pool is at zero replicas
#   2. while it is at zero, requests are answered by the hosted fallback
#   3. gateway demand wakes the pool, through the exact ScaledObject in deploy/
#   4. once a replica is ready, the gateway sends traffic to the pool
#   5. the cost recording rules produce a cost per token
#   6. when traffic stops, the pool goes back to zero
#
# Needs: kind cluster in the current context, kubectl, helm, docker.
set -euo pipefail
cd "$(dirname "$0")/../.."

log() { printf '\n=== %s  %s\n' "$(date +%T)" "$*"; }

# until <seconds> <description> <command...>: retry until it succeeds.
until_ok() {
  local timeout=$1 what=$2; shift 2
  local deadline=$((SECONDS + timeout))
  until "$@" >/dev/null 2>&1; do
    if (( SECONDS > deadline )); then
      echo "FAILED after ${timeout}s: $what" >&2
      return 1
    fi
    sleep 3
  done
  echo "ok: $what ($((SECONDS))s)"
}

# Kubernetes leaves these fields out when they are 0.
replicas() { local r; r=$(kubectl -n inference get deploy vllm -o jsonpath='{.status.replicas}'); echo "${r:-0}"; }
ready() { local r; r=$(kubectl -n inference get deploy vllm -o jsonpath='{.status.readyReplicas}'); echo "${r:-0}"; }
at_zero() { [[ "$(replicas)" == 0 ]]; }
has_ready() { [[ "$(ready)" -ge 1 ]]; }
served_by() { kubectl -n inference logs load --tail=10 | grep -qi "x-gateway-provider: $1"; }
prom() { # prom <query>: prints the first value, fails if there is none
  kubectl -n monitoring exec prometheus-monitoring-kube-prometheus-prometheus-0 -c prometheus -- \
    wget -qO- "http://localhost:9090/api/v1/query?query=$(python3 -c 'import sys,urllib.parse;print(urllib.parse.quote(sys.argv[1]))' "$1")" |
    python3 -c 'import json,sys; r=json.load(sys.stdin)["data"]["result"]; assert r, "no result"; print(r[0]["value"][1])'
}
cost_recorded() { prom 'inference:pool_cost_usd_per_1k_tokens' > /tmp/cost-per-1k; }

dump() {
  log "diagnostics"
  kubectl get pods -A -o wide || true
  kubectl -n inference describe scaledobject vllm || true
  kubectl -n inference get hpa -o wide || true
  kubectl -n inference logs deploy/gateway --tail=40 || true
  kubectl -n inference logs load --tail=20 || true
  kubectl -n keda logs deploy/keda-operator --tail=60 || true
}
trap dump ERR

log "installing kube-prometheus-stack and KEDA"
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts >/dev/null
helm repo add kedacore https://kedacore.github.io/charts >/dev/null
helm upgrade --install monitoring prometheus-community/kube-prometheus-stack -n monitoring --create-namespace \
  --version 66.2.1 --wait --timeout 6m \
  --set grafana.enabled=false --set alertmanager.enabled=false --set nodeExporter.enabled=false \
  --set prometheus.prometheusSpec.serviceMonitorSelectorNilUsesHelmValues=false \
  --set prometheus.prometheusSpec.ruleSelectorNilUsesHelmValues=false \
  --set prometheus.prometheusSpec.evaluationInterval=10s
helm upgrade --install keda kedacore/keda -n keda --create-namespace --version 2.16.1 --wait --timeout 4m

log "building the mock vLLM image"
docker build -q -t mockvllm:e2e .
kind load docker-image mockvllm:e2e --name "${KIND_CLUSTER:-kind}"

log "deploying the pool, its ScaledObject and monitoring from deploy/"
kubectl apply -f deploy/namespace.yaml
kubectl apply -f deploy/local/mockvllm.yaml
kubectl -n inference patch deploy vllm --type=json -p '[
  {"op":"replace","path":"/spec/template/spec/containers/0/image","value":"mockvllm:e2e"},
  {"op":"add","path":"/spec/template/spec/containers/0/imagePullPolicy","value":"Never"}]'
kubectl apply -f deploy/vllm/pdb.yaml -f deploy/monitoring/servicemonitor.yaml -f deploy/monitoring/rules.yaml
kubectl apply -f deploy/keda/scaledobject.yaml
# The same triggers and thresholds, with the timings shortened for CI: a
# 10-minute cooldown would make this test take half an hour.
kubectl -n inference patch scaledobject vllm --type=merge -p '{"spec":{"cooldownPeriod":30,"pollingInterval":5}}'
kubectl apply -f test/e2e/cluster.yaml
kubectl -n inference rollout status deploy/gateway --timeout=3m
kubectl -n inference rollout status deploy/hosted --timeout=3m

log "1. no traffic: the pool goes to zero"
until_ok 180 "vllm at 0 replicas" at_zero

log "2. traffic while the pool is asleep is answered by the hosted model"
kubectl -n inference run load --image=curlimages/curl:8.11.1 --restart=Never --command -- sh -c '
  i=0
  while true; do
    i=$((i+1))
    curl -s -o /dev/null -D - -m 15 http://gateway:8080/v1/chat/completions \
      -H "Authorization: Bearer e2e-key" -H "Content-Type: application/json" \
      -d "{\"model\":\"chat-default\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"request $i\"}]}" |
      grep -i "^x-gateway-provider" || echo "x-gateway-provider: none"
    sleep 0.5
  done'
until_ok 60 "requests answered by the hosted fallback" served_by hosted

log "3. gateway demand wakes the pool"
until_ok 240 "KEDA scaled vllm up from zero" bash -c '[[ "$(kubectl -n inference get deploy vllm -o jsonpath="{.spec.replicas}")" -ge 1 ]]'
until_ok 120 "a vllm replica is ready" has_ready

log "4. the gateway sends traffic to the pool"
until_ok 90 "requests answered by the pool" served_by vllm

log "5. the cost rules produce a cost per token"
until_ok 180 "inference:pool_cost_usd_per_1k_tokens recorded" cost_recorded
echo "pool cost per 1k tokens: \$$(cat /tmp/cost-per-1k)"

log "6. traffic stops: the pool goes back to zero"
kubectl -n inference delete pod load --wait=false
until_ok 420 "vllm back at 0 replicas" at_zero

log "passed"
