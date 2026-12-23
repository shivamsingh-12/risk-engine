#!/bin/sh
# Phase 27: start qre_serve on a free port, check a few answers, send SIGTERM, expect a clean exit.
# Usage: tools/service_smoke.sh path/to/qre_serve
set -eu
bin=$1
log=$(mktemp)
"$bin" --port 0 --threads 2 2> "$log" &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; rm -f "$log"' EXIT
port=""
for _ in $(seq 1 100); do
  port=$(sed -n 's/.*listening on http:\/\/127.0.0.1:\([0-9]*\).*/\1/p' "$log")
  [ -n "$port" ] && break
  sleep 0.05
done
[ -n "$port" ] || { echo "qre_serve did not start"; cat "$log"; exit 1; }
url="http://127.0.0.1:$port"
curl -fsS "$url/healthz" | grep -q '"ok"'
curl -fsS -H 'Content-Type: application/json' \
  -d '{"returns":[[0.01],[-0.02],[0.005],[0.01],[-0.03],[0.02]],"weights":[1],"methods":["historical","parametric"]}' \
  "$url/v1/var" | grep -q '"method":"parametric"'
code=$(curl -s -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' -d '{"weights":[1]}' "$url/v1/var")
[ "$code" = 422 ] || { echo "expected 422, got $code"; exit 1; }
curl -fsS "$url/metrics" | grep -q '^qre_http_requests_total{route="var",code="200"} 1$'
kill -TERM "$pid"
wait "$pid"
grep -q "qre_serve: stopped" "$log"
echo "qre_serve: smoke test passed"
