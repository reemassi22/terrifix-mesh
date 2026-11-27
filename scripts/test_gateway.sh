#!/usr/bin/env bash
# End-to-end checks: client (this machine) -> gateway -> vLLM.
#   ./scripts/test_gateway.sh            # everything except the outage test
#   ./scripts/test_gateway.sh --outage   # also stops vLLM to test a dead upstream
set -uo pipefail
cd "$(dirname "$0")/.."

PORT=$(grep -E '^GATEWAY_PORT=' .env 2>/dev/null | cut -d= -f2); PORT=${PORT:-8080}
GW="http://127.0.0.1:$PORT"
ALIAS="${SERVED_MODEL_NAME:-mesh-small}"
FAILED=0
# Keys as Compose actually gave them to the containers (never printed).
KEY=$(docker compose exec -T gateway printenv GATEWAY_API_KEYS | cut -d, -f1)
UPSTREAM_KEY=$(docker compose exec -T vllm printenv VLLM_API_KEY)
[ -n "$KEY" ] && [ -n "$UPSTREAM_KEY" ] || { echo "FAIL: could not read keys (is the stack up?)"; exit 1; }
# Every request below carries a valid client key, except where `command curl`
# is used on purpose to send none.
curl() { command curl -H "Authorization: Bearer $KEY" "$@"; }
pass() { echo "PASS: $*"; }
fail() { echo "FAIL: $*"; FAILED=1; }
is_openai_error() {  # $1 = body: must be {"error": {message,type,param,code}}
  python3 -c 'import json,sys; e=json.loads(sys.argv[1])["error"]; assert {"message","type","param","code"} <= set(e)' "$1" 2>/dev/null
}
# Timestamp each non-empty line as it arrives (ms resolution, relative to start).
stamp() { python3 -u -c '
import sys, time
t0 = time.monotonic()
for line in sys.stdin:
    line = line.rstrip("\n")
    if line:
        print("%7.3f  %s" % (time.monotonic() - t0, line[:90]), flush=True)'; }
chat() {  # $1 = stream true/false, $2 = prompt, $3 = max_tokens
  printf '{"model":"%s","stream":%s,"max_tokens":%s,"messages":[{"role":"user","content":"%s"}]}' "$ALIAS" "$1" "${3:-40}" "$2"
}

echo "== 1. Boundary: only the gateway is published, and only on loopback"
docker compose ps --format '{{.Service}} -> {{.Ports}}'
[ -z "$(docker compose port vllm 8000 2>/dev/null)" ] && pass "vllm has no published port" || fail "vllm is published"
curl -s --max-time 3 -o /dev/null http://127.0.0.1:8000/ && fail "localhost:8000 answered" || pass "localhost:8000 refused"
docker compose port gateway 8080 | grep -q '^127.0.0.1:' && pass "gateway bound to 127.0.0.1 only" || fail "gateway not loopback-only"

echo "== 2. /health"
R=$(curl -s -w ' [%{http_code}]' "$GW/health"); echo "$R"
[[ "$R" == *'"status":"ok"'*'[200]' ]] && pass "healthy with upstream ok" || fail "health: $R"

echo "== 3. /v1/models is rewritten (alias only, real weights hidden)"
R=$(curl -s "$GW/v1/models"); echo "$R"
echo "$R" | grep -q "\"id\":\"$ALIAS\"" && pass "alias listed" || fail "alias missing"
echo "$R" | grep -qiE 'qwen|"root"' && fail "real model leaks" || pass "no root/Qwen in response"

echo "== 4. Non-streaming chat"
R=$(curl -s -H 'Content-Type: application/json' -d "$(chat false 'Summarise this delivery note in one line: 3 pallets of tiles delivered to Amman warehouse, 1 damaged.')" -w '\n[%{http_code} in %{time_total}s]' "$GW/v1/chat/completions")
echo "$R" | cut -c1-300
echo "$R" | grep -q '"content":"' && pass "generated text through gateway" || fail "no content"

echo "== 5. Streaming through the gateway: chunks must arrive spread out, not all at once"
OUT=$(mktemp)
curl -sN -H 'Content-Type: application/json' -d "$(chat true 'Count from one to ten in words.' 40)" "$GW/v1/chat/completions" | stamp | tee "$OUT" | sed -n '1,3p;$p'
python3 - "$OUT" <<'EOF' && pass "streamed (see spread)" || fail "looks buffered"
import sys
rows = [l.split(None, 1) for l in open(sys.argv[1])]
times = [float(t) for t, _ in rows]
chunks = sum('"chat.completion.chunk"' in l for _, l in rows)
spread = times[-1] - times[0]
print(f"   {chunks} chunks, first at {times[0]:.3f}s, last at {times[-1]:.3f}s, spread {spread:.3f}s, last line: {rows[-1][1].strip()}")
assert rows[-1][1].strip() == "data: [DONE]"
assert chunks >= 5 and spread > 0.5          # buffered = everything within a few ms
EOF
rm -f "$OUT"

echo "== 6. Errors are OpenAI-shaped"
for case in "missing model|{\"model\":\"gpt-4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}|404" \
            "invalid JSON|{oops|400" \
            "no messages|{\"model\":\"$ALIAS\"}|400"; do
  IFS='|' read -r name body want <<<"$case"
  R=$(curl -s -H 'Content-Type: application/json' -d "$body" -w '\n%{http_code}' "$GW/v1/chat/completions")
  code=$(tail -1 <<<"$R"); json=$(sed '$d' <<<"$R")
  echo "   $name -> $code $json"
  [ "$code" = "$want" ] && is_openai_error "$json" && pass "$name" || fail "$name"
done
R=$(curl -s -w '\n%{http_code}' "$GW/v1/nope"); echo "   unknown route -> $(tail -1 <<<"$R") $(sed '$d' <<<"$R")"
[ "$(tail -1 <<<"$R")" = 404 ] && is_openai_error "$(sed '$d' <<<"$R")" && pass "unknown route" || fail "unknown route"

echo "== 7. Two concurrent streams interleave (event loop not blocked)"
A=$(mktemp); B=$(mktemp)
curl -sN -H 'Content-Type: application/json' -d "$(chat true 'List three fruits.' 25)" "$GW/v1/chat/completions" | stamp > "$A" &
curl -sN -H 'Content-Type: application/json' -d "$(chat true 'List three colours.' 25)" "$GW/v1/chat/completions" | stamp > "$B" &
wait
python3 - "$A" "$B" <<'EOF' && pass "streams overlapped in time" || fail "streams ran one after another"
import sys
def span(p):
    t = [float(l.split()[0]) for l in open(p)]
    return t[0], t[-1], len(t)
(a0, a1, an), (b0, b1, bn) = span(sys.argv[1]), span(sys.argv[2])
print(f"   A: {an} lines {a0:.2f}-{a1:.2f}s   B: {bn} lines {b0:.2f}-{b1:.2f}s")
assert a0 < b1 and b0 < a1   # time ranges overlap
EOF
rm -f "$A" "$B"

echo "== 8. Client disconnect mid-stream stops generation in vLLM"
# vLLM v0.33 doesn't log disconnects, so use its metrics: running is 1 while
# connected and must be 0 right after (ignore_eos forces a ~30 s generation).
running() { docker run --rm --network "$(docker inspect -f '{{range $k,$v := .NetworkSettings.Networks}}{{$k}}{{end}}' "$(docker compose ps -q vllm)")" \
  curlimages/curl:8.11.1@sha256:c1fe1679c34d9784c1b0d1e5f62ac0a79fca01fb6377cdd33e90473c6f9f9a69 -s http://vllm:8000/metrics | awk '/^vllm:num_requests_running/ {print int($2)}'; }
curl -sN --max-time 4 -o /dev/null -H 'Content-Type: application/json' \
  -d "{\"model\":\"$ALIAS\",\"stream\":true,\"max_tokens\":300,\"ignore_eos\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Tell a story.\"}]}" \
  "$GW/v1/chat/completions" &
sleep 2; DURING=$(running); wait; sleep 1; AFTER=$(running)
echo "   vLLM requests running: while connected=$DURING, 1s after disconnect=$AFTER"
[ "$DURING" = 1 ] && [ "$AFTER" = 0 ] && pass "disconnect propagated to vLLM" || fail "generation kept running (or metric unreadable)"

echo "== 9. Auth: wrong/missing keys get an OpenAI-shaped 401, and the two keys never cross"
LEAK=$(mktemp)
auth_case() {  # $1 name, $2 Authorization header ('' = none), $3 body, $4 expected code
  R=$(command curl -s -D "$LEAK.h" ${2:+-H "$2"} -H 'Content-Type: application/json' -d "$3" \
      -w '\n%{http_code}' "$GW/v1/chat/completions")
  code=$(tail -1 <<<"$R"); json=$(sed '$d' <<<"$R"); cat "$LEAK.h" >> "$LEAK"; echo "$json" >> "$LEAK"
  echo "   $1 -> $code $json"
  [ "$code" = "$4" ] && is_openai_error "$json" && [[ "$json" == *"\"code\":\"$5\""* ]] \
    && grep -qi '^www-authenticate: Bearer' "$LEAK.h" && pass "$1" || fail "$1"
}
OK_BODY=$(chat false hi 5)
auth_case "no key"                 ""                                    "$OK_BODY" 401 missing_api_key
auth_case "wrong key"              "Authorization: Bearer mesh-wrong"    "$OK_BODY" 401 invalid_api_key
auth_case "Basic scheme"           "Authorization: Basic $KEY"           "$OK_BODY" 401 missing_api_key
auth_case "vLLM's key at gateway"  "Authorization: Bearer $UPSTREAM_KEY" "$OK_BODY" 401 invalid_api_key
auth_case "no key + stream"        ""                                    "$(chat true hi 5)" 401 missing_api_key
auth_case "bad key + bad model"    "Authorization: Bearer mesh-wrong" \
  '{"model":"gpt-4","messages":[{"role":"user","content":"hi"}]}' 401 invalid_api_key
R=$(command curl -s -o /dev/null -w '%{http_code}' "$GW/v1/models"); echo "   /v1/models no key -> $R"
[ "$R" = 401 ] && pass "/v1/models needs a key" || fail "/v1/models open ($R)"
R=$(command curl -s -o /dev/null -w '%{http_code}' "$GW/health"); echo "   /health no key -> $R"
[ "$R" = 200 ] && pass "/health open for probes" || fail "/health ($R)"
# Successful responses too, headers included, streaming and not.
curl -s -i "$GW/v1/models" >> "$LEAK"
curl -s -i -H 'Content-Type: application/json' -d "$(chat false hi 5)" "$GW/v1/chat/completions" >> "$LEAK"
curl -sN -i -H 'Content-Type: application/json' -d "$(chat true hi 5)" "$GW/v1/chat/completions" >> "$LEAK"
grep -qF "$UPSTREAM_KEY" "$LEAK" && fail "vLLM's key appeared in a response" || pass "vLLM's key in no response ($(wc -l <"$LEAK" | tr -d ' ') lines checked)"
grep -qF "$KEY" "$LEAK" && fail "client key echoed back" || pass "client key never echoed"
rm -f "$LEAK" "$LEAK.h"
echo "   gateway with no keys configured must refuse to start:"
OUT=$(docker compose run --rm --no-deps -e GATEWAY_API_KEYS= gateway 2>&1); RC=$?
echo "$OUT" | grep -m1 'ValueError' | sed 's/^/   /'
[ "$RC" != 0 ] && echo "$OUT" | grep -q 'GATEWAY_API_KEYS is empty' && pass "fails closed (exit $RC)" || fail "started without keys"
OUT=$(docker compose run --rm --no-deps -e GATEWAY_API_KEYS="$UPSTREAM_KEY" gateway 2>&1); RC=$?
[ "$RC" != 0 ] && echo "$OUT" | grep -q 'must differ' && pass "refuses client key == upstream key (exit $RC)" || fail "accepted shared key"

if [ "${1:-}" = "--outage" ]; then
  echo "== 10. Dead upstream (stopping vLLM)"
  docker compose stop vllm >/dev/null 2>&1
  R=$(curl -s -w ' [%{http_code}]' "$GW/health"); echo "   /health -> $R"
  [[ "$R" == *'[503]' ]] && pass "health reports 503" || fail "health: $R"
  for s in false true; do
    R=$(curl -s -H 'Content-Type: application/json' -d "$(chat $s hi)" -w '\n%{http_code}' "$GW/v1/chat/completions")
    echo "   chat stream=$s -> $(tail -1 <<<"$R") $(sed '$d' <<<"$R")"
    [ "$(tail -1 <<<"$R")" = 503 ] && is_openai_error "$(sed '$d' <<<"$R")" && pass "stream=$s 503 OpenAI-shaped" || fail "stream=$s"
  done
  R=$(curl -s -w '\n%{http_code}' "$GW/v1/models"); echo "   /v1/models -> $(tail -1 <<<"$R") $(sed '$d' <<<"$R")"
  echo "   restarting vLLM (waits for healthy)..."
  docker compose up -d --wait vllm >/dev/null 2>&1
  R=$(curl -s -w ' [%{http_code}]' "$GW/health"); echo "   /health after recovery -> $R"
  [[ "$R" == *'[200]' ]] && pass "gateway recovered without restart" || fail "no recovery: $R"
fi

echo
[ "$FAILED" = 0 ] && echo "ALL CHECKS PASSED" || echo "SOME CHECKS FAILED"
exit "$FAILED"
