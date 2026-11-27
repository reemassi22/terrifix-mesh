#!/usr/bin/env bash
# Checks for the vLLM model server.
# Requests run from a throwaway curl container on the compose network: the
# same path the gateway uses (http://vllm:8000), with vLLM still unpublished.
set -uo pipefail

SERVICE=vllm
ALIAS="${SERVED_MODEL_NAME:-mesh-small}"
CURL_IMAGE=curlimages/curl:8.11.1@sha256:c1fe1679c34d9784c1b0d1e5f62ac0a79fca01fb6377cdd33e90473c6f9f9a69

CID=$(docker compose ps -q "$SERVICE")
[ -n "$CID" ] || { echo "FAIL: $SERVICE container is not running (docker compose up -d)"; exit 1; }
NET=$(docker inspect -f '{{range $k, $v := .NetworkSettings.Networks}}{{$k}}{{end}}' "$CID")

# vLLM's own key, read from the running container (never printed).
UPSTREAM_KEY=$(docker exec "$CID" printenv VLLM_API_KEY)
docker pull -q "$CURL_IMAGE" >/dev/null
rawcurl() { docker run --rm --network "$NET" "$CURL_IMAGE" -sS "$@"; }
incurl() { rawcurl -H "Authorization: Bearer $UPSTREAM_KEY" "$@"; }
pass() { echo "PASS: $*"; }
fail() { echo "FAIL: $*"; FAILED=1; }
FAILED=0

echo "== 1. Pinned image"
docker inspect -f 'image={{.Config.Image}}' "$CID"
docker image inspect -f 'digest={{index .RepoDigests 0}}' "$(docker inspect -f '{{.Config.Image}}' "$CID")"

echo "== 2. Healthcheck status"
H=$(docker inspect -f '{{.State.Health.Status}}' "$CID")
[ "$H" = healthy ] && pass "container is healthy" || fail "health=$H"

echo "== 3. /v1/models lists the alias '$ALIAS' (over the private network)"
MODELS=$(incurl "http://$SERVICE:8000/v1/models")
echo "$MODELS"
echo "$MODELS" | grep -q "\"id\":\"$ALIAS\"" && pass "alias served" || fail "alias not in /v1/models"

echo "== 4. Non-streaming chat completion"
BODY='{"model":"'"$ALIAS"'","stream":false,"max_tokens":40,"messages":[{"role":"user","content":"Summarise this delivery note in one line: 3 pallets of tiles delivered to Amman warehouse, 1 damaged."}]}'
RESP=$(incurl -H 'Content-Type: application/json' -d "$BODY" -w '\n[time_total=%{time_total}s]' "http://$SERVICE:8000/v1/chat/completions")
echo "$RESP"
echo "$RESP" | grep -q '"content":"' && pass "got generated text" || fail "no content in response"

echo "== 5. Streaming chat completion (SSE), with host-side arrival timestamps"
# Timestamps are added on the host (BusyBox `date` has no sub-second precision).
# Chunks arriving at different times = real streaming, not one buffered blob.
SBODY=$(echo "$BODY" | sed 's/"stream":false/"stream":true/')
STREAM=$(mktemp)
incurl -N -H 'Content-Type: application/json' -d "$SBODY" "http://$SERVICE:8000/v1/chat/completions" \
  | python3 -u -c '
import sys, time
for line in sys.stdin:
    line = line.rstrip("\n")
    if line:
        print("%.3f  %s" % (time.time() % 1000, line[:100]), flush=True)' | tee "$STREAM"
CHUNKS=$(grep -c '"chat.completion.chunk"' "$STREAM")
tail -1 "$STREAM" | grep -q 'data: \[DONE\]$' && pass "stream ended with data: [DONE] after $CHUNKS chunks" \
  || fail "stream did not end with data: [DONE]"
rm -f "$STREAM"

echo "== 6. Wrong model name returns an OpenAI-shaped error"
incurl -H 'Content-Type: application/json' -w '\n[http=%{http_code}]' \
  -d '{"model":"does-not-exist","messages":[{"role":"user","content":"hi"}]}' "http://$SERVICE:8000/v1/chat/completions"
echo

echo "== 7. vLLM is NOT reachable from the host"
if curl -s --max-time 3 -o /dev/null http://localhost:8000/v1/models; then
  fail "localhost:8000 answered — vLLM port is published"
else
  pass "localhost:8000 refused/timed out — port not published"
fi
docker port "$CID" | grep -q . && fail "docker port shows mappings: $(docker port "$CID")" || pass "no published ports"

echo "== 8. Even inside the network, vLLM needs ITS key (not a client key)"
CLIENT_KEY=$(docker compose exec -T gateway printenv GATEWAY_API_KEYS 2>/dev/null | cut -d, -f1)
for label in "no key|" "client key|Authorization: Bearer ${CLIENT_KEY:-none}"; do
  IFS='|' read -r name hdr <<<"$label"
  code=$(rawcurl -o /dev/null -w '%{http_code}' ${hdr:+-H "$hdr"} "http://$SERVICE:8000/v1/models")
  echo "   $name -> $code"
  [ "$code" = 401 ] && pass "vLLM rejects $name" || fail "vLLM accepted $name ($code)"
done

echo
[ "$FAILED" = 0 ] && echo "ALL CHECKS PASSED" || echo "SOME CHECKS FAILED"
exit "$FAILED"
