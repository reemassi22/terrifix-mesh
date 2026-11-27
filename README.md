# Terrifix Mesh

Terrifix Mesh is a small local LLM serving stack built with **vLLM**, **FastAPI**, and **Docker Compose**. It provides an OpenAI-compatible API, API key authentication, streaming responses, and a simple chat UI.

## Architecture

```text
Client (UI / curl / OpenAI SDK)
        | Bearer client key            <- 401 + OpenAI-shaped error if missing/wrong
        v
FastAPI gateway :8080 (published, 127.0.0.1 only)
        | Bearer upstream key
        v
vLLM :8000 (private Docker network, NOT published)
        |
        v
Qwen2.5-0.5B-Instruct (weights cached on a Docker volume)
```

The **gateway** validates client keys and requests, then forwards them to **vLLM**, which runs the model. The gateway streams the output back to the client as it is generated. vLLM is not exposed on the host and requires its own key; only the gateway is reachable, on `127.0.0.1:8080`.

## Setup

**Requirements:**

- Docker with Compose v2 and about **7 GiB of memory allocated to Docker** (vLLM used about 5.8 GiB).
- About **7 GB of disk** (vLLM image ~5.4 GB, weights ~1 GB).
- Internet access on the first run only (Docker Hub and Hugging Face).
- An arm64 CPU, or x86-64 with AVX2. **Tested only on Apple Silicon** (M3 Pro, Docker Desktop, CPU inference). The x86 requirement was read from vLLM's CPU code, not tested.

From the project directory:

```bash
# Optional: customize the default settings and keys (every value has a default)
cp .env.example .env

# Build and start; returns once a chat request would succeed end to end
docker compose up -d --build --wait

# View logs if needed
docker compose logs -f
```

Open **http://127.0.0.1:8080** to use the chat UI.

- **First start:** 114.6 s measured from a clean clone, including the weight download (images were already pulled).
- **Later starts:** 49–67 s, using the cached weights.
- **Port 8080 taken?** Run `GATEWAY_PORT=8099 docker compose up -d --build --wait`.

Stop the stack with `docker compose down`. The model cache stays in the `hf-cache` volume, so it is not downloaded again. Avoid `down -v` unless you want to remove that cache. After the first run you can set `HF_HUB_OFFLINE=1` to confirm the stack starts with no network.

## Getting a key

With the default configuration, the demo client key is **`mesh-demo-7f3a9c`**. It works on a clean clone with no setup.

To use your own keys:

```bash
python3 -c "import secrets; print('mesh-' + secrets.token_hex(16))"   # generate a key
cp .env.example .env    # set GATEWAY_API_KEYS=key1,key2 and a different UPSTREAM_API_KEY
docker compose up -d --wait
```

- `GATEWAY_API_KEYS`: comma-separated keys accepted from clients. To rotate, add the new key, move clients over, then remove the old one.
- `UPSTREAM_API_KEY`: the separate key the gateway uses to call vLLM. Clients never see or need it.
- Key changes take effect after a restart. Changing the upstream key also restarts vLLM, which reloads the model.

The default keys are for **local demos only**. Set two different, strong keys before using the stack beyond a demo.

Other settings in `.env.example`: `MODEL_ID` / `SERVED_MODEL_NAME` (weights to load / name exposed by the API, `mesh-small` by default), `GATEWAY_PORT`, `MAX_MODEL_LEN`, `DTYPE`, `KV_CACHE_BYTES`, `HF_HUB_OFFLINE`, and `UPSTREAM_READ_TIMEOUT`.

## Try the API

Send a streaming chat request through the gateway:

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Authorization: Bearer mesh-demo-7f3a9c' \
  -H 'Content-Type: application/json' \
  -d '{"model":"mesh-small","stream":true,"messages":[{"role":"user","content":"Hi! Introduce yourself in one sentence."}]}'
```

Or with the stock OpenAI SDK, changing only the URL and key:

```python
from openai import OpenAI          # pip install openai
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="mesh-demo-7f3a9c")
for chunk in client.chat.completions.create(model="mesh-small", stream=True,
        messages=[{"role": "user", "content": "Hello"}]):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

| Endpoint | Key | Notes |
|---|---|---|
| `POST /v1/chat/completions` | yes | Streaming and non-streaming. |
| `GET /v1/models` | yes | Lists the configured alias only, never the real weights. |
| `GET /health` | no | 200 only if vLLM is up **and** accepts the gateway's key; otherwise 503. |
| `GET /` | no | The chat UI (static files; its API calls send your key). |

## Main design choices

**Model server (Task 1).** `vllm/vllm-openai-cpu:v0.33.0`, pinned by tag **and** digest, serving `Qwen/Qwen2.5-0.5B-Instruct` under the alias `mesh-small`. Weights are cached on the `hf-cache` volume. CPU settings:

- `--dtype float32`: the bf16 default never finished warm-up on the Apple Silicon CPU inside Docker (observed).
- `--kv-cache-memory-bytes 536870912` (512 MiB): about 21.8k tokens, roughly 5 full 4096-token conversations at once.
- `--max-model-len 4096` bounds memory per request.
- `shm_size: 1gb`: vLLM v0.33 refuses to start with Docker's 64 MiB default.

The healthcheck means "ready", not "listening": `/health` must return 200 **and** `/v1/models` (called with the upstream key) must list the alias. Both are needed, because in testing `/v1/models` kept returning 200 for a few seconds after the engine was killed.

**Gateway: proxy or rewrite (Task 2).** A hybrid: chat content is proxied, to keep OpenAI compatibility and streaming; headers, the model list and errors are rewritten where the gateway needs control.

| Part | Choice | Cost / trade-off |
|---|---|---|
| Chat request body | **Proxy** the original bytes, after checking the key, model alias and `messages` | Detailed parameter validation is left to vLLM. |
| Headers to vLLM | **Rewrite**: built from scratch with the upstream key; the caller's `Authorization` and cookies are never forwarded | Client headers do not reach vLLM. |
| Responses (JSON and SSE) | **Proxy**: SSE bytes relayed as they arrive (`aiter_raw` → `StreamingResponse`, no buffering or compression), `[DONE]` included; vLLM's response headers are not relayed | vLLM-specific fields reach clients; an interrupted stream cannot be resumed. |
| `GET /v1/models` | **Rewrite**: configured aliases only, never the real weights path | The gateway maintains this small format. |
| Errors | **Mixed**: gateway errors are OpenAI-shaped; upstream 5xx and upstream key failures are rewritten; other 4xx are forwarded | vLLM's 4xx bodies are close to OpenAI's but not identical (see [Failure behaviour](#failure-behaviour)). |

`GET /health` is generated by the gateway (two upstream calls), not proxied. When a client disconnects or presses Stop, the gateway closes its vLLM connection, so vLLM stops generating.

**Authentication (Task 3).** Static Bearer keys from `GATEWAY_API_KEYS`, enforced on the whole `/v1` router (a new endpoint cannot skip auth), compared as hashes in constant time, never logged. The gateway calls vLLM with a separate `UPSTREAM_API_KEY`: the client key is never forwarded, and if vLLM rejects the gateway's key the client gets `502 upstream_auth_failed`. The gateway refuses to start with no client keys, no upstream key, or an upstream key equal to a client key.

- **Protects against:** requests without a valid key; bypassing the gateway (vLLM has no published port **and** rejects any key but the upstream one); reusing a client key upstream.
- **Does not protect against:** a leaked key (valid until removed and restarted; no expiry or revocation); abuse by a valid key holder (no quotas or rate limits); sniffing (plain HTTP, hence the `127.0.0.1` bind); keys at rest (plain text in `.env`, visible via `docker inspect`). vLLM's `/health` and `/metrics` are open, but only inside the private network.
- **First to replace:** static environment keys, with a key store holding hashed, per-tenant keys with scopes and expiry, revocable without a restart. Then TLS before leaving localhost.

**Chat UI (Task 4).** Plain HTML/JS served by the gateway, so it uses the same origin and the same single port. The key is checked against `/v1/models` and kept in `sessionStorage`; a 401 at any point returns to the key field. Responses are read with `fetch` + `getReader()` and painted chunk by chunk. Stop aborts the request, which stops vLLM. Errors appear in the chat. A strict Content-Security-Policy limits the page to its own origin.

**Compose (Task 5).**

- **Start order:** the gateway starts only once vLLM's healthcheck passes (`depends_on: service_healthy`), and has its own upstream-aware healthcheck, so `docker compose up --wait` returns only when a chat request would work.
- **Network:** the default private Compose network; the gateway reaches `http://vllm:8000`. Only the gateway is published, on `127.0.0.1:8080`.
- **Configurable:** the variables in `.env.example`.
- **Hard-coded on purpose:** image versions and digests, internal ports, the localhost bind (exposing plain HTTP should be a code change, not an `.env` typo), the upstream address, shared-memory size and healthcheck timings. The header of `compose.yaml` explains each.

This is deliberately a small, reproducible **local** setup, not a production deployment.

## Failure behaviour

All observed on the real stack, not just in unit tests.

| Situation | What the client gets |
|---|---|
| No key / wrong key | `401` with an OpenAI-shaped body (`missing_api_key` / `invalid_api_key`) and `WWW-Authenticate: Bearer`. Checked before anything else, so it reveals nothing (not even which models exist). |
| Unknown model | `404 model_not_found`, without contacting vLLM. |
| Invalid JSON / no messages | `400`, OpenAI-shaped. |
| vLLM down | `503 upstream_unavailable` (streaming or not), and `/health` returns 503. Recovers without restarting the gateway. |
| vLLM killed mid-stream | The stream ends with a final `data: {"error": {... "upstream_stream_interrupted"}}` event; the OpenAI SDK raises `APIError`. |
| Wrong upstream key (misconfiguration) | `502 upstream_auth_failed`; `/health` reports `503 misconfigured`. |
| Prompt over the 4096-token context | `400` with vLLM's body passed through (*"maximum context length is 4096 tokens…"*). It has OpenAI's four fields, but `type` is `BadRequestError` and `code` is the number `400`, not OpenAI's exact values. |
| Unexpected gateway error | `500` OpenAI-shaped `internal_error`; the stack trace goes to the logs only. |

## Where it falls over first

| Area | Measured | Expected, **not measured** (my guess) |
|---|---|---|
| **Concurrency** | Two simultaneous streams overlapped correctly. | Generation is CPU-bound, so per-user speed should drop as users are added. The KV cache fits ~5 full-length conversations; beyond that vLLM should queue. The gateway has no rate or concurrency limits. |
| **Long contexts** | A 3,376-token prompt worked; over 4,096 gives a clean 400. | Time to first token should grow with prompt length on CPU (not timed). **The UI does not trim history**, so a long conversation will eventually hit the 400. |
| **Restart mid-stream** | **Gateway restart:** uvicorn waited for open streams until Docker's 10 s stop timeout, then the client's stream was **cut with no `[DONE]` and no error event** (curl exit 18). vLLM stopped generating; the gateway was healthy again 11.2 s later. **vLLM killed:** the client gets the error event above. | What the UI shows when the gateway restarts mid-answer (probably "Lost the connection to the gateway", going by the code) and what the OpenAI SDK raises in that case were not tested. |

## Deliberately not built

- Multi-tenant features: per-tenant keys, rate limits, usage metering.
- One model only.
- TLS: the port is bound to localhost instead.
- Extra UI features: saved chats, user accounts.

## With another week

1. **Keys in a store:** hashed, per tenant, with scopes, expiry, and revocation without restart; per-key usage counters (tokens, requests).
2. **TLS**, so the port can leave loopback.
3. **Per-key rate and concurrency limits**, and a request-size cap.
4. **Clean shutdown for streams:** a graceful-shutdown timeout plus a final error event, so a restart does not silently cut streams.
5. **History trimming** in the UI, and rewriting vLLM's 4xx bodies to OpenAI's exact `type`/`code` values.
6. **A real load test** (concurrency, time to first token vs prompt length) and a run on amd64/Linux.

## Testing

```bash
# Gateway unit tests (fake vLLM; no stack needed)
docker run --rm -v "$PWD/gateway":/srv -w /srv python:3.12.16-slim-bookworm \
  sh -c 'pip install -q -r requirements.txt -r requirements-dev.txt && python -m pytest -q'
node --test gateway/ui/sse.test.mjs                     # UI stream parser

# Against the running stack
./scripts/test_model_server.sh                          # vLLM: pinned, healthy, private, needs its key
./scripts/test_gateway.sh [--outage]                    # gateway: auth, streaming timing, errors, disconnect
python3 -m venv .venv && .venv/bin/pip install openai && .venv/bin/python scripts/openai_client_check.py   # stock OpenAI SDK
cd scripts/ui-test && npm ci && node ui_streaming.mjs   # real Chrome: streaming, wrong key, Stop
```

## AI assistance and how I checked it

I used **Claude Code** to write the code, tests, scripts, and initial documentation. I worked task by task. **Before any code was written for a task, I reviewed the proposed architecture, changed it where I disagreed, and made the decisions** (for example: demo default keys, a custom UI instead of Open WebUI, keeping chat history in memory only, ...).

**The chat UI (Task 4):** I don't know JavaScript, so I can't vouch for that code line by line. I understand and chose its main design decisions: it goes through the gateway with the user's key, the key is kept in `sessionStorage`, it streams by reading the response chunk by chunk, Stop aborts the request, and history is kept in memory only. Its behaviour is checked by the automated browser test below.

**How the output was checked:**

- **My own checks:** after each step, I ran the stack and checked the results myself in the terminal (curl requests, container status, logs) before moving on.
- **Automated tests:** gateway unit tests against a fake vLLM, UI parser tests, end-to-end scripts against the real containers, the stock OpenAI SDK, and a headless-Chrome test that checks streaming frame by frame.
- **Clean-clone run:** fresh clone, fresh volume, no-cache build, with every suite run against it.

**Mistakes the checking caught:** `/health` reporting healthy with a wrong upstream key.

**Not verified:** amd64, Linux or Windows hosts; a cold pull of the 5.4 GB image; Safari and Firefox; load beyond two concurrent streams.
