"""Unit tests: the gateway against a fake vLLM (httpx.MockTransport).

These cover behaviour that is hard to trigger on demand against the real
server (a stream dying halfway, a 500 with internal details). Real streaming
*timing* cannot be tested here — Starlette's TestClient collects the whole
body — so that is covered end-to-end in scripts/test_gateway.sh.
"""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import UI_DIR, create_app

UI_FILES = [p for p in UI_DIR.iterdir() if p.suffix in {".html", ".js", ".css"}]

CLIENT_KEY, OTHER_CLIENT_KEY, UPSTREAM_KEY = "mesh-client-aaa", "mesh-client-bbb", "upstream-zzz"
SETTINGS = Settings(upstream_url="http://vllm:8000", served_models=frozenset({"mesh-small"}),
                    connect_timeout=1, read_timeout=5,
                    api_keys=frozenset({CLIENT_KEY, OTHER_CLIENT_KEY}), upstream_api_key=UPSTREAM_KEY)
CHAT = {"model": "mesh-small", "messages": [{"role": "user", "content": "hi"}]}
SSE_CHUNKS = [
    b'data: {"object":"chat.completion.chunk","model":"mesh-small","choices":[{"index":0,"delta":{"content":"The"}}]}\n\n',
    b'data: {"object":"chat.completion.chunk","model":"mesh-small","choices":[{"index":0,"delta":{"content":" pallet"}}]}\n\n',
    b"data: [DONE]\n\n",
]


class FakeVLLM:
    """Records requests it receives and answers with whatever the test sets."""

    def __init__(self, handler):
        self.handler = handler
        self.requests: list[httpx.Request] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return await self.handler(request)


def make_client(handler, key: str | None = CLIENT_KEY) -> tuple[TestClient, FakeVLLM]:
    """Test client that sends a valid client key by default (key=None: no header)."""
    fake = FakeVLLM(handler)
    app = create_app(SETTINGS, transport=httpx.MockTransport(fake))
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    return TestClient(app, raise_server_exceptions=False, headers=headers), fake


def assert_openai_error(resp: httpx.Response, status: int, code: str | None = None):
    assert resp.status_code == status
    err = resp.json()["error"]
    assert set(err) == {"message", "type", "param", "code"}
    if code:
        assert err["code"] == code
    assert "Traceback" not in resp.text and "vllm:8000" not in resp.text
    # Neither credential ever appears in a response, error or not.
    for secret in (CLIENT_KEY, OTHER_CLIENT_KEY, UPSTREAM_KEY):
        assert secret not in resp.text and secret not in str(resp.headers)


async def stream_of(chunks, fail_after: int | None = None):
    for i, chunk in enumerate(chunks):
        if fail_after is not None and i == fail_after:
            raise httpx.ReadError("connection reset")
        yield chunk


# ---- /v1/models ---------------------------------------------------------------

def test_models_is_rewritten_and_hides_real_weights():
    async def handler(req):
        return httpx.Response(200, json={"object": "list", "data": [
            {"id": "mesh-small", "object": "model", "created": 1, "owned_by": "vllm",
             "root": "Qwen/Qwen2.5-0.5B-Instruct", "max_model_len": 4096}]})
    with make_client(handler)[0] as c:
        r = c.get("/v1/models")
    assert r.status_code == 200
    assert r.json() == {"object": "list", "data": [
        {"id": "mesh-small", "object": "model", "created": 1, "owned_by": "terrifix"}]}
    assert "Qwen" not in r.text


# ---- request validation (never reaches vLLM) ----------------------------------

@pytest.mark.parametrize("body, status, code", [
    (b"{not json", 400, "invalid_json"),
    (b"[1, 2]", 400, "invalid_json"),
    (json.dumps({"messages": CHAT["messages"]}).encode(), 400, None),
    (json.dumps({**CHAT, "model": "gpt-4"}).encode(), 404, "model_not_found"),
    (json.dumps({**CHAT, "messages": []}).encode(), 400, None),
])
def test_bad_requests_are_rejected_in_openai_shape_without_calling_upstream(body, status, code):
    async def handler(req):
        raise AssertionError("upstream must not be called")
    client, fake = make_client(handler)
    with client as c:
        r = c.post("/v1/chat/completions", content=body,
                   headers={"Content-Type": "application/json"})
    assert_openai_error(r, status, code)
    assert fake.requests == []


def test_unknown_route_is_openai_shaped():
    with make_client(None)[0] as c:
        assert_openai_error(c.get("/v1/nope"), 404, "not_found")
    # Trade-off: routing runs before auth, so an unknown path is 404 without a key.
    with make_client(None, key=None)[0] as c:
        assert_openai_error(c.get("/v1/nope"), 404, "not_found")


# ---- the credential seam -------------------------------------------------------

@pytest.mark.parametrize("stream", [False, True])
def test_upstream_gets_gateway_key_never_client_key(stream):
    async def handler(req):
        if stream:
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=stream_of(SSE_CHUNKS))
        return httpx.Response(200, json={"choices": []})
    client, fake = make_client(handler)
    with client as c:
        r = c.post("/v1/chat/completions", json={**CHAT, "stream": stream}, headers={
            "Cookie": "session=abc", "X-Forwarded-For": "1.2.3.4"})
        c.get("/v1/models")
    assert r.status_code == 200
    for sent in fake.requests:
        # Exactly the gateway's own credential, replacing (not added to) the caller's.
        assert sent.headers.get_list("authorization") == [f"Bearer {UPSTREAM_KEY}"]
        assert "cookie" not in sent.headers
        assert "x-forwarded-for" not in sent.headers
        assert CLIENT_KEY.encode() not in sent.content


def test_request_body_is_forwarded_untouched():
    body = {**CHAT, "temperature": 0.1, "some_future_field": {"x": 1}}
    raw = json.dumps(body).encode()
    async def handler(req):
        return httpx.Response(200, json={"choices": []})
    client, fake = make_client(handler)
    with client as c:
        c.post("/v1/chat/completions", content=raw, headers={"Content-Type": "application/json"})
    assert fake.requests[0].content == raw


# ---- non-streaming ---------------------------------------------------------------

def test_non_streaming_passes_response_through():
    upstream_body = {"object": "chat.completion", "model": "mesh-small",
                     "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]}
    async def handler(req):
        return httpx.Response(200, json=upstream_body)
    with make_client(handler)[0] as c:
        r = c.post("/v1/chat/completions", json=CHAT)
    assert r.status_code == 200 and r.json() == upstream_body


def test_upstream_4xx_is_relayed_5xx_is_masked():
    vllm_400 = {"error": {"message": "context too long", "type": "BadRequestError",
                          "param": None, "code": 400}}
    async def h400(req):
        return httpx.Response(400, json=vllm_400)
    async def h500(req):
        return httpx.Response(500, text="Traceback ... /opt/venv/lib/vllm/engine.py secret")
    with make_client(h400)[0] as c:
        r = c.post("/v1/chat/completions", json=CHAT)
    assert r.status_code == 400 and r.json() == vllm_400
    with make_client(h500)[0] as c:
        r = c.post("/v1/chat/completions", json=CHAT)
    assert_openai_error(r, 502, "upstream_error")
    assert "secret" not in r.text


# ---- streaming ---------------------------------------------------------------------

def test_streaming_relays_chunks_and_done_verbatim():
    async def handler(req):
        assert req.headers["accept"] == "text/event-stream"
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=stream_of(SSE_CHUNKS))
    with make_client(handler)[0] as c:
        r = c.post("/v1/chat/completions", json={**CHAT, "stream": True})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.content == b"".join(SSE_CHUNKS)
    assert r.text.endswith("data: [DONE]\n\n")


def test_stream_failing_midway_ends_with_openai_error_event():
    async def handler(req):
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=stream_of(SSE_CHUNKS, fail_after=1))
    with make_client(handler)[0] as c:
        r = c.post("/v1/chat/completions", json={**CHAT, "stream": True})
    assert r.status_code == 200  # already sent before the failure
    events = [e for e in r.text.split("\n\n") if e]
    assert events[0].startswith('data: {"object":"chat.completion.chunk"')
    last = json.loads(events[-1].removeprefix("data: "))
    assert last["error"]["code"] == "upstream_stream_interrupted"
    assert "[DONE]" not in r.text


# ---- dead upstream -------------------------------------------------------------------

@pytest.mark.parametrize("exc, status, code", [
    (httpx.ConnectError("refused"), 503, "upstream_unavailable"),
    (httpx.ConnectTimeout("slow connect"), 503, "upstream_unavailable"),
    (httpx.ReadTimeout("slow answer"), 504, "upstream_timeout"),
])
@pytest.mark.parametrize("stream", [False, True])
def test_dead_upstream_is_openai_shaped(exc, status, code, stream):
    async def handler(req):
        raise exc
    with make_client(handler)[0] as c:
        r = c.post("/v1/chat/completions", json={**CHAT, "stream": stream})
        assert_openai_error(r, status, code)
        assert_openai_error(c.get("/v1/models"), status, code)


def test_health_reflects_upstream():
    async def up(req):
        return httpx.Response(200)
    async def down(req):
        raise httpx.ConnectError("refused")
    with make_client(up)[0] as c:
        r = c.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "upstream": "ok"}
    with make_client(down)[0] as c:
        r = c.get("/health")
    assert r.status_code == 503 and r.json() == {"status": "degraded", "upstream": "unavailable"}


# ---- client auth ------------------------------------------------------------------------

@pytest.mark.parametrize("auth_header, code", [
    (None, "missing_api_key"),
    ("Bearer", "missing_api_key"),
    ("Bearer    ", "missing_api_key"),
    (f"Basic {CLIENT_KEY}", "missing_api_key"),      # right key, wrong scheme
    ("Bearer wrong-key", "invalid_api_key"),
    (f"Bearer {CLIENT_KEY}x", "invalid_api_key"),    # prefix of a real key is not enough
    (f"Bearer {UPSTREAM_KEY}", "invalid_api_key"),   # vLLM's key does not open the gateway
])
@pytest.mark.parametrize("method, path, body", [
    ("POST", "/v1/chat/completions", CHAT),
    ("POST", "/v1/chat/completions", {**CHAT, "stream": True}),
    ("GET", "/v1/models", None),
])
def test_bad_credentials_get_openai_shaped_401_and_never_reach_upstream(
        auth_header, code, method, path, body):
    async def handler(req):
        raise AssertionError("upstream must not be called")
    client, fake = make_client(handler, key=None)
    headers = {"Authorization": auth_header} if auth_header is not None else {}
    with client as c:
        r = c.request(method, path, json=body, headers=headers)
    assert_openai_error(r, 401, code)
    assert r.headers["www-authenticate"] == "Bearer"
    assert fake.requests == []


def test_auth_is_checked_before_the_model_so_models_do_not_leak():
    client, _ = make_client(None, key="wrong")
    with client as c:
        r = c.post("/v1/chat/completions", json={**CHAT, "model": "gpt-4"})
    assert_openai_error(r, 401, "invalid_api_key")   # not 404 model_not_found


def test_every_configured_key_works_and_scheme_is_case_insensitive():
    async def handler(req):
        return httpx.Response(200, json={"choices": []})
    for header in (f"Bearer {CLIENT_KEY}", f"Bearer {OTHER_CLIENT_KEY}", f"bearer {CLIENT_KEY}"):
        client, _ = make_client(handler, key=None)
        with client as c:
            assert c.post("/v1/chat/completions", json=CHAT,
                          headers={"Authorization": header}).status_code == 200


def test_health_is_503_when_vllm_rejects_the_gateway_key():
    # vLLM's /health is unauthenticated, so it alone said "ok" while every request got 502.
    async def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200)
        return httpx.Response(401, json={"error": "Unauthorized"})
    with make_client(handler, key=None)[0] as c:
        r = c.get("/health")
    assert r.status_code == 503
    assert r.json() == {"status": "degraded", "upstream": "misconfigured"}


def test_health_needs_no_key():
    async def up(req):
        return httpx.Response(200)
    with make_client(up, key=None)[0] as c:
        assert c.get("/health").status_code == 200


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("stream", [False, True])
def test_vllm_rejecting_gateway_key_is_a_502_not_a_401(status, stream):
    # vLLM's real body for a bad key, read from its source (v0.33).
    async def handler(req):
        return httpx.Response(status, json={"error": "Unauthorized"})
    with make_client(handler)[0] as c:
        r = c.post("/v1/chat/completions", json={**CHAT, "stream": stream})
        assert_openai_error(r, 502, "upstream_auth_failed")
        assert_openai_error(c.get("/v1/models"), 502, "upstream_auth_failed")


@pytest.mark.parametrize("api_keys, upstream, message", [
    (frozenset(), "u", "GATEWAY_API_KEYS is empty"),
    (frozenset({"k"}), "", "UPSTREAM_API_KEY is empty"),
    (frozenset({"k", "u"}), "u", "must differ"),
])
def test_settings_fail_closed(api_keys, upstream, message):
    with pytest.raises(ValueError, match=message):
        Settings(upstream_url="http://vllm:8000", served_models=frozenset({"mesh-small"}),
                 connect_timeout=1, read_timeout=5, api_keys=api_keys, upstream_api_key=upstream)


def test_load_settings_reads_keys_from_environment(monkeypatch):
    from app.config import load_settings
    monkeypatch.setenv("GATEWAY_API_KEYS", " a-key , b-key ,")
    monkeypatch.setenv("UPSTREAM_API_KEY", "up-key")
    s = load_settings()
    assert s.api_keys == {"a-key", "b-key"} and s.upstream_api_key == "up-key"
    monkeypatch.delenv("GATEWAY_API_KEYS")
    with pytest.raises(ValueError):
        load_settings()


# ---- chat UI (static files) ------------------------------------------------------------

def test_chat_page_is_public_and_has_security_headers():
    with make_client(None, key=None)[0] as c:
        r = c.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert '<script type="module" src="/ui/app.js">' in r.text
    csp = r.headers["content-security-policy"]
    # The key can only be sent back to this origin, and no inline script is allowed.
    assert "connect-src 'self'" in csp and "default-src 'self'" in csp
    assert "unsafe-inline" not in csp and "frame-ancestors 'none'" in csp
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"] == "no-referrer"


@pytest.mark.parametrize("path, ctype", [
    ("/ui/app.js", "javascript"), ("/ui/sse.js", "javascript"), ("/ui/style.css", "text/css")])
def test_ui_assets_are_served_with_nosniff(path, ctype):
    with make_client(None, key=None)[0] as c:
        r = c.get(path)
    assert r.status_code == 200 and ctype in r.headers["content-type"]
    assert r.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize("path", ["/ui/../app/config.py", "/ui/%2e%2e/app/config.py",
                                  "/ui/missing.js", "/ui/"])
def test_ui_cannot_escape_its_folder_and_misses_are_openai_shaped(path):
    # Note: the HTTP client normalises a literal "/../" before sending, so the
    # %2e%2e (encoded "..") case is the one that really reaches StaticFiles.
    with make_client(None, key=None)[0] as c:
        r = c.get(path)
    assert_openai_error(r, 404, "not_found")


def test_ui_contains_no_keys():
    # The page is public: it must never embed a credential.
    for f in UI_FILES:
        text = f.read_text()
        for secret in (CLIENT_KEY, UPSTREAM_KEY, "mesh-demo-7f3a9c", "mesh-upstream"):
            assert secret not in text, f"{secret} in {f.name}"
