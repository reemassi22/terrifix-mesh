"""Terrifix Mesh gateway: the only door to the model server.

Design (hybrid of proxy and rewrite):
  - Requests: parsed and checked (model alias, messages), then the original
    bytes are forwarded untouched, so OpenAI fields we never modelled still work.
  - Streaming responses: raw bytes relayed chunk by chunk, never re-parsed.
  - /v1/models and all gateway errors: rewritten, so we control what leaks.

Two credentials, never mixed:
  - The caller's key is checked here (auth.py) on every /v1 route and goes no further.
  - The gateway's own key (UPSTREAM_API_KEY) is added to every call to vLLM.

The chat UI is static files served from here, so the browser talks to
the API on the same origin and there is still exactly one published port.
"""

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import httpx
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from .auth import make_require_api_key
from .config import Settings, load_settings
from .errors import (GatewayError, error_body, error_response, sse_error, upstream_auth_rejected,
                     upstream_failed, upstream_timeout, upstream_unavailable)

log = logging.getLogger("gateway")

UI_DIR = Path(__file__).resolve().parent.parent / "ui"

# The CSP lets the page load code and connect only to this origin, so even
# injected script could not send the user's key elsewhere.
PAGE_HEADERS = {
    "Content-Security-Policy": ("default-src 'self'; connect-src 'self'; img-src 'self' data:; "
                                "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}


class UIFiles(StaticFiles):
    """Static files for the UI, plus nosniff and revalidation on every load."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-cache"
        return response


def upstream_headers(stream: bool) -> dict[str, str]:
    """Headers for vLLM, built from scratch, never copied from the client.

    The caller's Authorization and cookies never reach vLLM. The gateway's own
    key is a default header on the upstream client (see lifespan).
    """
    return {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
        # Uncompressed: we relay raw bytes, and compression would delay small chunks.
        "Accept-Encoding": "identity",
    }


def map_transport_error(exc: httpx.HTTPError) -> GatewayError:
    """httpx failure talking to vLLM -> what the client should see."""
    if isinstance(exc, httpx.TimeoutException) and not isinstance(exc, httpx.ConnectTimeout):
        return upstream_timeout()
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
        return upstream_unavailable()
    return upstream_failed()


def relay_status(status: int, body: bytes) -> Response:
    """Non-2xx from vLLM: pass 4xx on (the caller's fault, already OpenAI-like);
    replace 5xx, which may carry internals."""
    if status in (401, 403):
        # vLLM rejected *our* key: a deployment problem, not the caller's.
        log.error("upstream rejected the gateway's credential (%s): check UPSTREAM_API_KEY", status)
        return error_response(upstream_auth_rejected())
    if 400 <= status < 500:
        return Response(content=body, status_code=status, media_type="application/json")
    log.warning("upstream returned %s", status)
    return error_response(upstream_failed())


def create_app(settings: Settings | None = None,
               transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    """App factory. Tests pass a fake `transport` instead of a real vLLM."""
    settings = settings or load_settings()
    # Uvicorn configures only its own loggers; without this, our warnings are
    # printed by Python's fallback handler with no timestamp or level.
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """One upstream client for the app's lifetime, so connections are reused."""
        app.state.upstream = httpx.AsyncClient(
            base_url=settings.upstream_url,
            transport=transport,
            # The gateway's credential, on every upstream request; never from the caller.
            headers={"Authorization": f"Bearer {settings.upstream_api_key}"},
            timeout=httpx.Timeout(connect=settings.connect_timeout, read=settings.read_timeout,
                                  write=10.0, pool=10.0),
        )
        yield
        await app.state.upstream.aclose()

    # No /docs or /openapi.json: extra public surface, and the contract is OpenAI's.
    app = FastAPI(title="Terrifix Mesh gateway", lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)

    # ---- errors: everything the client sees is OpenAI-shaped ----------------

    @app.exception_handler(GatewayError)
    async def _gateway_error(_: Request, exc: GatewayError):
        return error_response(exc)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException):
        # Unknown route (404), wrong method (405), ...
        msg = "Unknown endpoint." if exc.status_code == 404 else str(exc.detail)
        return JSONResponse(error_body(msg, "invalid_request_error", "not_found"
                                       if exc.status_code == 404 else None),
                            status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception):
        # Full trace goes to our logs; the client gets no stack trace.
        log.exception("unhandled error")
        return JSONResponse(error_body("Internal gateway error.", "server_error", "internal_error"),
                            status_code=500)

    # ---- routes ---------------------------------------------------------------

    # Every /v1 route requires a key by construction, checked before the body is
    # read: a caller without a key learns nothing, not even which models exist.
    v1 = APIRouter(prefix="/v1", dependencies=[Depends(make_require_api_key(settings))])

    @app.get("/health")
    async def health():
        """Readiness: 200 only if the gateway can serve right now; otherwise 503.

        No key needed: probes and orchestrators cannot send one, and it reveals
        only up/down. Two upstream calls, because each misses a failure the other catches:
          /health    -> vLLM's engine is alive (unauthenticated, so it cannot
                        notice that our key is wrong)
          /v1/models -> vLLM accepts our key; if not, "upstream": "misconfigured"
        """
        upstream = "ok"
        try:
            r = await app.state.upstream.get("/health", timeout=2.0)
            if r.status_code != 200:
                upstream = "unavailable"
            else:
                r = await app.state.upstream.get("/v1/models", timeout=2.0)
                if r.status_code in (401, 403):
                    log.error("health: upstream rejected the gateway's credential: check UPSTREAM_API_KEY")
                    upstream = "misconfigured"
                elif r.status_code != 200:
                    upstream = "unavailable"
        except httpx.HTTPError:
            upstream = "unavailable"
        ok = upstream == "ok"
        return JSONResponse({"status": "ok" if ok else "degraded", "upstream": upstream},
                            status_code=200 if ok else 503)

    # ---- chat UI: public static files; its API calls send the user's key ------

    # HEAD too, for uptime checkers and curl -I.
    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    async def chat_page():
        """The chat UI's HTML page, with its security headers."""
        return FileResponse(UI_DIR / "index.html", headers=PAGE_HEADERS)

    app.mount("/ui", UIFiles(directory=UI_DIR), name="ui")

    @v1.get("/models")
    async def list_models():
        """Rewritten, not proxied: only allowed aliases, never vLLM's `root`
        (the real weights path). Still asks vLLM, so it reflects what is served."""
        try:
            r = await app.state.upstream.get("/v1/models")
        except httpx.HTTPError as exc:
            raise map_transport_error(exc) from exc
        if r.status_code != 200:
            return relay_status(r.status_code, r.content)
        data = [{"id": m["id"], "object": "model", "created": m.get("created"),
                 "owned_by": "terrifix"}
                for m in r.json().get("data", []) if m.get("id") in settings.served_models]
        return {"object": "list", "data": data}

    @v1.post("/chat/completions")
    async def chat_completions(request: Request):
        """Check the request, then forward its original bytes to vLLM (streaming or not)."""
        raw = await request.body()
        body = parse_chat_request(raw, settings)
        stream = body.get("stream") is True
        client: httpx.AsyncClient = app.state.upstream

        if not stream:
            try:
                r = await client.post("/v1/chat/completions", content=raw,
                                      headers=upstream_headers(stream=False))
            except httpx.HTTPError as exc:
                raise map_transport_error(exc) from exc
            if r.status_code != 200:
                return relay_status(r.status_code, r.content)
            return Response(content=r.content, media_type="application/json")

        # Open the upstream stream first, so failures still get a proper status code.
        req = client.build_request("POST", "/v1/chat/completions", content=raw,
                                   headers=upstream_headers(stream=True))
        try:
            upstream = await client.send(req, stream=True)
        except httpx.HTTPError as exc:
            raise map_transport_error(exc) from exc
        if upstream.status_code != 200:
            content = await upstream.aread()
            await upstream.aclose()
            return relay_status(upstream.status_code, content)

        async def relay():
            """Yield vLLM's bytes as they arrive: no buffering or re-parsing."""
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            except httpx.HTTPError as exc:
                # 200 is already sent: an error event is the only signal left.
                log.warning("upstream stream failed: %r", exc)
                yield sse_error("The model server stopped responding mid-stream.",
                                code="upstream_stream_interrupted")
            finally:
                # Also runs on client disconnect. Shielded so the close is not
                # cancelled: closing the connection is what makes vLLM stop.
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()

        return StreamingResponse(relay(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    app.include_router(v1)
    return app


def parse_chat_request(raw: bytes, settings: Settings) -> dict:
    """Minimal checks the gateway owns. Everything else is vLLM's job."""
    try:
        body = json.loads(raw)
    except ValueError:
        raise GatewayError(400, "Request body is not valid JSON.", code="invalid_json")
    if not isinstance(body, dict):
        raise GatewayError(400, "Request body must be a JSON object.", code="invalid_json")

    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise GatewayError(400, "You must provide a model parameter.", param="model")
    if model not in settings.served_models:
        # Checked before vLLM: the hook for per-tenant model access later.
        raise GatewayError(404, f"The model `{model}` does not exist or you do not have access to it.",
                           code="model_not_found", param="model")

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise GatewayError(400, "'messages' must be a non-empty array.", param="messages")
    return body
