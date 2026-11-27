"""Errors shaped like the OpenAI API, so stock clients can parse them.

    {"error": {"message": "...", "type": "...", "param": null, "code": "..."}}
"""

import json

from fastapi.responses import JSONResponse


class GatewayError(Exception):
    """Raise anywhere in a route; the app turns it into an OpenAI-shaped response."""

    def __init__(self, status: int, message: str, type_: str = "invalid_request_error",
                 code: str | None = None, param: str | None = None,
                 headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type_
        self.code = code
        self.param = param
        self.headers = headers


def error_body(message: str, type_: str, code: str | None = None, param: str | None = None) -> dict:
    """The OpenAI error object as a dict."""
    return {"error": {"message": message, "type": type_, "param": param, "code": code}}


def error_response(err: GatewayError) -> JSONResponse:
    """Turn a GatewayError into an OpenAI-shaped JSON response."""
    return JSONResponse(error_body(err.message, err.type, err.code, err.param),
                        status_code=err.status, headers=err.headers)


def sse_error(message: str, type_: str = "server_error", code: str | None = None) -> bytes:
    """An error event for use after a stream has started (status 200 already sent)."""
    return b"data: " + json.dumps(error_body(message, type_, code)).encode() + b"\n\n"


# Errors for when vLLM cannot be used. Messages say what happened to the
# caller without exposing internal hostnames, ports or stack traces.
def upstream_unavailable() -> GatewayError:
    """vLLM cannot be reached (down or still starting)."""
    return GatewayError(503, "The model server is unavailable. Try again shortly.",
                        "server_error", "upstream_unavailable")


def upstream_timeout() -> GatewayError:
    """vLLM accepted the connection but stopped sending data."""
    return GatewayError(504, "The model server did not respond in time.",
                        "server_error", "upstream_timeout")


def upstream_failed() -> GatewayError:
    """vLLM returned a 5xx or another unexpected failure."""
    return GatewayError(502, "The model server returned an error.",
                        "server_error", "upstream_error")


def upstream_auth_rejected() -> GatewayError:
    """vLLM refused the gateway's own key. Our misconfiguration, not the
    caller's: never relay vLLM's 401, which would tell them *their* key is wrong."""
    return GatewayError(502, "The gateway is misconfigured and cannot reach the model server.",
                        "server_error", "upstream_auth_failed")
