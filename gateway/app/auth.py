"""Client authentication: static bearer keys from the environment.

Stops anyone without a key. Does not stop a leaked key, sniffing on plain
HTTP, or abuse by a key holder (see README).
"""

import hashlib
import hmac
import logging

from fastapi import Request

from .config import Settings
from .errors import GatewayError

log = logging.getLogger("gateway.auth")

# RFC 6750: a 401 for bearer auth should say which scheme is expected.
_CHALLENGE = {"WWW-Authenticate": "Bearer"}


def _digest(key: str) -> bytes:
    """SHA-256 of a key, so keys are compared as fixed-length digests."""
    return hashlib.sha256(key.encode()).digest()


def key_id(key: str) -> str:
    """Short, non-reversible label for logs: says *which* key, never the key."""
    return hashlib.sha256(key.encode()).hexdigest()[:8]


def make_require_api_key(settings: Settings):
    """Build the FastAPI dependency that guards every /v1 route."""
    # Hashed once: fixed-length digests make comparison time independent of the key.
    allowed = [_digest(k) for k in settings.api_keys]

    async def require_api_key(request: Request) -> str:
        """Accept a valid Bearer key or raise a 401; returns the key's log label."""
        header = request.headers.get("authorization", "")
        scheme, _, token = header.partition(" ")
        token = token.strip()
        if scheme.lower() != "bearer" or not token:
            log.warning("auth: missing or non-bearer credentials for %s %s",
                        request.method, request.url.path)
            raise GatewayError(
                401, "You didn't provide an API key. Send it as 'Authorization: Bearer <key>'.",
                code="missing_api_key", headers=_CHALLENGE)

        presented = _digest(token)
        # Check every key, no early exit, constant-time per comparison.
        match = False
        for d in allowed:
            match |= hmac.compare_digest(presented, d)
        if not match:
            # Never echo the key back, not even partly; log only that it failed.
            log.warning("auth: invalid key for %s %s", request.method, request.url.path)
            raise GatewayError(401, "Incorrect API key provided.",
                               code="invalid_api_key", headers=_CHALLENGE)

        # Who is calling, for logs today, for per-tenant routing/metering later.
        request.state.key_id = key_id(token)
        return request.state.key_id

    return require_api_key
