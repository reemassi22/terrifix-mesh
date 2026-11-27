"""Gateway configuration, read from environment variables in one place."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Validated gateway settings. Refuses to build with missing or shared keys."""

    # Where vLLM lives. On the compose network this is the service name.
    upstream_url: str
    # Model aliases callers may request. Shared with vLLM's --served-model-name
    # so the alias is defined once in compose.yaml.
    served_models: frozenset[str]
    # Fail fast if vLLM is down...
    connect_timeout: float
    # ...but allow long gaps between bytes: CPU generation is slow, and a
    # non-streaming request sends nothing until the whole answer is ready.
    read_timeout: float
    # Keys callers must present. Several allowed, so a key can be rotated.
    api_keys: frozenset[str]
    # The gateway's own credential for vLLM. Never shown to callers.
    upstream_api_key: str

    def __post_init__(self):
        # Fail closed: a gateway with no keys would silently run open.
        if not self.api_keys:
            raise ValueError("GATEWAY_API_KEYS is empty: refusing to start without client keys")
        if not self.upstream_api_key:
            raise ValueError("UPSTREAM_API_KEY is empty: vLLM must require its own key")
        # The two credentials must never be the same secret. If they were, a
        # client key would also open vLLM directly.
        if self.upstream_api_key in self.api_keys:
            raise ValueError("UPSTREAM_API_KEY must differ from every client key")


def _csv(value: str) -> frozenset[str]:
    """Split a comma-separated value into a set, ignoring blanks."""
    return frozenset(v.strip() for v in value.split(",") if v.strip())


def load_settings() -> Settings:
    """Build Settings from environment variables (defaults suit compose.yaml)."""
    return Settings(
        upstream_url=os.environ.get("UPSTREAM_URL", "http://vllm:8000"),
        served_models=_csv(os.environ.get("SERVED_MODEL_NAME", "mesh-small")),
        connect_timeout=float(os.environ.get("UPSTREAM_CONNECT_TIMEOUT", "3")),
        read_timeout=float(os.environ.get("UPSTREAM_READ_TIMEOUT", "300")),
        # No defaults on purpose: the gateway never ships with a built-in key.
        api_keys=_csv(os.environ.get("GATEWAY_API_KEYS", "")),
        upstream_api_key=os.environ.get("UPSTREAM_API_KEY", "").strip(),
    )
