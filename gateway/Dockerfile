# Same Python as the vLLM image (3.12.16); exact tag, small "slim" variant.
# Digest = the multi-arch index, so every machine builds from identical bytes.
FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

# No .pyc files in the image; logs are written immediately, not buffered.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /srv

# Dependencies first, in their own layer: code changes don't reinstall them.
# requirements.txt is the full frozen tree (direct + transitive), resolved in
# this exact base image, so a rebuild next month installs the same packages.
COPY requirements.txt .
RUN pip install --no-cache-dir --disable-pip-version-check --root-user-action=ignore \
    -r requirements.txt

COPY app ./app
# The chat UI: static files the gateway serves at / and /ui/ (tests excluded by .dockerignore).
COPY ui ./ui

# Run as an unprivileged user: a bug in the gateway shouldn't hand out root.
RUN useradd --system --no-create-home --uid 10001 gateway
USER gateway

EXPOSE 8080

# --factory: call create_app() at startup (tests build their own app instead).
# --no-server-header: don't advertise "uvicorn" to callers.
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080", "--no-server-header"]
