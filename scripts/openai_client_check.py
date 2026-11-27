"""Unmodified OpenAI SDK code, pointed at the gateway: only the URL and key change.

    python3 -m venv .venv && .venv/bin/pip install openai
    MESH_API_KEY=mesh-demo-7f3a9c .venv/bin/python scripts/openai_client_check.py [base_url]
"""

import os
import sys
import time

import openai

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080/v1"
# The SDK sends this as "Authorization: Bearer <key>", exactly what the gateway checks.
client = openai.OpenAI(base_url=BASE_URL, api_key=os.environ.get("MESH_API_KEY", "mesh-demo-7f3a9c"))

print("models:", [m.id for m in client.models.list()])

r = client.chat.completions.create(
    model="mesh-small",
    messages=[{"role": "user", "content": "Summarise this delivery note in one line: "
                                          "3 pallets of tiles delivered to Amman warehouse, 1 damaged."}],
    max_tokens=40,
)
print("non-streaming:", repr(r.choices[0].message.content), "| usage:", r.usage.total_tokens, "tokens")

print("streaming: ", end="", flush=True)
t0, arrivals = time.monotonic(), []
stream = client.chat.completions.create(
    model="mesh-small", stream=True, max_tokens=30,
    messages=[{"role": "user", "content": "Count from one to ten in words."}],
)
for chunk in stream:  # the SDK stops cleanly only when it sees data: [DONE]
    if chunk.choices and chunk.choices[0].delta.content:
        arrivals.append(time.monotonic() - t0)
        print(chunk.choices[0].delta.content, end="", flush=True)
print(f"\n  {len(arrivals)} content chunks, first at {arrivals[0]:.2f}s, last at {arrivals[-1]:.2f}s")

try:
    client.chat.completions.create(model="gpt-4", messages=[{"role": "user", "content": "hi"}])
except openai.NotFoundError as e:
    print("missing model -> SDK raised NotFoundError:", e.status_code, e.body)

try:
    openai.OpenAI(base_url=BASE_URL, api_key="mesh-wrong-key").models.list()
except openai.AuthenticationError as e:
    print("wrong key -> SDK raised AuthenticationError:", e.status_code, e.body)
