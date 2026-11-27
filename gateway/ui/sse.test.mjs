// Run: node --test gateway/ui/sse.test.mjs   (Node built-in runner; no packages needed)
import assert from "node:assert/strict";
import test from "node:test";

import { createStreamParser } from "./sse.js";

const enc = new TextEncoder();
const chunk = (text) => `data: {"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":${JSON.stringify(text)}}}]}\n\n`;

function collect(pieces) {
  const out = [];
  const p = createStreamParser((m) => out.push(m));
  for (const piece of pieces) p.push(typeof piece === "string" ? enc.encode(piece) : piece);
  p.end();
  return out;
}

test("whole events, then [DONE]", () => {
  assert.deepEqual(collect([chunk("The") + chunk(" pallet") + "data: [DONE]\n\n"]), [
    { type: "delta", text: "The" },
    { type: "delta", text: " pallet" },
    { type: "done" },
  ]);
});

test("an event split across network chunks at every possible position", () => {
  const stream = chunk("Hello") + "data: [DONE]\n\n";
  for (let i = 1; i < stream.length; i++) {
    assert.deepEqual(collect([stream.slice(0, i), stream.slice(i)]),
      [{ type: "delta", text: "Hello" }, { type: "done" }], `split at ${i}`);
  }
});

test("a multi-byte character split across chunks is not corrupted", () => {
  const bytes = enc.encode(chunk("عمّان 🚚"));             // Arabic + emoji: 2- and 4-byte chars
  const start = bytes.indexOf(0xf0);                      // first byte of the emoji
  const pieces = [bytes.slice(0, start + 2), bytes.slice(start + 2)];   // cut inside it
  assert.deepEqual(collect(pieces), [{ type: "delta", text: "عمّان 🚚" }]);
});

test("one byte at a time still works", () => {
  const bytes = enc.encode(chunk("ok ✓") + "data: [DONE]\n\n");
  const pieces = [...bytes].map((b) => new Uint8Array([b]));
  assert.deepEqual(collect(pieces), [{ type: "delta", text: "ok ✓" }, { type: "done" }]);
});

test("mid-stream error event from the gateway", () => {
  const err = 'data: {"error":{"message":"The model server stopped responding mid-stream.","type":"server_error","param":null,"code":"upstream_stream_interrupted"}}\n\n';
  const out = collect([chunk("The"), err]);
  assert.equal(out[1].type, "error");
  assert.equal(out[1].error.code, "upstream_stream_interrupted");
});

test("role-only chunks, comments and CRLF line endings", () => {
  const role = 'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}\r\n\r\n';
  assert.deepEqual(collect([": keep-alive\n\n", role, chunk("x").replace(/\n/g, "\r\n")]),
    [{ type: "delta", text: "x" }]);
});

test("an incomplete event at end of stream is not emitted", () => {
  assert.deepEqual(collect([chunk("a"), 'data: {"choices":[{"delta":{"content":"cut']),
    [{ type: "delta", text: "a" }]);
});
