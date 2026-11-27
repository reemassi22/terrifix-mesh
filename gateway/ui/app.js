// Terrifix Mesh chat UI. Talks only to this gateway (same origin), always with
// the user's key. No framework, no build step, no CDN: works with no network.
import { createStreamParser } from "./sse.js";

const $ = (id) => document.getElementById(id);
const ui = {
  connect: $("connect"), key: $("key"), model: $("model"), status: $("status"),
  log: $("log"), composer: $("composer"), prompt: $("prompt"),
  send: $("send"), stop: $("stop"), clear: $("clear"), stats: $("stats"),
};

// ---- the key ------------------------------------------------------------------
// sessionStorage: survives a reload, gone when the tab closes, never sent
// anywhere automatically (unlike a cookie). localStorage would keep it on disk
// indefinitely. Storage can be blocked (private mode), so every access is guarded.
const KEY_SLOT = "terrifix-mesh-key";
const saveKey = (k) => { try { k ? sessionStorage.setItem(KEY_SLOT, k) : sessionStorage.removeItem(KEY_SLOT); } catch {} };
const loadKey = () => { try { return sessionStorage.getItem(KEY_SLOT) || ""; } catch { return ""; } };

let apiKey = "";       // the key that last passed /v1/models
let history = [];      // completed turns, sent with every request (the model is stateless)
let controller = null; // AbortController of the request in flight

// ---- small helpers ----------------------------------------------------------------
function setStatus(text, isError = false) {
  ui.status.textContent = text;
  ui.status.classList.toggle("error", isError);
}

function setReady(ready) {
  for (const el of [ui.model, ui.prompt, ui.send, ui.clear]) el.disabled = !ready;
}

function setBusy(busy) {
  ui.send.hidden = busy;
  ui.stop.hidden = !busy;
  ui.prompt.disabled = busy;
  ui.clear.disabled = busy;
  if (!busy) ui.prompt.focus();
}

function addMessage(kind, text = "") {
  const div = document.createElement("div");
  div.className = `msg ${kind}`;
  div.textContent = text;   // textContent, never innerHTML: model output is untrusted text
  ui.log.append(div);
  ui.log.scrollTop = ui.log.scrollHeight;
  return div;
}

function addNote(bubble, text) {
  const span = document.createElement("span");
  span.className = "note";
  span.textContent = text;
  bubble.append(span);
}

/** Read the gateway's OpenAI-shaped error body, whatever the status. */
async function readError(res) {
  try {
    const body = await res.json();
    if (body?.error?.message) return body.error;
  } catch {}
  return { message: `HTTP ${res.status}` };
}

function describeError(status, err) {
  if (status === 401) return `Key rejected: ${err.message}`;
  if (status >= 500) return `Model server problem (${status}): ${err.message}`;
  return `${status}: ${err.message}`;
}

/** A 401 at any point means the key is no longer good: back to the key field. */
function keyRejected(message) {
  apiKey = "";
  saveKey("");
  setReady(false);
  setStatus(message, true);
  ui.key.focus();
  ui.key.select();
}

// ---- connect: checks the key by listing models ----------------------------------------
async function connect(key) {
  setStatus("Checking key…");
  let res;
  try {
    res = await fetch("/v1/models", { headers: { Authorization: `Bearer ${key}` } });
  } catch {
    setStatus("Can't reach the gateway.", true);
    return;
  }
  if (!res.ok) {
    const err = await readError(res);
    if (res.status === 401) return keyRejected(describeError(401, err));
    setReady(false);
    return setStatus(describeError(res.status, err), true);
  }
  const { data } = await res.json();
  if (!data?.length) return setStatus("Connected, but no models are available.", true);

  apiKey = key;
  saveKey(key);
  ui.model.replaceChildren(...data.map((m) => new Option(m.id, m.id)));
  setReady(true);
  setStatus(`Connected. ${data.length === 1 ? "1 model" : `${data.length} models`} available.`);
  ui.prompt.focus();
}

// ---- send: one streamed chat completion ---------------------------------------------
async function send(text) {
  const userMsg = { role: "user", content: text };
  addMessage("user", text);
  const bubble = addMessage("assistant streaming");
  const answerText = document.createTextNode("");
  bubble.append(answerText);

  setBusy(true);
  controller = new AbortController();
  const t0 = performance.now();
  let firstAt = null, chunks = 0, answer = "", sawDone = false, failure = null, stopped = false;

  const showStats = () => {
    const elapsed = (performance.now() - t0) / 1000;
    ui.stats.textContent = firstAt === null ? `waiting… ${elapsed.toFixed(1)} s` :
      `first text after ${firstAt.toFixed(2)} s · ${chunks} chunks in ${elapsed.toFixed(1)} s`;
  };
  const ticker = setInterval(showStats, 100);

  try {
    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { Authorization: `Bearer ${apiKey}`, "Content-Type": "application/json" },
      body: JSON.stringify({ model: ui.model.value, stream: true, messages: [...history, userMsg] }),
      signal: controller.signal,   // Stop -> abort -> connection closes -> vLLM stops generating
    });

    if (!res.ok) {
      const err = await readError(res);
      failure = describeError(res.status, err);
      if (res.status === 401) keyRejected(failure);
    } else {
      const parser = createStreamParser((m) => {
        if (m.type === "delta") {
          if (firstAt === null) firstAt = (performance.now() - t0) / 1000;
          chunks += 1;
          answer += m.text;
          answerText.appendData(m.text);   // paint each piece as it arrives
          ui.log.scrollTop = ui.log.scrollHeight;
        } else if (m.type === "done") {
          sawDone = true;
        } else if (m.type === "error") {
          failure = `The answer was cut off: ${m.error.message}`;
        }
      });
      // Read the body chunk by chunk. (await res.text() would wait for the end.)
      const reader = res.body.getReader();
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        parser.push(value);
      }
      parser.end();
      if (!sawDone && !failure) failure = "The stream ended unexpectedly; the answer may be incomplete.";
    }
  } catch (e) {
    if (e.name === "AbortError") stopped = true;
    else failure = "Lost the connection to the gateway.";
  } finally {
    clearInterval(ticker);
    showStats();
    controller = null;
    bubble.classList.remove("streaming");
  }

  if (stopped) addNote(bubble, "(stopped)");
  if (failure) {
    if (!answer) bubble.remove();
    addMessage("error-box", failure);
  }
  if (answer) {
    // Keep partial answers too, so the conversation the model sees matches the screen.
    history.push(userMsg, { role: "assistant", content: answer });
  } else if (!ui.prompt.value) {
    ui.prompt.value = text;   // nothing came back: give the user their text back
  }
  setBusy(false);
  if (!apiKey) setReady(false);   // a 401 mid-conversation keeps the composer locked
}

// ---- wiring ---------------------------------------------------------------------------
ui.connect.addEventListener("submit", (e) => {
  e.preventDefault();
  const key = ui.key.value.trim();
  if (key) connect(key);
});

ui.composer.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = ui.prompt.value.trim();
  if (!text || controller || !apiKey) return;
  ui.prompt.value = "";
  send(text);
});

ui.prompt.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    ui.composer.requestSubmit();
  }
});

ui.stop.addEventListener("click", () => controller?.abort());

ui.clear.addEventListener("click", () => {
  history = [];
  ui.log.replaceChildren();
  ui.stats.textContent = "";
  ui.prompt.focus();
});

// Reconnect automatically after a reload if this tab already has a key.
const saved = loadKey();
if (saved) {
  ui.key.value = saved;
  connect(saved);
}
