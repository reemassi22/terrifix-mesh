// Real-browser check of the chat UI: drives the installed Google Chrome (headless)
// against the running stack, exactly as a person would use the chat page.
//
//   cd scripts/ui-test && npm ci && node ui_streaming.mjs [base_url] [api_key]
//
// What it proves that curl cannot: the *browser* renders the answer while it
// is being generated (sampled once per animation frame = what a human sees),
// a wrong key is shown to the user, and Stop really stops vLLM.
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync } from "node:fs";
import { chromium } from "playwright-core";

const portFromEnv = (() => {
  try { return readFileSync(new URL("../../.env", import.meta.url), "utf8").match(/^GATEWAY_PORT=(\d+)/m)?.[1]; }
  catch { return undefined; }
})();
const BASE = process.argv[2] || `http://127.0.0.1:${portFromEnv || 8080}`;
const KEY = process.argv[3] || process.env.MESH_API_KEY || "mesh-demo-7f3a9c";
const OUT = new URL("./out/", import.meta.url).pathname;
mkdirSync(OUT, { recursive: true });

let failed = false;
const pass = (m) => console.log(`PASS: ${m}`);
const fail = (m) => { console.log(`FAIL: ${m}`); failed = true; };
const check = (ok, m) => (ok ? pass(m) : fail(m));

// vLLM metrics, read inside its container (/metrics is open there).
//   running   - requests generating right now
//   completed - requests that FINISHED; a cancelled one does not count, so
//               "running 1 -> 0, completed unchanged" means it was stopped.
function vllmMetrics() {
  const out = execFileSync("docker", ["compose", "exec", "-T", "vllm", "curl", "-s", "localhost:8000/metrics"],
    { encoding: "utf8" });
  const value = (l) => Number(l.trim().split(/\s+/).pop());
  const lines = out.split("\n");
  const running = lines.filter((l) => l.startsWith("vllm:num_requests_running")).map(value);
  const completed = lines.filter((l) => l.startsWith("vllm:request_success_total")).map(value);
  return { running: Math.round(running.reduce((a, b) => a + b, 0)),
           completed: completed.reduce((a, b) => a + b, 0) };
}

const browser = await chromium.launch({ channel: "chrome", headless: true });

async function openPage() {
  const page = await browser.newPage({ viewport: { width: 1000, height: 760 } });
  const problems = [];
  page.on("pageerror", (e) => problems.push(`page error: ${e.message}`));
  page.on("console", (m) => { if (m.type() === "error") problems.push(`console: ${m.text()}`); });
  await page.goto(BASE);
  return { page, problems };
}

async function connect(page, key) {
  await page.fill("#key", key);
  await page.click("#connect button[type=submit]");
}

try {
  // ---- 1. Connect with the right key, stream an answer -------------------------------
  console.log(`== 1. Streaming in a real browser (${BASE})`);
  {
    const { page, problems } = await openPage();
    await connect(page, KEY);
    await page.waitForFunction(() => !document.querySelector("#prompt").disabled, null, { timeout: 10000 });
    const models = await page.$$eval("#model option", (os) => os.map((o) => o.value));
    console.log(`   models in dropdown: ${models.join(", ")}`);
    check(models.includes("mesh-small"), "key accepted, model list loaded via the gateway");

    // Record the answer's length on every animation frame (what is actually painted).
    await page.evaluate(() => {
      window.__frames = [];
      const t0 = performance.now();
      const sample = () => {
        const el = document.querySelector("#log .assistant:last-of-type");
        window.__frames.push([performance.now() - t0, el ? el.textContent.length : 0]);
        if (!window.__stopSampling) requestAnimationFrame(sample);
      };
      requestAnimationFrame(sample);
    });
    await page.fill("#prompt", "Count from one to twenty in words, separated by commas.");
    await page.press("#prompt", "Enter");
    await page.waitForSelector("#log .assistant:not(.streaming)", { timeout: 120000 });
    const frames = await page.evaluate(() => { window.__stopSampling = true; return window.__frames; });

    // Distinct lengths the user saw, and when they changed.
    const changes = [];
    for (let i = 1; i < frames.length; i++) if (frames[i][1] !== frames[i - 1][1]) changes.push(frames[i]);
    const grew = changes.filter(([, len]) => len > 0);
    const first = grew[0]?.[0] ?? NaN, last = grew.at(-1)?.[0] ?? NaN;
    const answer = await page.textContent("#log .assistant:last-of-type");
    const stats = await page.textContent("#stats");
    console.log(`   ${grew.length} visible updates across ${frames.length} frames, ` +
      `first text at ${(first / 1000).toFixed(2)}s, last at ${(last / 1000).toFixed(2)}s`);
    console.log(`   answer: ${JSON.stringify(answer.slice(0, 110))}…`);
    console.log(`   stats line: ${stats}`);
    check(grew.length >= 10 && last - first > 500,
      "text appeared progressively (buffered would be 1–2 updates at the end)");
    check(!answer.includes("�"), "no broken characters (U+FFFD) in the rendered answer");
    check(/first text after/.test(stats), "stats line shows time to first text");
    await page.screenshot({ path: `${OUT}1-streamed.png` });

    // A second turn: history is sent, the model can refer back.
    await page.fill("#prompt", "Now say only the last number you wrote.");
    await page.press("#prompt", "Enter");
    await page.waitForFunction(() => document.querySelectorAll("#log .assistant:not(.streaming)").length === 2,
      null, { timeout: 120000 });
    const second = await page.textContent("#log .assistant:last-of-type");
    console.log(`   second turn: ${JSON.stringify(second.slice(0, 80))}`);
    check(second.trim().length > 0, "second turn answered (conversation history sent)");

    // Context within a conversation: the page re-sends earlier turns (the model
    // itself is stateless). The scenario: state a fact, then ask about it.
    await page.click("#clear");
    await page.fill("#prompt", "I love apples.");
    await page.press("#prompt", "Enter");
    await page.waitForFunction(() => document.querySelectorAll("#log .assistant:not(.streaming)").length === 1,
      null, { timeout: 120000 });
    const sent = page.waitForRequest((r) => r.url().endsWith("/v1/chat/completions"));
    await page.fill("#prompt", "Which fruit do I love? Answer in one word.");
    await page.press("#prompt", "Enter");
    const body = JSON.parse((await sent).postData());
    await page.waitForFunction(() => document.querySelectorAll("#log .assistant:not(.streaming)").length === 2,
      null, { timeout: 120000 });
    const fruit = await page.textContent("#log .assistant:last-of-type");
    console.log(`   roles sent: ${body.messages.map((m) => m.role).join(",")}; answer: ${JSON.stringify(fruit.slice(0, 80))}`);
    check(body.messages.length === 3 && body.messages[0].content === "I love apples.",
      "second message carried the earlier turns (deterministic: the plumbing)");
    check(/apple/i.test(fruit), "model answered 'apple' from context (depends on the model too)");

    // A refresh starts a new conversation; only the key is kept for the tab.
    await page.reload();
    await page.waitForFunction(() => !document.querySelector("#prompt").disabled, null, { timeout: 10000 });
    pass("reload reconnects using the key saved in this tab's sessionStorage");
    const left = await page.$$eval("#log .msg", (els) => els.length);
    const sentAfter = page.waitForRequest((r) => r.url().endsWith("/v1/chat/completions"));
    await page.fill("#prompt", "Which fruit do I love?");
    await page.press("#prompt", "Enter");
    const after = JSON.parse((await sentAfter).postData()).messages.length;
    await page.waitForFunction(() => document.querySelectorAll("#log .assistant:not(.streaming)").length === 1,
      null, { timeout: 120000 });
    console.log(`   after reload: ${left} messages on screen, next request sent ${after} message(s)`);
    check(left === 0 && after === 1, "refresh clears the conversation (screen and what is sent)");
    check(problems.length === 0, `no console errors or CSP violations${problems.length ? ": " + problems.join(" | ") : ""}`);
    await page.close();
  }

  // ---- 2. Wrong key: the user is told, nothing else unlocks ----------------------------
  console.log("== 2. Wrong key is shown to the user");
  {
    const { page } = await openPage();
    await connect(page, "mesh-wrong-key");
    await page.waitForSelector("#status.error", { timeout: 10000 });
    const status = await page.textContent("#status");
    const locked = await page.$eval("#prompt", (el) => el.disabled);
    const stored = await page.evaluate(() => sessionStorage.getItem("terrifix-mesh-key"));
    console.log(`   status: ${status}`);
    check(/Key rejected: Incorrect API key provided/.test(status), "401 message from the gateway is displayed");
    check(locked, "chat stays locked without a valid key");
    check(stored === null, "rejected key is not stored");
    await page.screenshot({ path: `${OUT}2-wrong-key.png` });
    await page.close();
  }

  // ---- 3. Stop: closes the connection, vLLM stops generating -------------------------
  console.log("== 3. Stop button stops generation in vLLM");
  {
    const { page } = await openPage();
    await connect(page, KEY);
    await page.waitForFunction(() => !document.querySelector("#prompt").disabled, null, { timeout: 10000 });
    // A long, predictable answer (~80 s on CPU), so it cannot finish on its own.
    await page.fill("#prompt", "Count from 1 to 300, one number per line, digits only.");
    await page.press("#prompt", "Enter");
    await page.waitForFunction(() => (document.querySelector("#log .assistant")?.textContent.length || 0) > 20,
      null, { timeout: 60000 });
    await page.waitForTimeout(1000);
    const before = vllmMetrics();
    await page.click("#stop");
    await page.waitForSelector("#log .assistant:not(.streaming)");
    await page.waitForTimeout(1000);
    const after = vllmMetrics();
    const note = await page.textContent("#log .assistant .note");
    console.log(`   vLLM running: before Stop=${before.running}, 1s after=${after.running}; ` +
      `completed requests: ${before.completed} -> ${after.completed}; UI note: ${note}`);
    check(before.running === 1 && after.running === 0, "generation no longer running after Stop");
    check(after.completed === before.completed, "it was cancelled, not completed (success counter unchanged)");
    check(!(await page.$eval("#prompt", (el) => el.disabled)), "composer usable again after Stop");
    await page.screenshot({ path: `${OUT}3-stopped.png` });
    await page.close();
  }
} catch (e) {
  fail(`unexpected: ${e.message}`);
} finally {
  await browser.close();
}

console.log(`\nScreenshots: ${OUT}`);
console.log(failed ? "SOME CHECKS FAILED" : "ALL CHECKS PASSED");
process.exit(failed ? 1 : 0);
