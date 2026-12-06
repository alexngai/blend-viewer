// Blender-free checks of the bake worker's limits, using a fake `blender` executable.
// Run: `npm run test:worker`. (test/e2e.mjs covers the real Blender path.)
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { createBakeServer } from "../worker/server.mjs";

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "bake-worker-test-"));
const logFile = path.join(tmp, "fake-log.jsonl");

// Fake Blender: behaves according to a keyword in the uploaded file and logs each run.
// It can't receive the log path via env (the worker strips env), so it's baked into the script.
const fakeBlender = path.join(tmp, "fake-blender.mjs");
fs.writeFileSync(
  fakeBlender,
  `#!/usr/bin/env node
import fs from "node:fs";
const [inPath, outPath] = process.argv.slice(process.argv.indexOf("--") + 1);
const input = fs.readFileSync(inPath, "latin1");
const log = (o) => fs.appendFileSync(${JSON.stringify(logFile)}, JSON.stringify(o) + "\\n");
log({ ev: "start", pid: process.pid, t: Date.now(), args: process.argv.slice(2), env: Object.keys(process.env), cwd: process.cwd() });
if (input.includes("SLEEP")) setInterval(() => {}, 1000);
else if (input.includes("FAIL")) { process.stderr.write("Traceback: /srv/SECRET-PATH/thing.py\\n"); process.exit(1); }
else {
  if (input.includes("CHATTY")) process.stdout.write("x".repeat(1 << 20)); // > pipe buffer
  if (input.includes("SLOW")) await new Promise((r) => setTimeout(r, 300));
  fs.writeFileSync(outPath, Buffer.concat([Buffer.from("glTF"), Buffer.alloc(input.includes("BIG") ? 4000 : 60)]));
  log({ ev: "end", pid: process.pid, t: Date.now() });
}
`,
  { mode: 0o755 }
);
const readLog = () =>
  fs.existsSync(logFile)
    ? fs.readFileSync(logFile, "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l))
    : [];
const blend = (tag) => Buffer.from(`BLENDER-v300 ${tag} ${Math.random()}`.padEnd(64, "."));

async function withServer(opts, fn) {
  const cacheDir = fs.mkdtempSync(path.join(tmp, "cache-"));
  const server = createBakeServer({ blenderBin: fakeBlender, cacheDir, ...opts });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const url = `http://127.0.0.1:${server.address().port}`;
  const post = (body, headers = {}) =>
    fetch(`${url}/bake`, { method: "POST", body, headers }).then(async (r) => ({
      status: r.status,
      cache: r.headers.get("x-bake-cache"),
      text: r.headers.get("content-type")?.startsWith("text/") ? await r.text() : "",
    }));
  try {
    await fn({ url, post, cacheDir });
    // No job dir outlives its request
    assert.deepEqual(fs.readdirSync(cacheDir).filter((f) => f.startsWith(".job-")), []);
  } finally {
    server.close();
  }
}

process.env.SECRET_FOR_TEST = "do-not-leak";
try {
  await withServer({}, async ({ url, post }) => {
    const health = await (await fetch(`${url}/healthz`)).json();
    assert.deepEqual(health, { ok: true }); // no paths

    // Not a .blend: rejected without spawning Blender
    assert.equal((await post("definitely not a blend file")).status, 400);
    assert.equal(readLog().length, 0);

    // Normal bake: MISS then HIT; Blender gets auto-exec off and a stripped env
    const body = blend("OK");
    assert.deepEqual([(await post(body)).status, (await post(body)).cache], [200, "HIT"]);
    const [start] = readLog();
    assert.ok(start.args.includes("--disable-autoexec"), String(start.args));
    assert.ok(start.args.join(" ").includes("--python-exit-code 1"));
    assert.deepEqual(start.env.filter((k) => !["PATH", "HOME", "TMPDIR"].includes(k) && !k.startsWith("__CF")), []);
    assert.match(path.basename(start.cwd), /^\.job-/); // ran inside its throwaway job dir

    // A file that makes Blender print a lot no longer hangs (stdout was an unread pipe)
    assert.equal((await post(blend("CHATTY"))).status, 200);

    // Failure: generic message, no server details
    const fail = await post(blend("FAIL"));
    assert.equal(fail.status, 422);
    assert.ok(!fail.text.includes("SECRET"), fail.text);

    // Identical concurrent uploads share one Blender run
    const before = readLog().filter((e) => e.ev === "start").length;
    const same = blend("SLOW");
    const both = await Promise.all([post(same), post(same)]);
    assert.deepEqual(both.map((r) => r.status), [200, 200]);
    assert.equal(readLog().filter((e) => e.ev === "start").length, before + 1);
  });

  // Size limits
  await withServer({ maxBytes: 1024, maxGlbBytes: 1000 }, async ({ post }) => {
    assert.equal((await post(Buffer.concat([blend("OK"), Buffer.alloc(2048)]))).status, 413);
    assert.equal((await post(blend("BIG"))).status, 422);
  });

  // Auth
  await withServer({ token: "s3cret" }, async ({ post }) => {
    assert.equal((await post(blend("OK"))).status, 401);
    assert.equal((await post(blend("OK"), { Authorization: "Bearer nope" })).status, 401);
    assert.equal((await post(blend("OK"), { Authorization: "Bearer s3cret" })).status, 200);
  });

  // Timeout kills Blender and frees the hash for a retry
  await withServer({ timeoutMs: 300 }, async ({ post }) => {
    const t0 = Date.now();
    assert.equal((await post(blend("SLEEP"))).status, 504);
    assert.ok(Date.now() - t0 < 3000);
    const sleeper = readLog().findLast((e) => e.ev === "start");
    assert.throws(() => process.kill(sleeper.pid, 0), { code: "ESRCH" });
  });

  // Concurrency cap: 1 running + 1 queued, the third is turned away; runs never overlap
  await withServer({ maxConcurrent: 1, maxQueue: 1 }, async ({ post }) => {
    const from = readLog().length;
    const results = await Promise.all([post(blend("SLOW")), post(blend("SLOW")), post(blend("SLOW"))]);
    assert.deepEqual(results.map((r) => r.status).sort(), [200, 200, 503]);
    const runs = readLog().slice(from);
    const spans = runs.filter((e) => e.ev === "start").map((s) => [s.t, runs.find((e) => e.ev === "end" && e.pid === s.pid).t]);
    spans.sort((a, b) => a[0] - b[0]);
    assert.equal(spans.length, 2);
    assert.ok(spans[1][0] >= spans[0][1], `overlap: ${JSON.stringify(spans)}`);
  });

  // Cache stays under CACHE_MAX_BYTES, dropping the least recently used
  await withServer({ cacheMaxBytes: 64 * 3 }, async ({ post, cacheDir }) => {
    for (let i = 0; i < 5; i++) assert.equal((await post(blend("OK"))).status, 200);
    const glbs = fs.readdirSync(cacheDir).filter((f) => f.endsWith(".glb"));
    assert.equal(glbs.length, 3);
  });

  console.log("[PASS] bake worker limits verified (fake Blender)");
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}
