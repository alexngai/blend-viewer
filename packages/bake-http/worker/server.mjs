import crypto from "node:crypto";
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const BAKE_PY = path.join(__dirname, "bake.py");

// Uncompressed .blend, gzip, zstd: anything else is rejected before Blender ever sees it.
const MAGICS = [Buffer.from("BLENDER"), Buffer.from([0x1f, 0x8b]), Buffer.from([0x28, 0xb5, 0x2f, 0xfd])];

const httpError = (status, message) => Object.assign(new Error(message), { status });
const sha256 = (s) => crypto.createHash("sha256").update(s).digest();
const envNum = (name, fallback) => (process.env[name] ? Number(process.env[name]) : fallback);

/**
 * Stateless `.blend` -> `.glb` bake server. Every limit below can be set via `options` or env.
 * Uploaded files are untrusted: Blender runs with auto-exec off, a stripped env, its own temp
 * dir, a wall-clock timeout and a concurrency cap. Run it in its own container (see Dockerfile).
 */
export function createBakeServer(options = {}) {
  const blenderBin = options.blenderBin ?? process.env.BLENDER_BIN ?? "blender";
  const cacheDir =
    options.cacheDir ?? process.env.CACHE_DIR ?? path.join(os.tmpdir(), "blend-bake-cache");
  const maxBytes = options.maxBytes ?? envNum("MAX_UPLOAD_BYTES", 100 * 1024 * 1024);
  const maxGlbBytes = options.maxGlbBytes ?? envNum("MAX_GLB_BYTES", 256 * 1024 * 1024);
  const cacheMaxBytes = options.cacheMaxBytes ?? envNum("CACHE_MAX_BYTES", 2 * 1024 ** 3);
  const timeoutMs = options.timeoutMs ?? envNum("BAKE_TIMEOUT_MS", 120_000);
  const maxConcurrent = options.maxConcurrent ?? envNum("MAX_CONCURRENT_BAKES", 2);
  const maxQueue = options.maxQueue ?? envNum("MAX_QUEUED_BAKES", 16);
  const token = options.token ?? process.env.BAKE_TOKEN ?? "";
  const corsOrigin = options.corsOrigin ?? process.env.CORS_ORIGIN ?? "*";

  fs.mkdirSync(cacheDir, { recursive: true });
  const inflight = new Map();

  // --- concurrency: at most `maxConcurrent` Blenders, `maxQueue` waiting, the rest get 503 ---
  let running = 0;
  const waiting = [];
  async function withSlot(fn) {
    if (running < maxConcurrent) running++;
    else if (waiting.length >= maxQueue) throw httpError(503, "Bake queue full, retry later");
    else await new Promise((resolve) => waiting.push(resolve)); // slot handed over on release
    try {
      return await fn();
    } finally {
      const next = waiting.shift();
      if (next) next();
      else running--;
    }
  }

  function runBlender(dir) {
    return new Promise((resolve, reject) => {
      const proc = spawn(
        blenderBin,
        [
          "--background",
          "--factory-startup",
          "--disable-autoexec", // never run Python embedded in the upload (drivers, text blocks)
          "--python-exit-code", "1",
          "--python", BAKE_PY,
          "--", "in.blend", "out.glb",
        ],
        {
          cwd: dir,
          // Not the server's env (it may hold BAKE_TOKEN or cloud credentials), and no user
          // config/add-ons: HOME and TMPDIR point at the throwaway job dir.
          env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: dir, TMPDIR: dir },
          // stdout must not be an unread pipe: Blender blocks once ~64 KiB of log fills it.
          stdio: ["ignore", "ignore", "pipe"],
        }
      );
      let stderr = "";
      proc.stderr.on("data", (d) => {
        stderr = (stderr + d).slice(-4000);
      });
      let timedOut = false;
      const timer = setTimeout(() => {
        timedOut = true;
        proc.kill("SIGKILL");
      }, timeoutMs);
      proc.on("error", (err) => {
        clearTimeout(timer);
        reject(err);
      });
      proc.on("close", (code, signal) => {
        clearTimeout(timer);
        if (timedOut) return reject(httpError(504, "Bake timed out"));
        if (code === 0 && fs.existsSync(path.join(dir, "out.glb"))) return resolve();
        // Details stay in the server log: they contain server paths and Blender internals.
        console.error(`[bake-http] Blender failed (${code ?? signal}): ${stderr}`);
        reject(httpError(422, "Blender could not convert this file"));
      });
    });
  }

  /** Bakes `dir/in.blend`, stores the GLB under its content hash, and always removes `dir`. */
  async function bake(hash, dir) {
    try {
      await withSlot(() => runBlender(dir));
      const out = path.join(dir, "out.glb");
      if (fs.statSync(out).size > maxGlbBytes) throw httpError(422, "Baked GLB exceeds MAX_GLB_BYTES");
      const glb = fs.readFileSync(out);
      fs.renameSync(out, path.join(cacheDir, `${hash}.glb`));
      evictCache();
      return glb;
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }

  // ponytail: O(files) directory scan per new bake; fine for thousands of entries, use an
  // index (or a size-capped volume) if the cache grows past that.
  function evictCache() {
    const files = fs
      .readdirSync(cacheDir)
      .filter((f) => f.endsWith(".glb"))
      .map((f) => {
        const p = path.join(cacheDir, f);
        const st = fs.statSync(p);
        return { p, size: st.size, mtime: st.mtimeMs };
      })
      .sort((a, b) => a.mtime - b.mtime);
    let total = files.reduce((n, f) => n + f.size, 0);
    for (const f of files) {
      if (total <= cacheMaxBytes) break;
      fs.rmSync(f.p, { force: true });
      total -= f.size;
    }
  }

  function readCache(hash) {
    const p = path.join(cacheDir, `${hash}.glb`);
    try {
      const glb = fs.readFileSync(p);
      const now = new Date();
      fs.utimesSync(p, now, now); // recently used survives eviction longest
      return glb;
    } catch {
      return null;
    }
  }

  /** Streams the body to `dir/in.blend` (never fully in memory), hashing and size-checking it. */
  async function receive(req, dir) {
    const hash = crypto.createHash("sha256");
    let total = 0;
    let head = Buffer.alloc(0);
    await pipeline(
      req,
      async function* (src) {
        for await (const chunk of src) {
          total += chunk.length;
          if (total > maxBytes) throw httpError(413, "Payload exceeds MAX_UPLOAD_BYTES");
          if (head.length < 8) head = Buffer.concat([head, chunk]).subarray(0, 8);
          hash.update(chunk);
          yield chunk;
        }
      },
      fs.createWriteStream(path.join(dir, "in.blend"), { flags: "wx" })
    );
    if (total < 12 || !MAGICS.some((m) => head.subarray(0, m.length).equals(m))) {
      throw httpError(400, "Not a .blend file");
    }
    return hash.digest("hex");
  }

  function authorized(req) {
    if (!token) return true;
    // Hash both sides so the comparison is constant-time regardless of length.
    return crypto.timingSafeEqual(sha256(req.headers.authorization ?? ""), sha256(`Bearer ${token}`));
  }

  function sendGlb(res, glb, hash, cache) {
    res.writeHead(200, {
      "Content-Type": "model/gltf-binary",
      "Content-Length": String(glb.length),
      "X-Bake-Cache": cache,
      "X-Blend-Sha256": hash,
    });
    res.end(glb);
  }

  function sendError(res, status, message) {
    if (res.headersSent) return res.destroy();
    // Close the connection: the client may still be sending a body we won't read.
    res.writeHead(status, { "Content-Type": "text/plain", Connection: "close" });
    res.end(message);
  }

  return http.createServer(async (req, res) => {
    res.setHeader("Access-Control-Allow-Origin", corsOrigin);
    res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.setHeader("Access-Control-Allow-Headers", "Content-Type, Accept, X-Blend-Sha256, Authorization");
    res.setHeader("Access-Control-Expose-Headers", "X-Bake-Cache, X-Blend-Sha256");

    if (req.method === "OPTIONS") {
      res.writeHead(204);
      res.end();
      return;
    }
    if (req.method === "GET" && req.url === "/healthz") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true }));
      return;
    }
    if (req.method !== "POST" || !req.url?.startsWith("/bake")) {
      return sendError(res, 404, "Not found");
    }
    if (!authorized(req)) return sendError(res, 401, "Unauthorized");
    if (Number(req.headers["content-length"]) > maxBytes) {
      return sendError(res, 413, "Payload exceeds MAX_UPLOAD_BYTES");
    }

    let dir = null;
    let handedOff = false;
    try {
      // Each upload gets a private job dir inside cacheDir (same filesystem, so rename works).
      dir = fs.mkdtempSync(path.join(cacheDir, ".job-"));
      const hash = await receive(req, dir);
      const cached = readCache(hash);
      if (cached) return sendGlb(res, cached, hash, "HIT");

      let job = inflight.get(hash);
      if (!job) {
        job = bake(hash, dir);
        handedOff = true;
        inflight.set(hash, job);
        job.then(
          () => inflight.delete(hash),
          () => inflight.delete(hash)
        );
      }
      sendGlb(res, await job, hash, "MISS");
    } catch (err) {
      if (!err.status) console.error("[bake-http]", err);
      sendError(res, err.status ?? 500, err.status ? err.message : "Internal error");
    } finally {
      if (dir && !handedOff) fs.rmSync(dir, { recursive: true, force: true });
    }
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const port = Number(process.env.PORT ?? 8787);
  const host = process.env.HOST ?? "0.0.0.0";
  if (!process.env.BAKE_TOKEN) {
    console.warn("[bake-http] BAKE_TOKEN is not set: anyone who can reach this port can run bakes");
  }
  createBakeServer().listen(port, host, () => {
    console.log(`[bake-http] listening on http://${host}:${port}/bake`);
  });
}
