import crypto from "node:crypto";
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const BAKE_PY = path.join(__dirname, "bake.py");

export function createBakeServer(options = {}) {
  const blenderBin = options.blenderBin ?? process.env.BLENDER_BIN ?? "blender";
  const cacheDir =
    options.cacheDir ?? process.env.CACHE_DIR ?? path.join(os.tmpdir(), "blend-bake-cache");
  const maxBytes = options.maxBytes ?? Number(process.env.MAX_UPLOAD_BYTES ?? 100 * 1024 * 1024);
  const corsOrigin = options.corsOrigin ?? process.env.CORS_ORIGIN ?? "*";

  fs.mkdirSync(cacheDir, { recursive: true });

  const inflight = new Map();

  function runBlenderBake(inBlendPath, outGlbPath) {
    return new Promise((resolve, reject) => {
      const proc = spawn(
        blenderBin,
        ["--background", "--factory-startup", "--python", BAKE_PY, "--", inBlendPath, outGlbPath],
        { stdio: ["ignore", "pipe", "pipe"] }
      );
      let stderr = "";
      proc.stderr.on("data", (d) => {
        stderr += d.toString();
      });
      proc.on("error", reject);
      proc.on("close", (code) => {
        if (code === 0 && fs.existsSync(outGlbPath)) {
          resolve();
        } else {
          reject(new Error(`Blender exited with code ${code}: ${stderr.slice(-500)}`));
        }
      });
    });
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
      res.end(JSON.stringify({ ok: true, blenderBin, cacheDir }));
      return;
    }

    if (req.method !== "POST" || !req.url?.startsWith("/bake")) {
      res.writeHead(404, { "Content-Type": "text/plain" });
      res.end("Not found");
      return;
    }

    try {
      const chunks = [];
      let total = 0;
      for await (const chunk of req) {
        total += chunk.length;
        if (total > maxBytes) {
          res.writeHead(413, { "Content-Type": "text/plain" });
          res.end("Payload exceeds MAX_UPLOAD_BYTES");
          return;
        }
        chunks.push(chunk);
      }
      const body = Buffer.concat(chunks);
      if (body.length < 12) {
        res.writeHead(400, { "Content-Type": "text/plain" });
        res.end("Invalid .blend payload");
        return;
      }

      const hash = crypto.createHash("sha256").update(body).digest("hex");
      const cachedGlb = path.join(cacheDir, `${hash}.glb`);

      if (fs.existsSync(cachedGlb)) {
        const glb = fs.readFileSync(cachedGlb);
        res.writeHead(200, {
          "Content-Type": "model/gltf-binary",
          "Content-Length": String(glb.length),
          "X-Bake-Cache": "HIT",
          "X-Blend-Sha256": hash,
        });
        res.end(glb);
        return;
      }

      let job = inflight.get(hash);
      if (!job) {
        const tmpBlend = path.join(cacheDir, `${hash}.${process.pid}.${Date.now()}.blend`);
        const tmpGlb = path.join(cacheDir, `${hash}.${process.pid}.${Date.now()}.glb`);
        job = (async () => {
          try {
            fs.writeFileSync(tmpBlend, body);
            await runBlenderBake(tmpBlend, tmpGlb);
            fs.renameSync(tmpGlb, cachedGlb);
          } finally {
            fs.rmSync(tmpBlend, { force: true });
            fs.rmSync(tmpGlb, { force: true });
            inflight.delete(hash);
          }
        })();
        inflight.set(hash, job);
      }

      await job;
      const glb = fs.readFileSync(cachedGlb);
      res.writeHead(200, {
        "Content-Type": "model/gltf-binary",
        "Content-Length": String(glb.length),
        "X-Bake-Cache": "MISS",
        "X-Blend-Sha256": hash,
      });
      res.end(glb);
    } catch (err) {
      res.writeHead(500, { "Content-Type": "text/plain" });
      res.end(err instanceof Error ? err.message : String(err));
    }
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const port = Number(process.env.PORT ?? 8787);
  const server = createBakeServer();
  server.listen(port, "0.0.0.0", () => {
    console.log(`[bake-http] listening on http://0.0.0.0:${port}/bake`);
  });
}
