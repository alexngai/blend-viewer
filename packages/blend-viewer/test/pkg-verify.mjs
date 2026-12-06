import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const pkgDir = path.resolve(__dirname, "..");

// 1. Verify required publish artifacts exist
for (const rel of [
  "wasm/blend_wasm.wasm",
  "dist/blend-viewer.js",
  "dist/engine.js",
  "dist/bake-http.js",
  "dist/index.d.ts",
  "dist/engine.d.ts",
  "dist/bake-http.d.ts",
  "README.md",
  "LICENSE-MIT",
  "LICENSE-APACHE",
]) {
  const full = path.join(pkgDir, rel);
  assert.ok(fs.existsSync(full), `Missing required publish artifact: ${rel}`);
}

// 2. Verify zero-import WASM binary instantiates cleanly
const wasmBytes = fs.readFileSync(path.join(pkgDir, "wasm/blend_wasm.wasm"));
const mod = new WebAssembly.Module(wasmBytes);
assert.equal(WebAssembly.Module.imports(mod).length, 0, "Expected 0 WASM imports");

// 3. Verify subpath exports (`blend-viewer`, `blend-viewer/engine`, `blend-viewer/bake-http`)
const mainMod = await import("../dist/blend-viewer.js");
assert.equal(typeof mainMod.BlendViewerElement, "function");
assert.equal(typeof mainMod.registerBlendViewer, "function");
assert.equal(typeof mainMod.BlendWasmEngine.instantiate, "function");

const engineMod = await import("../dist/engine.js");
assert.ok(engineMod.DEFAULT_WASM_URL instanceof URL);
assert.ok(engineMod.DEFAULT_WASM_URL.href.endsWith("/wasm/blend_wasm.wasm"));

const engine = await engineMod.BlendWasmEngine.instantiate(wasmBytes);
assert.throws(() => engine.load(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8])));

const bakeMod = await import("../dist/bake-http.js");
const provider = new bakeMod.HttpBakeProvider({ endpoint: "https://bake.example.com/bake" });
assert.equal(provider.shouldBake({ fidelity: "full" }), false);
assert.equal(provider.shouldBake({ fidelity: "partial" }), true);

console.log("Package publish verification passed (WASM + ESM bundles + types + licenses verified).");
