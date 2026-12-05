import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { BlendWasmEngine, NoopBakeProvider, parseGlb } from "../dist/blend-viewer.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "../../..");
const wasmPath = path.join(rootDir, "packages/blend-viewer/wasm/blend_wasm.wasm");
const fixturesDir = path.join(rootDir, "fixtures/generated");

const wasmBytes = fs.readFileSync(wasmPath);
const engine = await BlendWasmEngine.instantiate(wasmBytes);

// 1. Verify Base-Only diagnostics on 06_modifiers_geonodes.blend
{
  const data = fs.readFileSync(path.join(fixturesDir, "06_modifiers_geonodes.blend"));
  const session = engine.load(data);
  const d = session.manifest.diagnostics;
  assert.equal(d.fidelity, "base-only");
  assert.equal(d.unsupportedModifiers.length, 2);
  assert.deepEqual(
    d.unsupportedModifiers.map((m) => m.modifierType),
    ["SUBSURF", "NODES"]
  );
  assert.equal(d.stats.triangles, 12);
  assert.ok(session.getGeometryArena().byteLength > 0);

  // Verify NoopBakeProvider default stub
  const noop = new NoopBakeProvider();
  assert.equal(noop.shouldBake(d), false);
  await assert.rejects(() => noop.bake({ source: data.buffer, diagnostics: d }));
  session.dispose();
}

// 2. Verify PBR packed PNG extraction on 05_pbr_packed_textures.blend
{
  const data = fs.readFileSync(path.join(fixturesDir, "05_pbr_packed_textures.blend"));
  const session = engine.load(data);
  assert.equal(session.manifest.diagnostics.fidelity, "full");
  assert.equal(session.manifest.materials.length, 2);
  assert.equal(session.manifest.packedImages.length, 1);
  const blob = session.getPackedImageBlob(0);
  assert.ok(blob !== null);
  const pngBytes = new Uint8Array(await blob.arrayBuffer());
  assert.deepEqual(Array.from(pngBytes.slice(0, 4)), [0x89, 0x50, 0x4e, 0x47]);
  session.dispose();
}

// 3. Verify partial fidelity diagnostics on 07_missing_texture_and_procedural_shader.blend
{
  const data = fs.readFileSync(
    path.join(fixturesDir, "07_missing_texture_and_procedural_shader.blend")
  );
  const session = engine.load(data);
  const d = session.manifest.diagnostics;
  assert.equal(d.fidelity, "partial");
  assert.ok(d.unsupportedShaderNodes.some((n) => n.nodeIdname === "ShaderNodeTexNoise"));
  assert.ok(d.missingExternalFiles.some((f) => f.includes("does_not_exist.png")));
  session.dispose();
}

// 4. Verify GLB hot-swap parser on Blender-exported reference GLBs
{
  const glbBuf = fs.readFileSync(
    path.join(fixturesDir, "11_showcase_mechanical_flange.ref.glb")
  );
  const ab = glbBuf.buffer.slice(glbBuf.byteOffset, glbBuf.byteOffset + glbBuf.byteLength);
  const parsed = parseGlb(ab);
  assert.equal(parsed.primitives.length, 9);
  assert.equal(parsed.materials.length, 3);
  const totalTris = parsed.primitives.reduce((acc, p) => acc + p.indices.length / 3, 0);
  assert.equal(totalTris, 2416);
}

// 5. Verify error handling on corrupted input
{
  assert.throws(() => engine.load(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8])));
}

console.log("All blend-viewer JS/WASM/GLB integration tests passed!");
