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

// 1. Verify graceful stack stop on 06_modifiers_geonodes.blend (Subsurf(2) runs -> 192 tris, stops at GeoNodes #1)
{
  const data = fs.readFileSync(path.join(fixturesDir, "06_modifiers_geonodes.blend"));
  const session = engine.load(data);
  const d = session.manifest.diagnostics;
  assert.equal(d.fidelity, "partial");
  assert.equal(d.stats.triangles, 192);
  assert.equal(d.unsupportedModifiers.length, 1);
  assert.equal(d.unsupportedModifiers[0].modifierType, "NODES");
  assert.equal(d.unsupportedModifiers[0].stackIndex, 1);

  const noop = new NoopBakeProvider();
  assert.equal(noop.shouldBake(d), false);
  await assert.rejects(() => noop.bake({ source: data.buffer, diagnostics: d }));
  session.dispose();
}

// 2. Verify M3 graceful stack stop on 20_m3_mod_stack_graceful_stop.blend
//    Mirror(X) + Subsurf(1) -> 96 tris, stops at GeoNodes(#2) and skips AfterStopSolidify(#3)
{
  const data = fs.readFileSync(path.join(fixturesDir, "20_m3_mod_stack_graceful_stop.blend"));
  const session = engine.load(data);
  const d = session.manifest.diagnostics;
  assert.equal(d.fidelity, "partial");
  assert.equal(d.stats.triangles, 96);
  assert.deepEqual(
    d.unsupportedModifiers.map((m) => [m.modifierType, m.stackIndex]),
    [
      ["NODES", 2],
      ["SOLIDIFY", 3],
    ]
  );
  session.dispose();
}

// 3. Verify M3 Collection Instances, Curves/Text, and all 5 modifiers in WASM
for (const [file, expectedTris] of [
  ["13_m3_collection_instances.blend", 1956],
  ["15_m3_mod_mirror.blend", 48],
  ["16_m3_mod_array.blend", 48],
  ["17_m3_mod_solidify.blend", 224],
  ["18_m3_mod_subsurf.blend", 240],
  ["19_m3_mod_bevel.blend", 108],
]) {
  const data = fs.readFileSync(path.join(fixturesDir, file));
  const session = engine.load(data);
  assert.equal(session.manifest.diagnostics.fidelity, "full", `${file} fidelity`);
  assert.equal(session.manifest.diagnostics.stats.triangles, expectedTris, `${file} tris`);
  session.dispose();
}

// 4. Verify M3 Curves & 3D Text in WASM
{
  const data = fs.readFileSync(path.join(fixturesDir, "14_m3_curves_and_text.blend"));
  const session = engine.load(data);
  assert.equal(session.manifest.diagnostics.fidelity, "full");
  assert.ok(session.manifest.drawCalls.length >= 4);
  assert.ok(session.manifest.diagnostics.stats.triangles >= 500);
  session.dispose();
}

// 5. Verify PBR packed PNG extraction on 05_pbr_packed_textures.blend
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

// 6. Verify GLB hot-swap parser on Blender-exported reference GLBs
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

// 7. Verify error handling on corrupted input
{
  assert.throws(() => engine.load(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8])));
}

console.log("All M0-M3 blend-viewer JS/WASM/GLB integration tests passed!");
