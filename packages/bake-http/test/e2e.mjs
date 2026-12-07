import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

// Client side comes from the published package (build it first: npm --prefix ../blend-viewer run build)
import { HttpBakeProvider } from "../../blend-viewer/dist/bake-http.js";
import { createBakeServer } from "../worker/server.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "../../..");
const sampleBlend = path.join(rootDir, "fixtures/generated/06_modifiers_geonodes.blend");
const cacheDir = fs.mkdtempSync(path.join(os.tmpdir(), "blend-bake-e2e-"));

const server = createBakeServer({ cacheDir });
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const { port } = server.address();

try {
  const provider = new HttpBakeProvider({
    endpoint: `http://127.0.0.1:${port}/bake`,
    policy: "partial",
  });

  const fakeDiag = {
    blenderVersion: "4.0.2",
    fileFormatVersion: 0,
    compression: "none",
    fidelity: "partial",
    stats: { objects: 3, meshes: 1, triangles: 192, materials: 0, packedImages: 0, parseMs: 5 },
    unsupportedModifiers: [
      { objectName: "ProceduralCube", modifierName: "GeoNodesMod", modifierType: "NODES", stackIndex: 1 },
    ],
    unsupportedObjectTypes: [],
    unsupportedShaderNodes: [],
    missingExternalFiles: [],
    truncatedByBudget: false,
  };

  assert.equal(provider.shouldBake(fakeDiag), true);
  assert.equal(provider.shouldBake({ ...fakeDiag, fidelity: "full" }), false);

  const blendBytes = fs.readFileSync(sampleBlend);
  const ab = blendBytes.buffer.slice(
    blendBytes.byteOffset,
    blendBytes.byteOffset + blendBytes.byteLength
  );

  // First call: MISS -> invokes headless Blender 4.0.2 -> returns valid GLB
  const stages = [];
  const res1 = await provider.bake({
    source: ab,
    diagnostics: fakeDiag,
    onProgress: (stage) => stages.push(stage),
  });
  assert.equal(res1.format, "glb");
  assert.equal(provider.lastCacheStatus, "MISS");
  assert.ok(stages.length >= 3);
  const magic1 = new TextDecoder().decode(new Uint8Array(res1.data, 0, 4));
  assert.equal(magic1, "glTF");

  // Second call: HIT -> served instantly from SHA-256 disk cache
  const res2 = await provider.bake({ source: ab, diagnostics: fakeDiag });
  assert.equal(provider.lastCacheStatus, "HIT");
  assert.equal(res2.data.byteLength, res1.data.byteLength);

  console.log(
    `[PASS] @blend-viewer/bake-http E2E verified (GLB ${res1.data.byteLength} B, MISS -> HIT cache)`
  );
} finally {
  server.close();
  fs.rmSync(cacheDir, { recursive: true, force: true });
}
