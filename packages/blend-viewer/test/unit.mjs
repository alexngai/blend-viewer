// Blender-free unit checks for the parsers that read untrusted bytes, plus the WASM bridge.
// Run after `npm run build` (needs dist/ and wasm/): `npm run test:unit`.
import assert from "node:assert/strict";
import fs from "node:fs";

import {
  BlendWasmEngine,
  decodeRadianceHdr,
  evaluateDriverExpression as expr,
  isGlb,
  loadGlb,
  parseGlb,
} from "../dist/engine.js";

// --- Driver expressions -------------------------------------------------------------------
assert.equal(expr("sin(pi/2) * 2", {}), 2);
assert.equal(expr("var * 3 + 1", { var: 2 }), 7);
// Object.prototype members are not functions here (used to throw TypeError)
for (const e of ["valueOf(1)", "hasOwnProperty(1)", "toString(2)", "__proto__(1)", "constructor(1)"]) {
  assert.equal(expr(e, {}), 0, e);
}
// Pathological chains return 0 instead of overflowing the stack
assert.equal(expr("-".repeat(200_000) + "1", {}), 0);
assert.equal(expr("1**".repeat(300) + "2", {}), 1);
assert.equal(expr("-".repeat(1000) + "1", {}), 1);

// --- Radiance .hdr ------------------------------------------------------------------------
const hdr = (res, pixels) =>
  new Uint8Array([...new TextEncoder().encode(`#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n${res}\n`), ...pixels]);
// Tiny file claiming 4096x8192 is refused before allocating ~850 MiB
assert.equal(decodeRadianceHdr(hdr("-Y 4096 +X 8192", [2, 2, 32, 0])), null);
// e=136 makes each value equal its red byte; stored rows are [1,2] then [3,4]
const px = [1, 0, 0, 136, 2, 0, 0, 136, 3, 0, 0, 136, 4, 0, 0, 136];
const reds = (img) => [0, 1, 2, 3].map((i) => img.data[i * 4]);
assert.deepEqual(reds(decodeRadianceHdr(hdr("-Y 2 +X 2", px))), [1, 2, 3, 4]);
assert.deepEqual(reds(decodeRadianceHdr(hdr("+Y 2 +X 2", px))), [3, 4, 1, 2]); // bottom-up
assert.deepEqual(reds(decodeRadianceHdr(hdr("-Y 2 -X 2", px))), [2, 1, 4, 3]); // right-to-left

// --- GLB ----------------------------------------------------------------------------------
function glb(json, bin) {
  const js = new TextEncoder().encode(JSON.stringify(json));
  const jl = (js.length + 3) & ~3;
  const bl = (bin.length + 3) & ~3;
  const buf = new ArrayBuffer(28 + jl + bl);
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);
  dv.setUint32(0, 0x46546c67, true);
  dv.setUint32(4, 2, true);
  dv.setUint32(8, buf.byteLength, true);
  dv.setUint32(12, jl, true);
  dv.setUint32(16, 0x4e4f534a, true);
  u8.fill(0x20, 20, 20 + jl);
  u8.set(js, 20);
  dv.setUint32(20 + jl, bl, true);
  dv.setUint32(24 + jl, 0x004e4942, true);
  u8.set(bin, 28 + jl);
  return buf;
}
const tri = new Uint8Array(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]).buffer);
const scene = (nodes, count = 3) => ({
  scenes: [{ nodes: [0] }],
  nodes,
  meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
  accessors: [{ bufferView: 0, componentType: 5126, count, type: "VEC3" }],
  bufferViews: [{ buffer: 0, byteLength: 36 }],
});
assert.equal(parseGlb(glb(scene([{ mesh: 0 }]), tri)).primitives.length, 1);
// A node that is its own child used to recurse until the stack overflowed
assert.equal(parseGlb(glb(scene([{ mesh: 0, children: [0] }]), tri)).primitives.length, 1);
// 40 levels of [i+1, i+1] children used to mean 2^40 visits
const dag = Array.from({ length: 40 }, (_, i) => ({ mesh: 0, children: i < 39 ? [i + 1, i + 1] : [] }));
assert.equal(parseGlb(glb(scene(dag), tri)).primitives.length, 40);
// An accessor count larger than the BIN chunk is refused before allocating
assert.throws(() => parseGlb(glb(scene([{ mesh: 0 }], 1e9), tri)), /out of range/);

// --- glTF sessions (loadGlb) -----------------------------------------------------------------
// One triangle drawn by 3 EXT_mesh_gpu_instancing instances; the third sits at glTF (0, 2, -3).
const instBin = new Uint8Array([...tri, ...new Uint8Array(new Float32Array([0, 0, 0, 1, 0, 0, 0, 2, -3]).buffer)]);
const instScene = (extra = {}) => ({
  ...scene([
    {
      name: "Members",
      mesh: 0,
      extras: { id: "m-1", n: 2, nested: { a: 1 }, long: "x".repeat(5000) },
      extensions: { EXT_mesh_gpu_instancing: { attributes: { TRANSLATION: 1 } } },
    },
  ]),
  accessors: [
    { bufferView: 0, componentType: 5126, count: 3, type: "VEC3" },
    { bufferView: 1, componentType: 5126, count: 3, type: "VEC3" },
  ],
  bufferViews: [{ buffer: 0, byteLength: 36 }, { buffer: 0, byteOffset: 36, byteLength: 36 }],
  extensionsUsed: ["EXT_mesh_gpu_instancing", "KHR_materials_variants"],
  ...extra,
});
const instGlb = new Uint8Array(glb(instScene(), instBin));
assert.ok(isGlb(instGlb));
assert.ok(!isGlb(new TextEncoder().encode("BLENDER-v300")));
{
  const m = loadGlb(instGlb).manifest;
  assert.equal(m.objects.length, 4);
  assert.equal(m.objects[0].kind, "EMPTY"); // the instancing node draws through its instances
  assert.deepEqual(m.objects.slice(1).map((o) => o.name), ["Members[0]", "Members[1]", "Members[2]"]);
  assert.equal(m.drawCalls.length, 3);
  assert.equal(new Set(m.drawCalls.map((d) => d.primitive.posOffset)).size, 1); // one shared geometry
  // Z-up API: Blender (x, y, z) = glTF (x, -z, y)
  assert.deepEqual(m.objects[3].restMatrixZup.slice(12, 15), [0, 3, 2]);
  assert.deepEqual(m.objects[3].transform.location, [0, 3, 2]);
  // Extras as properties on every instance: nested objects left out, oversize strings skipped
  assert.deepEqual(m.objects[2].properties, { id: "m-1", n: 2 });
  assert.equal(m.diagnostics.skippedCustomProperties, 1);
  assert.deepEqual(m.diagnostics.unsupportedExtensions, ["KHR_materials_variants"]);
  assert.equal(m.diagnostics.fidelity, "partial");
  assert.deepEqual(m.rootCollection.children[0].objectIndices, [1, 2, 3]);
}
// Untrusted-input limits: triangle budget and unpacked size truncate instead of throwing
for (const opts of [{ maxTriangles: 0 }, { maxDecompressedBytes: 16 }]) {
  const m = loadGlb(instGlb, opts).manifest;
  assert.equal(m.drawCalls.length, 0);
  assert.ok(m.diagnostics.truncatedByBudget);
}
// Drawn triangles are capped at 8x the budget: 9 nodes share a 1-triangle mesh, budget 1
const nine = Array.from({ length: 9 }, (_, i) => ({ mesh: 0, children: i === 0 ? [1, 2, 3, 4, 5, 6, 7, 8] : [] }));
const capped = loadGlb(new Uint8Array(glb(scene(nine), tri)), { maxTriangles: 1 }).manifest;
assert.equal(capped.drawCalls.length, 8);
assert.ok(capped.diagnostics.truncatedByBudget);
assert.throws(
  () => loadGlb(new Uint8Array(glb(instScene({ extensionsRequired: ["KHR_draco_mesh_compression"] }), instBin))),
  /KHR_draco_mesh_compression/
);
// Out-of-range indices, oversize accessors and cycles
const badIdx = instScene();
badIdx.meshes[0].primitives[0].indices = 2;
badIdx.accessors.push({ bufferView: 2, componentType: 5121, count: 3, type: "SCALAR" });
badIdx.bufferViews.push({ buffer: 0, byteOffset: 72, byteLength: 3 });
assert.throws(() => loadGlb(new Uint8Array(glb(badIdx, new Uint8Array([...instBin, 0, 1, 9])))), /index out of range/);
// A count larger than the BIN chunk: over budget it is refused unread; with room it fails the bounds check
const huge = new Uint8Array(glb(scene([{ mesh: 0 }], 1e9), tri));
assert.ok(loadGlb(huge).manifest.diagnostics.truncatedByBudget);
assert.throws(() => loadGlb(huge, { maxTriangles: 1e12, maxDecompressedBytes: 1e15 }), /out of range/);
assert.equal(loadGlb(new Uint8Array(glb(scene([{ mesh: 0, children: [0] }]), tri))).manifest.objects.length, 1);
assert.equal(loadGlb(new Uint8Array(glb(scene(dag), tri))).manifest.objects.length, 40);

// Many primitives (and instancing nodes) over one big accessor: over-budget work is refused from
// the declared counts, before reading (this took seconds when each re-read the accessor)
{
  const V = 87381; // ~1 MiB of VEC3 floats
  const big = {
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: Array.from({ length: 2000 }, () => ({ attributes: { POSITION: 0 } })) }],
    accessors: [{ bufferView: 0, componentType: 5126, count: V, type: "VEC3" }],
    bufferViews: [{ buffer: 0, byteLength: V * 12 }],
  };
  const t0 = performance.now();
  const m = loadGlb(new Uint8Array(glb(big, new Uint8Array(V * 12))), { maxDecompressedBytes: 16 << 20 }).manifest;
  assert.ok(m.diagnostics.truncatedByBudget && m.drawCalls.length < 10);
  assert.ok(performance.now() - t0 < 1500, `took ${performance.now() - t0} ms`);
}
{
  // node.matrix: 90 degrees about glTF Y, scale 2, at (5, 6, 7); a camera; custom-only instancing;
  // a "__proto__" extra; ignored texture maps
  const j = instScene();
  j.nodes = [
    { children: [1, 2, 3] },
    { mesh: 0, matrix: [0, 0, -2, 0, 0, 2, 0, 0, 2, 0, 0, 0, 5, 6, 7, 1] },
    { camera: 0 },
    { mesh: 0, extras: JSON.parse('{"__proto__": 1, "id": "x"}'), extensions: { EXT_mesh_gpu_instancing: { attributes: { _ID: 1 } } } },
  ];
  j.cameras = [{ type: "perspective", perspective: { yfov: 0, znear: 0.1 } }];
  j.materials = [{ pbrMetallicRoughness: { metallicRoughnessTexture: { index: 0 } } }];
  j.meshes[0].primitives[0].material = 0;
  const m = loadGlb(new Uint8Array(glb(j, instBin))).manifest;
  const t = m.objects[1].transform;
  assert.deepEqual(t.location, [5, -7, 6]);
  assert.deepEqual(t.scale, [2, 2, 2]);
  assert.deepEqual(t.rotationQuaternion.map((v) => +v.toFixed(4)), [0.7071, 0, 0, 0.7071]); // about Blender Z
  // A glTF camera with no rotation looks down glTF -Z, which is Blender +Y (as the importer does)
  const cam = m.objects[2].restMatrixZup;
  assert.deepEqual([-cam[8], -cam[9], -cam[10]].map((v) => +v.toFixed(4) || 0), [0, 1, 0]);
  assert.ok(Number.isFinite(m.cameras[0].lensMm));
  assert.equal(m.objects.filter((o) => o.name.startsWith("Node_3[")).length, 3); // count from _ID
  assert.deepEqual(Object.keys(m.objects[4].properties), ["__proto__", "id"]);
  assert.equal(Object.getPrototypeOf(m.objects[4].properties), Object.prototype);
  assert.deepEqual(m.diagnostics.unsupportedShaderNodes, [{ materialName: "Material_0", nodeIdname: "metallicRoughnessTexture" }]);
}
// Instances are charged for their properties like separate objects: 1,000 instances of a 4 KB
// string stop at the 4 MiB budget
{
  const T = 2000;
  const bin = new Uint8Array(36 + T * 12);
  bin.set(tri);
  const j = {
    ...scene([{ mesh: 0, extras: { big: "x".repeat(4000) }, extensions: { EXT_mesh_gpu_instancing: { attributes: { TRANSLATION: 1 } } } }]),
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: "VEC3" },
      { bufferView: 1, componentType: 5126, count: T, type: "VEC3" },
    ],
    bufferViews: [{ buffer: 0, byteLength: 36 }, { buffer: 0, byteOffset: 36, byteLength: T * 12 }],
  };
  const m = loadGlb(new Uint8Array(glb(j, bin))).manifest;
  const withProps = m.objects.filter((o) => o.properties).length;
  assert.ok(withProps > 1000 && withProps < 1100, String(withProps));
  assert.equal(m.diagnostics.skippedCustomProperties, T + 1 - withProps);
}

// --- WASM bridge --------------------------------------------------------------------------
const wasmBytes = fs.readFileSync(new URL("../wasm/blend_wasm.wasm", import.meta.url));
const garbage = new Uint8Array(64).fill(7);
// Rust side: options it can't represent are an error, not silently dropped limits
{
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const x = instance.exports;
  const put = (bytes) => {
    const p = x.bv_alloc(bytes.length);
    new Uint8Array(x.memory.buffer, p, bytes.length).set(bytes);
    return p;
  };
  const opts = new TextEncoder().encode('{"maxTriangles":4294967296}');
  assert.equal(x.bv_load(put(garbage), garbage.length, put(opts), opts.length), 0);
  const err = new TextDecoder().decode(
    new Uint8Array(x.memory.buffer, x.bv_last_error_ptr(), x.bv_last_error_len())
  );
  assert.match(err, /invalid load options/);
}
// JS side: out-of-range limits are clamped, so the file itself is what gets reported
{
  const engine = await BlendWasmEngine.instantiate(wasmBytes);
  assert.throws(
    () => engine.load(garbage, { maxTriangles: 2 ** 40, maxDecompressedBytes: 1.5 }),
    (e) => e instanceof Error && !/invalid load options/.test(e.message)
  );
}

console.log("unit: all checks passed");
