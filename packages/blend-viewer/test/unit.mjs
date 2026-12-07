// Blender-free unit checks for the parsers that read untrusted bytes, plus the WASM bridge.
// Run after `npm run build` (needs dist/ and wasm/): `npm run test:unit`.
import assert from "node:assert/strict";
import fs from "node:fs";

import {
  BlendWasmEngine,
  decodeRadianceHdr,
  evaluateDriverExpression as expr,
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
