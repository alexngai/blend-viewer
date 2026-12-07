/**
 * Binary glTF 2.0 (`.glb`) as a viewer session: the same manifest and geometry arena the WASM
 * engine builds from a `.blend`, so the renderer and the element treat both alike. Pure JS.
 *
 * glTF is Y-up like the renderer, so node matrices are used as they are. The Z-up API (camera
 * poses, clip planes, picks) sees the scene as Blender's glTF importer does:
 * Blender (x, y, z) = glTF (x, -z, y).
 */

import type {
  Aabb,
  CollectionNode,
  CustomPropertyValue,
  DrawCallDesc,
  LoadOptions,
  ManifestCamera,
  ManifestImage,
  ManifestLight,
  ManifestObject,
  MaterialData,
  PrimitiveBufferDesc,
  SceneDiagnostics,
  ViewerManifest,
} from "./types.js";
import type { LoadedBlendSession } from "./wasm-bridge.js";
import { mat4Det3, mat4FromTRS, mat4Identity, mat4Multiply } from "./renderer/math.js";

const SUPPORTED_EXTENSIONS = new Set([
  "EXT_mesh_gpu_instancing",
  "KHR_lights_punctual",
  "KHR_materials_emissive_strength",
]);

// The .blend path's ceilings for untrusted input (blend-eval pack.rs, blend-scene extract.rs).
const DEFAULT_MAX_TRIANGLES = 2_000_000;
const DEFAULT_MAX_ARENA_BYTES = 256 * 1024 * 1024;
const INSTANCED_TRIANGLE_FACTOR = 8;
const MAX_DRAW_CALLS = 100_000;
const MAX_OBJECTS = 200_000;
const MAX_PROPS_PER_OBJECT = 256;
const MAX_PROP_STRING_BYTES = 4096;
const MAX_PROP_ARRAY_LEN = 1024;
const MAX_PROP_KEY_BYTES = 64;
const PROP_BUDGET_BYTES = 4 << 20;
const PROP_ENTRY_COST = 32;
/** Blender's glTF importer converts light units with this (lm per W). */
const PBR_WATTS_TO_LUMENS = 683;

const COMPONENTS: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };
const COMPONENT_BYTES: Record<number, number> = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
const FLOAT = 5126;
const TRIANGLES = 4;

/** Y-up to Z-up (x, y, z) -> (x, -z, y) and back, column-major. */
const R_YUP_TO_ZUP = [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1];
const R_ZUP_TO_YUP = [1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1];

/* eslint-disable @typescript-eslint/no-explicit-any -- glTF JSON is untrusted: checked where read */
type Json = any;

/** True for bytes that start with the binary glTF magic (`glTF`). */
export function isGlb(bytes: Uint8Array): boolean {
  return bytes.byteLength >= 12 && bytes[0] === 0x67 && bytes[1] === 0x6c && bytes[2] === 0x54 && bytes[3] === 0x46;
}

class BudgetExceeded extends Error {}

const num = (v: unknown, fallback: number): number =>
  typeof v === "number" && Number.isFinite(v) ? v : fallback;
const vec = (v: unknown, n: number, fallback: number[]): number[] =>
  Array.isArray(v) && v.length === n && v.every((x) => typeof x === "number" && Number.isFinite(x))
    ? v
    : fallback;
const index = (v: unknown): number | null => (Number.isInteger(v) && (v as number) >= 0 ? (v as number) : null);

/**
 * Loads a `.glb` into a viewer session. Throws on malformed files and on required extensions
 * this loader can't draw (Draco, meshopt, ...). `maxTriangles` and `maxDecompressedBytes` (here
 * the size of the unpacked geometry) cap untrusted input as for `.blend`.
 */
export function loadGlb(bytes: Uint8Array, options?: LoadOptions): LoadedBlendSession {
  const t0 = performance.now();
  if (!isGlb(bytes)) throw new Error("Not a binary glTF (.glb) file");
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (dv.getUint32(4, true) !== 2) throw new Error("Only glTF 2.0 is supported");
  const total = Math.min(dv.getUint32(8, true), bytes.byteLength);

  let json: Json = null;
  let bin: Uint8Array = new Uint8Array(0);
  for (let off = 12; off + 8 <= total; ) {
    const len = dv.getUint32(off, true);
    const type = dv.getUint32(off + 4, true);
    const start = off + 8;
    if (start + len > total) throw new Error("GLB chunk runs past the end of the file");
    if (type === 0x4e4f534a && json === null) {
      json = JSON.parse(new TextDecoder().decode(bytes.subarray(start, start + len)));
    } else if (type === 0x004e4942 && bin.byteLength === 0) {
      bin = bytes.subarray(start, start + len);
    }
    off = start + len + ((4 - (len % 4)) % 4);
  }
  if (!json || typeof json !== "object") throw new Error("GLB has no JSON chunk");

  const used: string[] = Array.isArray(json.extensionsUsed) ? json.extensionsUsed.filter((e: unknown) => typeof e === "string") : [];
  const required: string[] = Array.isArray(json.extensionsRequired) ? json.extensionsRequired : [];
  const missing = required.filter((e) => !SUPPORTED_EXTENSIONS.has(e));
  if (missing.length > 0) throw new Error(`Unsupported required glTF extension(s): ${missing.join(", ")}`);

  const list = (v: unknown): Json[] => (Array.isArray(v) ? v : []);
  const accessors = list(json.accessors);
  const bufferViews = list(json.bufferViews);
  const nodes = list(json.nodes);
  const meshes = list(json.meshes);
  const gltfMaterials = list(json.materials);
  const textures = list(json.textures);
  const images = list(json.images);
  const gltfCameras = list(json.cameras);
  const gltfLights = list(json.extensions?.KHR_lights_punctual?.lights);

  const maxTriangles = options?.maxTriangles ?? DEFAULT_MAX_TRIANGLES;
  const maxArena = options?.maxDecompressedBytes ?? DEFAULT_MAX_ARENA_BYTES;
  let truncated = false;

  // --- Buffers ---------------------------------------------------------------------------
  const viewOf = (bvIdx: unknown): Uint8Array => {
    const i = index(bvIdx);
    const bv = i === null ? undefined : bufferViews[i];
    if (!bv) throw new Error("glTF buffer view out of range");
    if ((bv.buffer ?? 0) !== 0) throw new Error("Only the GLB's own binary buffer is supported");
    const off = num(bv.byteOffset, 0);
    const len = num(bv.byteLength, -1);
    if (!(off >= 0 && len >= 0 && off + len <= bin.byteLength)) throw new Error("glTF buffer view out of range");
    return bin.subarray(off, off + len);
  };

  /** Declared element count of an accessor (0 when missing or invalid): sizes work before reading. */
  const countOf = (accIdx: unknown): number => {
    const c = accessors[index(accIdx) ?? -1]?.count;
    return Number.isInteger(c) && c >= 0 ? c : 0;
  };

  /** Float (or normalized integer) accessor with exactly `comps` components, at most `limit` elements. */
  const readFloats = (accIdx: unknown, comps: number, limit = Infinity): Float32Array => {
    const i = index(accIdx);
    const acc = i === null ? undefined : accessors[i];
    if (!acc || COMPONENTS[acc.type] !== comps) throw new Error("glTF accessor has the wrong type");
    const ct = acc.componentType;
    const size = COMPONENT_BYTES[ct];
    if (!size || (ct !== FLOAT && !(acc.normalized && ct <= 5123))) throw new Error("glTF accessor has an unsupported component type");
    if (acc.bufferView === undefined || acc.sparse) throw new Error("Sparse or empty glTF accessors are not supported");
    const count = acc.count;
    const view = viewOf(acc.bufferView);
    const stride = num(bufferViews[acc.bufferView].byteStride, comps * size);
    const base = num(acc.byteOffset, 0);
    if (!(Number.isInteger(count) && count >= 0 && base >= 0 && stride >= comps * size)) {
      throw new Error("glTF accessor out of range");
    }
    if (count > 0 && base + (count - 1) * stride + comps * size > view.byteLength) {
      throw new Error("glTF accessor out of range");
    }
    const d = new DataView(view.buffer, view.byteOffset, view.byteLength);
    const n = Math.min(count, limit);
    const out = new Float32Array(n * comps);
    for (let e = 0; e < n; e++) {
      for (let c = 0; c < comps; c++) {
        const o = base + e * stride + c * size;
        out[e * comps + c] =
          ct === FLOAT ? d.getFloat32(o, true)
          : ct === 5121 ? d.getUint8(o) / 255
          : ct === 5123 ? d.getUint16(o, true) / 65535
          : ct === 5120 ? Math.max(d.getInt8(o) / 127, -1)
          : Math.max(d.getInt16(o, true) / 32767, -1);
      }
    }
    return out;
  };

  const readIndices = (accIdx: unknown, vertCount: number): Uint32Array => {
    const i = index(accIdx);
    const acc = i === null ? undefined : accessors[i];
    const size = acc ? COMPONENT_BYTES[acc.componentType] : 0;
    if (!acc || acc.type !== "SCALAR" || ![5121, 5123, 5125].includes(acc.componentType)) {
      throw new Error("glTF index accessor has the wrong type");
    }
    const view = viewOf(acc.bufferView);
    const base = num(acc.byteOffset, 0);
    const count = acc.count;
    if (!(Number.isInteger(count) && count >= 0 && base >= 0 && base + count * size <= view.byteLength)) {
      throw new Error("glTF accessor out of range");
    }
    const d = new DataView(view.buffer, view.byteOffset, view.byteLength);
    const out = new Uint32Array(count);
    for (let k = 0; k < count; k++) {
      const o = base + k * size;
      const v = size === 4 ? d.getUint32(o, true) : size === 2 ? d.getUint16(o, true) : d.getUint8(o);
      if (v >= vertCount) throw new Error("glTF index out of range");
      out[k] = v;
    }
    return out;
  };

  // --- Geometry arena ----------------------------------------------------------------------
  // ponytail: chunks are copied into one arena at the end, so peak memory is about twice the
  // arena; write into a growable buffer if that matters on small devices.
  const chunks: Uint8Array[] = [];
  let arenaLen = 0;
  const put = (a: Float32Array | Uint32Array): number => {
    if (arenaLen + a.byteLength > maxArena) throw new BudgetExceeded();
    chunks.push(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
    const off = arenaLen;
    arenaLen += a.byteLength;
    return off;
  };

  let packedTriangles = 0;
  const unsupportedObjectTypes: SceneDiagnostics["unsupportedObjectTypes"] = [];
  const unsupportedAnimation: NonNullable<SceneDiagnostics["unsupportedAnimation"]> = [];
  type PackedPrim = { desc: PrimitiveBufferDesc; materialIndex: number | null };
  const meshCache = new Map<number, PackedPrim[]>();

  /**
   * A mesh's drawable primitives, packed once however many nodes use it (shared geometry is what
   * draws instanced). Only drawable ones are kept, so each later use costs a draw call or stops.
   */
  const packMesh = (meshIdx: number, ownerName: string): PackedPrim[] => {
    const cached = meshCache.get(meshIdx);
    if (cached) return cached;
    const out: PackedPrim[] = [];
    const prims = list(meshes[meshIdx]?.primitives);
    for (let p = 0; p < prims.length; p++) {
      const prim = prims[p];
      const mode = prim?.mode ?? TRIANGLES;
      if (mode !== TRIANGLES) {
        unsupportedObjectTypes.push({ objectName: ownerName, type: `glTF primitive mode ${mode}` });
        continue;
      }
      if (prim?.attributes?.POSITION === undefined) continue;
      if (Array.isArray(prim.targets) && prim.targets.length > 0) {
        unsupportedAnimation.push({ ownerName, detail: "morph targets (drawn in the base shape)" });
      }
      try {
        const mat = index(prim.material);
        out.push({
          desc: { ...packTriangles(prim), materialSlot: p },
          materialIndex: mat !== null && mat < gltfMaterials.length ? mat : null,
        });
      } catch (err) {
        if (!(err instanceof BudgetExceeded)) throw err;
        truncated = true;
      }
    }
    meshCache.set(meshIdx, out);
    return out;
  };

  const packTriangles = (prim: Json): PrimitiveBufferDesc => {
    // Budgets from the declared counts, before reading or allocating anything: a primitive over
    // budget costs nothing, however many times the file points at the same big accessor.
    const attrs = prim.attributes;
    const nPos = countOf(attrs.POSITION);
    for (const a of [attrs.NORMAL, attrs.TEXCOORD_0]) {
      if (a !== undefined && countOf(a) !== nPos) throw new Error("glTF attribute counts differ");
    }
    const nIdx = prim.indices !== undefined ? countOf(prim.indices) : nPos;
    const nVerts = attrs.NORMAL !== undefined ? nPos : nIdx; // no normals: one vertex per corner
    // Per vertex: position, normal, uv (32 bytes); per index: index plus at most 2 wire indices.
    if (packedTriangles + Math.floor(nIdx / 3) > maxTriangles || arenaLen + nVerts * 32 + nIdx * 12 > maxArena) {
      throw new BudgetExceeded();
    }
    let pos = readFloats(attrs.POSITION, 3);
    let vertCount = pos.length / 3;
    let idx = prim.indices !== undefined ? readIndices(prim.indices, vertCount) : Uint32Array.from({ length: vertCount }, (_, k) => k);
    idx = idx.subarray(0, idx.length - (idx.length % 3));
    let uvRaw = prim.attributes.TEXCOORD_0 !== undefined ? readFloats(prim.attributes.TEXCOORD_0, 2) : null;
    let norm: Float32Array;
    if (prim.attributes.NORMAL !== undefined) {
      norm = readFloats(prim.attributes.NORMAL, 3);
    } else {
      // The spec asks for flat normals: one vertex per triangle corner, each with its face normal.
      const p = new Float32Array(idx.length * 3);
      const uv = uvRaw ? new Float32Array(idx.length * 2) : null;
      norm = new Float32Array(idx.length * 3);
      for (let k = 0; k < idx.length; k++) {
        p.set(pos.subarray(idx[k] * 3, idx[k] * 3 + 3), k * 3);
        if (uv && uvRaw) uv.set(uvRaw.subarray(idx[k] * 2, idx[k] * 2 + 2), k * 2);
      }
      for (let k = 0; k < idx.length; k += 3) {
        const a = k * 3, b = a + 3, c = a + 6;
        const e1 = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]];
        const e2 = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
        const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        const l = Math.hypot(n[0], n[1], n[2]) || 1;
        for (let v = 0; v < 3; v++) norm.set([n[0] / l, n[1] / l, n[2] / l], a + v * 3);
      }
      pos = p;
      uvRaw = uv;
      vertCount = idx.length;
      idx = Uint32Array.from({ length: vertCount }, (_, k) => k);
    }
    // glTF UVs start top-left; the shaders expect Blender's bottom-left.
    const uv = new Float32Array(vertCount * 2);
    if (uvRaw) for (let k = 0; k < vertCount; k++) {
      uv[k * 2] = uvRaw[k * 2];
      uv[k * 2 + 1] = 1 - uvRaw[k * 2 + 1];
    }
    // Wireframe: each triangle edge once. Edges as sorted numeric keys (< 2^53 since the budget
    // bounds vertCount) keep memory flat where a Set of boxed numbers would not.
    const keys = new Float64Array(idx.length);
    for (let k = 0; k < idx.length; k++) {
      const a = idx[k], b = idx[k % 3 === 2 ? k - 2 : k + 1];
      keys[k] = Math.min(a, b) * vertCount + Math.max(a, b);
    }
    keys.sort();
    let edges = 0;
    for (let k = 0; k < keys.length; k++) if (k === 0 || keys[k] !== keys[k - 1]) edges++;
    const wire = new Uint32Array(edges * 2);
    for (let k = 0, w = 0; k < keys.length; k++) {
      if (k > 0 && keys[k] === keys[k - 1]) continue;
      wire[w++] = Math.floor(keys[k] / vertCount);
      wire[w++] = keys[k] % vertCount;
    }
    const lo = [Infinity, Infinity, Infinity];
    const hi = [-Infinity, -Infinity, -Infinity];
    for (let k = 0; k < pos.length; k++) {
      if (!Number.isFinite(pos[k])) continue; // one bad vertex mustn't void the scene's bounds
      lo[k % 3] = Math.min(lo[k % 3], pos[k]);
      hi[k % 3] = Math.max(hi[k % 3], pos[k]);
    }
    if (!(lo[0] <= hi[0] && lo[1] <= hi[1] && lo[2] <= hi[2])) lo.fill(0), hi.fill(0);
    const desc: PrimitiveBufferDesc = {
      materialSlot: 0,
      posOffset: put(pos),
      normOffset: put(norm),
      uvOffset: put(uv),
      colorOffset: null,
      jointsOffset: null,
      weightsOffset: null,
      idxOffset: put(idx),
      wireIdxOffset: put(wire),
      vertCount,
      idxCount: idx.length,
      wireIdxCount: wire.length,
      localAabb: { min: lo as Aabb["min"], max: hi as Aabb["max"] },
    };
    packedTriangles += idx.length / 3;
    return desc;
  };

  // --- Materials and images ------------------------------------------------------------------
  const ignoredMaps: SceneDiagnostics["unsupportedShaderNodes"] = [];
  const imageOf = (texInfo: Json, materialName: string, slot: string): number | null => {
    if (!texInfo) return null;
    if (num(texInfo.texCoord, 0) !== 0) {
      ignoredMaps.push({ materialName, nodeIdname: `${slot} (TEXCOORD_${texInfo.texCoord})` });
      return null;
    }
    const t = index(texInfo.index);
    const src = t === null ? null : index(textures[t]?.source);
    return src !== null && src < images.length ? src : null;
  };
  const materials: MaterialData[] = gltfMaterials.map((m: Json, i: number) => {
    const pbr = m?.pbrMetallicRoughness ?? {};
    const bc = vec(pbr.baseColorFactor, 4, [1, 1, 1, 1]) as [number, number, number, number];
    const mode = m?.alphaMode ?? "OPAQUE";
    const strength = num(m?.extensions?.KHR_materials_emissive_strength?.emissiveStrength, 1);
    const em = vec(m?.emissiveFactor, 3, [0, 0, 0]).map((v) => v * strength) as [number, number, number];
    const alpha = mode === "OPAQUE" ? 1 : bc[3];
    const name = typeof m?.name === "string" ? m.name : `Material_${i}`;
    // Packed metal/rough (G/B), multiplied emissive and occlusion don't fit the renderer's slots.
    for (const [slot, info] of [
      ["metallicRoughnessTexture", pbr.metallicRoughnessTexture],
      ["emissiveTexture", m?.emissiveTexture],
      ["occlusionTexture", m?.occlusionTexture],
    ]) {
      if (info) ignoredMaps.push({ materialName: name, nodeIdname: slot });
    }
    return {
      name,
      useNodes: false,
      baseColor: [bc[0], bc[1], bc[2], alpha],
      metallic: num(pbr.metallicFactor, 1),
      roughness: num(pbr.roughnessFactor, 1),
      emissive: em,
      alpha,
      // MASK draws blended: the renderer has no alpha cutoff.
      isTransparent: mode === "BLEND" || mode === "MASK",
      baseColorTexture: imageOf(pbr.baseColorTexture, name, "baseColorTexture"),
      metallicTexture: null,
      roughnessTexture: null,
      emissiveTexture: null,
      normalTexture: imageOf(m?.normalTexture, name, "normalTexture"),
      alphaTexture: null,
    };
  });
  const packedImages: ManifestImage[] = images.map((img: Json, id: number) => {
    const inBin = img?.bufferView !== undefined;
    const uri = typeof img?.uri === "string" && !img.uri.startsWith("data:") ? img.uri : "";
    return {
      id,
      name: typeof img?.name === "string" ? img.name : `Image_${id}`,
      filepath: inBin ? "" : uri,
      mimeType: typeof img?.mimeType === "string" ? img.mimeType : "image/png",
      byteLen: inBin ? viewOf(img.bufferView).byteLength : 0,
    };
  });
  const imageBytes = (id: number): Uint8Array<ArrayBuffer> | null => {
    const img = images[id];
    return img?.bufferView !== undefined ? new Uint8Array(viewOf(img.bufferView)) : null;
  };

  // --- Custom properties (node extras), with the .blend limits ---------------------------------
  const encoder = new TextEncoder();
  let propBudget = PROP_BUDGET_BYTES;
  let skippedCustomProperties = 0;
  const propCost = new Map<object, number>();
  const propertiesOf = (extras: unknown): Record<string, CustomPropertyValue> | undefined => {
    if (!extras || typeof extras !== "object" || Array.isArray(extras)) return undefined;
    const out: Record<string, CustomPropertyValue> = {};
    let n = 0;
    let total = 0;
    for (const [rawKey, v] of Object.entries(extras)) {
      let value: CustomPropertyValue | undefined;
      let cost = 0;
      if (typeof v === "string") {
        cost = encoder.encode(v).byteLength;
        if (cost <= MAX_PROP_STRING_BYTES) value = v;
      } else if (typeof v === "number" && Number.isFinite(v)) {
        value = v;
        cost = 8;
      } else if (typeof v === "boolean") {
        value = v;
        cost = 1;
      } else if (Array.isArray(v) && v.every((x) => (typeof x === "number" && Number.isFinite(x)) || typeof x === "boolean")) {
        cost = v.length * 8;
        if (v.length <= MAX_PROP_ARRAY_LEN) value = v.map((x) => Number(x));
      } else {
        continue; // nested groups and other values are left out, as for .blend
      }
      const key = truncateUtf8(rawKey, MAX_PROP_KEY_BYTES);
      cost += encoder.encode(key).byteLength + PROP_ENTRY_COST;
      if (value === undefined || n >= MAX_PROPS_PER_OBJECT || cost > propBudget) {
        skippedCustomProperties++;
        continue;
      }
      propBudget -= cost;
      total += cost;
      // defineProperty: a "__proto__" key stays a key instead of replacing the prototype
      Object.defineProperty(out, key, { value, enumerable: true, writable: true, configurable: true });
      n++;
    }
    if (n === 0) return undefined;
    propCost.set(out, total);
    return out;
  };
  /** Shares a node's properties with one of its instances, charging the budget again as Rust does. */
  const shareProperties = (props: Record<string, CustomPropertyValue> | undefined) => {
    if (!props) return undefined;
    const cost = propCost.get(props)!;
    if (cost > propBudget) {
      skippedCustomProperties += Object.keys(props).length;
      return undefined;
    }
    propBudget -= cost;
    return props;
  };

  // --- Nodes -----------------------------------------------------------------------------------
  const objects: ManifestObject[] = [];
  const drawCalls: DrawCallDesc[] = [];
  const cameras: ManifestCamera[] = [];
  const lights: ManifestLight[] = [];
  const root: CollectionNode = { name: "Scene", visible: true, objectIndices: [], children: [] };
  const worldMin = [Infinity, Infinity, Infinity];
  const worldMax = [-Infinity, -Infinity, -Infinity];
  const meshesUsed = new Set<number>();
  let drawnTriangles = 0;

  const addObject = (
    name: string,
    kind: ManifestObject["kind"],
    world: Float32Array,
    parentIndex: number | null,
    local: { t: number[]; r: number[]; s: number[] },
    properties: Record<string, CustomPropertyValue> | undefined
  ): ManifestObject | null => {
    if (objects.length >= MAX_OBJECTS) {
      truncated = true;
      return null;
    }
    const [tx, ty, tz] = local.t;
    const [qx, qy, qz, qw] = local.r;
    // Blender's importer turns cameras and lights by +90 degrees about X (glTF looks down -Z with
    // +Y up, Blender down -Z with +Y up in its own Z-up frame): world C*W, not C*W*C^-1.
    const aimed = kind === "CAMERA" || kind === "LIGHT";
    const q: [number, number, number, number] = [qw, qx, -qz, qy];
    const c = Math.SQRT1_2;
    const obj: ManifestObject = {
      index: objects.length,
      name,
      kind,
      blenderTypeName: kind,
      visible: true,
      drawCallIndices: [],
      instanceCollection: null,
      parentIndex,
      parentType: 0,
      parentBone: null,
      parentInverse: Array.from(mat4Identity()),
      restMatrixZup: Array.from(
        aimed ? mat4Multiply(R_YUP_TO_ZUP, world) : mat4Multiply(mat4Multiply(R_YUP_TO_ZUP, world), R_ZUP_TO_YUP)
      ),
      transform: {
        location: [tx, -tz, ty],
        rotationEuler: [0, 0, 0],
        rotationQuaternion: aimed
          ? [c * (q[0] - q[1]), c * (q[0] + q[1]), c * (q[2] + q[3]), c * (q[3] - q[2])]
          : q,
        rotationAxisAngle: [0, 0, 1, 0],
        rotationMode: 0,
        scale: [local.s[0], local.s[2], local.s[1]],
        deltaLocation: [0, 0, 0],
        deltaRotationEuler: [0, 0, 0],
        deltaScale: [1, 1, 1],
      },
      actionIndex: null,
      dataActionIndex: null,
      armatureIndex: null,
      pose: [],
      ...(properties ? { properties } : {}),
    };
    objects.push(obj);
    return obj;
  };

  const addDraws = (obj: ManifestObject, meshIdx: number, world: Float32Array) => {
    if (drawCalls.length >= MAX_DRAW_CALLS) {
      truncated = true;
      return;
    }
    meshesUsed.add(meshIdx);
    for (const { desc, materialIndex } of packMesh(meshIdx, obj.name)) {
      if (drawCalls.length >= MAX_DRAW_CALLS || drawnTriangles + desc.idxCount / 3 > maxTriangles * INSTANCED_TRIANGLE_FACTOR) {
        truncated = true;
        return;
      }
      drawnTriangles += desc.idxCount / 3;
      obj.drawCallIndices.push(drawCalls.length);
      drawCalls.push({
        objectIndex: obj.index,
        objectName: obj.name,
        visible: true,
        matrixWorld: Array.from(world),
        negativeScale: mat4Det3(world) < 0,
        materialIndex,
        skinArmatureObjectIndex: null,
        primitive: desc,
      });
      const { min, max } = desc.localAabb;
      for (let c = 0; c < 8; c++) {
        const x = c & 1 ? max[0] : min[0], y = c & 2 ? max[1] : min[1], z = c & 4 ? max[2] : min[2];
        for (let k = 0; k < 3; k++) {
          const w = world[k] * x + world[4 + k] * y + world[8 + k] * z + world[12 + k];
          worldMin[k] = Math.min(worldMin[k], w);
          worldMax[k] = Math.max(worldMax[k], w);
        }
      }
    }
  };

  const localOf = (node: Json) => ({
    t: vec(node.translation, 3, [0, 0, 0]),
    r: vec(node.rotation, 4, [0, 0, 0, 1]),
    s: vec(node.scale, 3, [1, 1, 1]),
  });

  const sceneIdx = index(json.scene) ?? 0;
  const scene = list(json.scenes)[sceneIdx];
  // Iterative walk (a deep chain can't overflow the stack); each node once, so cycles stop.
  const visited = new Set<number>();
  const stack: Array<{ node: number; parentWorld: Float32Array; parentIndex: number | null }> = list(scene?.nodes)
    .map((n: unknown) => ({ node: index(n) ?? -1, parentWorld: mat4Identity(), parentIndex: null }))
    .reverse();
  while (stack.length > 0) {
    const { node: ni, parentWorld, parentIndex } = stack.pop()!;
    const node = nodes[ni];
    if (!node || visited.has(ni)) continue;
    visited.add(ni);
    const matrix = Array.isArray(node.matrix) ? Float32Array.from(vec(node.matrix, 16, Array.from(mat4Identity()))) : null;
    const local = matrix ? decompose(matrix) : localOf(node);
    const localMat = matrix ?? mat4FromTRS(local.t, local.r, local.s);
    const world = mat4Multiply(parentWorld, localMat);
    const name = typeof node.name === "string" ? node.name : `Node_${ni}`;
    const meshIdx = index(node.mesh);
    const camIdx = index(node.camera);
    const lightIdx = index(node.extensions?.KHR_lights_punctual?.light);
    const inst = meshIdx !== null ? node.extensions?.EXT_mesh_gpu_instancing?.attributes : undefined;
    // An instancing node draws only through its instances (its children here).
    const kind = meshIdx !== null && !inst ? "MESH" : camIdx !== null ? "CAMERA" : lightIdx !== null ? "LIGHT" : "EMPTY";
    const props = propertiesOf(node.extras);
    const obj = addObject(name, kind, world, parentIndex, local, props);
    if (!obj) break;
    if (node.skin !== undefined) unsupportedAnimation.push({ ownerName: name, detail: "skin (drawn in its bind pose)" });

    if (meshIdx !== null && inst) {
      // One object per instance, grouped in a collection named after the node; each instance
      // carries the node's extras.
      // All attributes have the same count (any one may be a custom _ID); read no more instances
      // than objects are left, so a small file can't make every node re-read a huge accessor.
      const declared = Math.min(...Object.values(inst).map(countOf));
      const wanted = Number.isFinite(declared) ? declared : 0;
      const count = Math.max(0, Math.min(wanted, MAX_OBJECTS - objects.length));
      if (count < wanted) truncated = true;
      const t = inst.TRANSLATION !== undefined ? readFloats(inst.TRANSLATION, 3, count) : null;
      const r = inst.ROTATION !== undefined ? readFloats(inst.ROTATION, 4, count) : null;
      const s = inst.SCALE !== undefined ? readFloats(inst.SCALE, 3, count) : null;
      const group: CollectionNode = { name, visible: true, objectIndices: [], children: [] };
      root.children.push(group);
      for (let k = 0; k < count; k++) {
        const it = { t: t ? Array.from(t.subarray(k * 3, k * 3 + 3)) : [0, 0, 0], r: r ? Array.from(r.subarray(k * 4, k * 4 + 4)) : [0, 0, 0, 1], s: s ? Array.from(s.subarray(k * 3, k * 3 + 3)) : [1, 1, 1] };
        const instWorld = mat4Multiply(world, mat4FromTRS(it.t, it.r, it.s));
        const child = addObject(`${name}[${k}]`, "MESH", instWorld, obj.index, it, shareProperties(props));
        if (!child) break;
        group.objectIndices.push(child.index);
        addDraws(child, meshIdx, instWorld);
      }
    } else if (meshIdx !== null) {
      addDraws(obj, meshIdx, world);
    }
    root.objectIndices.push(obj.index);

    const cam = camIdx !== null ? gltfCameras[camIdx] : undefined;
    if (cam) {
      const persp = cam.type === "perspective";
      const c = persp ? cam.perspective ?? {} : cam.orthographic ?? {};
      // The renderer keeps the horizontal field of view; glTF gives the vertical one.
      const yfov = Math.min(Math.max(num(c.yfov, 0.8), 1e-3), Math.PI - 1e-3);
      const ar = num(c.aspectRatio, 1.5);
      const aspect = ar > 0 ? ar : 1.5;
      const fovX = 2 * Math.atan(Math.tan(yfov / 2) * aspect);
      cameras.push({
        name: typeof cam.name === "string" ? cam.name : name,
        objectName: name,
        projection: persp ? "perspective" : "orthographic",
        lensMm: 18 / Math.tan(fovX / 2),
        sensorWidthMm: 36,
        orthoScale: 2 * Math.max(Math.abs(num(c.xmag, 1)), Math.abs(num(c.ymag, 1))),
        clipStart: num(c.znear, 0.1),
        clipEnd: num(c.zfar, 1e6), // no zfar: an infinite perspective projection
        matrixWorld: Array.from(world),
      });
    }
    const light = lightIdx !== null ? gltfLights[lightIdx] : undefined;
    if (light) {
      const type = light.type === "directional" ? "sun" : light.type === "spot" ? "spot" : "point";
      const intensity = num(light.intensity, 1);
      const outer = num(light.spot?.outerConeAngle, Math.PI / 4);
      const inner = num(light.spot?.innerConeAngle, 0);
      lights.push({
        name: typeof light.name === "string" ? light.name : name,
        objectName: name,
        kind: type,
        color: vec(light.color, 3, [1, 1, 1]) as [number, number, number],
        energy: type === "sun" ? intensity / PBR_WATTS_TO_LUMENS : (intensity / PBR_WATTS_TO_LUMENS) * 4 * Math.PI,
        spotSizeRad: 2 * outer,
        spotBlend: outer > 0 ? 1 - inner / outer : 0,
        matrixWorld: Array.from(world),
      });
    }
    for (const child of list(node.children).slice().reverse()) {
      stack.push({ node: index(child) ?? -1, parentWorld: world, parentIndex: obj.index });
    }
  }
  if (list(json.animations).length > 0) {
    unsupportedAnimation.push({ ownerName: scene?.name ?? "Scene", detail: `${json.animations.length} glTF animation(s)` });
  }

  // --- Manifest ----------------------------------------------------------------------------------
  const arena = new Uint8Array(arenaLen);
  for (let k = 0, off = 0; k < chunks.length; off += chunks[k].byteLength, k++) arena.set(chunks[k], off);
  const unsupportedExtensions = used.filter((e) => !SUPPORTED_EXTENSIONS.has(e));
  const partial =
    unsupportedExtensions.length > 0 ||
    unsupportedObjectTypes.length > 0 ||
    unsupportedAnimation.length > 0 ||
    ignoredMaps.length > 0;
  const manifest: ViewerManifest = {
    sceneName: typeof scene?.name === "string" ? scene.name : "glTF scene",
    activeCamera: cameras.length > 0 ? 0 : null,
    world: null,
    worldAabb: worldMin[0] <= worldMax[0] ? { min: worldMin as Aabb["min"], max: worldMax as Aabb["max"] } : null,
    rootCollection: root,
    objects,
    drawCalls,
    materials,
    packedImages,
    cameras,
    lights,
    armatures: [],
    actions: [],
    timeline: null,
    thumbnail: null,
    diagnostics: {
      blenderVersion: `glTF ${typeof json.asset?.version === "string" ? json.asset.version : "2.0"}`,
      fileFormatVersion: 0,
      compression: "none",
      fidelity: partial || truncated ? "partial" : "full",
      stats: {
        objects: objects.length,
        meshes: meshesUsed.size,
        triangles: drawnTriangles,
        materials: materials.length,
        packedImages: packedImages.length,
        parseMs: performance.now() - t0,
      },
      unsupportedModifiers: [],
      unsupportedObjectTypes,
      unsupportedShaderNodes: ignoredMaps,
      missingExternalFiles: [],
      unsupportedAnimation,
      unsupportedExtensions,
      truncatedByBudget: truncated,
      skippedCustomProperties,
    },
  };

  return {
    handle: 0,
    manifest,
    getGeometryArena: () => arena,
    getPackedImageBlob: (id) => {
      const b = imageBytes(id);
      return b ? new Blob([b], { type: packedImages[id].mimeType }) : null;
    },
    getPackedImageBytes: imageBytes,
    getThumbnailRgba: () => null,
    dispose: () => {},
  };
}

/** Splits an affine node matrix into glTF TRS (quaternion x, y, z, w); shear is dropped. */
function decompose(m: Float32Array): { t: number[]; r: number[]; s: number[] } {
  const sx = Math.hypot(m[0], m[1], m[2]) * (mat4Det3(m) < 0 ? -1 : 1) || 1;
  const sy = Math.hypot(m[4], m[5], m[6]) || 1;
  const sz = Math.hypot(m[8], m[9], m[10]) || 1;
  // Rotation rows/columns (rRC = row R, column C of the normalized 3x3)
  const r00 = m[0] / sx, r10 = m[1] / sx, r20 = m[2] / sx;
  const r01 = m[4] / sy, r11 = m[5] / sy, r21 = m[6] / sy;
  const r02 = m[8] / sz, r12 = m[9] / sz, r22 = m[10] / sz;
  const tr = r00 + r11 + r22;
  let q: number[];
  if (tr > 0) {
    const k = Math.sqrt(tr + 1) * 2;
    q = [(r21 - r12) / k, (r02 - r20) / k, (r10 - r01) / k, k / 4];
  } else if (r00 > r11 && r00 > r22) {
    const k = Math.sqrt(1 + r00 - r11 - r22) * 2;
    q = [k / 4, (r01 + r10) / k, (r02 + r20) / k, (r21 - r12) / k];
  } else if (r11 > r22) {
    const k = Math.sqrt(1 + r11 - r00 - r22) * 2;
    q = [(r01 + r10) / k, k / 4, (r12 + r21) / k, (r02 - r20) / k];
  } else {
    const k = Math.sqrt(1 + r22 - r00 - r11) * 2;
    q = [(r02 + r20) / k, (r12 + r21) / k, k / 4, (r10 - r01) / k];
  }
  return { t: [m[12], m[13], m[14]], r: q, s: [sx, sy, sz] };
}

/** Cuts a string to at most `max` UTF-8 bytes without splitting a character. */
function truncateUtf8(s: string, max: number): string {
  const enc = new TextEncoder();
  if (enc.encode(s).byteLength <= max) return s;
  let out = "";
  for (const ch of s) {
    if (enc.encode(out + ch).byteLength > max) break;
    out += ch;
  }
  return out;
}
