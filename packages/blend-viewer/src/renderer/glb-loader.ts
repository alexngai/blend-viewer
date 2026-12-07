/**
 * Lightweight zero-dependency binary glTF 2.0 (`.glb`) parser used by `<blend-viewer>`
 * when hot-swapping server-baked geometry from a configured `BakeProvider`.
 */

import type { MaterialData } from "../types.js";
import { mat4Det3, mat4FromTRS, mat4Identity, mat4Multiply } from "./math.js";

export interface GlbPrimitive {
  objectName: string;
  matrixWorld: Float32Array;
  negativeScale: boolean;
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  indices: Uint32Array;
  wireIndices: Uint32Array;
  materialIndex: number | null;
}

export interface ParsedGlbScene {
  primitives: GlbPrimitive[];
  materials: MaterialData[];
  imageBlobs: Blob[];
}

interface GltfJson {
  scene?: number;
  scenes?: Array<{ nodes?: number[] }>;
  nodes?: Array<{
    name?: string;
    mesh?: number;
    children?: number[];
    matrix?: number[];
    translation?: number[];
    rotation?: number[];
    scale?: number[];
  }>;
  meshes?: Array<{
    name?: string;
    primitives: Array<{
      attributes: Record<string, number>;
      indices?: number;
      material?: number;
    }>;
  }>;
  accessors?: Array<{
    bufferView?: number;
    byteOffset?: number;
    componentType: number;
    count: number;
    type: string;
  }>;
  bufferViews?: Array<{
    buffer: number;
    byteOffset?: number;
    byteLength: number;
    byteStride?: number;
  }>;
  materials?: Array<{
    name?: string;
    pbrMetallicRoughness?: {
      baseColorFactor?: [number, number, number, number];
      metallicFactor?: number;
      roughnessFactor?: number;
      baseColorTexture?: { index: number };
    };
    emissiveFactor?: [number, number, number];
    normalTexture?: { index: number };
  }>;
  textures?: Array<{ source?: number }>;
  images?: Array<{ bufferView?: number; mimeType?: string }>;
}

const COMP_COUNT: Record<string, number> = {
  SCALAR: 1,
  VEC2: 2,
  VEC3: 3,
  VEC4: 4,
};

export function parseGlb(buffer: ArrayBuffer): ParsedGlbScene {
  const view = new DataView(buffer);
  if (buffer.byteLength < 20) {
    throw new Error("GLB buffer too small");
  }
  const magic = view.getUint32(0, true);
  if (magic !== 0x46546c67) {
    throw new Error("Invalid GLB magic (expected glTF)");
  }

  let offset = 12;
  let jsonChunk: GltfJson | null = null;
  let binChunk: Uint8Array | null = null;

  while (offset + 8 <= buffer.byteLength) {
    const chunkLen = view.getUint32(offset, true);
    const chunkType = view.getUint32(offset + 4, true);
    const start = offset + 8;
    const end = Math.min(start + chunkLen, buffer.byteLength);
    if (chunkType === 0x4e4f534a) {
      const text = new TextDecoder().decode(new Uint8Array(buffer, start, end - start));
      jsonChunk = JSON.parse(text) as GltfJson;
    } else if (chunkType === 0x004e4942) {
      binChunk = new Uint8Array(buffer, start, end - start);
    }
    offset = start + chunkLen;
  }

  if (!jsonChunk || !binChunk) {
    throw new Error("GLB missing JSON or BIN chunk");
  }

  const bin = binChunk;
  const bvs = jsonChunk.bufferViews ?? [];
  const accs = jsonChunk.accessors ?? [];

  /** Throws unless `count` elements of `elemBytes` at `stride` fit in the BIN chunk (checked before allocating). */
  const checkRange = (base: number, count: number, stride: number, elemBytes: number) => {
    if (!(Number.isInteger(count) && count >= 0 && base >= 0)) throw new Error("GLB accessor out of range");
    if (count > 0 && base + (count - 1) * stride + elemBytes > bin.byteLength) {
      throw new Error("GLB accessor out of range");
    }
  };

  const readFloatAccessor = (accIdx: number, expectedComps: number): Float32Array => {
    const acc = accs[accIdx];
    const bv = bvs[acc.bufferView ?? 0];
    const stride = bv.byteStride ?? expectedComps * 4;
    const base = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
    checkRange(base, acc.count, stride, expectedComps * 4);
    const out = new Float32Array(acc.count * expectedComps);
    const dv = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
    for (let i = 0; i < acc.count; i++) {
      const o = base + i * stride;
      for (let c = 0; c < expectedComps; c++) {
        out[i * expectedComps + c] = dv.getFloat32(o + c * 4, true);
      }
    }
    return out;
  };

  const readIndexAccessor = (accIdx: number): Uint32Array => {
    const acc = accs[accIdx];
    const bv = bvs[acc.bufferView ?? 0];
    const base = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
    const size = acc.componentType === 5125 ? 4 : acc.componentType === 5123 ? 2 : 1;
    checkRange(base, acc.count, size, size);
    const out = new Uint32Array(acc.count);
    const dv = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
    for (let i = 0; i < acc.count; i++) {
      if (acc.componentType === 5125) {
        out[i] = dv.getUint32(base + i * 4, true);
      } else if (acc.componentType === 5123) {
        out[i] = dv.getUint16(base + i * 2, true);
      } else {
        out[i] = dv.getUint8(base + i);
      }
    }
    return out;
  };

  // Extract embedded image blobs
  const imageBlobs: Blob[] = (jsonChunk.images ?? []).map((img) => {
    if (img.bufferView === undefined) return new Blob([]);
    const bv = bvs[img.bufferView];
    const off = bv.byteOffset ?? 0;
    const slice = bin.slice(off, off + bv.byteLength);
    return new Blob([slice], { type: img.mimeType ?? "image/png" });
  });

  const texToImage = (texIdx: number | undefined): number | null => {
    if (texIdx === undefined) return null;
    const src = jsonChunk?.textures?.[texIdx]?.source;
    return src !== undefined ? src : null;
  };

  const materials: MaterialData[] = (jsonChunk.materials ?? []).map((m, idx) => {
    const pbr = m.pbrMetallicRoughness ?? {};
    const bc = pbr.baseColorFactor ?? [0.8, 0.8, 0.8, 1.0];
    return {
      name: m.name ?? `Material_${idx}`,
      useNodes: true,
      baseColor: [bc[0], bc[1], bc[2], bc[3]],
      metallic: pbr.metallicFactor ?? 0.0,
      roughness: pbr.roughnessFactor ?? 0.5,
      emissive: m.emissiveFactor ?? [0, 0, 0],
      alpha: bc[3],
      baseColorTexture: texToImage(pbr.baseColorTexture?.index),
      metallicTexture: null,
      roughnessTexture: null,
      emissiveTexture: null,
      normalTexture: texToImage(m.normalTexture?.index),
      alphaTexture: null,
    };
  });

  const primitives: GlbPrimitive[] = [];
  const nodes = jsonChunk.nodes ?? [];
  const meshes = jsonChunk.meshes ?? [];

  // glTF nodes form a forest (one parent each): visiting each once stops cycles and DAG blow-up.
  const visited = new Set<number>();
  const visitNode = (nodeIdx: number, parentMat: Float32Array) => {
    const node = nodes[nodeIdx];
    if (!node || visited.has(nodeIdx)) return;
    visited.add(nodeIdx);
    let local: Float32Array;
    if (node.matrix && node.matrix.length === 16) {
      local = new Float32Array(node.matrix);
    } else {
      local = mat4FromTRS(
        node.translation ?? [0, 0, 0],
        node.rotation ?? [0, 0, 0, 1],
        node.scale ?? [1, 1, 1]
      );
    }
    const world = mat4Multiply(parentMat, local);

    if (node.mesh !== undefined && meshes[node.mesh]) {
      const mesh = meshes[node.mesh];
      for (const prim of mesh.primitives) {
        const posAcc = prim.attributes["POSITION"];
        if (posAcc === undefined) continue;
        const positions = readFloatAccessor(posAcc, 3);
        const vertCount = positions.length / 3;

        let normals: Float32Array;
        if (prim.attributes["NORMAL"] !== undefined) {
          normals = readFloatAccessor(prim.attributes["NORMAL"], 3);
        } else {
          normals = new Float32Array(vertCount * 3);
          for (let i = 0; i < vertCount; i++) normals[i * 3 + 1] = 1;
        }

        let uvs: Float32Array;
        if (prim.attributes["TEXCOORD_0"] !== undefined) {
          const raw = readFloatAccessor(prim.attributes["TEXCOORD_0"], COMP_COUNT["VEC2"]);
          // Convert glTF top-left UV to Blender bottom-left convention expected by our PBR shader
          uvs = new Float32Array(raw.length);
          for (let i = 0; i < vertCount; i++) {
            uvs[i * 2] = raw[i * 2];
            uvs[i * 2 + 1] = 1.0 - raw[i * 2 + 1];
          }
        } else {
          uvs = new Float32Array(vertCount * 2);
        }

        let indices: Uint32Array;
        if (prim.indices !== undefined) {
          indices = readIndexAccessor(prim.indices);
        } else {
          indices = new Uint32Array(vertCount);
          for (let i = 0; i < vertCount; i++) indices[i] = i;
        }

        // Build triangle wireframe edges
        const wireIndices = new Uint32Array(indices.length * 2);
        for (let i = 0; i + 2 < indices.length; i += 3) {
          const w = i * 2;
          wireIndices[w] = indices[i];
          wireIndices[w + 1] = indices[i + 1];
          wireIndices[w + 2] = indices[i + 1];
          wireIndices[w + 3] = indices[i + 2];
          wireIndices[w + 4] = indices[i + 2];
          wireIndices[w + 5] = indices[i];
        }

        primitives.push({
          objectName: node.name ?? mesh.name ?? `Mesh_${node.mesh}`,
          matrixWorld: world,
          negativeScale: mat4Det3(world) < 0,
          positions,
          normals,
          uvs,
          indices,
          wireIndices,
          materialIndex: prim.material ?? null,
        });
      }
    }

    for (const child of node.children ?? []) {
      visitNode(child, world);
    }
  };

  const sceneIdx = jsonChunk.scene ?? 0;
  const roots = jsonChunk.scenes?.[sceneIdx]?.nodes ?? [];
  const rootMat = mat4Identity();
  for (const r of roots) {
    visitNode(r, rootMat);
  }

  return { primitives, materials, imageBlobs };
}
