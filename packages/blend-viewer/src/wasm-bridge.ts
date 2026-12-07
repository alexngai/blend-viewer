import type { LoadOptions, ViewerManifest } from "./types.js";

interface BlendWasmExports {
  memory: WebAssembly.Memory;
  bv_alloc(len: number): number;
  bv_dealloc(ptr: number, len: number): void;
  bv_load(ptr: number, len: number, optsPtr: number, optsLen: number): number;
  bv_get_manifest_ptr(handle: number): number;
  bv_get_manifest_len(handle: number): number;
  bv_get_geometry_arena_ptr(handle: number): number;
  bv_get_geometry_arena_len(handle: number): number;
  bv_get_packed_image_ptr(handle: number, imageId: number): number;
  bv_get_packed_image_len(handle: number, imageId: number): number;
  bv_get_thumbnail_ptr(handle: number): number;
  bv_get_thumbnail_len(handle: number): number;
  bv_last_error_ptr(): number;
  bv_last_error_len(): number;
  bv_free(handle: number): void;
}

const textDecoder = new TextDecoder("utf-8");
const textEncoder = new TextEncoder();

export interface LoadedBlendSession {
  readonly handle: number;
  readonly manifest: ViewerManifest;
  /**
   * Zero-copy view into WASM linear memory for the packed geometry arena. Use it immediately:
   * the view detaches when the engine grows its memory (e.g. on the next `load`).
   */
  getGeometryArena(): Uint8Array;
  /** Copies a packed image slice into a Blob for lazy `createImageBitmap` decoding. */
  getPackedImageBlob(imageId: number): Blob | null;
  /** Returns a standalone Uint8Array copy of a packed image (e.g. for `.hdr` RGBE decoding). */
  getPackedImageBytes(imageId: number): Uint8Array | null;
  /** Returns decoded `TEST` RGBA thumbnail pixels if present in the file. */
  getThumbnailRgba(): { width: number; height: number; rgba: Uint8ClampedArray } | null;
  /** Releases the WASM session and its arena memory. */
  dispose(): void;
}

export const DEFAULT_WASM_URL: URL = new URL("../wasm/blend_wasm.wasm", import.meta.url);

/** Compiled modules by URL: many viewers (or a fresh instance after a trap) skip re-fetch + compile. */
const moduleCache = new Map<string, Promise<WebAssembly.Module>>();

function compileFromUrl(url: string): Promise<WebAssembly.Module> {
  let p = moduleCache.get(url);
  if (!p) {
    p = (async () => {
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`Failed to fetch blend_wasm.wasm (${resp.status} ${resp.statusText})`);
      }
      try {
        return await WebAssembly.compileStreaming(resp.clone());
      } catch {
        // No streaming support, or the server sent a non-`application/wasm` Content-Type
        return WebAssembly.compile(await resp.arrayBuffer());
      }
    })();
    p.catch(() => moduleCache.delete(url)); // retry next time
    moduleCache.set(url, p);
  }
  return p;
}

/** JSON-safe usize for the wasm32 side: serde rejects floats, negatives and values over u32. */
const toU32 = (v: number) => Math.min(Math.max(Math.floor(v), 0), 0xffffffff);

export class BlendWasmEngine {
  private readonly exports: BlendWasmExports;

  private constructor(exports: BlendWasmExports) {
    this.exports = exports;
  }

  /**
   * Instantiates the zero-import `blend_wasm.wasm` engine.
   *
   * When `source` is omitted, defaults to the bundled `wasm/blend_wasm.wasm`
   * resolved relative to this module via `import.meta.url`.
   */
  static async instantiate(
    source: string | URL | ArrayBuffer | Uint8Array | WebAssembly.Module = DEFAULT_WASM_URL
  ): Promise<BlendWasmEngine> {
    let instance: WebAssembly.Instance;
    if (source instanceof WebAssembly.Module) {
      instance = await WebAssembly.instantiate(source, {});
    } else if (source instanceof ArrayBuffer || source instanceof Uint8Array) {
      const buf =
        source instanceof ArrayBuffer
          ? source
          : (source.buffer.slice(source.byteOffset, source.byteOffset + source.byteLength) as ArrayBuffer);
      const res = await WebAssembly.instantiate(buf, {});
      instance = res.instance;
    } else {
      instance = await WebAssembly.instantiate(await compileFromUrl(String(source)), {});
    }
    return new BlendWasmEngine(instance.exports as unknown as BlendWasmExports);
  }

  load(bytes: Uint8Array, options?: LoadOptions): LoadedBlendSession {
    const t0 = performance.now();
    const { exports } = this;

    const inPtr = exports.bv_alloc(bytes.byteLength);
    if (!inPtr) {
      throw new Error("WASM allocation failed for .blend input");
    }
    new Uint8Array(exports.memory.buffer, inPtr, bytes.byteLength).set(bytes);

    let optsPtr = 0;
    let optsLen = 0;
    if (options && (options.maxDecompressedBytes !== undefined || options.maxTriangles !== undefined)) {
      const wasmOpts = {
        ...(options.maxDecompressedBytes !== undefined
          ? { maxDecompressedBytes: toU32(options.maxDecompressedBytes) }
          : {}),
        ...(options.maxTriangles !== undefined ? { maxTriangles: toU32(options.maxTriangles) } : {}),
      };
      const encoded = textEncoder.encode(JSON.stringify(wasmOpts));
      optsLen = encoded.byteLength;
      optsPtr = exports.bv_alloc(optsLen);
      if (!optsPtr) {
        exports.bv_dealloc(inPtr, bytes.byteLength);
        throw new Error("WASM allocation failed for load options");
      }
      new Uint8Array(exports.memory.buffer, optsPtr, optsLen).set(encoded);
    }

    let handle = 0;
    try {
      handle = exports.bv_load(inPtr, bytes.byteLength, optsPtr, optsLen);
    } finally {
      exports.bv_dealloc(inPtr, bytes.byteLength);
      if (optsPtr) {
        exports.bv_dealloc(optsPtr, optsLen);
      }
    }

    if (handle === 0) {
      const errPtr = exports.bv_last_error_ptr();
      const errLen = exports.bv_last_error_len();
      const msg =
        errPtr && errLen
          ? textDecoder.decode(new Uint8Array(exports.memory.buffer, errPtr, errLen))
          : "Unknown .blend parse error";
      throw new Error(msg);
    }

    const manPtr = exports.bv_get_manifest_ptr(handle);
    const manLen = exports.bv_get_manifest_len(handle);
    let manifest: ViewerManifest;
    try {
      manifest = JSON.parse(
        textDecoder.decode(new Uint8Array(exports.memory.buffer, manPtr, manLen))
      ) as ViewerManifest;
    } catch (err) {
      exports.bv_free(handle);
      throw err;
    }
    manifest.diagnostics.stats.parseMs = Math.round((performance.now() - t0) * 100) / 100;

    let disposed = false;

    return {
      handle,
      manifest,
      getGeometryArena: () => {
        if (disposed) return new Uint8Array(0);
        const ptr = exports.bv_get_geometry_arena_ptr(handle);
        const len = exports.bv_get_geometry_arena_len(handle);
        if (!ptr || !len) return new Uint8Array(0);
        return new Uint8Array(exports.memory.buffer, ptr, len);
      },
      getPackedImageBlob: (imageId: number) => {
        if (disposed) return null;
        const ptr = exports.bv_get_packed_image_ptr(handle, imageId);
        const len = exports.bv_get_packed_image_len(handle, imageId);
        if (!ptr || !len) return null;
        const desc = manifest.packedImages.find((im) => im.id === imageId);
        const slice = new Uint8Array(exports.memory.buffer, ptr, len);
        // Copy out into a standalone Blob so WASM memory growth cannot invalidate it
        const copy = new Uint8Array(len);
        copy.set(slice);
        return new Blob([copy], { type: desc?.mimeType ?? "image/png" });
      },
      getPackedImageBytes: (imageId: number) => {
        if (disposed) return null;
        const ptr = exports.bv_get_packed_image_ptr(handle, imageId);
        const len = exports.bv_get_packed_image_len(handle, imageId);
        if (!ptr || !len) return null;
        const copy = new Uint8Array(len);
        copy.set(new Uint8Array(exports.memory.buffer, ptr, len));
        return copy;
      },
      getThumbnailRgba: () => {
        if (disposed || !manifest.thumbnail) return null;
        const ptr = exports.bv_get_thumbnail_ptr(handle);
        const len = exports.bv_get_thumbnail_len(handle);
        if (!ptr || !len) return null;
        const copy = new Uint8ClampedArray(len);
        copy.set(new Uint8Array(exports.memory.buffer, ptr, len));
        return {
          width: manifest.thumbnail.width,
          height: manifest.thumbnail.height,
          rgba: copy,
        };
      },
      dispose: () => {
        if (!disposed) {
          disposed = true;
          try {
            exports.bv_free(handle);
          } catch {
            // The instance trapped on a later load; its memory goes with the instance.
          }
        }
      },
    };
  }
}
