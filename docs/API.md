# `blend-viewer` API & Integration Guide

This document covers the complete public TypeScript API, data structures, entry points, and bundler/runtime integration patterns for the `blend-viewer` npm package.

---

## 1. Entry Points

`blend-viewer` ships as a pure ESM package (`"type": "module"`) with zero runtime dependencies and four explicit entry points:

| Subpath | Description | DOM Required? |
|---|---|---|
| `blend-viewer` | Registers the `<blend-viewer>` custom element and exports all classes, helpers, and TypeScript types. | Yes (safe no-op if `customElements` is undefined) |
| `blend-viewer/engine` | Side-effect-free headless WASM engine, glTF session loader (`loadGlb`), animation evaluator, driver evaluator, Radiance `.hdr` decoder, and `.glb` parser. | No (Node.js, Deno, Bun, Web Workers, SSR) |
| `blend-viewer/bake-http` | `HttpBakeProvider` for optional server-side headless-Blender `.glb` fallback. | No |
| `blend-viewer/wasm` | Direct path to `wasm/blend_wasm.wasm` (`259 KB` gzipped, zero imports). | — |

---

## 2. `<blend-viewer>` Web Component (`BlendViewerElement`)

When `blend-viewer` is imported in a browser, `registerBlendViewer("blend-viewer")` is invoked automatically. You can also register under a custom tag name:

```ts
import { registerBlendViewer } from "blend-viewer";
registerBlendViewer("my-blend-preview");
```

TypeScript automatically augments `HTMLElementTagNameMap`, so `document.querySelector("blend-viewer")` is typed as `BlendViewerElement | null`.

### Loading Sources

```ts
// 1. From URL
const manifest = await viewer.loadUrl("/assets/model.blend", {
  maxDecompressedBytes: 128 * 1024 * 1024, // default cap against zip-bombs
  maxTriangles: 1_000_000,                 // optional geometry budget
  assetResolver: async (filepath) => { ... },
});

// 2. From File / Blob (e.g. <input type="file"> or drag-and-drop)
await viewer.loadFile(file);

// 3. From ArrayBuffer or Uint8Array
await viewer.loadBuffer(uint8Array);
```

### Loading glTF (`.glb`)

All three methods also take binary glTF 2.0, recognised by its `glTF` magic bytes. A glb loads in plain JavaScript without fetching the WASM engine (`loadUrl` and `loadFile` skip the prefetch when the name ends in `.glb`). The result is the same `ViewerManifest`, so picking, styles, visibility, cameras and section planes work as for a `.blend`. Positions in the API are Z-up, as Blender's glTF importer sees the file: Blender (x, y, z) = glTF (x, −z, y).

- **Nodes** become `manifest.objects`, with names and `parentIndex`; `extras` become `properties` under the same limits as Blender custom properties (nested objects are left out). Cameras and lights get the importer's 90° turn about X in `restMatrixZup`.
- **`EXT_mesh_gpu_instancing`** (TRANSLATION, ROTATION, SCALE): each instance becomes an object named `Node[i]`, a child of the instancing node (kind `EMPTY`), and carries the node's `properties`. Each instancing node also gets a collection in `rootCollection.children`. Instances share one geometry and draw instanced. Each instance's properties count against the 4 MB property budget, as separate Blender objects would.
- **Materials**: core `pbrMetallicRoughness` factors, base colour and normal textures (`TEXCOORD_0`), `emissiveFactor` with `KHR_materials_emissive_strength`. `BLEND` and `MASK` draw blended (no alpha cutoff). Metallic-roughness, emissive and occlusion textures are ignored and listed in `unsupportedShaderNodes`; `COLOR_0` is ignored.
- **Cameras and `KHR_lights_punctual`** convert as Blender's importer does (light units ÷ 683 lm/W).
- **Not supported**: Draco/meshopt compression or any other *required* extension (the load throws), external `.bin` buffers, sparse accessors and accessors without a buffer view, non-triangle primitives, and animation, skins and morph targets (drawn at rest and reported). Images given by `uri` go through `assetResolver`. Extensions the file uses but the loader ignores are listed in `diagnostics.unsupportedExtensions`.
- **Limits**: `maxTriangles` caps the unique triangles (default 2,000,000) and drawn triangles at 8× that; `maxDecompressedBytes` caps the unpacked geometry (default 256 MiB); 100,000 draw calls and 200,000 objects. Budgets are checked from the declared sizes before anything is read. Anything over a cap is left out and sets `truncatedByBudget`.
- **Bake**: a glb is never sent to the `BakeProvider`.

### Controlling Viewport, Camera & Post-Processing

```ts
// Shading: "auto" | "wireframe" | "clay" | "material"
viewer.setShading("material");

// Camera: "orbit" | "active" | "iso" | "front" | "right" | "top" | cameraIndex
viewer.setCamera("active");
viewer.setCamera(0);
viewer.frameBounds(); // fits the visible objects
viewer.frameObjects([3, 4], { padding: 0.2 });

// Camera poses are in Blender's Z-up world space; fovY is vertical, in degrees.
// From a three.js (Y-up) camera: Blender (x, y, z) = three.js (x, -z, y).
viewer.setCameraPose({ position: [12, -18, 9], target: [0, 0, 3], projection: "perspective", fovY: 45 });
viewer.setCameraPose({ position: [0, 0, 50], target: [0, 0, 0], projection: "orthographic", orthoScale: 40 });

// Keep two viewers on the same view (setCameraPose itself fires no event, so they don't echo)
a.addEventListener("blend-camera-change", (ev) => b.setCameraPose(ev.detail));

// Object visibility by index into viewer.manifest.objects
viewer.setObjectVisibility(2, false);

// Custom properties (obj["key"] in Blender, or glTF node extras) map objects to your own ids
const screens = viewer.manifest?.objects.filter((o) => o.properties?.term === "Screen");

// Per-object styles (colour in sRGB 0–1), e.g. colour by phase, ghost context, highlight a selection.
viewer.setObjectStyles(new Map([
  [3, { color: [0.85, 0.2, 0.2] }],
  [4, { opacity: 0.25 }],
  [5, { highlight: true }],          // or a colour: { highlight: [0.2, 0.6, 1] }
]));
viewer.setObjectStyle(4, null);      // back to the file's material
viewer.clearObjectStyles();

// Picking: the object, point and normal (Z-up) under a client-pixel position
const hit = viewer.pick(ev.clientX, ev.clientY, { pickThrough: 0.5 }); // skip glass and ghosted objects
viewer.pickThrough = 0.5; // the same, for blend-pick clicks
viewer.addEventListener("blend-pick", (ev) => {
  const { result, shiftKey } = ev.detail; // result: { objectIndex, objectName, drawCallIndex, point, normal, distance } | null
});

// Section planes (Z-up, at most 6): each keeps dot(normal, p) <= offset, so the normal points at
// the part cut away. Cuts apply in every shading mode, to shadows and to pick().
viewer.setClipPlanes([{ normal: [0, 0, 1], offset: 1.2 }]); // plan cut 1.2 m above z = 0
viewer.setSectionFill([0.12, 0.12, 0.13]);                  // solid cut faces (poché); null = hollow
viewer.setClipBox([-5, -5, 0], [5, 0, 3]);                  // cut-away view: keep what is inside
viewer.clearClipPlanes();

// Objects sharing a mesh and material (linked duplicates, collection instances) draw as one instanced call
console.log(viewer.getRenderStats()); // { drawCalls, shadowDrawCalls }

// HDR Post-Processing
viewer.setToneMapping("agx"); // "agx" | "aces" | "filmic" | "standard"
viewer.setBloomEnabled(true);

// Hide built-in HUD overlay for custom chrome or clean thumbnails
viewer.controls = "hidden";
viewer.grid = "hidden"; // no ground grid, in the viewport and in screenshot()

// Capture a PNG or JPEG screenshot
const png = await viewer.screenshot("image/png");
const jpg = await viewer.screenshot("image/jpeg", 0.92);
```

### Animation Playback

```ts
if (viewer.frameRange) {
  const [start, end] = viewer.frameRange;
  viewer.setFrame(start);
  viewer.play();
  // Later:
  viewer.pause();
  console.log("Stopped at frame:", viewer.currentFrame, "playing:", viewer.isPlaying);
}
```

### Typed Events (`BlendViewerEventMap`)

```ts
viewer.addEventListener("blend-load", (ev) => {
  const { manifest } = (ev as CustomEvent<{ manifest: ViewerManifest }>).detail;
  console.log(manifest.diagnostics);
});

viewer.addEventListener("blend-error", (ev) => {
  console.error((ev as CustomEvent<Error>).detail);
});

viewer.addEventListener("blend-baked", (ev) => {
  console.log("Baked GLB bytes:", (ev as CustomEvent<BakeResult>).detail.data.byteLength);
});
```

---

## 3. Headless WASM Engine (`BlendWasmEngine`)

Use `blend-viewer/engine` to parse `.blend` files in Node.js, Web Workers, or custom Three.js/Babylon.js/WebGPU renderers.

```ts
import { BlendWasmEngine, DEFAULT_WASM_URL } from "blend-viewer/engine";

// In browsers / bundlers, `source` defaults to DEFAULT_WASM_URL:
const engine = await BlendWasmEngine.instantiate();

// Or pass an explicit URL, ArrayBuffer, Uint8Array, or pre-compiled WebAssembly.Module:
// const engine = await BlendWasmEngine.instantiate(wasmBytes);

const session = engine.load(blendUint8Array, {
  maxTriangles: 750_000,
});

// Zero-copy Uint8Array view into WASM linear memory for all packed vertex/index/skin/morph buffers:
const arena = session.getGeometryArena();

// Access packed images (PNG/JPEG/WebP/HDR/etc.) or the embedded TEST thumbnail:
const imgBlob = session.getPackedImageBlob(0);
const hdrBytes = session.getPackedImageBytes(1);
const thumb = session.getThumbnailRgba();

// Always dispose when finished to free WASM linear memory!
session.dispose();
```

### Geometry Arena Memory Layout

Each entry in `manifest.drawCalls` references byte offsets into `session.getGeometryArena()`:

- `posOffset` / `normOffset`: `Float32Array` (`vertexCount * 3`)
- `uvOffset`: `Float32Array` (`vertexCount * 2`, or `null`)
- `colorOffset`: `Float32Array` (`vertexCount * 4` RGBA, or `null`)
- `jointsOffset` / `weightsOffset`: `Uint16Array` / `Float32Array` (`vertexCount * 4`, or `null` for unskinned meshes)
- `idxOffset`: `Uint32Array` (`indexCount`)
- `morphTargets`: array of `{ name, weight, deltaPosOffset }` (`Float32Array` of `vertexCount * 3` position deltas)

---

## 4. `SceneDiagnostics` & Fidelity Levels

Every parsed `.blend` or `.glb` returns `manifest.diagnostics: SceneDiagnostics`:

```ts
interface SceneDiagnostics {
  blenderVersion: string;          // e.g. "4.0.2" or "5.0.0"; "glTF 2.0" for a .glb
  fileFormatVersion: 0 | 1;        // 0 = Blender <= 4.5 (and any .glb), 1 = Blender 5.0+
  compression: "none" | "gzip" | "zstd";
  fidelity: "full" | "partial" | "base-only";
  stats: {
    objects: number;
    meshes: number;
    triangles: number;
    materials: number;
    packedImages: number;
    parseMs: number;
  };
  unsupportedModifiers: Array<{
    objectName: string;
    modifierName: string;
    modifierType: string;
    stackIndex: number;
  }>;
  unsupportedObjectTypes: Array<{ objectName: string; type: string }>;
  unsupportedShaderNodes: Array<{ materialName: string; nodeIdname: string }>;
  missingExternalFiles: string[];
  unsupportedAnimation?: Array<{ ownerName: string; detail: string }>;
  unsupportedExtensions?: string[]; // glTF only: extensions used but ignored
  truncatedByBudget: boolean;
  skippedCustomProperties: number; // over 4 KB strings, 1,024-element arrays, 256 per object or 4 MB in all
}
```

- **`full`**: All modifiers, object types, and shader nodes in the scene were evaluated cleanly on the client.
- **`partial`**: Scene rendered with one or more graceful approximations (e.g. an unsupported modifier triggered Graceful Modifier Stack Stop, an unpacked external texture is missing, or a complex node fell back).
- **`base-only`**: Major scene elements fell back to base geometry or clay shading.

---

## 5. `AssetResolver` & `BakeProvider`

### `AssetResolver`

```ts
type AssetResolver = (
  filepath: string
) => Promise<Blob | ArrayBuffer | Uint8Array | string | null>;
```

When a `.blend` references unpacked external textures (e.g. `//textures/brick.png` or `//hdri/studio.hdr`), `<blend-viewer>` calls `assetResolver(filepath)` and decodes the returned `Blob`, `ArrayBuffer`, `Uint8Array`, or URL `string` (including Radiance `.hdr` images). Each unpacked image is listed in `manifest.packedImages` with `byteLen: 0` and its `filepath`.

The path is read from the `.blend` file, so treat it as untrusted input: resolve it against a fixed base URL and return `null` for anything that lands outside it (`..`, absolute paths, other schemes). The package README has an example.

### `BakeProvider` & `HttpBakeProvider`

Implement `BakeProvider` for custom server-side rendering, or use the built-in `HttpBakeProvider` from `blend-viewer/bake-http`:

```ts
import { HttpBakeProvider } from "blend-viewer/bake-http";

viewer.bakeProvider = new HttpBakeProvider({
  endpoint: "https://bake.example.com/bake",
  headers: { Authorization: "Bearer ..." },
  policy: "partial", // "partial" | "base-only" | "always"
});
```

A reference stateless headless-Blender HTTP bake worker + `Dockerfile` is included in `packages/bake-http/` in the repository. It treats uploads as untrusted: Blender runs with embedded scripts disabled, a stripped environment, a timeout (`BAKE_TIMEOUT_MS`, 120 s) and a concurrency cap (`MAX_CONCURRENT_BAKES` 2, `MAX_QUEUED_BAKES` 16, then `503`), and the GLB cache is size-capped (`CACHE_MAX_BYTES`, 2 GiB). Set `BAKE_TOKEN` to require `Authorization: Bearer <token>`. A token placed in browser code is visible to every visitor, so it gates casual use, not a determined caller; also restrict `CORS_ORIGIN`. Run the worker in its own container with memory and PID limits (see the Dockerfile header).

---

## 6. Utility Exports

| Export | Description |
|---|---|
| `SceneAnimator` | Evaluates Blender Actions, F-Curves, `FMod_Cycles`, multi-track NLA strips, Drivers, Armature Pose matrices (LBS & DQS), Constraints, and CCD/Pole-Target IK for any frame number. |
| `evaluateFCurve(fcurve, frame)` | Evaluates a single Bezier/Linear/Constant F-Curve (including `CYCLES` extrapolation). |
| `evaluateDriverExpression(expr, vars)` | 100% sandboxed recursive-descent arithmetic/trig expression evaluator (zero `eval` or `Function`). |
| `decodeRadianceHdr(bytes)` | Clean-room Radiance `.hdr` (RGBE / adaptive RLE) decoder returning `Float32Array` RGBA data. |
| `isGlb(bytes)` / `loadGlb(bytes, options?)` | Detects binary glTF and loads it as a `LoadedBlendSession` (manifest plus geometry arena), as the element does. Pure JS. |
| `parseGlb(buffer)` | Minimal binary glTF 2.0 (`.glb`) parser used for `BakeProvider` hot-swaps. |
| `WebGL2Renderer` | Standalone WebGL2 PBR/HDR/Shadow/Skinning renderer if you want to drive a `<canvas>` directly without the Shadow DOM HUD. |

---

## 7. Bundler & CSP Notes

- **Vite:** Works out of the box. If using Vite dev pre-bundling and WASM URL resolution is rewritten, add `optimizeDeps: { exclude: ["blend-viewer"] }` to `vite.config.ts` or pass `wasm-src` using `import wasmUrl from "blend-viewer/wasm?url"`.
- **Webpack 5 / esbuild / Rollup:** Automatically copies `wasm/blend_wasm.wasm` via `new URL("../wasm/blend_wasm.wasm", import.meta.url)`.
- **Content Security Policy (CSP):** Because `blend_wasm.wasm` has zero imports and uses standard `WebAssembly.instantiateStreaming`, include `'wasm-unsafe-eval'` in `script-src` when enforcing strict CSP.
