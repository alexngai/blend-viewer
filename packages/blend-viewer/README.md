# blend-viewer

Embeddable, clean-room **pure-Rust → WebAssembly** `.blend` parser/evaluator and **WebGL2 `<blend-viewer>` Web Component**.

Drop any Blender `2.8 – 5.x` `.blend` file (uncompressed, Gzip, or Zstd) directly into the browser — **zero backend required**, **zero runtime npm dependencies**, **zero WASM imports**, and **< 300 KB gzipped** total (JS + WASM).

<table>
  <tr>
    <td width="50%"><img src="https://raw.githubusercontent.com/alexngai/blend-viewer/main/docs/images/hdri.jpg" alt="Chrome and gold spheres and a glowing ring lit by an HDRI"><br><sub>HDRI image-based lighting, bloom and AgX tone mapping</sub></td>
    <td width="50%"><img src="https://raw.githubusercontent.com/alexngai/blend-viewer/main/docs/images/shading.jpg" alt="Clearcoat and glass spheres on a procedural brick floor"><br><sub>Node materials and shadow maps</sub></td>
  </tr>
  <tr>
    <td><img src="https://raw.githubusercontent.com/alexngai/blend-viewer/main/docs/images/geonodes.jpg" alt="Instanced trees from Geometry Nodes and a baked cloth banner"><br><sub>Geometry Nodes instancing and baked cloth</sub></td>
    <td><img src="https://raw.githubusercontent.com/alexngai/blend-viewer/main/docs/images/rigging.jpg" alt="Skinned arm bent by IK next to constrained objects"><br><sub>Skinning, IK, shape keys and constraints</sub></td>
  </tr>
</table>

Screenshots of `<blend-viewer>` rendering `.blend` files in the browser. More in the [gallery](https://github.com/alexngai/blend-viewer#gallery).

---

## Highlights

- **Tiny, zero-dependency embed:** `259 KB` gzipped zero-import Rust WASM + `40 KB` gzipped custom WebGL2 renderer & Shadow DOM Web Component (`~299 KB` total).
- **All `.blend` formats & eras:** Uncompressed, Gzip, and Zstd; Format v0 (Blender ≤ 4.5, LE/BE) and Format v1 (Blender 5.0+); all 3 mesh storage eras (`AttributeStorage`, `CustomData`, `MVert`/`MPoly`/`MLoop`).
- **Rich Geometry & 30+ Modifiers:** Meshes (N-gon ear-clipping), Collection Instances, Bezier/Poly/NURBS Curves & 3D Text, MetaBalls, NURBS Surfaces, Point Clouds, Hair Curves, Grease Pencil (legacy & v3), Volumes, Lattices, 30 clean-room modifiers, a 17-op **Geometry Nodes** evaluator, and baked **Cloth / Soft Body** `PointCache` playback.
- **PBR Shading, Lighting & Post-Processing:** `bNodeTree` → GLSL ES 3.0 transpiler (Principled BSDF, Clearcoat, Glass/Transmission, SSS, Sheen, Volumes, Nishita Sky, procedural Noise/Voronoi/Wave/Brick/Magic/Checker/Gradient, Bump/NormalMap), Dual `1024×1024` PCF Shadow Maps, clean-room Radiance `.hdr` (RGBE) mipmapped IBL & Skybox, quarter-res HDR Bloom, and **AgX / ACES / Filmic / Standard** tone mapping.
- **Animation & Rigging:** Classic & Blender 4.4+ layered Actions, Bezier/Linear/Constant F-Curves, `FMod_Cycles`, multi-track NLA blending, GPU Linear Blend & **Dual-Quaternion Skinning** (`Preserve Volume`), Shape Keys with live normal recomputation, Constraints + 2-Bone/CCD IK with Pole Targets, and a 100% sandboxed arithmetic Driver evaluator (zero `eval`).
- **glTF too:** `loadUrl`, `loadBuffer` and `loadFile` also load binary glTF (`.glb`) in plain JS, with `EXT_mesh_gpu_instancing` (drawn instanced), node `extras` as `properties`, cameras and `KHR_lights_punctual`; picking, styles and section planes work the same. See [API.md](../../docs/API.md#loading-gltf-glb).
- **Honest Diagnostics & Optional Bake Seam:** Surfaces exact fidelity status (`full` / `partial` / `base-only`) and supports an optional `BakeProvider` (including built-in `HttpBakeProvider`) to hot-swap a server-baked `.glb` while preserving camera state.

---

## Installation

```bash
npm install blend-viewer
```

Or load directly from an ESM CDN with zero build step:

```html
<script type="module" src="https://esm.sh/blend-viewer"></script>
<blend-viewer src="/models/scene.blend" style="height: 520px;"></blend-viewer>
```

---

## Quick Start

### 1. Declarative HTML

```html
<script type="module">
  import "blend-viewer";
</script>

<blend-viewer
  id="viewer"
  src="/models/flange.blend"
  shading="auto"
  tone-mapping="agx"
  bloom="true"
  outliner="collapsed"
  diagnostics="badge"
  camera="orbit"
  style="width: 100%; height: 560px;"
></blend-viewer>
```

### 2. Programmatic JavaScript / TypeScript

```ts
import "blend-viewer";
import type { BlendViewerElement } from "blend-viewer";

const viewer = document.querySelector<BlendViewerElement>("#viewer")!;

viewer.addEventListener("blend-load", (e) => {
  const { manifest } = e.detail;
  console.log(
    `Loaded ${manifest.sceneName} (${manifest.diagnostics.stats.triangles} tris, fidelity=${manifest.diagnostics.fidelity})`
  );
  if (viewer.frameRange) {
    viewer.play();
  }
});

viewer.addEventListener("blend-error", (e) => {
  console.error("Failed to load .blend:", e.detail);
});

// Load from a File input, ArrayBuffer, or URL
await viewer.loadUrl("/models/character.blend", {
  maxTriangles: 500_000,
});

// Control camera, shading, playback, and capture a PNG screenshot
viewer.setCamera("iso");
viewer.setShading("material");
viewer.setToneMapping("agx");
const pngBlob = await viewer.screenshot("image/png");
```

### 3. React / Next.js / Vite

In Vite, Webpack 5, and esbuild, `blend-viewer` automatically resolves `blend_wasm.wasm` via `import.meta.url`. Vite's dev-server dependency pre-bundling moves the JS away from the `.wasm`; if it 404s under `vite dev`, add `optimizeDeps: { exclude: ["blend-viewer"] }` to your Vite config or point the `wasm-src` attribute at a copy you serve. In SSR frameworks (Next.js, Nuxt, SvelteKit), import `blend-viewer` inside a client effect or dynamic import:

```tsx
import { useEffect, useRef } from "react";
import type { BlendViewerElement } from "blend-viewer";

export function BlendPreview({ src }: { src: string }) {
  const ref = useRef<BlendViewerElement>(null);

  useEffect(() => {
    void import("blend-viewer");
  }, []);

  return (
    <blend-viewer
      ref={ref}
      src={src}
      shading="auto"
      style={{ width: "100%", height: 520 }}
    />
  );
}
```

### 4. Headless Parsing (Node.js / Web Workers / SSR)

Use the side-effect-free `blend-viewer/engine` subpath to inspect `.blend` files without registering any DOM custom elements:

```ts
import { readFile } from "node:fs/promises";
import { BlendWasmEngine } from "blend-viewer/engine";

const wasmBytes = await readFile(new URL(import.meta.resolve("blend-viewer/wasm")));
const engine = await BlendWasmEngine.instantiate(wasmBytes);

const blendBytes = await readFile("./scene.blend");
const session = engine.load(new Uint8Array(blendBytes));

console.log(session.manifest.diagnostics);
console.log("Objects:", session.manifest.objects.map((o) => o.name));
console.log("Geometry arena bytes:", session.getGeometryArena().byteLength);

session.dispose();
```

### 5. Resolving Unpacked External Textures (`assetResolver`)

```ts
const assetBase = new URL("/assets/", location.href);

viewer.assetResolver = async (filepath) => {
  // e.g. filepath === "//textures/albedo.png". It comes from the .blend file, so treat it as
  // untrusted: resolve it, then refuse anything that escapes assetBase ("..", "/etc", "https:").
  const url = new URL(filepath.replace(/^\/\//, "").replaceAll("\\", "/"), assetBase);
  if (!url.href.startsWith(assetBase.href)) return null;
  const res = await fetch(url);
  return res.ok ? res.blob() : null;
};
```

Set the resolver before loading (or pass it in `loadUrl(url, { assetResolver })`); setting it later re-requests the missing textures.

### 6. Optional Server-Side Bake Fallback (`blend-viewer/bake-http`)

```ts
import { HttpBakeProvider } from "blend-viewer/bake-http";

viewer.bakeProvider = new HttpBakeProvider({
  endpoint: "https://bake.example.com/bake",
  policy: "partial", // "partial" | "base-only" | "always"
});
```

---

## `<blend-viewer>` API Reference

### Attributes & Properties

| HTML Attribute | JS Property | Type | Default | Description |
|---|---|---|---|---|
| `src` | `src` | `string \| null` | `null` | URL to a `.blend` file to fetch and display. |
| `wasm-src` | `wasmSrc` | `string \| null` | bundled WASM | Optional override URL for `blend_wasm.wasm`. |
| `shading` | `shading` | `"auto" \| "wireframe" \| "clay" \| "material"` | `"auto"` | Viewport shading mode (`auto` chooses `material` when materials exist, else `clay`). |
| `tone-mapping` | `toneMapping` | `"agx" \| "aces" \| "filmic" \| "standard"` | `"agx"` | HDR post-processing tone-mapping curve (seeded from Blender's `Scene.view_settings`). |
| `bloom` | `bloom` | `boolean` | `true` | Enables or disables quarter-resolution HDR Bloom (`bloom="false"` to disable). |
| `camera` | — | `"orbit" \| "active" \| "iso" \| "front" \| "right" \| "top"` | `"orbit"` | Initial camera mode (`active` uses Blender's active scene camera). |
| `outliner` | — | `"collapsed" \| "open"` | `"collapsed"` | Initial state of the scene Outliner panel. |
| `diagnostics` | — | `"badge" \| "open" \| "hidden"` | `"badge"` | Visibility of the fidelity badge and diagnostics drawer. |
| `controls` | `controls` | `"visible" \| "hidden"` | `"visible"` | Hides the built-in HUD overlay when `"hidden"` (ideal for thumbnails or custom UI). |
| `grid` | `grid` | `"visible" \| "hidden"` | `"visible"` | Hides the ground grid when `"hidden"`, in the viewport and in `screenshot()`. |
| `auto-bake` | — | boolean attr | `false` | Automatically runs `bakeProvider.bake()` when `fidelity !== "full"`. |
| — | `assetResolver` | `AssetResolver \| null` | `null` | Async hook to resolve unpacked external texture filepaths. |
| — | `bakeProvider` | `BakeProvider` | `NoopBakeProvider` | Optional server-side `.glb` bake provider. |
| — | `pickThrough` | `number` | `0` | `pickThrough` for `blend-pick` clicks (see `pick`). |

### Read-Only Properties

| Property | Type | Description |
|---|---|---|
| `manifest` | `ViewerManifest \| null` | Parsed scene IR manifest for the loaded `.blend`. |
| `diagnostics` | `SceneDiagnostics \| null` | Fidelity level, stats, unsupported modifiers/nodes/objects, missing files. |
| `isPlaying` | `boolean` | Whether timeline animation playback is currently active. |
| `currentFrame` | `number` | Current Blender timeline frame. |
| `frameRange` | `[number, number] \| null` | `[frameStart, frameEnd]` if animated, else `null`. |

### Methods

| Method | Signature | Description |
|---|---|---|
| `loadUrl` | `(url: string, options?: LoadOptions) => Promise<ViewerManifest>` | Fetches and loads a `.blend` or `.glb` from a URL. |
| `loadBuffer` | `(data: ArrayBuffer \| Uint8Array, options?: LoadOptions) => Promise<ViewerManifest>` | Loads a `.blend` or `.glb` directly from memory. |
| `loadFile` | `(file: File \| Blob, options?: LoadOptions) => Promise<ViewerManifest>` | Loads a `.blend` or `.glb` from a browser `File` or `Blob`. |
| `setShading` | `(mode: ShadingMode) => void` | Changes viewport shading mode. |
| `setCamera` | `(target: CameraPreset \| "active" \| "orbit" \| number) => void` | Switches to a preset, `"orbit"`, `"active"`, or scene camera index. |
| `frameBounds` | `() => void` | Frames the orbit camera to fit the visible objects. |
| `frameObjects` | `(indices: number[], options?: { padding?: number }) => void` | Frames the given objects (indices into `manifest.objects`), keeping the view direction. |
| `focusObject` | `(index: number) => void` | Frames one object. |
| `setCameraPose` | `(pose: CameraPose) => void` | Places the orbit camera: `{ position, target, projection, fovY?, orthoScale?, near?, far? }` in Blender Z-up world space, `fovY` in degrees. |
| `getCameraPose` | `() => CameraPose \| null` | The current view (scene cameras included) as a `CameraPose`. |
| `setObjectVisibility` | `(objectIndex: number, visible: boolean) => void` | Shows or hides an object by its index in `manifest.objects`. |
| `setObjectStyle` | `(objectIndex: number, style: ObjectStyle \| null) => void` | Overrides an object's look: `{ color?, opacity?, highlight? }` (`color` in sRGB 0–1, `highlight` `true` or a colour). `null` restores the file's material. Cleared when a new file loads. |
| `setObjectStyles` | `(entries: Iterable<[number, ObjectStyle \| null]>) => void` | Several styles in one call and one redraw (a `Map` works). |
| `clearObjectStyles` | `() => void` | Removes every style. |
| `pick` | `(clientX: number, clientY: number, options?: { pickThrough?: number }) => PickResult \| null` | The visible object under a point in client pixels: `{ objectIndex, objectName, drawCallIndex, point, normal, distance }`, Z-up. `pickThrough` skips objects less opaque than it (glass, ghosted objects). |
| `setClipPlanes` | `(planes: ClipPlane[] \| null) => void` | Section planes in Z-up world space, at most 6: `{ normal, offset }` keeps `dot(normal, p) <= offset` (the normal points at the part cut away). Applies in every shading mode, to shadows and to `pick`. Kept across loads. |
| `setClipBox` | `(min: [x, y, z], max: [x, y, z]) => void` | Keeps only what is inside a Z-up box (6 planes). |
| `clearClipPlanes` | `() => void` | Removes the cut. |
| `setSectionFill` | `(color: [r, g, b] \| null) => void` | Fills cut faces in a flat sRGB colour (poché), or `null` for hollow cuts (default). Assumes closed meshes that don't overlap: an open surface seen from behind through a cut also takes the fill, and overlapping solids show their inner faces in the cut. Tone-mapped in material shading. |
| `getRenderStats` | `() => RenderStats \| null` | `{ drawCalls, shadowDrawCalls }` for the last frame. Objects that share a mesh and material draw as one instanced call. |
| `setToneMapping` | `(mode: ToneMappingMode) => void` | Sets HDR tone-mapping curve. |
| `setBloomEnabled` | `(enabled: boolean) => void` | Toggles HDR Bloom post-processing. |
| `play` / `pause` | `() => void` | Starts or pauses timeline animation playback. |
| `setFrame` | `(frame: number) => void` | Seeks animation to a specific Blender frame. |
| `screenshot` | `(type?: string, quality?: number) => Promise<Blob \| null>` | Renders and captures the WebGL2 viewport as an image `Blob`. |
| `triggerBake` | `() => Promise<void>` | Invokes `bakeProvider.bake()` and hot-swaps the returned `.glb`. |

### Custom Events

| Event | `event.detail` | Description |
|---|---|---|
| `blend-load` | `{ manifest: ViewerManifest }` | Fired after a `.blend` file is parsed and uploaded to WebGL2. |
| `blend-error` | `Error` | Fired if fetching or parsing fails. |
| `blend-baked` | `BakeResult` | Fired after a `BakeProvider` `.glb` has been hot-swapped. |
| `blend-pick` | `{ result: PickResult \| null, shiftKey, ctrlKey, altKey, metaKey }` | A left click that didn't drag; `result` is `null` on empty space. |
| `blend-camera-change` | `CameraPose` | The view changed (orbit, zoom, presets, framing, resize), at most once a frame. Not fired for `setCameraPose`, so two viewers can follow each other. |

### CSS Custom Properties

```css
blend-viewer {
  --bv-bg: #1e2024;
  --bv-fg: #e6e8ec;
  --bv-radius: 12px;
}
```

### Package Entry Points

| Import Path | Side Effects | Contents |
|---|---|---|
| `blend-viewer` | Registers `<blend-viewer>` | Full Web Component, `WebGL2Renderer`, `BlendWasmEngine`, `HttpBakeProvider`, and all types. |
| `blend-viewer/engine` | None (SSR/Node-safe) | `BlendWasmEngine`, `DEFAULT_WASM_URL`, `SceneAnimator`, `evaluateDriverExpression`, `decodeRadianceHdr`, `parseGlb`, `HttpBakeProvider`, types. |
| `blend-viewer/bake-http` | None | `HttpBakeProvider` & `HttpBakeProviderOptions`. |
| `blend-viewer/wasm` | — | Raw `blend_wasm.wasm` binary asset for custom bundler / CDN pipelines. |

---

## Documentation & License

- Full TypeScript API & architecture guide: [docs/API.md](https://github.com/alexngai/blend-viewer/blob/main/docs/API.md)
- Implementation roadmap (M0–M12): [ROADMAP.md](https://github.com/alexngai/blend-viewer/blob/main/ROADMAP.md)
- Dual-licensed under **`MIT OR Apache-2.0`** (100% clean-room implementation).
