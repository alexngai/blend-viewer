# blend-view

Clean-room, pure-Rust → WebAssembly `.blend` reader/evaluator and embeddable `<blend-viewer>` Web Component.

- **Zero-import WASM binary:** `193.2 KB` gzipped (`462.3 KB` raw) — zero WASI, zero `wasm-bindgen`, zero image codecs in WASM.
- **Total embed payload (JS + WASM gzipped):** `217.1 KB` (`23.9 KB` custom WebGL2 + Shadow DOM Web Component + `193.2 KB` WASM).
- **Multi-version `.blend` support:** Uncompressed, Gzip, and seekable/concatenated Zstd; Format **v0** (Blender ≤ 4.5, `BHead4` / `SmallBHead8`, LE/BE) and **v1** (Blender 5.0+, 17-byte header + `LargeBHead8`); per-ID scoped `DATA` pointer resolution; all **3 mesh storage eras** (5.0+ `AttributeStorage`, 3.6–4.x `CustomData`, pre-3.6 `MVert`/`MPoly`/`MLoop`).
- **Progressive Fidelity Wave 1 (Milestone 3):**
  - **Collection Instances** (`OB_EMPTY` with `instance_collection` / `dup_group` + `instance_offset`) with zero-copy GPU buffer sharing.
  - **Curves & 3D Text** (`OB_CURVES_LEGACY` Bezier / Poly / NURBS splines with Bishop-frame tube bevel sweep, extrusion, and 2D filled caps; `OB_FONT` clean-room extruded 3D vector typography).
  - **Top 5 Clean-Room Modifiers:** `Mirror` (multi-axis bisect + weld + UV mirror), `Array` (constant/relative/object offset), `Solidify` (shell extrusion + boundary rim), `Subsurf` (Catmull-Clark with limit-surface projection + Simple), and `Bevel` (edge & vertex bevel with multi-segment superellipse profile).
  - **Graceful Modifier Stack Stop:** Evaluates supported modifiers sequentially, stops cleanly at the first unsupported modifier (e.g. Geometry Nodes), and reports exact skipped `stackIndex` entries in `SceneDiagnostics`.
- **Progressive Fidelity Wave 2 (Milestone 4):**
  - **`bNodeTree` → GLSL ES 3.0 Subset Transpiler:** Compiles upstream shader graphs (`UVMap`, `TexCoord`, `Mapping`, `ImageTexture`, `Mix`/`MixRGB`, `ColorRamp`, `Math`, `VectorMath`, `Separate/CombineXYZ`, `Bump`, `NormalMap`, procedural 3D `Noise`, `Voronoi`, `Checker`, `Gradient`) into cached per-material WebGL2 fragment shaders with safe fallback to standard PBR.
  - **Armature Skinning & Timeline Animation:** Parses `bArmature` bone hierarchies, `bPoseChannel` rest poses, `MDeformVert` vertex weights, and `Action`/`FCurve` keyframes (classic `bAction.curves` + Blender 4.4+ layered Actions/Slots fallback) with real-time GPU linear-blend skinning (`uBoneMatrices[64]`) and an interactive **Timeline Playback Bar** (Play/Pause, frame scrubber, FPS badge, Spacebar shortcut).
  - **Optional HTTP Bake Provider (`@blend-viewer/bake-http`):** Concrete `HttpBakeProvider` + stateless headless-Blender Docker worker (`blender --background --python bake.py`) with SHA-256 content-hash `.glb` caching.
- **Shading & Fallback:** Polygon-boundary Wireframe, Blender-style Studio MatCap Clay with screen-space curvature cavity, and Metallic-Roughness PBR with procedural studio IBL + lazy `createImageBitmap` packed textures — plus structured `SceneDiagnostics` and camera-preserving `.glb` hot-swap.
- **Permissively licensed:** Clean-room implementation (`MIT OR Apache-2.0`).

---

## Workspace Layout

```text
blend-view/
├── Cargo.toml                  # Workspace (opt-level="z", lto=true, codegen-units=1)
├── crates/
│   ├── blend-dna/              # Decompression (zstd/gzip), v0/v1 headers, BHead, per-ID DATA table, SDNA, TEST thumbnail
│   ├── blend-scene/            # 3-era Mesh, Deform weights, Curves/Fonts, Collection Instances, Modifiers, ShaderGraph GLSL transpiler, Armatures/Actions
│   ├── blend-eval/             # N-gon ear-clipping, Curve/Font mesh eval, Top 5 Modifiers + Armature skinning pack, GPU arena packer, GLB export
│   ├── blend-cli/              # Native CLI: inspect, dump-ir [--raw-ir], export-glb, corpus-test
│   └── blend-wasm/             # Zero-import wasm32-unknown-unknown C-ABI
├── packages/
│   ├── blend-viewer/           # TypeScript library, custom WebGL2 renderer (graph shaders, GPU skinning, F-Curve playback), <blend-viewer> Web Component
│   └── bake-http/              # @blend-viewer/bake-http: HttpBakeProvider + stateless headless-Blender HTTP worker + Dockerfile
├── fixtures/
│   └── generate_corpus.py      # Headless Blender 23-fixture golden corpus & depsgraph/animation reference generator
└── scripts/
    └── build-wasm.sh           # Reproducible release WASM build + zero-import & size budget gate
```

---

## Quick Start

### 1. Run Rust Unit Tests & 24-Test Corpus Parity Suite
```bash
# Generate the 23-fixture Blender golden corpus (requires headless Blender)
blender --background --python fixtures/generate_corpus.py -- fixtures/generated

# Run Rust unit + Era 1/3 + truncation/corruption tests
cargo test --workspace

# Verify bounding-box, triangle count, modifier stack, shader graph, and animation extraction parity
cargo run -p blend-cli -- corpus-test fixtures/generated
```

### 2. Build WASM, `<blend-viewer>`, and `@blend-viewer/bake-http`
```bash
./scripts/build-wasm.sh
npm --prefix packages/blend-viewer install
npm --prefix packages/blend-viewer run typecheck
npm --prefix packages/blend-viewer run build
npm --prefix packages/blend-viewer test

# Optional: test @blend-viewer/bake-http against local headless Blender
npm --prefix packages/bake-http run typecheck
npm --prefix packages/bake-http run build
npm --prefix packages/bake-http test
```

### 3. Embed `<blend-viewer>` (Zero-Backend Default + Optional Bake Seam)
```html
<script type="module" src="./packages/blend-viewer/dist/blend-viewer.js"></script>

<blend-viewer
  id="viewer"
  src="/models/flange.blend"
  wasm-src="./packages/blend-viewer/wasm/blend_wasm.wasm"
  shading="auto"
  outliner="collapsed"
  diagnostics="badge"
  camera="orbit"
></blend-viewer>

<script type="module">
  // Optional: attach @blend-viewer/bake-http for server-side headless-Blender fallback
  // import { HttpBakeProvider } from "./packages/bake-http/dist/index.js";
  // document.querySelector("#viewer").bakeProvider = new HttpBakeProvider({
  //   endpoint: "https://bake.example.com/bake",
  // });
</script>
```

---

## Measured Budgets (Through Milestone 4)

| Metric | Budget | Measured |
|---|---:|---:|
| WASM payload (gzipped) | ≤ 600 KB | **193.2 KB** (462.3 KB raw) |
| Total JS + WASM embed (gzipped) | ≤ 800 KB | **217.1 KB** (23.9 KB JS + 193.2 KB WASM) |
| WASM imports | 0 | **0** |
| Corpus parity tests | 100% | **24 / 24 passing** |
| Animation & GPU skinning parity | 100% | **All sampled frames verified vs Blender depsgraph** |