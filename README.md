# blend-view

Clean-room, pure-Rust → WebAssembly `.blend` reader/evaluator and embeddable `<blend-viewer>` Web Component.

- **Zero-import WASM binary:** `162.7 KB` gzipped (`381.8 KB` raw) — zero WASI, zero `wasm-bindgen`, zero image codecs in WASM.
- **Total embed payload (JS + WASM gzipped):** `180.7 KB` (`18.0 KB` custom WebGL2 + Shadow DOM Web Component + `162.7 KB` WASM).
- **Multi-version `.blend` support:** Uncompressed, Gzip, and seekable/concatenated Zstd; Format **v0** (Blender ≤ 4.5, `BHead4` / `SmallBHead8`, LE/BE) and **v1** (Blender 5.0+, 17-byte header + `LargeBHead8`); per-ID scoped `DATA` pointer resolution; all **3 mesh storage eras** (5.0+ `AttributeStorage`, 3.6–4.x `CustomData`, pre-3.6 `MVert`/`MPoly`/`MLoop`).
- **Progressive Fidelity Wave 1 (Milestone 3):**
  - **Collection Instances** (`OB_EMPTY` with `instance_collection` / `dup_group` + `instance_offset`) with zero-copy GPU buffer sharing.
  - **Curves & 3D Text** (`OB_CURVES_LEGACY` Bezier / Poly / NURBS splines with Bishop-frame tube bevel sweep, extrusion, and 2D filled caps; `OB_FONT` clean-room extruded 3D vector typography).
  - **Top 5 Clean-Room Modifiers:** `Mirror` (multi-axis bisect + weld + UV mirror), `Array` (constant/relative/object offset), `Solidify` (shell extrusion + boundary rim), `Subsurf` (Catmull-Clark with limit-surface projection + Simple), and `Bevel` (edge & vertex bevel with multi-segment superellipse profile).
  - **Graceful Modifier Stack Stop:** Evaluates supported modifiers sequentially, stops cleanly at the first unsupported modifier (e.g. Geometry Nodes), and reports exact skipped `stackIndex` entries in `SceneDiagnostics`.
- **Shading & Fallback:** Polygon-boundary Wireframe, Blender-style Studio MatCap Clay with screen-space curvature cavity, and Metallic-Roughness PBR with procedural studio IBL + lazy `createImageBitmap` packed textures — plus structured `SceneDiagnostics` and a typed `BakeProvider` hot-swap seam (`NoopBakeProvider` stub by default).
- **Permissively licensed:** Clean-room implementation (`MIT OR Apache-2.0`).

---

## Workspace Layout

```text
blend-view/
├── Cargo.toml                  # Workspace (opt-level="z", lto=true, codegen-units=1)
├── crates/
│   ├── blend-dna/              # Decompression (zstd/gzip), v0/v1 headers, BHead, per-ID DATA table, SDNA, TEST thumbnail
│   ├── blend-scene/            # 3-era Mesh, Curves/Fonts, Collection Instances, typed Modifiers, Principled BSDF, SceneDiagnostics
│   ├── blend-eval/             # N-gon ear-clipping, Curve/Font mesh eval, Top 5 Modifiers + stack stop, GPU arena packer, GLB export
│   ├── blend-cli/              # Native CLI: inspect, dump-ir [--raw-ir], export-glb, corpus-test
│   └── blend-wasm/             # Zero-import wasm32-unknown-unknown C-ABI
├── packages/
│   └── blend-viewer/           # TypeScript library, custom WebGL2 renderer, <blend-viewer> Web Component, demo playground
├── fixtures/
│   └── generate_corpus.py      # Headless Blender 20-fixture golden corpus & depsgraph reference generator
└── scripts/
    └── build-wasm.sh           # Reproducible release WASM build + zero-import & size budget gate
```

---

## Quick Start

### 1. Run Rust Unit Tests & 21-Fixture Corpus Parity Suite
```bash
# Generate the 20-fixture Blender golden corpus (requires headless Blender)
blender --background --python fixtures/generate_corpus.py -- fixtures/generated

# Run Rust unit + Era 1/3 + truncation/corruption tests
cargo test --workspace

# Verify bounding-box, triangle count, modifier stack, and diagnostics parity across the corpus
cargo run -p blend-cli -- corpus-test fixtures/generated
```

### 2. Build WASM + `<blend-viewer>` Bundle
```bash
./scripts/build-wasm.sh
npm --prefix packages/blend-viewer install
npm --prefix packages/blend-viewer run typecheck
npm --prefix packages/blend-viewer run build
npm --prefix packages/blend-viewer test
```

### 3. Embed `<blend-viewer>`
```html
<script type="module" src="./packages/blend-viewer/dist/blend-viewer.js"></script>

<blend-viewer
  src="/models/flange.blend"
  wasm-src="./packages/blend-viewer/wasm/blend_wasm.wasm"
  shading="auto"
  outliner="collapsed"
  diagnostics="badge"
  camera="orbit"
></blend-viewer>
```

---

## Measured Budgets (Through Milestone 3)

| Metric | Budget | Measured |
|---|---:|---:|
| WASM payload (gzipped) | ≤ 600 KB | **162.7 KB** (381.8 KB raw) |
| Total JS + WASM embed (gzipped) | ≤ 800 KB | **180.7 KB** (18.0 KB JS + 162.7 KB WASM) |
| WASM imports | 0 | **0** |
| Corpus parity tests | 100% | **21 / 21 passing** |