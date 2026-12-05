# blend-view

Clean-room, pure-Rust → WebAssembly `.blend` reader/evaluator and embeddable `<blend-viewer>` Web Component.

- **Zero-import WASM binary:** `123.9 KB` gzipped (`289 KB` raw) — zero WASI, zero `wasm-bindgen`, zero image codecs in WASM.
- **Total embed payload (JS + WASM gzipped):** `~142 KB` (custom lightweight WebGL2 renderer + Shadow DOM Web Component).
- **Multi-version `.blend` support:** Uncompressed, Gzip, and seekable/concatenated Zstd; Format **v0** (Blender ≤ 4.5, `BHead4` / `SmallBHead8`, LE/BE) and **v1** (Blender 5.0+, 17-byte header + `LargeBHead8`); per-ID scoped `DATA` pointer resolution; all **3 mesh storage eras** (5.0+ `AttributeStorage`, 3.6–4.x `CustomData`, pre-3.6 `MVert`/`MPoly`/`MLoop`).
- **Progressive fidelity with honest diagnostics:** Wireframe (polygon boundaries), Blender-style studio MatCap Clay with screen-space curvature cavity, and Metallic-Roughness PBR with procedural studio IBL + lazy `createImageBitmap` packed textures — plus structured `SceneDiagnostics` and a typed `BakeProvider` hot-swap seam (`NoopBakeProvider` stub by default).
- **Permissively licensed:** Clean-room implementation (`MIT OR Apache-2.0`).

---

## Workspace Layout

```text
blend-view/
├── Cargo.toml                  # Workspace (opt-level="z", lto=true, codegen-units=1)
├── crates/
│   ├── blend-dna/              # Decompression (zstd/gzip), v0/v1 headers, BHead, per-ID DATA table, SDNA, TEST thumbnail
│   ├── blend-scene/            # 3-era Mesh extraction, Outliner tree, transforms, cameras, lights, Principled BSDF, SceneDiagnostics
│   ├── blend-eval/             # N-gon ear-clipping, flat/smooth split normals, Z-up->Y-up, GPU arena packer, GLB export
│   ├── blend-cli/              # Native CLI: inspect, dump-ir, export-glb, corpus-test
│   └── blend-wasm/             # Zero-import wasm32-unknown-unknown C-ABI
├── packages/
│   └── blend-viewer/           # TypeScript library, custom WebGL2 renderer, <blend-viewer> Web Component, demo playground
├── fixtures/
│   └── generate_corpus.py      # Headless Blender golden corpus & reference .glb/.json generator
└── scripts/
    └── build-wasm.sh           # Reproducible release WASM build + zero-import & size budget gate
```

---

## Quick Start

### 1. Run Rust Unit Tests & Corpus Parity Suite
```bash
# Generate the 12-fixture Blender golden corpus (requires headless Blender)
blender --background --python fixtures/generate_corpus.py -- fixtures/generated

# Run Rust unit + truncation/corruption tests
cargo test --workspace

# Verify bounding-box (< 1e-4), triangle count, and diagnostics parity across the corpus
cargo run -p blend-cli -- corpus-test fixtures/generated
```

### 2. Build WASM + `<blend-viewer>` Bundle
```bash
chmod +x scripts/build-wasm.sh
./scripts/build-wasm.sh
npm --prefix packages/blend-viewer install
npm --prefix packages/blend-viewer run typecheck
npm --prefix packages/blend-viewer run build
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

### 4. CLI Usage
```bash
cargo run -p blend-cli -- inspect model.blend [--json] [--sdna Mesh]
cargo run -p blend-cli -- dump-ir model.blend
cargo run -p blend-cli -- export-glb model.blend out.glb
cargo run -p blend-cli -- corpus-test fixtures/generated
```

---

## Measured MVP Budgets

| Metric | Budget | Measured |
|---|---:|---:|
| WASM payload (gzipped) | ≤ 600 KB | **123.9 KB** (289 KB raw) |
| Total JS + WASM embed (gzipped) | ≤ 800 KB | **141.7 KB** (17.8 KB JS + 123.9 KB WASM) |
| WASM imports | 0 | **0** |
| Corpus parity tests | 100% | **13 / 13 passing** |