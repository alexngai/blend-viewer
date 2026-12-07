# blend-viewer

Clean-room, pure-Rust → WebAssembly `.blend` reader/evaluator and embeddable `<blend-viewer>` Web Component.

## Gallery

Each image is a `<blend-viewer>` screenshot of a `.blend` file from the [fixture corpus](fixtures/generate_corpus.py), parsed and rendered in the browser with no Blender or server involved. Run the demo (`packages/blend-viewer/demo/`) to open the same scenes.

<table>
  <tr>
    <td width="50%"><img src="docs/images/hdri.jpg" alt="Chrome and gold spheres and a glowing ring on a glossy floor, lit by an HDRI"><br><sub><b>HDRI lighting and post-processing</b>: packed Radiance <code>.hdr</code> skybox, mipmapped image-based lighting, HDR bloom and AgX tone mapping.</sub></td>
    <td width="50%"><img src="docs/images/shading.jpg" alt="Red clearcoat sphere, glass sphere and vertex-painted cube on a procedural brick floor"><br><sub><b>Node materials and shadows</b>: a procedural Brick texture, clearcoat paint, glass through a Mix Shader and PCF sun shadows.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/images/geonodes.jpg" alt="Forest of instanced trees on a grid, a smooth sphere and a cloth banner"><br><sub><b>Geometry Nodes and baked physics</b>: points distributed on a grid with trees instanced on them, a subdivided sphere and a baked cloth banner.</sub></td>
    <td><img src="docs/images/modifiers.jpg" alt="Cube carved by a boolean, lattice-deformed block, faceted sphere and wave surface"><br><sub><b>Modifiers</b>: Boolean difference, Lattice deform, Decimate, Ocean surface and a volume proxy.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/images/rigging.jpg" alt="Skinned arm bent by IK, shape-key stretched block and constrained objects"><br><sub><b>Animation and rigging</b>: 2-bone IK on a skinned arm, a shape key stretching a cube, Track To and Copy Location constraints, at frame 20.</sub></td>
    <td><img src="docs/images/procedural.jpg" alt="Sphere with blue and cream noise pattern next to a teal cube"><br><sub><b>Procedural shader graphs</b>: Noise → Color Ramp → Bump and Voronoi node trees, transpiled to GLSL.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/images/shadows.jpg" alt="Subsurface-shaded head, cloudy volume sphere and patterned sphere on a floor"><br><sub><b>Lights and Cycles nodes</b>: sun and spot shadows, subsurface scattering, a noise-driven volume and Magic texture.</sub></td>
    <td><img src="docs/images/geometry.jpg" alt="Fused metaball blob, a twisted box and an icosphere turned into a lattice of struts"><br><sub><b>More geometry</b>: fused metaballs, a SimpleDeform twist and the Wireframe modifier.</sub></td>
  </tr>
</table>

<img src="docs/images/shading-modes.jpg" alt="The same flange model in material, clay and wireframe shading"><br>
<sub>Shading modes on the same file: <code>material</code>, <code>clay</code> and <code>wireframe</code>.</sub>

## Features

- **Zero-import WASM binary:** `270.9 KB` gzipped — zero WASI, zero `wasm-bindgen`, zero image codecs in WASM.
- **Total embed payload (JS + WASM gzipped):** `325.2 KB` (`54.3 KB` custom WebGL2 + Shadow DOM Web Component + `270.9 KB` WASM).
- **Multi-version `.blend` support:** Uncompressed, Gzip, and seekable/concatenated Zstd; Format **v0** (Blender ≤ 4.5, `BHead4` / `SmallBHead8`, LE/BE) and **v1** (Blender 5.0+, 17-byte header + `LargeBHead8`); per-ID scoped `DATA` pointer resolution; all **3 mesh storage eras** (5.0+ `AttributeStorage`, 3.6–4.x `CustomData`, pre-3.6 `MVert`/`MPoly`/`MLoop`).
- **Progressive Fidelity Wave 1 (Milestone 3):**
  - **Collection Instances** (`OB_EMPTY` with `instance_collection` / `dup_group` + `instance_offset`) with zero-copy GPU buffer sharing; objects that share a mesh and material draw as one instanced call.
  - **Curves & 3D Text** (`OB_CURVES_LEGACY` Bezier / Poly / NURBS splines with Bishop-frame tube bevel sweep, extrusion, and 2D filled caps; `OB_FONT` clean-room extruded 3D vector typography).
  - **Top 5 Clean-Room Modifiers:** `Mirror`, `Array`, `Solidify`, `Subsurf` (Catmull-Clark & Simple), and `Bevel` with **Graceful Modifier Stack Stop** at the first unsupported modifier.
- **Progressive Fidelity Wave 2 (Milestone 4):**
  - **`bNodeTree` → GLSL ES 3.0 Subset Transpiler** (`UVMap`, `TexCoord`, `Mapping`, `ImageTexture`, `Mix`/`MixRGB`, `ColorRamp`, `Math`, `VectorMath`, `Separate/CombineXYZ`, `Bump`, `NormalMap`, procedural 3D `Noise`, `Voronoi`, `Checker`, `Gradient`).
  - **Armature Skinning & Timeline Animation** (`bArmature`, `bPoseChannel`, `MDeformVert`, classic + Blender 4.4+ layered Actions, GPU LBS skinning, interactive Timeline Playback Bar).
  - **Optional HTTP Bake Provider (`blend-viewer/bake-http`)** with a reference headless-Blender worker (`packages/bake-http`) + SHA-256 disk cache.
- **Shading, Lighting & Rendering (Milestone 5):**
  - **World Background & IBL Tinting** (`Scene.world` / `ShaderNodeBackground`), **2048×2048 PCF Directional Shadow Mapping** (fitted to the visible objects, bias in world units) (including GPU-skinned shadow casters), **Clearcoat & Glass/Transmission** on `Principled BSDF`, **Multi-BSDF & Extra Nodes** (`MixShader`, `AddShader`, `Glass`, `Glossy`/`Anisotropic`, `Transparent`, `Translucent`, `LayerWeight`, `Fresnel`, `NewGeometry`, `Wave`, `Brick`, `WhiteNoise`, `AmbientOcclusion`, `VertexColor`, `Attribute`, `NodeGroup`), **Vertex Colors / Color Attributes**, and back-to-front transparent draw sorting.
- **Geometry & Object Types (Milestone 6):**
  - **5 New Object Types:** `MetaBall` (clean-room Surface Nets isosurface polygonizer), `NURBS Surface` (`OB_SURF`), `PointCloud`, `HairCurves` (`OB_CURVES`), and `GreasePencil` (`OB_GPENCIL_LEGACY`).
  - **10 Additional Modifiers:** `SimpleDeform` (Twist/Bend/Taper/Stretch), `Screw` (lathe revolution from loose edges/profiles), `Wireframe`, `Smooth`, `Cast`, `Displace`, `EdgeSplit`, `Triangulate`, `Weld`, and `WeightedNormal`.
- **Animation & Rigging (Milestone 7):**
  - **Shape Keys (`Key`/`KeyBlock`)** morph targets packed zero-copy in `geometry_arena` and blended per frame, **Bone-Parented Objects** (`PARBONE`), **Object & Pose-Bone Constraints** (`CopyLocation`, `CopyRotation`, `CopyScale`, `CopyTransforms`, `TrackTo`, `DampedTrack`, `Limit*`) + **CCD IK Solver**, **NLA Strip Actions & `FMod_Cycles`** periodic repetition, and animated **Camera `lens` & Light `energy`/`color`**.
- **Shadows, Subsurface, Volumes & Cycles Nodes (Milestone 8):**
  - **Dual `2048×2048` PCF Shadow Maps** (`Sun`, `Spot` with soft penumbra, `Point`, `Area`), **Subsurface Scattering & Sheen**, **Volume Shaders** (Beer-Lambert + Henyey-Greenstein + volumetric emission), **Nishita Sky Dome** (`ShaderNodeTexSky`), and Cycles nodes (`LightPath`, `Displacement`, `TexMagic`, `Bevel`).
- **HDRI Environment Maps, Mipmapped IBL & Post-Processing (Milestone 9):**
  - **Clean-Room Radiance `.hdr` (RGBE) Decoder** (`RGBA16F` half-float mipmap pyramid), **Equirectangular HDRI Skybox & Mipmapped IBL**, **Quarter-Res Separable HDR Bloom**, and **AgX / ACES / Filmic / Standard** tone mapping seeded from Blender's `Scene.view_settings`.
- **Remaining Geometry, Modifiers & Object Types (Milestone 10):**
  - **15 Additional Modifiers:** `Boolean` (SDF + Surface Nets CSG), `Decimate`, `Remesh`, `Shrinkwrap`, `Curve`, `Lattice` (FFD cage), `Skin`, `Hook`, `Mask`, `Build`, `Wave`, `Multires`, `Ocean` (Gerstner wave grid), `MeshDeform`, `SurfaceDeform`.
  - **Object Types & Asset Hook:** `OB_LATTICE`, `OB_VOLUME` (volumetric proxy), Blender 4.3+ `OB_GREASE_PENCIL` (GPv3), and optional client-side `assetResolver` hook for external textures.
- **Advanced Animation, Rigging & Drivers (Milestone 11):**
  - **Dual-Quaternion Skinning** (`ARM_DEF_QUATERNION` / `Preserve Volume` in `MESH_VERT` & `SHADOW_VERT`), per-frame **Shape Key vertex normal recomputation**, **IK Pole Targets**, `LimitRotation` / `ChildOf` / `StretchTo` / `Floor` constraints, **Multi-Track NLA Blending** (`Replace`/`Add`/`Subtract`/`Multiply`), and a **100% Sandboxed Arithmetic Driver Evaluator** (zero `eval`).
- **Geometry Nodes & Baked Physics PointCache (Milestone 12):**
  - **Geometry Nodes DAG Compiler & Evaluator:** Clean-room evaluation of 17 ops (`GroupInput`, `MeshCube`, `MeshUvSphere`, `MeshIcoSphere`, `MeshCone`, `MeshCylinder`, `MeshGrid`, `Transform`, multi-material `JoinGeometry`, `SubdivisionSurface`, `SetShadeSmooth`, `SetMaterial`, `SetPosition`, `ExtrudeMesh`, `MeshToPoints`, `DistributePointsOnFaces`, `InstanceOnPoints`).
  - **Baked Physics Caches:** `PTCacheMem` (`BPHYS_DATA_LOCATION`) extraction & object-local deformation for baked **Cloth** and **Soft Body** modifiers.
- **Binary glTF (`.glb`):** loads through the same element API without the WASM engine: nodes become objects, `extras` become `properties`, `EXT_mesh_gpu_instancing` instances draw instanced, plus cameras, `KHR_lights_punctual` and `KHR_materials_emissive_strength`, with the same untrusted-input limits as `.blend`.
- **Permissively licensed:** Clean-room implementation (`MIT OR Apache-2.0`).
- **Roadmap:** See [ROADMAP.md](./ROADMAP.md) for all completed milestones (M0–M12).

---

## Workspace Layout

```text
blend-viewer/
├── Cargo.toml                  # Workspace (opt-level="z", lto=true, codegen-units=1)
├── crates/
│   ├── blend-dna/              # Decompression (zstd/gzip), v0/v1 headers, BHead, per-ID DATA table, SDNA, TEST thumbnail
│   ├── blend-scene/            # 3-era Mesh, Deform weights, Curves/Fonts, Collection Instances, Modifiers, ShaderGraph GLSL transpiler, Armatures/Actions
│   ├── blend-eval/             # N-gon ear-clipping, Curve/Font mesh eval, Top 5 Modifiers + Armature skinning pack, GPU arena packer, GLB export
│   ├── blend-cli/              # Native CLI: inspect, dump-ir [--raw-ir], export-glb, corpus-test
│   └── blend-wasm/             # Zero-import wasm32-unknown-unknown C-ABI
├── packages/
│   ├── blend-viewer/           # Publishable `blend-viewer` npm package (Web Component, WebGL2 renderer, `blend-viewer/engine`, `blend-viewer/bake-http`, WASM)
│   └── bake-http/              # Reference headless-Blender bake worker + Dockerfile (private; client is `blend-viewer/bake-http`)
├── docs/
│   └── API.md                  # Full TypeScript API, entry points, diagnostics & bundler guide
├── fixtures/
│   └── generate_corpus.py      # Headless Blender 31-fixture golden corpus & depsgraph/animation reference generator
└── scripts/
    └── build-wasm.sh           # Reproducible release WASM build + zero-import & size budget gate
```

---

## Install & Embed (`blend-viewer`)

```bash
npm install blend-viewer
```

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
></blend-viewer>

<script type="module">
  // Optional: attach HttpBakeProvider for server-side headless-Blender fallback
  // import { HttpBakeProvider } from "blend-viewer/bake-http";
  // document.querySelector("#viewer").bakeProvider = new HttpBakeProvider({
  //   endpoint: "https://bake.example.com/bake",
  // });
</script>
```

- **Package README:** [packages/blend-viewer/README.md](./packages/blend-viewer/README.md)
- **Full API & Bundler Guide:** [docs/API.md](./docs/API.md)

---

## Development & Publishing Quick Start

### 1. Run Rust Unit Tests & 32-Test Corpus Parity Suite
```bash
# Generate the 31-fixture Blender golden corpus (requires headless Blender)
blender --background --python fixtures/generate_corpus.py -- fixtures/generated

# Run Rust unit + Era 1/3 + truncation/corruption tests
cargo test --workspace

# Verify bounding-box, triangle count, modifier stack, shader graph, and animation extraction parity
cargo run -p blend-cli -- corpus-test fixtures/generated
```

### 2. Build WASM, Package & Verify Tarball
```bash
./scripts/build-wasm.sh
npm --prefix packages/blend-viewer install
npm --prefix packages/blend-viewer run typecheck
npm --prefix packages/blend-viewer run build
npm --prefix packages/blend-viewer test
npm --prefix packages/blend-viewer run pack:check
```

### 3. Publish to npm
```bash
cd packages/blend-viewer
npm publish --access public
```

---

## Measured Budgets (Through Milestone 12)

| Metric | Budget | Measured |
|---|---:|---:|
| WASM payload (gzipped) | ≤ 600 KB | **270.9 KB** |
| Total JS + WASM embed (gzipped) | ≤ 800 KB | **325.2 KB** (54.3 KB JS + 270.9 KB WASM) |
| WASM imports | 0 | **0** |
| Corpus parity tests | 100% | **32 / 32 passing** |
| Node + WASM smoke tests | 100% | **18 / 18 passing** |
| Animation, Skinning, IK & Constraints parity | 100% | **All sampled frames verified vs Blender depsgraph** |