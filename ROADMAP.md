# Implementation Roadmap (`blend-viewer`)

This roadmap tracks all completed milestones (**M0–M12**) for the clean-room Rust → WASM `.blend` engine and `<blend-viewer>` Web Component.

---

## Completed Milestones (M0–M7)

- **M0–M2 (Core MVP):** Zero-import Rust WASM (`blend-dna`, `blend-scene`, `blend-eval`, `blend-wasm`), uncompressed/gzip/zstd, v0/v1 headers (`BHead4`/`SmallBHead8`/`LargeBHead8`), scoped `DATA` pointer table, all 3 mesh storage eras, N-gon triangulation, `<blend-viewer>` WebGL2 renderer (Wireframe / MatCap Clay / PBR), Outliner, Camera presets, Diagnostics badge, and `BakeProvider` hot-swap seam.
- **M3 (Progressive Fidelity Wave 1):** Collection Instances, Bezier/Poly/NURBS Curves & 3D Text, Top 5 modifiers (`Mirror`, `Array`, `Solidify`, `Subsurf`, `Bevel`), graceful modifier stack stop.
- **M4 (Progressive Fidelity Wave 2):** `bNodeTree` → GLSL ES 3.0 transpiler, Armatures & GPU LBS skinning, classic + Blender 4.4+ layered Actions/FCurves, Timeline playback bar, and `@blend-viewer/bake-http` headless-Blender worker.
- **M5 (Shading, Lighting & Rendering):** World background & IBL tinting, `1024×1024` PCF directional shadows, Clearcoat & Glass/Transmission, Multi-BSDF & extra procedural nodes (`Brick`, `Wave`, `WhiteNoise`, `LayerWeight`, `Fresnel`, `NewGeometry`, `AO`, `VertexColor`, `NodeGroup`), Vertex Colors, transparent draw sorting.
- **M6 (Geometry & Object Types):** `MetaBall` (Surface Nets), `NURBS Surface`, `PointCloud`, `HairCurves`, `GreasePencil` (legacy), and 10 modifiers (`SimpleDeform`, `Screw`, `Wireframe`, `Smooth`, `Cast`, `Displace`, `EdgeSplit`, `Triangulate`, `Weld`, `WeightedNormal`).
- **M7 (Animation & Rigging):** Shape Keys (`Key`/`KeyBlock`) morph targets, Bone-parented objects (`PARBONE`), Object & Pose-Bone constraints (`CopyLocation`/`Rotation`/`Scale`/`Transforms`, `TrackTo`, `DampedTrack`, `Limit*`), CCD IK solver, NLA strip fallback, `FMod_Cycles`, and animated Camera `lens` / Light `energy` & `color`.

---

## Completed Expansion Waves (M8–M12)

### Milestone 8 — Multi-Light Shadows, Subsurface Scattering, Volumes & Cycles Nodes *(Completed)*
- **Multi-Light Real-Time Shadows:** Up to 2 simultaneous `1024×1024` PCF shadow maps supporting `SUN` (orthographic), `SPOT` (perspective cone + `spot_blend` soft penumbra), and `POINT` / `AREA` (directional perspective + cosine-lobe area falloff).
- **Subsurface Scattering (SSS) & Sheen:** `Principled BSDF` (`Subsurface Weight`, `Subsurface Radius`, `Subsurface Scale`, `Sheen Weight`), `ShaderNodeSubsurfaceScattering`, and `ShaderNodeBsdfSheen` with per-channel RGB wrap-diffuse + view-dependent back-lit translucency.
- **Volume Shaders:** `Material Output.Volume` inspection for `ShaderNodeVolumePrincipled`, `ShaderNodeVolumeScatter`, and `ShaderNodeVolumeAbsorption` rendered with Beer-Lambert optical-depth attenuation + Henyey-Greenstein scattering phase + volumetric emission (and procedural 3D shader graph inputs).
- **Cycles Shader Nodes:** `ShaderNodeTexSky` (Nishita/Preetham procedural sky dome backdrop + shader node), `ShaderNodeLightPath`, `ShaderNodeDisplacement` / `ShaderNodeVectorDisplacement` (converted to screen-space bump relief), `ShaderNodeTexMagic`, and `ShaderNodeBevel`.

### Milestone 9 — HDRI Environment Maps, Mipmapped IBL & Post-Processing *(Completed)*
- **Clean-Room Radiance `.hdr` (RGBE) Decoder:** Pure-TypeScript decoder (`decodeRadianceHdr`) supporting uncompressed and new-style adaptive RLE `.hdr` packed `ShaderNodeTexEnvironment` textures, with MIME sniffing (`image/vnd.radiance` / `image/x-exr`) in `blend-scene` and IEEE-754 half-float (`gl.RGBA16F` + `gl.HALF_FLOAT`) mipmap pyramid generation (works on 100% of WebGL2 devices without requiring `OES_texture_float_linear`).
- **Equirectangular Skybox & Mipmapped IBL:** Real-time equirectangular HDR/LDR skybox backdrop and roughness-based `textureLod` IBL specular/diffuse sampling on `TEXTURE7`.
- **HDR Offscreen Post-Processing:** `RGBA16F` HDR framebuffer (`EXT_color_buffer_float`, with graceful direct-canvas fallback), quarter-resolution separable Gaussian HDR Bloom pass, and selectable **AgX / ACES / Filmic / Standard** tone-mapping curves seeded from Blender's `Scene.view_settings.view_transform` & `exposure` (with HUD dropdown + Bloom toggle).

### Milestone 10 — Remaining Geometry, Modifiers & Object Types *(Completed)*
- **15 Additional Modifiers:** `Boolean` (SDF + Surface Nets CSG Union/Difference/Intersect), `Decimate` (Collapse/Un-Subdivide/Planar), `Remesh` (Voxel/Smooth/Sharp/Blocks Surface Nets), `Shrinkwrap` (exact closest-point-on-triangle projection + normal offset), `Curve` deform (parallel-transport spline frames), `Lattice` deform (`OB_LATTICE` trilinear FFD cage), `Skin` (tubular quad skin around edges), `Hook` (cubic falloff + vertex group), `Mask` (vertex group threshold/invert), `Build` (frame-progressive face reveal), `Wave` (radial/planar cosine wave), `Multires` (Catmull-Clark levels), `Ocean` (multi-octave Gerstner wave grid), plus graceful `MeshDeform` & `SurfaceDeform` bind-pose evaluation.
- **Object Types:** `OB_LATTICE` (`LatticeData` `BPoint` cage), `OB_VOLUME` (volumetric proxy box rendered with Beer-Lambert/Henyey-Greenstein volume shader), and Blender 4.3+ **Grease Pencil v3** (`OB_GREASE_PENCIL` `GreasePencilDrawing` `CurvesGeometry` strokes).
- **External Assets Hook:** Optional `assetResolver` callback on `LoadOptions` and `<blend-viewer>` (`viewer.assetResolver`) to resolve unpacked external texture filepaths on the client.

### Milestone 11 — Advanced Animation, Rigging & Drivers *(Completed)*
- **Dual-Quaternion Skinning & Morph Normals:** True Dual-Quaternion Skinning (`ARM_DEF_QUATERNION` / `Preserve Volume`, `uSkinned == 2`) in `MESH_VERT` & `SHADOW_VERT` eliminating candy-wrapper twist collapse, plus per-frame smooth area-weighted vertex normal recomputation for Shape Key morphed meshes.
- **Constraints & IK Pole Targets:** IK **Pole Target** bend-plane alignment (`pole_target_object` + `pole_angle`) in `solveCcdIk`, exact Blender 4.0 `bConstraint.type` enum alignment, and `LimitRotation`, `ChildOf`, `StretchTo`, and `Floor` (`bMinMaxConstraint`) constraints.
- **Multi-Track NLA Blending & Sandboxed Drivers:** Full multi-track NLA strip evaluation (`Replace`/`Add`/`Subtract`/`Multiply`, `repeat`, `scale`, `blendIn`/`blendOut`, `NLASTRIP_FLAG_USR_INFLUENCE`), plus a 100% sandboxed recursive-descent arithmetic expression evaluator (`evaluateDriverExpression`, zero `eval`) for `ChannelDriver` (`Average`/`Scripted`/`Sum`/`Min`/`Max`) and `DriverVar` transform channels.

### Milestone 12 — Geometry Nodes Subset, Physics Caches & Real-World Corpus Hardening *(Completed)*
- **Geometry Nodes DAG Compiler & Evaluator:** Clean-room `bNodeTree` (`MOD_TYPE_NODES`) compiler and evaluator supporting 17 ops: `GroupInput`, procedural primitives (`MeshCube`, `MeshUvSphere`, `MeshIcoSphere`, `MeshCone`, `MeshCylinder`, `MeshGrid`), `Transform`, multi-material `JoinGeometry`, `SubdivisionSurface` (Catmull-Clark), `SetShadeSmooth`, `SetMaterial`, `SetPosition`, `ExtrudeMesh`, `MeshToPoints`, deterministic area-weighted `DistributePointsOnFaces`, and `InstanceOnPoints` — while preserving Graceful Modifier Stack Stop on empty or unsupported node graphs.
- **Baked Physics / Point Cache Playback:** Clean-room `PTCacheMem` (`BPHYS_DATA_LOCATION`) extractor and evaluator for baked **Cloth** (`MOD_TYPE_CLOTH`) and **Soft Body** (`MOD_TYPE_SOFTBODY`) modifiers, converting Blender world-space cached vertex positions back to object-local space via `inv(ob_world)`.
- **Corpus Hardening:** Expanded golden corpus to 31 `.blend` fixtures (32 automated parity tests + 18 Node/WASM smoke tests + live WebGL2 browser QA) covering M0–M12.
