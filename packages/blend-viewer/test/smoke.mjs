import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  BlendWasmEngine,
  decodeRadianceHdr,
  NoopBakeProvider,
  parseGlb,
  SceneAnimator,
} from "../dist/blend-viewer.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "../../..");
const wasmPath = path.join(rootDir, "packages/blend-viewer/wasm/blend_wasm.wasm");
const fixturesDir = path.join(rootDir, "fixtures/generated");

const wasmBytes = fs.readFileSync(wasmPath);
const engine = await BlendWasmEngine.instantiate(wasmBytes);

// 1. Verify graceful stack stop on 06_modifiers_geonodes.blend (Subsurf(2) runs -> 192 tris, stops at GeoNodes #1)
{
  const data = fs.readFileSync(path.join(fixturesDir, "06_modifiers_geonodes.blend"));
  const session = engine.load(data);
  const d = session.manifest.diagnostics;
  assert.equal(d.fidelity, "partial");
  assert.equal(d.stats.triangles, 192);
  assert.equal(d.unsupportedModifiers.length, 1);
  assert.equal(d.unsupportedModifiers[0].modifierType, "NODES");
  assert.equal(d.unsupportedModifiers[0].stackIndex, 1);

  const noop = new NoopBakeProvider();
  assert.equal(noop.shouldBake(d), false);
  await assert.rejects(() => noop.bake({ source: data.buffer, diagnostics: d }));
  session.dispose();
}

// 2. Verify M3 graceful stack stop on 20_m3_mod_stack_graceful_stop.blend
//    Mirror(X) + Subsurf(1) -> 96 tris, stops at GeoNodes(#2) and skips AfterStopSolidify(#3)
{
  const data = fs.readFileSync(path.join(fixturesDir, "20_m3_mod_stack_graceful_stop.blend"));
  const session = engine.load(data);
  const d = session.manifest.diagnostics;
  assert.equal(d.fidelity, "partial");
  assert.equal(d.stats.triangles, 96);
  assert.deepEqual(
    d.unsupportedModifiers.map((m) => [m.modifierType, m.stackIndex]),
    [
      ["NODES", 2],
      ["SOLIDIFY", 3],
    ]
  );
  session.dispose();
}

// 3. Verify M3 Collection Instances, Curves/Text, and all 5 modifiers in WASM
for (const [file, expectedTris] of [
  ["13_m3_collection_instances.blend", 1956],
  ["15_m3_mod_mirror.blend", 48],
  ["16_m3_mod_array.blend", 48],
  ["17_m3_mod_solidify.blend", 224],
  ["18_m3_mod_subsurf.blend", 240],
  ["19_m3_mod_bevel.blend", 108],
]) {
  const data = fs.readFileSync(path.join(fixturesDir, file));
  const session = engine.load(data);
  assert.equal(session.manifest.diagnostics.fidelity, "full", `${file} fidelity`);
  assert.equal(session.manifest.diagnostics.stats.triangles, expectedTris, `${file} tris`);
  session.dispose();
}

// 4. Verify M3 Curves & 3D Text in WASM
{
  const data = fs.readFileSync(path.join(fixturesDir, "14_m3_curves_and_text.blend"));
  const session = engine.load(data);
  assert.equal(session.manifest.diagnostics.fidelity, "full");
  assert.ok(session.manifest.drawCalls.length >= 4);
  assert.ok(session.manifest.diagnostics.stats.triangles >= 500);
  session.dispose();
}

// 5. Verify PBR packed PNG extraction on 05_pbr_packed_textures.blend
{
  const data = fs.readFileSync(path.join(fixturesDir, "05_pbr_packed_textures.blend"));
  const session = engine.load(data);
  assert.equal(session.manifest.diagnostics.fidelity, "full");
  assert.equal(session.manifest.materials.length, 2);
  assert.equal(session.manifest.packedImages.length, 1);
  const blob = session.getPackedImageBlob(0);
  assert.ok(blob !== null);
  const pngBytes = new Uint8Array(await blob.arrayBuffer());
  assert.deepEqual(Array.from(pngBytes.slice(0, 4)), [0x89, 0x50, 0x4e, 0x47]);
  session.dispose();
}

// 6. Verify GLB hot-swap parser on Blender-exported reference GLBs
{
  const glbBuf = fs.readFileSync(
    path.join(fixturesDir, "11_showcase_mechanical_flange.ref.glb")
  );
  const ab = glbBuf.buffer.slice(glbBuf.byteOffset, glbBuf.byteOffset + glbBuf.byteLength);
  const parsed = parseGlb(ab);
  assert.equal(parsed.primitives.length, 9);
  assert.equal(parsed.materials.length, 3);
  const totalTris = parsed.primitives.reduce((acc, p) => acc + p.indices.length / 3, 0);
  assert.equal(totalTris, 2416);
}

// 7. Verify M4 procedural shader graph transpilation in WASM
{
  const data = fs.readFileSync(path.join(fixturesDir, "21_m4_procedural_shader_graph.blend"));
  const session = engine.load(data);
  assert.equal(session.manifest.diagnostics.fidelity, "full");
  const graphs = session.manifest.materials.filter((m) => m.shaderGraph?.glsl);
  assert.equal(graphs.length, 2);
  assert.ok(graphs[0].shaderGraph.glsl.includes("bv_noise_fac"));
  assert.ok(graphs[0].shaderGraph.glsl.includes("bv_bump(s.normal"));
  assert.ok(graphs[1].shaderGraph.glsl.includes("bv_voronoi"));
  session.dispose();
}

// 8. Verify M4 keyframe animation parity against Blender depsgraph samples (.anim.json)
{
  const data = fs.readFileSync(path.join(fixturesDir, "22_m4_keyframe_animation.blend"));
  const animRef = JSON.parse(
    fs.readFileSync(path.join(fixturesDir, "22_m4_keyframe_animation.anim.json"), "utf8")
  );
  const session = engine.load(data);
  assert.equal(session.manifest.diagnostics.fidelity, "full");
  const anim = new SceneAnimator(session.manifest);
  assert.equal(anim.hasAnimation, true);
  const cubeIdx = session.manifest.objects.findIndex((o) => o.name === "BouncingCube");
  assert.ok(cubeIdx >= 0);

  for (const sample of animRef.samples) {
    const ev = anim.evaluate(sample.frame);
    const actual = ev.objectWorldZup[cubeIdx];
    const expected = sample.objects.BouncingCube.matrix_world_col_major;
    for (let i = 0; i < 16; i++) {
      assert.ok(
        Math.abs(actual[i] - expected[i]) < 2e-2,
        `Frame ${sample.frame} mat[${i}] mismatch: ${actual[i]} vs ${expected[i]}`
      );
    }
  }
  session.dispose();
}

// 9. Verify M4 armature skinning deformed bbox parity against Blender depsgraph (.anim.json)
{
  const data = fs.readFileSync(path.join(fixturesDir, "23_m4_armature_skinning.blend"));
  const animRef = JSON.parse(
    fs.readFileSync(path.join(fixturesDir, "23_m4_armature_skinning.anim.json"), "utf8")
  );
  const session = engine.load(data);
  assert.equal(session.manifest.diagnostics.fidelity, "full");
  const anim = new SceneAnimator(session.manifest);
  assert.equal(anim.hasAnimation, true);

  const dc = session.manifest.drawCalls.find((d) => d.objectName === "SkinnedColumn");
  assert.ok(dc && dc.skinArmatureObjectIndex !== null);
  assert.ok(dc.primitive.jointsOffset !== null && dc.primitive.weightsOffset !== null);

  const arena = session.getGeometryArena();
  const pos = new Float32Array(
    arena.buffer,
    arena.byteOffset + dc.primitive.posOffset,
    dc.primitive.vertCount * 3
  );
  const joints = new Float32Array(
    arena.buffer,
    arena.byteOffset + dc.primitive.jointsOffset,
    dc.primitive.vertCount * 4
  );
  const weights = new Float32Array(
    arena.buffer,
    arena.byteOffset + dc.primitive.weightsOffset,
    dc.primitive.vertCount * 4
  );

  for (const sample of animRef.samples) {
    const ev = anim.evaluate(sample.frame);
    const pal = anim.buildMeshSkinPalette(ev, dc.objectIndex, dc.skinArmatureObjectIndex);
    assert.ok(pal !== null);
    const model = ev.objectWorldYup[dc.objectIndex];

    const mn = [Infinity, Infinity, Infinity];
    const mx = [-Infinity, -Infinity, -Infinity];
    for (let v = 0; v < dc.primitive.vertCount; v++) {
      const px = pos[v * 3], py = pos[v * 3 + 1], pz = pos[v * 3 + 2];
      let sx = 0, sy = 0, sz = 0;
      for (let k = 0; k < 4; k++) {
        const w = weights[v * 4 + k];
        if (w <= 0) continue;
        const off = Math.round(joints[v * 4 + k]) * 16;
        sx += w * (pal[off] * px + pal[off + 4] * py + pal[off + 8] * pz + pal[off + 12]);
        sy += w * (pal[off + 1] * px + pal[off + 5] * py + pal[off + 9] * pz + pal[off + 13]);
        sz += w * (pal[off + 2] * px + pal[off + 6] * py + pal[off + 10] * pz + pal[off + 14]);
      }
      const wx = model[0] * sx + model[4] * sy + model[8] * sz + model[12];
      const wy = model[1] * sx + model[5] * sy + model[9] * sz + model[13];
      const wz = model[2] * sx + model[6] * sy + model[10] * sz + model[14];
      mn[0] = Math.min(mn[0], wx); mn[1] = Math.min(mn[1], wy); mn[2] = Math.min(mn[2], wz);
      mx[0] = Math.max(mx[0], wx); mx[1] = Math.max(mx[1], wy); mx[2] = Math.max(mx[2], wz);
    }
    const exp = sample.objects.SkinnedColumn.bbox_yup;
    for (let i = 0; i < 3; i++) {
      assert.ok(
        Math.abs(mn[i] - exp.min[i]) < 5e-2 && Math.abs(mx[i] - exp.max[i]) < 5e-2,
        `Skin frame ${sample.frame} axis ${i} bbox mismatch: [${mn[i].toFixed(3)},${mx[i].toFixed(3)}] vs [${exp.min[i].toFixed(3)},${exp.max[i].toFixed(3)}]`
      );
    }
  }
  session.dispose();
}

// 10. Verify M5 World, Clearcoat, Glass+MixShader, Vertex Colors, and Brick/Wave graphs
{
  const data = fs.readFileSync(path.join(fixturesDir, "24_m5_shading_lighting_shadows.blend"));
  const session = engine.load(data);
  assert.equal(session.manifest.diagnostics.fidelity, "full");
  assert.equal(session.manifest.world?.name, "StudioSky");
  const coatMat = session.manifest.materials.find((m) => m.name === "CarPaintRed");
  assert.ok(coatMat && coatMat.coatWeight === 1.0);
  const glassMat = session.manifest.materials.find((m) => m.name === "CrystalGlass");
  assert.ok(glassMat && glassMat.isTransparent && glassMat.shaderGraph?.glsl.includes("bv_fresnel"));
  const vcDc = session.manifest.drawCalls.find((d) => d.objectName === "VertexColorCube");
  assert.ok(vcDc && vcDc.primitive.colorOffset !== null);
  session.dispose();
}

// 11. Verify M6 MetaBalls, SimpleDeform Twist, Wireframe & Screw Lathe
{
  const data = fs.readFileSync(path.join(fixturesDir, "25_m6_geometry_and_modifiers.blend"));
  const session = engine.load(data);
  assert.equal(session.manifest.diagnostics.fidelity, "full");
  assert.ok(session.manifest.diagnostics.stats.triangles >= 500);
  const names = new Set(session.manifest.drawCalls.map((d) => d.objectName));
  for (const expected of ["FusedMetaballs", "TwistedTower", "WireframeCage", "ScrewGoblet"]) {
    assert.ok(names.has(expected), `expected draw call for ${expected}, got ${[...names].join(", ")}`);
  }
  session.dispose();
}

// 12. Verify M7 Shape Keys, 2-Bone IK, Bone-Parenting, Constraints, FMod_Cycles & Data Anim
{
  const data = fs.readFileSync(path.join(fixturesDir, "26_m7_shapekeys_constraints_ik.blend"));
  const animRef = JSON.parse(
    fs.readFileSync(path.join(fixturesDir, "26_m7_shapekeys_constraints_ik.anim.json"), "utf8")
  );
  const session = engine.load(data);
  assert.equal(session.manifest.diagnostics.fidelity, "full");
  const anim = new SceneAnimator(session.manifest);
  assert.equal(anim.hasAnimation, true);

  const morphDc = session.manifest.drawCalls.find((d) => d.objectName === "MorphCube");
  assert.ok(morphDc && morphDc.primitive.morphTargets && morphDc.primitive.morphTargets.length === 1);
  assert.equal(morphDc.primitive.morphTargets[0].name, "Stretch");

  const copyObj = session.manifest.objects.find((o) => o.name === "CopyLocSphere");
  const cycObj = session.manifest.objects.find((o) => o.name === "CyclicOrb");
  const hatObj = session.manifest.objects.find((o) => o.name === "BoneHat");
  const ikRig = session.manifest.objects.find((o) => o.name === "IKRig");
  assert.ok(copyObj && cycObj && hatObj && ikRig);
  assert.equal(hatObj.parentType, 7);
  assert.equal(hatObj.parentBone, "Upper");

  // Frame 20: Stretch == 1.0, camera lens == 55, light energy == 4.5, CopyLocSphere at midpoint
  const ev20 = anim.evaluate(20);
  const stretchW = ev20.shapeKeyWeights.get(morphDc.objectIndex)?.get("Stretch") ?? 0;
  assert.ok(Math.abs(stretchW - 1.0) < 1e-3, `Expected Stretch=1.0 at frame 20, got ${stretchW}`);

  const camLens20 = ev20.cameraLens.get("MainCamera") ?? 0;
  assert.ok(Math.abs(camLens20 - 55.0) < 1e-2, `Expected MainCamera lens=55 at frame 20, got ${camLens20}`);

  const lightE20 = ev20.lightEnergy.get("KeySun") ?? 0;
  assert.ok(Math.abs(lightE20 - 4.5) < 1e-2, `Expected KeySun energy=4.5 at frame 20, got ${lightE20}`);

  // Verify FMod_Cycles repeats across frames 1, 10, 20, 30, 40 matching Blender ground truth
  for (const sample of animRef.samples) {
    const ev = anim.evaluate(sample.frame);
    const cycY = ev.objectWorldYup[cycObj.index][13]; // Y-up vertical = Blender Z
    const expCycCenterY = 0.5 * (sample.objects.CyclicOrb.bbox_yup.min[1] + sample.objects.CyclicOrb.bbox_yup.max[1]);
    assert.ok(
      Math.abs(cycY - expCycCenterY) < 5e-2,
      `CyclicOrb frame ${sample.frame} Y mismatch: ${cycY.toFixed(3)} vs ${expCycCenterY.toFixed(3)}`
    );

    // CopyLocSphere follows IKTarget with 0.5 influence
    const clM = ev.objectWorldYup[copyObj.index];
    const expCl = sample.objects.CopyLocSphere.bbox_yup;
    const expClCenter = [
      0.5 * (expCl.min[0] + expCl.max[0]),
      0.5 * (expCl.min[1] + expCl.max[1]),
      0.5 * (expCl.min[2] + expCl.max[2]),
    ];
    for (let a = 0; a < 3; a++) {
      assert.ok(
        Math.abs(clM[12 + a] - expClCenter[a]) < 5e-2,
        `CopyLocSphere frame ${sample.frame} axis ${a} mismatch: ${clM[12 + a].toFixed(3)} vs ${expClCenter[a].toFixed(3)}`
      );
    }

    // IK tip reaches IKTarget (within 2cm) and BoneHat rides along with Upper bone tail
    const ikTargetObj = session.manifest.objects.find((o) => o.name === "IKTarget");
    const poseMats = ev.armaturePoseZup.get(ikRig.index);
    assert.ok(ikTargetObj && poseMats && poseMats.length === 2);
    const upperMat = poseMats[1];
    // Upper bone tail is local (0, 1.0, 0) in bone space
    const tipZup = [
      upperMat[4] + upperMat[12],
      upperMat[5] + upperMat[13],
      upperMat[6] + upperMat[14],
    ];
    const tarZup = ev.objectWorldZup[ikTargetObj.index];
    const ikErr = Math.hypot(
      tipZup[0] - tarZup[12],
      tipZup[1] - tarZup[13],
      tipZup[2] - tarZup[14]
    );
    assert.ok(ikErr < 0.05, `IK frame ${sample.frame} tip error ${ikErr.toFixed(4)}m >= 0.05m`);
  }

  session.dispose();
}

// 13. Verify M8 Multi-Light Shadows (Sun+Spot), Sky World, SSS, Volumes & Cycles Nodes
{
  const data = fs.readFileSync(path.join(fixturesDir, "27_m8_shadows_sss_volumes_cycles.blend"));
  const session = engine.load(data);
  assert.equal(session.manifest.diagnostics.fidelity, "full");
  assert.equal(session.manifest.world?.hasSky, true);
  assert.ok(session.manifest.lights.some((l) => l.kind === "spot" && (l.spotBlend ?? 0) > 0.2));
  assert.ok(session.manifest.lights.some((l) => l.kind === "sun"));
  const sssMat = session.manifest.materials.find((m) => m.name === "WarmWaxSSS");
  assert.ok(sssMat && (sssMat.subsurfaceWeight ?? 0) > 0.8);
  const volMat = session.manifest.materials.find((m) => m.name === "NebulaVolume");
  assert.ok(volMat && volMat.isVolume && volMat.isTransparent);
  assert.ok(volMat.shaderGraph?.glsl.includes("s.volumeDensity"));
  const cycMat = session.manifest.materials.find((m) => m.name === "CyclesMagicMat");
  assert.ok(cycMat && (cycMat.sheenWeight ?? 0) > 0.5);
  assert.ok(cycMat.shaderGraph?.glsl.includes("bv_bump"));
  session.dispose();
}

// 14. Verify M9 HDRI Environment Map, Radiance .hdr RGBE decoder, AgX & Emission
{
  const data = fs.readFileSync(path.join(fixturesDir, "28_m9_hdri_ibl_bloom_agx.blend"));
  const session = engine.load(data);
  assert.equal(session.manifest.diagnostics.fidelity, "full");
  const w = session.manifest.world;
  assert.ok(w && w.envTexture !== null, "Expected world.envTexture to be set");
  assert.equal(w.viewTransform, "AgX");
  const envImg = session.manifest.packedImages.find((img) => img.id === w.envTexture);
  assert.ok(envImg, "Expected packed HDRI image in manifest.packedImages");
  assert.equal(envImg.mimeType, "image/vnd.radiance");
  const hdrBytes = session.getPackedImageBytes(envImg.id);
  const decoded = decodeRadianceHdr(hdrBytes);
  assert.equal(decoded.width, 64);
  assert.equal(decoded.height, 32);
  let maxVal = 0;
  for (let i = 0; i < decoded.data.length; i += 4) {
    maxVal = Math.max(maxVal, decoded.data[i], decoded.data[i + 1], decoded.data[i + 2]);
  }
  assert.ok(maxVal > 5.0, `Expected HDR peak radiance > 5.0, got ${maxVal}`);
  const neonMat = session.manifest.materials.find((m) => m.name === "NeonCyan");
  assert.ok(neonMat && Math.max(...neonMat.emissive) > 4.0);
  session.dispose();
}

// 15. Verify M10 Boolean CSG, Lattice FFD, Skin, Decimate, Ocean & Volume
{
  const data = fs.readFileSync(path.join(fixturesDir, "29_m10_boolean_lattice_curve_ocean.blend"));
  const session = engine.load(data);
  const d = session.manifest.diagnostics;
  assert.equal(d.fidelity, "full");
  assert.equal(d.unsupportedModifiers.length, 0);
  assert.equal(d.unsupportedObjectTypes.length, 0);
  const names = new Set(session.manifest.drawCalls.map((dc) => dc.objectName));
  for (const req of [
    "BoolCarvedCube",
    "LatticeBentoCube",
    "SkinBranch",
    "DecimatedSphere",
    "OceanPatch",
    "VolumeCloud",
  ]) {
    assert.ok(names.has(req), `Expected draw call for ${req}`);
  }
  const decDc = session.manifest.drawCalls.find((dc) => dc.objectName === "DecimatedSphere");
  assert.ok(decDc && decDc.primitive.idxCount / 3 < 400, "Expected DecimatedSphere to reduce triangles");
  session.dispose();
}

// 16. Verify M11 Dual-Quaternion Skinning, Pole IK, Multi-Track NLA, Scripted Drivers & Floor
{
  const data = fs.readFileSync(path.join(fixturesDir, "30_m11_dqs_pole_ik_nla_drivers.blend"));
  const session = engine.load(data);
  assert.equal(session.manifest.diagnostics.fidelity, "full");
  const dqsObj = session.manifest.objects.find((o) => o.name === "DQSTwistColumn");
  assert.ok(dqsObj && dqsObj.armaturePreserveVolume === true, "Expected DQSTwistColumn DQS flag");
  const drvOrb = session.manifest.objects.find((o) => o.name === "DriverOrb");
  assert.ok(drvOrb && drvOrb.drivers && drvOrb.drivers.length === 1, "Expected DriverOrb scripted driver");
  const nlaBox = session.manifest.objects.find((o) => o.name === "NlaWalker");
  assert.ok(nlaBox && nlaBox.nlaStrips && nlaBox.nlaStrips.length === 2, "Expected 2 NLA strips on NlaWalker");
  const flrBox = session.manifest.objects.find((o) => o.name === "FloorClampedBox");
  assert.ok(flrBox && flrBox.constraints && flrBox.constraints.some((c) => c.kind.kind === "floor"));

  const anim = new SceneAnimator(session.manifest);
  const ev20 = anim.evaluate(20);
  // At frame 20, DriverMaster.x == 2.2 -> DriverOrb.z == 0.9 + 2.2 * 0.5 == 2.0 (Y-up Y == 2.0)
  const orbZ20 = ev20.objectWorldZup[drvOrb.index][14];
  assert.ok(Math.abs(orbZ20 - 2.0) < 0.05, `Expected DriverOrb Z=2.0 at frame 20, got ${orbZ20}`);
  const ev1 = anim.evaluate(1);
  // At frame 20, NlaWalker has Replace X=3.4 and Add Z delta=+0.8 over frame 1
  const nlaX20 = ev20.objectWorldZup[nlaBox.index][12];
  const nlaZ1 = ev1.objectWorldZup[nlaBox.index][14];
  const nlaZ20 = ev20.objectWorldZup[nlaBox.index][14];
  assert.ok(Math.abs(nlaX20 - 3.4) < 0.05, `Expected NlaWalker X=3.4 at frame 20, got ${nlaX20}`);
  assert.ok(Math.abs((nlaZ20 - nlaZ1) - 0.8) < 0.05, `Expected NlaWalker Z delta=0.8, got ${nlaZ20 - nlaZ1}`);
  // At frame 20, FloorClampedBox raw Z=-1.5 is clamped by Floor constraint to >= 0.35
  const flrZ20 = ev20.objectWorldZup[flrBox.index][14];
  assert.ok(flrZ20 >= 0.34, `Expected FloorClampedBox Z >= 0.35 at frame 20, got ${flrZ20}`);
  session.dispose();
}

// 17. Verify M12 Geometry Nodes (Distribute + InstanceOnPoints + Subsurf) & Baked Cloth PointCache
{
  const data = fs.readFileSync(path.join(fixturesDir, "31_m12_geonodes_instancing_physics.blend"));
  const session = engine.load(data);
  const d = session.manifest.diagnostics;
  assert.equal(d.fidelity, "full");
  assert.equal(d.unsupportedModifiers.length, 0);
  const forestDcs = session.manifest.drawCalls.filter((dc) => dc.objectName === "GeoNodesForest");
  assert.ok(forestDcs.length >= 2, "Expected GeoNodesForest with multiple material slots (ground + trees)");
  const forestTris = forestDcs.reduce((acc, dc) => acc + dc.primitive.idxCount / 3, 0);
  assert.ok(forestTris > 150, `Expected scattered pine trees (>150 tris), got ${forestTris}`);
  const sculptDc = session.manifest.drawCalls.find((dc) => dc.objectName === "GeoNodesSculpt");
  assert.ok(sculptDc && sculptDc.primitive.idxCount / 3 === 192, "Expected Subsurf(2) cube = 192 tris");
  const clothDc = session.manifest.drawCalls.find((dc) => dc.objectName === "BakedClothBanner");
  assert.ok(clothDc && clothDc.primitive.idxCount / 3 === 200, "Expected 10x10 cloth grid = 200 tris");
  session.dispose();
}

// 17b. Custom properties (obj["key"]) reach the manifest, linked duplicates included
{
  const data = fs.readFileSync(path.join(fixturesDir, "32_custom_properties.blend"));
  const session = engine.load(data);
  const { objects, diagnostics } = session.manifest;
  const byName = Object.fromEntries(objects.map((o) => [o.name, o]));
  for (let i = 0; i < 4; i++) {
    const o = byName[i === 0 ? "Stick" : `Stick.00${i}`];
    assert.deepEqual(o.properties, { id: `stick-${i}`, level: i });
  }
  assert.deepEqual(byName.Tagged.properties, {
    ratio: 0.25,
    ok: true,
    color: [0.1, 0.2, 0.3],
    counts: [1, 2, 3],
    flags: [1, 0],
  });
  assert.equal(byName.MainCamera.properties, undefined);
  assert.equal(diagnostics.skippedCustomProperties, 1); // the 5,000-character "huge"
  session.dispose();
}

// 18. Verify error handling on corrupted input
{
  assert.throws(() => engine.load(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8])));
}

// 19. Verify single-package subpath exports (`blend-viewer/engine` & `blend-viewer/bake-http`)
{
  const engineMod = await import("../dist/engine.js");
  assert.equal(typeof engineMod.BlendWasmEngine.instantiate, "function");
  assert.ok(engineMod.DEFAULT_WASM_URL instanceof URL, "Expected DEFAULT_WASM_URL to be a URL");
  assert.ok(engineMod.DEFAULT_WASM_URL.href.endsWith("/wasm/blend_wasm.wasm"));
  assert.equal(typeof engineMod.HttpBakeProvider, "function");

  const bakeMod = await import("../dist/bake-http.js");
  const provider = new bakeMod.HttpBakeProvider({ endpoint: "https://bake.example.com/bake" });
  assert.equal(provider.name, "http-bake");
  assert.equal(provider.shouldBake({ fidelity: "full" }), false);
  assert.equal(provider.shouldBake({ fidelity: "partial" }), true);
}

console.log("All M0-M12 blend-viewer JS/WASM/GLB/ShaderGraph/Animation/Skinning/Packaging tests passed!");

