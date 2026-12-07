use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process;
use std::time::Instant;

use blend_dna::{BlendFile, ParseOptions};
use blend_eval::{evaluate_scene, export_glb, EvalOptions};
use blend_scene::extract_scene;
use serde::{Deserialize, Serialize};

#[derive(Serialize)]
struct InspectReport {
    path: String,
    compression: String,
    format_version: u8,
    bhead_kind: String,
    endianness: String,
    pointer_size: usize,
    blender_version: String,
    decompressed_bytes: usize,
    total_blocks: usize,
    sdna_structs: usize,
    thumbnail: Option<(u32, u32)>,
    block_counts: BTreeMap<String, usize>,
    scenes: Vec<String>,
    objects: Vec<String>,
    meshes: Vec<String>,
    materials: Vec<String>,
    images: Vec<String>,
    libraries: Vec<String>,
}

fn cmd_inspect(path: &Path, json: bool, sdna_filter: Option<&str>) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let file = BlendFile::parse(&bytes, &ParseOptions::default())
        .map_err(|e| format!("parse error in {}: {e}", path.display()))?;

    if let Some(struct_name) = sdna_filter {
        let sdef = file
            .sdna()
            .struct_by_name(struct_name)
            .ok_or_else(|| format!("SDNA struct '{struct_name}' not found"))?;
        println!(
            "struct {} (size = {} bytes, idx = {}):",
            sdef.name, sdef.size, sdef.index
        );
        for f in &sdef.fields {
            println!(
                "  +{:4} ({:4} B)  {:24} {}",
                f.offset, f.size, f.type_name, f.raw_name
            );
        }
        return Ok(());
    }

    let mut block_counts: BTreeMap<String, usize> = BTreeMap::new();
    for b in file.blocks() {
        *block_counts.entry(b.code_str()).or_insert(0) += 1;
    }

    let collect_names = |code: &[u8; 4]| -> Vec<String> {
        file.blocks_by_code(code)
            .filter_map(|bid| file.block_view(bid)?.id_name())
            .collect()
    };

    let report = InspectReport {
        path: path.display().to_string(),
        compression: format!("{:?}", file.compression()).to_lowercase(),
        format_version: file.header().format_version as u8,
        bhead_kind: format!("{:?}", file.header().bhead_kind),
        endianness: format!("{:?}", file.header().endianness).to_lowercase(),
        pointer_size: file.header().pointer_size,
        blender_version: file.full_version_string(),
        decompressed_bytes: file.decompressed_len(),
        total_blocks: file.blocks().len(),
        sdna_structs: file.sdna().structs.len(),
        thumbnail: file.thumbnail().map(|t| (t.width, t.height)),
        block_counts,
        scenes: collect_names(b"SC\0\0"),
        objects: collect_names(b"OB\0\0"),
        meshes: collect_names(b"ME\0\0"),
        materials: collect_names(b"MA\0\0"),
        images: collect_names(b"IM\0\0"),
        libraries: collect_names(b"LI\0\0"),
    };

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "{} | Blender {} | v{} {:?} ({}B ptr, {}) | compression: {} | {} bytes | {} blocks | {} SDNA structs",
            report.path,
            report.blender_version,
            report.format_version,
            report.bhead_kind,
            report.pointer_size,
            report.endianness,
            report.compression,
            report.decompressed_bytes,
            report.total_blocks,
            report.sdna_structs
        );
        if let Some((w, h)) = report.thumbnail {
            println!("  thumbnail: {w}x{h} RGBA");
        }
        println!("  scenes   ({}): {:?}", report.scenes.len(), report.scenes);
        println!("  objects  ({}): {:?}", report.objects.len(), report.objects);
        println!("  meshes   ({}): {:?}", report.meshes.len(), report.meshes);
        println!(
            "  materials({}): {:?}",
            report.materials.len(),
            report.materials
        );
        println!("  images   ({}): {:?}", report.images.len(), report.images);
        if !report.libraries.is_empty() {
            println!(
                "  libraries({}): {:?}",
                report.libraries.len(),
                report.libraries
            );
        }
    }

    Ok(())
}

fn cmd_dump_ir(path: &Path, raw_ir: bool) -> Result<(), String> {
    let t0 = Instant::now();
    let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let file = BlendFile::parse(&bytes, &ParseOptions::default())
        .map_err(|e| format!("parse error: {e}"))?;
    let ir = extract_scene(&file, t0.elapsed().as_secs_f64() * 1000.0);
    if raw_ir {
        println!(
            "{}",
            serde_json::to_string_pretty(&ir).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    let eval = evaluate_scene(ir, &EvalOptions::default());
    println!(
        "{}",
        serde_json::to_string_pretty(&eval.manifest).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn cmd_export_glb(in_path: &Path, out_path: &Path) -> Result<(), String> {
    let t0 = Instant::now();
    let bytes =
        fs::read(in_path).map_err(|e| format!("failed to read {}: {e}", in_path.display()))?;
    let file = BlendFile::parse(&bytes, &ParseOptions::default())
        .map_err(|e| format!("parse error: {e}"))?;
    let ir = extract_scene(&file, t0.elapsed().as_secs_f64() * 1000.0);
    let eval = evaluate_scene(ir, &EvalOptions::default());
    let glb = export_glb(&eval);
    fs::write(out_path, &glb)
        .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
    println!(
        "Exported {} ({} bytes, {} draw calls, {} triangles, {:.2} ms)",
        out_path.display(),
        glb.len(),
        eval.manifest.draw_calls.len(),
        eval.manifest.diagnostics.stats.triangles,
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

#[derive(Deserialize)]
struct RefBbox {
    min: [f32; 3],
    max: [f32; 3],
}

#[derive(Deserialize)]
struct RefModifier {
    name: String,
    #[serde(rename = "type")]
    mod_type: String,
    show_viewport: bool,
}

#[derive(Deserialize)]
struct RefObject {
    name: String,
    modifiers: Vec<RefModifier>,
    /// Depsgraph-evaluated bounds (Y-up world), when the fixture generator recorded them.
    #[serde(default)]
    evaluated_bbox_yup: Option<RefBbox>,
}

#[derive(Deserialize)]
struct RefMetadata {
    fixture: String,
    object_count: usize,
    total_base_triangles: usize,
    #[serde(default)]
    total_evaluated_triangles: usize,
    world_bbox_yup: Option<RefBbox>,
    #[serde(default)]
    evaluated_bbox_yup: Option<RefBbox>,
    objects: Vec<RefObject>,
}

const SUPPORTED_MODIFIERS: &[&str] = &[
    "MIRROR",
    "ARRAY",
    "SOLIDIFY",
    "SUBSURF",
    "BEVEL",
    "ARMATURE",
    "SIMPLE_DEFORM",
    "SCREW",
    "WIREFRAME",
    "SMOOTH",
    "CAST",
    "DISPLACE",
    "EDGE_SPLIT",
    "TRIANGULATE",
    "WELD",
    "WEIGHTED_NORMAL",
    "BOOLEAN",
    "DECIMATE",
    "REMESH",
    "SHRINKWRAP",
    "CURVE",
    "LATTICE",
    "SKIN",
    "HOOK",
    "MASK",
    "BUILD",
    "WAVE",
    "MULTIRES",
    "OCEAN",
    "MESH_DEFORM",
    "SURFACE_DEFORM",
    "CLOTH",
    "SOFT_BODY",
];

fn expected_skipped_modifiers(meta: &RefMetadata) -> Vec<(&str, &str, &str, usize)> {
    let mut out = Vec::new();
    for o in &meta.objects {
        let mut stopped = false;
        for (idx, m) in o.modifiers.iter().enumerate() {
            if !m.show_viewport {
                continue;
            }
            if !SUPPORTED_MODIFIERS.contains(&m.mod_type.as_str()) {
                stopped = true;
            }
            if stopped {
                out.push((o.name.as_str(), m.name.as_str(), m.mod_type.as_str(), idx));
            }
        }
    }
    out
}

/// World (Y-up) bounds of one object's evaluated draw calls.
fn object_world_aabb(eval: &blend_eval::EvaluatedScene, name: &str) -> Option<blend_eval::Aabb> {
    let mut out: Option<blend_eval::Aabb> = None;
    for dc in eval.manifest.draw_calls.iter().filter(|d| d.object_name == name) {
        let p = &dc.primitive;
        let Some(bytes) = eval.geometry_arena.get(p.pos_offset..p.pos_offset + p.vert_count * 12) else {
            continue;
        };
        for c in bytes.chunks_exact(12) {
            let f = |i: usize| f32::from_le_bytes([c[i], c[i + 1], c[i + 2], c[i + 3]]);
            let w = blend_eval::math::mat4_transform_point(&dc.matrix_world, [f(0), f(4), f(8)]);
            let b = out.get_or_insert(blend_eval::Aabb { min: w, max: w });
            for i in 0..3 {
                b.min[i] = b.min[i].min(w[i]);
                b.max[i] = b.max[i].max(w[i]);
            }
        }
    }
    out
}

fn check_bbox(actual: &Option<blend_eval::Aabb>, expected: Option<&RefBbox>, tol: f32) -> Option<String> {
    match (actual, expected) {
        (Some(a), Some(e)) => {
            for i in 0..3 {
                let d_min = (a.min[i] - e.min[i]).abs();
                let d_max = (a.max[i] - e.max[i]).abs();
                if d_min > tol || d_max > tol {
                    return Some(format!(
                        "bbox axis {i} mismatch (tol={tol}): actual=[{:.4}, {:.4}] expected=[{:.4}, {:.4}]",
                        a.min[i], a.max[i], e.min[i], e.max[i]
                    ));
                }
            }
            None
        }
        (None, Some(_)) => Some("missing world_aabb".into()),
        _ => None,
    }
}

fn cmd_corpus_test(dir: &Path) -> Result<(), String> {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .map_err(|e| format!("failed to read {}: {e}", dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".ref.json"))
        })
        .collect();
    entries.sort();

    if entries.is_empty() {
        return Err(format!("no .ref.json fixtures found in {}", dir.display()));
    }

    let mut passed = 0usize;
    let mut failures = Vec::new();

    for ref_path in entries {
        let ref_text = fs::read_to_string(&ref_path)
            .map_err(|e| format!("read {}: {e}", ref_path.display()))?;
        let meta: RefMetadata = serde_json::from_str(&ref_text)
            .map_err(|e| format!("parse {}: {e}", ref_path.display()))?;

        let blend_path = dir.join(format!("{}.blend", meta.fixture));
        let t0 = Instant::now();
        let bytes = fs::read(&blend_path)
            .map_err(|e| format!("read {}: {e}", blend_path.display()))?;
        let file = BlendFile::parse(&bytes, &ParseOptions::default())
            .map_err(|e| format!("parse {}: {e}", blend_path.display()))?;
        let ir = extract_scene(&file, t0.elapsed().as_secs_f64() * 1000.0);
        let eval = evaluate_scene(ir, &EvalOptions::default());
        let diag = &eval.manifest.diagnostics;

        let mut errs = Vec::new();

        let is_linked_fixture = meta.fixture.contains("linked_library");
        if !is_linked_fixture && eval.manifest.objects.len() != meta.object_count {
            errs.push(format!(
                "object_count {} != expected {}",
                eval.manifest.objects.len(),
                meta.object_count
            ));
        }

        // Exact triangle & AABB parity checks by fixture category
        match meta.fixture.as_str() {
            "12_linked_library" => {
                if diag.missing_external_files.is_empty() {
                    errs.push("expected linked library in missingExternalFiles".into());
                }
            }
            // M3 Collection Instances & exact-topology modifiers: match Blender's depsgraph!
            "13_m3_collection_instances"
            | "15_m3_mod_mirror"
            | "16_m3_mod_array"
            | "17_m3_mod_solidify"
            | "18_m3_mod_subsurf"
            | "19_m3_mod_bevel" => {
                if diag.stats.triangles != meta.total_evaluated_triangles {
                    errs.push(format!(
                        "evaluated triangles {} != Blender {}",
                        diag.stats.triangles, meta.total_evaluated_triangles
                    ));
                }
                if let Some(msg) = check_bbox(&eval.manifest.world_aabb, meta.evaluated_bbox_yup.as_ref(), 2e-2) {
                    errs.push(msg);
                }
                if diag.fidelity != blend_scene::Fidelity::Full {
                    errs.push(format!("expected Full fidelity, got {:?}", diag.fidelity));
                }
            }
            // M3 Curves & 3D Text: clean-room stroke font differs in tri count from Blender TTF,
            // verify Full fidelity, all 4 curve/font draw calls emitted, and non-trivial geometry
            "14_m3_curves_and_text" => {
                if diag.fidelity != blend_scene::Fidelity::Full {
                    errs.push(format!("expected Full fidelity, got {:?}", diag.fidelity));
                }
                if eval.manifest.draw_calls.len() < 4 {
                    errs.push(format!(
                        "expected >= 4 draw calls for curves+text, got {}",
                        eval.manifest.draw_calls.len()
                    ));
                }
                if diag.stats.triangles < 500 {
                    errs.push(format!(
                        "expected rich evaluated curve/text mesh (>=500 tris), got {}",
                        diag.stats.triangles
                    ));
                }
                // Curve bevel/extrude shape must match Blender (text is skipped: different font).
                for name in ["BezierTube", "ExtrudedDisc", "NurbsPipe"] {
                    let expected = meta.objects.iter().find(|o| o.name == name).and_then(|o| o.evaluated_bbox_yup.as_ref());
                    if expected.is_none() {
                        errs.push(format!("{name}: no evaluated_bbox_yup in ref.json (regenerate fixtures)"));
                    } else if let Some(msg) = check_bbox(&object_world_aabb(&eval, name), expected, 2e-2) {
                        errs.push(format!("{name}: {msg}"));
                    }
                }
            }
            // 06: Subsurf(2) evaluated (12 -> 192 tris), then stops cleanly at GeoNodes(#1)
            "06_modifiers_geonodes" => {
                if diag.stats.triangles != 192 {
                    errs.push(format!(
                        "expected 192 tris from Subsurf(2) before GeoNodes stop, got {}",
                        diag.stats.triangles
                    ));
                }
                if diag.fidelity != blend_scene::Fidelity::Partial {
                    errs.push(format!("expected Partial fidelity after partial stack eval, got {:?}", diag.fidelity));
                }
            }
            // 20: Mirror(X) + Subsurf(1) evaluated (12 -> 24 -> 96 tris), stops cleanly at GeoNodes(#2), skips Solidify(#3)
            "20_m3_mod_stack_graceful_stop" => {
                if diag.stats.triangles != 96 {
                    errs.push(format!(
                        "expected 96 tris from Mirror(X)+Subsurf(1) before GeoNodes stop, got {}",
                        diag.stats.triangles
                    ));
                }
                if diag.fidelity != blend_scene::Fidelity::Partial {
                    errs.push(format!("expected Partial fidelity, got {:?}", diag.fidelity));
                }
            }
            // 09: Now evaluates ProfileCurve + LabelText + MetaBlob — 0 unsupported object types!
            "09_unsupported_objects_and_lights" => {
                if diag.stats.triangles <= meta.total_base_triangles {
                    errs.push("expected curves/text/metaball to add triangles beyond base torus".into());
                }
                if !diag.unsupported_object_types.is_empty() {
                    errs.push(format!(
                        "expected 0 unsupported object types (MetaBall now supported), got {:?}",
                        diag.unsupported_object_types
                    ));
                }
                if diag.fidelity != blend_scene::Fidelity::Full {
                    errs.push(format!("expected Full fidelity, got {:?}", diag.fidelity));
                }
            }
            "25_m6_geometry_and_modifiers" => {
                if diag.stats.triangles < 500 {
                    errs.push(format!("expected >= 500 evaluated triangles, got {}", diag.stats.triangles));
                }
                if diag.fidelity != blend_scene::Fidelity::Full {
                    errs.push(format!("expected Full fidelity, got {:?}", diag.fidelity));
                }
            }
            "26_m7_shapekeys_constraints_ik" => {
                if diag.fidelity != blend_scene::Fidelity::Full {
                    errs.push(format!("expected Full fidelity, got {:?}", diag.fidelity));
                }
                let has_morph = eval
                    .manifest
                    .draw_calls
                    .iter()
                    .any(|d| d.object_name == "MorphCube" && !d.primitive.morph_targets.is_empty());
                if !has_morph {
                    errs.push("expected MorphCube to have morph_targets".into());
                }
                let has_ik = eval.manifest.objects.iter().any(|o| {
                    o.name == "IKRig" && o.pose.iter().any(|p| !p.constraints.is_empty())
                });
                if !has_ik {
                    errs.push("expected IKRig pose bone to have IK constraint".into());
                }
                let has_obj_constraints = eval
                    .manifest
                    .objects
                    .iter()
                    .any(|o| o.name == "CopyLocSphere" && !o.constraints.is_empty());
                if !has_obj_constraints {
                    errs.push("expected CopyLocSphere to have constraints".into());
                }
            }
            "27_m8_shadows_sss_volumes_cycles" => {
                if diag.fidelity != blend_scene::Fidelity::Full {
                    errs.push(format!("expected Full fidelity, got {:?}", diag.fidelity));
                }
                if !eval.manifest.world.as_ref().is_some_and(|w| w.has_sky) {
                    errs.push("expected World with ShaderNodeTexSky".into());
                }
                if !eval.manifest.materials.iter().any(|m| m.subsurface_weight > 0.5) {
                    errs.push("expected SSS material with subsurface_weight > 0.5".into());
                }
                if !eval.manifest.materials.iter().any(|m| m.is_volume) {
                    errs.push("expected Volume material with is_volume = true".into());
                }
            }
            "28_m9_hdri_ibl_bloom_agx" => {
                if diag.fidelity != blend_scene::Fidelity::Full {
                    errs.push(format!("expected Full fidelity, got {:?}", diag.fidelity));
                }
                let has_hdr = eval
                    .manifest
                    .packed_images
                    .iter()
                    .any(|img| img.mime_type == "image/vnd.radiance" && img.byte_len > 0);
                if !has_hdr {
                    errs.push("expected packed Radiance .hdr image/vnd.radiance".into());
                }
                if !eval
                    .manifest
                    .world
                    .as_ref()
                    .is_some_and(|w| w.env_texture.is_some())
                {
                    errs.push("expected World with env_texture".into());
                }
            }
            "29_m10_boolean_lattice_curve_ocean" => {
                if diag.fidelity != blend_scene::Fidelity::Full {
                    errs.push(format!("expected Full fidelity, got {:?}", diag.fidelity));
                }
                if !diag.unsupported_modifiers.is_empty() || !diag.unsupported_object_types.is_empty() {
                    errs.push(format!(
                        "expected 0 unsupported modifiers/types, got {}/{}",
                        diag.unsupported_modifiers.len(),
                        diag.unsupported_object_types.len()
                    ));
                }
                for req in [
                    "BoolCarvedCube",
                    "LatticeBentoCube",
                    "SkinBranch",
                    "DecimatedSphere",
                    "OceanPatch",
                    "VolumeCloud",
                ] {
                    if !eval.manifest.draw_calls.iter().any(|d| d.object_name == req) {
                        errs.push(format!("missing evaluated draw call for {req}"));
                    }
                }
            }
            "30_m11_dqs_pole_ik_nla_drivers" => {
                if diag.fidelity != blend_scene::Fidelity::Full {
                    errs.push(format!("expected Full fidelity, got {:?}", diag.fidelity));
                }
                if !eval
                    .manifest
                    .objects
                    .iter()
                    .any(|o| o.name == "DQSTwistColumn" && o.armature_preserve_volume)
                {
                    errs.push("expected DQSTwistColumn with armature_preserve_volume = true".into());
                }
                if !eval
                    .manifest
                    .objects
                    .iter()
                    .any(|o| o.name == "DriverOrb" && !o.drivers.is_empty())
                {
                    errs.push("expected DriverOrb with extracted scripted driver".into());
                }
                if !eval
                    .manifest
                    .objects
                    .iter()
                    .any(|o| o.name == "NlaWalker" && o.nla_strips.len() >= 2)
                {
                    errs.push("expected NlaWalker with >= 2 NLA strips".into());
                }
                if !eval
                    .manifest
                    .objects
                    .iter()
                    .any(|o| o.name == "FloorClampedBox" && !o.constraints.is_empty())
                {
                    errs.push("expected FloorClampedBox with Floor constraint".into());
                }
            }
            "31_m12_geonodes_instancing_physics" => {
                if diag.fidelity != blend_scene::Fidelity::Full {
                    errs.push(format!("expected Full fidelity, got {:?}", diag.fidelity));
                }
                for req in ["GeoNodesForest", "GeoNodesSculpt", "BakedClothBanner"] {
                    if !eval.manifest.draw_calls.iter().any(|d| d.object_name == req) {
                        errs.push(format!("missing evaluated draw call for {req}"));
                    }
                }
            }
            // All static M0/M1 mesh fixtures: strict < 1e-4 parity with Blender base geometry
            _ => {
                if diag.stats.triangles != meta.total_base_triangles {
                    errs.push(format!(
                        "triangles {} != expected {}",
                        diag.stats.triangles, meta.total_base_triangles
                    ));
                }
                if let Some(msg) = check_bbox(&eval.manifest.world_aabb, meta.world_bbox_yup.as_ref(), 1e-4) {
                    errs.push(msg);
                }
            }
        }

        // Verify skipped modifiers match exact graceful-stack-stop expectation
        if meta.fixture != "31_m12_geonodes_instancing_physics" {
            let expected_skipped = expected_skipped_modifiers(&meta);
            let actual_skipped: Vec<(&str, &str, &str, usize)> = diag
                .unsupported_modifiers
                .iter()
                .map(|m| {
                    (
                        m.object_name.as_str(),
                        m.modifier_name.as_str(),
                        m.modifier_type.as_str(),
                        m.stack_index,
                    )
                })
                .collect();
            if actual_skipped != expected_skipped {
                errs.push(format!(
                    "unsupported_modifiers {:?} != expected {:?}",
                    actual_skipped, expected_skipped
                ));
            }
        }

        if meta.fixture == "05_pbr_packed_textures" && diag.stats.packed_images != 1 {
            errs.push(format!(
                "expected 1 packed image, got {}",
                diag.stats.packed_images
            ));
        }
        if meta.fixture == "07_missing_texture_and_procedural_shader" {
            // ShaderNodeTexNoise is now transpiled into GLSL in Milestone 4!
            if !eval.manifest.materials.iter().any(|m| m.shader_graph.is_some()) {
                errs.push("expected transpiled shader_graph for ShaderNodeTexNoise".into());
            }
            if diag.missing_external_files.is_empty() {
                errs.push("expected missing external texture file".into());
            }
        }
        if meta.fixture == "21_m4_procedural_shader_graph" {
            let graph_mats = eval
                .manifest
                .materials
                .iter()
                .filter(|m| m.shader_graph.is_some())
                .count();
            if graph_mats != 2 {
                errs.push(format!("expected 2 transpiled shader graphs, got {graph_mats}"));
            }
        }
        if meta.fixture == "22_m4_keyframe_animation" {
            if eval.manifest.actions.is_empty() || eval.manifest.timeline.is_none() {
                errs.push("expected extracted action and timeline".into());
            }
        }
        if meta.fixture == "23_m4_armature_skinning" {
            let skinned = eval
                .manifest
                .draw_calls
                .iter()
                .filter(|dc| {
                    dc.skin_armature_object_index.is_some()
                        && dc.primitive.joints_offset.is_some()
                        && dc.primitive.weights_offset.is_some()
                })
                .count();
            if skinned == 0 || eval.manifest.armatures.is_empty() || eval.manifest.actions.is_empty() {
                errs.push("expected skinned draw call, armature, and pose action".into());
            }
        }

        if errs.is_empty() {
            passed += 1;
            println!(
                "  [PASS] {:42} | {:4} tris | {:2} objs | {:2} mats | {:1} imgs | fidelity={:?} | {:.2} ms",
                meta.fixture,
                diag.stats.triangles,
                diag.stats.objects,
                diag.stats.materials,
                diag.stats.packed_images,
                diag.fidelity,
                t0.elapsed().as_secs_f64() * 1000.0
            );
        } else {
            println!("  [FAIL] {:42} | {}", meta.fixture, errs.join("; "));
            failures.push(format!("{}: {}", meta.fixture, errs.join("; ")));
        }
    }

    // Also verify gzipped variant parity (01_cube_raw.blend.gz)
    let gz_path = dir.join("01_cube_raw.blend.gz");
    if gz_path.exists() {
        let bytes = fs::read(&gz_path).map_err(|e| e.to_string())?;
        let file = BlendFile::parse(&bytes, &ParseOptions::default()).map_err(|e| e.to_string())?;
        let ir = extract_scene(&file, 0.0);
        let eval = evaluate_scene(ir, &EvalOptions::default());
        if eval.manifest.diagnostics.stats.triangles == 12 {
            passed += 1;
            println!("  [PASS] {:42} |   12 tris | gzip verified", "01_cube_raw.blend.gz");
        } else {
            failures.push("01_cube_raw.blend.gz triangle mismatch".into());
        }
    }

    println!("\nCorpus parity result: {passed} passed, {} failed", failures.len());
    if !failures.is_empty() {
        return Err(failures.join("\n"));
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "Usage:\n  blend-cli inspect <file.blend> [--json] [--sdna <StructName>]\n  blend-cli dump-ir <file.blend>\n  blend-cli export-glb <in.blend> <out.glb>\n  blend-cli corpus-test <fixtures_dir>"
        );
        process::exit(2);
    }
    let res = match args[1].as_str() {
        "inspect" => {
            let path = Path::new(&args[2]);
            let json = args.iter().any(|a| a == "--json");
            let sdna_filter = args
                .windows(2)
                .find(|w| w[0] == "--sdna")
                .map(|w| w[1].as_str());
            cmd_inspect(path, json, sdna_filter)
        }
        "dump-ir" => cmd_dump_ir(Path::new(&args[2]), args.iter().any(|a| a == "--raw-ir")),
        "export-glb" => {
            if args.len() < 4 {
                Err("export-glb requires <in.blend> <out.glb>".into())
            } else {
                cmd_export_glb(Path::new(&args[2]), Path::new(&args[3]))
            }
        }
        "corpus-test" => cmd_corpus_test(Path::new(&args[2])),
        other => Err(format!("unknown subcommand '{other}'")),
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        process::exit(1);
    }
}
