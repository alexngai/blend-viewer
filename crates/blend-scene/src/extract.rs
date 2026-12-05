use std::collections::{HashMap, HashSet};

use blend_dna::{BlendFile, BlockId, StructView};

use crate::ir::{
    CameraData, CameraProjection, CollectionNode, Fidelity, LightData, LightKind, MeshData,
    ObjectKind, SceneDiagnostics, SceneIR, SceneObject, SceneStats, ThumbnailData,
    UnsupportedModifier, UnsupportedObjectType,
};
use crate::material::MaterialContext;
use crate::mesh::{extract_material_slots, extract_mesh};

// Blender `Object.type` constants (`DNA_object_types.h`)
const OB_EMPTY: i32 = 0;
const OB_MESH: i32 = 1;
const OB_CURVES_LEGACY: i32 = 2;
const OB_SURF: i32 = 3;
const OB_FONT: i32 = 4;
const OB_MBALL: i32 = 5;
const OB_LAMP: i32 = 10;
const OB_CAMERA: i32 = 11;
const OB_SPEAKER: i32 = 12;
const OB_LIGHTPROBE: i32 = 13;
const OB_LATTICE: i32 = 22;
const OB_ARMATURE: i32 = 25;
const OB_GPENCIL_LEGACY: i32 = 26;
const OB_CURVES: i32 = 27;
const OB_POINTCLOUD: i32 = 28;
const OB_VOLUME: i32 = 29;
const OB_GREASE_PENCIL: i32 = 30;

// Visibility flags
const OB_HIDE_VIEWPORT: i64 = 1 << 0;
const COLLECTION_HIDE_VIEWPORT: i64 = 1 << 0;

// Modifier realtime viewport flag (`eModifierMode_Realtime = 1`)
const MODIFIER_MODE_REALTIME: i64 = 1;

const IDENTITY_MAT4: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0, //
];

/// Extracts a normalized [`SceneIR`] and [`SceneDiagnostics`] from a parsed [`BlendFile`].
pub fn extract_scene(blend: &BlendFile<'_>, parse_ms: f64) -> SceneIR {
    // 1. Locate active Scene via FileGlobal.curscene or fallback to first SC block
    let scene_bid = blend
        .blocks_by_code(b"GLOB")
        .next()
        .and_then(|gbid| blend.block_view(gbid))
        .and_then(|g| g.deref_block("curscene"))
        .or_else(|| blend.blocks_by_code(b"SC\0\0").next());

    let scene_view = scene_bid.and_then(|bid| blend.block_view(bid));
    let scene_name = scene_view
        .as_ref()
        .and_then(|s| s.id_name())
        .unwrap_or_else(|| "Scene".to_string());
    let active_camera_ob_bid = scene_view.as_ref().and_then(|s| s.deref_block("camera"));

    let mut ctx = ExtractContext {
        blend,
        objects: Vec::new(),
        object_map: HashMap::new(),
        meshes: Vec::new(),
        mesh_map: HashMap::new(),
        cameras: Vec::new(),
        lights: Vec::new(),
        active_camera_ob_bid,
        active_camera: None,
        mat_ctx: MaterialContext::new(),
        unsupported_modifiers: Vec::new(),
        unsupported_object_types: Vec::new(),
    };

    // 2. Build collection hierarchy from Scene.master_collection
    let root_collection = if let Some(mc_bid) = scene_view
        .as_ref()
        .and_then(|s| s.deref_block("master_collection"))
    {
        let mut visited_cols = HashSet::new();
        ctx.extract_collection(mc_bid, true, &mut visited_cols)
    } else {
        // Fallback for pre-2.8 / minimal synthetic files without master_collection
        let mut object_indices = Vec::new();
        for ob_bid in blend.blocks_by_code(b"OB\0\0") {
            if let Some(idx) = ctx.extract_object(ob_bid, true) {
                object_indices.push(idx);
            }
        }
        CollectionNode {
            name: "Scene Collection".to_string(),
            visible: true,
            object_indices,
            children: Vec::new(),
        }
    };

    // 3. Record linked external `.blend` libraries (`LI` blocks)
    for li_bid in blend.blocks_by_code(b"LI\0\0") {
        if let Some(lview) = blend.block_view(li_bid) {
            let path = lview
                .get_str("name")
                .or_else(|| lview.get_str("filepath_abs"))
                .or_else(|| lview.id_name())
                .unwrap_or_else(|| "linked.blend".to_string());
            if !path.is_empty() && !ctx.mat_ctx.missing_external_files.contains(&path) {
                ctx.mat_ctx.missing_external_files.push(path);
            }
        }
    }

    // 4. Compute stats and fidelity classification
    let total_triangles: usize = ctx
        .objects
        .iter()
        .filter_map(|o| o.mesh_index)
        .filter_map(|mi| ctx.meshes.get(mi))
        .map(|m| m.estimated_triangles())
        .sum();

    let has_unsupported_mods = !ctx.unsupported_modifiers.is_empty();
    let has_other_gaps = !ctx.unsupported_object_types.is_empty()
        || !ctx.mat_ctx.unsupported_shader_nodes.is_empty()
        || !ctx.mat_ctx.missing_external_files.is_empty();

    let fidelity = if !has_unsupported_mods && !has_other_gaps {
        Fidelity::Full
    } else if has_unsupported_mods {
        Fidelity::BaseOnly
    } else {
        Fidelity::Partial
    };

    let thumbnail = blend.thumbnail().map(|t| ThumbnailData {
        width: t.width,
        height: t.height,
        rgba: t.rgba,
    });

    let diagnostics = SceneDiagnostics {
        blender_version: blend.full_version_string(),
        file_format_version: blend.header().format_version as u8,
        compression: blend.compression(),
        fidelity,
        stats: SceneStats {
            objects: ctx.objects.len(),
            meshes: ctx.meshes.len(),
            triangles: total_triangles,
            materials: ctx.mat_ctx.materials.len(),
            packed_images: ctx.mat_ctx.packed_images.len(),
            parse_ms,
        },
        unsupported_modifiers: ctx.unsupported_modifiers,
        unsupported_object_types: ctx.unsupported_object_types,
        unsupported_shader_nodes: ctx.mat_ctx.unsupported_shader_nodes,
        missing_external_files: ctx.mat_ctx.missing_external_files,
        truncated_by_budget: false,
    };

    SceneIR {
        scene_name,
        active_camera: ctx.active_camera,
        root_collection,
        objects: ctx.objects,
        meshes: ctx.meshes,
        materials: ctx.mat_ctx.materials,
        packed_images: ctx.mat_ctx.packed_images,
        cameras: ctx.cameras,
        lights: ctx.lights,
        thumbnail,
        diagnostics,
    }
}

struct ExtractContext<'a> {
    blend: &'a BlendFile<'a>,
    objects: Vec<SceneObject>,
    object_map: HashMap<BlockId, usize>,
    meshes: Vec<MeshData>,
    mesh_map: HashMap<BlockId, usize>,
    cameras: Vec<CameraData>,
    lights: Vec<LightData>,
    active_camera_ob_bid: Option<BlockId>,
    active_camera: Option<usize>,
    mat_ctx: MaterialContext,
    unsupported_modifiers: Vec<UnsupportedModifier>,
    unsupported_object_types: Vec<UnsupportedObjectType>,
}

impl<'a> ExtractContext<'a> {
    fn extract_collection(
        &mut self,
        col_bid: BlockId,
        parent_visible: bool,
        visited: &mut HashSet<BlockId>,
    ) -> CollectionNode {
        if !visited.insert(col_bid) {
            return CollectionNode {
                name: "(cyclic collection)".to_string(),
                visible: false,
                object_indices: Vec::new(),
                children: Vec::new(),
            };
        }

        let Some(col_view) = self.blend.block_view(col_bid) else {
            return CollectionNode {
                name: "Collection".to_string(),
                visible: parent_visible,
                object_indices: Vec::new(),
                children: Vec::new(),
            };
        };

        let name = col_view
            .id_name()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Scene Collection".to_string());
        let flag = col_view.get_int_any("flag").unwrap_or(0);
        let self_visible = (flag & COLLECTION_HIDE_VIEWPORT) == 0;
        let effective_visible = parent_visible && self_visible;

        let mut object_indices = Vec::new();
        for (_, co_view) in col_view.iter_listbase("gobject") {
            if let Some(ob_bid) = co_view.deref_block("ob") {
                if let Some(idx) = self.extract_object(ob_bid, effective_visible) {
                    object_indices.push(idx);
                }
            }
        }

        let mut children = Vec::new();
        for (_, cc_view) in col_view.iter_listbase("children") {
            if let Some(child_bid) = cc_view.deref_block("collection") {
                children.push(self.extract_collection(child_bid, effective_visible, visited));
            }
        }

        CollectionNode {
            name,
            visible: self_visible,
            object_indices,
            children,
        }
    }

    fn extract_object(&mut self, ob_bid: BlockId, collection_visible: bool) -> Option<usize> {
        if let Some(&existing) = self.object_map.get(&ob_bid) {
            // If linked into multiple collections, visible if visible in at least one
            if collection_visible {
                self.objects[existing].visible = true;
            }
            return Some(existing);
        }

        let view = self.blend.block_view(ob_bid)?;
        let name = view.id_name().unwrap_or_else(|| "Object".to_string());
        let ob_type = view.get_int_any("type").unwrap_or(OB_EMPTY as i64) as i32;
        let blender_type_name = object_type_name(ob_type).to_string();

        let vis_flag = view
            .get_int_any("visibility_flag")
            .or_else(|| view.get_int_any("restrictflag"))
            .unwrap_or(0);
        let self_visible = (vis_flag & OB_HIDE_VIEWPORT) == 0;
        let visible = collection_visible && self_visible;

        let matrix_world = read_object_matrix(&view);

        // Inspect modifiers stack
        for (stack_index, (_, mview)) in view.iter_listbase("modifiers").enumerate() {
            let mode = mview
                .get_int_any("mode")
                .or_else(|| mview.get_int_any("modifier.mode"))
                .unwrap_or(MODIFIER_MODE_REALTIME);
            if (mode & MODIFIER_MODE_REALTIME) == 0 {
                continue;
            }
            let mod_name = mview
                .get_str("name")
                .or_else(|| mview.get_str("modifier.name"))
                .unwrap_or_else(|| format!("Modifier_{stack_index}"));
            let mod_type_num = mview
                .get_int_any("type")
                .or_else(|| mview.get_int_any("modifier.type"))
                .unwrap_or(-1) as i32;
            self.unsupported_modifiers.push(UnsupportedModifier {
                object_name: name.clone(),
                modifier_name: mod_name,
                modifier_type: modifier_type_name(mod_type_num).to_string(),
                stack_index,
            });
        }

        // Object-level material overrides (`Object.mat` + `Object.matbits`)
        let material_overrides = self.extract_object_material_overrides(&view);

        let mut mesh_index = None;
        let mut camera_index = None;
        let mut light_index = None;
        let mut instance_collection = None;

        let kind = match ob_type {
            OB_MESH => {
                if let Some(data_bid) = view.deref_block("data") {
                    let mi = self.resolve_mesh(data_bid);
                    mesh_index = mi;
                }
                ObjectKind::Mesh
            }
            OB_CAMERA => {
                if let Some(data_bid) = view.deref_block("data") {
                    if let Some(cam) = extract_camera(self.blend, data_bid, &name, matrix_world) {
                        let ci = self.cameras.len();
                        self.cameras.push(cam);
                        camera_index = Some(ci);
                        if self.active_camera_ob_bid == Some(ob_bid) {
                            self.active_camera = Some(ci);
                        }
                    }
                }
                ObjectKind::Camera
            }
            OB_LAMP => {
                if let Some(data_bid) = view.deref_block("data") {
                    if let Some(light) = extract_light(self.blend, data_bid, &name, matrix_world) {
                        let li = self.lights.len();
                        self.lights.push(light);
                        light_index = Some(li);
                    }
                }
                ObjectKind::Light
            }
            OB_EMPTY => {
                if let Some(ic_view) = view
                    .deref_struct("instance_collection")
                    .or_else(|| view.deref_struct("dup_group"))
                {
                    instance_collection = ic_view.id_name();
                }
                ObjectKind::Empty
            }
            _ => {
                self.unsupported_object_types.push(UnsupportedObjectType {
                    object_name: name.clone(),
                    object_type: blender_type_name.clone(),
                });
                ObjectKind::Unsupported
            }
        };

        let idx = self.objects.len();
        self.objects.push(SceneObject {
            name,
            kind,
            blender_type_name,
            visible,
            matrix_world,
            mesh_index,
            camera_index,
            light_index,
            material_overrides,
            instance_collection,
        });
        self.object_map.insert(ob_bid, idx);
        Some(idx)
    }

    fn resolve_mesh(&mut self, mesh_bid: BlockId) -> Option<usize> {
        if let Some(&idx) = self.mesh_map.get(&mesh_bid) {
            return Some(idx);
        }
        let blend = self.blend;
        let mat_ctx = &mut self.mat_ctx;
        let mesh = extract_mesh(blend, mesh_bid, &mut |mat_bid| {
            mat_ctx.resolve_material(blend, mat_bid)
        })?;
        let idx = self.meshes.len();
        self.meshes.push(mesh);
        self.mesh_map.insert(mesh_bid, idx);
        Some(idx)
    }

    fn extract_object_material_overrides(&mut self, ob_view: &StructView<'_>) -> Vec<Option<usize>> {
        let totcol = ob_view.get_int_any("totcol").unwrap_or(0).max(0) as usize;
        if totcol == 0 {
            return Vec::new();
        }
        let Some(matbits_bid) = ob_view.deref_block("matbits") else {
            return Vec::new();
        };
        let matbits = self.blend.block_data(matbits_bid);
        if !matbits.iter().take(totcol).any(|&b| b != 0) {
            return Vec::new();
        }
        let blend = self.blend;
        let mat_ctx = &mut self.mat_ctx;
        let mut slots = extract_material_slots(blend, ob_view, &mut |mat_bid| {
            mat_ctx.resolve_material(blend, mat_bid)
        });
        for (i, slot) in slots.iter_mut().enumerate() {
            if matbits.get(i).copied().unwrap_or(0) == 0 {
                *slot = None;
            }
        }
        slots
    }
}

fn read_object_matrix(view: &StructView<'_>) -> [f32; 16] {
    // Blender 4.2+ renamed `obmat[4][4]` to `object_to_world`
    if let Some(m) = view
        .get_f32_array::<16>("object_to_world")
        .or_else(|| view.get_f32_array::<16>("obmat"))
    {
        let mut out = [0.0f32; 16];
        let mut all_zero = true;
        for (i, &v) in m.iter().enumerate() {
            let s = if v.is_finite() { v } else { IDENTITY_MAT4[i] };
            if s != 0.0 {
                all_zero = false;
            }
            out[i] = s;
        }
        if !all_zero {
            return out;
        }
    }

    // Fallback: build translation + scale matrix from `loc` and `scale`/`size`
    let loc = view.get_f32_array::<3>("loc").unwrap_or([0.0, 0.0, 0.0]);
    let scale = view
        .get_f32_array::<3>("scale")
        .or_else(|| view.get_f32_array::<3>("size"))
        .unwrap_or([1.0, 1.0, 1.0]);
    let mut m = IDENTITY_MAT4;
    m[0] = if scale[0].is_finite() { scale[0] } else { 1.0 };
    m[5] = if scale[1].is_finite() { scale[1] } else { 1.0 };
    m[10] = if scale[2].is_finite() { scale[2] } else { 1.0 };
    m[12] = if loc[0].is_finite() { loc[0] } else { 0.0 };
    m[13] = if loc[1].is_finite() { loc[1] } else { 0.0 };
    m[14] = if loc[2].is_finite() { loc[2] } else { 0.0 };
    m
}

fn extract_camera(
    blend: &BlendFile<'_>,
    cam_bid: BlockId,
    object_name: &str,
    matrix_world: [f32; 16],
) -> Option<CameraData> {
    let view = blend.block_view(cam_bid)?;
    let name = view.id_name().unwrap_or_else(|| object_name.to_string());
    let cam_type = view.get_int_any("type").unwrap_or(0);
    let projection = if cam_type == 1 {
        CameraProjection::Orthographic
    } else {
        CameraProjection::Perspective
    };
    let lens_mm = view.get_f32("lens").unwrap_or(50.0).clamp(1.0, 5000.0);
    let sensor_width_mm = view
        .get_f32("sensor_x")
        .or_else(|| view.get_f32("sensor_width"))
        .unwrap_or(36.0)
        .clamp(1.0, 200.0);
    let ortho_scale = view.get_f32("ortho_scale").unwrap_or(6.0).max(0.01);
    let clip_start = view
        .get_f32("clip_start")
        .or_else(|| view.get_f32("clipsta"))
        .unwrap_or(0.1)
        .max(0.001);
    let clip_end = view
        .get_f32("clip_end")
        .or_else(|| view.get_f32("clipend"))
        .unwrap_or(1000.0)
        .max(clip_start + 1.0);

    Some(CameraData {
        name,
        object_name: object_name.to_string(),
        projection,
        lens_mm,
        sensor_width_mm,
        ortho_scale,
        clip_start,
        clip_end,
        matrix_world,
    })
}

fn extract_light(
    blend: &BlendFile<'_>,
    light_bid: BlockId,
    object_name: &str,
    matrix_world: [f32; 16],
) -> Option<LightData> {
    let view = blend.block_view(light_bid)?;
    let name = view.id_name().unwrap_or_else(|| object_name.to_string());
    let ltype = view.get_int_any("type").unwrap_or(0);
    let kind = match ltype {
        1 => LightKind::Sun,
        2 => LightKind::Spot,
        4 => LightKind::Area,
        _ => LightKind::Point,
    };
    let r = view.get_f32("r").unwrap_or(1.0).clamp(0.0, 100.0);
    let g = view.get_f32("g").unwrap_or(1.0).clamp(0.0, 100.0);
    let b = view.get_f32("b").unwrap_or(1.0).clamp(0.0, 100.0);
    let energy = view
        .get_f32("energy")
        .or_else(|| view.get_f32("energy_new"))
        .unwrap_or(10.0)
        .max(0.0);
    let spot_size_rad = view.get_f32("spotsize").unwrap_or(0.785).clamp(0.05, 3.14);

    Some(LightData {
        name,
        object_name: object_name.to_string(),
        kind,
        color: [r, g, b],
        energy,
        spot_size_rad,
        matrix_world,
    })
}

fn object_type_name(ob_type: i32) -> &'static str {
    match ob_type {
        OB_EMPTY => "EMPTY",
        OB_MESH => "MESH",
        OB_CURVES_LEGACY => "CURVE",
        OB_SURF => "SURFACE",
        OB_FONT => "FONT",
        OB_MBALL => "META",
        OB_LAMP => "LIGHT",
        OB_CAMERA => "CAMERA",
        OB_SPEAKER => "SPEAKER",
        OB_LIGHTPROBE => "LIGHT_PROBE",
        OB_LATTICE => "LATTICE",
        OB_ARMATURE => "ARMATURE",
        OB_GPENCIL_LEGACY => "GPENCIL",
        OB_CURVES => "CURVES",
        OB_POINTCLOUD => "POINTCLOUD",
        OB_VOLUME => "VOLUME",
        OB_GREASE_PENCIL => "GREASEPENCIL",
        _ => "UNKNOWN",
    }
}

fn modifier_type_name(t: i32) -> &'static str {
    match t {
        1 => "SUBSURF",
        2 => "LATTICE",
        3 => "CURVE",
        4 => "BUILD",
        5 => "MIRROR",
        6 => "DECIMATE",
        7 => "WAVE",
        8 => "ARMATURE",
        9 => "HOOK",
        10 => "SOFT_BODY",
        11 => "BOOLEAN",
        12 => "ARRAY",
        13 => "EDGE_SPLIT",
        14 => "DISPLACE",
        15 => "UV_PROJECT",
        16 => "SMOOTH",
        17 => "CAST",
        18 => "MESH_DEFORM",
        19 => "PARTICLE_SYSTEM",
        20 => "PARTICLE_INSTANCE",
        21 => "EXPLODE",
        22 => "CLOTH",
        23 => "COLLISION",
        24 => "BEVEL",
        25 => "SHRINKWRAP",
        27 => "MASK",
        28 => "SIMPLE_DEFORM",
        29 => "MULTIRES",
        30 => "SURFACE",
        33 => "SOLIDIFY",
        34 => "SCREW",
        35 => "WARP",
        36 => "VERTEX_WEIGHT_EDIT",
        37 => "VERTEX_WEIGHT_MIX",
        38 => "VERTEX_WEIGHT_PROXIMITY",
        39 => "OCEAN",
        40 => "DYNAMIC_PAINT",
        41 => "REMESH",
        42 => "SKIN",
        43 => "LAPLACIANSMOOTH",
        44 => "TRIANGULATE",
        45 => "UV_WARP",
        46 => "MESH_CACHE",
        47 => "LAPLACIANDEFORM",
        48 => "WIREFRAME",
        49 => "DATA_TRANSFER",
        50 => "NORMAL_EDIT",
        51 => "CORRECTIVE_SMOOTH",
        52 => "MESH_SEQUENCE_CACHE",
        53 => "SURFACE_DEFORM",
        54 => "WEIGHTED_NORMAL",
        55 => "WELD",
        56 => "FLUID",
        57 => "NODES",
        58 => "MESH_TO_VOLUME",
        59 => "VOLUME_DISPLACE",
        60 => "VOLUME_TO_MESH",
        _ => "MODIFIER_OTHER",
    }
}
