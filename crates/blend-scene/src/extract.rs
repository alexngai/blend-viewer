use std::collections::{BTreeMap, HashMap, HashSet};

use blend_dna::{BlendFile, BlockId, StructView};

use crate::anim::{
    attach_pose_constraints, extract_armature, extract_constraints, extract_object_action, ActionCache,
    extract_object_drivers, extract_object_nla_strips, extract_object_transform,
    extract_parent_inverse, extract_pose, extract_timeline, compose_local_matrix, read_mat4_or_identity,
};
use crate::modifier::mul_mat4;
use crate::curve::{extract_curve, extract_font};
use crate::extra_geo::{
    extract_gpencil, extract_gpencil_v3, extract_hair_curves, extract_lattice, extract_metaball,
    extract_pointcloud, extract_surface, extract_volume,
};
use crate::ir::{
    ArmatureData, CameraData, CameraProjection, CollectionNode, CurveData, Fidelity,
    FontData, GreasePencilData, HairCurvesData, InstancedCollectionData, LatticeData, LightData,
    LightKind, MeshData, MetaBallData, ModifierSpec, ObjectKind, PointCloudData, PropertyValue,
    SceneDiagnostics,
    SceneIR, SceneObject, SceneStats, SurfaceData, ThumbnailData, UnsupportedAnimation,
    UnsupportedModifier, UnsupportedObjectType, VolumeData,
};
use crate::material::MaterialContext;
use crate::mesh::{extract_material_slots, extract_mesh};
use crate::modifier::extract_object_modifiers;

// Blender `Object.type` constants (`DNA_object_types.h`)
// `Object.partype` (`DNA_object_types.h`)
const PARTYPE_MASK: i64 = 15;
const PARBONE: i64 = 7;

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
    let timeline = scene_view.as_ref().and_then(extract_timeline);

    let mut ctx = ExtractContext {
        blend,
        objects: Vec::new(),
        object_map: HashMap::new(),
        object_parent_bids: Vec::new(),
        instanced_collections: Vec::new(),
        instanced_col_map: HashMap::new(),
        meshes: Vec::new(),
        mesh_map: HashMap::new(),
        curves: Vec::new(),
        curve_map: HashMap::new(),
        fonts: Vec::new(),
        font_map: HashMap::new(),
        metaballs: Vec::new(),
        metaball_map: HashMap::new(),
        surfaces: Vec::new(),
        surface_map: HashMap::new(),
        pointclouds: Vec::new(),
        pointcloud_map: HashMap::new(),
        hair_curves: Vec::new(),
        hair_curves_map: HashMap::new(),
        gpencils: Vec::new(),
        gpencil_map: HashMap::new(),
        lattices: Vec::new(),
        lattice_map: HashMap::new(),
        volumes: Vec::new(),
        volume_map: HashMap::new(),
        armatures: Vec::new(),
        armature_map: HashMap::new(),
        actions: ActionCache::default(),
        nesting: 0,
        mesh_elements: 0,
        truncated: false,
        prop_budget: PROP_BUDGET_BYTES,
        skipped_props: 0,
        cameras: Vec::new(),
        lights: Vec::new(),
        active_camera_ob_bid,
        active_camera: None,
        mat_ctx: MaterialContext::new(),
        unsupported_modifiers: Vec::new(),
        unsupported_object_types: Vec::new(),
        unsupported_animation: Vec::new(),
    };

    // 2. Build collection hierarchy from Scene.master_collection
    let root_collection = if let Some(mc_bid) = scene_view
        .as_ref()
        .and_then(|s| s.deref_block("master_collection"))
    {
        let mut visited_cols = HashSet::new();
        ctx.extract_collection(mc_bid, true, &mut visited_cols)
    } else {
        let mut object_indices = Vec::new();
        for ob_bid in blend.blocks_by_code(b"OB\0\0") {
            if let Some(idx) = ctx.extract_scene_object(ob_bid, true) {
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

    // 2b. Resolve top-level object parent indices and object/pose constraints
    for (idx, pbid) in ctx.object_parent_bids.iter().enumerate() {
        if let Some(pb) = pbid {
            if let Some(&parent_idx) = ctx.object_map.get(pb) {
                if parent_idx != idx {
                    ctx.objects[idx].parent_index = Some(parent_idx);
                }
            }
        }
    }
    let ob_entries: Vec<(BlockId, usize)> = ctx.object_map.iter().map(|(&k, &v)| (k, v)).collect();
    for (ob_bid, idx) in ob_entries {
        if let Some(ob_view) = blend.block_view(ob_bid) {
            ctx.objects[idx].constraints = extract_constraints(blend, &ob_view, &ctx.object_map);
            ctx.objects[idx].drivers = extract_object_drivers(blend, &ob_view, &ctx.object_map);
            if !ctx.objects[idx].pose.is_empty() {
                attach_pose_constraints(blend, &ob_view, &mut ctx.objects[idx].pose, &ctx.object_map);
            }
        }
    }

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

    // 4. Compute initial stats & diagnostics (blend-eval will refine unsupported_modifiers & fidelity
    //    after running supported modifiers with graceful stack stop)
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

    let (view_transform, exposure) = scene_view
        .as_ref()
        .and_then(|s| s.sub_struct("view_settings"))
        .map(|vs| {
            let vt = vs
                .get_str("view_transform")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "AgX".to_string());
            let ex = vs.get_f32("exposure").unwrap_or(0.0);
            (vt, if ex.is_finite() { ex.clamp(-8.0, 8.0) } else { 0.0 })
        })
        .unwrap_or_else(|| ("AgX".to_string(), 0.0));

    let world = scene_view
        .as_ref()
        .and_then(|s| s.deref_block("world"))
        .and_then(|wbid| ctx.mat_ctx.extract_world(blend, wbid, view_transform, exposure));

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
            packed_images: ctx.mat_ctx.packed_images.iter().filter(|i| i.byte_len > 0).count(),
            parse_ms,
        },
        unsupported_modifiers: ctx.unsupported_modifiers,
        unsupported_object_types: ctx.unsupported_object_types,
        unsupported_shader_nodes: ctx.mat_ctx.unsupported_shader_nodes,
        missing_external_files: ctx.mat_ctx.missing_external_files,
        unsupported_animation: ctx.unsupported_animation,
        truncated_by_budget: ctx.truncated,
        skipped_custom_properties: ctx.skipped_props,
    };

    SceneIR {
        scene_name,
        active_camera: ctx.active_camera,
        world,
        root_collection,
        objects: ctx.objects,
        instanced_collections: ctx.instanced_collections,
        meshes: ctx.meshes,
        curves: ctx.curves,
        fonts: ctx.fonts,
        metaballs: ctx.metaballs,
        surfaces: ctx.surfaces,
        pointclouds: ctx.pointclouds,
        hair_curves: ctx.hair_curves,
        gpencils: ctx.gpencils,
        lattices: ctx.lattices,
        volumes: ctx.volumes,
        materials: ctx.mat_ctx.materials,
        packed_images: ctx.mat_ctx.packed_images,
        cameras: ctx.cameras,
        lights: ctx.lights,
        armatures: ctx.armatures,
        actions: ctx.actions.actions,
        timeline,
        thumbnail,
        diagnostics,
    }
}

struct ExtractContext<'a> {
    blend: &'a BlendFile<'a>,
    objects: Vec<SceneObject>,
    object_map: HashMap<BlockId, usize>,
    object_parent_bids: Vec<Option<BlockId>>,
    instanced_collections: Vec<InstancedCollectionData>,
    instanced_col_map: HashMap<BlockId, usize>,
    meshes: Vec<MeshData>,
    mesh_map: HashMap<BlockId, usize>,
    curves: Vec<CurveData>,
    curve_map: HashMap<BlockId, usize>,
    fonts: Vec<FontData>,
    font_map: HashMap<BlockId, usize>,
    metaballs: Vec<MetaBallData>,
    metaball_map: HashMap<BlockId, usize>,
    surfaces: Vec<SurfaceData>,
    surface_map: HashMap<BlockId, usize>,
    pointclouds: Vec<PointCloudData>,
    pointcloud_map: HashMap<BlockId, usize>,
    hair_curves: Vec<HairCurvesData>,
    hair_curves_map: HashMap<BlockId, usize>,
    gpencils: Vec<GreasePencilData>,
    gpencil_map: HashMap<BlockId, usize>,
    lattices: Vec<LatticeData>,
    lattice_map: HashMap<BlockId, usize>,
    volumes: Vec<VolumeData>,
    volume_map: HashMap<BlockId, usize>,
    armatures: Vec<ArmatureData>,
    armature_map: HashMap<BlockId, usize>,
    actions: ActionCache,
    /// Current collection / collection-instance recursion depth (see `nested`).
    nesting: usize,
    /// Positions + corners extracted across all meshes (see `resolve_mesh`).
    mesh_elements: usize,
    /// Something was dropped to stay within a budget; reported as `truncated_by_budget`.
    truncated: bool,
    /// Bytes of custom properties left to read (see `PROP_BUDGET_BYTES`).
    prop_budget: usize,
    /// Custom properties left out by a limit; reported as `skipped_custom_properties`.
    skipped_props: usize,
    cameras: Vec<CameraData>,
    lights: Vec<LightData>,
    active_camera_ob_bid: Option<BlockId>,
    active_camera: Option<usize>,
    mat_ctx: MaterialContext,
    unsupported_modifiers: Vec<UnsupportedModifier>,
    unsupported_object_types: Vec<UnsupportedObjectType>,
    unsupported_animation: Vec<UnsupportedAnimation>,
}

// `eIDPropertyType` (`DNA_ID.h`)
const IDP_STRING: i64 = 0;
const IDP_INT: i64 = 1;
const IDP_FLOAT: i64 = 2;
const IDP_ARRAY: i64 = 5;
const IDP_GROUP: i64 = 6;
const IDP_DOUBLE: i64 = 8;
const IDP_BOOLEAN: i64 = 10;

/// Custom-property limits for untrusted files. A property over a limit is skipped and counted.
const MAX_PROPS_PER_OBJECT: usize = 256;
const MAX_PROP_STRING_BYTES: usize = 4096;
const MAX_PROP_ARRAY_LEN: usize = 1024;
/// Key and value bytes read across the whole file, plus `PROP_ENTRY_COST` per property.
const PROP_BUDGET_BYTES: usize = 4 << 20;
const PROP_ENTRY_COST: usize = 32;
/// `MAX_IDPROP_NAME`: keys are cut here, whatever size the file declares for `name`.
const MAX_PROP_KEY_BYTES: usize = 64;

enum PropSkip {
    TooLarge,
    Unsupported,
}

/// Reads one `IDProperty` value: string, int, float, double, boolean or a numeric array.
fn read_id_property(prop: &StructView) -> Result<PropertyValue, PropSkip> {
    let blend = prop.blend();
    let h = blend.header();
    let pointee = || {
        prop.deref_block("data.pointer")
            .map(|bid| blend.block_data(bid))
            .unwrap_or(&[])
    };
    let val = || prop.get_i32("data.val").ok_or(PropSkip::Unsupported);
    let value = match prop.get_int_any("type").ok_or(PropSkip::Unsupported)? {
        IDP_INT => PropertyValue::Number(val()? as f64),
        IDP_BOOLEAN => PropertyValue::Bool(val()? != 0),
        IDP_FLOAT => PropertyValue::Number(f32::from_bits(val()? as u32) as f64),
        IDP_DOUBLE => {
            // Stored across `data.val` and `data.val2`.
            let data = prop.sub_struct("data").ok_or(PropSkip::Unsupported)?;
            let off = data.struct_def().field("val").ok_or(PropSkip::Unsupported)?.offset;
            let b = data.raw_bytes().get(off..).and_then(|b| b.get(..8));
            PropertyValue::Number(h.read_f64(b.ok_or(PropSkip::Unsupported)?))
        }
        // Subtype 1 is a byte string (`IDP_STRING_SUB_BYTE`), not text.
        IDP_STRING if prop.get_int_any("subtype") == Some(1) => {
            return Err(PropSkip::Unsupported);
        }
        IDP_STRING => {
            let bytes = pointee();
            let bytes = &bytes[..bytes.len().min(prop.get_count("len").unwrap_or(0))];
            let end = bytes
                .iter()
                .take(MAX_PROP_STRING_BYTES + 1)
                .position(|&b| b == 0)
                .unwrap_or(bytes.len());
            if end > MAX_PROP_STRING_BYTES {
                return Err(PropSkip::TooLarge);
            }
            PropertyValue::String(String::from_utf8_lossy(&bytes[..end]).into_owned())
        }
        IDP_ARRAY => {
            let len = prop.get_count("len").unwrap_or(0);
            if len > MAX_PROP_ARRAY_LEN {
                return Err(PropSkip::TooLarge);
            }
            let subtype = prop.get_int_any("subtype").unwrap_or(-1);
            let size = match subtype {
                IDP_INT | IDP_FLOAT => 4,
                IDP_DOUBLE => 8,
                IDP_BOOLEAN => 1, // int8_t
                _ => return Err(PropSkip::Unsupported),
            };
            let values = pointee().chunks_exact(size).take(len).map(|b| match subtype {
                IDP_INT => h.read_i32(b) as f64,
                IDP_FLOAT => h.read_f32(b) as f64,
                IDP_DOUBLE => h.read_f64(b),
                _ => (b[0] != 0) as u8 as f64,
            });
            PropertyValue::Array(values.collect())
        }
        _ => return Err(PropSkip::Unsupported),
    };
    // JSON has no NaN or Infinity: serde would write `null` where callers expect a number.
    let finite = match &value {
        PropertyValue::Number(n) => n.is_finite(),
        PropertyValue::Array(a) => a.iter().all(|n| n.is_finite()),
        _ => true,
    };
    if finite { Ok(value) } else { Err(PropSkip::Unsupported) }
}

/// Max nesting of collections and collection instances. The renderer stops instancing at 8
/// levels; this only keeps hostile chains (thousands deep) from overflowing the WASM stack.
const MAX_NESTING: usize = 32;

impl<'a> ExtractContext<'a> {
    /// Runs `f` one nesting level deeper, or returns `None` (and flags truncation) past
    /// `MAX_NESTING`. Every recursive collection walk goes through here.
    fn nested<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> Option<R> {
        if self.nesting >= MAX_NESTING {
            self.truncated = true;
            return None;
        }
        self.nesting += 1;
        let r = f(self);
        self.nesting -= 1;
        Some(r)
    }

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
                if let Some(idx) = self.extract_scene_object(ob_bid, effective_visible) {
                    object_indices.push(idx);
                }
            }
        }

        let mut children = Vec::new();
        for (_, cc_view) in col_view.iter_listbase("children") {
            if let Some(child_bid) = cc_view.deref_block("collection") {
                if let Some(c) =
                    self.nested(|s| s.extract_collection(child_bid, effective_visible, visited))
                {
                    children.push(c);
                }
            }
        }

        CollectionNode {
            name,
            visible: self_visible,
            object_indices,
            children,
        }
    }

    fn extract_scene_object(
        &mut self,
        ob_bid: BlockId,
        collection_visible: bool,
    ) -> Option<usize> {
        if let Some(&existing) = self.object_map.get(&ob_bid) {
            if collection_visible {
                self.objects[existing].visible = true;
            }
            return Some(existing);
        }

        let view = self.blend.block_view(ob_bid);
        let parent_bid = view.and_then(|v| v.deref_block("parent"));
        let mut obj = self.build_object(ob_bid, collection_visible, true)?;
        if let Some(view) = view {
            obj.properties = self.custom_properties(&view);
        }
        let idx = self.objects.len();
        self.objects.push(obj);
        self.object_parent_bids.push(parent_bid);
        self.object_map.insert(ob_bid, idx);
        Some(idx)
    }

    /// Reads an object's custom properties (`obj["key"]`) within the limits below.
    fn custom_properties(&mut self, ob: &StructView<'a>) -> BTreeMap<String, PropertyValue> {
        let mut out = BTreeMap::new();
        let Some(root) = ob.deref_struct_as("id.properties", "IDProperty") else {
            return out;
        };
        if root.get_int_any("type") != Some(IDP_GROUP) {
            return out;
        }
        for (i, (_, prop)) in root.iter_listbase_as("data.group", "IDProperty").enumerate() {
            if i == MAX_PROPS_PER_OBJECT {
                self.skipped_props += 1; // the rest of the list, counted once
                break;
            }
            let raw = prop.get_bytes("name").unwrap_or(&[]);
            let raw = &raw[..raw.len().min(MAX_PROP_KEY_BYTES)];
            let key = &raw[..raw.iter().position(|&b| b == 0).unwrap_or(raw.len())];
            let key = String::from_utf8_lossy(key).into_owned();
            // A hostile file can point every object at one group: once the budget is spent,
            // stop walking lists (the rest of each counts as one skip), or the work is unbounded.
            if self.prop_budget < key.len() + PROP_ENTRY_COST {
                self.skipped_props += 1;
                break;
            }
            let value = read_id_property(&prop);
            let cost = match &value {
                Ok(PropertyValue::String(s)) => s.len(),
                Ok(PropertyValue::Array(a)) => a.len() * 8,
                Err(PropSkip::TooLarge) => MAX_PROP_STRING_BYTES,
                _ => 8,
            };
            let spent = key.len() + PROP_ENTRY_COST + cost;
            self.prop_budget = self.prop_budget.saturating_sub(spent);
            match value {
                Ok(v) if !key.is_empty() => {
                    out.insert(key, v);
                }
                Err(PropSkip::TooLarge) => self.skipped_props += 1,
                _ => {}
            }
        }
        out
    }

    fn build_object(
        &mut self,
        ob_bid: BlockId,
        collection_visible: bool,
        register_scene_cam_lights: bool,
    ) -> Option<SceneObject> {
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
        let transform = extract_object_transform(&view);
        let parent_inverse = extract_parent_inverse(&view);
        let parent_type = view.get_int_any("partype").unwrap_or(0) as i16;
        let parent_bone = view
            .get_str("parsubstr")
            .filter(|s| !s.is_empty());

        let action_index = if register_scene_cam_lights {
            extract_object_action(self.blend, &view, &mut self.actions)
        } else {
            None
        };

        let modifiers = {
            let blend = self.blend;
            let mat_ctx = &mut self.mat_ctx;
            extract_object_modifiers(blend, &view, &matrix_world, &mut |mat_bid| {
                mat_ctx.resolve_material(blend, mat_bid)
            })
        };

        // Pre-populate unsupported_modifiers for any modifier at or after first unsupported
        let mut hit_unsupported = false;
        for m in &modifiers {
            if matches!(m.spec, ModifierSpec::Unsupported { .. }) {
                hit_unsupported = true;
            }
            if hit_unsupported {
                self.unsupported_modifiers.push(UnsupportedModifier {
                    object_name: name.clone(),
                    modifier_name: m.name.clone(),
                    modifier_type: m.modifier_type.clone(),
                    stack_index: m.stack_index,
                });
            }
        }

        let material_overrides = self.extract_object_material_overrides(&view);

        let mut mesh_index = None;
        let mut curve_index = None;
        let mut font_index = None;
        let mut metaball_index = None;
        let mut surface_index = None;
        let mut pointcloud_index = None;
        let mut hair_curves_index = None;
        let mut gpencil_index = None;
        let mut lattice_index = None;
        let mut volume_index = None;
        let mut camera_index = None;
        let mut light_index = None;
        let mut armature_index = None;
        let mut pose = Vec::new();
        let mut instance_collection = None;
        let mut instance_collection_index = None;

        let kind = match ob_type {
            OB_MESH => {
                if let Some(data_bid) = view.deref_block("data") {
                    mesh_index = self.resolve_mesh(data_bid);
                    // Legacy Blender (<3.0) stored vertex group names on Object.defbase
                    if let Some(mi) = mesh_index {
                        if self.meshes[mi].vertex_group_names.is_empty() {
                            let mut names = Vec::new();
                            for (_, dg) in view.iter_listbase("defbase") {
                                names.push(dg.get_str("name").unwrap_or_default());
                            }
                            if !names.is_empty() {
                                self.meshes[mi].vertex_group_names = names;
                            }
                        }
                    }
                }
                ObjectKind::Mesh
            }
            OB_CURVES_LEGACY => {
                if let Some(data_bid) = view.deref_block("data") {
                    curve_index = self.resolve_curve(data_bid);
                }
                ObjectKind::Curve
            }
            OB_FONT => {
                if let Some(data_bid) = view.deref_block("data") {
                    font_index = self.resolve_font(data_bid);
                }
                ObjectKind::Font
            }
            OB_MBALL => {
                if let Some(data_bid) = view.deref_block("data") {
                    metaball_index = self.resolve_metaball(data_bid);
                }
                ObjectKind::MetaBall
            }
            OB_SURF => {
                if let Some(data_bid) = view.deref_block("data") {
                    surface_index = self.resolve_surface(data_bid);
                }
                ObjectKind::Surface
            }
            OB_POINTCLOUD => {
                if let Some(data_bid) = view.deref_block("data") {
                    pointcloud_index = self.resolve_pointcloud(data_bid);
                }
                ObjectKind::PointCloud
            }
            OB_CURVES => {
                if let Some(data_bid) = view.deref_block("data") {
                    hair_curves_index = self.resolve_hair_curves(data_bid);
                }
                ObjectKind::HairCurves
            }
            OB_GPENCIL_LEGACY => {
                if let Some(data_bid) = view.deref_block("data") {
                    gpencil_index = self.resolve_gpencil(data_bid);
                }
                ObjectKind::GreasePencil
            }
            OB_GREASE_PENCIL => {
                if let Some(data_bid) = view.deref_block("data") {
                    gpencil_index = self.resolve_gpencil_v3(data_bid);
                }
                ObjectKind::GreasePencil
            }
            OB_LATTICE => {
                if let Some(data_bid) = view.deref_block("data") {
                    lattice_index = self.resolve_lattice(data_bid);
                }
                ObjectKind::Lattice
            }
            OB_VOLUME => {
                if let Some(data_bid) = view.deref_block("data") {
                    volume_index = self.resolve_volume(data_bid);
                }
                ObjectKind::Volume
            }
            OB_ARMATURE => {
                if let Some(data_bid) = view.deref_block("data") {
                    armature_index = self.resolve_armature(data_bid);
                    let arm_ref = armature_index.and_then(|ai| self.armatures.get(ai));
                    pose = extract_pose(&view, arm_ref);
                }
                ObjectKind::Armature
            }
            OB_CAMERA => {
                if register_scene_cam_lights {
                    if let Some(data_bid) = view.deref_block("data") {
                        if let Some(cam) = extract_camera(self.blend, data_bid, &name, matrix_world)
                        {
                            let ci = self.cameras.len();
                            self.cameras.push(cam);
                            camera_index = Some(ci);
                            if self.active_camera_ob_bid == Some(ob_bid) {
                                self.active_camera = Some(ci);
                            }
                        }
                    }
                }
                ObjectKind::Camera
            }
            OB_LAMP => {
                if register_scene_cam_lights {
                    if let Some(data_bid) = view.deref_block("data") {
                        if let Some(light) =
                            extract_light(self.blend, data_bid, &name, matrix_world)
                        {
                            let li = self.lights.len();
                            self.lights.push(light);
                            light_index = Some(li);
                        }
                    }
                }
                ObjectKind::Light
            }
            OB_EMPTY => {
                if let Some(ic_bid) = view
                    .deref_block("instance_collection")
                    .or_else(|| view.deref_block("dup_group"))
                {
                    if let Some(ic_view) = self.blend.block_view(ic_bid) {
                        instance_collection = ic_view.id_name();
                    }
                    instance_collection_index =
                        self.nested(|s| s.resolve_instanced_collection(ic_bid)).flatten();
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

        let data_action_index = if register_scene_cam_lights {
            let data_view = view.deref_block("data").and_then(|bid| self.blend.block_view(bid));
            let anim_view = match ob_type {
                OB_MESH => data_view.and_then(|mv| mv.deref_struct("key")),
                OB_CAMERA | OB_LAMP => data_view,
                _ => None,
            };
            anim_view
                .and_then(|av| extract_object_action(self.blend, &av, &mut self.actions))
        } else {
            None
        };

        let nla_strips = if register_scene_cam_lights {
            extract_object_nla_strips(self.blend, &view, &mut self.actions)
        } else {
            Vec::new()
        };

        let armature_preserve_volume = modifiers
            .iter()
            .any(|m| matches!(m.spec, ModifierSpec::Armature { preserve_volume: true, .. }));

        Some(SceneObject {
            name,
            kind,
            blender_type_name,
            visible,
            matrix_world,
            mesh_index,
            curve_index,
            font_index,
            metaball_index,
            surface_index,
            pointcloud_index,
            hair_curves_index,
            gpencil_index,
            lattice_index,
            volume_index,
            camera_index,
            light_index,
            material_overrides,
            modifiers,
            instance_collection,
            instance_collection_index,
            parent_index: None,
            parent_type,
            parent_bone,
            parent_inverse,
            transform,
            action_index,
            data_action_index,
            armature_index,
            pose,
            constraints: Vec::new(),
            nla_strips,
            drivers: Vec::new(),
            armature_preserve_volume,
            properties: BTreeMap::new(),
        })
    }

    fn resolve_armature(&mut self, arm_bid: BlockId) -> Option<usize> {
        if let Some(&idx) = self.armature_map.get(&arm_bid) {
            return Some(idx);
        }
        let arm = extract_armature(self.blend, arm_bid)?;
        let idx = self.armatures.len();
        self.armatures.push(arm);
        self.armature_map.insert(arm_bid, idx);
        Some(idx)
    }

    fn resolve_metaball(&mut self, bid: BlockId) -> Option<usize> {
        if let Some(&idx) = self.metaball_map.get(&bid) {
            return Some(idx);
        }
        let blend = self.blend;
        let mat_ctx = &mut self.mat_ctx;
        let mb = extract_metaball(blend, bid, &mut |mbid| mat_ctx.resolve_material(blend, mbid))?;
        let idx = self.metaballs.len();
        self.metaballs.push(mb);
        self.metaball_map.insert(bid, idx);
        Some(idx)
    }

    fn resolve_surface(&mut self, bid: BlockId) -> Option<usize> {
        if let Some(&idx) = self.surface_map.get(&bid) {
            return Some(idx);
        }
        let blend = self.blend;
        let mat_ctx = &mut self.mat_ctx;
        let sf = extract_surface(blend, bid, &mut |mbid| mat_ctx.resolve_material(blend, mbid))?;
        let idx = self.surfaces.len();
        self.surfaces.push(sf);
        self.surface_map.insert(bid, idx);
        Some(idx)
    }

    fn resolve_pointcloud(&mut self, bid: BlockId) -> Option<usize> {
        if let Some(&idx) = self.pointcloud_map.get(&bid) {
            return Some(idx);
        }
        let blend = self.blend;
        let mat_ctx = &mut self.mat_ctx;
        let pc = extract_pointcloud(blend, bid, &mut |mbid| mat_ctx.resolve_material(blend, mbid))?;
        let idx = self.pointclouds.len();
        self.pointclouds.push(pc);
        self.pointcloud_map.insert(bid, idx);
        Some(idx)
    }

    fn resolve_hair_curves(&mut self, bid: BlockId) -> Option<usize> {
        if let Some(&idx) = self.hair_curves_map.get(&bid) {
            return Some(idx);
        }
        let blend = self.blend;
        let mat_ctx = &mut self.mat_ctx;
        let hc = extract_hair_curves(blend, bid, &mut |mbid| mat_ctx.resolve_material(blend, mbid))?;
        let idx = self.hair_curves.len();
        self.hair_curves.push(hc);
        self.hair_curves_map.insert(bid, idx);
        Some(idx)
    }

    fn resolve_gpencil(&mut self, bid: BlockId) -> Option<usize> {
        if let Some(&idx) = self.gpencil_map.get(&bid) {
            return Some(idx);
        }
        let blend = self.blend;
        let mat_ctx = &mut self.mat_ctx;
        let gp = extract_gpencil(blend, bid, &mut |mbid| mat_ctx.resolve_material(blend, mbid))?;
        let idx = self.gpencils.len();
        self.gpencils.push(gp);
        self.gpencil_map.insert(bid, idx);
        Some(idx)
    }

    fn resolve_gpencil_v3(&mut self, bid: BlockId) -> Option<usize> {
        if let Some(&idx) = self.gpencil_map.get(&bid) {
            return Some(idx);
        }
        let blend = self.blend;
        let mat_ctx = &mut self.mat_ctx;
        let gp = extract_gpencil_v3(blend, bid, &mut |mbid| mat_ctx.resolve_material(blend, mbid))?;
        let idx = self.gpencils.len();
        self.gpencils.push(gp);
        self.gpencil_map.insert(bid, idx);
        Some(idx)
    }

    fn resolve_lattice(&mut self, bid: BlockId) -> Option<usize> {
        if let Some(&idx) = self.lattice_map.get(&bid) {
            return Some(idx);
        }
        let lat = extract_lattice(self.blend, bid)?;
        let idx = self.lattices.len();
        self.lattices.push(lat);
        self.lattice_map.insert(bid, idx);
        Some(idx)
    }

    fn resolve_volume(&mut self, bid: BlockId) -> Option<usize> {
        if let Some(&idx) = self.volume_map.get(&bid) {
            return Some(idx);
        }
        let blend = self.blend;
        let mat_ctx = &mut self.mat_ctx;
        let vol = extract_volume(blend, bid, &mut |mbid| mat_ctx.resolve_material(blend, mbid))?;
        let idx = self.volumes.len();
        self.volumes.push(vol);
        self.volume_map.insert(bid, idx);
        Some(idx)
    }

    fn resolve_instanced_collection(&mut self, col_bid: BlockId) -> Option<usize> {
        if let Some(&idx) = self.instanced_col_map.get(&col_bid) {
            return Some(idx);
        }
        // Reserve slot up-front to guard against recursive collection instancing cycles
        let slot_idx = self.instanced_collections.len();
        self.instanced_col_map.insert(col_bid, slot_idx);
        self.instanced_collections.push(InstancedCollectionData {
            name: String::new(),
            instance_offset: [0.0, 0.0, 0.0],
            objects: Vec::new(),
        });

        let col_view = self.blend.block_view(col_bid)?;
        let name = col_view
            .id_name()
            .unwrap_or_else(|| "InstancedCollection".to_string());
        let raw_ofs = col_view
            .get_f32_array::<3>("instance_offset")
            .or_else(|| col_view.get_f32_array::<3>("dupli_ofs"))
            .unwrap_or([0.0, 0.0, 0.0]);
        let instance_offset = [
            if raw_ofs[0].is_finite() { raw_ofs[0] } else { 0.0 },
            if raw_ofs[1].is_finite() { raw_ofs[1] } else { 0.0 },
            if raw_ofs[2].is_finite() { raw_ofs[2] } else { 0.0 },
        ];

        let mut collected = Vec::new();
        let mut visited_cols = HashSet::new();
        self.collect_instanced_objects(col_bid, true, &mut visited_cols, &mut collected);

        self.instanced_collections[slot_idx] = InstancedCollectionData {
            name,
            instance_offset,
            objects: collected,
        };
        Some(slot_idx)
    }

    fn collect_instanced_objects(
        &mut self,
        col_bid: BlockId,
        parent_visible: bool,
        visited: &mut HashSet<BlockId>,
        out: &mut Vec<SceneObject>,
    ) {
        if !visited.insert(col_bid) {
            return;
        }
        let Some(col_view) = self.blend.block_view(col_bid) else {
            return;
        };
        let flag = col_view.get_int_any("flag").unwrap_or(0);
        let eff_vis = parent_visible && ((flag & COLLECTION_HIDE_VIEWPORT) == 0);
        if !eff_vis {
            return;
        }

        let obj_bids: Vec<BlockId> = col_view
            .iter_listbase("gobject")
            .filter_map(|(_, co)| co.deref_block("ob"))
            .collect();
        for ob_bid in obj_bids {
            if let Some(obj) = self.build_object(ob_bid, eff_vis, false) {
                out.push(obj);
            }
        }

        let child_bids: Vec<BlockId> = col_view
            .iter_listbase("children")
            .filter_map(|(_, cc)| cc.deref_block("collection"))
            .collect();
        for child_bid in child_bids {
            self.nested(|s| s.collect_instanced_objects(child_bid, eff_vis, visited, out));
        }
    }

    fn resolve_mesh(&mut self, mesh_bid: BlockId) -> Option<usize> {
        if let Some(&idx) = self.mesh_map.get(&mesh_bid) {
            return Some(idx);
        }
        // Each position / corner takes >= 4 bytes in the file, so real files stay under
        // len/4 elements. Distinct Mesh IDs aliasing one big DATA block would not.
        if self.mesh_elements > self.blend.decompressed_len() / 2 {
            self.truncated = true;
            return None;
        }
        let blend = self.blend;
        let mat_ctx = &mut self.mat_ctx;
        let mesh = extract_mesh(blend, mesh_bid, &mut |mat_bid| {
            mat_ctx.resolve_material(blend, mat_bid)
        })?;
        self.mesh_elements += mesh.positions.len() + mesh.corner_verts.len();
        let idx = self.meshes.len();
        self.meshes.push(mesh);
        self.mesh_map.insert(mesh_bid, idx);
        Some(idx)
    }

    fn resolve_curve(&mut self, curve_bid: BlockId) -> Option<usize> {
        if let Some(&idx) = self.curve_map.get(&curve_bid) {
            return Some(idx);
        }
        let blend = self.blend;
        let mat_ctx = &mut self.mat_ctx;
        let curve = extract_curve(blend, curve_bid, &mut |mat_bid| {
            mat_ctx.resolve_material(blend, mat_bid)
        })?;
        let idx = self.curves.len();
        self.curves.push(curve);
        self.curve_map.insert(curve_bid, idx);
        Some(idx)
    }

    fn resolve_font(&mut self, curve_bid: BlockId) -> Option<usize> {
        if let Some(&idx) = self.font_map.get(&curve_bid) {
            return Some(idx);
        }
        let blend = self.blend;
        let mat_ctx = &mut self.mat_ctx;
        let font = extract_font(blend, curve_bid, &mut |mat_bid| {
            mat_ctx.resolve_material(blend, mat_bid)
        })?;
        let idx = self.fonts.len();
        self.fonts.push(font);
        self.font_map.insert(curve_bid, idx);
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

/// World matrix of an object (column-major, Blender Z-up). Files before Blender 5.0 store it
/// (`obmat` / `object_to_world`); newer ones keep it only at runtime, so it is rebuilt from the
/// transform channels and the parent chain.
pub(crate) fn read_object_matrix(view: &StructView<'_>) -> [f32; 16] {
    object_world(view, 0)
}

fn object_world(view: &StructView<'_>, depth: u32) -> [f32; 16] {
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

    // ponytail: constraints and drivers are not evaluated here; a constrained object in a 5.x file
    // sits at its channel transform.
    let local = compose_local_matrix(&extract_object_transform(view));
    if depth >= 64 {
        return local; // parent cycle in a hostile file
    }
    let Some(parent) = view.deref_struct("parent") else {
        return local;
    };
    let mut parent_world = object_world(&parent, depth + 1);
    if view.get_int_any("partype").map(|t| t & PARTYPE_MASK) == Some(PARBONE) {
        if let Some(tail) = view.get_str("parsubstr").and_then(|b| rest_bone_tail(&parent, &b)) {
            // ponytail: rest pose; a static pose on the armature is ignored for the parent.
            parent_world = mul_mat4(&parent_world, &tail);
        }
    }
    mul_mat4(&mul_mat4(&parent_world, &extract_parent_inverse(view)), &local)
}

/// Armature-space matrix at the tail of a rest-pose bone (`arm_mat` moved `length` along +Y).
fn rest_bone_tail(armature_ob: &StructView<'_>, bone: &str) -> Option<[f32; 16]> {
    fn find(bones: blend_dna::view::ListBaseIter<'_>, bone: &str, depth: u32) -> Option<[f32; 16]> {
        if depth > 64 {
            return None;
        }
        for (_, b) in bones {
            if b.get_str("name").as_deref() == Some(bone) {
                let mut m = read_mat4_or_identity(&b, "arm_mat");
                let len = b.get_f32("length").filter(|l| l.is_finite()).unwrap_or(0.0);
                for i in 0..3 {
                    m[12 + i] += m[4 + i] * len;
                }
                return Some(m);
            }
            if let Some(m) = find(b.iter_listbase("childbase"), bone, depth + 1) {
                return Some(m);
            }
        }
        None
    }
    find(armature_ob.deref_struct("data")?.iter_listbase("bonebase"), bone, 0)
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
    let spot_blend = view.get_f32("spotblend").unwrap_or(0.15).clamp(0.0, 1.0);
    let area_size = view.get_f32("area_size").unwrap_or(0.25).max(0.01);

    Some(LightData {
        name,
        object_name: object_name.to_string(),
        kind,
        color: [r, g, b],
        energy,
        spot_size_rad,
        spot_blend,
        area_size,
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

pub(crate) fn modifier_type_name(t: i32) -> &'static str {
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
