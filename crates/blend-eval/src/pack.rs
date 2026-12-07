//! Evaluates `SceneIR` (including Curves, 3D Fonts, Collection Instances, and the Top 5
//! clean-room modifiers with graceful stack stop) into zero-copy GPU buffer arenas and a
//! JSON-serializable viewer manifest.

use std::collections::{BTreeMap, HashMap};

use blend_scene::{
    ActionData, ArmatureData, CameraProjection, CollectionNode, ConstraintData, DriverData,
    Fidelity, LightKind, MaterialData, MeshData, ModifierSpec, NlaStripData, ObjectKind,
    PackedImageData, PoseChannelData, PropertyValue, SceneDiagnostics, SceneIR, SceneObject,
    Timeline, TransformChannels, UnsupportedModifier, WorldData,
};
use serde::Serialize;

use crate::curve_eval::{evaluate_curve, evaluate_font};
use crate::extra_geo_eval::{
    evaluate_gpencil, evaluate_hair_curves, evaluate_metaball, evaluate_pointcloud,
    evaluate_surface, evaluate_volume,
};
use crate::math::{
    add3, camera_matrix_zup_to_yup, len3, mat4_det3, mat4_mul, mat4_transform_point,
    mesh_matrix_zup_to_yup, newell_normal, normalize3, z_up_to_y_up,
};
use crate::modifiers::evaluate_modifier_stack;
use crate::triangulate::triangulate_polygon;

#[derive(Debug, Clone)]
pub struct EvalOptions {
    /// Maximum total triangles allowed across the evaluated scene (default: 2,000,000).
    pub max_triangles: usize,
}

impl Default for EvalOptions {
    fn default() -> Self {
        Self {
            max_triangles: 2_000_000,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// Byte offsets and counts into the single contiguous `geometry_arena` buffer.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MorphTargetDesc {
    pub name: String,
    pub default_value: f32,
    /// Byte offset into `geometry_arena` for `vert_count * 3` `f32` Y-up position deltas.
    pub delta_pos_offset: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PrimitiveBufferDesc {
    pub material_slot: usize,
    pub pos_offset: usize,
    pub norm_offset: usize,
    pub uv_offset: usize,
    /// Optional 4x`f32` linear RGBA vertex colors per vertex.
    pub color_offset: Option<usize>,
    /// Optional 4x`f32` bone indices per vertex for GPU LBS skinning.
    pub joints_offset: Option<usize>,
    /// Optional 4x`f32` normalized bone weights per vertex for GPU LBS skinning.
    pub weights_offset: Option<usize>,
    pub idx_offset: usize,
    pub wire_idx_offset: usize,
    pub vert_count: usize,
    pub idx_count: usize,
    pub wire_idx_count: usize,
    pub local_aabb: Aabb,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub morph_targets: Vec<MorphTargetDesc>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DrawCallDesc {
    pub object_index: usize,
    pub object_name: String,
    pub visible: bool,
    /// Column-major 4x4 world transform in WebGL Y-up space.
    pub matrix_world: [f32; 16],
    /// True if `det(matrix_world) < 0` (mirrored object; flip front-face culling in WebGL).
    pub negative_scale: bool,
    pub material_index: Option<usize>,
    /// Target armature scene-object index when skinned by an `Armature` modifier.
    pub skin_armature_object_index: Option<usize>,
    pub primitive: PrimitiveBufferDesc,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifestObject {
    pub index: usize,
    pub name: String,
    pub kind: ObjectKind,
    pub blender_type_name: String,
    pub visible: bool,
    pub draw_call_indices: Vec<usize>,
    pub instance_collection: Option<String>,
    pub parent_index: Option<usize>,
    pub parent_type: i16,
    pub parent_bone: Option<String>,
    /// `Object.parentinv` (column-major, Blender Z-up).
    pub parent_inverse: [f32; 16],
    /// Static `Object.matrix_world` (column-major, Blender Z-up) for rest/fallback evaluation.
    pub rest_matrix_zup: [f32; 16],
    pub transform: TransformChannels,
    pub action_index: Option<usize>,
    pub data_action_index: Option<usize>,
    pub armature_index: Option<usize>,
    pub pose: Vec<PoseChannelData>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub constraints: Vec<ConstraintData>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub nla_strips: Vec<NlaStripData>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub drivers: Vec<DriverData>,
    pub armature_preserve_volume: bool,
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    pub properties: BTreeMap<String, PropertyValue>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifestCamera {
    pub name: String,
    pub object_name: String,
    pub projection: CameraProjection,
    pub lens_mm: f32,
    pub sensor_width_mm: f32,
    pub ortho_scale: f32,
    pub clip_start: f32,
    pub clip_end: f32,
    /// Column-major 4x4 world matrix in WebGL Y-up space (`R * M_cam`).
    pub matrix_world: [f32; 16],
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifestLight {
    pub name: String,
    pub object_name: String,
    pub kind: LightKind,
    pub color: [f32; 3],
    pub energy: f32,
    pub spot_size_rad: f32,
    pub spot_blend: f32,
    pub area_size: f32,
    /// Column-major 4x4 world matrix in WebGL Y-up space.
    pub matrix_world: [f32; 16],
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifestImage {
    pub id: usize,
    pub name: String,
    pub filepath: String,
    pub mime_type: String,
    pub byte_len: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifestThumbnail {
    pub width: u32,
    pub height: u32,
}

/// Complete JSON manifest exposed across WASM ABI to `<blend-viewer>`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewerManifest {
    pub scene_name: String,
    pub active_camera: Option<usize>,
    pub world: Option<WorldData>,
    pub world_aabb: Option<Aabb>,
    pub root_collection: CollectionNode,
    pub objects: Vec<ManifestObject>,
    pub draw_calls: Vec<DrawCallDesc>,
    pub materials: Vec<MaterialData>,
    pub packed_images: Vec<ManifestImage>,
    pub cameras: Vec<ManifestCamera>,
    pub lights: Vec<ManifestLight>,
    pub armatures: Vec<ArmatureData>,
    pub actions: Vec<ActionData>,
    pub timeline: Option<Timeline>,
    pub thumbnail: Option<ManifestThumbnail>,
    pub diagnostics: SceneDiagnostics,
}

/// Evaluated GPU-ready buffers plus viewer manifest and raw packed images.
pub struct EvaluatedScene {
    pub manifest: ViewerManifest,
    /// Contiguous 4-byte aligned arena containing all `f32` vertex attributes and `u32` indices.
    pub geometry_arena: Vec<u8>,
    pub packed_images: Vec<PackedImageData>,
    pub thumbnail_rgba: Option<Vec<u8>>,
}

type ObjPrims = (Vec<PrimitiveBufferDesc>, Vec<Option<usize>>, Option<usize>);

// ponytail: fixed ceilings so collection-instance fan-out (k^8 within the depth cap) can't
// exhaust memory: object visits, draw calls, and drawn (instanced) triangles. Instancing
// reuses GPU buffers, so drawn triangles get headroom over the packed `max_triangles`.
const MAX_OBJECT_VISITS: usize = 200_000;
const MAX_DRAW_CALLS: usize = 100_000;
const INSTANCED_TRIANGLE_FACTOR: usize = 8;

struct PackState<'a> {
    scene: &'a SceneIR,
    options: &'a EvalOptions,
    arena: Vec<u8>,
    total_triangles: usize,
    drawn_triangles: usize,
    object_visits: usize,
    truncated: bool,
    /// Evaluated primitives per `SceneObject` (by address) so an instanced object runs its
    /// modifier stack once, not once per instance.
    cached_obj_prims: HashMap<usize, ObjPrims>,
    armature_obj_by_name: HashMap<String, (usize, usize)>,
    // Lazy caches for unmodified datablocks so shared meshes & collection instances are zero-copy
    cached_mesh_prims: HashMap<usize, Vec<PrimitiveBufferDesc>>,
    cached_curve_meshes: HashMap<usize, MeshData>,
    cached_curve_prims: HashMap<usize, Vec<PrimitiveBufferDesc>>,
    cached_font_meshes: HashMap<usize, MeshData>,
    cached_font_prims: HashMap<usize, Vec<PrimitiveBufferDesc>>,
    draw_calls: Vec<DrawCallDesc>,
    skipped_modifiers: Vec<UnsupportedModifier>,
    any_modifier_stopped_at_zero: bool,
    world_min: [f32; 3],
    world_max: [f32; 3],
    has_bounds: bool,
}

impl<'a> PackState<'a> {
    fn resolve_skin_armature(&self, obj: &SceneObject) -> Option<(usize, usize)> {
        for m in &obj.modifiers {
            if let ModifierSpec::Armature {
                object_name: Some(ref aname),
                use_vertex_groups,
                ..
            } = m.spec
            {
                if use_vertex_groups {
                    if let Some(&pair) = self.armature_obj_by_name.get(aname) {
                        return Some(pair);
                    }
                }
            }
        }
        None
    }

    fn build_vgroup_to_bone_map(&self, mesh: &MeshData, arm_data_idx: usize) -> Option<Vec<Option<usize>>> {
        if mesh.deform_weights.is_empty() || mesh.vertex_group_names.is_empty() {
            return None;
        }
        let arm = self.scene.armatures.get(arm_data_idx)?;
        let bone_by_name: HashMap<&str, usize> = arm
            .bones
            .iter()
            .enumerate()
            .map(|(i, b)| (b.name.as_str(), i))
            .collect();
        let map: Vec<Option<usize>> = mesh
            .vertex_group_names
            .iter()
            .map(|n| bone_by_name.get(n.as_str()).copied())
            .collect();
        if map.iter().any(|b| b.is_some()) {
            Some(map)
        } else {
            None
        }
    }

    fn get_base_datablock_mesh(&mut self, obj: &SceneObject) -> Option<(MeshData, bool)> {
        if let Some(mi) = obj.mesh_index {
            return Some((self.scene.meshes.get(mi)?.clone(), false));
        }
        if let Some(ci) = obj.curve_index {
            if !self.cached_curve_meshes.contains_key(&ci) {
                let c = self.scene.curves.get(ci)?;
                self.cached_curve_meshes.insert(ci, evaluate_curve(c));
            }
            return Some((self.cached_curve_meshes[&ci].clone(), true));
        }
        if let Some(fi) = obj.font_index {
            if !self.cached_font_meshes.contains_key(&fi) {
                let f = self.scene.fonts.get(fi)?;
                self.cached_font_meshes.insert(fi, evaluate_font(f));
            }
            return Some((self.cached_font_meshes[&fi].clone(), true));
        }
        if let Some(mbi) = obj.metaball_index {
            let mb = self.scene.metaballs.get(mbi)?;
            return Some((evaluate_metaball(mb), true));
        }
        if let Some(si) = obj.surface_index {
            let sf = self.scene.surfaces.get(si)?;
            return Some((evaluate_surface(sf), true));
        }
        if let Some(pci) = obj.pointcloud_index {
            let pc = self.scene.pointclouds.get(pci)?;
            return Some((evaluate_pointcloud(pc), true));
        }
        if let Some(hci) = obj.hair_curves_index {
            let hc = self.scene.hair_curves.get(hci)?;
            return Some((evaluate_hair_curves(hc), true));
        }
        if let Some(gpi) = obj.gpencil_index {
            let gp = self.scene.gpencils.get(gpi)?;
            return Some((evaluate_gpencil(gp), true));
        }
        if let Some(vi) = obj.volume_index {
            let vol = self.scene.volumes.get(vi)?;
            return Some((evaluate_volume(vol), true));
        }
        None
    }

    fn eval_object_primitives(&mut self, obj: &SceneObject) -> Option<ObjPrims> {
        let key = obj as *const SceneObject as usize;
        if let Some(hit) = self.cached_obj_prims.get(&key) {
            return Some(hit.clone());
        }
        let out = self.eval_object_primitives_uncached(obj)?;
        self.cached_obj_prims.insert(key, out.clone());
        Some(out)
    }

    fn eval_object_primitives_uncached(&mut self, obj: &SceneObject) -> Option<ObjPrims> {
        if obj.modifiers.is_empty() {
            // Fast path: reuse cached unmodified GPU buffers (crucial for instancing!)
            if let Some(mi) = obj.mesh_index {
                let mesh = self.scene.meshes.get(mi)?;
                let mats = mesh.materials.clone();
                if !self.cached_mesh_prims.contains_key(&mi) {
                    let prims = evaluate_mesh_to_arena(
                        mesh,
                        None,
                        &mut self.arena,
                        &mut self.total_triangles,
                        self.options.max_triangles,
                        &mut self.truncated,
                    );
                    self.cached_mesh_prims.insert(mi, prims);
                }
                return Some((self.cached_mesh_prims[&mi].clone(), mats, None));
            }
            if let Some(ci) = obj.curve_index {
                let c = self.scene.curves.get(ci)?;
                let mats = c.materials.clone();
                if !self.cached_curve_prims.contains_key(&ci) {
                    if !self.cached_curve_meshes.contains_key(&ci) {
                        self.cached_curve_meshes.insert(ci, evaluate_curve(c));
                    }
                    let prims = evaluate_mesh_to_arena(
                        &self.cached_curve_meshes[&ci],
                        None,
                        &mut self.arena,
                        &mut self.total_triangles,
                        self.options.max_triangles,
                        &mut self.truncated,
                    );
                    self.cached_curve_prims.insert(ci, prims);
                }
                return Some((self.cached_curve_prims[&ci].clone(), mats, None));
            }
            if let Some(fi) = obj.font_index {
                let f = self.scene.fonts.get(fi)?;
                let mats = f.materials.clone();
                if !self.cached_font_prims.contains_key(&fi) {
                    if !self.cached_font_meshes.contains_key(&fi) {
                        self.cached_font_meshes.insert(fi, evaluate_font(f));
                    }
                    let prims = evaluate_mesh_to_arena(
                        &self.cached_font_meshes[&fi],
                        None,
                        &mut self.arena,
                        &mut self.total_triangles,
                        self.options.max_triangles,
                        &mut self.truncated,
                    );
                    self.cached_font_prims.insert(fi, prims);
                }
                return Some((self.cached_font_prims[&fi].clone(), mats, None));
            }
            // Extra geometry types (MetaBall, Surface, PointCloud, HairCurves, GreasePencil, Volume)
            if let Some((extra_mesh, _)) = self.get_base_datablock_mesh(obj) {
                let mats = extra_mesh.materials.clone();
                let prims = evaluate_mesh_to_arena(
                    &extra_mesh,
                    None,
                    &mut self.arena,
                    &mut self.total_triangles,
                    self.options.max_triangles,
                    &mut self.truncated,
                );
                return Some((prims, mats, None));
            }
            return None;
        }

        // Object has viewport-enabled modifiers: evaluate stack sequentially with graceful stop
        let (base_mesh, _) = self.get_base_datablock_mesh(obj)?;
        let stack_res = evaluate_modifier_stack(
            &obj.name,
            &base_mesh,
            &obj.modifiers,
            self.scene,
            &obj.matrix_world,
            self.options.max_triangles,
        );
        if stack_res.truncated {
            self.truncated = true;
        }
        if !stack_res.skipped.is_empty() {
            if !stack_res.applied_any {
                self.any_modifier_stopped_at_zero = true;
            }
            self.skipped_modifiers.extend(stack_res.skipped);
        }

        let (skin_arm_obj_idx, vgroup_map) =
            if let Some((arm_obj_idx, arm_data_idx)) = self.resolve_skin_armature(obj) {
                if let Some(map) = self.build_vgroup_to_bone_map(&stack_res.mesh, arm_data_idx) {
                    (Some(arm_obj_idx), Some(map))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };

        let mats = stack_res.mesh.materials.clone();
        let prims = evaluate_mesh_to_arena(
            &stack_res.mesh,
            vgroup_map.as_deref(),
            &mut self.arena,
            &mut self.total_triangles,
            self.options.max_triangles,
            &mut self.truncated,
        );
        Some((prims, mats, skin_arm_obj_idx))
    }

    fn emit_object_draw_calls(
        &mut self,
        owner_obj_idx: usize,
        obj: &SceneObject,
        world_zup: &[f32; 16],
        visible: bool,
        obj_dc_indices: &mut Vec<usize>,
        depth: usize,
    ) {
        if depth > 8 {
            return;
        }
        self.object_visits += 1;
        if self.object_visits > MAX_OBJECT_VISITS {
            self.truncated = true;
            return;
        }

        // 1. Direct geometry (Mesh, Curve, or Font)
        if let Some((prims, datablock_mats, skin_arm_obj_idx)) = self.eval_object_primitives(obj) {
            let mat_yup = mesh_matrix_zup_to_yup(world_zup);
            let negative_scale = mat4_det3(&mat_yup) < 0.0;
            let max_drawn = self.options.max_triangles.saturating_mul(INSTANCED_TRIANGLE_FACTOR);
            for prim in prims {
                let tris = prim.idx_count / 3;
                if self.draw_calls.len() >= MAX_DRAW_CALLS || self.drawn_triangles + tris > max_drawn {
                    self.truncated = true;
                    return;
                }
                self.drawn_triangles += tris;
                let mat_index = obj
                    .material_overrides
                    .get(prim.material_slot)
                    .copied()
                    .flatten()
                    .or_else(|| datablock_mats.get(prim.material_slot).copied().flatten());

                expand_world_aabb_from_arena(
                    &self.arena,
                    &prim,
                    &mat_yup,
                    &mut self.world_min,
                    &mut self.world_max,
                    &mut self.has_bounds,
                );

                let dc_idx = self.draw_calls.len();
                self.draw_calls.push(DrawCallDesc {
                    object_index: owner_obj_idx,
                    object_name: obj.name.clone(),
                    visible,
                    matrix_world: mat_yup,
                    negative_scale,
                    material_index: mat_index,
                    skin_armature_object_index: skin_arm_obj_idx,
                    primitive: prim,
                });
                obj_dc_indices.push(dc_idx);
            }
        }

        // 2. Collection Instance expansion (`OB_EMPTY` with `instance_collection`)
        if let Some(ic_idx) = obj.instance_collection_index {
            if let Some(col) = self.scene.instanced_collections.get(ic_idx) {
                let ofs = col.instance_offset;
                let neg_ofs_mat: [f32; 16] = [
                    1.0, 0.0, 0.0, 0.0, //
                    0.0, 1.0, 0.0, 0.0, //
                    0.0, 0.0, 1.0, 0.0, //
                    -ofs[0], -ofs[1], -ofs[2], 1.0, //
                ];
                let inst_base = mat4_mul(world_zup, &neg_ofs_mat);
                for child in &col.objects {
                    if !child.visible {
                        continue;
                    }
                    let child_world = mat4_mul(&inst_base, &child.matrix_world);
                    self.emit_object_draw_calls(
                        owner_obj_idx,
                        child,
                        &child_world,
                        visible && child.visible,
                        obj_dc_indices,
                        depth + 1,
                    );
                }
            }
        }
    }
}

/// Evaluates a [`SceneIR`] into GPU-ready buffers in WebGL Y-up coordinate space.
pub fn evaluate_scene(mut scene: SceneIR, options: &EvalOptions) -> EvaluatedScene {
    let mut armature_obj_by_name = HashMap::new();
    for (idx, obj) in scene.objects.iter().enumerate() {
        if let Some(ai) = obj.armature_index {
            armature_obj_by_name.insert(obj.name.clone(), (idx, ai));
        }
    }

    let mut state = PackState {
        scene: &scene,
        options,
        arena: Vec::new(),
        total_triangles: 0,
        drawn_triangles: 0,
        object_visits: 0,
        truncated: false,
        cached_obj_prims: HashMap::new(),
        armature_obj_by_name,
        cached_mesh_prims: HashMap::new(),
        cached_curve_meshes: HashMap::new(),
        cached_curve_prims: HashMap::new(),
        cached_font_meshes: HashMap::new(),
        cached_font_prims: HashMap::new(),
        draw_calls: Vec::new(),
        skipped_modifiers: Vec::new(),
        any_modifier_stopped_at_zero: false,
        world_min: [f32::INFINITY; 3],
        world_max: [f32::NEG_INFINITY; 3],
        has_bounds: false,
    };

    let mut manifest_objects = Vec::with_capacity(scene.objects.len());
    for (obj_idx, obj) in scene.objects.iter().enumerate() {
        let mut obj_dc_indices = Vec::new();
        state.emit_object_draw_calls(
            obj_idx,
            obj,
            &obj.matrix_world,
            obj.visible,
            &mut obj_dc_indices,
            0,
        );

        manifest_objects.push(ManifestObject {
            index: obj_idx,
            name: obj.name.clone(),
            kind: obj.kind,
            blender_type_name: obj.blender_type_name.clone(),
            visible: obj.visible,
            draw_call_indices: obj_dc_indices,
            instance_collection: obj.instance_collection.clone(),
            parent_index: obj.parent_index,
            parent_type: obj.parent_type,
            parent_bone: obj.parent_bone.clone(),
            parent_inverse: obj.parent_inverse,
            rest_matrix_zup: obj.matrix_world,
            transform: obj.transform.clone(),
            action_index: obj.action_index,
            data_action_index: obj.data_action_index,
            armature_index: obj.armature_index,
            pose: obj.pose.clone(),
            constraints: obj.constraints.clone(),
            nla_strips: obj.nla_strips.clone(),
            drivers: obj.drivers.clone(),
            armature_preserve_volume: obj.armature_preserve_volume,
            properties: obj.properties.clone(),
        });
    }

    let arena = state.arena;
    let draw_calls = state.draw_calls;
    let skipped_modifiers = state.skipped_modifiers;
    // Extraction may also have dropped data over budget (see `blend-scene`).
    let truncated = state.truncated || scene.diagnostics.truncated_by_budget;
    let any_stopped_at_zero = state.any_modifier_stopped_at_zero;
    let world_aabb = if state.has_bounds {
        Some(Aabb {
            min: state.world_min,
            max: state.world_max,
        })
    } else {
        None
    };

    // Convert cameras and lights to WebGL Y-up space
    let cameras: Vec<ManifestCamera> = scene
        .cameras
        .iter()
        .map(|c| ManifestCamera {
            name: c.name.clone(),
            object_name: c.object_name.clone(),
            projection: c.projection,
            lens_mm: c.lens_mm,
            sensor_width_mm: c.sensor_width_mm,
            ortho_scale: c.ortho_scale,
            clip_start: c.clip_start,
            clip_end: c.clip_end,
            matrix_world: camera_matrix_zup_to_yup(&c.matrix_world),
        })
        .collect();

    let lights: Vec<ManifestLight> = scene
        .lights
        .iter()
        .map(|l| ManifestLight {
            name: l.name.clone(),
            object_name: l.object_name.clone(),
            kind: l.kind,
            color: l.color,
            energy: l.energy,
            spot_size_rad: l.spot_size_rad,
            spot_blend: l.spot_blend,
            area_size: l.area_size,
            matrix_world: camera_matrix_zup_to_yup(&l.matrix_world),
        })
        .collect();

    let packed_image_descs: Vec<ManifestImage> = scene
        .packed_images
        .iter()
        .enumerate()
        .map(|(id, img)| ManifestImage {
            id,
            name: img.name.clone(),
            filepath: img.filepath.clone(),
            mime_type: img.mime_type.clone(),
            byte_len: img.byte_len,
        })
        .collect();

    let (thumbnail_desc, thumbnail_rgba) = match scene.thumbnail.take() {
        Some(t) => (
            Some(ManifestThumbnail {
                width: t.width,
                height: t.height,
            }),
            Some(t.rgba),
        ),
        None => (None, None),
    };

    // Recompute final evaluated triangle count, skipped modifiers, and fidelity
    let evaluated_tris: usize = draw_calls.iter().map(|dc| dc.primitive.idx_count / 3).sum();
    scene.diagnostics.stats.triangles = evaluated_tris;
    scene.diagnostics.truncated_by_budget = truncated;
    scene.diagnostics.unsupported_modifiers = skipped_modifiers;

    let has_skipped_mods = !scene.diagnostics.unsupported_modifiers.is_empty();
    let has_other_gaps = !scene.diagnostics.unsupported_object_types.is_empty()
        || !scene.diagnostics.unsupported_shader_nodes.is_empty()
        || !scene.diagnostics.missing_external_files.is_empty()
        || truncated;

    scene.diagnostics.fidelity = if !has_skipped_mods && !has_other_gaps {
        Fidelity::Full
    } else if has_skipped_mods && any_stopped_at_zero {
        Fidelity::BaseOnly
    } else {
        Fidelity::Partial
    };

    let manifest = ViewerManifest {
        scene_name: scene.scene_name,
        active_camera: scene.active_camera,
        world: scene.world,
        world_aabb,
        root_collection: scene.root_collection,
        objects: manifest_objects,
        draw_calls,
        materials: scene.materials,
        packed_images: packed_image_descs,
        cameras,
        lights,
        armatures: scene.armatures,
        actions: scene.actions,
        timeline: scene.timeline,
        thumbnail: thumbnail_desc,
        diagnostics: scene.diagnostics,
    };

    EvaluatedScene {
        manifest,
        geometry_arena: arena,
        packed_images: scene.packed_images,
        thumbnail_rgba,
    }
}

fn compute_vertex_skin_pair(
    mesh: &MeshData,
    vi: usize,
    vgroup_to_bone: &[Option<usize>],
) -> ([f32; 4], [f32; 4]) {
    let Some(list) = mesh.deform_weights.get(vi) else {
        return ([0.0; 4], [1.0, 0.0, 0.0, 0.0]);
    };
    let mut pairs: Vec<(usize, f32)> = list
        .iter()
        .filter_map(|&(g, w)| {
            if w <= 0.0 {
                return None;
            }
            let bone = vgroup_to_bone.get(g as usize).copied().flatten()?;
            Some((bone.min(63), w))
        })
        .collect();
    if pairs.is_empty() {
        return ([0.0; 4], [1.0, 0.0, 0.0, 0.0]);
    }
    pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    pairs.truncate(4);
    let sum: f32 = pairs.iter().map(|p| p.1).sum();
    let inv = if sum > 1e-6 { 1.0 / sum } else { 0.0 };
    let mut j = [0.0f32; 4];
    let mut w = [0.0f32; 4];
    for (k, &(bi, wt)) in pairs.iter().enumerate() {
        j[k] = bi as f32;
        w[k] = wt * inv;
    }
    (j, w)
}

fn evaluate_mesh_to_arena(
    mesh: &MeshData,
    vgroup_to_bone: Option<&[Option<usize>]>,
    arena: &mut Vec<u8>,
    total_triangles: &mut usize,
    max_triangles: usize,
    truncated: &mut bool,
) -> Vec<PrimitiveBufferDesc> {
    let face_count = mesh.face_count();
    if face_count == 0 || mesh.positions.is_empty() {
        return Vec::new();
    }

    let pos_yup: Vec<[f32; 3]> = mesh.positions.iter().map(|&p| z_up_to_y_up(p)).collect();

    let mut face_normals = vec![[0.0f32, 1.0, 0.0]; face_count];
    let mut smooth_accum = vec![[0.0f32; 3]; pos_yup.len()];
    let mut poly_pts = Vec::with_capacity(8);

    for f in 0..face_count {
        let start = mesh.face_offsets[f] as usize;
        let end = mesh.face_offsets[f + 1] as usize;
        if end <= start || end > mesh.corner_verts.len() {
            continue;
        }
        poly_pts.clear();
        for &vi in &mesh.corner_verts[start..end] {
            if let Some(&p) = pos_yup.get(vi as usize) {
                poly_pts.push(p);
            }
        }
        if poly_pts.len() < 3 {
            continue;
        }
        let raw_n = newell_normal(&poly_pts);
        let area_weight = len3(raw_n).max(1e-8);
        let unit_n = normalize3(raw_n);
        face_normals[f] = unit_n;

        let is_sharp = mesh.face_sharp.get(f).copied().unwrap_or(false);
        if !is_sharp {
            let weighted = [
                unit_n[0] * area_weight,
                unit_n[1] * area_weight,
                unit_n[2] * area_weight,
            ];
            for &vi in &mesh.corner_verts[start..end] {
                if let Some(acc) = smooth_accum.get_mut(vi as usize) {
                    *acc = add3(*acc, weighted);
                }
            }
        }
    }

    let smooth_normals: Vec<[f32; 3]> = smooth_accum.into_iter().map(normalize3).collect();

    let mut faces_by_mat: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for f in 0..face_count {
        let slot = mesh.face_material_indices.get(f).copied().unwrap_or(0) as usize;
        faces_by_mat.entry(slot).or_default().push(f);
    }

    let mut primitives = Vec::with_capacity(faces_by_mat.len());
    let mut tri_scratch = Vec::with_capacity(8);

    for (mat_slot, face_indices) in faces_by_mat {
        let mut out_pos: Vec<[f32; 3]> = Vec::new();
        let mut out_norm: Vec<[f32; 3]> = Vec::new();
        let mut out_uv: Vec<[f32; 2]> = Vec::new();
        let mut out_color: Vec<[f32; 4]> = Vec::new();
        let has_colors = mesh.corner_colors.is_some();
        let has_shape_keys = !mesh.shape_keys.is_empty();
        let mut out_src_vert: Vec<u32> = Vec::new();
        let mut out_joints: Vec<[f32; 4]> = Vec::new();
        let mut out_weights: Vec<[f32; 4]> = Vec::new();
        let mut out_idx: Vec<u32> = Vec::new();
        let mut out_wire_idx: Vec<u32> = Vec::new();
        let mut smooth_dedup: HashMap<(u32, u32, u32), u32> = HashMap::new();
        let mut local_min = [f32::INFINITY; 3];
        let mut local_max = [f32::NEG_INFINITY; 3];

        for f in face_indices {
            let start = mesh.face_offsets[f] as usize;
            let end = mesh.face_offsets[f + 1] as usize;
            if end <= start || end > mesh.corner_verts.len() {
                continue;
            }
            let corners = &mesh.corner_verts[start..end];
            if corners.len() < 3 {
                continue;
            }

            let est_tris = corners.len() - 2;
            if *total_triangles + est_tris > max_triangles {
                *truncated = true;
                break;
            }

            poly_pts.clear();
            let mut valid = true;
            for &vi in corners {
                if let Some(&p) = pos_yup.get(vi as usize) {
                    poly_pts.push(p);
                } else {
                    valid = false;
                    break;
                }
            }
            if !valid || poly_pts.len() < 3 {
                continue;
            }

            let is_sharp = mesh.face_sharp.get(f).copied().unwrap_or(false);
            let f_norm = face_normals[f];

            let mut local_v_ids: Vec<u32> = Vec::with_capacity(corners.len());
            for (ci, &vi) in corners.iter().enumerate() {
                let p = pos_yup[vi as usize];
                let uv = mesh
                    .corner_uvs
                    .as_ref()
                    .and_then(|uvs| uvs.get(start + ci).copied())
                    .unwrap_or([0.0, 0.0]);
                let col = mesh
                    .corner_colors
                    .as_ref()
                    .and_then(|cs| cs.get(start + ci).copied())
                    .unwrap_or([1.0, 1.0, 1.0, 1.0]);
                let n = if is_sharp {
                    f_norm
                } else {
                    smooth_normals[vi as usize]
                };

                let vid = if !is_sharp && !has_colors {
                    let key = (vi, uv[0].to_bits(), uv[1].to_bits());
                    *smooth_dedup.entry(key).or_insert_with(|| {
                        let id = out_pos.len() as u32;
                        out_pos.push(p);
                        out_norm.push(n);
                        out_uv.push(uv);
                        if has_shape_keys {
                            out_src_vert.push(vi);
                        }
                        if let Some(vg) = vgroup_to_bone {
                            let (j, w) = compute_vertex_skin_pair(mesh, vi as usize, vg);
                            out_joints.push(j);
                            out_weights.push(w);
                        }
                        expand_aabb(&mut local_min, &mut local_max, p);
                        id
                    })
                } else {
                    let id = out_pos.len() as u32;
                    out_pos.push(p);
                    out_norm.push(n);
                    out_uv.push(uv);
                    if has_shape_keys {
                        out_src_vert.push(vi);
                    }
                    if has_colors {
                        out_color.push(col);
                    }
                    if let Some(vg) = vgroup_to_bone {
                        let (j, w) = compute_vertex_skin_pair(mesh, vi as usize, vg);
                        out_joints.push(j);
                        out_weights.push(w);
                    }
                    expand_aabb(&mut local_min, &mut local_max, p);
                    id
                };
                local_v_ids.push(vid);
            }

            let cn = local_v_ids.len();
            for i in 0..cn {
                out_wire_idx.push(local_v_ids[i]);
                out_wire_idx.push(local_v_ids[(i + 1) % cn]);
            }

            tri_scratch.clear();
            triangulate_polygon(&poly_pts, &mut tri_scratch);
            for &[a, b, c] in &tri_scratch {
                out_idx.push(local_v_ids[a]);
                out_idx.push(local_v_ids[b]);
                out_idx.push(local_v_ids[c]);
            }
            *total_triangles += tri_scratch.len();
        }

        if out_idx.is_empty() {
            continue;
        }

        let pos_offset = append_f32x3_slice(arena, &out_pos);
        let norm_offset = append_f32x3_slice(arena, &out_norm);
        let uv_offset = append_f32x2_slice(arena, &out_uv);
        let color_offset = if !out_color.is_empty() {
            Some(append_f32x4_slice(arena, &out_color))
        } else {
            None
        };
        let (joints_offset, weights_offset) = if !out_joints.is_empty() {
            (
                Some(append_f32x4_slice(arena, &out_joints)),
                Some(append_f32x4_slice(arena, &out_weights)),
            )
        } else {
            (None, None)
        };
        let idx_offset = append_u32_slice(arena, &out_idx);
        let wire_idx_offset = append_u32_slice(arena, &out_wire_idx);

        let mut morph_targets = Vec::new();
        if has_shape_keys && out_src_vert.len() == out_pos.len() {
            let mut delta_buf: Vec<[f32; 3]> = Vec::with_capacity(out_pos.len());
            for sk in &mesh.shape_keys {
                delta_buf.clear();
                for &vi in &out_src_vert {
                    let d_zup = sk.deltas.get(vi as usize).copied().unwrap_or([0.0; 3]);
                    delta_buf.push([d_zup[0], d_zup[2], -d_zup[1]]);
                }
                let delta_pos_offset = append_f32x3_slice(arena, &delta_buf);
                morph_targets.push(MorphTargetDesc {
                    name: sk.name.clone(),
                    default_value: sk.value,
                    delta_pos_offset,
                });
            }
        }

        primitives.push(PrimitiveBufferDesc {
            material_slot: mat_slot,
            pos_offset,
            norm_offset,
            uv_offset,
            color_offset,
            joints_offset,
            weights_offset,
            idx_offset,
            wire_idx_offset,
            vert_count: out_pos.len(),
            idx_count: out_idx.len(),
            wire_idx_count: out_wire_idx.len(),
            local_aabb: Aabb {
                min: local_min,
                max: local_max,
            },
            morph_targets,
        });
    }

    primitives
}

fn expand_aabb(min: &mut [f32; 3], max: &mut [f32; 3], p: [f32; 3]) {
    for i in 0..3 {
        if p[i] < min[i] {
            min[i] = p[i];
        }
        if p[i] > max[i] {
            max[i] = p[i];
        }
    }
}

fn expand_world_aabb_from_arena(
    arena: &[u8],
    prim: &PrimitiveBufferDesc,
    mat_world: &[f32; 16],
    world_min: &mut [f32; 3],
    world_max: &mut [f32; 3],
    has_bounds: &mut bool,
) {
    let byte_len = prim.vert_count * 12;
    let Some(slice) = arena.get(prim.pos_offset..prim.pos_offset + byte_len) else {
        return;
    };
    for chunk in slice.chunks_exact(12) {
        let p = [
            f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
        ];
        let wp = mat4_transform_point(mat_world, p);
        expand_aabb(world_min, world_max, wp);
        *has_bounds = true;
    }
}

fn align4(arena: &mut Vec<u8>) {
    while arena.len() % 4 != 0 {
        arena.push(0);
    }
}

fn append_f32x3_slice(arena: &mut Vec<u8>, data: &[[f32; 3]]) -> usize {
    align4(arena);
    let offset = arena.len();
    arena.reserve(data.len() * 12);
    for v in data {
        arena.extend_from_slice(&v[0].to_le_bytes());
        arena.extend_from_slice(&v[1].to_le_bytes());
        arena.extend_from_slice(&v[2].to_le_bytes());
    }
    offset
}

fn append_f32x2_slice(arena: &mut Vec<u8>, data: &[[f32; 2]]) -> usize {
    align4(arena);
    let offset = arena.len();
    arena.reserve(data.len() * 8);
    for v in data {
        arena.extend_from_slice(&v[0].to_le_bytes());
        arena.extend_from_slice(&v[1].to_le_bytes());
    }
    offset
}

fn append_f32x4_slice(arena: &mut Vec<u8>, data: &[[f32; 4]]) -> usize {
    align4(arena);
    let offset = arena.len();
    arena.reserve(data.len() * 16);
    for v in data {
        arena.extend_from_slice(&v[0].to_le_bytes());
        arena.extend_from_slice(&v[1].to_le_bytes());
        arena.extend_from_slice(&v[2].to_le_bytes());
        arena.extend_from_slice(&v[3].to_le_bytes());
    }
    offset
}

fn append_u32_slice(arena: &mut Vec<u8>, data: &[u32]) -> usize {
    align4(arena);
    let offset = arena.len();
    arena.reserve(data.len() * 4);
    for &v in data {
        arena.extend_from_slice(&v.to_le_bytes());
    }
    offset
}
