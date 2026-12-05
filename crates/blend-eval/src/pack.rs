//! Evaluates `SceneIR` into zero-copy GPU buffer arenas, split smooth/flat normals,
//! boundary wireframes, and a JSON-serializable viewer manifest.

use std::collections::{BTreeMap, HashMap};

use blend_scene::{
    CameraProjection, CollectionNode, LightKind, MaterialData, MeshData, ObjectKind,
    PackedImageData, SceneDiagnostics, SceneIR,
};
use serde::Serialize;

use crate::math::{
    add3, camera_matrix_zup_to_yup, len3, mat4_det3, mat4_transform_point, mesh_matrix_zup_to_yup,
    newell_normal, normalize3, z_up_to_y_up,
};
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
pub struct PrimitiveBufferDesc {
    pub material_slot: usize,
    pub pos_offset: usize,
    pub norm_offset: usize,
    pub uv_offset: usize,
    pub idx_offset: usize,
    pub wire_idx_offset: usize,
    pub vert_count: usize,
    pub idx_count: usize,
    pub wire_idx_count: usize,
    pub local_aabb: Aabb,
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
    /// Column-major 4x4 world matrix in WebGL Y-up space.
    pub matrix_world: [f32; 16],
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifestImage {
    pub id: usize,
    pub name: String,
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
    pub world_aabb: Option<Aabb>,
    pub root_collection: CollectionNode,
    pub objects: Vec<ManifestObject>,
    pub draw_calls: Vec<DrawCallDesc>,
    pub materials: Vec<MaterialData>,
    pub packed_images: Vec<ManifestImage>,
    pub cameras: Vec<ManifestCamera>,
    pub lights: Vec<ManifestLight>,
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

/// Evaluates a [`SceneIR`] into GPU-ready buffers in WebGL Y-up coordinate space.
pub fn evaluate_scene(mut scene: SceneIR, options: &EvalOptions) -> EvaluatedScene {
    let mut arena = Vec::<u8>::new();
    let mut truncated = false;
    let mut total_triangles = 0usize;

    // Evaluate each unique MeshData once into its per-material-slot PrimitiveBufferDescs
    let mut evaluated_meshes: Vec<Vec<PrimitiveBufferDesc>> = Vec::with_capacity(scene.meshes.len());
    for mesh in &scene.meshes {
        let prims = evaluate_mesh_to_arena(
            mesh,
            &mut arena,
            &mut total_triangles,
            options.max_triangles,
            &mut truncated,
        );
        evaluated_meshes.push(prims);
    }

    // Build draw calls per object + world bounding box
    let mut draw_calls = Vec::new();
    let mut manifest_objects = Vec::with_capacity(scene.objects.len());
    let mut world_min = [f32::INFINITY; 3];
    let mut world_max = [f32::NEG_INFINITY; 3];
    let mut has_bounds = false;

    for (obj_idx, obj) in scene.objects.iter().enumerate() {
        let mut obj_dc_indices = Vec::new();
        if let Some(mesh_idx) = obj.mesh_index {
            let mat_yup = mesh_matrix_zup_to_yup(&obj.matrix_world);
            let negative_scale = mat4_det3(&mat_yup) < 0.0;
            let mesh_mats = &scene.meshes[mesh_idx].materials;

            for prim in &evaluated_meshes[mesh_idx] {
                // Resolve material: object override first, then mesh slot
                let mat_index = obj
                    .material_overrides
                    .get(prim.material_slot)
                    .copied()
                    .flatten()
                    .or_else(|| mesh_mats.get(prim.material_slot).copied().flatten());

                // Expand world AABB from transformed local vertices for exact parity
                expand_world_aabb_from_arena(
                    &arena,
                    prim,
                    &mat_yup,
                    &mut world_min,
                    &mut world_max,
                    &mut has_bounds,
                );

                let dc_idx = draw_calls.len();
                draw_calls.push(DrawCallDesc {
                    object_index: obj_idx,
                    object_name: obj.name.clone(),
                    visible: obj.visible,
                    matrix_world: mat_yup,
                    negative_scale,
                    material_index: mat_index,
                    primitive: prim.clone(),
                });
                obj_dc_indices.push(dc_idx);
            }
        }

        manifest_objects.push(ManifestObject {
            index: obj_idx,
            name: obj.name.clone(),
            kind: obj.kind,
            blender_type_name: obj.blender_type_name.clone(),
            visible: obj.visible,
            draw_call_indices: obj_dc_indices,
            instance_collection: obj.instance_collection.clone(),
        });
    }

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

    // Update diagnostics with evaluated triangle count and truncation status
    let evaluated_tris: usize = draw_calls.iter().map(|dc| dc.primitive.idx_count / 3).sum();
    scene.diagnostics.stats.triangles = evaluated_tris;
    scene.diagnostics.truncated_by_budget = truncated;
    if truncated && scene.diagnostics.fidelity == blend_scene::Fidelity::Full {
        scene.diagnostics.fidelity = blend_scene::Fidelity::Partial;
    }

    let world_aabb = if has_bounds {
        Some(Aabb {
            min: world_min,
            max: world_max,
        })
    } else {
        None
    };

    let manifest = ViewerManifest {
        scene_name: scene.scene_name,
        active_camera: scene.active_camera,
        world_aabb,
        root_collection: scene.root_collection,
        objects: manifest_objects,
        draw_calls,
        materials: scene.materials,
        packed_images: packed_image_descs,
        cameras,
        lights,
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

fn evaluate_mesh_to_arena(
    mesh: &MeshData,
    arena: &mut Vec<u8>,
    total_triangles: &mut usize,
    max_triangles: usize,
    truncated: &mut bool,
) -> Vec<PrimitiveBufferDesc> {
    let face_count = mesh.face_count();
    if face_count == 0 || mesh.positions.is_empty() {
        return Vec::new();
    }

    // 1. Convert all local positions to WebGL Y-up once
    let pos_yup: Vec<[f32; 3]> = mesh.positions.iter().map(|&p| z_up_to_y_up(p)).collect();

    // 2. Compute per-face Newell normal (area-weighted) and accumulate smooth vertex normals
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

    // 3. Bucket faces by material slot (BTreeMap for deterministic draw-call order)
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

            // Emit vertices for each corner of this polygon
            let mut local_v_ids: Vec<u32> = Vec::with_capacity(corners.len());
            for (ci, &vi) in corners.iter().enumerate() {
                let p = pos_yup[vi as usize];
                let uv = mesh
                    .corner_uvs
                    .as_ref()
                    .and_then(|uvs| uvs.get(start + ci).copied())
                    .unwrap_or([0.0, 0.0]);
                let n = if is_sharp {
                    f_norm
                } else {
                    smooth_normals[vi as usize]
                };

                let vid = if !is_sharp {
                    let key = (vi, uv[0].to_bits(), uv[1].to_bits());
                    *smooth_dedup.entry(key).or_insert_with(|| {
                        let id = out_pos.len() as u32;
                        out_pos.push(p);
                        out_norm.push(n);
                        out_uv.push(uv);
                        expand_aabb(&mut local_min, &mut local_max, p);
                        id
                    })
                } else {
                    let id = out_pos.len() as u32;
                    out_pos.push(p);
                    out_norm.push(n);
                    out_uv.push(uv);
                    expand_aabb(&mut local_min, &mut local_max, p);
                    id
                };
                local_v_ids.push(vid);
            }

            // Emit clean polygon boundary edges for Wireframe mode
            let cn = local_v_ids.len();
            for i in 0..cn {
                out_wire_idx.push(local_v_ids[i]);
                out_wire_idx.push(local_v_ids[(i + 1) % cn]);
            }

            // Triangulate polygon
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

        // Pack into contiguous 4-byte-aligned arena
        let pos_offset = append_f32x3_slice(arena, &out_pos);
        let norm_offset = append_f32x3_slice(arena, &out_norm);
        let uv_offset = append_f32x2_slice(arena, &out_uv);
        let idx_offset = append_u32_slice(arena, &out_idx);
        let wire_idx_offset = append_u32_slice(arena, &out_wire_idx);

        primitives.push(PrimitiveBufferDesc {
            material_slot: mat_slot,
            pos_offset,
            norm_offset,
            uv_offset,
            idx_offset,
            wire_idx_offset,
            vert_count: out_pos.len(),
            idx_count: out_idx.len(),
            wire_idx_count: out_wire_idx.len(),
            local_aabb: Aabb {
                min: local_min,
                max: local_max,
            },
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

fn append_u32_slice(arena: &mut Vec<u8>, data: &[u32]) -> usize {
    align4(arena);
    let offset = arena.len();
    arena.reserve(data.len() * 4);
    for &v in data {
        arena.extend_from_slice(&v.to_le_bytes());
    }
    offset
}
