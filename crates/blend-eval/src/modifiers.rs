//! Clean-room implementations of the Top 5 Blender modifiers (Mirror, Array, Solidify,
//! Subsurf, Bevel) plus sequential stack evaluation with graceful stop at the first
//! unsupported modifier.

use std::collections::{BTreeMap, HashMap};

use blend_scene::{MeshData, ModifierSpec, ObjectModifier, SceneIR, UnsupportedModifier};

use crate::geo_nodes_eval::{apply_point_cache_deform, evaluate_geometry_nodes};
use crate::math::{add3, cross3, dot3, len3, mat4_transform_point, newell_normal, normalize3, sub3};
use crate::modifiers_m10::{
    apply_boolean, apply_build, apply_curve_deform, apply_decimate, apply_hook,
    apply_lattice_deform, apply_mask, apply_ocean, apply_remesh, apply_shrinkwrap, apply_skin,
    apply_wave,
};

/// Result of evaluating an object's modifier stack.
pub struct StackEvalResult {
    pub mesh: MeshData,
    pub skipped: Vec<UnsupportedModifier>,
    /// True if at least one modifier was evaluated before stopping (or all modifiers succeeded).
    pub applied_any: bool,
    /// True if the stack stopped early because the next modifier would exceed `max_triangles`.
    pub truncated: bool,
}

/// Walks `modifiers` in exact stack order, applying supported modifiers and stopping
/// cleanly at the first unsupported modifier (reporting it and all subsequent modifiers).
pub fn evaluate_modifier_stack(
    object_name: &str,
    base_mesh: &MeshData,
    modifiers: &[ObjectModifier],
    scene: &SceneIR,
    ob_world: &[f32; 16],
    max_triangles: usize,
) -> StackEvalResult {
    if modifiers.is_empty() {
        return StackEvalResult {
            mesh: base_mesh.clone(),
            skipped: Vec::new(),
            applied_any: false,
            truncated: false,
        };
    }

    let mut mesh = base_mesh.clone();
    let mut applied_any = false;
    let mut truncated = false;

    for (pos_idx, m) in modifiers.iter().enumerate() {
        // Stack-wide budget: stop before a modifier whose known growth (Mirror 2^axes,
        // Solidify ~3x) would exceed the budget, and after any modifier that already did.
        let growth = match &m.spec {
            ModifierSpec::Mirror { axis_x, axis_y, axis_z, .. } => {
                1usize << (*axis_x as u32 + *axis_y as u32 + *axis_z as u32)
            }
            ModifierSpec::Solidify { .. } => 3,
            _ => 1,
        };
        if mesh.estimated_triangles().saturating_mul(growth) > max_triangles {
            truncated = true;
            break;
        }
        match &m.spec {
            ModifierSpec::Mirror {
                axis_x,
                axis_y,
                axis_z,
                bisect_x,
                bisect_y,
                bisect_z,
                flip_x,
                flip_y,
                flip_z,
                merge,
                tolerance,
                mirror_u,
                mirror_v,
                uv_offset,
                mirror_ob_matrix,
            } => {
                apply_mirror(
                    &mut mesh,
                    [*axis_x, *axis_y, *axis_z],
                    [*bisect_x, *bisect_y, *bisect_z],
                    [*flip_x, *flip_y, *flip_z],
                    *merge,
                    *tolerance,
                    *mirror_u,
                    *mirror_v,
                    *uv_offset,
                    mirror_ob_matrix.as_ref(),
                );
                applied_any = true;
            }
            ModifierSpec::Array {
                count,
                use_constant,
                constant_offset,
                use_relative,
                relative_offset,
                use_object,
                object_delta_matrix,
                uv_offset,
            } => {
                apply_array(
                    &mut mesh,
                    *count,
                    *use_constant,
                    *constant_offset,
                    *use_relative,
                    *relative_offset,
                    *use_object,
                    object_delta_matrix.as_ref(),
                    *uv_offset,
                    max_triangles,
                );
                applied_any = true;
            }
            ModifierSpec::Solidify {
                thickness,
                offset_fac,
                use_rim,
                only_rim,
                flip_normals,
                mat_offset,
                mat_offset_rim,
            } => {
                apply_solidify(
                    &mut mesh,
                    *thickness,
                    *offset_fac,
                    *use_rim,
                    *only_rim,
                    *flip_normals,
                    *mat_offset,
                    *mat_offset_rim,
                );
                applied_any = true;
            }
            ModifierSpec::Subsurf { simple, levels } => {
                apply_subsurf(&mut mesh, *simple, *levels, max_triangles);
                applied_any = true;
            }
            ModifierSpec::Bevel {
                width,
                segments,
                vertices_only,
                angle_limit_rad,
                profile,
            } => {
                apply_bevel(
                    &mut mesh,
                    *width,
                    *segments,
                    *vertices_only,
                    *angle_limit_rad,
                    *profile,
                );
                applied_any = true;
            }
            ModifierSpec::Armature { .. } => {
                // Evaluated in real time via GPU linear-blend skinning in <blend-viewer>.
                applied_any = true;
            }
            ModifierSpec::SimpleDeform {
                mode,
                axis,
                factor,
                limit,
            } => {
                apply_simple_deform(&mut mesh, *mode, *axis, *factor, *limit);
                applied_any = true;
            }
            ModifierSpec::Screw {
                axis,
                steps,
                iter,
                angle,
                screw_ofs,
            } => {
                apply_screw(&mut mesh, *axis, *steps, *iter, *angle, *screw_ofs, max_triangles);
                applied_any = true;
            }
            ModifierSpec::Wireframe {
                thickness,
                replace_original,
                mat_offset,
            } => {
                apply_wireframe(&mut mesh, *thickness, *replace_original, *mat_offset, max_triangles);
                applied_any = true;
            }
            ModifierSpec::Smooth {
                factor,
                repeat,
                axis_x,
                axis_y,
                axis_z,
            } => {
                apply_smooth(&mut mesh, *factor, *repeat, [*axis_x, *axis_y, *axis_z]);
                applied_any = true;
            }
            ModifierSpec::Cast {
                cast_type,
                factor,
                radius,
                size,
            } => {
                apply_cast(&mut mesh, *cast_type, *factor, *radius, *size);
                applied_any = true;
            }
            ModifierSpec::Displace {
                strength,
                midlevel,
                direction,
            } => {
                apply_displace(&mut mesh, *strength, *midlevel, *direction);
                applied_any = true;
            }
            ModifierSpec::EdgeSplit {
                split_angle_rad,
                use_angle,
            } => {
                if *use_angle {
                    apply_edge_split(&mut mesh, *split_angle_rad);
                }
                applied_any = true;
            }
            ModifierSpec::Triangulate => {
                apply_triangulate(&mut mesh);
                applied_any = true;
            }
            ModifierSpec::Weld { merge_dist } => {
                apply_weld(&mut mesh, *merge_dist);
                applied_any = true;
            }
            ModifierSpec::WeightedNormal => {
                // Area-weighted smooth normals are already computed in pack.rs
                applied_any = true;
            }
            ModifierSpec::Boolean {
                operation,
                target_name,
                target_rel_matrix,
            } => {
                truncated = !apply_boolean(
                    &mut mesh,
                    scene,
                    *operation,
                    target_name.as_deref(),
                    target_rel_matrix.as_ref(),
                );
                applied_any = true;
            }
            ModifierSpec::Decimate {
                ratio,
                mode,
                iterations,
                ..
            } => {
                apply_decimate(&mut mesh, *ratio, *mode, *iterations);
                applied_any = true;
            }
            ModifierSpec::Remesh {
                mode,
                voxel_size,
                octree_depth,
            } => {
                truncated = !apply_remesh(&mut mesh, *mode, *voxel_size, *octree_depth);
                applied_any = true;
            }
            ModifierSpec::Shrinkwrap {
                target_name,
                target_rel_matrix,
                offset,
                ..
            } => {
                truncated = !apply_shrinkwrap(
                    &mut mesh,
                    scene,
                    target_name.as_deref(),
                    target_rel_matrix.as_ref(),
                    *offset,
                );
                applied_any = true;
            }
            ModifierSpec::Curve {
                target_name,
                target_rel_matrix,
                deform_axis,
            } => {
                apply_curve_deform(
                    &mut mesh,
                    scene,
                    target_name.as_deref(),
                    target_rel_matrix.as_ref(),
                    *deform_axis,
                );
                applied_any = true;
            }
            ModifierSpec::Lattice {
                target_name,
                target_rel_matrix,
                strength,
            } => {
                apply_lattice_deform(
                    &mut mesh,
                    scene,
                    target_name.as_deref(),
                    target_rel_matrix.as_ref(),
                    *strength,
                );
                applied_any = true;
            }
            ModifierSpec::Skin { branch_smoothing } => {
                apply_skin(&mut mesh, *branch_smoothing);
                applied_any = true;
            }
            ModifierSpec::Hook {
                target_rel_matrix,
                center,
                falloff,
                force,
                vg_name,
                ..
            } => {
                apply_hook(
                    &mut mesh,
                    target_rel_matrix.as_ref(),
                    *center,
                    *falloff,
                    *force,
                    vg_name,
                );
                applied_any = true;
            }
            ModifierSpec::Mask {
                vg_name,
                threshold,
                invert,
            } => {
                apply_mask(&mut mesh, vg_name, *threshold, *invert);
                applied_any = true;
            }
            ModifierSpec::Build {
                start,
                length,
                reversed,
            } => {
                apply_build(&mut mesh, scene, *start, *length, *reversed);
                applied_any = true;
            }
            ModifierSpec::Wave {
                height,
                width,
                narrow,
                speed,
                time_offset,
                start_x,
                start_y,
                use_x,
                use_y,
                cyclic,
                ..
            } => {
                apply_wave(
                    &mut mesh,
                    scene,
                    *height,
                    *width,
                    *narrow,
                    *speed,
                    *time_offset,
                    *start_x,
                    *start_y,
                    *use_x,
                    *use_y,
                    *cyclic,
                );
                applied_any = true;
            }
            ModifierSpec::Multires { levels } => {
                if *levels > 0 {
                    apply_subsurf(&mut mesh, false, *levels, max_triangles);
                }
                applied_any = true;
            }
            ModifierSpec::Ocean {
                resolution,
                size,
                spatial_size,
                wave_scale,
                choppiness,
                time,
                generate_geometry,
            } => {
                apply_ocean(
                    &mut mesh,
                    *resolution,
                    *size,
                    *spatial_size,
                    *wave_scale,
                    *choppiness,
                    *time,
                    *generate_geometry,
                );
                applied_any = true;
            }
            ModifierSpec::MeshDeform { .. } | ModifierSpec::SurfaceDeform { .. } => {
                // Evaluated at rest bind pose without halting the modifier stack
                applied_any = true;
            }
            ModifierSpec::GeometryNodes { ops, output } => {
                match evaluate_geometry_nodes(&mesh, ops, *output, max_triangles) {
                    Some(out) => mesh = out,
                    None => truncated = true,
                }
                applied_any = true;
            }
            ModifierSpec::PointCacheDeform { frames, .. } => {
                apply_point_cache_deform(&mut mesh, scene, ob_world, frames);
                applied_any = true;
            }
            ModifierSpec::Unsupported { .. } => {
                // Graceful stack stop: record this modifier and all subsequent ones
                let skipped = modifiers[pos_idx..]
                    .iter()
                    .map(|sm| UnsupportedModifier {
                        object_name: object_name.to_string(),
                        modifier_name: sm.name.clone(),
                        modifier_type: sm.modifier_type.clone(),
                        stack_index: sm.stack_index,
                    })
                    .collect();
                return StackEvalResult {
                    mesh,
                    skipped,
                    applied_any,
                    truncated,
                };
            }
        }
        if truncated {
            break;
        }
    }

    StackEvalResult {
        mesh,
        skipped: Vec::new(),
        applied_any,
        truncated,
    }
}

// ============================================================================
// 1. MIRROR MODIFIER (bisect + mirror + winding flip + UV mirror + merge weld)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn apply_mirror(
    mesh: &mut MeshData,
    axes: [bool; 3],
    bisect: [bool; 3],
    flip: [bool; 3],
    merge: bool,
    tolerance: f32,
    mirror_u: bool,
    mirror_v: bool,
    uv_offset: [f32; 2],
    mirror_ob: Option<&[f32; 16]>,
) {
    for axis in 0..3 {
        if !axes[axis] {
            continue;
        }
        // Compute symmetry plane (origin + unit normal) in object local space
        let (plane_pt, plane_n) = if let Some(m) = mirror_ob {
            let p = [m[12], m[13], m[14]];
            let col = axis * 4;
            let n = normalize3([m[col], m[col + 1], m[col + 2]]);
            (p, n)
        } else {
            let mut n = [0.0f32; 3];
            n[axis] = 1.0;
            ([0.0, 0.0, 0.0], n)
        };

        if bisect[axis] {
            let keep_sign = if flip[axis] { -1.0f32 } else { 1.0f32 };
            bisect_mesh_plane(mesh, plane_pt, plane_n, keep_sign);
        }

        let orig_vcount = mesh.positions.len();
        let orig_fcount = mesh.face_count();
        if orig_vcount == 0 || orig_fcount == 0 {
            continue;
        }

        // Map each original vertex to its mirrored vertex (or itself if within merge tolerance)
        let mut mirror_map = vec![0u32; orig_vcount];
        for vi in 0..orig_vcount {
            let p = mesh.positions[vi];
            let d = dot3(sub3(p, plane_pt), plane_n);
            if merge && d.abs() <= tolerance {
                // Snap seam vertex onto mirror plane and reuse it
                mesh.positions[vi] = [
                    p[0] - plane_n[0] * d,
                    p[1] - plane_n[1] * d,
                    p[2] - plane_n[2] * d,
                ];
                mirror_map[vi] = vi as u32;
            } else {
                let mp = [
                    p[0] - 2.0 * d * plane_n[0],
                    p[1] - 2.0 * d * plane_n[1],
                    p[2] - 2.0 * d * plane_n[2],
                ];
                let new_idx = mesh.positions.len() as u32;
                mesh.positions.push(mp);
                mirror_map[vi] = new_idx;
            }
        }

        // Duplicate faces with reversed winding so outward normals stay valid
        for f in 0..orig_fcount {
            let start = mesh.face_offsets[f] as usize;
            let end = mesh.face_offsets[f + 1] as usize;
            if end <= start {
                continue;
            }
            for ci in (start..end).rev() {
                let ov = mesh.corner_verts[ci] as usize;
                mesh.corner_verts.push(mirror_map[ov]);
                if let Some(uvs) = mesh.corner_uvs.as_mut() {
                    let mut uv = uvs.get(ci).copied().unwrap_or([0.0, 0.0]);
                    if mirror_u {
                        uv[0] = 1.0 - uv[0] + uv_offset[0];
                    }
                    if mirror_v {
                        uv[1] = 1.0 - uv[1] + uv_offset[1];
                    }
                    uvs.push(uv);
                }
            }
            mesh.face_offsets.push(mesh.corner_verts.len() as u32);
            mesh.face_sharp.push(mesh.face_sharp[f]);
            mesh.face_material_indices.push(mesh.face_material_indices[f]);
        }
    }
}

/// Sutherland–Hodgman polygon clip keeping the half-space `dot(p - plane_pt, plane_n) * keep_sign >= 0`.
fn bisect_mesh_plane(mesh: &mut MeshData, plane_pt: [f32; 3], plane_n: [f32; 3], keep_sign: f32) {
    let fcount = mesh.face_count();
    let has_uvs = mesh.corner_uvs.is_some();

    let mut new_offsets = Vec::with_capacity(fcount + 1);
    new_offsets.push(0u32);
    let mut new_corners = Vec::new();
    let mut new_uvs = if has_uvs { Some(Vec::new()) } else { None };
    let mut new_sharp = Vec::new();
    let mut new_mats = Vec::new();
    let mut edge_cut_cache: HashMap<(u32, u32), u32> = HashMap::new();

    for f in 0..fcount {
        let start = mesh.face_offsets[f] as usize;
        let end = mesh.face_offsets[f + 1] as usize;
        let n = end.saturating_sub(start);
        if n < 3 {
            continue;
        }
        let mut poly_v: Vec<u32> = Vec::with_capacity(n + 2);
        let mut poly_uv: Vec<[f32; 2]> = Vec::with_capacity(n + 2);

        for i in 0..n {
            let ci = start + i;
            let cj = start + ((i + 1) % n);
            let va = mesh.corner_verts[ci];
            let vb = mesh.corner_verts[cj];
            let pa = mesh.positions[va as usize];
            let pb = mesh.positions[vb as usize];
            let da = dot3(sub3(pa, plane_pt), plane_n) * keep_sign;
            let db = dot3(sub3(pb, plane_pt), plane_n) * keep_sign;
            let uva = mesh
                .corner_uvs
                .as_ref()
                .and_then(|u| u.get(ci).copied())
                .unwrap_or([0.0, 0.0]);
            let uvb = mesh
                .corner_uvs
                .as_ref()
                .and_then(|u| u.get(cj).copied())
                .unwrap_or([0.0, 0.0]);

            let in_a = da >= -1e-6;
            let in_b = db >= -1e-6;

            if in_a {
                poly_v.push(va);
                poly_uv.push(uva);
            }
            if in_a != in_b {
                let denom = da - db;
                let t = if denom.abs() > 1e-8 {
                    (da / denom).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let key = if va < vb { (va, vb) } else { (vb, va) };
                let cut_v = *edge_cut_cache.entry(key).or_insert_with(|| {
                    let p = [
                        pa[0] + (pb[0] - pa[0]) * t,
                        pa[1] + (pb[1] - pa[1]) * t,
                        pa[2] + (pb[2] - pa[2]) * t,
                    ];
                    let id = mesh.positions.len() as u32;
                    mesh.positions.push(p);
                    id
                });
                poly_v.push(cut_v);
                poly_uv.push([
                    uva[0] + (uvb[0] - uva[0]) * t,
                    uva[1] + (uvb[1] - uva[1]) * t,
                ]);
            }
        }

        if poly_v.len() >= 3 {
            new_corners.extend_from_slice(&poly_v);
            if let Some(u_out) = new_uvs.as_mut() {
                u_out.extend_from_slice(&poly_uv);
            }
            new_offsets.push(new_corners.len() as u32);
            new_sharp.push(mesh.face_sharp[f]);
            new_mats.push(mesh.face_material_indices[f]);
        }
    }

    mesh.face_offsets = new_offsets;
    mesh.corner_verts = new_corners;
    mesh.corner_uvs = new_uvs;
    mesh.face_sharp = new_sharp;
    mesh.face_material_indices = new_mats;
}

// ============================================================================
// 2. ARRAY MODIFIER (constant + relative + object offset)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn apply_array(
    mesh: &mut MeshData,
    count: usize,
    use_constant: bool,
    constant_offset: [f32; 3],
    use_relative: bool,
    relative_offset: [f32; 3],
    use_object: bool,
    object_delta: Option<&[f32; 16]>,
    uv_offset: [f32; 2],
    max_triangles: usize,
) {
    if count <= 1 || mesh.positions.is_empty() || mesh.face_count() == 0 {
        return;
    }

    let base_tris = mesh.estimated_triangles().max(1);
    let safe_count = count.min((max_triangles / base_tris).max(1)).min(256);
    if safe_count <= 1 {
        return;
    }

    // Compute local AABB extents for relative offset
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for &p in &mesh.positions {
        for i in 0..3 {
            if p[i] < bmin[i] {
                bmin[i] = p[i];
            }
            if p[i] > bmax[i] {
                bmax[i] = p[i];
            }
        }
    }
    let extent = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];

    let mut step_trans = [0.0f32; 3];
    if use_constant {
        for i in 0..3 {
            step_trans[i] += constant_offset[i];
        }
    }
    if use_relative {
        for i in 0..3 {
            step_trans[i] += relative_offset[i] * extent[i];
        }
    }

    // Build single-step matrix: step_mat = object_delta (if enabled) + linear translation
    let mut step_mat = if use_object {
        object_delta.copied().unwrap_or([
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ])
    } else {
        [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]
    };
    step_mat[12] += step_trans[0];
    step_mat[13] += step_trans[1];
    step_mat[14] += step_trans[2];

    let orig_vcount = mesh.positions.len();
    let orig_fcount = mesh.face_count();
    let orig_corners = mesh.corner_verts.clone();
    let orig_offsets = mesh.face_offsets.clone();
    let orig_uvs = mesh.corner_uvs.clone();
    let orig_sharp = mesh.face_sharp.clone();
    let orig_mats = mesh.face_material_indices.clone();

    let mut cur_mat = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];

    for step in 1..safe_count {
        cur_mat = crate::math::mat4_mul(&step_mat, &cur_mat);
        let v_base = mesh.positions.len() as u32;
        for vi in 0..orig_vcount {
            mesh.positions
                .push(mat4_transform_point(&cur_mat, mesh.positions[vi]));
        }

        let du = uv_offset[0] * (step as f32);
        let dv = uv_offset[1] * (step as f32);
        for f in 0..orig_fcount {
            let s = orig_offsets[f] as usize;
            let e = orig_offsets[f + 1] as usize;
            for ci in s..e {
                mesh.corner_verts.push(v_base + orig_corners[ci]);
                if let (Some(out_uvs), Some(src_uvs)) = (mesh.corner_uvs.as_mut(), orig_uvs.as_ref())
                {
                    let uv = src_uvs.get(ci).copied().unwrap_or([0.0, 0.0]);
                    out_uvs.push([uv[0] + du, uv[1] + dv]);
                }
            }
            mesh.face_offsets.push(mesh.corner_verts.len() as u32);
            mesh.face_sharp.push(orig_sharp[f]);
            mesh.face_material_indices.push(orig_mats[f]);
        }
    }
}

// ============================================================================
// 3. SOLIDIFY MODIFIER (shell extrusion + rim bridging)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn apply_solidify(
    mesh: &mut MeshData,
    thickness: f32,
    offset_fac: f32,
    use_rim: bool,
    only_rim: bool,
    flip_normals: bool,
    mat_offset: i16,
    mat_offset_rim: i16,
) {
    let orig_vcount = mesh.positions.len();
    let orig_fcount = mesh.face_count();
    if orig_vcount == 0 || orig_fcount == 0 || thickness.abs() < 1e-7 {
        return;
    }

    // 1. Compute area-weighted vertex normals in Blender local Z-up space
    let mut v_normals = vec![[0.0f32; 3]; orig_vcount];
    let mut poly_pts = Vec::with_capacity(8);
    let mut directed_edges: HashMap<(u32, u32), (usize, usize, u16)> = HashMap::new();

    for f in 0..orig_fcount {
        let s = mesh.face_offsets[f] as usize;
        let e = mesh.face_offsets[f + 1] as usize;
        let n = e.saturating_sub(s);
        if n < 3 {
            continue;
        }
        poly_pts.clear();
        for &vi in &mesh.corner_verts[s..e] {
            poly_pts.push(mesh.positions[vi as usize]);
        }
        let fn_raw = newell_normal(&poly_pts);
        for &vi in &mesh.corner_verts[s..e] {
            v_normals[vi as usize] = add3(v_normals[vi as usize], fn_raw);
        }
        for i in 0..n {
            let a = mesh.corner_verts[s + i];
            let b = mesh.corner_verts[s + ((i + 1) % n)];
            directed_edges.insert((a, b), (s + i, s + ((i + 1) % n), mesh.face_material_indices[f]));
        }
    }
    for vn in &mut v_normals {
        *vn = normalize3(*vn);
    }

    // Blender Solidify offset formula:
    //   outer_ofs = thickness * (offset_fac + 1) * 0.5
    //   inner_ofs = thickness * (offset_fac - 1) * 0.5
    // So when offset_fac == -1.0 (default), outer stays at 0 and inner moves inward by -thickness.
    let outer_ofs = thickness * (offset_fac + 1.0) * 0.5;
    let inner_ofs = thickness * (offset_fac - 1.0) * 0.5;

    let orig_positions = mesh.positions.clone();
    let orig_offsets = mesh.face_offsets.clone();
    let orig_corners = mesh.corner_verts.clone();
    let orig_uvs = mesh.corner_uvs.clone();
    let orig_sharp = mesh.face_sharp.clone();
    let orig_mats = mesh.face_material_indices.clone();

    // Update outer shell vertex positions and append inner shell vertices
    for vi in 0..orig_vcount {
        let p = orig_positions[vi];
        let n = v_normals[vi];
        mesh.positions[vi] = [
            p[0] + n[0] * outer_ofs,
            p[1] + n[1] * outer_ofs,
            p[2] + n[2] * outer_ofs,
        ];
    }
    let inner_base = orig_vcount as u32;
    for vi in 0..orig_vcount {
        let p = orig_positions[vi];
        let n = v_normals[vi];
        mesh.positions.push([
            p[0] + n[0] * inner_ofs,
            p[1] + n[1] * inner_ofs,
            p[2] + n[2] * inner_ofs,
        ]);
    }

    let mat_max = mesh.materials.len().saturating_sub(1) as i32;
    let offset_slot = |base: u16, delta: i16| -> u16 {
        ((base as i32) + (delta as i32)).clamp(0, mat_max.max(0)) as u16
    };

    mesh.face_offsets.clear();
    mesh.face_offsets.push(0);
    mesh.corner_verts.clear();
    if let Some(u) = mesh.corner_uvs.as_mut() {
        u.clear();
    }
    mesh.face_sharp.clear();
    mesh.face_material_indices.clear();

    let invert_shell = (thickness < 0.0) ^ flip_normals;

    // Emit outer + inner shell faces unless `only_rim` is requested
    if !only_rim {
        for f in 0..orig_fcount {
            let s = orig_offsets[f] as usize;
            let e = orig_offsets[f + 1] as usize;
            // Outer shell
            if !invert_shell {
                for ci in s..e {
                    mesh.corner_verts.push(orig_corners[ci]);
                    push_uv(&mut mesh.corner_uvs, &orig_uvs, ci);
                }
            } else {
                for ci in (s..e).rev() {
                    mesh.corner_verts.push(orig_corners[ci]);
                    push_uv(&mut mesh.corner_uvs, &orig_uvs, ci);
                }
            }
            mesh.face_offsets.push(mesh.corner_verts.len() as u32);
            mesh.face_sharp.push(orig_sharp[f]);
            mesh.face_material_indices.push(orig_mats[f]);

            // Inner shell (opposite winding)
            if !invert_shell {
                for ci in (s..e).rev() {
                    mesh.corner_verts.push(inner_base + orig_corners[ci]);
                    push_uv(&mut mesh.corner_uvs, &orig_uvs, ci);
                }
            } else {
                for ci in s..e {
                    mesh.corner_verts.push(inner_base + orig_corners[ci]);
                    push_uv(&mut mesh.corner_uvs, &orig_uvs, ci);
                }
            }
            mesh.face_offsets.push(mesh.corner_verts.len() as u32);
            mesh.face_sharp.push(orig_sharp[f]);
            mesh.face_material_indices
                .push(offset_slot(orig_mats[f], mat_offset));
        }
    }

    // Bridge open boundary edges (a -> b with no twin b -> a) with rim quads
    if use_rim {
        let mut boundary: Vec<((u32, u32), (usize, usize, u16))> = directed_edges
            .iter()
            .filter(|(&(a, b), _)| !directed_edges.contains_key(&(b, a)))
            .map(|(&k, &v)| (k, v))
            .collect();
        boundary.sort_by_key(|&(k, _)| k);

        for ((a, b), (ci_a, ci_b, f_mat)) in boundary {
            let ia = inner_base + a;
            let ib = inner_base + b;
            let quad = if !invert_shell {
                [b, a, ia, ib]
            } else {
                [a, b, ib, ia]
            };
            let uvs_c = if !invert_shell {
                [ci_b, ci_a, ci_a, ci_b]
            } else {
                [ci_a, ci_b, ci_b, ci_a]
            };
            mesh.corner_verts.extend_from_slice(&quad);
            for ci in uvs_c {
                push_uv(&mut mesh.corner_uvs, &orig_uvs, ci);
            }
            mesh.face_offsets.push(mesh.corner_verts.len() as u32);
            mesh.face_sharp.push(true);
            mesh.face_material_indices
                .push(offset_slot(f_mat, mat_offset_rim));
        }
    }
}

fn push_uv(dst: &mut Option<Vec<[f32; 2]>>, src: &Option<Vec<[f32; 2]>>, ci: usize) {
    if let (Some(d), Some(s)) = (dst.as_mut(), src.as_ref()) {
        d.push(s.get(ci).copied().unwrap_or([0.0, 0.0]));
    }
}

// ============================================================================
// 4. SUBSURF MODIFIER (Catmull-Clark & Simple subdivision)
// ============================================================================

pub fn apply_subsurf(mesh: &mut MeshData, simple: bool, levels: u8, max_triangles: usize) {
    let iters = levels.min(4);
    let mut ran = false;
    for _ in 0..iters {
        let fcount = mesh.face_count();
        if fcount == 0 || mesh.positions.is_empty() {
            return;
        }
        let est_next_tris = mesh.corner_verts.len() * 2;
        if est_next_tris > max_triangles {
            break;
        }
        subdivide_once(mesh, simple);
        ran = true;
    }
    if ran && !simple {
        project_catmull_clark_limit_surface(mesh);
    }
}

/// Projects interior quad-mesh vertices onto the exact Catmull-Clark limit surface
/// (`P_inf = (n^2 * P + 4 * sum(E_nbr) + sum(F_opp)) / (n * (n + 5))`), matching Blender's
/// default OpenSubdiv `use_limit_surface = True`.
fn project_catmull_clark_limit_surface(mesh: &mut MeshData) {
    let vcount = mesh.positions.len();
    let fcount = mesh.face_count();
    let mut edge_count: HashMap<(u32, u32), u32> = HashMap::new();
    let mut edge_sum = vec![[0.0f32; 3]; vcount];
    let mut opp_sum = vec![[0.0f32; 3]; vcount];
    let mut valence = vec![0u32; vcount];

    for f in 0..fcount {
        let s = mesh.face_offsets[f] as usize;
        let e = mesh.face_offsets[f + 1] as usize;
        if e - s != 4 {
            continue;
        }
        let q = [
            mesh.corner_verts[s] as usize,
            mesh.corner_verts[s + 1] as usize,
            mesh.corner_verts[s + 2] as usize,
            mesh.corner_verts[s + 3] as usize,
        ];
        for i in 0..4 {
            let a = q[i];
            let b = q[(i + 1) % 4];
            let opp = q[(i + 2) % 4];
            *edge_count.entry(edge_key(a as u32, b as u32)).or_insert(0) += 1;
            edge_sum[a] = add3(edge_sum[a], mesh.positions[b]);
            opp_sum[a] = add3(opp_sum[a], mesh.positions[opp]);
            valence[a] += 1;
        }
    }

    let mut is_boundary = vec![false; vcount];
    for (&(a, b), &cnt) in &edge_count {
        if cnt != 2 {
            is_boundary[a as usize] = true;
            is_boundary[b as usize] = true;
        }
    }

    let orig = mesh.positions.clone();
    for vi in 0..vcount {
        if is_boundary[vi] || valence[vi] < 3 {
            continue;
        }
        let n = valence[vi] as f32;
        let denom = n * (n + 5.0);
        let p = orig[vi];
        mesh.positions[vi] = [
            (n * n * p[0] + 4.0 * edge_sum[vi][0] + opp_sum[vi][0]) / denom,
            (n * n * p[1] + 4.0 * edge_sum[vi][1] + opp_sum[vi][1]) / denom,
            (n * n * p[2] + 4.0 * edge_sum[vi][2] + opp_sum[vi][2]) / denom,
        ];
    }
}

fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

fn subdivide_once(mesh: &mut MeshData, simple: bool) {
    let vcount = mesh.positions.len();
    let fcount = mesh.face_count();

    // 1. Face points (average of face vertices)
    let mut face_pts = vec![[0.0f32; 3]; fcount];
    let mut face_uvs = if mesh.corner_uvs.is_some() {
        Some(vec![[0.0f32; 2]; fcount])
    } else {
        None
    };

    // Edge -> adjacent face indices
    let mut edge_faces: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    // Vertex -> adjacent face indices & incident edges
    let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); vcount];
    let mut vert_edges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); vcount];

    for f in 0..fcount {
        let s = mesh.face_offsets[f] as usize;
        let e = mesh.face_offsets[f + 1] as usize;
        let n = e.saturating_sub(s);
        if n < 3 {
            continue;
        }
        let mut sum = [0.0f32; 3];
        let mut uv_sum = [0.0f32; 2];
        for ci in s..e {
            let vi = mesh.corner_verts[ci] as usize;
            let p = mesh.positions[vi];
            sum[0] += p[0];
            sum[1] += p[1];
            sum[2] += p[2];
            vert_faces[vi].push(f);
            if let Some(uvs) = mesh.corner_uvs.as_ref() {
                let u = uvs.get(ci).copied().unwrap_or([0.0, 0.0]);
                uv_sum[0] += u[0];
                uv_sum[1] += u[1];
            }
        }
        let inv_n = 1.0 / (n as f32);
        face_pts[f] = [sum[0] * inv_n, sum[1] * inv_n, sum[2] * inv_n];
        if let Some(fuv) = face_uvs.as_mut() {
            fuv[f] = [uv_sum[0] * inv_n, uv_sum[1] * inv_n];
        }

        for i in 0..n {
            let a = mesh.corner_verts[s + i];
            let b = mesh.corner_verts[s + ((i + 1) % n)];
            let k = edge_key(a, b);
            edge_faces.entry(k).or_default().push(f);
        }
    }

    for (&k, _) in &edge_faces {
        vert_edges[k.0 as usize].push(k);
        vert_edges[k.1 as usize].push(k);
    }

    // 2. Build new vertex array: [updated original verts | face points | edge points]
    let mut new_positions = Vec::with_capacity(vcount + fcount + edge_faces.len());

    // 2a. Updated original vertices
    for vi in 0..vcount {
        let p = mesh.positions[vi];
        if simple || vert_faces[vi].is_empty() {
            new_positions.push(p);
            continue;
        }

        // Check boundary edges incident to vi
        let boundary_neighbors: Vec<u32> = vert_edges[vi]
            .iter()
            .filter(|k| edge_faces.get(k).map(|fs| fs.len()).unwrap_or(0) == 1)
            .map(|&(a, b)| if a as usize == vi { b } else { a })
            .collect();

        if boundary_neighbors.len() >= 2 {
            // Standard Catmull-Clark boundary vertex rule: (3/4)P + (1/8)(N0 + N1)
            if boundary_neighbors.len() == 2 {
                let p0 = mesh.positions[boundary_neighbors[0] as usize];
                let p1 = mesh.positions[boundary_neighbors[1] as usize];
                new_positions.push([
                    0.75 * p[0] + 0.125 * (p0[0] + p1[0]),
                    0.75 * p[1] + 0.125 * (p0[1] + p1[1]),
                    0.75 * p[2] + 0.125 * (p0[2] + p1[2]),
                ]);
            } else {
                // Corner with >2 boundary edges stays pinned
                new_positions.push(p);
            }
        } else {
            let nf = vert_faces[vi].len() as f32;
            let ne = vert_edges[vi].len() as f32;
            if ne < 3.0 {
                new_positions.push(p);
                continue;
            }
            // Average of adjacent face points F
            let mut f_avg = [0.0f32; 3];
            for &fi in &vert_faces[vi] {
                f_avg = add3(f_avg, face_pts[fi]);
            }
            f_avg = [f_avg[0] / nf, f_avg[1] / nf, f_avg[2] / nf];

            // Average of midpoints of incident edges R
            let mut r_avg = [0.0f32; 3];
            for &(a, b) in &vert_edges[vi] {
                let pa = mesh.positions[a as usize];
                let pb = mesh.positions[b as usize];
                r_avg[0] += 0.5 * (pa[0] + pb[0]);
                r_avg[1] += 0.5 * (pa[1] + pb[1]);
                r_avg[2] += 0.5 * (pa[2] + pb[2]);
            }
            r_avg = [r_avg[0] / ne, r_avg[1] / ne, r_avg[2] / ne];

            // Catmull-Clark interior formula: (F + 2R + (n - 3)P) / n
            let n = ne;
            new_positions.push([
                (f_avg[0] + 2.0 * r_avg[0] + (n - 3.0) * p[0]) / n,
                (f_avg[1] + 2.0 * r_avg[1] + (n - 3.0) * p[1]) / n,
                (f_avg[2] + 2.0 * r_avg[2] + (n - 3.0) * p[2]) / n,
            ]);
        }
    }

    // 2b. Face points
    let face_pt_base = new_positions.len() as u32;
    new_positions.extend_from_slice(&face_pts);

    // 2c. Edge points
    let mut edge_pt_idx: HashMap<(u32, u32), u32> = HashMap::with_capacity(edge_faces.len());
    for (k, adj_faces) in &edge_faces {
        let pa = mesh.positions[k.0 as usize];
        let pb = mesh.positions[k.1 as usize];
        let ep = if simple || adj_faces.len() != 2 {
            [
                0.5 * (pa[0] + pb[0]),
                0.5 * (pa[1] + pb[1]),
                0.5 * (pa[2] + pb[2]),
            ]
        } else {
            let f0 = face_pts[adj_faces[0]];
            let f1 = face_pts[adj_faces[1]];
            [
                0.25 * (pa[0] + pb[0] + f0[0] + f1[0]),
                0.25 * (pa[1] + pb[1] + f0[1] + f1[1]),
                0.25 * (pa[2] + pb[2] + f0[2] + f1[2]),
            ]
        };
        let idx = new_positions.len() as u32;
        new_positions.push(ep);
        edge_pt_idx.insert(*k, idx);
    }

    // 3. Emit 1 quad per original face corner: [v_curr, edge(curr, next), face_pt, edge(prev, curr)]
    let total_quads = mesh.corner_verts.len();
    let mut new_offsets = Vec::with_capacity(total_quads + 1);
    new_offsets.push(0u32);
    let mut new_corners = Vec::with_capacity(total_quads * 4);
    let mut new_uvs = if mesh.corner_uvs.is_some() {
        Some(Vec::with_capacity(total_quads * 4))
    } else {
        None
    };
    let mut new_sharp = Vec::with_capacity(total_quads);
    let mut new_mats = Vec::with_capacity(total_quads);

    for f in 0..fcount {
        let s = mesh.face_offsets[f] as usize;
        let e = mesh.face_offsets[f + 1] as usize;
        let n = e.saturating_sub(s);
        if n < 3 {
            continue;
        }
        let fp = face_pt_base + f as u32;
        let f_uv = face_uvs.as_ref().map(|v| v[f]).unwrap_or([0.0, 0.0]);
        let sharp = mesh.face_sharp[f];
        let mat = mesh.face_material_indices[f];

        for i in 0..n {
            let prev_i = (i + n - 1) % n;
            let next_i = (i + 1) % n;
            let v_prev = mesh.corner_verts[s + prev_i];
            let v_curr = mesh.corner_verts[s + i];
            let v_next = mesh.corner_verts[s + next_i];

            let e_next = edge_pt_idx[&edge_key(v_curr, v_next)];
            let e_prev = edge_pt_idx[&edge_key(v_prev, v_curr)];

            new_corners.extend_from_slice(&[v_curr, e_next, fp, e_prev]);
            if let (Some(out_u), Some(src_u)) = (new_uvs.as_mut(), mesh.corner_uvs.as_ref()) {
                let u_prev = src_u.get(s + prev_i).copied().unwrap_or([0.0, 0.0]);
                let u_curr = src_u.get(s + i).copied().unwrap_or([0.0, 0.0]);
                let u_next = src_u.get(s + next_i).copied().unwrap_or([0.0, 0.0]);
                out_u.extend_from_slice(&[
                    u_curr,
                    [0.5 * (u_curr[0] + u_next[0]), 0.5 * (u_curr[1] + u_next[1])],
                    f_uv,
                    [0.5 * (u_prev[0] + u_curr[0]), 0.5 * (u_prev[1] + u_curr[1])],
                ]);
            }
            new_offsets.push(new_corners.len() as u32);
            new_sharp.push(sharp);
            new_mats.push(mat);
        }
    }

    mesh.positions = new_positions;
    mesh.face_offsets = new_offsets;
    mesh.corner_verts = new_corners;
    mesh.corner_uvs = new_uvs;
    mesh.face_sharp = new_sharp;
    mesh.face_material_indices = new_mats;
}

// ============================================================================
// 5. BEVEL MODIFIER (vertex bevel & multi-segment edge bevel)
// ============================================================================

pub fn apply_bevel(
    mesh: &mut MeshData,
    width: f32,
    segments: u8,
    vertices_only: bool,
    angle_limit_rad: Option<f32>,
    profile: f32,
) {
    if width <= 1e-6 || mesh.positions.is_empty() || mesh.face_count() == 0 {
        return;
    }

    if vertices_only {
        apply_vertex_bevel(mesh, width);
        return;
    }

    let fcount = mesh.face_count();
    let vcount = mesh.positions.len();
    let segs = (segments as usize).clamp(1, 8);

    // 1. Compute face normals & half-edge adjacency
    let mut face_normals = vec![[0.0f32, 0.0, 1.0]; fcount];
    // Directed half-edge (a, b) -> (face_idx, corner_pos_of_a, corner_pos_of_b)
    let mut half_edges: HashMap<(u32, u32), (usize, usize, usize)> = HashMap::new();
    // Undirected edge -> adjacent faces
    let mut edge_adj: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    let mut poly_pts = Vec::with_capacity(8);

    for f in 0..fcount {
        let s = mesh.face_offsets[f] as usize;
        let e = mesh.face_offsets[f + 1] as usize;
        let n = e.saturating_sub(s);
        if n < 3 {
            continue;
        }
        poly_pts.clear();
        for &vi in &mesh.corner_verts[s..e] {
            poly_pts.push(mesh.positions[vi as usize]);
        }
        face_normals[f] = normalize3(newell_normal(&poly_pts));
        for i in 0..n {
            let ca = s + i;
            let cb = s + ((i + 1) % n);
            let a = mesh.corner_verts[ca];
            let b = mesh.corner_verts[cb];
            half_edges.insert((a, b), (f, ca, cb));
            edge_adj.entry(edge_key(a, b)).or_default().push(f);
        }
    }

    // 2. Determine which manifold edges qualify for beveling
    let mut beveled_edges: HashMap<(u32, u32), bool> = HashMap::new();
    for (&ek, adj) in &edge_adj {
        if adj.len() != 2 {
            continue;
        }
        let pass = if let Some(limit) = angle_limit_rad {
            let d = dot3(face_normals[adj[0]], face_normals[adj[1]]).clamp(-1.0, 1.0);
            d.acos() > limit
        } else {
            true
        };
        if pass {
            beveled_edges.insert(ek, true);
        }
    }
    if beveled_edges.is_empty() {
        return;
    }

    // 3. For every face corner `ci`, compute its inset vertex position (clamped to <= 0.45 edge len)
    let mut new_positions: Vec<[f32; 3]> = Vec::new();
    let mut corner_new_v: Vec<u32> = vec![0; mesh.corner_verts.len()];
    // Map (orig_vert, face_idx) -> new inset vertex id
    let mut vf_map: HashMap<(u32, usize), u32> = HashMap::new();

    for f in 0..fcount {
        let s = mesh.face_offsets[f] as usize;
        let e = mesh.face_offsets[f + 1] as usize;
        let n = e.saturating_sub(s);
        if n < 3 {
            continue;
        }
        for i in 0..n {
            let ci = s + i;
            let v_prev = mesh.corner_verts[s + ((i + n - 1) % n)];
            let v_curr = mesh.corner_verts[ci];
            let v_next = mesh.corner_verts[s + ((i + 1) % n)];

            let p = mesh.positions[v_curr as usize];
            let e1_vec = sub3(mesh.positions[v_prev as usize], p);
            let e2_vec = sub3(mesh.positions[v_next as usize], p);
            let l1 = len3(e1_vec);
            let l2 = len3(e2_vec);

            let bev_prev = beveled_edges.contains_key(&edge_key(v_prev, v_curr));
            let bev_next = beveled_edges.contains_key(&edge_key(v_curr, v_next));

            // Move vertex inward along both incident face edges that belong to a beveled edge
            let mut offset = [0.0f32; 3];
            if bev_next && l1 > 1e-6 {
                let d = width.min(l1 * 0.45);
                offset[0] += (e1_vec[0] / l1) * d;
                offset[1] += (e1_vec[1] / l1) * d;
                offset[2] += (e1_vec[2] / l1) * d;
            }
            if bev_prev && l2 > 1e-6 {
                let d = width.min(l2 * 0.45);
                offset[0] += (e2_vec[0] / l2) * d;
                offset[1] += (e2_vec[1] / l2) * d;
                offset[2] += (e2_vec[2] / l2) * d;
            }

            let id = new_positions.len() as u32;
            new_positions.push(add3(p, offset));
            corner_new_v[ci] = id;
            vf_map.insert((v_curr, f), id);
        }
    }

    let mut new_offsets = Vec::new();
    new_offsets.push(0u32);
    let mut new_corners = Vec::new();
    let mut new_uvs = if mesh.corner_uvs.is_some() {
        Some(Vec::new())
    } else {
        None
    };
    let mut new_sharp = Vec::new();
    let mut new_mats = Vec::new();

    // 4. Emit shrunken original faces
    for f in 0..fcount {
        let s = mesh.face_offsets[f] as usize;
        let e = mesh.face_offsets[f + 1] as usize;
        if e.saturating_sub(s) < 3 {
            continue;
        }
        for ci in s..e {
            new_corners.push(corner_new_v[ci]);
            push_uv(&mut new_uvs, &mesh.corner_uvs, ci);
        }
        new_offsets.push(new_corners.len() as u32);
        new_sharp.push(mesh.face_sharp[f]);
        new_mats.push(mesh.face_material_indices[f]);
    }

    // 5. Emit beveled edge strips (with `segs` profile-curved segments)
    // Cache intermediate vertices along each (orig_vert, face_a, face_b) boundary arc so
    // corner patches share vertices cleanly with edge strips!
    let mut corner_arc_verts: HashMap<(u32, usize, usize), Vec<u32>> = HashMap::new();
    let mut sorted_edges: Vec<(u32, u32)> = beveled_edges.keys().copied().collect();
    sorted_edges.sort();

    // Profile bulge factor (0.5 = circular arc toward original sharp edge, 0.25 = flat chamfer)
    let bulge = ((profile - 0.25) / 0.25).clamp(0.0, 1.5);

    for (u, v) in sorted_edges {
        let Some(&(f_uv, _, _)) = half_edges.get(&(u, v)) else {
            continue;
        };
        let Some(&(f_vu, _, _)) = half_edges.get(&(v, u)) else {
            continue;
        };
        let Some(&u_f0) = vf_map.get(&(u, f_uv)) else {
            continue;
        };
        let Some(&v_f0) = vf_map.get(&(v, f_uv)) else {
            continue;
        };
        let Some(&u_f1) = vf_map.get(&(u, f_vu)) else {
            continue;
        };
        let Some(&v_f1) = vf_map.get(&(v, f_vu)) else {
            continue;
        };

        // Build profile arc at vertex `u` from u_f0 -> u_f1 (curved toward orig vertex `u`)
        let arc_u = build_bevel_arc(
            u_f0,
            u_f1,
            mesh.positions[u as usize],
            segs,
            bulge,
            &mut new_positions,
        );
        let arc_v = build_bevel_arc(
            v_f0,
            v_f1,
            mesh.positions[v as usize],
            segs,
            bulge,
            &mut new_positions,
        );
        corner_arc_verts.insert((u, f_uv, f_vu), arc_u.clone());
        let mut arc_u_rev = arc_u.clone();
        arc_u_rev.reverse();
        corner_arc_verts.insert((u, f_vu, f_uv), arc_u_rev);

        corner_arc_verts.insert((v, f_uv, f_vu), arc_v.clone());
        let mut arc_v_rev = arc_v.clone();
        arc_v_rev.reverse();
        corner_arc_verts.insert((v, f_vu, f_uv), arc_v_rev);

        let mat = mesh.face_material_indices[f_uv];
        for s in 0..segs {
            // Winding: along original edge u->v on f_uv, strip connects [u_f0, v_f0] to [u_f1, v_f1]
            // Keeping outward winding matching f_uv / f_vu:
            let q = [arc_u[s + 1], arc_v[s + 1], arc_v[s], arc_u[s]];
            new_corners.extend_from_slice(&q);
            if let Some(u_out) = new_uvs.as_mut() {
                u_out.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
            }
            new_offsets.push(new_corners.len() as u32);
            new_sharp.push(segs == 1);
            new_mats.push(mat);
        }
    }

    // 6. Emit corner patches around every original vertex with >= 3 beveled incident edges
    // Walk faces around vertex `v` in cyclic order using half-edge adjacency.
    let mut vert_outgoing: Vec<Vec<(u32, usize)>> = vec![Vec::new(); vcount];
    for (&(a, b), &(f, _, _)) in &half_edges {
        vert_outgoing[a as usize].push((b, f));
    }

    for vi in 0..vcount {
        let v = vi as u32;
        if vert_outgoing[vi].len() < 3 {
            continue;
        }
        // Check if all incident faces have inset vertices
        let mut ring_faces = Vec::new();
        let start_f = vert_outgoing[vi][0].1;
        let mut cur_f = start_f;
        let mut guard = vert_outgoing[vi].len() + 2;
        while guard > 0 {
            guard -= 1;
            ring_faces.push(cur_f);
            // Find edge (prev_v -> v) in cur_f, then its twin (v -> prev_v) gives next face around v
            let s = mesh.face_offsets[cur_f] as usize;
            let e = mesh.face_offsets[cur_f + 1] as usize;
            let n = e.saturating_sub(s);
            let mut next_f = None;
            for i in 0..n {
                if mesh.corner_verts[s + i] == v {
                    let prev_v = mesh.corner_verts[s + ((i + n - 1) % n)];
                    if let Some(&(nf, _, _)) = half_edges.get(&(v, prev_v)) {
                        next_f = Some(nf);
                    }
                    break;
                }
            }
            match next_f {
                Some(nf) if nf != start_f && !ring_faces.contains(&nf) => cur_f = nf,
                _ => break,
            }
        }

        if ring_faces.len() < 3 {
            continue;
        }

        // Collect ordered boundary loop of corner patch (including intermediate arc vertices if segs > 1)
        let mut boundary_loop = Vec::new();
        let mut all_beveled = true;
        for i in 0..ring_faces.len() {
            let fa = ring_faces[i];
            let fb = ring_faces[(i + 1) % ring_faces.len()];
            if let Some(arc) = corner_arc_verts.get(&(v, fa, fb)) {
                // Append arc[0..segs] (excluding last vertex which is arc[0] of next edge)
                boundary_loop.extend_from_slice(&arc[..segs]);
            } else {
                all_beveled = false;
                break;
            }
        }
        if !all_beveled || boundary_loop.len() < 3 {
            continue;
        }

        // Check outward normal alignment against average adjacent face normal
        let mut avg_n = [0.0f32; 3];
        for &f in &ring_faces {
            avg_n = add3(avg_n, face_normals[f]);
        }
        let patch_pts: Vec<[f32; 3]> = boundary_loop
            .iter()
            .map(|&id| new_positions[id as usize])
            .collect();
        if dot3(newell_normal(&patch_pts), avg_n) < 0.0 {
            boundary_loop.reverse();
        }

        let mat = mesh.face_material_indices[ring_faces[0]];
        if segs == 1 {
            new_corners.extend_from_slice(&boundary_loop);
            if let Some(u_out) = new_uvs.as_mut() {
                for _ in 0..boundary_loop.len() {
                    u_out.push([0.5, 0.5]);
                }
            }
            new_offsets.push(new_corners.len() as u32);
            new_sharp.push(true);
            new_mats.push(mat);
        } else {
            // Smooth rounded corner dome: add a bowed center vertex pulling gently toward original corner
            let mut centroid = [0.0f32; 3];
            for &id in &boundary_loop {
                centroid = add3(centroid, new_positions[id as usize]);
            }
            let inv_k = 1.0 / (boundary_loop.len() as f32);
            centroid = [centroid[0] * inv_k, centroid[1] * inv_k, centroid[2] * inv_k];
            let orig_p = mesh.positions[vi];
            let dome_t = (0.42 * bulge).clamp(0.0, 0.65);
            let center_pt = [
                centroid[0] + (orig_p[0] - centroid[0]) * dome_t,
                centroid[1] + (orig_p[1] - centroid[1]) * dome_t,
                centroid[2] + (orig_p[2] - centroid[2]) * dome_t,
            ];
            let center_id = new_positions.len() as u32;
            new_positions.push(center_pt);

            // Emit clean quad/tri fan around center_id matching each ring_faces corner sector
            let bn = boundary_loop.len();
            if bn == ring_faces.len() * segs && segs == 2 {
                // Classic 3-quad (or k-quad) corner grid matching Blender's segments=2 corner topology!
                for sector in 0..ring_faces.len() {
                    let i0 = (sector * 2 + bn - 1) % bn;
                    let i1 = sector * 2;
                    let i2 = (sector * 2 + 1) % bn;
                    new_corners.extend_from_slice(&[
                        boundary_loop[i0],
                        boundary_loop[i1],
                        boundary_loop[i2],
                        center_id,
                    ]);
                    if let Some(u_out) = new_uvs.as_mut() {
                        u_out.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 0.5]]);
                    }
                    new_offsets.push(new_corners.len() as u32);
                    new_sharp.push(false);
                    new_mats.push(mat);
                }
            } else {
                for i in 0..bn {
                    let a = boundary_loop[i];
                    let b = boundary_loop[(i + 1) % bn];
                    new_corners.extend_from_slice(&[a, b, center_id]);
                    if let Some(u_out) = new_uvs.as_mut() {
                        u_out.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [0.5, 0.5]]);
                    }
                    new_offsets.push(new_corners.len() as u32);
                    new_sharp.push(false);
                    new_mats.push(mat);
                }
            }
        }
    }

    mesh.positions = new_positions;
    mesh.face_offsets = new_offsets;
    mesh.corner_verts = new_corners;
    mesh.corner_uvs = new_uvs;
    mesh.face_sharp = new_sharp;
    mesh.face_material_indices = new_mats;
}

/// Builds a quadratic Bezier profile arc from `v0` to `v1` bowed toward `corner_p`.
fn build_bevel_arc(
    v0: u32,
    v1: u32,
    corner_p: [f32; 3],
    segs: usize,
    bulge: f32,
    positions: &mut Vec<[f32; 3]>,
) -> Vec<u32> {
    let mut arc = Vec::with_capacity(segs + 1);
    arc.push(v0);
    if segs > 1 {
        let p0 = positions[v0 as usize];
        let p1 = positions[v1 as usize];
        let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2])];
        let ctrl = [
            mid[0] + (corner_p[0] - mid[0]) * bulge,
            mid[1] + (corner_p[1] - mid[1]) * bulge,
            mid[2] + (corner_p[2] - mid[2]) * bulge,
        ];
        for s in 1..segs {
            let t = s as f32 / segs as f32;
            let u = 1.0 - t;
            let pt = [
                u * u * p0[0] + 2.0 * u * t * ctrl[0] + t * t * p1[0],
                u * u * p0[1] + 2.0 * u * t * ctrl[1] + t * t * p1[1],
                u * u * p0[2] + 2.0 * u * t * ctrl[2] + t * t * p1[2],
            ];
            let id = positions.len() as u32;
            positions.push(pt);
            arc.push(id);
        }
    }
    arc.push(v1);
    arc
}

/// Vertex-only bevel: truncates every vertex along each incident edge by `width`.
fn apply_vertex_bevel(mesh: &mut MeshData, width: f32) {
    let fcount = mesh.face_count();
    let mut new_positions = Vec::new();
    let mut edge_vert: HashMap<(u32, u32), u32> = HashMap::new();
    let mut corner_map: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();

    let mut get_split = |a: u32, b: u32, positions: &[[f32; 3]], out_pos: &mut Vec<[f32; 3]>| -> u32 {
        *edge_vert.entry((a, b)).or_insert_with(|| {
            let pa = positions[a as usize];
            let pb = positions[b as usize];
            let d = sub3(pb, pa);
            let l = len3(d);
            let t = if l > 1e-6 {
                (width / l).min(0.45)
            } else {
                0.0
            };
            let id = out_pos.len() as u32;
            out_pos.push([pa[0] + d[0] * t, pa[1] + d[1] * t, pa[2] + d[2] * t]);
            id
        })
    };

    let mut new_offsets = vec![0u32];
    let mut new_corners = Vec::new();
    let mut new_sharp = Vec::new();
    let mut new_mats = Vec::new();

    for f in 0..fcount {
        let s = mesh.face_offsets[f] as usize;
        let e = mesh.face_offsets[f + 1] as usize;
        let n = e.saturating_sub(s);
        if n < 3 {
            continue;
        }
        for i in 0..n {
            let v_prev = mesh.corner_verts[s + ((i + n - 1) % n)];
            let v_curr = mesh.corner_verts[s + i];
            let v_next = mesh.corner_verts[s + ((i + 1) % n)];
            let s_in = get_split(v_curr, v_prev, &mesh.positions, &mut new_positions);
            let s_out = get_split(v_curr, v_next, &mesh.positions, &mut new_positions);
            new_corners.push(s_in);
            new_corners.push(s_out);
            corner_map.entry(v_curr).or_default().push((s_out, s_in));
        }
        new_offsets.push(new_corners.len() as u32);
        new_sharp.push(mesh.face_sharp[f]);
        new_mats.push(mesh.face_material_indices[f]);
    }

    // Close vertex truncation polygons
    for (_v, pairs) in corner_map {
        if pairs.len() < 3 {
            continue;
        }
        let mut chain = vec![pairs[0].0, pairs[0].1];
        for _ in 0..pairs.len() {
            let last = *chain.last().unwrap();
            if let Some(&(a, b)) = pairs.iter().find(|&&(a, b)| a == last && b != chain[0]) {
                let _ = a;
                chain.push(b);
            } else {
                break;
            }
        }
        if chain.len() >= 3 {
            new_corners.extend_from_slice(&chain);
            new_offsets.push(new_corners.len() as u32);
            new_sharp.push(true);
            new_mats.push(0);
        }
    }

    mesh.positions = new_positions;
    mesh.face_offsets = new_offsets;
    mesh.corner_verts = new_corners;
    mesh.corner_uvs = None;
    mesh.face_sharp = new_sharp;
    mesh.face_material_indices = new_mats;
}

// ============================================================================
// 6. SIMPLE DEFORM (Twist / Bend / Taper / Stretch)
// ============================================================================

fn apply_simple_deform(mesh: &mut MeshData, mode: u8, axis: u8, factor: f32, limit: [f32; 2]) {
    if mesh.positions.is_empty() || factor.abs() < 1e-6 {
        return;
    }
    let ax = (axis as usize).min(2);
    let u_ax = (ax + 1) % 3;
    let v_ax = (ax + 2) % 3;

    let mut min_a = f32::INFINITY;
    let mut max_a = f32::NEG_INFINITY;
    for p in &mesh.positions {
        min_a = min_a.min(p[ax]);
        max_a = max_a.max(p[ax]);
    }
    let span = (max_a - min_a).max(1e-5);
    let lo = min_a + limit[0].clamp(0.0, 1.0) * span;
    let hi = min_a + limit[1].clamp(0.0, 1.0) * span;
    let lim_span = (hi - lo).max(1e-5);

    for p in &mut mesh.positions {
        let a_clamped = p[ax].clamp(lo, hi);
        // Normalized coordinate in [-0.5, 0.5] across active limit range
        let norm = (a_clamped - lo) / lim_span - 0.5;
        let u = p[u_ax];
        let v = p[v_ax];
        match mode {
            1 => {
                // TWIST: rotate (u, v) around axis by angle = factor * norm
                let theta = factor * norm;
                let (s, c) = theta.sin_cos();
                p[u_ax] = u * c - v * s;
                p[v_ax] = u * s + v * c;
            }
            2 => {
                // BEND: bend along u_ax around ax
                let theta = factor * norm;
                let r = lim_span / factor;
                let (s, c) = theta.sin_cos();
                let rad = r - u;
                p[u_ax] = r - rad * c;
                p[ax] = lo + 0.5 * lim_span + rad * s;
            }
            3 => {
                // TAPER: linearly scale (u, v) by (1 + factor * norm)
                let sc = (1.0 + factor * norm).max(0.0);
                p[u_ax] = u * sc;
                p[v_ax] = v * sc;
            }
            4 => {
                // STRETCH: parabolic stretch along axis, inverse squash perpendicular
                let sc = 1.0 + factor * (norm * norm - 0.25);
                p[ax] = lo + 0.5 * lim_span + (p[ax] - (lo + 0.5 * lim_span)) * (1.0 + factor);
                p[u_ax] = u * sc;
                p[v_ax] = v * sc;
            }
            _ => {}
        }
    }
}

// ============================================================================
// 7. SCREW (Lathe Revolution)
// ============================================================================

fn apply_screw(
    mesh: &mut MeshData,
    axis: u8,
    steps: usize,
    iter: usize,
    angle: f32,
    screw_ofs: f32,
    max_triangles: usize,
) {
    if mesh.positions.is_empty() {
        return;
    }
    // Collect edges from either loose profile edges or existing face boundaries
    let mut profile_edges: Vec<[u32; 2]> = mesh.edges.clone();
    if profile_edges.is_empty() && mesh.face_count() > 0 {
        for f in 0..mesh.face_count() {
            let s = mesh.face_offsets[f] as usize;
            let e = mesh.face_offsets[f + 1] as usize;
            let c = &mesh.corner_verts[s..e];
            for i in 0..c.len() {
                profile_edges.push([c[i], c[(i + 1) % c.len()]]);
            }
        }
    }
    if profile_edges.is_empty() {
        return;
    }

    let total_steps = (steps * iter).clamp(3, 256);
    let closed_full = (angle.abs() - std::f32::consts::TAU).abs() < 1e-3 && screw_ofs.abs() < 1e-5 && iter == 1;
    let ring_count = if closed_full { total_steps } else { total_steps + 1 };
    if profile_edges.len() * total_steps * 2 > max_triangles {
        return;
    }

    let orig_n = mesh.positions.len();
    let ax = (axis as usize).min(2);
    let u_ax = (ax + 1) % 3;
    let v_ax = (ax + 2) % 3;

    let mut new_pos = Vec::with_capacity(orig_n * ring_count);
    for r in 0..ring_count {
        let t = r as f32 / total_steps as f32;
        let theta = angle * (iter as f32) * t;
        let dz = screw_ofs * (iter as f32) * t;
        let (s, c) = theta.sin_cos();
        for &p in &mesh.positions {
            let mut q = p;
            q[u_ax] = p[u_ax] * c - p[v_ax] * s;
            q[v_ax] = p[u_ax] * s + p[v_ax] * c;
            q[ax] = p[ax] + dz;
            new_pos.push(q);
        }
    }

    let mut new_offsets = vec![0u32];
    let mut new_corners = Vec::with_capacity(profile_edges.len() * total_steps * 4);
    let mut new_sharp = Vec::with_capacity(profile_edges.len() * total_steps);
    let mut new_mats = Vec::with_capacity(profile_edges.len() * total_steps);

    for r in 0..total_steps {
        let r_next = if closed_full { (r + 1) % ring_count } else { r + 1 };
        let b0 = (r * orig_n) as u32;
        let b1 = (r_next * orig_n) as u32;
        for &[e0, e1] in &profile_edges {
            if (e0 as usize) >= orig_n || (e1 as usize) >= orig_n {
                continue;
            }
            new_corners.extend_from_slice(&[b0 + e0, b0 + e1, b1 + e1, b1 + e0]);
            new_offsets.push(new_corners.len() as u32);
            new_sharp.push(false);
            new_mats.push(0);
        }
    }

    mesh.positions = new_pos;
    mesh.face_offsets = new_offsets;
    mesh.corner_verts = new_corners;
    mesh.corner_uvs = None;
    mesh.corner_colors = None;
    mesh.face_sharp = new_sharp;
    mesh.face_material_indices = new_mats;
    mesh.edges.clear();
}

// ============================================================================
// 8. WIREFRAME (Solid Strut Cage along Unique Mesh Edges)
// ============================================================================

fn apply_wireframe(
    mesh: &mut MeshData,
    thickness: f32,
    replace_original: bool,
    mat_offset: i16,
    max_triangles: usize,
) {
    let fc = mesh.face_count();
    if fc == 0 {
        return;
    }
    let mut unique_edges: HashMap<(u32, u32), u16> = HashMap::new();
    for f in 0..fc {
        let s = mesh.face_offsets[f] as usize;
        let e = mesh.face_offsets[f + 1] as usize;
        let c = &mesh.corner_verts[s..e];
        let mat = mesh.face_material_indices.get(f).copied().unwrap_or(0);
        for i in 0..c.len() {
            let a = c[i];
            let b = c[(i + 1) % c.len()];
            let key = if a < b { (a, b) } else { (b, a) };
            unique_edges.entry(key).or_insert(mat);
        }
    }
    // 4 quads = 8 tris per strut
    if unique_edges.len() * 8 > max_triangles {
        return;
    }

    let r = (thickness * 0.5).max(1e-4);
    let max_mat = mesh.materials.len().saturating_sub(1) as i32;
    let mut out_pos = if replace_original { Vec::new() } else { mesh.positions.clone() };
    let mut out_offsets = if replace_original { vec![0u32] } else { mesh.face_offsets.clone() };
    let mut out_corners = if replace_original { Vec::new() } else { mesh.corner_verts.clone() };
    let mut out_sharp = if replace_original { Vec::new() } else { mesh.face_sharp.clone() };
    let mut out_mats = if replace_original { Vec::new() } else { mesh.face_material_indices.clone() };

    for (&(a, b), &base_mat) in &unique_edges {
        let Some(&pa) = mesh.positions.get(a as usize) else { continue };
        let Some(&pb) = mesh.positions.get(b as usize) else { continue };
        let d = sub3(pb, pa);
        if len3(d) < 1e-6 {
            continue;
        }
        let t = normalize3(d);
        let up = if t[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        let u = normalize3(cross3(up, t));
        let v = normalize3(cross3(t, u));
        let base = out_pos.len() as u32;
        let dirs = [
            [u[0] * r, u[1] * r, u[2] * r],
            [v[0] * r, v[1] * r, v[2] * r],
            [-u[0] * r, -u[1] * r, -u[2] * r],
            [-v[0] * r, -v[1] * r, -v[2] * r],
        ];
        for dir in &dirs {
            out_pos.push(add3(pa, *dir));
        }
        for dir in &dirs {
            out_pos.push(add3(pb, *dir));
        }
        let mat = (base_mat as i32 + mat_offset as i32).clamp(0, max_mat) as u16;
        for s in 0..4u32 {
            let sn = (s + 1) % 4;
            out_corners.extend_from_slice(&[base + s, base + sn, base + 4 + sn, base + 4 + s]);
            out_offsets.push(out_corners.len() as u32);
            out_sharp.push(true);
            out_mats.push(mat);
        }
    }

    mesh.positions = out_pos;
    mesh.face_offsets = out_offsets;
    mesh.corner_verts = out_corners;
    mesh.corner_uvs = None;
    mesh.corner_colors = None;
    mesh.face_sharp = out_sharp;
    mesh.face_material_indices = out_mats;
}

// ============================================================================
// 9. SMOOTH (Iterative Laplacian Smoothing)
// ============================================================================

fn apply_smooth(mesh: &mut MeshData, factor: f32, repeat: usize, axes: [bool; 3]) {
    let n = mesh.positions.len();
    if n == 0 || repeat == 0 || factor.abs() < 1e-6 {
        return;
    }
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for f in 0..mesh.face_count() {
        let s = mesh.face_offsets[f] as usize;
        let e = mesh.face_offsets[f + 1] as usize;
        let c = &mesh.corner_verts[s..e];
        for i in 0..c.len() {
            let a = c[i] as usize;
            let b = c[(i + 1) % c.len()] as usize;
            if a < n && b < n {
                adj[a].push(b as u32);
                adj[b].push(a as u32);
            }
        }
    }
    for _ in 0..repeat {
        let prev = mesh.positions.clone();
        for i in 0..n {
            if adj[i].is_empty() {
                continue;
            }
            let mut avg = [0.0f32; 3];
            for &nb in &adj[i] {
                let p = prev[nb as usize];
                avg[0] += p[0];
                avg[1] += p[1];
                avg[2] += p[2];
            }
            let inv = 1.0 / adj[i].len() as f32;
            for k in 0..3 {
                if axes[k] {
                    mesh.positions[i][k] = prev[i][k] + (avg[k] * inv - prev[i][k]) * factor;
                }
            }
        }
    }
}

// ============================================================================
// 10. CAST (Sphere / Cylinder / Cuboid Projection)
// ============================================================================

fn apply_cast(mesh: &mut MeshData, cast_type: u8, factor: f32, radius: f32, size: f32) {
    if mesh.positions.is_empty() || factor.abs() < 1e-6 {
        return;
    }
    let target_r = if size > 1e-5 {
        size
    } else {
        let mut mean = 0.0f32;
        for &p in &mesh.positions {
            mean += len3(p);
        }
        (mean / mesh.positions.len() as f32).max(0.1)
    };
    for p in &mut mesh.positions {
        let d = len3(*p);
        if radius > 0.0 && d > radius {
            continue;
        }
        let target = match cast_type {
            1 => {
                // Cylinder (XY radius = target_r, keep Z)
                let xy = (p[0] * p[0] + p[1] * p[1]).sqrt().max(1e-6);
                [p[0] / xy * target_r, p[1] / xy * target_r, p[2]]
            }
            2 => {
                // Cuboid
                let m = p[0].abs().max(p[1].abs()).max(p[2].abs()).max(1e-6);
                [p[0] / m * target_r, p[1] / m * target_r, p[2] / m * target_r]
            }
            _ => {
                // Sphere
                let inv = target_r / d.max(1e-6);
                [p[0] * inv, p[1] * inv, p[2] * inv]
            }
        };
        for k in 0..3 {
            p[k] += (target[k] - p[k]) * factor;
        }
    }
}

// ============================================================================
// 11. DISPLACE (Along Normal / X / Y / Z)
// ============================================================================

fn apply_displace(mesh: &mut MeshData, strength: f32, midlevel: f32, direction: i32) {
    let delta = strength * (1.0 - midlevel);
    if mesh.positions.is_empty() || delta.abs() < 1e-6 {
        return;
    }
    match direction {
        0 => { for p in &mut mesh.positions { p[0] += delta; } }
        1 => { for p in &mut mesh.positions { p[1] += delta; } }
        2 => { for p in &mut mesh.positions { p[2] += delta; } }
        _ => {
            // Normal direction
            let mut vnorm = vec![[0.0f32; 3]; mesh.positions.len()];
            for f in 0..mesh.face_count() {
                let s = mesh.face_offsets[f] as usize;
                let e = mesh.face_offsets[f + 1] as usize;
                let pts: Vec<[f32; 3]> = mesh.corner_verts[s..e]
                    .iter()
                    .filter_map(|&vi| mesh.positions.get(vi as usize).copied())
                    .collect();
                if pts.len() < 3 { continue; }
                let n = normalize3(crate::math::newell_normal(&pts));
                for &vi in &mesh.corner_verts[s..e] {
                    if let Some(vn) = vnorm.get_mut(vi as usize) {
                        *vn = add3(*vn, n);
                    }
                }
            }
            for (p, vn) in mesh.positions.iter_mut().zip(vnorm.into_iter()) {
                let n = normalize3(vn);
                p[0] += n[0] * delta;
                p[1] += n[1] * delta;
                p[2] += n[2] * delta;
            }
        }
    }
}

// ============================================================================
// 12. EDGE SPLIT (Mark Faces Sharp Above Angle Threshold)
// ============================================================================

fn apply_edge_split(mesh: &mut MeshData, split_angle_rad: f32) {
    let fc = mesh.face_count();
    if fc == 0 { return; }
    let cos_thresh = split_angle_rad.cos();
    let mut fnorms = vec![[0.0f32, 0.0, 1.0]; fc];
    let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for f in 0..fc {
        let s = mesh.face_offsets[f] as usize;
        let e = mesh.face_offsets[f + 1] as usize;
        let c = &mesh.corner_verts[s..e];
        let pts: Vec<[f32; 3]> = c.iter().filter_map(|&vi| mesh.positions.get(vi as usize).copied()).collect();
        if pts.len() >= 3 {
            fnorms[f] = normalize3(crate::math::newell_normal(&pts));
        }
        for i in 0..c.len() {
            let a = c[i];
            let b = c[(i + 1) % c.len()];
            let key = if a < b { (a, b) } else { (b, a) };
            edge_faces.entry(key).or_default().push(f);
        }
    }
    mesh.face_sharp.resize(fc, false);
    for faces in edge_faces.values() {
        if faces.len() == 2 {
            let d = dot3(fnorms[faces[0]], fnorms[faces[1]]);
            if d < cos_thresh {
                mesh.face_sharp[faces[0]] = true;
                mesh.face_sharp[faces[1]] = true;
            }
        }
    }
}

// ============================================================================
// 13. TRIANGULATE
// ============================================================================

fn apply_triangulate(mesh: &mut MeshData) {
    let fc = mesh.face_count();
    if fc == 0 { return; }
    let mut new_offsets = vec![0u32];
    let mut new_corners = Vec::new();
    let mut new_sharp = Vec::new();
    let mut new_mats = Vec::new();
    let mut tri_buf = Vec::new();

    for f in 0..fc {
        let s = mesh.face_offsets[f] as usize;
        let e = mesh.face_offsets[f + 1] as usize;
        let c = &mesh.corner_verts[s..e];
        if c.len() < 3 { continue; }
        let sharp = mesh.face_sharp.get(f).copied().unwrap_or(false);
        let mat = mesh.face_material_indices.get(f).copied().unwrap_or(0);
        if c.len() == 3 {
            new_corners.extend_from_slice(c);
            new_offsets.push(new_corners.len() as u32);
            new_sharp.push(sharp);
            new_mats.push(mat);
        } else {
            let pts: Vec<[f32; 3]> = c.iter().filter_map(|&vi| mesh.positions.get(vi as usize).copied()).collect();
            if pts.len() != c.len() { continue; }
            tri_buf.clear();
            crate::triangulate::triangulate_polygon(&pts, &mut tri_buf);
            for &[i0, i1, i2] in &tri_buf {
                new_corners.extend_from_slice(&[c[i0], c[i1], c[i2]]);
                new_offsets.push(new_corners.len() as u32);
                new_sharp.push(sharp);
                new_mats.push(mat);
            }
        }
    }
    mesh.face_offsets = new_offsets;
    mesh.corner_verts = new_corners;
    mesh.corner_uvs = None;
    mesh.corner_colors = None;
    mesh.face_sharp = new_sharp;
    mesh.face_material_indices = new_mats;
}

// ============================================================================
// 14. WELD (Spatial Vertex Merge)
// ============================================================================

fn apply_weld(mesh: &mut MeshData, merge_dist: f32) {
    if mesh.positions.is_empty() || merge_dist <= 0.0 {
        return;
    }
    let inv = 1.0 / merge_dist.max(1e-6);
    let mut grid: HashMap<(i32, i32, i32), u32> = HashMap::new();
    let mut remap: Vec<u32> = Vec::with_capacity(mesh.positions.len());
    let mut new_pos: Vec<[f32; 3]> = Vec::new();
    for &p in &mesh.positions {
        let key = (
            (p[0] * inv).round() as i32,
            (p[1] * inv).round() as i32,
            (p[2] * inv).round() as i32,
        );
        let id = *grid.entry(key).or_insert_with(|| {
            let idx = new_pos.len() as u32;
            new_pos.push(p);
            idx
        });
        remap.push(id);
    }
    for vi in &mut mesh.corner_verts {
        if let Some(&r) = remap.get(*vi as usize) {
            *vi = r;
        }
    }
    mesh.positions = new_pos;
}

