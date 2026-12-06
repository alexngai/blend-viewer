//! Clean-room implementations of Milestone 10 modifiers:
//! Boolean (SDF + Surface Nets CSG), Decimate, Remesh (Voxel/Smooth/Sharp Surface Nets),
//! Shrinkwrap, Curve deform, Lattice FFD deform, Skin, Hook, Mask, Build, Wave, and Ocean.

use std::collections::{HashMap, HashSet};

use blend_scene::{CurveData, MeshData, SceneIR};

use crate::extra_geo_eval::surface_nets_from_field;
use crate::math::{add3, cross3, dot3, len3, mat4_transform_point, normalize3, sub3};
use crate::triangulate::triangulate_polygon;

#[inline]
fn scale3(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

/// Helper: extracts world-transformed triangles `(v0, v1, v2, face_normal)` from a mesh.
struct TriList {
    tris: Vec<([f32; 3], [f32; 3], [f32; 3], [f32; 3])>,
    bmin: [f32; 3],
    bmax: [f32; 3],
}

/// Max (grid cells or vertices) x triangles for Boolean / Remesh / Shrinkwrap, which test
/// every triangle per sample. ponytail: brute force; past this the modifier is refused (stack
/// stops, diagnostics say truncated) rather than hanging. A BVH would lift the ceiling.
pub const MAX_SDF_WORK: usize = 200_000_000;

fn build_tri_list(mesh: &MeshData, xform: Option<&[f32; 16]>) -> TriList {
    let mut tris = Vec::new();
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    let pts: Vec<[f32; 3]> = mesh
        .positions
        .iter()
        .map(|&p| {
            let q = if let Some(m) = xform {
                mat4_transform_point(m, p)
            } else {
                p
            };
            for i in 0..3 {
                bmin[i] = bmin[i].min(q[i]);
                bmax[i] = bmax[i].max(q[i]);
            }
            q
        })
        .collect();

    let mut poly_pts = Vec::new();
    let mut poly_tris = Vec::new();
    for fi in 0..mesh.face_count() {
        let s = mesh.face_offsets[fi] as usize;
        let e = mesh.face_offsets[fi + 1] as usize;
        let n = e.saturating_sub(s);
        if n < 3 {
            continue;
        }
        let corners = &mesh.corner_verts[s..e];
        if n == 3 {
            let (i0, i1, i2) = (corners[0] as usize, corners[1] as usize, corners[2] as usize);
            if i0 < pts.len() && i1 < pts.len() && i2 < pts.len() {
                let (a, b, c) = (pts[i0], pts[i1], pts[i2]);
                let fnrm = normalize3(cross3(sub3(b, a), sub3(c, a)));
                tris.push((a, b, c, fnrm));
            }
        } else {
            poly_pts.clear();
            for &vi in corners {
                if (vi as usize) < pts.len() {
                    poly_pts.push(pts[vi as usize]);
                }
            }
            if poly_pts.len() < 3 {
                continue;
            }
            poly_tris.clear();
            triangulate_polygon(&poly_pts, &mut poly_tris);
            for &[a, b, c] in &poly_tris {
                let (pa, pb, pc) = (poly_pts[a], poly_pts[b], poly_pts[c]);
                let fnrm = normalize3(cross3(sub3(pb, pa), sub3(pc, pa)));
                tris.push((pa, pb, pc, fnrm));
            }
        }
    }
    TriList { tris, bmin, bmax }
}

/// Exact closest point on triangle `(a, b, c)` to point `p` (Ericson, Real-Time Collision Detection).
fn closest_point_on_tri(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        return add3(a, scale3(ab, v));
    }
    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        return add3(a, scale3(ac, w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        return add3(b, scale3(sub3(c, b), w));
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    add3(a, add3(scale3(ab, v), scale3(ac, w)))
}

/// Evaluates signed distance to a closed triangle soup (`> 0` inside, `<= 0` outside)
/// using exact unsigned distance + +X ray-parity inside/outside test.
fn eval_mesh_sdf_inside_pos(tl: &TriList, p: [f32; 3]) -> f32 {
    if tl.tris.is_empty() {
        return -1e3;
    }
    // Fast outside-AABB lower bound check for sign (still compute exact dist)
    let in_aabb = p[0] >= tl.bmin[0] - 1e-4
        && p[0] <= tl.bmax[0] + 1e-4
        && p[1] >= tl.bmin[1] - 1e-4
        && p[1] <= tl.bmax[1] + 1e-4
        && p[2] >= tl.bmin[2] - 1e-4
        && p[2] <= tl.bmax[2] + 1e-4;

    let mut min_d2 = f32::INFINITY;
    let mut hits = 0u32;
    // Slight deterministic offset on ray Y/Z to avoid hitting exact shared edges/vertices
    let ry = p[1] + 1.37e-5;
    let rz = p[2] + 2.91e-5;

    for &(a, b, c, _n) in &tl.tris {
        let q = closest_point_on_tri(p, a, b, c);
        let d = sub3(p, q);
        let d2 = dot3(d, d);
        if d2 < min_d2 {
            min_d2 = d2;
        }
        if in_aabb {
            // Moller-Trumbore ray along +X from (p[0], ry, rz)
            let e1 = sub3(b, a);
            let e2 = sub3(c, a);
            // dir = (1, 0, 0) => h = cross(dir, e2) = (0, -e2.z, e2.y)
            let det = -e1[1] * e2[2] + e1[2] * e2[1];
            if det.abs() > 1e-10 {
                let inv = 1.0 / det;
                let s = [p[0] - a[0], ry - a[1], rz - a[2]];
                let u = (-s[1] * e2[2] + s[2] * e2[1]) * inv;
                if (0.0..=1.0).contains(&u) {
                    let qv = cross3(s, e1);
                    let v = qv[0] * inv;
                    if v >= 0.0 && u + v <= 1.0 {
                        let t = dot3(e2, qv) * inv;
                        if t > 0.0 {
                            hits += 1;
                        }
                    }
                }
            }
        }
    }
    let dist = min_d2.sqrt();
    if (hits & 1) == 1 {
        dist
    } else {
        -dist
    }
}

fn find_target_mesh<'a>(scene: &'a SceneIR, name: &str) -> Option<&'a MeshData> {
    let obj = scene.objects.iter().find(|o| o.name == name)?;
    obj.mesh_index.and_then(|mi| scene.meshes.get(mi))
}

/// 1. Clean-room Boolean CSG (`0` = Intersect, `1` = Union, `2` = Difference)
/// via exact triangle SDF + shared Surface Nets polygonizer.
pub fn apply_boolean(
    mesh: &mut MeshData,
    scene: &SceneIR,
    operation: u8,
    target_name: Option<&str>,
    target_rel_matrix: Option<&[f32; 16]>,
) -> bool {
    let Some(tname) = target_name else { return true };
    let Some(target_mesh) = find_target_mesh(scene, tname) else { return true };
    if mesh.positions.is_empty() || target_mesh.positions.is_empty() {
        return true;
    }

    let tl_a = build_tri_list(mesh, None);
    let tl_b = build_tri_list(target_mesh, target_rel_matrix);
    if tl_a.tris.is_empty() || tl_b.tris.is_empty() {
        return true;
    }

    let mut bmin = tl_a.bmin;
    let mut bmax = tl_a.bmax;
    if operation == 1 {
        // Union: cover both A and B
        for i in 0..3 {
            bmin[i] = bmin[i].min(tl_b.bmin[i]);
            bmax[i] = bmax[i].max(tl_b.bmax[i]);
        }
    } else if operation == 0 {
        // Intersect: cover overlap
        for i in 0..3 {
            bmin[i] = bmin[i].max(tl_b.bmin[i]);
            bmax[i] = bmax[i].min(tl_b.bmax[i]);
        }
        if bmin[0] >= bmax[0] || bmin[1] >= bmax[1] || bmin[2] >= bmax[2] {
            mesh.positions.clear();
            mesh.face_offsets = vec![0];
            mesh.corner_verts.clear();
            mesh.face_sharp.clear();
            mesh.face_material_indices.clear();
            return true;
        }
    }

    let span = [
        (bmax[0] - bmin[0]).max(0.05),
        (bmax[1] - bmin[1]).max(0.05),
        (bmax[2] - bmin[2]).max(0.05),
    ];
    let max_span = span[0].max(span[1]).max(span[2]);
    // Keep SDF grid crisp yet fast in WASM (~24^3 cells max)
    let step = (max_span / 22.0).max(0.015);
    let nx = ((span[0] / step).ceil() as usize + 3).clamp(5, 26);
    let ny = ((span[1] / step).ceil() as usize + 3).clamp(5, 26);
    let nz = ((span[2] / step).ceil() as usize + 3).clamp(5, 26);
    let ox = bmin[0] - step * 1.5;
    let oy = bmin[1] - step * 1.5;
    let oz = bmin[2] - step * 1.5;

    if (nx * ny * nz).saturating_mul(tl_a.tris.len() + tl_b.tris.len()) > MAX_SDF_WORK {
        return false;
    }
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let mut field = vec![-1.0f32; nx * ny * nz];
    for z in 0..nz {
        let pz = oz + z as f32 * step;
        for y in 0..ny {
            let py = oy + y as f32 * step;
            for x in 0..nx {
                let px = ox + x as f32 * step;
                let p = [px, py, pz];
                let fa = eval_mesh_sdf_inside_pos(&tl_a, p);
                let fb = eval_mesh_sdf_inside_pos(&tl_b, p);
                // Remember: > 0 means INSIDE
                field[idx(x, y, z)] = match operation {
                    0 => fa.min(fb),  // Intersect: inside A AND inside B
                    1 => fa.max(fb),  // Union: inside A OR inside B
                    _ => fa.min(-fb), // Difference: inside A AND outside B
                };
            }
        }
    }

    let out = surface_nets_from_field(
        &field,
        nx,
        ny,
        nz,
        [ox, oy, oz],
        step,
        &mesh.name,
        mesh.materials.clone(),
        false,
    );
    if !out.positions.is_empty() {
        *mesh = out;
    }
    true
}

/// 2. Clean-room Remesh (`0`=Blocks, `1`=Smooth, `2`=Sharp, `3`=Voxel) via SDF + Surface Nets.
pub fn apply_remesh(mesh: &mut MeshData, mode: u8, voxel_size: f32, octree_depth: u8) -> bool {
    if mesh.positions.is_empty() || mesh.face_count() == 0 {
        return true;
    }
    let tl = build_tri_list(mesh, None);
    if tl.tris.is_empty() {
        return true;
    }
    let span = [
        (tl.bmax[0] - tl.bmin[0]).max(0.05),
        (tl.bmax[1] - tl.bmin[1]).max(0.05),
        (tl.bmax[2] - tl.bmin[2]).max(0.05),
    ];
    let max_span = span[0].max(span[1]).max(span[2]);
    let target_step = if mode == 3 {
        voxel_size.max(max_span / 24.0)
    } else {
        let divs = (1usize << octree_depth.clamp(2, 5)).min(24) as f32;
        max_span / divs
    };
    let step = target_step.max(0.015);
    let nx = ((span[0] / step).ceil() as usize + 3).clamp(5, 26);
    let ny = ((span[1] / step).ceil() as usize + 3).clamp(5, 26);
    let nz = ((span[2] / step).ceil() as usize + 3).clamp(5, 26);
    let ox = tl.bmin[0] - step * 1.5;
    let oy = tl.bmin[1] - step * 1.5;
    let oz = tl.bmin[2] - step * 1.5;

    if (nx * ny * nz).saturating_mul(tl.tris.len()) > MAX_SDF_WORK {
        return false;
    }
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let mut field = vec![-1.0f32; nx * ny * nz];
    for z in 0..nz {
        let pz = oz + z as f32 * step;
        for y in 0..ny {
            let py = oy + y as f32 * step;
            for x in 0..nx {
                let px = ox + x as f32 * step;
                field[idx(x, y, z)] = eval_mesh_sdf_inside_pos(&tl, [px, py, pz]);
            }
        }
    }

    let flat = mode == 0 || mode == 2;
    let out = surface_nets_from_field(
        &field,
        nx,
        ny,
        nz,
        [ox, oy, oz],
        step,
        &mesh.name,
        mesh.materials.clone(),
        flat,
    );
    if !out.positions.is_empty() {
        *mesh = out;
    }
    true
}

/// 3. Clean-room Decimate via adaptive spatial vertex clustering tuned to `ratio`.
pub fn apply_decimate(mesh: &mut MeshData, ratio: f32, mode: u8, iterations: usize) {
    let eff_ratio = if mode == 1 {
        // Un-subdivide: each 2 iterations halves edge density (~1/4 faces)
        (0.5f32).powf(iterations.max(1) as f32 * 0.5).clamp(0.05, 0.95)
    } else {
        ratio.clamp(0.02, 1.0)
    };
    if eff_ratio >= 0.99 || mesh.positions.len() < 8 || mesh.face_count() < 4 {
        return;
    }

    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for &p in &mesh.positions {
        for i in 0..3 {
            bmin[i] = bmin[i].min(p[i]);
            bmax[i] = bmax[i].max(p[i]);
        }
    }
    let span = [
        (bmax[0] - bmin[0]).max(1e-4),
        (bmax[1] - bmin[1]).max(1e-4),
        (bmax[2] - bmin[2]).max(1e-4),
    ];
    let max_span = span[0].max(span[1]).max(span[2]);
    // A 2D surface embedded in 3D intersects ~3.2 * k^2 cells of a k^3 grid
    let target_verts = ((mesh.positions.len() as f32) * eff_ratio).max(4.0);
    let cells_per_axis = (target_verts / 3.2).sqrt().clamp(2.0, 96.0);
    let cell_size = (max_span / cells_per_axis).max(1e-4);

    let mut cell_acc: HashMap<(i32, i32, i32), ([f32; 3], u32, usize)> = HashMap::new();
    let mut new_positions: Vec<[f32; 3]> = Vec::new();
    let mut remap: Vec<u32> = vec![0; mesh.positions.len()];

    for (vi, &p) in mesh.positions.iter().enumerate() {
        let key = (
            ((p[0] - bmin[0]) / cell_size).floor() as i32,
            ((p[1] - bmin[1]) / cell_size).floor() as i32,
            ((p[2] - bmin[2]) / cell_size).floor() as i32,
        );
        let entry = cell_acc.entry(key).or_insert_with(|| {
            let id = new_positions.len();
            new_positions.push([0.0; 3]);
            ([0.0; 3], 0, id)
        });
        entry.0 = add3(entry.0, p);
        entry.1 += 1;
        remap[vi] = entry.2 as u32;
    }
    for (sum, cnt, id) in cell_acc.values() {
        new_positions[*id] = scale3(*sum, 1.0 / (*cnt).max(1) as f32);
    }

    let mut new_offsets = vec![0u32];
    let mut new_corners = Vec::new();
    let mut new_sharp = Vec::new();
    let mut new_mats = Vec::new();
    let mut seen_faces: HashSet<Vec<u32>> = HashSet::new();

    for fi in 0..mesh.face_count() {
        let s = mesh.face_offsets[fi] as usize;
        let e = mesh.face_offsets[fi + 1] as usize;
        let mut poly = Vec::new();
        for &vi in &mesh.corner_verts[s..e] {
            let nv = remap.get(vi as usize).copied().unwrap_or(0);
            if poly.last().copied() != Some(nv) {
                poly.push(nv);
            }
        }
        if poly.len() > 1 && poly.first() == poly.last() {
            poly.pop();
        }
        if poly.len() < 3 {
            continue;
        }
        // Deduplicate collapsed vertices within polygon
        let mut uniq = Vec::with_capacity(poly.len());
        for v in poly {
            if !uniq.contains(&v) {
                uniq.push(v);
            }
        }
        if uniq.len() < 3 {
            continue;
        }
        let mut sig = uniq.clone();
        sig.sort_unstable();
        if !seen_faces.insert(sig) {
            continue;
        }
        new_corners.extend_from_slice(&uniq);
        new_offsets.push(new_corners.len() as u32);
        new_sharp.push(mesh.face_sharp.get(fi).copied().unwrap_or(false));
        new_mats.push(mesh.face_material_indices.get(fi).copied().unwrap_or(0));
    }

    if !new_corners.is_empty() {
        mesh.positions = new_positions;
        mesh.face_offsets = new_offsets;
        mesh.corner_verts = new_corners;
        mesh.corner_uvs = None;
        mesh.corner_colors = None;
        mesh.face_sharp = new_sharp;
        mesh.face_material_indices = new_mats;
        mesh.deform_weights.clear();
        mesh.shape_keys.clear();
    }
}

/// 4. Clean-room Shrinkwrap: projects host vertices onto nearest target triangle surface + offset.
pub fn apply_shrinkwrap(
    mesh: &mut MeshData,
    scene: &SceneIR,
    target_name: Option<&str>,
    target_rel_matrix: Option<&[f32; 16]>,
    offset: f32,
) -> bool {
    let Some(tname) = target_name else { return true };
    let Some(target_mesh) = find_target_mesh(scene, tname) else { return true };
    let tl = build_tri_list(target_mesh, target_rel_matrix);
    if tl.tris.is_empty() {
        return true;
    }
    if mesh.positions.len().saturating_mul(tl.tris.len()) > MAX_SDF_WORK {
        return false;
    }
    for p in &mut mesh.positions {
        let mut best_d2 = f32::INFINITY;
        let mut best_q = *p;
        let mut best_n = [0.0f32, 0.0, 1.0];
        for &(a, b, c, n) in &tl.tris {
            let q = closest_point_on_tri(*p, a, b, c);
            let diff = sub3(*p, q);
            let d2 = dot3(diff, diff);
            if d2 < best_d2 {
                best_d2 = d2;
                best_q = q;
                best_n = n;
            }
        }
        *p = add3(best_q, scale3(best_n, offset));
    }
    true
}

/// 5. Clean-room Curve Deform: bends host vertices along a target `OB_CURVES_LEGACY` spline.
pub fn apply_curve_deform(
    mesh: &mut MeshData,
    scene: &SceneIR,
    target_name: Option<&str>,
    target_rel_matrix: Option<&[f32; 16]>,
    deform_axis: u8,
) {
    let Some(tname) = target_name else { return };
    let Some(obj) = scene.objects.iter().find(|o| o.name == tname) else { return };
    let Some(curve) = obj.curve_index.and_then(|ci| scene.curves.get(ci)) else { return };
    let poly = sample_curve_polyline(curve, target_rel_matrix);
    if poly.len() < 2 {
        return;
    }

    // Build cumulative arc lengths and parallel-transport frames
    let mut arc = vec![0.0f32; poly.len()];
    for i in 1..poly.len() {
        arc[i] = arc[i - 1] + len3(sub3(poly[i], poly[i - 1]));
    }
    let total_len = arc.last().copied().unwrap_or(0.0);
    if total_len < 1e-5 {
        return;
    }

    let mut tangents = Vec::with_capacity(poly.len());
    for i in 0..poly.len() {
        let t = if i == 0 {
            sub3(poly[1], poly[0])
        } else if i + 1 == poly.len() {
            sub3(poly[i], poly[i - 1])
        } else {
            sub3(poly[i + 1], poly[i - 1])
        };
        tangents.push(normalize3(t));
    }
    let up_ref = if tangents[0][2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let mut normals = Vec::with_capacity(poly.len());
    let mut binormals = Vec::with_capacity(poly.len());
    let mut b0 = normalize3(cross3(tangents[0], up_ref));
    let mut n0 = normalize3(cross3(b0, tangents[0]));
    normals.push(n0);
    binormals.push(b0);
    for i in 1..poly.len() {
        let t = tangents[i];
        // Project previous normal orthogonal to new tangent
        let n_proj = sub3(n0, scale3(t, dot3(n0, t)));
        n0 = if len3(n_proj) > 1e-5 {
            normalize3(n_proj)
        } else {
            n0
        };
        b0 = normalize3(cross3(t, n0));
        normals.push(n0);
        binormals.push(b0);
    }

    let (axis_idx, sign) = match deform_axis {
        1 => (0, 1.0f32),
        2 => (1, 1.0),
        3 => (2, 1.0),
        4 => (0, -1.0),
        5 => (1, -1.0),
        _ => (2, -1.0),
    };
    let (u_idx, v_idx) = match axis_idx {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };

    for p in &mut mesh.positions {
        let s = p[axis_idx] * sign;
        let du = p[u_idx];
        let dv = p[v_idx];
        let (pos, nrm, bin) = if s <= 0.0 {
            let pos = add3(poly[0], scale3(tangents[0], s));
            (pos, normals[0], binormals[0])
        } else if s >= total_len {
            let last = poly.len() - 1;
            let pos = add3(poly[last], scale3(tangents[last], s - total_len));
            (pos, normals[last], binormals[last])
        } else {
            let mut seg = 0usize;
            while seg + 1 < arc.len() && arc[seg + 1] < s {
                seg += 1;
            }
            let denom = (arc[seg + 1] - arc[seg]).max(1e-6);
            let frac = ((s - arc[seg]) / denom).clamp(0.0, 1.0);
            let pos = add3(scale3(poly[seg], 1.0 - frac), scale3(poly[seg + 1], frac));
            let nrm = normalize3(add3(
                scale3(normals[seg], 1.0 - frac),
                scale3(normals[seg + 1], frac),
            ));
            let bin = normalize3(add3(
                scale3(binormals[seg], 1.0 - frac),
                scale3(binormals[seg + 1], frac),
            ));
            (pos, nrm, bin)
        };
        *p = add3(pos, add3(scale3(bin, du), scale3(nrm, dv)));
    }
}

fn sample_curve_polyline(curve: &CurveData, xform: Option<&[f32; 16]>) -> Vec<[f32; 3]> {
    let Some(spline) = curve.splines.first() else {
        return Vec::new();
    };
    let mut raw: Vec<[f32; 3]> = Vec::new();
    match spline {
        blend_scene::SplineData::Bezier { points, cyclic, .. } => {
            if points.len() < 2 {
                return Vec::new();
            }
            let segs = if *cyclic { points.len() } else { points.len() - 1 };
            let steps = 12usize;
            for i in 0..segs {
                let a = &points[i];
                let b = &points[(i + 1) % points.len()];
                for st in 0..steps {
                    let t = st as f32 / steps as f32;
                    let mt = 1.0 - t;
                    let p0 = a.co;
                    let p1 = a.handle_right;
                    let p2 = b.handle_left;
                    let p3 = b.co;
                    let mut pt = [0.0f32; 3];
                    for k in 0..3 {
                        pt[k] = mt * mt * mt * p0[k]
                            + 3.0 * mt * mt * t * p1[k]
                            + 3.0 * mt * t * t * p2[k]
                            + t * t * t * p3[k];
                    }
                    raw.push(pt);
                }
            }
            if !*cyclic {
                raw.push(points.last().unwrap().co);
            }
        }
        blend_scene::SplineData::Poly { points, .. } => {
            raw.extend_from_slice(points);
        }
        blend_scene::SplineData::Nurbs { points, .. } => {
            for pt in points {
                raw.push([pt[0], pt[1], pt[2]]);
            }
        }
    }
    if let Some(m) = xform {
        raw.into_iter().map(|p| mat4_transform_point(m, p)).collect()
    } else {
        raw
    }
}

/// 6. Clean-room Lattice FFD Deform: trilinear interpolation in the target `OB_LATTICE` cage.
pub fn apply_lattice_deform(
    mesh: &mut MeshData,
    scene: &SceneIR,
    target_name: Option<&str>,
    target_rel_matrix: Option<&[f32; 16]>,
    strength: f32,
) {
    let Some(tname) = target_name else { return };
    let Some(obj) = scene.objects.iter().find(|o| o.name == tname) else { return };
    let Some(lat) = obj.lattice_index.and_then(|li| scene.lattices.get(li)) else { return };
    if lat.points.len() < lat.pntsu * lat.pntsv * lat.pntsw {
        return;
    }
    let rel = target_rel_matrix.copied().unwrap_or([
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]);
    let inv_rel = invert_mat4(&rel);

    let (nu, nv, nw) = (lat.pntsu, lat.pntsv, lat.pntsw);
    let get_pt = |u: usize, v: usize, w: usize| lat.points[(w * nv + v) * nu + u];

    for p in &mut mesh.positions {
        let lp = mat4_transform_point(&inv_rel, *p);
        // Lattice local rest domain is [-0.5, 0.5]^3
        let u_norm = (lp[0] + 0.5).clamp(0.0, 1.0);
        let v_norm = (lp[1] + 0.5).clamp(0.0, 1.0);
        let w_norm = (lp[2] + 0.5).clamp(0.0, 1.0);

        let uf = u_norm * (nu.saturating_sub(1)) as f32;
        let vf = v_norm * (nv.saturating_sub(1)) as f32;
        let wf = w_norm * (nw.saturating_sub(1)) as f32;

        let u0 = (uf.floor() as usize).min(nu.saturating_sub(1));
        let v0 = (vf.floor() as usize).min(nv.saturating_sub(1));
        let w0 = (wf.floor() as usize).min(nw.saturating_sub(1));
        let u1 = (u0 + 1).min(nu.saturating_sub(1));
        let v1 = (v0 + 1).min(nv.saturating_sub(1));
        let w1 = (w0 + 1).min(nw.saturating_sub(1));

        let tu = uf - u0 as f32;
        let tv = vf - v0 as f32;
        let tw = wf - w0 as f32;

        let mut deformed = [0.0f32; 3];
        for dz in 0..2 {
            let wz = if dz == 0 { 1.0 - tw } else { tw };
            let wi = if dz == 0 { w0 } else { w1 };
            for dy in 0..2 {
                let wy = if dy == 0 { 1.0 - tv } else { tv };
                let vi = if dy == 0 { v0 } else { v1 };
                for dx in 0..2 {
                    let wx = if dx == 0 { 1.0 - tu } else { tu };
                    let ui = if dx == 0 { u0 } else { u1 };
                    let w = wx * wy * wz;
                    let cp = get_pt(ui, vi, wi);
                    deformed[0] += cp[0] * w;
                    deformed[1] += cp[1] * w;
                    deformed[2] += cp[2] * w;
                }
            }
        }
        // Preserve out-of-cage linear offset beyond [-0.5, 0.5]
        let clamped_lp = [u_norm - 0.5, v_norm - 0.5, w_norm - 0.5];
        let residual = sub3(lp, clamped_lp);
        let final_lp = add3(deformed, residual);
        let wp = mat4_transform_point(&rel, final_lp);
        *p = add3(scale3(*p, 1.0 - strength), scale3(wp, strength));
    }
}

/// 7. Clean-room Skin modifier: builds tubular quad skin around mesh edges.
pub fn apply_skin(mesh: &mut MeshData, _branch_smoothing: f32) {
    if mesh.positions.is_empty() {
        return;
    }
    let mut edge_set: HashSet<(u32, u32)> = HashSet::new();
    for &[a, b] in &mesh.edges {
        if a != b && (a as usize) < mesh.positions.len() && (b as usize) < mesh.positions.len() {
            edge_set.insert(if a < b { (a, b) } else { (b, a) });
        }
    }
    if edge_set.is_empty() {
        for fi in 0..mesh.face_count() {
            let s = mesh.face_offsets[fi] as usize;
            let e = mesh.face_offsets[fi + 1] as usize;
            let n = e.saturating_sub(s);
            for k in 0..n {
                let a = mesh.corner_verts[s + k];
                let b = mesh.corner_verts[s + (k + 1) % n];
                if a != b {
                    edge_set.insert(if a < b { (a, b) } else { (b, a) });
                }
            }
        }
    }
    if edge_set.is_empty() {
        return;
    }

    let radius = 0.22f32;
    let mut positions = Vec::new();
    let mut face_offsets = vec![0u32];
    let mut corner_verts = Vec::new();
    let mut face_sharp = Vec::new();
    let mut face_mats = Vec::new();

    for (a, b) in edge_set {
        let pa = mesh.positions[a as usize];
        let pb = mesh.positions[b as usize];
        let d = sub3(pb, pa);
        if len3(d) < 1e-5 {
            continue;
        }
        let dir = normalize3(d);
        let up = if dir[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let u = normalize3(cross3(dir, up));
        let v = normalize3(cross3(dir, u));

        let base = positions.len() as u32;
        let sides = 6usize;
        for end_p in [pa, pb] {
            for s in 0..sides {
                let ang = std::f32::consts::TAU * (s as f32) / (sides as f32);
                let c = ang.cos() * radius;
                let sn = ang.sin() * radius;
                positions.push(add3(end_p, add3(scale3(u, c), scale3(v, sn))));
            }
        }
        // Side quads
        for s in 0..sides {
            let sn = (s + 1) % sides;
            let i0 = base + s as u32;
            let i1 = base + sn as u32;
            let i2 = base + sides as u32 + sn as u32;
            let i3 = base + sides as u32 + s as u32;
            corner_verts.extend_from_slice(&[i0, i1, i2, i3]);
            face_offsets.push(corner_verts.len() as u32);
            face_sharp.push(false);
            face_mats.push(0);
        }
        // End caps
        for s in (0..sides).rev() {
            corner_verts.push(base + s as u32);
        }
        face_offsets.push(corner_verts.len() as u32);
        face_sharp.push(false);
        face_mats.push(0);
        for s in 0..sides {
            corner_verts.push(base + sides as u32 + s as u32);
        }
        face_offsets.push(corner_verts.len() as u32);
        face_sharp.push(false);
        face_mats.push(0);
    }

    if !positions.is_empty() {
        mesh.positions = positions;
        mesh.face_offsets = face_offsets;
        mesh.corner_verts = corner_verts;
        mesh.corner_uvs = None;
        mesh.corner_colors = None;
        mesh.face_sharp = face_sharp;
        mesh.face_material_indices = face_mats;
        mesh.deform_weights.clear();
        mesh.shape_keys.clear();
    }
}

/// 8. Clean-room Hook modifier: pulls vertices toward hook target object with cubic falloff.
pub fn apply_hook(
    mesh: &mut MeshData,
    target_rel_matrix: Option<&[f32; 16]>,
    center: [f32; 3],
    falloff: f32,
    force: f32,
    vg_name: &str,
) {
    let Some(rel) = target_rel_matrix else { return };
    if force <= 1e-5 {
        return;
    }
    let vg_idx = if !vg_name.is_empty() {
        mesh.vertex_group_names.iter().position(|n| n == vg_name)
    } else {
        None
    };

    for (vi, p) in mesh.positions.iter_mut().enumerate() {
        let mut w = force;
        if let Some(gi) = vg_idx {
            let vw = mesh
                .deform_weights
                .get(vi)
                .and_then(|list| list.iter().find(|&&(g, _)| g as usize == gi).map(|&(_, wt)| wt))
                .unwrap_or(0.0);
            w *= vw;
        }
        if falloff > 1e-5 {
            let d = len3(sub3(*p, center));
            if d >= falloff {
                continue;
            }
            let t = 1.0 - d / falloff;
            w *= t * t * (3.0 - 2.0 * t);
        }
        if w <= 1e-5 {
            continue;
        }
        let moved = mat4_transform_point(rel, sub3(*p, center));
        *p = add3(scale3(*p, 1.0 - w), scale3(moved, w));
    }
}

/// 9. Clean-room Mask modifier: keeps faces whose vertices pass vertex group threshold.
pub fn apply_mask(mesh: &mut MeshData, vg_name: &str, threshold: f32, invert: bool) {
    if vg_name.is_empty() || mesh.deform_weights.is_empty() {
        return;
    }
    let Some(gi) = mesh.vertex_group_names.iter().position(|n| n == vg_name) else {
        return;
    };
    let v_keep: Vec<bool> = (0..mesh.positions.len())
        .map(|vi| {
            let w = mesh
                .deform_weights
                .get(vi)
                .and_then(|list| list.iter().find(|&&(g, _)| g as usize == gi).map(|&(_, wt)| wt))
                .unwrap_or(0.0);
            let pass = w > threshold;
            if invert { !pass } else { pass }
        })
        .collect();

    let mut new_offsets = vec![0u32];
    let mut new_corners = Vec::new();
    let mut new_sharp = Vec::new();
    let mut new_mats = Vec::new();
    for fi in 0..mesh.face_count() {
        let s = mesh.face_offsets[fi] as usize;
        let e = mesh.face_offsets[fi + 1] as usize;
        let slice = &mesh.corner_verts[s..e];
        if slice.iter().all(|&vi| v_keep.get(vi as usize).copied().unwrap_or(false)) {
            new_corners.extend_from_slice(slice);
            new_offsets.push(new_corners.len() as u32);
            new_sharp.push(mesh.face_sharp.get(fi).copied().unwrap_or(false));
            new_mats.push(mesh.face_material_indices.get(fi).copied().unwrap_or(0));
        }
    }
    mesh.face_offsets = new_offsets;
    mesh.corner_verts = new_corners;
    mesh.corner_uvs = None;
    mesh.corner_colors = None;
    mesh.face_sharp = new_sharp;
    mesh.face_material_indices = new_mats;
}

/// 10. Clean-room Build modifier: reveals faces progressively based on scene frame.
pub fn apply_build(mesh: &mut MeshData, scene: &SceneIR, start: f32, length: f32, reversed: bool) {
    let cur = scene
        .timeline
        .as_ref()
        .map(|t| t.frame_current as f32)
        .unwrap_or(1.0);
    let frac = ((cur - start) / length.max(1.0)).clamp(0.0, 1.0);
    let total = mesh.face_count();
    let keep_count = ((total as f32) * frac).round() as usize;
    if keep_count >= total {
        return;
    }
    let mut new_offsets = vec![0u32];
    let mut new_corners = Vec::new();
    let mut new_sharp = Vec::new();
    let mut new_mats = Vec::new();

    let range: Vec<usize> = if reversed {
        (total.saturating_sub(keep_count)..total).collect()
    } else {
        (0..keep_count).collect()
    };
    for fi in range {
        let s = mesh.face_offsets[fi] as usize;
        let e = mesh.face_offsets[fi + 1] as usize;
        new_corners.extend_from_slice(&mesh.corner_verts[s..e]);
        new_offsets.push(new_corners.len() as u32);
        new_sharp.push(mesh.face_sharp.get(fi).copied().unwrap_or(false));
        new_mats.push(mesh.face_material_indices.get(fi).copied().unwrap_or(0));
    }
    mesh.face_offsets = new_offsets;
    mesh.corner_verts = new_corners;
    mesh.corner_uvs = None;
    mesh.corner_colors = None;
    mesh.face_sharp = new_sharp;
    mesh.face_material_indices = new_mats;
}

/// 11. Clean-room Wave modifier: radial or planar sine-wave displacement.
#[allow(clippy::too_many_arguments)]
pub fn apply_wave(
    mesh: &mut MeshData,
    scene: &SceneIR,
    height: f32,
    width: f32,
    narrow: f32,
    speed: f32,
    time_offset: f32,
    start_x: f32,
    start_y: f32,
    use_x: bool,
    use_y: bool,
    cyclic: bool,
) {
    if (!use_x && !use_y) || height.abs() < 1e-6 {
        return;
    }
    let frame = scene
        .timeline
        .as_ref()
        .map(|t| t.frame_current as f32)
        .unwrap_or(1.0);
    let phase = (frame - time_offset) * speed;
    let inv_w = std::f32::consts::PI / width.max(0.05);

    for p in &mut mesh.positions {
        let dx = if use_x { p[0] - start_x } else { 0.0 };
        let dy = if use_y { p[1] - start_y } else { 0.0 };
        let dist = (dx * dx + dy * dy).sqrt();
        let x = dist - phase;
        let amp = if cyclic {
            height * (x * inv_w).cos()
        } else {
            let env = (-x * x * narrow * 0.25).exp();
            height * (x * inv_w).cos() * env
        };
        p[2] += amp;
    }
}

/// 12. Clean-room Ocean modifier: multi-octave Gerstner wave grid generation or displacement.
pub fn apply_ocean(
    mesh: &mut MeshData,
    resolution: usize,
    size: f32,
    spatial_size: f32,
    wave_scale: f32,
    choppiness: f32,
    time: f32,
    generate_geometry: bool,
) {
    let eval_wave = |x: f32, y: f32| -> [f32; 3] {
        // 4 directional Gerstner wave octaves
        const WAVES: [(f32, f32, f32, f32, f32); 4] = [
            (0.85, 0.52, 0.35, 0.22, 1.1),
            (-0.42, 0.90, 0.62, 0.13, 1.5),
            (0.28, -0.96, 1.05, 0.07, 2.1),
            (-0.78, -0.62, 1.75, 0.04, 2.7),
        ];
        let mut dx = 0.0f32;
        let mut dy = 0.0f32;
        let mut dz = 0.0f32;
        let freq_scale = (10.0 / spatial_size.max(2.0)).clamp(0.05, 2.5);
        for &(kx, ky, f, amp, spd) in &WAVES {
            let ph = (kx * x + ky * y) * f * freq_scale + time * spd;
            let a = amp * wave_scale;
            dx -= kx * choppiness * a * ph.sin() * 0.35;
            dy -= ky * choppiness * a * ph.sin() * 0.35;
            dz += a * ph.cos();
        }
        [x + dx, y + dy, dz]
    };

    if !generate_geometry {
        for p in &mut mesh.positions {
            let w = eval_wave(p[0], p[1]);
            p[0] = w[0];
            p[1] = w[1];
            p[2] += w[2];
        }
        return;
    }

    let n = (resolution * 3).clamp(8, 36);
    let half = (spatial_size * size * 0.5).clamp(1.0, 25.0);
    let mut positions = Vec::with_capacity((n + 1) * (n + 1));
    for iy in 0..=n {
        let fy = iy as f32 / n as f32;
        let y = (fy - 0.5) * 2.0 * half;
        for ix in 0..=n {
            let fx = ix as f32 / n as f32;
            let x = (fx - 0.5) * 2.0 * half;
            positions.push(eval_wave(x, y));
        }
    }
    let mut face_offsets = vec![0u32];
    let mut corner_verts = Vec::with_capacity(n * n * 4);
    let mut face_sharp = Vec::with_capacity(n * n);
    let mut face_mats = Vec::with_capacity(n * n);
    let stride = n + 1;
    for iy in 0..n {
        for ix in 0..n {
            let i0 = (iy * stride + ix) as u32;
            let i1 = i0 + 1;
            let i2 = i0 + stride as u32 + 1;
            let i3 = i0 + stride as u32;
            corner_verts.extend_from_slice(&[i0, i1, i2, i3]);
            face_offsets.push(corner_verts.len() as u32);
            face_sharp.push(false);
            face_mats.push(0);
        }
    }
    mesh.positions = positions;
    mesh.face_offsets = face_offsets;
    mesh.corner_verts = corner_verts;
    mesh.corner_uvs = None;
    mesh.corner_colors = None;
    mesh.face_sharp = face_sharp;
    mesh.face_material_indices = face_mats;
    mesh.deform_weights.clear();
    mesh.shape_keys.clear();
}

fn invert_mat4(m: &[f32; 16]) -> [f32; 16] {
    let (a00, a01, a02, a03) = (m[0], m[1], m[2], m[3]);
    let (a10, a11, a12, a13) = (m[4], m[5], m[6], m[7]);
    let (a20, a21, a22, a23) = (m[8], m[9], m[10], m[11]);
    let (a30, a31, a32, a33) = (m[12], m[13], m[14], m[15]);

    let b00 = a00 * a11 - a01 * a10;
    let b01 = a00 * a12 - a02 * a10;
    let b02 = a00 * a13 - a03 * a10;
    let b03 = a01 * a12 - a02 * a11;
    let b04 = a01 * a13 - a03 * a11;
    let b05 = a02 * a13 - a03 * a12;
    let b06 = a20 * a31 - a21 * a30;
    let b07 = a20 * a32 - a22 * a30;
    let b08 = a20 * a33 - a23 * a30;
    let b09 = a21 * a32 - a22 * a31;
    let b10 = a21 * a33 - a23 * a31;
    let b11 = a22 * a33 - a23 * a32;

    let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if det.abs() < 1e-12 {
        return [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
    }
    let inv = 1.0 / det;
    [
        (a11 * b11 - a12 * b10 + a13 * b09) * inv,
        (a02 * b10 - a01 * b11 - a03 * b09) * inv,
        (a31 * b05 - a32 * b04 + a33 * b03) * inv,
        (a22 * b04 - a21 * b05 - a23 * b03) * inv,
        (a12 * b08 - a10 * b11 - a13 * b07) * inv,
        (a00 * b11 - a02 * b08 + a03 * b07) * inv,
        (a32 * b02 - a30 * b05 - a33 * b01) * inv,
        (a20 * b05 - a22 * b02 + a23 * b01) * inv,
        (a10 * b10 - a11 * b08 + a13 * b06) * inv,
        (a01 * b08 - a00 * b10 - a03 * b06) * inv,
        (a30 * b04 - a31 * b02 + a33 * b00) * inv,
        (a21 * b02 - a20 * b04 - a23 * b00) * inv,
        (a11 * b07 - a10 * b09 - a12 * b06) * inv,
        (a00 * b09 - a01 * b07 + a02 * b06) * inv,
        (a31 * b01 - a30 * b03 - a32 * b00) * inv,
        (a20 * b03 - a21 * b01 + a22 * b00) * inv,
    ]
}
