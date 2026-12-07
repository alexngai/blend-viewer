//! Clean-room Geometry Nodes DAG evaluator and baked Physics PointCache evaluator.

use blend_scene::{GeoNodeOp, MeshData, PointCacheFrame, SceneIR};

use crate::math::{add3, cross3, len3, mat4_transform_point, newell_normal, normalize3, sub3};
use crate::modifiers::apply_subsurf;

#[derive(Clone)]
struct GeoValue {
    mesh: MeshData,
    /// Optional explicit point cloud (populated by `MeshToPoints` / `DistributePointsOnFaces`).
    points: Option<Vec<([f32; 3], [f32; 3])>>, // (position, normal)
}

fn empty_mesh(name: &str, materials: Vec<Option<usize>>) -> MeshData {
    MeshData {
        name: name.to_string(),
        positions: Vec::new(),
        face_offsets: vec![0],
        corner_verts: Vec::new(),
        corner_uvs: None,
        corner_colors: None,
        face_sharp: Vec::new(),
        face_material_indices: Vec::new(),
        materials,
        mesh_era: 2,
        vertex_group_names: Vec::new(),
        deform_weights: Vec::new(),
        edges: Vec::new(),
        shape_keys: Vec::new(),
    }
}

/// Evaluates a compiled `GeoNodeOp` DAG into a single `MeshData`.
/// `None` means the graph outgrew the triangle budget (e.g. chained Joins amplifying k^d).
pub fn evaluate_geometry_nodes(
    host_mesh: &MeshData,
    ops: &[GeoNodeOp],
    output: usize,
    max_triangles: usize,
) -> Option<MeshData> {
    if ops.is_empty() || output >= ops.len() {
        return Some(host_mesh.clone());
    }
    // Every intermediate value stays alive in `vals`, so budget each value and their sum.
    let size = |m: &MeshData| m.corner_verts.len() + m.positions.len();
    let max_elems = max_triangles.saturating_mul(4);
    let mut spent = 0usize;
    let mut vals: Vec<GeoValue> = Vec::with_capacity(ops.len());

    for op in ops {
        let v = match op {
            GeoNodeOp::GroupInput => GeoValue {
                mesh: host_mesh.clone(),
                points: None,
            },
            GeoNodeOp::MeshCube { size, .. } => GeoValue {
                mesh: gen_cube(*size),
                points: None,
            },
            GeoNodeOp::MeshUvSphere { segments, rings, radius } => GeoValue {
                mesh: gen_uv_sphere(*segments, *rings, *radius),
                points: None,
            },
            GeoNodeOp::MeshIcoSphere { radius, subdivisions } => {
                let mut m = gen_icosahedron(*radius);
                if *subdivisions > 1 {
                    apply_subsurf(&mut m, false, (*subdivisions - 1).min(3), max_triangles);
                    // Project onto sphere radius
                    for p in &mut m.positions {
                        let n = normalize3(*p);
                        *p = [n[0] * radius, n[1] * radius, n[2] * radius];
                    }
                }
                GeoValue { mesh: m, points: None }
            }
            GeoNodeOp::MeshCone {
                vertices,
                radius_top,
                radius_bottom,
                depth,
            } => GeoValue {
                mesh: gen_cone(*vertices, *radius_top, *radius_bottom, *depth),
                points: None,
            },
            GeoNodeOp::MeshCylinder {
                vertices,
                radius,
                depth,
            } => GeoValue {
                mesh: gen_cone(*vertices, *radius, *radius, *depth),
                points: None,
            },
            GeoNodeOp::MeshGrid {
                size_x,
                size_y,
                verts_x,
                verts_y,
            } => GeoValue {
                mesh: gen_grid(*size_x, *size_y, *verts_x, *verts_y),
                points: None,
            },
            GeoNodeOp::Transform {
                input,
                translation,
                rotation,
                scale,
            } => {
                let mut gv = vals.get(*input).cloned().unwrap_or_else(|| GeoValue {
                    mesh: empty_mesh("GN", Vec::new()),
                    points: None,
                });
                let m = compose_trs(*translation, *rotation, *scale);
                for p in &mut gv.mesh.positions {
                    *p = mat4_transform_point(&m, *p);
                }
                if let Some(pts) = &mut gv.points {
                    for (p, _n) in pts.iter_mut() {
                        *p = mat4_transform_point(&m, *p);
                    }
                }
                gv
            }
            GeoNodeOp::JoinGeometry { inputs } => {
                let mut joined = empty_mesh(&host_mesh.name, Vec::new());
                for &idx in inputs {
                    if let Some(src) = vals.get(idx) {
                        if size(&joined) + size(&src.mesh) > max_elems {
                            return None;
                        }
                        append_mesh(&mut joined, &src.mesh, None);
                    }
                }
                GeoValue {
                    mesh: joined,
                    points: None,
                }
            }
            GeoNodeOp::SubdivisionSurface { input, level } => {
                let mut gv = vals.get(*input).cloned().unwrap_or_else(|| GeoValue {
                    mesh: empty_mesh("GN", Vec::new()),
                    points: None,
                });
                if *level > 0 {
                    apply_subsurf(&mut gv.mesh, false, *level, max_triangles);
                }
                gv
            }
            GeoNodeOp::SetShadeSmooth { input, smooth } => {
                let mut gv = vals.get(*input).cloned().unwrap_or_else(|| GeoValue {
                    mesh: empty_mesh("GN", Vec::new()),
                    points: None,
                });
                for s in &mut gv.mesh.face_sharp {
                    *s = !*smooth;
                }
                gv
            }
            GeoNodeOp::SetMaterial {
                input,
                material_index,
            } => {
                let mut gv = vals.get(*input).cloned().unwrap_or_else(|| GeoValue {
                    mesh: empty_mesh("GN", Vec::new()),
                    points: None,
                });
                if let Some(mi) = *material_index {
                    let slot = if let Some(pos) = gv.mesh.materials.iter().position(|&m| m == Some(mi)) {
                        pos as u16
                    } else {
                        let pos = gv.mesh.materials.len() as u16;
                        gv.mesh.materials.push(Some(mi));
                        pos
                    };
                    for fm in &mut gv.mesh.face_material_indices {
                        *fm = slot;
                    }
                }
                gv
            }
            GeoNodeOp::SetPosition { input, offset } => {
                let mut gv = vals.get(*input).cloned().unwrap_or_else(|| GeoValue {
                    mesh: empty_mesh("GN", Vec::new()),
                    points: None,
                });
                for p in &mut gv.mesh.positions {
                    *p = add3(*p, *offset);
                }
                gv
            }
            GeoNodeOp::ExtrudeMesh {
                input,
                offset_scale,
            } => {
                let mut gv = vals.get(*input).cloned().unwrap_or_else(|| GeoValue {
                    mesh: empty_mesh("GN", Vec::new()),
                    points: None,
                });
                extrude_faces(&mut gv.mesh, *offset_scale);
                gv
            }
            GeoNodeOp::MeshToPoints { input } => {
                let src = vals.get(*input);
                let pts = src
                    .map(|g| {
                        g.mesh
                            .positions
                            .iter()
                            .map(|&p| (p, [0.0, 0.0, 1.0]))
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                GeoValue {
                    mesh: empty_mesh("Points", Vec::new()),
                    points: Some(pts),
                }
            }
            GeoNodeOp::DistributePointsOnFaces {
                input,
                density,
                seed,
            } => {
                let pts = vals
                    .get(*input)
                    .map(|g| distribute_points_on_faces(&g.mesh, *density, *seed))
                    .unwrap_or_default();
                GeoValue {
                    mesh: empty_mesh("DistributedPoints", Vec::new()),
                    points: Some(pts),
                }
            }
            GeoNodeOp::InstanceOnPoints {
                points,
                instance,
                rotation,
                scale,
            } => {
                let pts = vals.get(*points).map(|g| {
                    if let Some(ref p) = g.points {
                        p.clone()
                    } else {
                        g.mesh.positions.iter().map(|&p| (p, [0.0, 0.0, 1.0])).collect()
                    }
                });
                let inst_mesh = vals.get(*instance).map(|g| &g.mesh);
                let mut out = empty_mesh(&host_mesh.name, Vec::new());
                if let (Some(pts), Some(inst)) = (pts, inst_mesh) {
                    let est_per = inst.estimated_triangles().max(1);
                    let cap = (max_triangles / 4 / est_per).clamp(1, 512);
                    for &(pos, _nrm) in pts.iter().take(cap) {
                        let m = compose_trs(pos, *rotation, *scale);
                        append_mesh(&mut out, inst, Some(&m));
                    }
                }
                GeoValue {
                    mesh: out,
                    points: None,
                }
            }
        };
        spent = spent.saturating_add(size(&v.mesh) + v.points.as_ref().map_or(0, |p| p.len()));
        if spent > max_elems.saturating_mul(4) {
            return None;
        }
        vals.push(v);
    }

    let out = vals
        .into_iter()
        .nth(output)
        .map(|g| {
            let mut m = g.mesh;
            if m.materials.is_empty() {
                m.materials = host_mesh.materials.clone();
            }
            m
        })
        .unwrap_or_else(|| host_mesh.clone());
    Some(out)
}

/// Applies baked `PTCacheMem` vertex positions (e.g. Cloth / SoftBody) at the current frame.
pub fn apply_point_cache_deform(
    mesh: &mut MeshData,
    scene: &SceneIR,
    ob_world: &[f32; 16],
    frames: &[PointCacheFrame],
) {
    if frames.is_empty() || mesh.positions.is_empty() {
        return;
    }
    let target_frame = scene
        .timeline
        .as_ref()
        .map(|t| t.frame_current)
        .unwrap_or(1);

    // Find cached frame closest to target_frame (preferring <= target_frame)
    let best = frames
        .iter()
        .min_by_key(|f| (f.frame - target_frame).abs())
        .unwrap();

    if best.positions.len() != mesh.positions.len() {
        return;
    }
    // Blender Cloth PTCacheMem stores world-space vertex positions; convert back to object-local
    let inv_w = invert_mat4(ob_world);
    for (dst, &wp) in mesh.positions.iter_mut().zip(best.positions.iter()) {
        *dst = mat4_transform_point(&inv_w, wp);
    }
}

fn append_mesh(dst: &mut MeshData, src: &MeshData, xform: Option<&[f32; 16]>) {
    if src.positions.is_empty() || src.face_count() == 0 {
        return;
    }
    // Remap material slots from src -> dst
    let mut slot_remap: Vec<u16> = Vec::with_capacity(src.materials.len().max(1));
    if src.materials.is_empty() {
        slot_remap.push(0);
    } else {
        for &sm in &src.materials {
            if let Some(pos) = dst.materials.iter().position(|&dm| dm == sm) {
                slot_remap.push(pos as u16);
            } else {
                let pos = dst.materials.len() as u16;
                dst.materials.push(sm);
                slot_remap.push(pos);
            }
        }
    }

    let base_v = dst.positions.len() as u32;
    for &p in &src.positions {
        dst.positions.push(if let Some(m) = xform {
            mat4_transform_point(m, p)
        } else {
            p
        });
    }
    for fi in 0..src.face_count() {
        let s = src.face_offsets[fi] as usize;
        let e = src.face_offsets[fi + 1] as usize;
        for &vi in &src.corner_verts[s..e] {
            dst.corner_verts.push(base_v + vi);
        }
        dst.face_offsets.push(dst.corner_verts.len() as u32);
        dst.face_sharp.push(src.face_sharp.get(fi).copied().unwrap_or(false));
        let src_slot = src.face_material_indices.get(fi).copied().unwrap_or(0) as usize;
        dst.face_material_indices
            .push(slot_remap.get(src_slot).copied().unwrap_or(0));
    }
}

fn gen_cube(size: [f32; 3]) -> MeshData {
    let (hx, hy, hz) = (size[0] * 0.5, size[1] * 0.5, size[2] * 0.5);
    let positions = vec![
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ];
    let faces = [
        [0, 3, 2, 1], [4, 5, 6, 7],
        [0, 1, 5, 4], [2, 3, 7, 6],
        [1, 2, 6, 5], [3, 0, 4, 7],
    ];
    let mut face_offsets = vec![0u32];
    let mut corner_verts = Vec::with_capacity(24);
    for f in faces {
        corner_verts.extend_from_slice(&f);
        face_offsets.push(corner_verts.len() as u32);
    }
    let mut m = empty_mesh("Cube", Vec::new());
    m.positions = positions;
    m.face_offsets = face_offsets;
    m.corner_verts = corner_verts;
    m.face_sharp = vec![true; 6];
    m.face_material_indices = vec![0; 6];
    m
}

fn gen_grid(size_x: f32, size_y: f32, vx: usize, vy: usize) -> MeshData {
    let nx = vx.clamp(2, 64);
    let ny = vy.clamp(2, 64);
    let mut positions = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        let fy = iy as f32 / (ny - 1) as f32 - 0.5;
        for ix in 0..nx {
            let fx = ix as f32 / (nx - 1) as f32 - 0.5;
            positions.push([fx * size_x, fy * size_y, 0.0]);
        }
    }
    let mut face_offsets = vec![0u32];
    let mut corner_verts = Vec::new();
    for iy in 0..(ny - 1) {
        for ix in 0..(nx - 1) {
            let i0 = (iy * nx + ix) as u32;
            let i1 = i0 + 1;
            let i2 = i0 + nx as u32 + 1;
            let i3 = i0 + nx as u32;
            corner_verts.extend_from_slice(&[i0, i1, i2, i3]);
            face_offsets.push(corner_verts.len() as u32);
        }
    }
    let fc = (nx - 1) * (ny - 1);
    let mut m = empty_mesh("Grid", Vec::new());
    m.positions = positions;
    m.face_offsets = face_offsets;
    m.corner_verts = corner_verts;
    m.face_sharp = vec![true; fc];
    m.face_material_indices = vec![0; fc];
    m
}

fn gen_cone(vertices: usize, r_top: f32, r_bot: f32, depth: f32) -> MeshData {
    let n = vertices.clamp(3, 64);
    let hz = depth * 0.5;
    let mut positions = Vec::new();
    let mut face_offsets = vec![0u32];
    let mut corner_verts = Vec::new();

    // Bottom ring (0..n), Top ring (n..2n) or apex (n)
    for i in 0..n {
        let a = std::f32::consts::TAU * (i as f32) / (n as f32);
        positions.push([a.cos() * r_bot, a.sin() * r_bot, -hz]);
    }
    if r_top <= 1e-5 {
        let apex = positions.len() as u32;
        positions.push([0.0, 0.0, hz]);
        for i in 0..n {
            let ni = ((i + 1) % n) as u32;
            corner_verts.extend_from_slice(&[i as u32, ni, apex]);
            face_offsets.push(corner_verts.len() as u32);
        }
    } else {
        for i in 0..n {
            let a = std::f32::consts::TAU * (i as f32) / (n as f32);
            positions.push([a.cos() * r_top, a.sin() * r_top, hz]);
        }
        for i in 0..n {
            let ni = ((i + 1) % n) as u32;
            let b0 = i as u32;
            let b1 = ni;
            let t1 = n as u32 + ni;
            let t0 = n as u32 + i as u32;
            corner_verts.extend_from_slice(&[b0, b1, t1, t0]);
            face_offsets.push(corner_verts.len() as u32);
        }
        // Top cap
        for i in 0..n {
            corner_verts.push((n + i) as u32);
        }
        face_offsets.push(corner_verts.len() as u32);
    }
    // Bottom cap
    if r_bot > 1e-5 {
        for i in (0..n).rev() {
            corner_verts.push(i as u32);
        }
        face_offsets.push(corner_verts.len() as u32);
    }

    let fc = face_offsets.len() - 1;
    let mut m = empty_mesh("Cone", Vec::new());
    m.positions = positions;
    m.face_offsets = face_offsets;
    m.corner_verts = corner_verts;
    m.face_sharp = vec![false; fc];
    m.face_material_indices = vec![0; fc];
    m
}

fn gen_uv_sphere(segments: usize, rings: usize, radius: f32) -> MeshData {
    let seg = segments.clamp(3, 64);
    let rng = rings.clamp(2, 32);
    let mut positions = Vec::new();
    positions.push([0.0, 0.0, radius]); // top pole = 0
    for r in 1..rng {
        let phi = std::f32::consts::PI * (r as f32) / (rng as f32);
        let z = radius * phi.cos();
        let rad = radius * phi.sin();
        for s in 0..seg {
            let theta = std::f32::consts::TAU * (s as f32) / (seg as f32);
            positions.push([rad * theta.cos(), rad * theta.sin(), z]);
        }
    }
    let bot_pole = positions.len() as u32;
    positions.push([0.0, 0.0, -radius]);

    let mut face_offsets = vec![0u32];
    let mut corner_verts = Vec::new();
    // Top cap
    for s in 0..seg {
        let ns = (s + 1) % seg;
        corner_verts.extend_from_slice(&[0, 1 + s as u32, 1 + ns as u32]);
        face_offsets.push(corner_verts.len() as u32);
    }
    // Middle quads
    for r in 0..(rng - 2) {
        let row0 = 1 + r * seg;
        let row1 = row0 + seg;
        for s in 0..seg {
            let ns = (s + 1) % seg;
            corner_verts.extend_from_slice(&[
                (row0 + s) as u32,
                (row1 + s) as u32,
                (row1 + ns) as u32,
                (row0 + ns) as u32,
            ]);
            face_offsets.push(corner_verts.len() as u32);
        }
    }
    // Bottom cap
    let last_row = 1 + (rng - 2) * seg;
    for s in 0..seg {
        let ns = (s + 1) % seg;
        corner_verts.extend_from_slice(&[(last_row + s) as u32, bot_pole, (last_row + ns) as u32]);
        face_offsets.push(corner_verts.len() as u32);
    }
    let fc = face_offsets.len() - 1;
    let mut m = empty_mesh("UVSphere", Vec::new());
    m.positions = positions;
    m.face_offsets = face_offsets;
    m.corner_verts = corner_verts;
    m.face_sharp = vec![false; fc];
    m.face_material_indices = vec![0; fc];
    m
}

fn gen_icosahedron(radius: f32) -> MeshData {
    let t = (1.0 + 5.0f32.sqrt()) * 0.5;
    let raw = [
        [-1.0, t, 0.0], [1.0, t, 0.0], [-1.0, -t, 0.0], [1.0, -t, 0.0],
        [0.0, -1.0, t], [0.0, 1.0, t], [0.0, -1.0, -t], [0.0, 1.0, -t],
        [t, 0.0, -1.0], [t, 0.0, 1.0], [-t, 0.0, -1.0], [-t, 0.0, 1.0],
    ];
    let positions: Vec<[f32; 3]> = raw
        .iter()
        .map(|&p| {
            let n = normalize3(p);
            [n[0] * radius, n[1] * radius, n[2] * radius]
        })
        .collect();
    let tris: [[u32; 3]; 20] = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    let mut face_offsets = vec![0u32];
    let mut corner_verts = Vec::with_capacity(60);
    for tri in tris {
        corner_verts.extend_from_slice(&tri);
        face_offsets.push(corner_verts.len() as u32);
    }
    let mut m = empty_mesh("IcoSphere", Vec::new());
    m.positions = positions;
    m.face_offsets = face_offsets;
    m.corner_verts = corner_verts;
    m.face_sharp = vec![false; 20];
    m.face_material_indices = vec![0; 20];
    m
}

fn extrude_faces(mesh: &mut MeshData, offset_scale: f32) {
    let orig_fc = mesh.face_count();
    let mut new_offsets = vec![0u32];
    let mut new_corners = Vec::new();
    let mut new_sharp = Vec::new();
    let mut new_mats = Vec::new();

    for fi in 0..orig_fc {
        let s = mesh.face_offsets[fi] as usize;
        let e = mesh.face_offsets[fi + 1] as usize;
        let slice: Vec<u32> = mesh.corner_verts[s..e].to_vec();
        if slice.len() < 3 {
            continue;
        }
        let pts: Vec<[f32; 3]> = slice.iter().map(|&vi| mesh.positions[vi as usize]).collect();
        let nrm = newell_normal(&pts);
        let disp = [nrm[0] * offset_scale, nrm[1] * offset_scale, nrm[2] * offset_scale];
        let sharp = mesh.face_sharp.get(fi).copied().unwrap_or(true);
        let mat = mesh.face_material_indices.get(fi).copied().unwrap_or(0);

        let top_start = mesh.positions.len() as u32;
        for &p in &pts {
            mesh.positions.push(add3(p, disp));
        }
        let n = slice.len();
        // Top cap
        for k in 0..n {
            new_corners.push(top_start + k as u32);
        }
        new_offsets.push(new_corners.len() as u32);
        new_sharp.push(sharp);
        new_mats.push(mat);
        // Side quads
        for k in 0..n {
            let nk = (k + 1) % n;
            new_corners.extend_from_slice(&[
                slice[k],
                slice[nk],
                top_start + nk as u32,
                top_start + k as u32,
            ]);
            new_offsets.push(new_corners.len() as u32);
            new_sharp.push(true);
            new_mats.push(mat);
        }
    }
    mesh.face_offsets = new_offsets;
    mesh.corner_verts = new_corners;
    mesh.face_sharp = new_sharp;
    mesh.face_material_indices = new_mats;
}

/// Deterministic clean-room area-weighted point scatter on mesh faces.
fn distribute_points_on_faces(mesh: &MeshData, density: f32, seed: i32) -> Vec<([f32; 3], [f32; 3])> {
    if density <= 1e-5 || mesh.positions.is_empty() {
        return Vec::new();
    }
    let mut state = (seed as u32).wrapping_mul(0x9E37_79B9).wrapping_add(0x85EB_CA6B) | 1;
    let mut next_f32 = || -> f32 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state as f32) / (u32::MAX as f32)
    };

    let mut out = Vec::new();
    let max_pts = 512usize;
    for fi in 0..mesh.face_count() {
        if out.len() >= max_pts {
            break;
        }
        let s = mesh.face_offsets[fi] as usize;
        let e = mesh.face_offsets[fi + 1] as usize;
        let corners = &mesh.corner_verts[s..e];
        if corners.len() < 3 {
            continue;
        }
        let p0 = mesh.positions[corners[0] as usize];
        for k in 1..(corners.len() - 1) {
            if out.len() >= max_pts {
                break;
            }
            let p1 = mesh.positions[corners[k] as usize];
            let p2 = mesh.positions[corners[k + 1] as usize];
            let cr = cross3(sub3(p1, p0), sub3(p2, p0));
            let area = 0.5 * len3(cr);
            if area < 1e-6 {
                continue;
            }
            let nrm = normalize3(cr);
            let expected = area * density;
            let count = expected.floor() as usize + usize::from(next_f32() < expected.fract());
            for _ in 0..count {
                if out.len() >= max_pts {
                    break;
                }
                let mut r1 = next_f32();
                let mut r2 = next_f32();
                if r1 + r2 > 1.0 {
                    r1 = 1.0 - r1;
                    r2 = 1.0 - r2;
                }
                let r0 = 1.0 - r1 - r2;
                let pos = [
                    p0[0] * r0 + p1[0] * r1 + p2[0] * r2,
                    p0[1] * r0 + p1[1] * r1 + p2[1] * r2,
                    p0[2] * r0 + p1[2] * r1 + p2[2] * r2,
                ];
                out.push((pos, nrm));
            }
        }
    }
    out
}

fn compose_trs(t: [f32; 3], r: [f32; 3], s: [f32; 3]) -> [f32; 16] {
    let (sx, cx) = r[0].sin_cos();
    let (sy, cy) = r[1].sin_cos();
    let (sz, cz) = r[2].sin_cos();
    // XYZ Euler rotation * scale + translation (column-major)
    [
        (cy * cz) * s[0],
        (cy * sz) * s[0],
        (-sy) * s[0],
        0.0,
        (sx * sy * cz - cx * sz) * s[1],
        (sx * sy * sz + cx * cz) * s[1],
        (sx * cy) * s[1],
        0.0,
        (cx * sy * cz + sx * sz) * s[2],
        (cx * sy * sz - sx * cz) * s[2],
        (cx * cy) * s[2],
        0.0,
        t[0],
        t[1],
        t[2],
        1.0,
    ]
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
