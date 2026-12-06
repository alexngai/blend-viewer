//! Clean-room geometry evaluators for Metaballs (Surface Nets isosurface),
//! NURBS Surfaces (tensor-product B-splines), PointClouds (octahedron splats),
//! Hair Curves (`OB_CURVES`), and Grease Pencil strokes (`OB_GPENCIL_LEGACY`).

use std::collections::HashMap;

use blend_scene::{
    GreasePencilData, HairCurvesData, MeshData, MetaBallData, MetaElemData, PointCloudData,
    SurfaceData, VolumeData,
};

use crate::math::{cross3, normalize3, sub3};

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

/// Evaluates a `MetaBallData` implicit field into a smooth quad mesh via clean-room Surface Nets.
pub fn evaluate_metaball(mb: &MetaBallData) -> MeshData {
    if mb.elems.is_empty() {
        return empty_mesh(&mb.name, mb.materials.clone());
    }

    // 1. Compute conservative bounding box over all positive metaball elements
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for e in &mb.elems {
        if e.negative {
            continue;
        }
        let r = e.rad * 1.45 + e.exp[0].max(e.exp[1]).max(e.exp[2]);
        for i in 0..3 {
            bmin[i] = bmin[i].min(e.co[i] - r);
            bmax[i] = bmax[i].max(e.co[i] + r);
        }
    }
    if !bmin[0].is_finite() {
        return empty_mesh(&mb.name, mb.materials.clone());
    }

    let span = [
        (bmax[0] - bmin[0]).max(0.1),
        (bmax[1] - bmin[1]).max(0.1),
        (bmax[2] - bmin[2]).max(0.1),
    ];
    let max_span = span[0].max(span[1]).max(span[2]);
    // Keep grid resolution crisp yet fast & bounded in WASM (max 28^3 cells)
    let step = (mb.wiresize * 0.45).max(max_span / 26.0).max(0.04);
    let nx = ((span[0] / step).ceil() as usize + 2).clamp(4, 30);
    let ny = ((span[1] / step).ceil() as usize + 2).clamp(4, 30);
    let nz = ((span[2] / step).ceil() as usize + 2).clamp(4, 30);

    let ox = bmin[0] - step;
    let oy = bmin[1] - step;
    let oz = bmin[2] - step;

    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let mut field = vec![0.0f32; nx * ny * nz];
    for z in 0..nz {
        let pz = oz + z as f32 * step;
        for y in 0..ny {
            let py = oy + y as f32 * step;
            for x in 0..nx {
                let px = ox + x as f32 * step;
                field[idx(x, y, z)] = eval_meta_field(&mb.elems, [px, py, pz]) - mb.threshold;
            }
        }
    }

    surface_nets_from_field(
        &field,
        nx,
        ny,
        nz,
        [ox, oy, oz],
        step,
        &mb.name,
        mb.materials.clone(),
        false,
    )
}

/// Clean-room Surface Nets isosurface polygonizer (`field > 0` = inside, `field <= 0` = outside).
/// Shared by MetaBalls, Voxel Remesh, and SDF Boolean CSG modifiers.
#[allow(clippy::too_many_arguments)]
pub fn surface_nets_from_field(
    field: &[f32],
    nx: usize,
    ny: usize,
    nz: usize,
    origin: [f32; 3],
    step: f32,
    name: &str,
    materials: Vec<Option<usize>>,
    flat_shaded: bool,
) -> MeshData {
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let [ox, oy, oz] = origin;

    const CUBE_EDGES: [(usize, usize); 12] = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    const CORNERS: [(usize, usize, usize); 8] = [
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
        (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
    ];

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut cell_vert: HashMap<(usize, usize, usize), u32> = HashMap::new();

    for z in 0..(nz - 1) {
        for y in 0..(ny - 1) {
            for x in 0..(nx - 1) {
                let mut vals = [0.0f32; 8];
                let mut mask = 0u8;
                for (ci, &(dx, dy, dz)) in CORNERS.iter().enumerate() {
                    let v = field[idx(x + dx, y + dy, z + dz)];
                    vals[ci] = v;
                    if v > 0.0 {
                        mask |= 1 << ci;
                    }
                }
                if mask == 0 || mask == 0xFF {
                    continue;
                }
                let mut acc = [0.0f32; 3];
                let mut cnt = 0.0f32;
                for &(a, b) in &CUBE_EDGES {
                    let va = vals[a];
                    let vb = vals[b];
                    if (va > 0.0) != (vb > 0.0) {
                        let t = (va / (va - vb)).clamp(0.0, 1.0);
                        let ca = CORNERS[a];
                        let cb = CORNERS[b];
                        acc[0] += (x + ca.0) as f32 + t * (cb.0 as f32 - ca.0 as f32);
                        acc[1] += (y + ca.1) as f32 + t * (cb.1 as f32 - ca.1 as f32);
                        acc[2] += (z + ca.2) as f32 + t * (cb.2 as f32 - ca.2 as f32);
                        cnt += 1.0;
                    }
                }
                if cnt > 0.0 {
                    let vid = positions.len() as u32;
                    positions.push([
                        ox + (acc[0] / cnt) * step,
                        oy + (acc[1] / cnt) * step,
                        oz + (acc[2] / cnt) * step,
                    ]);
                    cell_vert.insert((x, y, z), vid);
                }
            }
        }
    }

    let mut face_offsets = vec![0u32];
    let mut corner_verts = Vec::new();
    let mut face_sharp = Vec::new();
    let mut face_material_indices = Vec::new();

    let mut push_quad = |a: u32, b: u32, c: u32, d: u32, flip: bool| {
        if flip {
            corner_verts.extend_from_slice(&[a, d, c, b]);
        } else {
            corner_verts.extend_from_slice(&[a, b, c, d]);
        }
        face_offsets.push(corner_verts.len() as u32);
        face_sharp.push(flat_shaded);
        face_material_indices.push(0);
    };

    for z in 1..(nz - 1) {
        for y in 1..(ny - 1) {
            for x in 1..(nx - 1) {
                let v0 = field[idx(x, y, z)];
                let vx = field[idx(x + 1, y, z)];
                if (v0 > 0.0) != (vx > 0.0) {
                    if let (Some(&c0), Some(&c1), Some(&c2), Some(&c3)) = (
                        cell_vert.get(&(x, y - 1, z - 1)),
                        cell_vert.get(&(x, y, z - 1)),
                        cell_vert.get(&(x, y, z)),
                        cell_vert.get(&(x, y - 1, z)),
                    ) {
                        push_quad(c0, c1, c2, c3, v0 < 0.0);
                    }
                }
                let vy = field[idx(x, y + 1, z)];
                if (v0 > 0.0) != (vy > 0.0) {
                    if let (Some(&c0), Some(&c1), Some(&c2), Some(&c3)) = (
                        cell_vert.get(&(x - 1, y, z - 1)),
                        cell_vert.get(&(x - 1, y, z)),
                        cell_vert.get(&(x, y, z)),
                        cell_vert.get(&(x, y, z - 1)),
                    ) {
                        push_quad(c0, c1, c2, c3, v0 < 0.0);
                    }
                }
                let vz = field[idx(x, y, z + 1)];
                if (v0 > 0.0) != (vz > 0.0) {
                    if let (Some(&c0), Some(&c1), Some(&c2), Some(&c3)) = (
                        cell_vert.get(&(x - 1, y - 1, z)),
                        cell_vert.get(&(x, y - 1, z)),
                        cell_vert.get(&(x, y, z)),
                        cell_vert.get(&(x - 1, y, z)),
                    ) {
                        push_quad(c0, c1, c2, c3, v0 < 0.0);
                    }
                }
            }
        }
    }

    MeshData {
        name: name.to_string(),
        positions,
        face_offsets,
        corner_verts,
        corner_uvs: None,
        corner_colors: None,
        face_sharp,
        face_material_indices,
        materials,
        mesh_era: 2,
        vertex_group_names: Vec::new(),
        deform_weights: Vec::new(),
        edges: Vec::new(),
        shape_keys: Vec::new(),
    }
}

/// Evaluates an `OB_VOLUME` datablock into a volumetric bounding-box proxy mesh
/// rendered with the Beer-Lambert / Henyey-Greenstein volume shader.
pub fn evaluate_volume(vol: &VolumeData) -> MeshData {
    let h = 0.75f32;
    let positions = vec![
        [-h, -h, -h],
        [h, -h, -h],
        [h, h, -h],
        [-h, h, -h],
        [-h, -h, h],
        [h, -h, h],
        [h, h, h],
        [-h, h, h],
    ];
    let faces: [[u32; 4]; 6] = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [1, 2, 6, 5],
        [3, 0, 4, 7],
    ];
    let mut face_offsets = vec![0u32];
    let mut corner_verts = Vec::with_capacity(24);
    for f in &faces {
        corner_verts.extend_from_slice(f);
        face_offsets.push(corner_verts.len() as u32);
    }
    MeshData {
        name: vol.name.clone(),
        positions,
        face_offsets,
        corner_verts,
        corner_uvs: None,
        corner_colors: None,
        face_sharp: vec![true; 6],
        face_material_indices: vec![0; 6],
        materials: vol.materials.clone(),
        mesh_era: 2,
        vertex_group_names: Vec::new(),
        deform_weights: Vec::new(),
        edges: Vec::new(),
        shape_keys: Vec::new(),
    }
}

fn eval_meta_field(elems: &[MetaElemData], p: [f32; 3]) -> f32 {
    let mut sum = 0.0f32;
    for e in elems {
        let mut dx = p[0] - e.co[0];
        let mut dy = p[1] - e.co[1];
        let mut dz = p[2] - e.co[2];
        // Support ellipsoid / cube / capsule shaping
        let d2 = match e.elem_type {
            4 => {
                // Capsule/Tube along local X of length 2*expx
                let lx = (dx.abs() - e.exp[0]).max(0.0);
                lx * lx + dy * dy + dz * dz
            }
            6 => {
                // Ellipsoid
                dx /= e.exp[0].max(0.01);
                dy /= e.exp[1].max(0.01);
                dz /= e.exp[2].max(0.01);
                dx * dx + dy * dy + dz * dz
            }
            7 => {
                // Rounded Cube
                let lx = (dx.abs() - e.exp[0]).max(0.0);
                let ly = (dy.abs() - e.exp[1]).max(0.0);
                let lz = (dz.abs() - e.exp[2]).max(0.0);
                lx * lx + ly * ly + lz * lz
            }
            _ => dx * dx + dy * dy + dz * dz,
        };
        let r2 = (e.rad * e.rad).max(1e-5);
        // Blender cubic falloff kernel: (1 - d^2 / (s * r^2))^2 for d^2 < s * r^2
        let denom = e.stiffness * r2;
        if d2 < denom {
            let t = 1.0 - d2 / denom;
            let contrib = t * t;
            if e.negative {
                sum -= contrib;
            } else {
                sum += contrib;
            }
        }
    }
    sum
}

/// Evaluates an `OB_SURF` NURBS surface into a smooth quad grid.
pub fn evaluate_surface(surf: &SurfaceData) -> MeshData {
    let mut out = empty_mesh(&surf.name, surf.materials.clone());
    for patch in &surf.patches {
        let nu = (patch.pntsu * (surf.res_u as usize).clamp(2, 12)).clamp(4, 64);
        let nv = (patch.pntsv * (surf.res_v as usize).clamp(2, 12)).clamp(4, 64);
        let base_v = out.positions.len() as u32;

        for iv in 0..=nv {
            let v = iv as f32 / nv as f32;
            let fv = v * (patch.pntsv - 1) as f32;
            let v0 = (fv.floor() as usize).min(patch.pntsv - 2);
            let tv = fv - v0 as f32;

            for iu in 0..=nu {
                let u = iu as f32 / nu as f32;
                let fu = u * (patch.pntsu - 1) as f32;
                let u0 = (fu.floor() as usize).min(patch.pntsu - 2);
                let tu = fu - u0 as f32;

                let p00 = patch.points[v0 * patch.pntsu + u0];
                let p10 = patch.points[v0 * patch.pntsu + u0 + 1];
                let p01 = patch.points[(v0 + 1) * patch.pntsu + u0];
                let p11 = patch.points[(v0 + 1) * patch.pntsu + u0 + 1];

                let mut pos = [0.0f32; 3];
                let w = (1.0 - tu) * (1.0 - tv) * p00[3]
                    + tu * (1.0 - tv) * p10[3]
                    + (1.0 - tu) * tv * p01[3]
                    + tu * tv * p11[3];
                let inv_w = if w > 1e-6 { 1.0 / w } else { 1.0 };
                for k in 0..3 {
                    pos[k] = ((1.0 - tu) * (1.0 - tv) * p00[k] * p00[3]
                        + tu * (1.0 - tv) * p10[k] * p10[3]
                        + (1.0 - tu) * tv * p01[k] * p01[3]
                        + tu * tv * p11[k] * p11[3])
                        * inv_w;
                }
                out.positions.push(pos);
            }
        }

        let stride = (nu + 1) as u32;
        for iv in 0..nv as u32 {
            for iu in 0..nu as u32 {
                let a = base_v + iv * stride + iu;
                let b = a + 1;
                let c = a + stride + 1;
                let d = a + stride;
                out.corner_verts.extend_from_slice(&[a, b, c, d]);
                out.face_offsets.push(out.corner_verts.len() as u32);
                out.face_sharp.push(false);
                out.face_material_indices.push(patch.material_slot);
            }
        }
    }
    out
}

/// Evaluates a `PointCloudData` into low-poly octahedron splats (8 tris per point).
pub fn evaluate_pointcloud(pc: &PointCloudData) -> MeshData {
    let mut out = empty_mesh(&pc.name, pc.materials.clone());
    const OCT_VERTS: [[f32; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    const OCT_FACES: [[u32; 3]; 8] = [
        [4, 0, 2], [4, 2, 1], [4, 1, 3], [4, 3, 0],
        [5, 2, 0], [5, 1, 2], [5, 3, 1], [5, 0, 3],
    ];

    for (i, &c) in pc.positions.iter().take(25_000).enumerate() {
        let r = pc.radii.get(i).copied().unwrap_or(0.03).max(0.002);
        let base = out.positions.len() as u32;
        for v in &OCT_VERTS {
            out.positions.push([c[0] + v[0] * r, c[1] + v[1] * r, c[2] + v[2] * r]);
        }
        for f in &OCT_FACES {
            out.corner_verts
                .extend_from_slice(&[base + f[0], base + f[1], base + f[2]]);
            out.face_offsets.push(out.corner_verts.len() as u32);
            out.face_sharp.push(false);
            out.face_material_indices.push(0);
        }
    }
    out
}

/// Evaluates `OB_CURVES` (Blender 3.3+ Hair/Curves) into 4-sided tube ribbons.
pub fn evaluate_hair_curves(hc: &HairCurvesData) -> MeshData {
    let mut out = empty_mesh(&hc.name, hc.materials.clone());
    for w in hc.curve_offsets.windows(2) {
        let s = w[0] as usize;
        let e = (w[1] as usize).min(hc.positions.len());
        if e <= s + 1 {
            continue;
        }
        sweep_polyline_tube(&hc.positions[s..e], &hc.radii[s..e], false, 0, &mut out);
    }
    out
}

/// Evaluates `OB_GPENCIL_LEGACY` strokes into 4-sided stroked tubes.
pub fn evaluate_gpencil(gp: &GreasePencilData) -> MeshData {
    let mut out = empty_mesh(&gp.name, gp.materials.clone());
    for st in &gp.strokes {
        sweep_polyline_tube(&st.points, &st.radii, st.cyclic, st.material_slot, &mut out);
    }
    out
}

fn sweep_polyline_tube(
    pts: &[[f32; 3]],
    radii: &[f32],
    cyclic: bool,
    mat_slot: u16,
    out: &mut MeshData,
) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    let sides = 4usize;
    let base = out.positions.len() as u32;
    for i in 0..n {
        let p = pts[i];
        let prev = if i > 0 { pts[i - 1] } else { p };
        let next = if i + 1 < n { pts[i + 1] } else { p };
        let t = normalize3(sub3(next, prev));
        let up = if t[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        let u = normalize3(cross3(up, t));
        let v = normalize3(cross3(t, u));
        let r = radii.get(i).copied().unwrap_or(0.015).max(0.001);
        for s in 0..sides {
            let ang = (s as f32) * std::f32::consts::TAU / (sides as f32);
            let ca = ang.cos() * r;
            let sa = ang.sin() * r;
            out.positions.push([
                p[0] + u[0] * ca + v[0] * sa,
                p[1] + u[1] * ca + v[1] * sa,
                p[2] + u[2] * ca + v[2] * sa,
            ]);
        }
    }
    let segs = if cyclic { n } else { n - 1 };
    for i in 0..segs {
        let j = (i + 1) % n;
        let r0 = base + (i * sides) as u32;
        let r1 = base + (j * sides) as u32;
        for s in 0..sides as u32 {
            let sn = (s + 1) % sides as u32;
            out.corner_verts
                .extend_from_slice(&[r0 + s, r0 + sn, r1 + sn, r1 + s]);
            out.face_offsets.push(out.corner_verts.len() as u32);
            out.face_sharp.push(false);
            out.face_material_indices.push(mat_slot);
        }
    }
}
