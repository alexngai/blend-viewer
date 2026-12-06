//! Evaluates Blender `CurveData` (Bezier, Poly, NURBS) and `FontData` (3D Text)
//! into clean `MeshData` geometry in Blender Z-up local space.

use std::f32::consts::TAU;

use blend_scene::{CurveData, FontData, MeshData, SplineData};

use crate::math::{cross3, dot3, len3, normalize3, sub3};

struct SamplePoint {
    pos: [f32; 3],
    radius: f32,
}

/// Evaluates a [`CurveData`] into a [`MeshData`] (tube sweep, extruded ribbon, or 2D filled cap).
pub fn evaluate_curve(curve: &CurveData) -> MeshData {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut face_offsets: Vec<u32> = vec![0];
    let mut corner_verts: Vec<u32> = Vec::new();
    let mut corner_uvs: Vec<[f32; 2]> = Vec::new();
    let mut face_sharp: Vec<bool> = Vec::new();
    let mut face_material_indices: Vec<u16> = Vec::new();

    for spline in &curve.splines {
        let (samples, cyclic, mat_slot) = sample_spline(spline, curve.is_3d);
        if samples.len() < 2 {
            continue;
        }

        if curve.bevel_depth > 1e-5 {
            // Swept circular tube with twist-free parallel-transport (Bishop) frames
            let sides = (4 + 2 * (curve.bevel_resolution as usize)).clamp(4, 32);
            sweep_tube(
                &samples,
                cyclic,
                curve.bevel_depth,
                sides,
                curve.fill_caps && !cyclic,
                mat_slot,
                &mut positions,
                &mut face_offsets,
                &mut corner_verts,
                &mut corner_uvs,
                &mut face_sharp,
                &mut face_material_indices,
            );
        } else if !curve.is_3d && (curve.fill_front || curve.fill_back || curve.extrude > 1e-5) {
            // 2D filled / extruded shape
            build_2d_extruded_or_filled(
                &samples,
                cyclic,
                curve.extrude,
                curve.fill_front,
                curve.fill_back,
                mat_slot,
                &mut positions,
                &mut face_offsets,
                &mut corner_verts,
                &mut corner_uvs,
                &mut face_sharp,
                &mut face_material_indices,
            );
        } else if curve.extrude > 1e-5 {
            // 3D ribbon extrusion along local Z
            build_ribbon_extrude(
                &samples,
                cyclic,
                curve.extrude,
                mat_slot,
                &mut positions,
                &mut face_offsets,
                &mut corner_verts,
                &mut corner_uvs,
                &mut face_sharp,
                &mut face_material_indices,
            );
        } else {
            // Bare curve with zero bevel & zero extrude: emit a thin visible 6-sided wire tube
            sweep_tube(
                &samples,
                cyclic,
                0.015,
                6,
                !cyclic,
                mat_slot,
                &mut positions,
                &mut face_offsets,
                &mut corner_verts,
                &mut corner_uvs,
                &mut face_sharp,
                &mut face_material_indices,
            );
        }
    }

    MeshData {
        name: curve.name.clone(),
        positions,
        face_offsets,
        corner_verts,
        corner_uvs: Some(corner_uvs),
        corner_colors: None,
        face_sharp,
        face_material_indices,
        materials: curve.materials.clone(),
        mesh_era: 2,
        vertex_group_names: Vec::new(),
        deform_weights: Vec::new(),
        edges: Vec::new(),
        shape_keys: Vec::new(),
    }
}

fn sample_spline(spline: &SplineData, is_3d: bool) -> (Vec<SamplePoint>, bool, u16) {
    match spline {
        SplineData::Poly {
            points,
            radii,
            cyclic,
            material_slot,
        } => {
            let out = points
                .iter()
                .enumerate()
                .map(|(i, &p)| SamplePoint {
                    pos: p,
                    radius: radii.get(i).copied().unwrap_or(1.0),
                })
                .collect();
            (flatten_if_2d(out, is_3d), *cyclic, *material_slot)
        }
        SplineData::Bezier {
            points,
            cyclic,
            resolution,
            material_slot,
        } => {
            let n = points.len();
            if n < 2 {
                return (Vec::new(), *cyclic, *material_slot);
            }
            let steps = (*resolution as usize).clamp(1, 64);
            let seg_count = if *cyclic { n } else { n - 1 };
            let mut out = Vec::with_capacity(seg_count * steps + 1);
            for s in 0..seg_count {
                let a = &points[s];
                let b = &points[(s + 1) % n];
                let limit = if !*cyclic && s == seg_count - 1 {
                    steps + 1
                } else {
                    steps
                };
                for k in 0..limit {
                    let t = (k as f32) / (steps as f32);
                    let pos = eval_cubic_bezier(a.co, a.handle_right, b.handle_left, b.co, t);
                    let radius = a.radius * (1.0 - t) + b.radius * t;
                    out.push(SamplePoint { pos, radius });
                }
            }
            (flatten_if_2d(out, is_3d), *cyclic, *material_slot)
        }
        SplineData::Nurbs {
            points,
            radii,
            order,
            cyclic,
            endpoint,
            resolution,
            knots,
            material_slot,
            ..
        } => {
            let out = sample_nurbs(points, radii, *order as usize, *cyclic, *endpoint, *resolution as usize, knots);
            (flatten_if_2d(out, is_3d), *cyclic, *material_slot)
        }
    }
}

fn flatten_if_2d(mut pts: Vec<SamplePoint>, is_3d: bool) -> Vec<SamplePoint> {
    if !is_3d {
        for p in &mut pts {
            p.pos[2] = 0.0;
        }
    }
    pts
}

fn eval_cubic_bezier(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], t: f32) -> [f32; 3] {
    let u = 1.0 - t;
    let b0 = u * u * u;
    let b1 = 3.0 * u * u * t;
    let b2 = 3.0 * u * t * t;
    let b3 = t * t * t;
    [
        b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
        b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
        b0 * p0[2] + b1 * p1[2] + b2 * p2[2] + b3 * p3[2],
    ]
}

fn sample_nurbs(
    points: &[[f32; 4]],
    radii: &[f32],
    order_in: usize,
    cyclic: bool,
    endpoint: bool,
    resolution: usize,
    stored_knots: &[f32],
) -> Vec<SamplePoint> {
    let n_orig = points.len();
    if n_orig < 2 {
        return Vec::new();
    }
    let order = order_in.clamp(2, n_orig);
    let degree = order - 1;

    // Expand control points for cyclic NURBS
    let mut ctrl: Vec<[f32; 4]> = points.to_vec();
    let mut ctrl_r: Vec<f32> = (0..n_orig)
        .map(|i| radii.get(i).copied().unwrap_or(1.0))
        .collect();
    if cyclic {
        for i in 0..degree {
            ctrl.push(points[i % n_orig]);
            ctrl_r.push(ctrl_r[i % n_orig]);
        }
    }
    let n = ctrl.len();
    let knot_count = n + order;

    // Use stored knot vector if valid length, else synthesize uniform/clamped knot vector
    let knots: Vec<f32> = if stored_knots.len() >= knot_count {
        stored_knots[..knot_count].to_vec()
    } else if endpoint && !cyclic {
        let mut kv = Vec::with_capacity(knot_count);
        for i in 0..knot_count {
            if i < order {
                kv.push(0.0);
            } else if i >= n {
                kv.push((n - degree) as f32);
            } else {
                kv.push((i - degree) as f32);
            }
        }
        kv
    } else {
        (0..knot_count).map(|i| i as f32).collect()
    };

    let t_min = knots[degree];
    let t_max = knots[n];
    if (t_max - t_min).abs() < 1e-8 {
        return points
            .iter()
            .enumerate()
            .map(|(i, p)| SamplePoint {
                pos: [p[0], p[1], p[2]],
                radius: radii.get(i).copied().unwrap_or(1.0),
            })
            .collect();
    }

    let segs = if cyclic { n_orig } else { n_orig - 1 };
    let total_steps = (segs * resolution.clamp(2, 32)).clamp(4, 512);
    let sample_count = if cyclic { total_steps } else { total_steps + 1 };

    let mut basis = vec![0.0f32; order + 1];
    let mut out = Vec::with_capacity(sample_count);

    for s in 0..sample_count {
        let frac = (s as f32) / (total_steps as f32);
        let mut u = t_min + frac * (t_max - t_min);
        if u >= t_max {
            u = t_max - 1e-6 * (t_max - t_min).max(1.0);
        }

        // Find knot span
        let mut span = degree;
        while span + 1 < n && u >= knots[span + 1] {
            span += 1;
        }

        // Cox-de Boor basis evaluation
        basis.fill(0.0);
        basis[0] = 1.0;
        for d in 1..=degree {
            let mut saved = 0.0f32;
            for r in 0..d {
                let left = u - knots[span + 1 + r - d];
                let right = knots[span + 1 + r] - u;
                let denom = left + right;
                let temp = if denom.abs() > 1e-10 {
                    basis[r] / denom
                } else {
                    0.0
                };
                basis[r] = saved + right * temp;
                saved = left * temp;
            }
            basis[d] = saved;
        }

        let mut wx = 0.0f32;
        let mut wy = 0.0f32;
        let mut wz = 0.0f32;
        let mut wsum = 0.0f32;
        let mut rsum = 0.0f32;

        for r in 0..=degree {
            let idx = span - degree + r;
            let b = basis[r];
            let p = ctrl[idx];
            let bw = b * p[3];
            wx += bw * p[0];
            wy += bw * p[1];
            wz += bw * p[2];
            wsum += bw;
            rsum += b * ctrl_r[idx];
        }

        if wsum.abs() > 1e-8 {
            out.push(SamplePoint {
                pos: [wx / wsum, wy / wsum, wz / wsum],
                radius: rsum,
            });
        }
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn sweep_tube(
    samples: &[SamplePoint],
    cyclic: bool,
    bevel_depth: f32,
    sides: usize,
    fill_caps: bool,
    mat_slot: u16,
    positions: &mut Vec<[f32; 3]>,
    face_offsets: &mut Vec<u32>,
    corner_verts: &mut Vec<u32>,
    corner_uvs: &mut Vec<[f32; 2]>,
    face_sharp: &mut Vec<bool>,
    face_material_indices: &mut Vec<u16>,
) {
    let n = samples.len();
    if n < 2 {
        return;
    }

    // Compute smooth tangents along the polyline
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let prev = if i == 0 {
            if cyclic {
                samples[n - 1].pos
            } else {
                samples[0].pos
            }
        } else {
            samples[i - 1].pos
        };
        let next = if i + 1 == n {
            if cyclic {
                samples[0].pos
            } else {
                samples[n - 1].pos
            }
        } else {
            samples[i + 1].pos
        };
        let d = sub3(next, prev);
        let t = if len3(d) > 1e-7 {
            normalize3(d)
        } else if i > 0 {
            tangents[i - 1]
        } else {
            [0.0, 0.0, 1.0]
        };
        tangents.push(t);
    }

    // Initial Bishop frame perpendicular to tangents[0]
    let t0 = tangents[0];
    let up_ref = if t0[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let mut normal = normalize3(cross3(up_ref, t0));
    let mut binormal = normalize3(cross3(t0, normal));

    let base_v = positions.len() as u32;
    let mut ring_u = Vec::with_capacity(n);
    let mut accum_len = 0.0f32;

    for i in 0..n {
        if i > 0 {
            accum_len += len3(sub3(samples[i].pos, samples[i - 1].pos));
            // Parallel-transport previous normal onto plane perpendicular to tangents[i]
            let ti = tangents[i];
            let dot_nt = dot3(normal, ti);
            let proj = [
                normal[0] - ti[0] * dot_nt,
                normal[1] - ti[1] * dot_nt,
                normal[2] - ti[2] * dot_nt,
            ];
            if len3(proj) > 1e-6 {
                normal = normalize3(proj);
                binormal = normalize3(cross3(ti, normal));
            }
        }
        ring_u.push(accum_len);
        let r = bevel_depth * samples[i].radius.max(0.01);
        let c = samples[i].pos;
        for s in 0..sides {
            let ang = (s as f32 / sides as f32) * TAU;
            let ca = ang.cos() * r;
            let sa = ang.sin() * r;
            positions.push([
                c[0] + normal[0] * ca + binormal[0] * sa,
                c[1] + normal[1] * ca + binormal[1] * sa,
                c[2] + normal[2] * ca + binormal[2] * sa,
            ]);
        }
    }

    let segs = if cyclic { n } else { n - 1 };
    let total_len = accum_len.max(1e-4);
    for i in 0..segs {
        let i_next = (i + 1) % n;
        let u0 = ring_u[i] / total_len;
        let u1 = if i + 1 == n { 1.0 } else { ring_u[i_next] / total_len };
        for s in 0..sides {
            let s_next = (s + 1) % sides;
            let v00 = base_v + (i * sides + s) as u32;
            let v01 = base_v + (i * sides + s_next) as u32;
            let v11 = base_v + (i_next * sides + s_next) as u32;
            let v10 = base_v + (i_next * sides + s) as u32;

            let tv0 = s as f32 / sides as f32;
            let tv1 = (s + 1) as f32 / sides as f32;

            corner_verts.extend_from_slice(&[v00, v10, v11, v01]);
            corner_uvs.extend_from_slice(&[[u0, tv0], [u1, tv0], [u1, tv1], [u0, tv1]]);
            face_offsets.push(corner_verts.len() as u32);
            face_sharp.push(false);
            face_material_indices.push(mat_slot);
        }
    }

    if fill_caps && sides >= 3 {
        // Start cap (reversed winding to face outward along -tangent)
        for s in (0..sides).rev() {
            corner_verts.push(base_v + s as u32);
            corner_uvs.push([0.5, 0.5]);
        }
        face_offsets.push(corner_verts.len() as u32);
        face_sharp.push(true);
        face_material_indices.push(mat_slot);

        // End cap
        let end_ring = base_v + ((n - 1) * sides) as u32;
        for s in 0..sides {
            corner_verts.push(end_ring + s as u32);
            corner_uvs.push([0.5, 0.5]);
        }
        face_offsets.push(corner_verts.len() as u32);
        face_sharp.push(true);
        face_material_indices.push(mat_slot);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_2d_extruded_or_filled(
    samples: &[SamplePoint],
    cyclic: bool,
    extrude: f32,
    fill_front: bool,
    fill_back: bool,
    mat_slot: u16,
    positions: &mut Vec<[f32; 3]>,
    face_offsets: &mut Vec<u32>,
    corner_verts: &mut Vec<u32>,
    corner_uvs: &mut Vec<[f32; 2]>,
    face_sharp: &mut Vec<bool>,
    face_material_indices: &mut Vec<u16>,
) {
    let n = samples.len();
    if n < 3 {
        return;
    }

    // Compute 2D signed area in XY to ensure CCW orientation for +Z cap
    let mut area2 = 0.0f32;
    for i in 0..n {
        let a = samples[i].pos;
        let b = samples[(i + 1) % n].pos;
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    let ccw = area2 >= 0.0;

    let half_z = extrude;
    let base_top = positions.len() as u32;
    for s in samples {
        positions.push([s.pos[0], s.pos[1], half_z]);
    }

    if half_z > 1e-5 {
        let base_bot = positions.len() as u32;
        for s in samples {
            positions.push([s.pos[0], s.pos[1], -half_z]);
        }

        // Side extrusion wall quads
        let segs = if cyclic { n } else { n - 1 };
        for i in 0..segs {
            let j = (i + 1) % n;
            let (i0, i1) = if ccw { (i, j) } else { (j, i) };
            let t0 = base_top + i0 as u32;
            let t1 = base_top + i1 as u32;
            let b0 = base_bot + i0 as u32;
            let b1 = base_bot + i1 as u32;
            corner_verts.extend_from_slice(&[b0, b1, t1, t0]);
            corner_uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
            face_offsets.push(corner_verts.len() as u32);
            face_sharp.push(false);
            face_material_indices.push(mat_slot);
        }

        if cyclic && fill_front {
            for k in 0..n {
                let idx = if ccw { k } else { n - 1 - k };
                corner_verts.push(base_top + idx as u32);
                corner_uvs.push([samples[idx].pos[0], samples[idx].pos[1]]);
            }
            face_offsets.push(corner_verts.len() as u32);
            face_sharp.push(true);
            face_material_indices.push(mat_slot);
        }
        if cyclic && fill_back {
            for k in 0..n {
                let idx = if ccw { n - 1 - k } else { k };
                corner_verts.push(base_bot + idx as u32);
                corner_uvs.push([samples[idx].pos[0], samples[idx].pos[1]]);
            }
            face_offsets.push(corner_verts.len() as u32);
            face_sharp.push(true);
            face_material_indices.push(mat_slot);
        }
    } else if cyclic && (fill_front || fill_back) {
        // Flat 2D filled cap
        for k in 0..n {
            let idx = if ccw { k } else { n - 1 - k };
            corner_verts.push(base_top + idx as u32);
            corner_uvs.push([samples[idx].pos[0], samples[idx].pos[1]]);
        }
        face_offsets.push(corner_verts.len() as u32);
        face_sharp.push(true);
        face_material_indices.push(mat_slot);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_ribbon_extrude(
    samples: &[SamplePoint],
    cyclic: bool,
    extrude: f32,
    mat_slot: u16,
    positions: &mut Vec<[f32; 3]>,
    face_offsets: &mut Vec<u32>,
    corner_verts: &mut Vec<u32>,
    corner_uvs: &mut Vec<[f32; 2]>,
    face_sharp: &mut Vec<bool>,
    face_material_indices: &mut Vec<u16>,
) {
    let n = samples.len();
    let base_top = positions.len() as u32;
    for s in samples {
        positions.push([s.pos[0], s.pos[1], s.pos[2] + extrude]);
    }
    let base_bot = positions.len() as u32;
    for s in samples {
        positions.push([s.pos[0], s.pos[1], s.pos[2] - extrude]);
    }
    let segs = if cyclic { n } else { n - 1 };
    for i in 0..segs {
        let j = (i + 1) % n;
        corner_verts.extend_from_slice(&[
            base_bot + i as u32,
            base_bot + j as u32,
            base_top + j as u32,
            base_top + i as u32,
        ]);
        corner_uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        face_offsets.push(corner_verts.len() as u32);
        face_sharp.push(false);
        face_material_indices.push(mat_slot);
    }
}

// ============================================================================
// Clean-room 3D Vector Stroked-Box Glyph Evaluator for `OB_FONT`
// ============================================================================

/// Evaluates a Blender [`FontData`] (`OB_FONT`) into extruded 3D typography `MeshData`
/// using a compact, zero-dependency clean-room vector stroke font.
pub fn evaluate_font(font: &FontData) -> MeshData {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut face_offsets: Vec<u32> = vec![0];
    let mut corner_verts: Vec<u32> = Vec::new();
    let mut corner_uvs: Vec<[f32; 2]> = Vec::new();
    let mut face_sharp: Vec<bool> = Vec::new();
    let mut face_material_indices: Vec<u16> = Vec::new();

    let scale = font.font_size;
    let char_advance = 0.62 * font.spacing * scale;
    let line_step = 1.15 * font.line_dist * scale;
    let stroke_r = (0.055 * scale).max(font.bevel_depth * 0.5);
    let half_depth = font.extrude.max(0.03 * scale);

    for (line_idx, line) in font.body.lines().enumerate() {
        let line_width = (line.chars().count() as f32) * char_advance;
        let x_start = font.offset_x
            + match font.align_x {
                1 => -line_width * 0.5, // Center
                2 => -line_width,       // Right
                _ => 0.0,               // Left
            };
        let y_base = font.offset_y - (line_idx as f32) * line_step;

        for (ci, ch) in line.chars().enumerate() {
            let ox = x_start + (ci as f32) * char_advance;
            let strokes = glyph_strokes(ch.to_ascii_uppercase());
            for &(x0, y0, x1, y1) in strokes {
                let a = [ox + x0 * 0.48 * scale, y_base + y0 * 0.72 * scale, 0.0];
                let b = [ox + x1 * 0.48 * scale, y_base + y1 * 0.72 * scale, 0.0];
                push_extruded_stroke_box(
                    a,
                    b,
                    stroke_r,
                    half_depth,
                    &mut positions,
                    &mut face_offsets,
                    &mut corner_verts,
                    &mut corner_uvs,
                    &mut face_sharp,
                    &mut face_material_indices,
                );
            }
        }
    }

    MeshData {
        name: font.name.clone(),
        positions,
        face_offsets,
        corner_verts,
        corner_uvs: Some(corner_uvs),
        corner_colors: None,
        face_sharp,
        face_material_indices,
        materials: font.materials.clone(),
        mesh_era: 2,
        vertex_group_names: Vec::new(),
        deform_weights: Vec::new(),
        edges: Vec::new(),
        shape_keys: Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)]
fn push_extruded_stroke_box(
    a: [f32; 3],
    b: [f32; 3],
    half_w: f32,
    half_z: f32,
    positions: &mut Vec<[f32; 3]>,
    face_offsets: &mut Vec<u32>,
    corner_verts: &mut Vec<u32>,
    corner_uvs: &mut Vec<[f32; 2]>,
    face_sharp: &mut Vec<bool>,
    face_material_indices: &mut Vec<u16>,
) {
    let dir = sub3(b, a);
    let l = len3(dir);
    if l < 1e-5 {
        return;
    }
    let tx = dir[0] / l;
    let ty = dir[1] / l;
    let nx = -ty * half_w;
    let ny = tx * half_w;
    // Slight cap extension so stroke joints overlap cleanly without gaps
    let ex = tx * half_w * 0.65;
    let ey = ty * half_w * 0.65;

    let a_ext = [a[0] - ex, a[1] - ey];
    let b_ext = [b[0] + ex, b[1] + ey];

    let base = positions.len() as u32;
    let corners_2d = [
        [a_ext[0] - nx, a_ext[1] - ny],
        [b_ext[0] - nx, b_ext[1] - ny],
        [b_ext[0] + nx, b_ext[1] + ny],
        [a_ext[0] + nx, a_ext[1] + ny],
    ];
    for c in &corners_2d {
        positions.push([c[0], c[1], -half_z]);
    }
    for c in &corners_2d {
        positions.push([c[0], c[1], half_z]);
    }

    let quads = [
        [4, 5, 6, 7], // front (+Z)
        [3, 2, 1, 0], // back (-Z)
        [0, 1, 5, 4], // side 0
        [1, 2, 6, 5], // side 1
        [2, 3, 7, 6], // side 2
        [3, 0, 4, 7], // side 3
    ];
    for q in quads {
        for v in q {
            corner_verts.push(base + v);
        }
        corner_uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        face_offsets.push(corner_verts.len() as u32);
        face_sharp.push(true);
        face_material_indices.push(0);
    }
}

/// Compact clean-room unit-box `[0..1]x[0..1]` stroke definitions for uppercase ASCII + digits.
fn glyph_strokes(c: char) -> &'static [(f32, f32, f32, f32)] {
    match c {
        'A' => &[(0.0, 0.0, 0.5, 1.0), (0.5, 1.0, 1.0, 0.0), (0.2, 0.38, 0.8, 0.38)],
        'B' => &[
            (0.0, 0.0, 0.0, 1.0),
            (0.0, 1.0, 0.72, 1.0),
            (0.72, 1.0, 0.9, 0.78),
            (0.9, 0.78, 0.72, 0.52),
            (0.0, 0.52, 0.72, 0.52),
            (0.72, 0.52, 0.95, 0.26),
            (0.95, 0.26, 0.72, 0.0),
            (0.0, 0.0, 0.72, 0.0),
        ],
        'C' => &[(1.0, 0.82, 0.72, 1.0), (0.72, 1.0, 0.22, 1.0), (0.22, 1.0, 0.0, 0.75), (0.0, 0.75, 0.0, 0.25), (0.0, 0.25, 0.22, 0.0), (0.22, 0.0, 0.72, 0.0), (0.72, 0.0, 1.0, 0.18)],
        'D' => &[(0.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.65, 1.0), (0.65, 1.0, 1.0, 0.72), (1.0, 0.72, 1.0, 0.28), (1.0, 0.28, 0.65, 0.0), (0.65, 0.0, 0.0, 0.0)],
        'E' => &[(0.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.95, 1.0), (0.0, 0.52, 0.78, 0.52), (0.0, 0.0, 0.95, 0.0)],
        'F' => &[(0.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.95, 1.0), (0.0, 0.52, 0.75, 0.52)],
        'G' => &[(1.0, 0.82, 0.72, 1.0), (0.72, 1.0, 0.22, 1.0), (0.22, 1.0, 0.0, 0.75), (0.0, 0.75, 0.0, 0.25), (0.0, 0.25, 0.22, 0.0), (0.22, 0.0, 0.85, 0.0), (0.85, 0.0, 1.0, 0.25), (1.0, 0.25, 1.0, 0.48), (1.0, 0.48, 0.55, 0.48)],
        'H' => &[(0.0, 0.0, 0.0, 1.0), (1.0, 0.0, 1.0, 1.0), (0.0, 0.52, 1.0, 0.52)],
        'I' => &[(0.2, 1.0, 0.8, 1.0), (0.5, 0.0, 0.5, 1.0), (0.2, 0.0, 0.8, 0.0)],
        'J' => &[(0.2, 1.0, 0.95, 1.0), (0.75, 1.0, 0.75, 0.22), (0.75, 0.22, 0.5, 0.0), (0.5, 0.0, 0.18, 0.0), (0.18, 0.0, 0.0, 0.22)],
        'K' => &[(0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 0.0, 0.48), (0.28, 0.62, 1.0, 0.0)],
        'L' => &[(0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 0.95, 0.0)],
        'M' => &[(0.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.5, 0.38), (0.5, 0.38, 1.0, 1.0), (1.0, 1.0, 1.0, 0.0)],
        'N' => &[(0.0, 0.0, 0.0, 1.0), (0.0, 1.0, 1.0, 0.0), (1.0, 0.0, 1.0, 1.0)],
        'O' | '0' => &[(0.22, 1.0, 0.78, 1.0), (0.78, 1.0, 1.0, 0.75), (1.0, 0.75, 1.0, 0.25), (1.0, 0.25, 0.78, 0.0), (0.78, 0.0, 0.22, 0.0), (0.22, 0.0, 0.0, 0.25), (0.0, 0.25, 0.0, 0.75), (0.0, 0.75, 0.22, 1.0)],
        'P' => &[(0.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.75, 1.0), (0.75, 1.0, 0.95, 0.78), (0.95, 0.78, 0.75, 0.52), (0.75, 0.52, 0.0, 0.52)],
        'Q' => &[(0.22, 1.0, 0.78, 1.0), (0.78, 1.0, 1.0, 0.75), (1.0, 0.75, 1.0, 0.25), (1.0, 0.25, 0.78, 0.0), (0.78, 0.0, 0.22, 0.0), (0.22, 0.0, 0.0, 0.25), (0.0, 0.25, 0.0, 0.75), (0.0, 0.75, 0.22, 1.0), (0.62, 0.28, 1.0, -0.05)],
        'R' => &[(0.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.75, 1.0), (0.75, 1.0, 0.95, 0.78), (0.95, 0.78, 0.75, 0.52), (0.75, 0.52, 0.0, 0.52), (0.52, 0.52, 0.98, 0.0)],
        'S' => &[(0.95, 0.85, 0.72, 1.0), (0.72, 1.0, 0.25, 1.0), (0.25, 1.0, 0.05, 0.78), (0.05, 0.78, 0.25, 0.55), (0.25, 0.55, 0.75, 0.45), (0.75, 0.45, 0.95, 0.22), (0.95, 0.22, 0.75, 0.0), (0.75, 0.0, 0.22, 0.0), (0.22, 0.0, 0.0, 0.16)],
        'T' => &[(0.0, 1.0, 1.0, 1.0), (0.5, 1.0, 0.5, 0.0)],
        'U' => &[(0.0, 1.0, 0.0, 0.24), (0.0, 0.24, 0.24, 0.0), (0.24, 0.0, 0.76, 0.0), (0.76, 0.0, 1.0, 0.24), (1.0, 0.24, 1.0, 1.0)],
        'V' => &[(0.0, 1.0, 0.5, 0.0), (0.5, 0.0, 1.0, 1.0)],
        'W' => &[(0.0, 1.0, 0.22, 0.0), (0.22, 0.0, 0.5, 0.58), (0.5, 0.58, 0.78, 0.0), (0.78, 0.0, 1.0, 1.0)],
        'X' => &[(0.0, 1.0, 1.0, 0.0), (0.0, 0.0, 1.0, 1.0)],
        'Y' => &[(0.0, 1.0, 0.5, 0.5), (1.0, 1.0, 0.5, 0.5), (0.5, 0.5, 0.5, 0.0)],
        'Z' => &[(0.0, 1.0, 1.0, 1.0), (1.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)],
        '1' => &[(0.22, 0.8, 0.52, 1.0), (0.52, 1.0, 0.52, 0.0), (0.2, 0.0, 0.85, 0.0)],
        '2' => &[(0.05, 0.78, 0.28, 1.0), (0.28, 1.0, 0.75, 1.0), (0.75, 1.0, 0.95, 0.75), (0.95, 0.75, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)],
        '3' => &[(0.05, 0.85, 0.28, 1.0), (0.28, 1.0, 0.78, 1.0), (0.78, 1.0, 0.95, 0.76), (0.95, 0.76, 0.72, 0.52), (0.35, 0.52, 0.72, 0.52), (0.72, 0.52, 0.95, 0.26), (0.95, 0.26, 0.75, 0.0), (0.75, 0.0, 0.25, 0.0), (0.25, 0.0, 0.0, 0.16)],
        '4' => &[(0.78, 0.0, 0.78, 1.0), (0.78, 1.0, 0.0, 0.34), (0.0, 0.34, 1.0, 0.34)],
        '5' => &[(0.95, 1.0, 0.05, 1.0), (0.05, 1.0, 0.05, 0.55), (0.05, 0.55, 0.72, 0.55), (0.72, 0.55, 0.95, 0.32), (0.95, 0.32, 0.72, 0.0), (0.72, 0.0, 0.05, 0.0)],
        '6' => &[(0.85, 1.0, 0.25, 1.0), (0.25, 1.0, 0.0, 0.68), (0.0, 0.68, 0.0, 0.22), (0.0, 0.22, 0.25, 0.0), (0.25, 0.0, 0.75, 0.0), (0.75, 0.0, 0.95, 0.25), (0.95, 0.25, 0.75, 0.52), (0.75, 0.52, 0.0, 0.52)],
        '7' => &[(0.0, 1.0, 1.0, 1.0), (1.0, 1.0, 0.35, 0.0)],
        '8' => &[(0.22, 1.0, 0.78, 1.0), (0.78, 1.0, 0.95, 0.76), (0.95, 0.76, 0.78, 0.52), (0.78, 0.52, 0.22, 0.52), (0.22, 0.52, 0.05, 0.76), (0.05, 0.76, 0.22, 1.0), (0.22, 0.52, 0.0, 0.26), (0.0, 0.26, 0.22, 0.0), (0.22, 0.0, 0.78, 0.0), (0.78, 0.0, 1.0, 0.26), (1.0, 0.26, 0.78, 0.52)],
        '9' => &[(0.95, 0.5, 0.25, 0.5), (0.25, 0.5, 0.05, 0.75), (0.05, 0.75, 0.25, 1.0), (0.25, 1.0, 0.75, 1.0), (0.75, 1.0, 0.95, 0.75), (0.95, 0.75, 0.95, 0.22), (0.95, 0.22, 0.72, 0.0), (0.72, 0.0, 0.15, 0.0)],
        '-' => &[(0.15, 0.5, 0.85, 0.5)],
        '_' => &[(0.0, 0.0, 1.0, 0.0)],
        '.' => &[(0.45, 0.0, 0.55, 0.1)],
        '!' => &[(0.5, 1.0, 0.5, 0.28), (0.5, 0.1, 0.5, 0.0)],
        '/' => &[(0.1, 0.0, 0.9, 1.0)],
        ':' => &[(0.5, 0.72, 0.5, 0.62), (0.5, 0.24, 0.5, 0.14)],
        _ => &[],
    }
}
