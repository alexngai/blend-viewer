//! Polygon triangulation: fast triangle/quad paths + ear-clipping for 5+ vertex n-gons.

use crate::math::{cross3, dot3, len3, newell_normal, normalize3, sub3};

/// Triangulates a single polygon defined by 3D vertex positions.
/// Returns local corner index triples `(i, j, k)` in `0..pts.len()`.
pub fn triangulate_polygon(pts: &[[f32; 3]], out: &mut Vec<[usize; 3]>) {
    let n = pts.len();
    if n < 3 {
        return;
    }
    if n == 3 {
        out.push([0, 1, 2]);
        return;
    }
    if n == 4 {
        triangulate_quad(pts, out);
        return;
    }
    // ponytail: ear clipping is O(n^2); past this size a hostile n-gon freezes the page, so
    // fan instead (exact for convex caps, the usual huge n-gon). Raise it if concave giants matter.
    if n > MAX_EAR_CLIP_CORNERS {
        out.extend((1..n - 1).map(|i| [0, i, i + 1]));
        return;
    }
    triangulate_ngon_ear_clip(pts, out);
}

const MAX_EAR_CLIP_CORNERS: usize = 1024;

fn triangulate_quad(pts: &[[f32; 3]], out: &mut Vec<[usize; 3]>) {
    let n_ref = normalize3(newell_normal(pts));

    // Split option A: (0,1,2) + (0,2,3)
    let n_a1 = cross3(sub3(pts[1], pts[0]), sub3(pts[2], pts[0]));
    let n_a2 = cross3(sub3(pts[2], pts[0]), sub3(pts[3], pts[0]));
    let valid_a = dot3(n_a1, n_ref) >= -1e-6 && dot3(n_a2, n_ref) >= -1e-6;

    // Split option B: (0,1,3) + (1,2,3)
    let n_b1 = cross3(sub3(pts[1], pts[0]), sub3(pts[3], pts[0]));
    let n_b2 = cross3(sub3(pts[2], pts[1]), sub3(pts[3], pts[1]));
    let valid_b = dot3(n_b1, n_ref) >= -1e-6 && dot3(n_b2, n_ref) >= -1e-6;

    let use_b = match (valid_a, valid_b) {
        (true, false) => false,
        (false, true) => true,
        _ => {
            // Both convex (or degenerate): pick the shorter diagonal to avoid sliver triangles
            let d_ac = len3(sub3(pts[2], pts[0]));
            let d_bd = len3(sub3(pts[3], pts[1]));
            d_bd < d_ac
        }
    };

    if use_b {
        out.push([0, 1, 3]);
        out.push([1, 2, 3]);
    } else {
        out.push([0, 1, 2]);
        out.push([0, 2, 3]);
    }
}

fn triangulate_ngon_ear_clip(pts: &[[f32; 3]], out: &mut Vec<[usize; 3]>) {
    let n = pts.len();
    let normal = normalize3(newell_normal(pts));

    // Build orthonormal 2D projection frame (u, v) on the polygon's plane
    let ref_axis = if normal[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = normalize3(cross3(normal, ref_axis));
    let v = cross3(normal, u);

    let origin = pts[0];
    let mut poly2d: Vec<[f32; 2]> = Vec::with_capacity(n);
    for &p in pts {
        let d = sub3(p, origin);
        poly2d.push([dot3(d, u), dot3(d, v)]);
    }

    // Ensure CCW signed area in 2D
    let mut area2 = 0.0f32;
    for i in 0..n {
        let a = poly2d[i];
        let b = poly2d[(i + 1) % n];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    let flip = area2 < 0.0;
    if flip {
        for p in &mut poly2d {
            p[0] = -p[0];
        }
    }

    let mut remaining: Vec<usize> = (0..n).collect();
    let mut guard = n * n + 4;

    while remaining.len() > 3 && guard > 0 {
        guard -= 1;
        let m = remaining.len();
        let mut ear_found = false;

        for idx in 0..m {
            let prev = remaining[(idx + m - 1) % m];
            let curr = remaining[idx];
            let next = remaining[(idx + 1) % m];

            let a = poly2d[prev];
            let b = poly2d[curr];
            let c = poly2d[next];

            // Must be strictly convex (CCW cross product > 0)
            let cross = cross2(a, b, c);
            if cross <= 1e-8 {
                continue;
            }

            // No other remaining vertex may lie inside triangle (a, b, c)
            let mut contains_other = false;
            for &other in &remaining {
                if other == prev || other == curr || other == next {
                    continue;
                }
                if point_in_tri_2d(poly2d[other], a, b, c) {
                    contains_other = true;
                    break;
                }
            }
            if contains_other {
                continue;
            }

            out.push([prev, curr, next]);
            remaining.remove(idx);
            ear_found = true;
            break;
        }

        if !ear_found {
            // Degenerate or self-intersecting polygon: relax convexity check to best ear
            let mut best_idx = 0usize;
            let mut best_area = f32::NEG_INFINITY;
            for idx in 0..m {
                let prev = remaining[(idx + m - 1) % m];
                let curr = remaining[idx];
                let next = remaining[(idx + 1) % m];
                let area = cross2(poly2d[prev], poly2d[curr], poly2d[next]);
                if area > best_area {
                    best_area = area;
                    best_idx = idx;
                }
            }
            let prev = remaining[(best_idx + m - 1) % m];
            let curr = remaining[best_idx];
            let next = remaining[(best_idx + 1) % m];
            out.push([prev, curr, next]);
            remaining.remove(best_idx);
        }
    }

    if remaining.len() == 3 {
        out.push([remaining[0], remaining[1], remaining[2]]);
    }
}

#[inline]
fn cross2(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
fn point_in_tri_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let eps = -1e-6;
    cross2(a, b, p) >= eps && cross2(b, c, p) >= eps && cross2(c, a, p) >= eps
}
