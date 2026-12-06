//! Minimal 3D vector and column-major 4x4 matrix math with Blender Z-up -> WebGL Y-up transforms.

/// Converts a 3D point or direction from Blender Z-up `(x, y, z)` to WebGL Y-up `(x, z, -y)`.
/// This is a pure rotation `R_x(-90°)` with determinant `+1` (preserves handedness & winding).
#[inline]
pub fn z_up_to_y_up(v: [f32; 3]) -> [f32; 3] {
    [v[0], v[2], -v[1]]
}

/// Column-major matrix for `R = R_x(-90°)` mapping `(x, y, z) -> (x, z, -y)`.
pub const R_ZUP_TO_YUP: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, // col 0: R * (1,0,0) = (1, 0, 0)
    0.0, 0.0, -1.0, 0.0, // col 1: R * (0,1,0) = (0, 0, -1)
    0.0, 1.0, 0.0, 0.0, // col 2: R * (0,0,1) = (0, 1, 0)
    0.0, 0.0, 0.0, 1.0, // col 3
];

/// Column-major matrix for `R^T = R_x(+90°)` mapping `(x, y, z) -> (x, -z, y)`.
pub const R_YUP_TO_ZUP: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, // col 0
    0.0, 0.0, 1.0, 0.0, // col 1
    0.0, -1.0, 0.0, 0.0, // col 2
    0.0, 0.0, 0.0, 1.0, // col 3
];

/// Column-major 4x4 matrix multiplication `a * b`.
pub fn mat4_mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            out[col * 4 + row] = a[row] * b[col * 4]
                + a[4 + row] * b[col * 4 + 1]
                + a[8 + row] * b[col * 4 + 2]
                + a[12 + row] * b[col * 4 + 3];
        }
    }
    out
}

/// Converts a Blender Z-up object world matrix for meshes whose local vertices were
/// converted with `z_up_to_y_up`: `M_yup = R * M_zup * R^T`.
pub fn mesh_matrix_zup_to_yup(m: &[f32; 16]) -> [f32; 16] {
    let rm = mat4_mul(&R_ZUP_TO_YUP, m);
    mat4_mul(&rm, &R_YUP_TO_ZUP)
}

/// Converts a Blender Z-up camera/light world matrix to WebGL Y-up: `M_yup = R * M_zup`.
/// (Blender cameras & lights already use local `-Z` forward, `+Y` up, `+X` right.)
pub fn camera_matrix_zup_to_yup(m: &[f32; 16]) -> [f32; 16] {
    mat4_mul(&R_ZUP_TO_YUP, m)
}

/// Determinant of the upper-left 3x3 linear part of a column-major 4x4 matrix.
pub fn mat4_det3(m: &[f32; 16]) -> f32 {
    let a = m[0];
    let b = m[4];
    let c = m[8];
    let d = m[1];
    let e = m[5];
    let f = m[9];
    let g = m[2];
    let h = m[6];
    let i = m[10];
    a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
}

/// Transforms a 3D point by a column-major 4x4 matrix.
#[inline]
pub fn mat4_transform_point(m: &[f32; 16], p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

#[inline]
pub fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

#[inline]
pub fn normalize3(a: [f32; 3]) -> [f32; 3] {
    let l = len3(a);
    if l > 1e-12 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Computes Newell's unnormalized face normal (magnitude proportional to 2x projected area).
pub fn newell_normal(pts: &[[f32; 3]]) -> [f32; 3] {
    let n = pts.len();
    if n < 3 {
        return [0.0, 1.0, 0.0];
    }
    let mut normal = [0.0f32; 3];
    for i in 0..n {
        let curr = pts[i];
        let next = pts[(i + 1) % n];
        normal[0] += (curr[1] - next[1]) * (curr[2] + next[2]);
        normal[1] += (curr[2] - next[2]) * (curr[0] + next[0]);
        normal[2] += (curr[0] - next[0]) * (curr[1] + next[1]);
    }
    normal
}
