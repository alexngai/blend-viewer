//! `blend-eval`: N-gon triangulation, split smooth/flat normal generation,
//! coordinate conversion, contiguous GPU arena packing, and GLB export.

pub mod curve_eval;
pub mod extra_geo_eval;
pub mod geo_nodes_eval;
#[cfg(feature = "glb")]
pub mod glb;
pub mod math;
pub mod modifiers;
pub mod modifiers_m10;
pub mod pack;
pub mod triangulate;

#[cfg(feature = "glb")]
pub use glb::export_glb;
pub use pack::{
    evaluate_scene, Aabb, DrawCallDesc, EvalOptions, EvaluatedScene, ManifestCamera,
    ManifestImage, ManifestLight, ManifestObject, ManifestThumbnail, PrimitiveBufferDesc,
    ViewerManifest,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::triangulate::triangulate_polygon;

    #[test]
    fn triangulates_concave_7gon_with_correct_count_and_area() {
        // Same concave 7-gon as fixture 04_ngons_sharp_smooth
        let pts = vec![
            [1.0f32, 0.0, 0.0],
            [0.6, 0.0, -0.8],
            [0.0, 0.0, -0.35], // concave notch
            [-0.6, 0.0, -0.8],
            [-1.0, 0.0, 0.0],
            [-0.7, 0.0, 0.9],
            [0.7, 0.0, 0.9],
        ];
        let mut tris = Vec::new();
        triangulate_polygon(&pts, &mut tris);
        assert_eq!(tris.len(), 5, "7-gon must produce 5 triangles");

        // Sum of signed Y-areas of triangles must match polygon signed area
        let poly_area: f32 = (0..pts.len())
            .map(|i| {
                let a = pts[i];
                let b = pts[(i + 1) % pts.len()];
                0.5 * (a[0] * (-b[2]) - b[0] * (-a[2]))
            })
            .sum();

        let tri_area: f32 = tris
            .iter()
            .map(|&[i, j, k]| {
                let a = pts[i];
                let b = pts[j];
                let c = pts[k];
                let ab = math::sub3(b, a);
                let ac = math::sub3(c, a);
                0.5 * math::cross3(ab, ac)[1]
            })
            .sum();

        assert!(
            (poly_area.abs() - tri_area.abs()).abs() < 1e-4,
            "triangulated area {tri_area} != polygon area {poly_area}"
        );
    }

    #[test]
    fn zup_to_yup_preserves_camera_look_direction() {
        // Blender camera at (0, -5, 0) looking along +Y with +Z up
        let cam_zup: [f32; 16] = [
            1.0, 0.0, 0.0, 0.0, // +X = (1, 0, 0)
            0.0, 0.0, 1.0, 0.0, // +Y = (0, 0, 1)
            0.0, -1.0, 0.0, 0.0, // +Z = (0, -1, 0) -> looks toward +Y
            0.0, -5.0, 0.0, 1.0, // pos = (0, -5, 0)
        ];
        let cam_yup = math::camera_matrix_zup_to_yup(&cam_zup);
        // Expected in Y-up: pos = (0, 0, 5), +X = (1,0,0), +Y = (0,1,0), +Z = (0,0,1)
        assert_eq!(cam_yup[12], 0.0);
        assert_eq!(cam_yup[13], 0.0);
        assert_eq!(cam_yup[14], 5.0);
        assert_eq!(cam_yup[5], 1.0); // +Y up
        assert_eq!(cam_yup[10], 1.0); // +Z back -> looks along -Z toward origin
    }
}
