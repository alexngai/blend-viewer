use blend_dna::Compression;
use serde::Serialize;

/// Overall client-side fidelity classification for a loaded `.blend` scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Fidelity {
    Full,
    Partial,
    BaseOnly,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneStats {
    pub objects: usize,
    pub meshes: usize,
    pub triangles: usize,
    pub materials: usize,
    pub packed_images: usize,
    pub parse_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UnsupportedModifier {
    pub object_name: String,
    pub modifier_name: String,
    pub modifier_type: String,
    pub stack_index: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UnsupportedObjectType {
    pub object_name: String,
    #[serde(rename = "type")]
    pub object_type: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UnsupportedShaderNode {
    pub material_name: String,
    pub node_idname: String,
}

/// Structured diagnostics manifest emitted alongside every loaded `.blend` scene.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneDiagnostics {
    pub blender_version: String,
    pub file_format_version: u8,
    pub compression: Compression,
    pub fidelity: Fidelity,
    pub stats: SceneStats,
    pub unsupported_modifiers: Vec<UnsupportedModifier>,
    pub unsupported_object_types: Vec<UnsupportedObjectType>,
    pub unsupported_shader_nodes: Vec<UnsupportedShaderNode>,
    pub missing_external_files: Vec<String>,
    pub truncated_by_budget: bool,
}

/// Outliner collection tree node.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CollectionNode {
    pub name: String,
    pub visible: bool,
    pub object_indices: Vec<usize>,
    pub children: Vec<CollectionNode>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ObjectKind {
    Mesh,
    Camera,
    Light,
    Empty,
    Unsupported,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneObject {
    pub name: String,
    pub kind: ObjectKind,
    pub blender_type_name: String,
    pub visible: bool,
    /// Column-major 4x4 world matrix in Blender Z-up coordinates.
    pub matrix_world: [f32; 16],
    pub mesh_index: Option<usize>,
    pub camera_index: Option<usize>,
    pub light_index: Option<usize>,
    /// Per-object material slot overrides (if present, overrides `MeshData.materials`).
    pub material_overrides: Vec<Option<usize>>,
    pub instance_collection: Option<String>,
}

/// Raw extracted mesh polygon soup in Blender Z-up local coordinates.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MeshData {
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    pub face_offsets: Vec<u32>,
    pub corner_verts: Vec<u32>,
    pub corner_uvs: Option<Vec<[f32; 2]>>,
    /// One entry per face (`true` = flat/sharp shading, `false` = smooth shading).
    pub face_sharp: Vec<bool>,
    /// One entry per face indexing into `materials`.
    pub face_material_indices: Vec<u16>,
    /// Mesh material slots referencing `SceneIR.materials`.
    pub materials: Vec<Option<usize>>,
    /// Which Blender mesh storage era produced this mesh (1 = legacy, 2 = CustomData, 3 = AttributeStorage).
    pub mesh_era: u8,
}

impl MeshData {
    pub fn face_count(&self) -> usize {
        self.face_offsets.len().saturating_sub(1)
    }

    pub fn estimated_triangles(&self) -> usize {
        let mut tris = 0usize;
        for w in self.face_offsets.windows(2) {
            let n = w[1].saturating_sub(w[0]) as usize;
            if n >= 3 {
                tris += n - 2;
            }
        }
        tris
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MaterialData {
    pub name: String,
    pub use_nodes: bool,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub alpha: f32,
    pub base_color_texture: Option<usize>,
    pub metallic_texture: Option<usize>,
    pub roughness_texture: Option<usize>,
    pub emissive_texture: Option<usize>,
    pub normal_texture: Option<usize>,
    pub alpha_texture: Option<usize>,
}

impl Default for MaterialData {
    fn default() -> Self {
        Self {
            name: "Default".to_string(),
            use_nodes: false,
            base_color: [0.8, 0.8, 0.8, 1.0],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0, 0.0, 0.0],
            alpha: 1.0,
            base_color_texture: None,
            metallic_texture: None,
            roughness_texture: None,
            emissive_texture: None,
            normal_texture: None,
            alpha_texture: None,
        }
    }
}

/// Raw packed image bytes copied zero-decode out of a `.blend` `PackedFile`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PackedImageData {
    pub name: String,
    pub mime_type: String,
    #[serde(skip_serializing)]
    pub bytes: Vec<u8>,
    pub byte_len: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CameraProjection {
    Perspective,
    Orthographic,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CameraData {
    pub name: String,
    pub object_name: String,
    pub projection: CameraProjection,
    pub lens_mm: f32,
    pub sensor_width_mm: f32,
    pub ortho_scale: f32,
    pub clip_start: f32,
    pub clip_end: f32,
    /// Column-major 4x4 world matrix in Blender Z-up space.
    pub matrix_world: [f32; 16],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum LightKind {
    Point,
    Sun,
    Spot,
    Area,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LightData {
    pub name: String,
    pub object_name: String,
    pub kind: LightKind,
    pub color: [f32; 3],
    pub energy: f32,
    pub spot_size_rad: f32,
    /// Column-major 4x4 world matrix in Blender Z-up space.
    pub matrix_world: [f32; 16],
}

#[derive(Debug, Clone)]
pub struct ThumbnailData {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Complete version-normalized scene representation produced by `blend-scene`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneIR {
    pub scene_name: String,
    pub active_camera: Option<usize>,
    pub root_collection: CollectionNode,
    pub objects: Vec<SceneObject>,
    pub meshes: Vec<MeshData>,
    pub materials: Vec<MaterialData>,
    pub packed_images: Vec<PackedImageData>,
    pub cameras: Vec<CameraData>,
    pub lights: Vec<LightData>,
    #[serde(skip_serializing)]
    pub thumbnail: Option<ThumbnailData>,
    pub diagnostics: SceneDiagnostics,
}
