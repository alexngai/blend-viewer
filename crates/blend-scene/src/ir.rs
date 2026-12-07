use std::collections::BTreeMap;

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
    pub unsupported_animation: Vec<UnsupportedAnimation>,
    pub truncated_by_budget: bool,
    /// Custom properties left out by the untrusted-input limits in `extract.rs`.
    pub skipped_custom_properties: usize,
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
    Curve,
    Font,
    MetaBall,
    Surface,
    PointCloud,
    HairCurves,
    GreasePencil,
    Lattice,
    Volume,
    Armature,
    Camera,
    Light,
    Empty,
    Unsupported,
}

/// Parsed viewport-enabled modifier specification in an object's modifier stack.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ModifierSpec {
    Mirror {
        axis_x: bool,
        axis_y: bool,
        axis_z: bool,
        bisect_x: bool,
        bisect_y: bool,
        bisect_z: bool,
        flip_x: bool,
        flip_y: bool,
        flip_z: bool,
        merge: bool,
        tolerance: f32,
        mirror_u: bool,
        mirror_v: bool,
        uv_offset: [f32; 2],
        /// Optional relative transform of `mirror_ob` in the object's local space.
        mirror_ob_matrix: Option<[f32; 16]>,
    },
    Array {
        count: usize,
        use_constant: bool,
        constant_offset: [f32; 3],
        use_relative: bool,
        relative_offset: [f32; 3],
        use_object: bool,
        /// Optional relative transform of `offset_ob` in the object's local space.
        object_delta_matrix: Option<[f32; 16]>,
        uv_offset: [f32; 2],
    },
    Solidify {
        /// Positive shell thickness magnitude.
        thickness: f32,
        /// Offset factor in `[-1.0, 1.0]` (`-1.0` = inward, `0.0` = centered, `1.0` = outward).
        offset_fac: f32,
        use_rim: bool,
        only_rim: bool,
        flip_normals: bool,
        mat_offset: i16,
        mat_offset_rim: i16,
    },
    Subsurf {
        simple: bool,
        levels: u8,
    },
    Bevel {
        width: f32,
        segments: u8,
        vertices_only: bool,
        angle_limit_rad: Option<f32>,
        profile: f32,
    },
    Armature {
        /// Name of the target armature object.
        object_name: Option<String>,
        use_vertex_groups: bool,
        preserve_volume: bool,
    },
    SimpleDeform {
        /// `1` = Twist, `2` = Bend, `3` = Taper, `4` = Stretch.
        mode: u8,
        /// `0` = X, `1` = Y, `2` = Z.
        axis: u8,
        factor: f32,
        limit: [f32; 2],
    },
    Screw {
        /// `0` = X, `1` = Y, `2` = Z.
        axis: u8,
        steps: usize,
        iter: usize,
        angle: f32,
        screw_ofs: f32,
    },
    Wireframe {
        thickness: f32,
        replace_original: bool,
        mat_offset: i16,
    },
    Smooth {
        factor: f32,
        repeat: usize,
        axis_x: bool,
        axis_y: bool,
        axis_z: bool,
    },
    Cast {
        /// `0` = Sphere, `1` = Cylinder, `2` = Cuboid.
        cast_type: u8,
        factor: f32,
        radius: f32,
        size: f32,
    },
    Displace {
        strength: f32,
        midlevel: f32,
        direction: i32,
    },
    EdgeSplit {
        split_angle_rad: f32,
        use_angle: bool,
    },
    Triangulate,
    Weld {
        merge_dist: f32,
    },
    WeightedNormal,
    Boolean {
        /// `0` = Intersect, `1` = Union, `2` = Difference.
        operation: u8,
        target_name: Option<String>,
        target_rel_matrix: Option<[f32; 16]>,
    },
    Decimate {
        ratio: f32,
        /// `0` = Collapse, `1` = Un-Subdivide, `2` = Planar.
        mode: u8,
        iterations: usize,
        angle_limit_rad: f32,
    },
    Remesh {
        /// `0` = Blocks, `1` = Smooth, `2` = Sharp, `3` = Voxel.
        mode: u8,
        voxel_size: f32,
        octree_depth: u8,
    },
    Shrinkwrap {
        target_name: Option<String>,
        target_rel_matrix: Option<[f32; 16]>,
        offset: f32,
        shrink_type: u8,
    },
    Curve {
        target_name: Option<String>,
        target_rel_matrix: Option<[f32; 16]>,
        /// `1`=+X, `2`=+Y, `3`=+Z, `4`=-X, `5`=-Y, `6`=-Z.
        deform_axis: u8,
    },
    Lattice {
        target_name: Option<String>,
        target_rel_matrix: Option<[f32; 16]>,
        strength: f32,
    },
    Skin {
        branch_smoothing: f32,
    },
    Hook {
        target_name: Option<String>,
        target_rel_matrix: Option<[f32; 16]>,
        center: [f32; 3],
        falloff: f32,
        force: f32,
        vg_name: String,
    },
    Mask {
        vg_name: String,
        threshold: f32,
        invert: bool,
    },
    Build {
        start: f32,
        length: f32,
        reversed: bool,
    },
    Wave {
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
        use_normal: bool,
    },
    Multires {
        levels: u8,
    },
    Ocean {
        resolution: usize,
        size: f32,
        spatial_size: f32,
        wave_scale: f32,
        choppiness: f32,
        time: f32,
        generate_geometry: bool,
    },
    MeshDeform {
        target_name: Option<String>,
    },
    SurfaceDeform {
        target_name: Option<String>,
    },
    GeometryNodes {
        ops: Vec<GeoNodeOp>,
        output: usize,
    },
    PointCacheDeform {
        cache_kind: String,
        frames: Vec<PointCacheFrame>,
    },
    Unsupported {
        modifier_type: String,
    },
}

/// One compiled Geometry Node operation in a flat DAG evaluated by `blend-eval`.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "op", rename_all = "camelCase")]
pub enum GeoNodeOp {
    GroupInput,
    MeshCube {
        size: [f32; 3],
        verts_x: usize,
        verts_y: usize,
        verts_z: usize,
    },
    MeshUvSphere {
        segments: usize,
        rings: usize,
        radius: f32,
    },
    MeshIcoSphere {
        radius: f32,
        subdivisions: u8,
    },
    MeshCone {
        vertices: usize,
        radius_top: f32,
        radius_bottom: f32,
        depth: f32,
    },
    MeshCylinder {
        vertices: usize,
        radius: f32,
        depth: f32,
    },
    MeshGrid {
        size_x: f32,
        size_y: f32,
        verts_x: usize,
        verts_y: usize,
    },
    Transform {
        input: usize,
        translation: [f32; 3],
        rotation: [f32; 3],
        scale: [f32; 3],
    },
    JoinGeometry {
        inputs: Vec<usize>,
    },
    SubdivisionSurface {
        input: usize,
        level: u8,
    },
    SetShadeSmooth {
        input: usize,
        smooth: bool,
    },
    SetMaterial {
        input: usize,
        material_index: Option<usize>,
    },
    SetPosition {
        input: usize,
        offset: [f32; 3],
    },
    ExtrudeMesh {
        input: usize,
        offset_scale: f32,
    },
    MeshToPoints {
        input: usize,
    },
    DistributePointsOnFaces {
        input: usize,
        density: f32,
        seed: i32,
    },
    InstanceOnPoints {
        points: usize,
        instance: usize,
        rotation: [f32; 3],
        scale: [f32; 3],
    },
}

/// One baked physics `PTCacheMem` frame (`BPHYS_DATA_LOCATION` vertex positions).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PointCacheFrame {
    pub frame: i32,
    pub positions: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ObjectModifier {
    pub name: String,
    pub modifier_type: String,
    pub stack_index: usize,
    pub spec: ModifierSpec,
}

/// Blender object-local transform channels (`Object.loc/rot/quat/size` + deltas + `parentinv`).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TransformChannels {
    pub location: [f32; 3],
    pub rotation_euler: [f32; 3],
    /// `(w, x, y, z)`
    pub rotation_quaternion: [f32; 4],
    /// `(angle, x, y, z)`
    pub rotation_axis_angle: [f32; 4],
    /// Blender `rotmode`: `0` = quaternion, `1..=6` = Euler XYZ..ZYX, `-1` = axis-angle.
    pub rotation_mode: i16,
    pub scale: [f32; 3],
    pub delta_location: [f32; 3],
    pub delta_rotation_euler: [f32; 3],
    pub delta_scale: [f32; 3],
}

impl Default for TransformChannels {
    fn default() -> Self {
        Self {
            location: [0.0; 3],
            rotation_euler: [0.0; 3],
            rotation_quaternion: [1.0, 0.0, 0.0, 0.0],
            rotation_axis_angle: [0.0, 0.0, 1.0, 0.0],
            rotation_mode: 1,
            scale: [1.0; 3],
            delta_location: [0.0; 3],
            delta_rotation_euler: [0.0; 3],
            delta_scale: [1.0; 3],
        }
    }
}

/// Constraint parameters extracted from `Object.constraints` or `bPoseChannel.constraints`.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ConstraintKind {
    CopyLocation {
        use_x: bool,
        use_y: bool,
        use_z: bool,
        invert_x: bool,
        invert_y: bool,
        invert_z: bool,
        use_offset: bool,
    },
    CopyRotation {
        use_x: bool,
        use_y: bool,
        use_z: bool,
        invert_x: bool,
        invert_y: bool,
        invert_z: bool,
    },
    CopyScale {
        use_x: bool,
        use_y: bool,
        use_z: bool,
        power: f32,
    },
    CopyTransforms,
    TrackTo {
        /// `0=+X, 1=+Y, 2=+Z, 3=-X, 4=-Y, 5=-Z`
        track_axis: u8,
        /// `0=+X, 1=+Y, 2=+Z`
        up_axis: u8,
    },
    DampedTrack {
        track_axis: u8,
    },
    LimitLocation {
        min: [f32; 3],
        max: [f32; 3],
        use_min: [bool; 3],
        use_max: [bool; 3],
    },
    LimitRotation {
        min: [f32; 3],
        max: [f32; 3],
        use_limit: [bool; 3],
    },
    LimitScale {
        min: [f32; 3],
        max: [f32; 3],
        use_min: [bool; 3],
        use_max: [bool; 3],
    },
    Ik {
        chain_len: u16,
        iterations: u16,
        pole_target_object: Option<usize>,
        pole_subtarget: Option<String>,
        pole_angle: f32,
    },
    ChildOf {
        inv_mat: [f32; 16],
        flag: i32,
    },
    StretchTo {
        org_length: f32,
        bulge: f32,
        vol_mode: u8,
    },
    Floor {
        offset: f32,
        minmax_flag: u8,
    },
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ConstraintData {
    pub name: String,
    pub influence: f32,
    pub target_object: Option<usize>,
    pub subtarget: Option<String>,
    pub kind: ConstraintKind,
}

/// One active NLA strip referencing an action in `SceneIR.actions`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NlaStripData {
    pub action_index: usize,
    pub start: f32,
    pub end: f32,
    pub action_start: f32,
    pub action_end: f32,
    pub repeat: f32,
    pub scale: f32,
    /// `0` = Replace, `1` = Add, `2` = Subtract, `3` = Multiply.
    pub blend_type: u8,
    pub blend_in: f32,
    pub blend_out: f32,
    pub influence: f32,
}

/// One variable in a Blender animation driver (`DriverVar`).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DriverVarData {
    pub name: String,
    /// `0` = SingleProp, `1` = TransChan, `2` = RotDiff, `3` = LocDiff.
    pub var_type: u8,
    pub target_object: Option<usize>,
    /// `0..2` = Loc XYZ, `3..5` = Rot XYZ, `6..8` = Scale XYZ.
    pub trans_type: u8,
    pub target_object2: Option<usize>,
}

/// Extracted animation driver (`FCurve` + `ChannelDriver`) evaluated safely in `<blend-viewer>`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DriverData {
    pub target: ChannelTarget,
    pub property: ChannelProperty,
    pub array_index: u32,
    /// `0` = Average, `1` = Sum, `2` = Scripted, `3` = Min, `4` = Max.
    pub driver_type: u8,
    pub expression: String,
    pub variables: Vec<DriverVarData>,
}

/// Pose-channel (`bPoseChannel`) rest values for one bone of an armature object.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PoseChannelData {
    pub name: String,
    /// Index into the owning [`ArmatureData::bones`].
    pub bone_index: Option<usize>,
    pub channels: TransformChannels,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub constraints: Vec<ConstraintData>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BoneData {
    pub name: String,
    /// Parent bone index (always smaller than this bone's index).
    pub parent: Option<usize>,
    /// Rest matrix in armature space (column-major, Blender Z-up).
    pub arm_mat: [f32; 16],
    pub length: f32,
    pub deform: bool,
}

/// Extracted `bArmature` datablock with bones flattened parent-before-child.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ArmatureData {
    pub name: String,
    pub bones: Vec<BoneData>,
}

/// One keyframe (`BezTriple`) of an F-Curve.
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Keyframe {
    pub co: [f32; 2],
    pub handle_left: [f32; 2],
    pub handle_right: [f32; 2],
    /// `0` = constant, `1` = linear, `2` = bezier, `3+` = easing presets (approximated).
    pub interpolation: u8,
}

/// Typed animation channel target resolved from an F-Curve `rna_path`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ChannelTarget {
    Object,
    PoseBone { bone_name: String },
    ShapeKey { key_name: String },
    Data,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ChannelProperty {
    Location,
    RotationEuler,
    RotationQuaternion,
    RotationAxisAngle,
    Scale,
    DeltaLocation,
    DeltaRotationEuler,
    DeltaScale,
    Value,
    Lens,
    Energy,
    Color,
}

/// Cyclic F-Curve modifier (`FMod_Cycles`).
#[derive(Debug, Clone, Copy, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FCurveCycles {
    /// `0` = None, `1` = Repeat, `2` = RepeatOffset, `3` = Mirror.
    pub before_mode: u8,
    pub after_mode: u8,
    pub before_cycles: u16,
    pub after_cycles: u16,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FCurveData {
    pub target: ChannelTarget,
    pub property: ChannelProperty,
    pub array_index: usize,
    /// `0` = constant extrapolation, `1` = linear extrapolation.
    pub extend: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cycles: Option<FCurveCycles>,
    pub keys: Vec<Keyframe>,
}

/// Extracted `bAction` (legacy flat F-Curves or Blender 4.4+ layered channelbag for one slot).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ActionData {
    pub name: String,
    pub fcurves: Vec<FCurveData>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Timeline {
    pub fps: f32,
    pub frame_start: i32,
    pub frame_end: i32,
    pub frame_current: i32,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UnsupportedAnimation {
    pub owner_name: String,
    pub detail: String,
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
    pub curve_index: Option<usize>,
    pub font_index: Option<usize>,
    pub metaball_index: Option<usize>,
    pub surface_index: Option<usize>,
    pub pointcloud_index: Option<usize>,
    pub hair_curves_index: Option<usize>,
    pub gpencil_index: Option<usize>,
    pub lattice_index: Option<usize>,
    pub volume_index: Option<usize>,
    pub camera_index: Option<usize>,
    pub light_index: Option<usize>,
    /// Per-object material slot overrides (if present, overrides datablock materials).
    pub material_overrides: Vec<Option<usize>>,
    /// Viewport-enabled modifiers in stack order.
    pub modifiers: Vec<ObjectModifier>,
    pub instance_collection: Option<String>,
    pub instance_collection_index: Option<usize>,
    /// Parent scene-object index (top-level scene objects only).
    pub parent_index: Option<usize>,
    /// Blender `partype` (`0` = object, `7` = bone).
    pub parent_type: i16,
    pub parent_bone: Option<String>,
    /// `Object.parentinv` (column-major, Blender Z-up).
    pub parent_inverse: [f32; 16],
    pub transform: TransformChannels,
    /// Active action driving this object (index into `SceneIR.actions`).
    pub action_index: Option<usize>,
    /// Active action driving this object's datablock (Shape Keys, Camera lens, Light energy/color).
    pub data_action_index: Option<usize>,
    /// Armature datablock (for `OB_ARMATURE` objects).
    pub armature_index: Option<usize>,
    /// Pose-channel rest values (for `OB_ARMATURE` objects).
    pub pose: Vec<PoseChannelData>,
    /// Object-level constraints (`CopyLocation`, `TrackTo`, `Limit*`, `ChildOf`, `StretchTo`, `Floor`, etc.).
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub constraints: Vec<ConstraintData>,
    /// Multi-track NLA strips evaluated in track order.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub nla_strips: Vec<NlaStripData>,
    /// Arithmetic expression drivers targeting object/pose/data properties.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub drivers: Vec<DriverData>,
    /// True when the object's Armature modifier has `ARM_DEF_QUATERNION` (Preserve Volume).
    pub armature_preserve_volume: bool,
    /// Custom properties (`obj["key"]`) of top-level scene objects. Nested groups,
    /// datablock pointers and arrays of groups are left out.
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    pub properties: BTreeMap<String, PropertyValue>,
}

/// A custom (ID) property value. Ints and floats are numbers; boolean arrays hold 0 and 1.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum PropertyValue {
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<f64>),
}

/// Extracted collection targeted by one or more `OB_EMPTY` collection instances.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InstancedCollectionData {
    pub name: String,
    /// `Collection.dupli_ofs` / `instance_offset` in Blender Z-up space.
    pub instance_offset: [f32; 3],
    pub objects: Vec<SceneObject>,
}

/// Relative Shape Key morph target (`KeyBlock` delta relative to Basis).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ShapeKeyTarget {
    pub name: String,
    pub value: f32,
    pub slider_min: f32,
    pub slider_max: f32,
    #[serde(skip_serializing)]
    pub deltas: Vec<[f32; 3]>,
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
    /// Optional per-corner RGBA linear vertex colors (from Color Attributes / MLoopCol).
    #[serde(skip_serializing)]
    pub corner_colors: Option<Vec<[f32; 4]>>,
    /// One entry per face (`true` = flat/sharp shading, `false` = smooth shading).
    pub face_sharp: Vec<bool>,
    /// One entry per face indexing into `materials`.
    pub face_material_indices: Vec<u16>,
    /// Mesh material slots referencing `SceneIR.materials`.
    pub materials: Vec<Option<usize>>,
    /// Which Blender mesh storage era produced this mesh (1 = legacy, 2 = CustomData, 3 = AttributeStorage).
    pub mesh_era: u8,
    /// Vertex group names (`Mesh.vertex_group_names` or legacy `Object.defbase`).
    pub vertex_group_names: Vec<String>,
    /// Sparse per-vertex `(group_index, weight)` lists (`MDeformVert`); empty when unweighted.
    #[serde(skip_serializing)]
    pub deform_weights: Vec<Vec<(u32, f32)>>,
    /// Loose/profile edges (populated for faceless meshes such as `Screw` modifier profiles).
    #[serde(skip_serializing)]
    pub edges: Vec<[u32; 2]>,
    /// Relative Shape Key morph targets (excluding Basis).
    #[serde(skip_serializing)]
    pub shape_keys: Vec<ShapeKeyTarget>,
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

    /// Makes file-derived topology safe for every downstream consumer: drops faces whose
    /// corner range is reversed, out of bounds, under 3 corners, or references a vertex
    /// `>= positions.len()`, and sizes all per-face / per-corner arrays to match.
    /// Valid meshes (the normal case) are left untouched.
    pub fn sanitize(&mut self) {
        let nv = self.positions.len();
        let nc = self.corner_verts.len();
        if self.face_offsets.is_empty() {
            self.face_offsets.push(0);
        }
        let face_ok = |w: &[u32]| {
            let (s, e) = (w[0] as usize, w[1] as usize);
            s <= e && e <= nc && e - s >= 3 && self.corner_verts[s..e].iter().all(|&v| (v as usize) < nv)
        };
        let all_ok = self.face_offsets[0] == 0
            && self.face_offsets.windows(2).all(face_ok)
            && *self.face_offsets.last().unwrap() as usize == nc;

        if !all_ok {
            let keep: Vec<(usize, usize, usize)> = self
                .face_offsets
                .windows(2)
                .enumerate()
                .filter(|(_, w)| face_ok(w))
                .map(|(f, w)| (f, w[0] as usize, w[1] as usize))
                .collect();
            fn remap<T: Copy>(src: &[T], keep: &[(usize, usize, usize)], fill: T) -> Vec<T> {
                keep.iter()
                    .flat_map(|&(_, s, e)| (s..e).map(move |c| src.get(c).copied().unwrap_or(fill)))
                    .collect()
            }
            let uvs = self.corner_uvs.take().map(|u| remap(&u, &keep, [0.0; 2]));
            let colors = self.corner_colors.take().map(|c| remap(&c, &keep, [1.0; 4]));
            let verts = remap(&self.corner_verts, &keep, 0);
            let sharp = keep.iter().map(|&(f, ..)| self.face_sharp.get(f).copied().unwrap_or(false)).collect();
            let mats = keep.iter().map(|&(f, ..)| self.face_material_indices.get(f).copied().unwrap_or(0)).collect();
            let mut offsets = Vec::with_capacity(keep.len() + 1);
            offsets.push(0u32);
            for &(_, s, e) in &keep {
                offsets.push(offsets.last().unwrap() + (e - s) as u32);
            }
            self.corner_uvs = uvs;
            self.corner_colors = colors;
            self.corner_verts = verts;
            self.face_sharp = sharp;
            self.face_material_indices = mats;
            self.face_offsets = offsets;
        }

        let (nf, nc) = (self.face_count(), self.corner_verts.len());
        self.face_sharp.resize(nf, false);
        self.face_material_indices.resize(nf, 0);
        if let Some(u) = &mut self.corner_uvs {
            u.resize(nc, [0.0; 2]);
        }
        if let Some(c) = &mut self.corner_colors {
            c.resize(nc, [1.0; 4]);
        }
        self.edges.retain(|e| (e[0] as usize) < nv && (e[1] as usize) < nv);
        if !self.deform_weights.is_empty() {
            self.deform_weights.resize(nv, Vec::new());
        }
        self.shape_keys.retain(|k| k.deltas.len() == nv);
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BezierPoint {
    pub handle_left: [f32; 3],
    pub co: [f32; 3],
    pub handle_right: [f32; 3],
    pub radius: f32,
    pub tilt: f32,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum SplineData {
    Poly {
        points: Vec<[f32; 3]>,
        radii: Vec<f32>,
        cyclic: bool,
        material_slot: u16,
    },
    Bezier {
        points: Vec<BezierPoint>,
        cyclic: bool,
        resolution: u16,
        material_slot: u16,
    },
    Nurbs {
        /// Homogeneous control points `[x, y, z, weight]`.
        points: Vec<[f32; 4]>,
        radii: Vec<f32>,
        order: u16,
        cyclic: bool,
        endpoint: bool,
        bezier: bool,
        resolution: u16,
        knots: Vec<f32>,
        material_slot: u16,
    },
}

/// Extracted `OB_CURVES_LEGACY` (`Curve`) datablock.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CurveData {
    pub name: String,
    pub is_3d: bool,
    pub bevel_depth: f32,
    pub bevel_resolution: u16,
    pub extrude: f32,
    pub resolution_u: u16,
    pub fill_front: bool,
    pub fill_back: bool,
    pub fill_caps: bool,
    pub splines: Vec<SplineData>,
    pub materials: Vec<Option<usize>>,
}

/// Extracted `OB_FONT` (3D Text `Curve`) datablock.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FontData {
    pub name: String,
    pub body: String,
    pub font_size: f32,
    pub extrude: f32,
    pub bevel_depth: f32,
    pub spacing: f32,
    pub line_dist: f32,
    pub align_x: u8,
    pub offset_x: f32,
    pub offset_y: f32,
    pub materials: Vec<Option<usize>>,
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
    pub coat_weight: f32,
    pub coat_roughness: f32,
    pub transmission: f32,
    pub ior: f32,
    pub subsurface_weight: f32,
    pub subsurface_radius: [f32; 3],
    pub subsurface_scale: f32,
    pub sheen_weight: f32,
    pub is_volume: bool,
    pub volume_density: f32,
    pub volume_color: [f32; 3],
    pub volume_emission: [f32; 3],
    pub volume_anisotropy: f32,
    pub is_transparent: bool,
    pub base_color_texture: Option<usize>,
    pub metallic_texture: Option<usize>,
    pub roughness_texture: Option<usize>,
    pub emissive_texture: Option<usize>,
    pub normal_texture: Option<usize>,
    pub alpha_texture: Option<usize>,
    /// Transpiled GLSL subset of the material's `bNodeTree` (when any BSDF input is linked).
    pub shader_graph: Option<ShaderGraphData>,
}

/// GLSL ES 3.0 code transpiled from a material node tree. The `glsl` source defines helper
/// functions plus `void bvGraph(inout BVSurface s)`, which the viewer splices into its PBR
/// fragment template.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ShaderGraphData {
    pub glsl: String,
    /// Packed image indices bound to samplers `uGTex0..N` in order.
    pub textures: Vec<usize>,
    /// Number of transpiled nodes.
    pub node_count: usize,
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
            coat_weight: 0.0,
            coat_roughness: 0.03,
            transmission: 0.0,
            ior: 1.5,
            subsurface_weight: 0.0,
            subsurface_radius: [1.0, 0.2, 0.1],
            subsurface_scale: 0.05,
            sheen_weight: 0.0,
            is_volume: false,
            volume_density: 0.0,
            volume_color: [0.8, 0.8, 0.8],
            volume_emission: [0.0, 0.0, 0.0],
            volume_anisotropy: 0.0,
            is_transparent: false,
            base_color_texture: None,
            metallic_texture: None,
            roughness_texture: None,
            emissive_texture: None,
            normal_texture: None,
            alpha_texture: None,
            shader_graph: None,
        }
    }
}

/// Raw packed image bytes copied zero-decode out of a `.blend` `PackedFile`.
/// Unpacked (external) images are listed too, with empty `bytes`, so a client-side asset
/// resolver can fetch them by `filepath`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PackedImageData {
    pub name: String,
    pub filepath: String,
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
    pub spot_blend: f32,
    pub area_size: f32,
    /// Column-major 4x4 world matrix in Blender Z-up space.
    pub matrix_world: [f32; 16],
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MetaElemData {
    /// `0` = Ball, `4` = Tube/Capsule, `5` = Plane, `6` = Ellipsoid, `7` = Cube.
    pub elem_type: i16,
    pub negative: bool,
    pub co: [f32; 3],
    pub quat: [f32; 4],
    pub rad: f32,
    pub stiffness: f32,
    pub exp: [f32; 3],
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MetaBallData {
    pub name: String,
    pub threshold: f32,
    pub wiresize: f32,
    pub elems: Vec<MetaElemData>,
    pub materials: Vec<Option<usize>>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NurbsSurfacePatch {
    pub pntsu: usize,
    pub pntsv: usize,
    pub orderu: usize,
    pub orderv: usize,
    pub cyclic_u: bool,
    pub cyclic_v: bool,
    /// Homogeneous control points `[x, y, z, w]` in U-major order (`v * pntsu + u`).
    pub points: Vec<[f32; 4]>,
    pub material_slot: u16,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SurfaceData {
    pub name: String,
    pub res_u: u16,
    pub res_v: u16,
    pub patches: Vec<NurbsSurfacePatch>,
    pub materials: Vec<Option<usize>>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PointCloudData {
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    pub radii: Vec<f32>,
    pub materials: Vec<Option<usize>>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HairCurvesData {
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    pub radii: Vec<f32>,
    pub curve_offsets: Vec<u32>,
    pub materials: Vec<Option<usize>>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GreasePencilStroke {
    pub points: Vec<[f32; 3]>,
    pub radii: Vec<f32>,
    pub cyclic: bool,
    pub material_slot: u16,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GreasePencilData {
    pub name: String,
    pub strokes: Vec<GreasePencilStroke>,
    pub materials: Vec<Option<usize>>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LatticeData {
    pub name: String,
    pub pntsu: usize,
    pub pntsv: usize,
    pub pntsw: usize,
    /// Control point positions in `(w * pntsv + v) * pntsu + u` order (Blender lattice local space).
    pub points: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VolumeData {
    pub name: String,
    pub filepath: String,
    pub materials: Vec<Option<usize>>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldData {
    pub name: String,
    pub color: [f32; 3],
    pub strength: f32,
    pub env_texture: Option<usize>,
    pub has_sky: bool,
    pub sun_elevation: f32,
    pub sun_rotation: f32,
    pub view_transform: String,
    pub exposure: f32,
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
    pub world: Option<WorldData>,
    pub root_collection: CollectionNode,
    pub objects: Vec<SceneObject>,
    pub instanced_collections: Vec<InstancedCollectionData>,
    pub meshes: Vec<MeshData>,
    pub curves: Vec<CurveData>,
    pub fonts: Vec<FontData>,
    pub metaballs: Vec<MetaBallData>,
    pub surfaces: Vec<SurfaceData>,
    pub pointclouds: Vec<PointCloudData>,
    pub hair_curves: Vec<HairCurvesData>,
    pub gpencils: Vec<GreasePencilData>,
    pub lattices: Vec<LatticeData>,
    pub volumes: Vec<VolumeData>,
    pub materials: Vec<MaterialData>,
    pub packed_images: Vec<PackedImageData>,
    pub cameras: Vec<CameraData>,
    pub lights: Vec<LightData>,
    pub armatures: Vec<ArmatureData>,
    pub actions: Vec<ActionData>,
    pub timeline: Option<Timeline>,
    #[serde(skip_serializing)]
    pub thumbnail: Option<ThumbnailData>,
    pub diagnostics: SceneDiagnostics,
}
