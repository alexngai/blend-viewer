//! Extracts typed modifier specs for the top 5 clean-room modifiers
//! (Mirror, Array, Solidify, Subsurf, Bevel) while preserving stack order for graceful stop.

use blend_dna::{BlendFile, BlockId, StructView};

use crate::extract::{modifier_type_name, read_object_matrix};
use crate::ir::{ModifierSpec, ObjectModifier};

// `ModifierData.mode`: `eModifierMode_Realtime = 1`
const MODIFIER_MODE_REALTIME: i64 = 1;

// `eModifierType` enum values
const MOD_TYPE_SUBSURF: i32 = 1;
const MOD_TYPE_MIRROR: i32 = 5;
const MOD_TYPE_ARMATURE: i32 = 8;
const MOD_TYPE_ARRAY: i32 = 12;
const MOD_TYPE_EDGE_SPLIT: i32 = 13;
const MOD_TYPE_DISPLACE: i32 = 14;
const MOD_TYPE_SMOOTH: i32 = 16;
const MOD_TYPE_CAST: i32 = 17;
const MOD_TYPE_BEVEL: i32 = 24;
const MOD_TYPE_SIMPLE_DEFORM: i32 = 28;
const MOD_TYPE_SOLIDIFY: i32 = 33;
const MOD_TYPE_SCREW: i32 = 34;
const MOD_TYPE_TRIANGULATE: i32 = 44;
const MOD_TYPE_WIREFRAME: i32 = 48;
const MOD_TYPE_WEIGHTED_NORMAL: i32 = 54;
const MOD_TYPE_WELD: i32 = 55;

// `MirrorModifierData.flag`
const MOD_MIR_MIRROR_U: i64 = 1 << 1;
const MOD_MIR_MIRROR_V: i64 = 1 << 2;
const MOD_MIR_AXIS_X: i64 = 1 << 3;
const MOD_MIR_AXIS_Y: i64 = 1 << 4;
const MOD_MIR_AXIS_Z: i64 = 1 << 5;
const MOD_MIR_NO_MERGE: i64 = 1 << 7;
const MOD_MIR_BISECT_AXIS_X: i64 = 1 << 8;
const MOD_MIR_BISECT_AXIS_Y: i64 = 1 << 9;
const MOD_MIR_BISECT_AXIS_Z: i64 = 1 << 10;
const MOD_MIR_BISECT_FLIP_AXIS_X: i64 = 1 << 11;
const MOD_MIR_BISECT_FLIP_AXIS_Y: i64 = 1 << 12;
const MOD_MIR_BISECT_FLIP_AXIS_Z: i64 = 1 << 13;

// `ArrayModifierData.offset_type`
const MOD_ARR_OFF_CONST: i64 = 1 << 0;
const MOD_ARR_OFF_RELATIVE: i64 = 1 << 1;
const MOD_ARR_OFF_OBJ: i64 = 1 << 2;

// `SolidifyModifierData.flag`
const MOD_SOLIDIFY_RIM: i64 = 1 << 0;
const MOD_SOLIDIFY_FLIP: i64 = 1 << 5;
const MOD_SOLIDIFY_NOSHELL: i64 = 1 << 6;

// `BevelModifierData.lim_flags`
const MOD_BEVEL_ANGLE: i64 = 1 << 5;

fn finite(v: f32, default: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        default
    }
}

/// Extracts all viewport-enabled modifiers on an `Object` in exact stack order.
pub fn extract_object_modifiers(
    blend: &BlendFile<'_>,
    ob_view: &StructView<'_>,
    ob_world: &[f32; 16],
) -> Vec<ObjectModifier> {
    let mut out = Vec::new();
    for (stack_index, (mbid, mview)) in ob_view.iter_listbase("modifiers").enumerate() {
        let mode = mview
            .get_int_any("modifier.mode")
            .or_else(|| mview.get_int_any("mode"))
            .unwrap_or(MODIFIER_MODE_REALTIME);
        if (mode & MODIFIER_MODE_REALTIME) == 0 {
            continue;
        }
        let mod_name = mview
            .get_str("modifier.name")
            .or_else(|| mview.get_str("name"))
            .unwrap_or_else(|| format!("Modifier_{stack_index}"));
        let mod_type_num = mview
            .get_int_any("modifier.type")
            .or_else(|| mview.get_int_any("type"))
            .unwrap_or(-1) as i32;
        let mod_type_str = modifier_type_name(mod_type_num).to_string();

        let spec = match mod_type_num {
            MOD_TYPE_MIRROR => extract_mirror(blend, mbid, ob_world)
                .unwrap_or(ModifierSpec::Unsupported {
                    modifier_type: mod_type_str.clone(),
                }),
            MOD_TYPE_ARRAY => extract_array(blend, mbid, ob_world)
                .unwrap_or(ModifierSpec::Unsupported {
                    modifier_type: mod_type_str.clone(),
                }),
            MOD_TYPE_SOLIDIFY => extract_solidify(blend, mbid)
                .unwrap_or(ModifierSpec::Unsupported {
                    modifier_type: mod_type_str.clone(),
                }),
            MOD_TYPE_SUBSURF => extract_subsurf(blend, mbid)
                .unwrap_or(ModifierSpec::Unsupported {
                    modifier_type: mod_type_str.clone(),
                }),
            MOD_TYPE_BEVEL => extract_bevel(blend, mbid)
                .unwrap_or(ModifierSpec::Unsupported {
                    modifier_type: mod_type_str.clone(),
                }),
            MOD_TYPE_ARMATURE => extract_armature(blend, mbid)
                .unwrap_or(ModifierSpec::Unsupported {
                    modifier_type: mod_type_str.clone(),
                }),
            MOD_TYPE_SIMPLE_DEFORM => extract_simple_deform(blend, mbid)
                .unwrap_or(ModifierSpec::Unsupported {
                    modifier_type: mod_type_str.clone(),
                }),
            MOD_TYPE_SCREW => extract_screw(blend, mbid)
                .unwrap_or(ModifierSpec::Unsupported {
                    modifier_type: mod_type_str.clone(),
                }),
            MOD_TYPE_WIREFRAME => extract_wireframe(blend, mbid)
                .unwrap_or(ModifierSpec::Unsupported {
                    modifier_type: mod_type_str.clone(),
                }),
            MOD_TYPE_SMOOTH => extract_smooth(blend, mbid)
                .unwrap_or(ModifierSpec::Unsupported {
                    modifier_type: mod_type_str.clone(),
                }),
            MOD_TYPE_CAST => extract_cast(blend, mbid)
                .unwrap_or(ModifierSpec::Unsupported {
                    modifier_type: mod_type_str.clone(),
                }),
            MOD_TYPE_DISPLACE => extract_displace(blend, mbid)
                .unwrap_or(ModifierSpec::Unsupported {
                    modifier_type: mod_type_str.clone(),
                }),
            MOD_TYPE_EDGE_SPLIT => extract_edge_split(blend, mbid)
                .unwrap_or(ModifierSpec::Unsupported {
                    modifier_type: mod_type_str.clone(),
                }),
            MOD_TYPE_TRIANGULATE => ModifierSpec::Triangulate,
            MOD_TYPE_WELD => extract_weld(blend, mbid)
                .unwrap_or(ModifierSpec::Unsupported {
                    modifier_type: mod_type_str.clone(),
                }),
            MOD_TYPE_WEIGHTED_NORMAL => ModifierSpec::WeightedNormal,
            _ => ModifierSpec::Unsupported {
                modifier_type: mod_type_str.clone(),
            },
        };

        out.push(ObjectModifier {
            name: mod_name,
            modifier_type: mod_type_str,
            stack_index,
            spec,
        });
    }
    out
}

fn extract_simple_deform(blend: &BlendFile<'_>, mbid: BlockId) -> Option<ModifierSpec> {
    let view = blend
        .block_view_as(mbid, "SimpleDeformModifierData", 0)
        .or_else(|| blend.block_view(mbid))?;
    let mode = view.get_int_any("mode").unwrap_or(1).clamp(1, 4) as u8;
    let axis = view.get_int_any("deform_axis").unwrap_or(2).clamp(0, 2) as u8;
    let factor = finite(view.get_f32("factor").unwrap_or(0.0), 0.0);
    let lim = view.get_f32_array::<2>("limit").unwrap_or([0.0, 1.0]);
    Some(ModifierSpec::SimpleDeform {
        mode,
        axis,
        factor,
        limit: [finite(lim[0], 0.0).clamp(0.0, 1.0), finite(lim[1], 1.0).clamp(0.0, 1.0)],
    })
}

fn extract_screw(blend: &BlendFile<'_>, mbid: BlockId) -> Option<ModifierSpec> {
    let view = blend
        .block_view_as(mbid, "ScrewModifierData", 0)
        .or_else(|| blend.block_view(mbid))?;
    let axis = view.get_int_any("axis").unwrap_or(2).clamp(0, 2) as u8;
    let steps = view.get_int_any("steps").unwrap_or(16).clamp(3, 128) as usize;
    let iter = view.get_int_any("iter").unwrap_or(1).clamp(1, 32) as usize;
    let angle = finite(view.get_f32("angle").unwrap_or(std::f32::consts::TAU), std::f32::consts::TAU);
    let screw_ofs = finite(view.get_f32("screw_ofs").unwrap_or(0.0), 0.0);
    Some(ModifierSpec::Screw {
        axis,
        steps,
        iter,
        angle,
        screw_ofs,
    })
}

fn extract_wireframe(blend: &BlendFile<'_>, mbid: BlockId) -> Option<ModifierSpec> {
    let view = blend
        .block_view_as(mbid, "WireframeModifierData", 0)
        .or_else(|| blend.block_view(mbid))?;
    let thickness = finite(view.get_f32("offset").unwrap_or(0.02), 0.02).abs().max(1e-4);
    let flag = view.get_int_any("flag").unwrap_or(1);
    // MOD_WIREFRAME_REPLACE = 1 << 0
    let replace_original = (flag & 1) != 0;
    let mat_offset = view.get_int_any("mat_ofs").unwrap_or(0) as i16;
    Some(ModifierSpec::Wireframe {
        thickness,
        replace_original,
        mat_offset,
    })
}

fn extract_smooth(blend: &BlendFile<'_>, mbid: BlockId) -> Option<ModifierSpec> {
    let view = blend
        .block_view_as(mbid, "SmoothModifierData", 0)
        .or_else(|| blend.block_view(mbid))?;
    let factor = finite(view.get_f32("fac").unwrap_or(0.5), 0.5).clamp(-2.0, 2.0);
    let repeat = view.get_int_any("repeat").unwrap_or(1).clamp(0, 50) as usize;
    let flag = view.get_int_any("flag").unwrap_or(14);
    Some(ModifierSpec::Smooth {
        factor,
        repeat,
        axis_x: (flag & 2) != 0,
        axis_y: (flag & 4) != 0,
        axis_z: (flag & 8) != 0,
    })
}

fn extract_cast(blend: &BlendFile<'_>, mbid: BlockId) -> Option<ModifierSpec> {
    let view = blend
        .block_view_as(mbid, "CastModifierData", 0)
        .or_else(|| blend.block_view(mbid))?;
    let cast_type = view.get_int_any("type").unwrap_or(0).clamp(0, 2) as u8;
    let factor = finite(view.get_f32("fac").unwrap_or(0.5), 0.5).clamp(-2.0, 2.0);
    let radius = finite(view.get_f32("radius").unwrap_or(0.0), 0.0).max(0.0);
    let size = finite(view.get_f32("size").unwrap_or(0.0), 0.0).max(0.0);
    Some(ModifierSpec::Cast {
        cast_type,
        factor,
        radius,
        size,
    })
}

fn extract_displace(blend: &BlendFile<'_>, mbid: BlockId) -> Option<ModifierSpec> {
    let view = blend
        .block_view_as(mbid, "DisplaceModifierData", 0)
        .or_else(|| blend.block_view(mbid))?;
    let strength = finite(view.get_f32("strength").unwrap_or(1.0), 1.0);
    let midlevel = finite(view.get_f32("midlevel").unwrap_or(0.5), 0.5);
    let direction = view.get_int_any("direction").unwrap_or(3) as i32;
    Some(ModifierSpec::Displace {
        strength,
        midlevel,
        direction,
    })
}

fn extract_edge_split(blend: &BlendFile<'_>, mbid: BlockId) -> Option<ModifierSpec> {
    let view = blend
        .block_view_as(mbid, "EdgeSplitModifierData", 0)
        .or_else(|| blend.block_view(mbid))?;
    let split_angle_rad = finite(view.get_f32("split_angle").unwrap_or(0.5236), 0.5236).clamp(0.0, std::f32::consts::PI);
    let flags = view.get_int_any("flags").unwrap_or(1);
    Some(ModifierSpec::EdgeSplit {
        split_angle_rad,
        use_angle: (flags & 1) != 0,
    })
}

fn extract_weld(blend: &BlendFile<'_>, mbid: BlockId) -> Option<ModifierSpec> {
    let view = blend
        .block_view_as(mbid, "WeldModifierData", 0)
        .or_else(|| blend.block_view(mbid))?;
    let merge_dist = finite(view.get_f32("merge_dist").unwrap_or(0.001), 0.001).max(0.0);
    Some(ModifierSpec::Weld { merge_dist })
}

// `ArmatureModifierData.deformflag`: `ARM_DEF_VGROUP = 1`, `ARM_DEF_QUATERNION = 4`
const ARM_DEF_VGROUP: i64 = 1;
const ARM_DEF_QUATERNION: i64 = 4;

fn extract_armature(blend: &BlendFile<'_>, mbid: BlockId) -> Option<ModifierSpec> {
    let view = blend
        .block_view_as(mbid, "ArmatureModifierData", 0)
        .or_else(|| blend.block_view(mbid))?;
    let object_name = view
        .deref_struct("object")
        .and_then(|o| o.id_name());
    let deformflag = view.get_int_any("deformflag").unwrap_or(ARM_DEF_VGROUP);
    Some(ModifierSpec::Armature {
        object_name,
        use_vertex_groups: (deformflag & ARM_DEF_VGROUP) != 0,
        preserve_volume: (deformflag & ARM_DEF_QUATERNION) != 0,
    })
}

fn extract_mirror(
    blend: &BlendFile<'_>,
    mbid: BlockId,
    ob_world: &[f32; 16],
) -> Option<ModifierSpec> {
    let view = blend
        .block_view_as(mbid, "MirrorModifierData", 0)
        .or_else(|| blend.block_view(mbid))?;
    let flag = view.get_int_any("flag").unwrap_or(MOD_MIR_AXIS_X);
    let tolerance = finite(view.get_f32("tolerance").unwrap_or(0.001), 0.001).max(0.0);
    let uv_off = view.get_f32_array::<2>("uv_offset").unwrap_or([0.0, 0.0]);
    let mirror_ob_matrix = view
        .deref_struct("mirror_ob")
        .map(|mv| relative_transform(ob_world, &read_object_matrix(&mv)));

    Some(ModifierSpec::Mirror {
        axis_x: (flag & MOD_MIR_AXIS_X) != 0,
        axis_y: (flag & MOD_MIR_AXIS_Y) != 0,
        axis_z: (flag & MOD_MIR_AXIS_Z) != 0,
        bisect_x: (flag & MOD_MIR_BISECT_AXIS_X) != 0,
        bisect_y: (flag & MOD_MIR_BISECT_AXIS_Y) != 0,
        bisect_z: (flag & MOD_MIR_BISECT_AXIS_Z) != 0,
        flip_x: (flag & MOD_MIR_BISECT_FLIP_AXIS_X) != 0,
        flip_y: (flag & MOD_MIR_BISECT_FLIP_AXIS_Y) != 0,
        flip_z: (flag & MOD_MIR_BISECT_FLIP_AXIS_Z) != 0,
        merge: (flag & MOD_MIR_NO_MERGE) == 0,
        tolerance,
        mirror_u: (flag & MOD_MIR_MIRROR_U) != 0,
        mirror_v: (flag & MOD_MIR_MIRROR_V) != 0,
        uv_offset: [finite(uv_off[0], 0.0), finite(uv_off[1], 0.0)],
        mirror_ob_matrix,
    })
}

fn extract_array(
    blend: &BlendFile<'_>,
    mbid: BlockId,
    ob_world: &[f32; 16],
) -> Option<ModifierSpec> {
    let view = blend
        .block_view_as(mbid, "ArrayModifierData", 0)
        .or_else(|| blend.block_view(mbid))?;
    let count = view.get_int_any("count").unwrap_or(2).clamp(1, 256) as usize;
    let offset_type = view.get_int_any("offset_type").unwrap_or(MOD_ARR_OFF_RELATIVE);
    let off = view.get_f32_array::<3>("offset").unwrap_or([0.0, 0.0, 0.0]);
    let scale = view.get_f32_array::<3>("scale").unwrap_or([1.0, 0.0, 0.0]);
    let uv_off = view.get_f32_array::<2>("uv_offset").unwrap_or([0.0, 0.0]);
    let object_delta_matrix = if (offset_type & MOD_ARR_OFF_OBJ) != 0 {
        view.deref_struct("offset_ob")
            .map(|ov| relative_transform(ob_world, &read_object_matrix(&ov)))
    } else {
        None
    };

    Some(ModifierSpec::Array {
        count,
        use_constant: (offset_type & MOD_ARR_OFF_CONST) != 0,
        constant_offset: [
            finite(off[0], 0.0),
            finite(off[1], 0.0),
            finite(off[2], 0.0),
        ],
        use_relative: (offset_type & MOD_ARR_OFF_RELATIVE) != 0,
        relative_offset: [
            finite(scale[0], 1.0),
            finite(scale[1], 0.0),
            finite(scale[2], 0.0),
        ],
        use_object: (offset_type & MOD_ARR_OFF_OBJ) != 0,
        object_delta_matrix,
        uv_offset: [finite(uv_off[0], 0.0), finite(uv_off[1], 0.0)],
    })
}

fn extract_solidify(blend: &BlendFile<'_>, mbid: BlockId) -> Option<ModifierSpec> {
    let view = blend
        .block_view_as(mbid, "SolidifyModifierData", 0)
        .or_else(|| blend.block_view(mbid))?;
    let thickness = finite(view.get_f32("offset").unwrap_or(0.01), 0.01);
    let offset_fac = finite(view.get_f32("offset_fac").unwrap_or(-1.0), -1.0).clamp(-1.0, 1.0);
    let flag = view.get_int_any("flag").unwrap_or(MOD_SOLIDIFY_RIM);
    let mat_offset = view.get_int_any("mat_ofs").unwrap_or(0) as i16;
    let mat_offset_rim = view.get_int_any("mat_ofs_rim").unwrap_or(0) as i16;

    Some(ModifierSpec::Solidify {
        thickness,
        offset_fac,
        use_rim: (flag & MOD_SOLIDIFY_RIM) != 0,
        only_rim: (flag & MOD_SOLIDIFY_NOSHELL) != 0,
        flip_normals: (flag & MOD_SOLIDIFY_FLIP) != 0,
        mat_offset,
        mat_offset_rim,
    })
}

fn extract_subsurf(blend: &BlendFile<'_>, mbid: BlockId) -> Option<ModifierSpec> {
    let view = blend
        .block_view_as(mbid, "SubsurfModifierData", 0)
        .or_else(|| blend.block_view(mbid))?;
    let subdiv_type = view.get_int_any("subdivType").unwrap_or(0);
    let levels = view.get_int_any("levels").unwrap_or(1).clamp(0, 4) as u8;
    Some(ModifierSpec::Subsurf {
        simple: subdiv_type == 1,
        levels,
    })
}

fn extract_bevel(blend: &BlendFile<'_>, mbid: BlockId) -> Option<ModifierSpec> {
    let view = blend
        .block_view_as(mbid, "BevelModifierData", 0)
        .or_else(|| blend.block_view(mbid))?;
    let width = finite(view.get_f32("value").unwrap_or(0.1), 0.1).max(0.0);
    let segments = view.get_int_any("res").unwrap_or(1).clamp(1, 8) as u8;
    let affect_type = view.get_int_any("affect_type").unwrap_or(1);
    let lim_flags = view.get_int_any("lim_flags").unwrap_or(0);
    let bevel_angle = finite(view.get_f32("bevel_angle").unwrap_or(0.5236), 0.5236);
    let profile = finite(view.get_f32("profile").unwrap_or(0.5), 0.5).clamp(0.0, 1.0);

    Some(ModifierSpec::Bevel {
        width,
        segments,
        vertices_only: affect_type == 0,
        angle_limit_rad: if (lim_flags & MOD_BEVEL_ANGLE) != 0 {
            Some(bevel_angle)
        } else {
            None
        },
        profile,
    })
}

/// Computes `inv(ob_world) * other_world` for relative modifier reference objects.
fn relative_transform(ob_world: &[f32; 16], other_world: &[f32; 16]) -> [f32; 16] {
    let inv = invert_mat4(ob_world);
    mul_mat4(&inv, other_world)
}

fn mul_mat4(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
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
