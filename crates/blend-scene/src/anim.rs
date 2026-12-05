//! Armature, Pose, Transform, Action/FCurve (including Blender 4.4+ layered Actions/Slots
//! fallback probing), and Timeline extraction.

use std::collections::{HashMap, HashSet};

use blend_dna::{BlendFile, BlockId, StructView};

use crate::ir::{
    ActionData, ArmatureData, BoneData, ChannelProperty, ChannelTarget, FCurveData, Keyframe,
    PoseChannelData, Timeline, TransformChannels, UnsupportedAnimation,
};

// `Bone.flag`: `BONE_NO_DEFORM = 1 << 12`
const BONE_NO_DEFORM: i64 = 1 << 12;

const IDENTITY_MAT4: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0, //
];

fn finite(v: f32, default: f32) -> f32 {
    if v.is_finite() { v } else { default }
}

fn finite3(v: [f32; 3], d: [f32; 3]) -> [f32; 3] {
    [finite(v[0], d[0]), finite(v[1], d[1]), finite(v[2], d[2])]
}

fn finite4(v: [f32; 4], d: [f32; 4]) -> [f32; 4] {
    [
        finite(v[0], d[0]),
        finite(v[1], d[1]),
        finite(v[2], d[2]),
        finite(v[3], d[3]),
    ]
}

fn read_mat4_or_identity(view: &StructView<'_>, field: &str) -> [f32; 16] {
    let Some(m) = view.get_f32_array::<16>(field) else {
        return IDENTITY_MAT4;
    };
    let mut out = [0.0f32; 16];
    let mut all_zero = true;
    for i in 0..16 {
        let s = finite(m[i], IDENTITY_MAT4[i]);
        if s != 0.0 {
            all_zero = false;
        }
        out[i] = s;
    }
    if all_zero { IDENTITY_MAT4 } else { out }
}

/// Reads an `Object`'s local transform channels (`loc`, `rot`, `quat`, `size`, deltas).
pub fn extract_object_transform(view: &StructView<'_>) -> TransformChannels {
    let location = finite3(view.get_f32_array::<3>("loc").unwrap_or([0.0; 3]), [0.0; 3]);
    let rotation_euler = finite3(view.get_f32_array::<3>("rot").unwrap_or([0.0; 3]), [0.0; 3]);
    let rotation_quaternion = finite4(
        view.get_f32_array::<4>("quat").unwrap_or([1.0, 0.0, 0.0, 0.0]),
        [1.0, 0.0, 0.0, 0.0],
    );
    let rot_axis = finite3(
        view.get_f32_array::<3>("rotAxis").unwrap_or([0.0, 0.0, 1.0]),
        [0.0, 0.0, 1.0],
    );
    let rot_angle = finite(view.get_f32("rotAngle").unwrap_or(0.0), 0.0);
    let rotation_mode = view.get_int_any("rotmode").unwrap_or(1) as i16;
    let scale = finite3(
        view.get_f32_array::<3>("scale")
            .or_else(|| view.get_f32_array::<3>("size"))
            .unwrap_or([1.0; 3]),
        [1.0; 3],
    );
    let delta_location = finite3(view.get_f32_array::<3>("dloc").unwrap_or([0.0; 3]), [0.0; 3]);
    let delta_rotation_euler = finite3(view.get_f32_array::<3>("drot").unwrap_or([0.0; 3]), [0.0; 3]);
    let delta_scale = finite3(
        view.get_f32_array::<3>("dscale")
            .or_else(|| view.get_f32_array::<3>("dsize"))
            .unwrap_or([1.0; 3]),
        [1.0; 3],
    );

    TransformChannels {
        location,
        rotation_euler,
        rotation_quaternion,
        rotation_axis_angle: [rot_angle, rot_axis[0], rot_axis[1], rot_axis[2]],
        rotation_mode,
        scale,
        delta_location,
        delta_rotation_euler,
        delta_scale,
    }
}

/// Reads `Object.parentinv` (defaulting to identity if absent or all-zero).
pub fn extract_parent_inverse(view: &StructView<'_>) -> [f32; 16] {
    read_mat4_or_identity(view, "parentinv")
}

/// Extracts a `bArmature` datablock into a parent-before-child [`ArmatureData`].
pub fn extract_armature(blend: &BlendFile<'_>, arm_bid: BlockId) -> Option<ArmatureData> {
    let view = blend.block_view(arm_bid)?;
    let name = view.id_name().unwrap_or_else(|| "Armature".to_string());
    let mut bones = Vec::new();
    let mut visited = HashSet::new();

    for (bbid, bview) in view.iter_listbase("bonebase") {
        collect_bone_tree(bbid, &bview, None, &mut visited, &mut bones);
    }

    Some(ArmatureData { name, bones })
}

fn collect_bone_tree(
    bbid: BlockId,
    bview: &StructView<'_>,
    parent: Option<usize>,
    visited: &mut HashSet<BlockId>,
    out: &mut Vec<BoneData>,
) {
    if !visited.insert(bbid) || out.len() >= 256 {
        return;
    }
    let name = bview
        .get_str("name")
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("Bone_{}", out.len()));
    let arm_mat = read_mat4_or_identity(bview, "arm_mat");
    let length = finite(bview.get_f32("length").unwrap_or(1.0), 1.0).max(1e-4);
    let flag = bview.get_int_any("flag").unwrap_or(0);
    let deform = (flag & BONE_NO_DEFORM) == 0;

    let my_idx = out.len();
    out.push(BoneData {
        name,
        parent,
        arm_mat,
        length,
        deform,
    });

    for (cbid, cview) in bview.iter_listbase("childbase") {
        collect_bone_tree(cbid, &cview, Some(my_idx), visited, out);
    }
}

/// Extracts `bPoseChannel` rest/pose transforms from `Object.pose`.
pub fn extract_pose(ob_view: &StructView<'_>, armature: Option<&ArmatureData>) -> Vec<PoseChannelData> {
    let Some(pose_view) = ob_view.deref_struct("pose") else {
        return Vec::new();
    };
    let bone_name_to_idx: HashMap<&str, usize> = armature
        .map(|a| {
            a.bones
                .iter()
                .enumerate()
                .map(|(i, b)| (b.name.as_str(), i))
                .collect()
        })
        .unwrap_or_default();

    let mut out = Vec::new();
    for (_cbid, pview) in pose_view.iter_listbase("chanbase") {
        let name = pview.get_str("name").unwrap_or_default();
        if name.is_empty() {
            continue;
        }
        let location = finite3(pview.get_f32_array::<3>("loc").unwrap_or([0.0; 3]), [0.0; 3]);
        let rotation_euler = finite3(pview.get_f32_array::<3>("eul").unwrap_or([0.0; 3]), [0.0; 3]);
        let rotation_quaternion = finite4(
            pview.get_f32_array::<4>("quat").unwrap_or([1.0, 0.0, 0.0, 0.0]),
            [1.0, 0.0, 0.0, 0.0],
        );
        let rot_axis = finite3(
            pview.get_f32_array::<3>("rotAxis").unwrap_or([0.0, 0.0, 1.0]),
            [0.0, 0.0, 1.0],
        );
        let rot_angle = finite(pview.get_f32("rotAngle").unwrap_or(0.0), 0.0);
        let rotation_mode = pview.get_int_any("rotmode").unwrap_or(0) as i16;
        let scale = finite3(
            pview.get_f32_array::<3>("size")
                .or_else(|| pview.get_f32_array::<3>("scale"))
                .unwrap_or([1.0; 3]),
            [1.0; 3],
        );

        let bone_index = bone_name_to_idx.get(name.as_str()).copied();
        out.push(PoseChannelData {
            name,
            bone_index,
            channels: TransformChannels {
                location,
                rotation_euler,
                rotation_quaternion,
                rotation_axis_angle: [rot_angle, rot_axis[0], rot_axis[1], rot_axis[2]],
                rotation_mode,
                scale,
                delta_location: [0.0; 3],
                delta_rotation_euler: [0.0; 3],
                delta_scale: [1.0; 3],
            },
        });
    }
    out
}

/// Extracts scene timeline parameters (`RenderData.sfra`, `efra`, `cfra`, `frs_sec`).
pub fn extract_timeline(scene_view: &StructView<'_>) -> Option<Timeline> {
    let r = scene_view.sub_struct("r")?;
    let frame_start = r.get_int_any("sfra").unwrap_or(1) as i32;
    let frame_end = r.get_int_any("efra").unwrap_or(250).max(frame_start as i64) as i32;
    let frame_current = r.get_int_any("cfra").unwrap_or(frame_start as i64) as i32;
    let frs_sec = r.get_int_any("frs_sec").unwrap_or(24).max(1) as f32;
    let frs_sec_base = finite(r.get_f32("frs_sec_base").unwrap_or(1.0), 1.0).max(0.001);
    let fps = (frs_sec / frs_sec_base).clamp(1.0, 240.0);
    Some(Timeline {
        fps,
        frame_start,
        frame_end,
        frame_current,
    })
}

/// Extracts an `Object`'s active `AnimData.action` (supporting classic `bAction.curves`
/// as well as Blender 4.4+ layered Actions / ActionSlots).
pub fn extract_object_action(
    blend: &BlendFile<'_>,
    ob_view: &StructView<'_>,
    owner_name: &str,
    unsupported: &mut Vec<UnsupportedAnimation>,
) -> Option<(BlockId, i32, ActionData)> {
    let adt = ob_view.deref_struct("adt")?;

    // Check for unsupported NLA strips or drivers and surface diagnostics without failing
    if adt.iter_listbase("nla_tracks").next().is_some() {
        unsupported.push(UnsupportedAnimation {
            owner_name: owner_name.to_string(),
            detail: "NLA tracks (only active Action is evaluated)".to_string(),
        });
    }
    if adt.iter_listbase("drivers").next().is_some() {
        unsupported.push(UnsupportedAnimation {
            owner_name: owner_name.to_string(),
            detail: "Animation drivers".to_string(),
        });
    }

    let act_bid = adt.deref_block("action")?;
    let slot_handle = adt.get_int_any("slot_handle").unwrap_or(0) as i32;
    let act_view = blend.block_view(act_bid)?;
    let name = act_view.id_name().unwrap_or_else(|| "Action".to_string());

    let mut fcurves = Vec::new();

    // 1. Classic Blender 2.8 - 4.3 `bAction.curves` ListBase
    for (_fc_bid, fc_view) in act_view.iter_listbase("curves") {
        if let Some(fc) = extract_fcurve(blend, &fc_view) {
            fcurves.push(fc);
        }
    }

    // 2. Blender 4.4+ Layered Actions: `layer_array` -> `strip_array` -> `channelbag_array` -> `fcurve_array`
    if fcurves.is_empty() {
        extract_layered_action_fcurves(blend, &act_view, slot_handle, &mut fcurves);
    }

    if fcurves.is_empty() {
        return None;
    }

    Some((act_bid, slot_handle, ActionData { name, fcurves }))
}

fn extract_layered_action_fcurves(
    blend: &BlendFile<'_>,
    act_view: &StructView<'_>,
    slot_handle: i32,
    out: &mut Vec<FCurveData>,
) {
    let layer_num = act_view.get_int_any("layer_array_num").unwrap_or(0).max(0) as usize;
    let Some(layers_bid) = act_view.deref_block("layer_array") else {
        return;
    };
    let layer_ptrs = blend.block_ptrs(layers_bid);
    for &lptr in layer_ptrs.iter().take(layer_num) {
        if lptr == 0 {
            continue;
        }
        let Some(lbid) = blend.resolve_ptr(act_view.owner_id(), lptr) else {
            continue;
        };
        let Some(lview) = blend
            .block_view(lbid)
            .or_else(|| blend.block_view_as(lbid, "ActionLayer", 0))
        else {
            continue;
        };
        let strip_num = lview.get_int_any("strip_array_num").unwrap_or(0).max(0) as usize;
        let Some(strips_bid) = lview.deref_block("strip_array") else {
            continue;
        };
        for &sptr in blend.block_ptrs(strips_bid).iter().take(strip_num) {
            if sptr == 0 {
                continue;
            }
            let Some(sbid) = blend.resolve_ptr(act_view.owner_id(), sptr) else {
                continue;
            };
            let Some(sview) = blend
                .block_view(sbid)
                .or_else(|| blend.block_view_as(sbid, "ActionStrip", 0))
            else {
                continue;
            };
            // Keyframe strip holds `data_index` into `Action.strip_data` or embedded `channelbag_array`
            let cb_num = sview
                .get_int_any("channelbag_array_num")
                .unwrap_or(0)
                .max(0) as usize;
            let Some(cbs_bid) = sview.deref_block("channelbag_array") else {
                continue;
            };
            for &cptr in blend.block_ptrs(cbs_bid).iter().take(cb_num) {
                if cptr == 0 {
                    continue;
                }
                let Some(cbid) = blend.resolve_ptr(act_view.owner_id(), cptr) else {
                    continue;
                };
                let Some(cbview) = blend
                    .block_view(cbid)
                    .or_else(|| blend.block_view_as(cbid, "ActionChannelbag", 0))
                else {
                    continue;
                };
                let cb_slot = cbview.get_int_any("slot_handle").unwrap_or(0) as i32;
                if slot_handle != 0 && cb_slot != 0 && cb_slot != slot_handle {
                    continue;
                }
                let fc_num = cbview.get_int_any("fcurve_array_num").unwrap_or(0).max(0) as usize;
                let Some(fcs_bid) = cbview.deref_block("fcurve_array") else {
                    continue;
                };
                for &fptr in blend.block_ptrs(fcs_bid).iter().take(fc_num) {
                    if fptr == 0 {
                        continue;
                    }
                    let Some(fbid) = blend.resolve_ptr(act_view.owner_id(), fptr) else {
                        continue;
                    };
                    if let Some(fview) = blend
                        .block_view(fbid)
                        .or_else(|| blend.block_view_as(fbid, "FCurve", 0))
                    {
                        if let Some(fc) = extract_fcurve(blend, &fview) {
                            out.push(fc);
                        }
                    }
                }
            }
        }
    }
}

fn extract_fcurve(blend: &BlendFile<'_>, fc_view: &StructView<'_>) -> Option<FCurveData> {
    let rna_path = fc_view.get_str("rna_path")?;
    let (target, property) = parse_rna_path(&rna_path)?;
    let array_index = fc_view.get_int_any("array_index").unwrap_or(0).max(0) as usize;
    let extend = fc_view.get_int_any("extend").unwrap_or(0).clamp(0, 1) as u8;
    let totvert = fc_view.get_int_any("totvert").unwrap_or(0).max(0) as usize;
    if totvert == 0 {
        return None;
    }

    let mut keys = Vec::with_capacity(totvert.min(4096));
    if let Some(bezt_bid) = fc_view.deref_block("bezt") {
        let count = totvert.min(4096);
        for i in 0..count {
            let Some(bz) = blend
                .block_view_at(bezt_bid, i)
                .or_else(|| blend.block_view_as(bezt_bid, "BezTriple", i))
            else {
                break;
            };
            let Some(v) = bz.get_f32_array::<9>("vec") else {
                continue;
            };
            let ipo = bz.get_u8("ipo").unwrap_or(2);
            keys.push(Keyframe {
                handle_left: [finite(v[0], 0.0), finite(v[1], 0.0)],
                co: [finite(v[3], 0.0), finite(v[4], 0.0)],
                handle_right: [finite(v[6], 0.0), finite(v[7], 0.0)],
                interpolation: ipo,
            });
        }
    } else if let Some(fpt_bid) = fc_view.deref_block("fpt") {
        // Baked dense samples (`FPoint { float vec[2]; }`)
        let count = totvert.min(4096);
        for i in 0..count {
            let Some(fp) = blend
                .block_view_at(fpt_bid, i)
                .or_else(|| blend.block_view_as(fpt_bid, "FPoint", i))
            else {
                break;
            };
            let Some(v) = fp.get_f32_array::<2>("vec") else {
                continue;
            };
            let p = [finite(v[0], 0.0), finite(v[1], 0.0)];
            keys.push(Keyframe {
                handle_left: p,
                co: p,
                handle_right: p,
                interpolation: 1, // Linear
            });
        }
    }

    if keys.is_empty() {
        return None;
    }

    keys.sort_by(|a, b| a.co[0].partial_cmp(&b.co[0]).unwrap_or(std::cmp::Ordering::Equal));

    Some(FCurveData {
        target,
        property,
        array_index,
        extend,
        keys,
    })
}

fn parse_rna_path(path: &str) -> Option<(ChannelTarget, ChannelProperty)> {
    if let Some(rest) = path.strip_prefix("pose.bones[") {
        let close = rest.find("].")?;
        let raw_name = &rest[..close];
        let bone_name = raw_name
            .trim()
            .trim_matches('"')
            .trim_matches('\'')
            .replace("\\\"", "\"");
        let prop_str = &rest[close + 2..];
        let prop = parse_property(prop_str)?;
        return Some((ChannelTarget::PoseBone { bone_name }, prop));
    }
    let prop = parse_property(path)?;
    Some((ChannelTarget::Object, prop))
}

fn parse_property(prop: &str) -> Option<ChannelProperty> {
    match prop {
        "location" => Some(ChannelProperty::Location),
        "rotation_euler" => Some(ChannelProperty::RotationEuler),
        "rotation_quaternion" => Some(ChannelProperty::RotationQuaternion),
        "rotation_axis_angle" => Some(ChannelProperty::RotationAxisAngle),
        "scale" => Some(ChannelProperty::Scale),
        "delta_location" => Some(ChannelProperty::DeltaLocation),
        "delta_rotation_euler" => Some(ChannelProperty::DeltaRotationEuler),
        "delta_scale" => Some(ChannelProperty::DeltaScale),
        _ => None,
    }
}
