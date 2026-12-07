//! Armature, Pose, Transform, Action/FCurve (including Blender 4.4+ layered Actions/Slots
//! fallback probing), and Timeline extraction.

use std::collections::{HashMap, HashSet};

use blend_dna::{BlendFile, BlockId, StructView};

use crate::ir::{
    ActionData, ArmatureData, BoneData, ChannelProperty, ChannelTarget, ConstraintData,
    ConstraintKind, DriverData, DriverVarData, FCurveCycles, FCurveData, Keyframe, NlaStripData,
    PoseChannelData, Timeline, TransformChannels,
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

pub(crate) fn read_mat4_or_identity(view: &StructView<'_>, field: &str) -> [f32; 16] {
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

/// Composes an object's local matrix (column-major) from its transform channels, matching
/// Blender's `BKE_object_to_mat4` and the viewer's `composeBlenderMatrix`.
pub(crate) fn compose_local_matrix(t: &TransformChannels) -> [f32; 16] {
    let euler = |e: [f32; 3], mode: i16| -> [f32; 9] {
        let (sx, cx) = e[0].sin_cos();
        let (sy, cy) = e[1].sin_cos();
        let (sz, cz) = e[2].sin_cos();
        let rx = [1.0, 0.0, 0.0, 0.0, cx, sx, 0.0, -sx, cx];
        let ry = [cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy];
        let rz = [cz, sz, 0.0, -sz, cz, 0.0, 0.0, 0.0, 1.0];
        let (a, b, c) = match mode {
            2 => (ry, rz, rx),
            3 => (rz, rx, ry),
            4 => (rx, rz, ry),
            5 => (ry, rx, rz),
            6 => (rx, ry, rz),
            _ => (rz, ry, rx),
        };
        mul3(&mul3(&a, &b), &c)
    };
    let quat = |q: [f32; 4]| -> [f32; 9] {
        let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        if len < 1e-8 {
            return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        }
        let (w, x, y, z) = (q[0] / len, q[1] / len, q[2] / len, q[3] / len);
        [
            1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y),
            2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x),
            2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y),
        ]
    };
    let mut rot = match t.rotation_mode {
        0 => quat(t.rotation_quaternion),
        -1 => {
            let [angle, ax, ay, az] = t.rotation_axis_angle;
            let len = (ax * ax + ay * ay + az * az).sqrt();
            if len < 1e-6 {
                quat([1.0, 0.0, 0.0, 0.0])
            } else {
                let (s, c) = (angle * 0.5).sin_cos();
                quat([c, ax / len * s, ay / len * s, az / len * s])
            }
        }
        mode => euler(t.rotation_euler, mode),
    };
    // ponytail: delta rotation is applied as XYZ Euler for every mode (Blender uses a delta quat/axis
    // for quaternion/axis-angle objects); matches the JS animator.
    if t.delta_rotation_euler != [0.0; 3] {
        rot = mul3(&euler(t.delta_rotation_euler, 1), &rot);
    }
    let mut m = IDENTITY_MAT4;
    for col in 0..3 {
        let s = t.scale[col] * t.delta_scale[col];
        for row in 0..3 {
            m[col * 4 + row] = rot[col * 3 + row] * s;
        }
        m[12 + col] = t.location[col] + t.delta_location[col];
    }
    m
}

fn mul3(a: &[f32; 9], b: &[f32; 9]) -> [f32; 9] {
    let mut out = [0.0f32; 9];
    for col in 0..3 {
        for row in 0..3 {
            out[col * 3 + row] = (0..3).map(|k| a[k * 3 + row] * b[col * 3 + k]).sum();
        }
    }
    out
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
            constraints: Vec::new(),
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

/// Actions extracted so far (or found empty), keyed by `(bAction, slot_handle)`. Objects,
/// shape keys and NLA strips share actions; checking before extracting also keeps a hostile
/// file that aliases one large action from many places from multiplying the work.
#[derive(Default)]
pub struct ActionCache {
    pub actions: Vec<ActionData>,
    index: HashMap<(BlockId, i32), Option<usize>>,
}

impl ActionCache {
    pub fn get_or_extract(&mut self, blend: &BlendFile<'_>, act_bid: BlockId, slot: i32) -> Option<usize> {
        if let Some(&hit) = self.index.get(&(act_bid, slot)) {
            return hit;
        }
        let mut fcurves = Vec::new();
        let mut name = "Action".to_string();
        if let Some(act_view) = blend.block_view(act_bid) {
            name = act_view.id_name().unwrap_or(name);
            collect_action_fcurves(blend, &act_view, slot, &mut fcurves);
        }
        let idx = (!fcurves.is_empty()).then(|| {
            self.actions.push(ActionData { name, fcurves });
            self.actions.len() - 1
        });
        self.index.insert((act_bid, slot), idx);
        idx
    }
}

/// Resolves an ID datablock's active `AnimData.action` (classic `bAction.curves` or Blender
/// 4.4+ layered Actions / ActionSlots) to an index in `cache.actions`.
pub fn extract_object_action(
    blend: &BlendFile<'_>,
    id_view: &StructView<'_>,
    cache: &mut ActionCache,
) -> Option<usize> {
    let adt = id_view.deref_struct("adt")?;
    let slot_handle = adt.get_int_any("slot_handle").unwrap_or(0) as i32;
    cache.get_or_extract(blend, adt.deref_block("action")?, slot_handle)
}

fn collect_action_fcurves(
    blend: &BlendFile<'_>,
    act_view: &StructView<'_>,
    slot_handle: i32,
    fcurves: &mut Vec<FCurveData>,
) {
    let start_len = fcurves.len();
    for (_fc_bid, fc_view) in act_view.iter_listbase("curves") {
        if let Some(fc) = extract_fcurve(blend, &fc_view) {
            fcurves.push(fc);
        }
    }
    if fcurves.len() == start_len {
        extract_layered_action_fcurves(blend, act_view, slot_handle, fcurves);
    }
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
    // Each block once: aliased pointer arrays would otherwise multiply the nested loops.
    let mut seen = HashSet::new();
    let layer_ptrs = blend.block_ptrs(layers_bid);
    for &lptr in layer_ptrs.iter().take(layer_num) {
        if lptr == 0 {
            continue;
        }
        let Some(lbid) = blend.resolve_ptr(act_view.owner_id(), lptr).filter(|b| seen.insert(*b)) else {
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
            let Some(sbid) = blend.resolve_ptr(act_view.owner_id(), sptr).filter(|b| seen.insert(*b)) else {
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
                let Some(cbid) = blend.resolve_ptr(act_view.owner_id(), cptr).filter(|b| seen.insert(*b)) else {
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
                    let Some(fbid) = blend.resolve_ptr(act_view.owner_id(), fptr).filter(|b| seen.insert(*b)) else {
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
    let cycles = extract_fcurve_cycles(blend, fc_view);

    Some(FCurveData {
        target,
        property,
        array_index,
        extend,
        cycles,
        keys,
    })
}

fn extract_fcurve_cycles(blend: &BlendFile<'_>, fc_view: &StructView<'_>) -> Option<FCurveCycles> {
    for (_mbid, mview) in fc_view.iter_listbase("modifiers") {
        let mtype = mview.get_int_any("type").unwrap_or(0);
        let flag = mview.get_int_any("flag").unwrap_or(0);
        // `FMODIFIER_FLAG_DISABLED = 1 << 0`, `FMODIFIER_FLAG_MUTED = 1 << 3`
        if (flag & (1 | 8)) != 0 {
            continue;
        }
        // `FMODIFIER_TYPE_CYCLES = 4`
        if mtype == 4 {
            if let Some(dbid) = mview.deref_block("data") {
                if let Some(cv) = blend
                    .block_view_as(dbid, "FMod_Cycles", 0)
                    .or_else(|| blend.block_view(dbid))
                {
                    let before_mode = cv.get_int_any("before_mode").unwrap_or(0).clamp(0, 3) as u8;
                    let after_mode = cv.get_int_any("after_mode").unwrap_or(0).clamp(0, 3) as u8;
                    let before_cycles = cv.get_int_any("before_cycles").unwrap_or(0).max(0) as u16;
                    let after_cycles = cv.get_int_any("after_cycles").unwrap_or(0).max(0) as u16;
                    if before_mode != 0 || after_mode != 0 {
                        return Some(FCurveCycles {
                            before_mode,
                            after_mode,
                            before_cycles,
                            after_cycles,
                        });
                    }
                }
            }
        }
    }
    None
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
    if let Some(rest) = path.strip_prefix("key_blocks[") {
        let close = rest.find("].")?;
        let raw_name = &rest[..close];
        let key_name = raw_name
            .trim()
            .trim_matches('"')
            .trim_matches('\'')
            .replace("\\\"", "\"");
        let prop_str = &rest[close + 2..];
        if prop_str == "value" {
            return Some((ChannelTarget::ShapeKey { key_name }, ChannelProperty::Value));
        }
        return None;
    }
    if let Some(prop) = parse_data_property(path) {
        return Some((ChannelTarget::Data, prop));
    }
    let prop = parse_property(path)?;
    Some((ChannelTarget::Object, prop))
}

fn parse_data_property(prop: &str) -> Option<ChannelProperty> {
    match prop {
        "lens" => Some(ChannelProperty::Lens),
        "energy" => Some(ChannelProperty::Energy),
        "color" => Some(ChannelProperty::Color),
        _ => None,
    }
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

// Blender `DNA_constraint_types.h` constants (verified against Blender 4.0 SDNA)
const CONSTRAINT_TYPE_CHILDOF: i64 = 1;
const CONSTRAINT_TYPE_TRACKTO: i64 = 2;
const CONSTRAINT_TYPE_KINEMATIC: i64 = 3;
const CONSTRAINT_TYPE_ROTLIMIT: i64 = 5;
const CONSTRAINT_TYPE_LOCLIMIT: i64 = 6;
const CONSTRAINT_TYPE_SIZELIMIT: i64 = 7;
const CONSTRAINT_TYPE_ROTLIKE: i64 = 8;
const CONSTRAINT_TYPE_LOCLIKE: i64 = 9;
const CONSTRAINT_TYPE_SIZELIKE: i64 = 10;
const CONSTRAINT_TYPE_STRETCHTO: i64 = 15;
const CONSTRAINT_TYPE_MINMAX: i64 = 16;
const CONSTRAINT_TYPE_DAMPTRACK: i64 = 21;
const CONSTRAINT_TYPE_TRANSLIKE: i64 = 23;

const CONSTRAINT_DISABLE: i64 = 1 << 2;
const CONSTRAINT_OFF: i64 = 1 << 9;

/// Extracts supported constraints from `Object.constraints` or `bPoseChannel.constraints`.
pub fn extract_constraints(
    blend: &BlendFile<'_>,
    owner_view: &StructView<'_>,
    ob_bid_to_index: &HashMap<BlockId, usize>,
) -> Vec<ConstraintData> {
    let mut out = Vec::new();
    for (_cbid, cview) in owner_view.iter_listbase("constraints") {
        let flag = cview.get_int_any("flag").unwrap_or(0);
        if (flag & (CONSTRAINT_DISABLE | CONSTRAINT_OFF)) != 0 {
            continue;
        }
        let influence = finite(cview.get_f32("enforce").unwrap_or(1.0), 1.0).clamp(0.0, 1.0);
        if influence <= 1e-6 {
            continue;
        }
        let name = cview.get_str("name").unwrap_or_default();
        let ctype = cview.get_int_any("type").unwrap_or(0);
        let Some(dbid) = cview.deref_block("data") else {
            continue;
        };

        let resolve_tar = |v: &StructView<'_>, field: &str| -> Option<usize> {
            v.deref_block(field)
                .and_then(|bid| ob_bid_to_index.get(&bid).copied())
        };
        let read_sub = |v: &StructView<'_>, field: &str| -> Option<String> {
            v.get_str(field).filter(|s| !s.is_empty())
        };

        match ctype {
            CONSTRAINT_TYPE_LOCLIKE => {
                if let Some(dv) = blend
                    .block_view_as(dbid, "bLocateLikeConstraint", 0)
                    .or_else(|| blend.block_view(dbid))
                {
                    let f = dv.get_int_any("flag").unwrap_or(7);
                    out.push(ConstraintData {
                        name,
                        influence,
                        target_object: resolve_tar(&dv, "tar"),
                        subtarget: read_sub(&dv, "subtarget"),
                        kind: ConstraintKind::CopyLocation {
                            use_x: (f & 1) != 0,
                            use_y: (f & 2) != 0,
                            use_z: (f & 4) != 0,
                            invert_x: (f & 8) != 0,
                            invert_y: (f & 16) != 0,
                            invert_z: (f & 32) != 0,
                            use_offset: (f & 64) != 0,
                        },
                    });
                }
            }
            CONSTRAINT_TYPE_ROTLIKE => {
                if let Some(dv) = blend
                    .block_view_as(dbid, "bRotateLikeConstraint", 0)
                    .or_else(|| blend.block_view(dbid))
                {
                    let f = dv.get_int_any("flag").unwrap_or(7);
                    out.push(ConstraintData {
                        name,
                        influence,
                        target_object: resolve_tar(&dv, "tar"),
                        subtarget: read_sub(&dv, "subtarget"),
                        kind: ConstraintKind::CopyRotation {
                            use_x: (f & 1) != 0,
                            use_y: (f & 2) != 0,
                            use_z: (f & 4) != 0,
                            invert_x: (f & 8) != 0,
                            invert_y: (f & 16) != 0,
                            invert_z: (f & 32) != 0,
                        },
                    });
                }
            }
            CONSTRAINT_TYPE_SIZELIKE => {
                if let Some(dv) = blend
                    .block_view_as(dbid, "bSizeLikeConstraint", 0)
                    .or_else(|| blend.block_view(dbid))
                {
                    let f = dv.get_int_any("flag").unwrap_or(7);
                    let power = finite(dv.get_f32("power").unwrap_or(1.0), 1.0);
                    out.push(ConstraintData {
                        name,
                        influence,
                        target_object: resolve_tar(&dv, "tar"),
                        subtarget: read_sub(&dv, "subtarget"),
                        kind: ConstraintKind::CopyScale {
                            use_x: (f & 1) != 0,
                            use_y: (f & 2) != 0,
                            use_z: (f & 4) != 0,
                            power,
                        },
                    });
                }
            }
            CONSTRAINT_TYPE_TRANSLIKE => {
                if let Some(dv) = blend
                    .block_view_as(dbid, "bTransLikeConstraint", 0)
                    .or_else(|| blend.block_view(dbid))
                {
                    out.push(ConstraintData {
                        name,
                        influence,
                        target_object: resolve_tar(&dv, "tar"),
                        subtarget: read_sub(&dv, "subtarget"),
                        kind: ConstraintKind::CopyTransforms,
                    });
                }
            }
            CONSTRAINT_TYPE_TRACKTO => {
                if let Some(dv) = blend
                    .block_view_as(dbid, "bTrackToConstraint", 0)
                    .or_else(|| blend.block_view(dbid))
                {
                    let track_axis = dv.get_int_any("reserved1").unwrap_or(5).clamp(0, 5) as u8;
                    let up_axis = dv.get_int_any("reserved2").unwrap_or(1).clamp(0, 2) as u8;
                    out.push(ConstraintData {
                        name,
                        influence,
                        target_object: resolve_tar(&dv, "tar"),
                        subtarget: read_sub(&dv, "subtarget"),
                        kind: ConstraintKind::TrackTo {
                            track_axis,
                            up_axis,
                        },
                    });
                }
            }
            CONSTRAINT_TYPE_DAMPTRACK => {
                if let Some(dv) = blend
                    .block_view_as(dbid, "bDampTrackConstraint", 0)
                    .or_else(|| blend.block_view(dbid))
                {
                    let track_axis = dv.get_int_any("trackflag").unwrap_or(1).clamp(0, 5) as u8;
                    out.push(ConstraintData {
                        name,
                        influence,
                        target_object: resolve_tar(&dv, "tar"),
                        subtarget: read_sub(&dv, "subtarget"),
                        kind: ConstraintKind::DampedTrack { track_axis },
                    });
                }
            }
            CONSTRAINT_TYPE_LOCLIMIT => {
                if let Some(dv) = blend
                    .block_view_as(dbid, "bLocLimitConstraint", 0)
                    .or_else(|| blend.block_view(dbid))
                {
                    let f = dv.get_int_any("flag").unwrap_or(0);
                    out.push(ConstraintData {
                        name,
                        influence,
                        target_object: None,
                        subtarget: None,
                        kind: ConstraintKind::LimitLocation {
                            min: [
                                finite(dv.get_f32("xmin").unwrap_or(0.0), 0.0),
                                finite(dv.get_f32("ymin").unwrap_or(0.0), 0.0),
                                finite(dv.get_f32("zmin").unwrap_or(0.0), 0.0),
                            ],
                            max: [
                                finite(dv.get_f32("xmax").unwrap_or(0.0), 0.0),
                                finite(dv.get_f32("ymax").unwrap_or(0.0), 0.0),
                                finite(dv.get_f32("zmax").unwrap_or(0.0), 0.0),
                            ],
                            use_min: [(f & 1) != 0, (f & 4) != 0, (f & 16) != 0],
                            use_max: [(f & 2) != 0, (f & 8) != 0, (f & 32) != 0],
                        },
                    });
                }
            }
            CONSTRAINT_TYPE_ROTLIMIT => {
                if let Some(dv) = blend
                    .block_view_as(dbid, "bRotLimitConstraint", 0)
                    .or_else(|| blend.block_view(dbid))
                {
                    let f = dv.get_int_any("flag").unwrap_or(0);
                    out.push(ConstraintData {
                        name,
                        influence,
                        target_object: None,
                        subtarget: None,
                        kind: ConstraintKind::LimitRotation {
                            min: [
                                finite(dv.get_f32("xmin").unwrap_or(0.0), 0.0),
                                finite(dv.get_f32("ymin").unwrap_or(0.0), 0.0),
                                finite(dv.get_f32("zmin").unwrap_or(0.0), 0.0),
                            ],
                            max: [
                                finite(dv.get_f32("xmax").unwrap_or(0.0), 0.0),
                                finite(dv.get_f32("ymax").unwrap_or(0.0), 0.0),
                                finite(dv.get_f32("zmax").unwrap_or(0.0), 0.0),
                            ],
                            use_limit: [(f & 1) != 0, (f & 2) != 0, (f & 4) != 0],
                        },
                    });
                }
            }
            CONSTRAINT_TYPE_SIZELIMIT => {
                if let Some(dv) = blend
                    .block_view_as(dbid, "bSizeLimitConstraint", 0)
                    .or_else(|| blend.block_view(dbid))
                {
                    let f = dv.get_int_any("flag").unwrap_or(0);
                    out.push(ConstraintData {
                        name,
                        influence,
                        target_object: None,
                        subtarget: None,
                        kind: ConstraintKind::LimitScale {
                            min: [
                                finite(dv.get_f32("xmin").unwrap_or(0.0), 0.0),
                                finite(dv.get_f32("ymin").unwrap_or(0.0), 0.0),
                                finite(dv.get_f32("zmin").unwrap_or(0.0), 0.0),
                            ],
                            max: [
                                finite(dv.get_f32("xmax").unwrap_or(1.0), 1.0),
                                finite(dv.get_f32("ymax").unwrap_or(1.0), 1.0),
                                finite(dv.get_f32("zmax").unwrap_or(1.0), 1.0),
                            ],
                            use_min: [(f & 1) != 0, (f & 4) != 0, (f & 16) != 0],
                            use_max: [(f & 2) != 0, (f & 8) != 0, (f & 32) != 0],
                        },
                    });
                }
            }
            CONSTRAINT_TYPE_KINEMATIC => {
                if let Some(dv) = blend
                    .block_view_as(dbid, "bKinematicConstraint", 0)
                    .or_else(|| blend.block_view(dbid))
                {
                    let chain_len = dv.get_int_any("rootbone").unwrap_or(0).clamp(0, 64) as u16;
                    let iterations = dv.get_int_any("iterations").unwrap_or(32).clamp(1, 200) as u16;
                    let pole_angle = finite(dv.get_f32("poleangle").unwrap_or(0.0), 0.0);
                    out.push(ConstraintData {
                        name,
                        influence,
                        target_object: resolve_tar(&dv, "tar"),
                        subtarget: read_sub(&dv, "subtarget"),
                        kind: ConstraintKind::Ik {
                            chain_len,
                            iterations,
                            pole_target_object: resolve_tar(&dv, "poletar"),
                            pole_subtarget: read_sub(&dv, "polesubtarget"),
                            pole_angle,
                        },
                    });
                }
            }
            CONSTRAINT_TYPE_CHILDOF => {
                if let Some(dv) = blend
                    .block_view_as(dbid, "bChildOfConstraint", 0)
                    .or_else(|| blend.block_view(dbid))
                {
                    let flag = dv.get_int_any("flag").unwrap_or(0x1FF) as i32;
                    let raw = dv.get_f32_array::<16>("invmat").unwrap_or(IDENTITY_MAT4);
                    let mut inv_mat = IDENTITY_MAT4;
                    for i in 0..16 {
                        inv_mat[i] = finite(raw[i], IDENTITY_MAT4[i]);
                    }
                    out.push(ConstraintData {
                        name,
                        influence,
                        target_object: resolve_tar(&dv, "tar"),
                        subtarget: read_sub(&dv, "subtarget"),
                        kind: ConstraintKind::ChildOf { inv_mat, flag },
                    });
                }
            }
            CONSTRAINT_TYPE_STRETCHTO => {
                if let Some(dv) = blend
                    .block_view_as(dbid, "bStretchToConstraint", 0)
                    .or_else(|| blend.block_view(dbid))
                {
                    let org_length = finite(dv.get_f32("orglength").unwrap_or(1.0), 1.0).max(1e-4);
                    let bulge = finite(dv.get_f32("bulge").unwrap_or(1.0), 1.0);
                    let vol_mode = dv.get_int_any("volmode").unwrap_or(0).clamp(0, 3) as u8;
                    out.push(ConstraintData {
                        name,
                        influence,
                        target_object: resolve_tar(&dv, "tar"),
                        subtarget: read_sub(&dv, "subtarget"),
                        kind: ConstraintKind::StretchTo {
                            org_length,
                            bulge,
                            vol_mode,
                        },
                    });
                }
            }
            CONSTRAINT_TYPE_MINMAX => {
                if let Some(dv) = blend
                    .block_view_as(dbid, "bMinMaxConstraint", 0)
                    .or_else(|| blend.block_view(dbid))
                {
                    let offset = finite(dv.get_f32("offset").unwrap_or(0.0), 0.0);
                    let minmax_flag = dv.get_int_any("minmaxflag").unwrap_or(2).clamp(0, 5) as u8;
                    out.push(ConstraintData {
                        name,
                        influence,
                        target_object: resolve_tar(&dv, "tar"),
                        subtarget: read_sub(&dv, "subtarget"),
                        kind: ConstraintKind::Floor {
                            offset,
                            minmax_flag,
                        },
                    });
                }
            }
            _ => {}
        }
    }
    out
}

/// Populates constraints on each `bPoseChannel` of an armature object once `ob_bid_to_index` is known.
pub fn attach_pose_constraints(
    blend: &BlendFile<'_>,
    ob_view: &StructView<'_>,
    pose: &mut [PoseChannelData],
    ob_bid_to_index: &HashMap<BlockId, usize>,
) {
    let Some(pose_view) = ob_view.deref_struct("pose") else {
        return;
    };
    let name_to_idx: HashMap<String, usize> = pose
        .iter()
        .enumerate()
        .map(|(i, p)| (p.name.clone(), i))
        .collect();
    for (_cbid, pview) in pose_view.iter_listbase("chanbase") {
        let name = pview.get_str("name").unwrap_or_default();
        if let Some(&idx) = name_to_idx.get(&name) {
            pose[idx].constraints = extract_constraints(blend, &pview, ob_bid_to_index);
        }
    }
}

/// Extracts all unmuted multi-track NLA strips from `Object.adt.nla_tracks`,
/// resolving each strip's `bAction` through the shared `ActionCache`.
pub fn extract_object_nla_strips(
    blend: &BlendFile<'_>,
    ob_view: &StructView<'_>,
    cache: &mut ActionCache,
) -> Vec<NlaStripData> {
    let Some(adt) = ob_view.deref_struct("adt") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen_strips = HashSet::new(); // tracks may alias one strip chain
    for (_tbid, track) in adt.iter_listbase("nla_tracks") {
        let tflag = track.get_int_any("flag").unwrap_or(0);
        // NLATRACK_MUTED = 1 << 2
        if (tflag & 4) != 0 {
            continue;
        }
        for (sbid, strip) in track.iter_listbase("strips") {
            if !seen_strips.insert(sbid) {
                continue;
            }
            let sflag = strip.get_int_any("flag").unwrap_or(0);
            // NLASTRIP_FLAG_MUTED = 1 << 12
            if (sflag & (1 << 12)) != 0 {
                continue;
            }
            let Some(action_index) = strip
                .deref_block("act")
                .and_then(|act_bid| cache.get_or_extract(blend, act_bid, 0))
            else {
                continue;
            };
            let start = finite(strip.get_f32("start").unwrap_or(1.0), 1.0);
            let end = finite(strip.get_f32("end").unwrap_or(start + 1.0), start + 1.0);
            let action_start = finite(strip.get_f32("actstart").unwrap_or(1.0), 1.0);
            let action_end = finite(strip.get_f32("actend").unwrap_or(action_start + 1.0), action_start + 1.0);
            let repeat = finite(strip.get_f32("repeat").unwrap_or(1.0), 1.0).max(0.01);
            let scale = finite(strip.get_f32("scale").unwrap_or(1.0), 1.0).max(0.001);
            let blend_in = finite(strip.get_f32("blendin").unwrap_or(0.0), 0.0).max(0.0);
            let blend_out = finite(strip.get_f32("blendout").unwrap_or(0.0), 0.0).max(0.0);
            // NLASTRIP_FLAG_USR_INFLUENCE = 1 << 6; when unset, Blender uses full 1.0 influence
            let influence = if (sflag & (1 << 6)) != 0 {
                finite(strip.get_f32("influence").unwrap_or(1.0), 1.0).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let blend_type = strip.get_int_any("blendmode").unwrap_or(0).clamp(0, 3) as u8;
            out.push(NlaStripData {
                action_index,
                start,
                end,
                action_start,
                action_end,
                repeat,
                scale,
                blend_type,
                blend_in,
                blend_out,
                influence,
            });
        }
    }
    out
}

/// Extracts arithmetic expression drivers from `Object.adt.drivers`.
pub fn extract_object_drivers(
    blend: &BlendFile<'_>,
    ob_view: &StructView<'_>,
    ob_bid_to_index: &HashMap<BlockId, usize>,
) -> Vec<DriverData> {
    let Some(adt) = ob_view.deref_struct("adt") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (_fbid, fc) in adt.iter_listbase("drivers") {
        let Some(path_bid) = fc.deref_block("rna_path") else {
            continue;
        };
        let path_bytes = blend.block_data(path_bid);
        let nul = path_bytes.iter().position(|&b| b == 0).unwrap_or(path_bytes.len());
        let rna_path = String::from_utf8_lossy(&path_bytes[..nul]).to_string();
        let Some((target, property)) = parse_rna_path(&rna_path) else {
            continue;
        };
        let array_index = fc.get_int_any("array_index").unwrap_or(0).max(0) as u32;
        let Some(drv) = fc.deref_struct("driver") else {
            continue;
        };
        let driver_type = drv.get_int_any("type").unwrap_or(2).clamp(0, 4) as u8;
        let expression = drv.get_str("expression").unwrap_or_default();

        let mut variables = Vec::new();
        for (_vbid, var) in drv.iter_listbase("variables") {
            let vname = var.get_str("name").unwrap_or_default();
            if vname.is_empty() {
                continue;
            }
            let var_type = var.get_int_any("type").unwrap_or(1).clamp(0, 3) as u8;
            let mut target_object = None;
            let mut trans_type = 0u8;
            let target_object2 = None;
            if let Some(t0) = var.sub_struct("targets") {
                target_object = t0
                    .deref_block("id")
                    .and_then(|bid| ob_bid_to_index.get(&bid).copied());
                trans_type = t0.get_int_any("transChan").unwrap_or(0).clamp(0, 8) as u8;
            }
            variables.push(DriverVarData {
                name: vname,
                var_type,
                target_object,
                trans_type,
                target_object2,
            });
        }

        out.push(DriverData {
            target,
            property,
            array_index,
            driver_type,
            expression,
            variables,
        });
    }
    out
}
