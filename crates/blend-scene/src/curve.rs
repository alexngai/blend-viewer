//! Extracts Blender `Curve` (`OB_CURVES_LEGACY`) and 3D Text (`OB_FONT`) datablocks.

use blend_dna::{BlendFile, BlockId};

use crate::ir::{BezierPoint, CurveData, FontData, SplineData};
use crate::mesh::extract_material_slots;

// `Curve.flag` constants (`DNA_curve_types.h`)
const CU_3D: i64 = 1 << 0;
const CU_FRONT: i64 = 1 << 1;
const CU_BACK: i64 = 1 << 2;
const CU_FILL_CAPS: i64 = 1 << 13;

// `Nurb.type` constants
const CU_POLY: i32 = 0;
const CU_BEZIER: i32 = 1;
const CU_NURBS: i32 = 4;

// `Nurb.flagu` constants
const CU_NURB_CYCLIC: i64 = 1 << 0;
const CU_NURB_ENDPOINT: i64 = 1 << 1;
const CU_NURB_BEZIER: i64 = 1 << 2;

fn sanitize(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

/// Extracts a [`CurveData`] from a `CU` (`Curve`) block.
pub fn extract_curve(
    blend: &BlendFile<'_>,
    curve_bid: BlockId,
    material_resolver: &mut dyn FnMut(BlockId) -> usize,
) -> Option<CurveData> {
    let view = blend.block_view(curve_bid)?;
    let name = view.id_name().unwrap_or_else(|| "Curve".to_string());
    let materials = extract_material_slots(blend, &view, material_resolver);

    let flag = view.get_int_any("flag").unwrap_or(0);
    let is_3d = (flag & CU_3D) != 0;
    let fill_front = (flag & CU_FRONT) != 0;
    let fill_back = (flag & CU_BACK) != 0;
    let fill_caps = (flag & CU_FILL_CAPS) != 0;

    // RNA `extrude` is stored in `ext1`, `bevel_depth` in `ext2` (`rna_curve.cc`).
    let extrude = sanitize(view.get_f32("ext1").unwrap_or(0.0), 0.0).max(0.0);
    let bevel_depth = sanitize(view.get_f32("ext2").unwrap_or(0.0), 0.0).max(0.0);
    let bevel_resolution = view
        .get_int_any("bevresol")
        .unwrap_or(4)
        .clamp(0, 16) as u16;
    let resolution_u = view
        .get_int_any("resolu")
        .unwrap_or(12)
        .clamp(1, 64) as u16;

    let mut splines = Vec::new();
    for (_, nview) in view.iter_listbase("nurb") {
        let ntype = nview.get_int_any("type").unwrap_or(CU_BEZIER as i64) as i32;
        let pntsu = nview.get_count("pntsu").unwrap_or(0);
        if pntsu == 0 {
            continue;
        }
        let mat_nr = nview.get_int_any("mat_nr").unwrap_or(0).max(0) as u16;
        let flagu = nview.get_int_any("flagu").unwrap_or(0);
        let cyclic = (flagu & CU_NURB_CYCLIC) != 0;
        let endpoint = (flagu & CU_NURB_ENDPOINT) != 0;
        let bezier_flag = (flagu & CU_NURB_BEZIER) != 0;
        let n_res = nview.get_int_any("resolu").unwrap_or(0);
        let res = if n_res > 0 {
            n_res.clamp(1, 64) as u16
        } else {
            resolution_u
        };

        if ntype == CU_BEZIER {
            let Some(bezt_bid) = nview.deref_block("bezt") else {
                continue;
            };
            let mut pts = Vec::new();
            for i in 0..pntsu {
                let Some(bt) = blend
                    .block_view_at(bezt_bid, i)
                    .or_else(|| blend.block_view_as(bezt_bid, "BezTriple", i))
                else {
                    break;
                };
                let v = bt.get_f32_array::<9>("vec").unwrap_or([0.0; 9]);
                let radius = sanitize(bt.get_f32("radius").unwrap_or(1.0), 1.0).max(0.0);
                let tilt = sanitize(bt.get_f32("alfa").unwrap_or(0.0), 0.0);
                pts.push(BezierPoint {
                    handle_left: [
                        sanitize(v[0], 0.0),
                        sanitize(v[1], 0.0),
                        sanitize(v[2], 0.0),
                    ],
                    co: [
                        sanitize(v[3], 0.0),
                        sanitize(v[4], 0.0),
                        sanitize(v[5], 0.0),
                    ],
                    handle_right: [
                        sanitize(v[6], 0.0),
                        sanitize(v[7], 0.0),
                        sanitize(v[8], 0.0),
                    ],
                    radius,
                    tilt,
                });
            }
            if !pts.is_empty() {
                splines.push(SplineData::Bezier {
                    points: pts,
                    cyclic,
                    resolution: res,
                    material_slot: mat_nr,
                });
            }
        } else if ntype == CU_POLY || ntype == CU_NURBS {
            let Some(bp_bid) = nview.deref_block("bp") else {
                continue;
            };
            let mut pts4 = Vec::new();
            let mut radii = Vec::new();
            for i in 0..pntsu {
                let Some(bp) = blend
                    .block_view_at(bp_bid, i)
                    .or_else(|| blend.block_view_as(bp_bid, "BPoint", i))
                else {
                    break;
                };
                let v = bp.get_f32_array::<4>("vec").unwrap_or([0.0, 0.0, 0.0, 1.0]);
                let radius = sanitize(bp.get_f32("radius").unwrap_or(1.0), 1.0).max(0.0);
                pts4.push([
                    sanitize(v[0], 0.0),
                    sanitize(v[1], 0.0),
                    sanitize(v[2], 0.0),
                    sanitize(v[3], 1.0).max(1e-4),
                ]);
                radii.push(radius);
            }
            if pts4.is_empty() {
                continue;
            }
            if ntype == CU_POLY {
                let pts3 = pts4.into_iter().map(|p| [p[0], p[1], p[2]]).collect();
                splines.push(SplineData::Poly {
                    points: pts3,
                    radii,
                    cyclic,
                    material_slot: mat_nr,
                });
            } else {
                let order = nview
                    .get_int_any("orderu")
                    .unwrap_or(4)
                    .clamp(2, 6) as u16;
                let knots = nview
                    .deref_block("knotsu")
                    .map(|kbid| blend.block_f32s(kbid))
                    .unwrap_or_default();
                splines.push(SplineData::Nurbs {
                    points: pts4,
                    radii,
                    order,
                    cyclic,
                    endpoint,
                    bezier: bezier_flag,
                    resolution: res,
                    knots,
                    material_slot: mat_nr,
                });
            }
        }
    }

    Some(CurveData {
        name,
        is_3d,
        bevel_depth,
        bevel_resolution,
        extrude,
        resolution_u,
        fill_front,
        fill_back,
        fill_caps,
        splines,
        materials,
    })
}

/// Extracts a 3D Text [`FontData`] from a `CU` (`Curve`) block owned by an `OB_FONT` object.
pub fn extract_font(
    blend: &BlendFile<'_>,
    curve_bid: BlockId,
    material_resolver: &mut dyn FnMut(BlockId) -> usize,
) -> Option<FontData> {
    let view = blend.block_view(curve_bid)?;
    let name = view.id_name().unwrap_or_else(|| "Text".to_string());
    let materials = extract_material_slots(blend, &view, material_resolver);

    let body = view.get_str("str").unwrap_or_else(|| "Text".to_string());
    let font_size = sanitize(view.get_f32("fsize").unwrap_or(1.0), 1.0).clamp(0.01, 1000.0);
    let extrude = sanitize(view.get_f32("ext1").unwrap_or(0.0), 0.0).max(0.0);
    let bevel_depth = sanitize(view.get_f32("ext2").unwrap_or(0.0), 0.0).max(0.0);
    let spacing = sanitize(view.get_f32("spacing").unwrap_or(1.0), 1.0).clamp(0.2, 5.0);
    let line_dist = sanitize(view.get_f32("linedist").unwrap_or(1.0), 1.0).clamp(0.2, 5.0);
    let align_x = view.get_int_any("spacemode").unwrap_or(0).clamp(0, 2) as u8;
    let offset_x = sanitize(view.get_f32("xof").unwrap_or(0.0), 0.0);
    let offset_y = sanitize(view.get_f32("yof").unwrap_or(0.0), 0.0);

    Some(FontData {
        name,
        body,
        font_size,
        extrude,
        bevel_depth,
        spacing,
        line_dist,
        align_x,
        offset_x,
        offset_y,
        materials,
    })
}
