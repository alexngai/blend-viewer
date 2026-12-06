//! Extractors for additional Blender geometry object datablocks:
//! `MetaBall` (`OB_MBALL`), NURBS `Surface` (`OB_SURF`), `PointCloud` (`OB_POINTCLOUD`),
//! new `Curves` / Hair (`OB_CURVES`), and legacy Grease Pencil (`OB_GPENCIL_LEGACY`).

use std::collections::HashSet;

use blend_dna::{BlendFile, BlockId, StructView};

use crate::ir::{
    GreasePencilData, GreasePencilStroke, HairCurvesData, LatticeData, MetaBallData, MetaElemData,
    NurbsSurfacePatch, PointCloudData, SurfaceData, VolumeData,
};
use crate::mesh::extract_material_slots;

const CD_PROP_FLOAT: i32 = 10;
const CD_PROP_FLOAT3: i32 = 48;

fn finite(v: f32, default: f32) -> f32 {
    if v.is_finite() { v } else { default }
}

/// Extracts an `OB_MBALL` (`MetaBall`) datablock.
pub fn extract_metaball(
    blend: &BlendFile<'_>,
    bid: BlockId,
    mat_resolver: &mut dyn FnMut(BlockId) -> usize,
) -> Option<MetaBallData> {
    let view = blend.block_view(bid)?;
    let name = view.id_name().unwrap_or_else(|| "MetaBall".to_string());
    let threshold = finite(view.get_f32("thresh").unwrap_or(0.6), 0.6).clamp(0.05, 5.0);
    let wiresize = finite(view.get_f32("wiresize").unwrap_or(0.4), 0.4).clamp(0.05, 2.0);
    let materials = extract_material_slots(blend, &view, mat_resolver);

    let mut elems = Vec::new();
    for (_, ev) in view.iter_listbase("elems") {
        let elem_type = ev.get_int_any("type").unwrap_or(0) as i16;
        let flag = ev.get_int_any("flag").unwrap_or(0);
        // MB_NEGATIVE = 2
        let negative = (flag & 2) != 0;
        let x = finite(ev.get_f32("x").unwrap_or(0.0), 0.0);
        let y = finite(ev.get_f32("y").unwrap_or(0.0), 0.0);
        let z = finite(ev.get_f32("z").unwrap_or(0.0), 0.0);
        let quat = ev.get_f32_array::<4>("quat").unwrap_or([1.0, 0.0, 0.0, 0.0]);
        let rad = finite(ev.get_f32("rad").unwrap_or(1.0), 1.0).max(0.01);
        let stiffness = finite(ev.get_f32("s").unwrap_or(2.0), 2.0).clamp(0.1, 10.0);
        let expx = finite(ev.get_f32("expx").unwrap_or(1.0), 1.0).max(0.01);
        let expy = finite(ev.get_f32("expy").unwrap_or(1.0), 1.0).max(0.01);
        let expz = finite(ev.get_f32("expz").unwrap_or(1.0), 1.0).max(0.01);
        elems.push(MetaElemData {
            elem_type,
            negative,
            co: [x, y, z],
            quat: [
                finite(quat[0], 1.0),
                finite(quat[1], 0.0),
                finite(quat[2], 0.0),
                finite(quat[3], 0.0),
            ],
            rad,
            stiffness,
            exp: [expx, expy, expz],
        });
    }

    Some(MetaBallData {
        name,
        threshold,
        wiresize,
        elems,
        materials,
    })
}

/// Extracts an `OB_SURF` (NURBS Surface `Curve`) datablock.
pub fn extract_surface(
    blend: &BlendFile<'_>,
    bid: BlockId,
    mat_resolver: &mut dyn FnMut(BlockId) -> usize,
) -> Option<SurfaceData> {
    let view = blend.block_view(bid)?;
    let name = view.id_name().unwrap_or_else(|| "Surface".to_string());
    let res_u = view.get_int_any("resolu").unwrap_or(8).clamp(2, 32) as u16;
    let res_v = view.get_int_any("resolv").unwrap_or(8).clamp(2, 32) as u16;
    let materials = extract_material_slots(blend, &view, mat_resolver);

    let mut patches = Vec::new();
    for (_, nu) in view.iter_listbase("nurb") {
        let pntsu = nu.get_count("pntsu").unwrap_or(0);
        let pntsv = nu.get_count("pntsv").unwrap_or(0);
        if pntsu < 2 || pntsv < 2 {
            continue;
        }
        let orderu = nu.get_int_any("orderu").unwrap_or(4).clamp(2, pntsu as i64) as usize;
        let orderv = nu.get_int_any("orderv").unwrap_or(4).clamp(2, pntsv as i64) as usize;
        let flagu = nu.get_int_any("flagu").unwrap_or(0);
        let flagv = nu.get_int_any("flagv").unwrap_or(0);
        let cyclic_u = (flagu & 1) != 0;
        let cyclic_v = (flagv & 1) != 0;
        let material_slot = nu.get_int_any("mat_nr").unwrap_or(0).max(0) as u16;

        let Some(bp_bid) = nu.deref_block("bp") else {
            continue;
        };
        let Some(total) = pntsu.checked_mul(pntsv) else {
            continue;
        };
        let mut points = Vec::new();
        for i in 0..total {
            let Some(bp) = blend
                .block_view_at(bp_bid, i)
                .or_else(|| blend.block_view_as(bp_bid, "BPoint", i))
            else {
                break;
            };
            let v = bp.get_f32_array::<4>("vec").unwrap_or([0.0, 0.0, 0.0, 1.0]);
            points.push([
                finite(v[0], 0.0),
                finite(v[1], 0.0),
                finite(v[2], 0.0),
                finite(v[3], 1.0).max(0.001),
            ]);
        }
        if points.len() == total {
            patches.push(NurbsSurfacePatch {
                pntsu,
                pntsv,
                orderu,
                orderv,
                cyclic_u,
                cyclic_v,
                points,
                material_slot,
            });
        }
    }

    Some(SurfaceData {
        name,
        res_u,
        res_v,
        patches,
        materials,
    })
}

/// Extracts an `OB_POINTCLOUD` (`PointCloud`) datablock.
pub fn extract_pointcloud(
    blend: &BlendFile<'_>,
    bid: BlockId,
    mat_resolver: &mut dyn FnMut(BlockId) -> usize,
) -> Option<PointCloudData> {
    let view = blend.block_view(bid)?;
    let name = view.id_name().unwrap_or_else(|| "PointCloud".to_string());
    let totpoint = view.get_int_any("totpoint").unwrap_or(0).clamp(0, 100_000) as usize;
    let materials = extract_material_slots(blend, &view, mat_resolver);

    let (positions, radii) = read_customdata_pos_radius(blend, &view, "pdata", totpoint);
    Some(PointCloudData {
        name,
        positions,
        radii,
        materials,
    })
}

/// Extracts an `OB_CURVES` (Blender 3.3+ new `Curves` / Hair) datablock.
pub fn extract_hair_curves(
    blend: &BlendFile<'_>,
    bid: BlockId,
    mat_resolver: &mut dyn FnMut(BlockId) -> usize,
) -> Option<HairCurvesData> {
    let view = blend.block_view(bid)?;
    let name = view.id_name().unwrap_or_else(|| "Curves".to_string());
    let materials = extract_material_slots(blend, &view, mat_resolver);
    let geom = view.sub_struct("geometry")?;

    let point_num = geom.get_int_any("point_size").unwrap_or(0).clamp(0, 200_000) as usize;
    let curve_num = geom.get_int_any("curve_size").unwrap_or(0).clamp(0, 50_000) as usize;
    let (positions, radii) = read_customdata_pos_radius(blend, &geom, "point_data", point_num);

    let curve_offsets = geom
        .deref_block("curve_offsets")
        .map(|cbid| {
            blend
                .block_i32s(cbid)
                .into_iter()
                .take(curve_num + 1)
                .map(|v| v.max(0) as u32)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    Some(HairCurvesData {
        name,
        positions,
        radii,
        curve_offsets,
        materials,
    })
}

/// Extracts an `OB_GPENCIL_LEGACY` (`bGPdata`) datablock's active frame strokes.
pub fn extract_gpencil(
    blend: &BlendFile<'_>,
    bid: BlockId,
    mat_resolver: &mut dyn FnMut(BlockId) -> usize,
) -> Option<GreasePencilData> {
    let view = blend.block_view(bid)?;
    let name = view.id_name().unwrap_or_else(|| "GPencil".to_string());
    let materials = extract_material_slots(blend, &view, mat_resolver);
    let mut strokes = Vec::new();
    let mut seen_frames = HashSet::new(); // layers may alias one frame

    for (_, lview) in view.iter_listbase("layers") {
        let lflag = lview.get_int_any("flag").unwrap_or(0);
        // GP_LAYER_HIDE = 1
        if (lflag & 1) != 0 {
            continue;
        }
        let frame = lview
            .deref_block("actframe")
            .and_then(|b| Some((b, blend.block_view(b)?)))
            .or_else(|| lview.iter_listbase("frames").next());
        let Some((_, fview)) = frame.filter(|(b, _)| seen_frames.insert(*b)) else {
            continue;
        };
        for (_, sview) in fview.iter_listbase("strokes") {
            let tot = sview.get_int_any("totpoints").unwrap_or(0).clamp(0, 16_384) as usize;
            if tot < 2 {
                continue;
            }
            let Some(pts_bid) = sview.deref_block("points") else {
                continue;
            };
            let thickness = sview.get_int_any("thickness").unwrap_or(10).max(1) as f32 * 0.002;
            let sflag = sview.get_int_any("flag").unwrap_or(0);
            let cyclic = (sflag & 2) != 0; // GP_STROKE_CYCLIC
            let material_slot = sview.get_int_any("mat_nr").unwrap_or(0).max(0) as u16;

            let mut points = Vec::with_capacity(tot);
            let mut radii = Vec::with_capacity(tot);
            for i in 0..tot {
                if let Some(pv) = blend
                    .block_view_at(pts_bid, i)
                    .or_else(|| blend.block_view_as(pts_bid, "bGPDspoint", i))
                {
                    let x = finite(pv.get_f32("x").unwrap_or(0.0), 0.0);
                    let y = finite(pv.get_f32("y").unwrap_or(0.0), 0.0);
                    let z = finite(pv.get_f32("z").unwrap_or(0.0), 0.0);
                    let pr = finite(pv.get_f32("pressure").unwrap_or(1.0), 1.0).clamp(0.05, 5.0);
                    points.push([x, y, z]);
                    radii.push(thickness * pr);
                }
            }
            if points.len() >= 2 {
                strokes.push(GreasePencilStroke {
                    points,
                    radii,
                    cyclic,
                    material_slot,
                });
            }
        }
    }

    Some(GreasePencilData {
        name,
        strokes,
        materials,
    })
}

/// Extracts a Blender 4.3+ Grease Pencil v3 (`OB_GREASE_PENCIL` / `GreasePencil`) datablock.
pub fn extract_gpencil_v3(
    blend: &BlendFile<'_>,
    bid: BlockId,
    mat_resolver: &mut dyn FnMut(BlockId) -> usize,
) -> Option<GreasePencilData> {
    let view = blend.block_view(bid)?;
    let name = view.id_name().unwrap_or_else(|| "GreasePencil".to_string());
    let materials = extract_material_slots(blend, &view, mat_resolver);
    let mut strokes = Vec::new();

    let drawing_num = view.get_int_any("drawing_array_num").unwrap_or(0).clamp(0, 64) as usize;
    if let Some(arr_bid) = view.deref_block("drawing_array") {
        let ptr_size = blend.header().pointer_size;
        let raw = blend.block_data(arr_bid);
        let h = blend.header();
        for di in 0..drawing_num {
            let off = di * ptr_size;
            if off + ptr_size > raw.len() {
                break;
            }
            let ptr = h.read_ptr(&raw[off..off + ptr_size]);
            let Some(draw_bid) = blend.resolve_ptr(Some(bid), ptr) else {
                continue;
            };
            let Some(dview) = blend
                .block_view_as(draw_bid, "GreasePencilDrawing", 0)
                .or_else(|| blend.block_view(draw_bid))
            else {
                continue;
            };
            let Some(geom) = dview.sub_struct("geometry") else {
                continue;
            };
            let point_num = geom.get_int_any("point_size").unwrap_or(0).clamp(0, 200_000) as usize;
            let curve_num = geom.get_int_any("curve_size").unwrap_or(0).clamp(0, 50_000) as usize;
            let (positions, radii) = read_customdata_pos_radius(blend, &geom, "point_data", point_num);
            if positions.len() < 2 {
                continue;
            }
            let offsets = geom
                .deref_block("curve_offsets")
                .map(|cbid| {
                    blend
                        .block_i32s(cbid)
                        .into_iter()
                        .take(curve_num + 1)
                        .map(|v| v.max(0) as usize)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            if offsets.len() >= 2 {
                for ci in 0..(offsets.len() - 1) {
                    let s = offsets[ci].min(positions.len());
                    let e = offsets[ci + 1].min(positions.len());
                    if e > s + 1 {
                        strokes.push(GreasePencilStroke {
                            points: positions[s..e].to_vec(),
                            radii: radii[s..e].to_vec(),
                            cyclic: false,
                            material_slot: 0,
                        });
                    }
                }
            }
        }
    }

    Some(GreasePencilData {
        name,
        strokes,
        materials,
    })
}

/// Extracts an `OB_LATTICE` (`Lattice`) datablock's control point grid.
pub fn extract_lattice(blend: &BlendFile<'_>, bid: BlockId) -> Option<LatticeData> {
    let view = blend.block_view(bid)?;
    let name = view.id_name().unwrap_or_else(|| "Lattice".to_string());
    let pntsu = view.get_int_any("pntsu").unwrap_or(2).clamp(1, 64) as usize;
    let pntsv = view.get_int_any("pntsv").unwrap_or(2).clamp(1, 64) as usize;
    let pntsw = view.get_int_any("pntsw").unwrap_or(2).clamp(1, 64) as usize;
    let total = pntsu * pntsv * pntsw;
    let mut points = Vec::with_capacity(total);

    if let Some(def_bid) = view.deref_block("def") {
        for i in 0..total {
            if let Some(bp) = blend
                .block_view_at(def_bid, i)
                .or_else(|| blend.block_view_as(def_bid, "BPoint", i))
            {
                let v = bp.get_f32_array::<3>("vec").unwrap_or([0.0, 0.0, 0.0]);
                points.push([finite(v[0], 0.0), finite(v[1], 0.0), finite(v[2], 0.0)]);
            }
        }
    }

    // Fallback to uniform rest grid in [-0.5, 0.5]^3 if def block missing
    if points.len() < total {
        points.clear();
        for w in 0..pntsw {
            let fz = if pntsw > 1 { w as f32 / (pntsw - 1) as f32 - 0.5 } else { 0.0 };
            for v in 0..pntsv {
                let fy = if pntsv > 1 { v as f32 / (pntsv - 1) as f32 - 0.5 } else { 0.0 };
                for u in 0..pntsu {
                    let fx = if pntsu > 1 { u as f32 / (pntsu - 1) as f32 - 0.5 } else { 0.0 };
                    points.push([fx, fy, fz]);
                }
            }
        }
    }

    Some(LatticeData {
        name,
        pntsu,
        pntsv,
        pntsw,
        points,
    })
}

/// Extracts an `OB_VOLUME` (`Volume`) datablock.
pub fn extract_volume(
    blend: &BlendFile<'_>,
    bid: BlockId,
    mat_resolver: &mut dyn FnMut(BlockId) -> usize,
) -> Option<VolumeData> {
    let view = blend.block_view(bid)?;
    let name = view.id_name().unwrap_or_else(|| "Volume".to_string());
    let filepath = view.get_str("filepath").unwrap_or_default();
    let materials = extract_material_slots(blend, &view, mat_resolver);
    Some(VolumeData {
        name,
        filepath,
        materials,
    })
}

fn read_customdata_pos_radius(
    blend: &BlendFile<'_>,
    owner: &StructView<'_>,
    cd_field: &str,
    count: usize,
) -> (Vec<[f32; 3]>, Vec<f32>) {
    let Some(cd) = owner.sub_struct(cd_field) else {
        return (Vec::new(), Vec::new());
    };
    let tot = cd.get_count("totlayer").unwrap_or(0);
    let Some(layers_bid) = cd.deref_block("layers") else {
        return (Vec::new(), Vec::new());
    };
    let mut positions = Vec::new();
    let mut radii = Vec::new();
    let h = blend.header();

    for i in 0..tot {
        let Some(layer) = blend
            .block_view_at(layers_bid, i)
            .or_else(|| blend.block_view_as(layers_bid, "CustomDataLayer", i))
        else {
            break;
        };
        let ltype = layer.get_int_any("type").unwrap_or(-1) as i32;
        let lname = layer.get_str("name").unwrap_or_default();
        let Some(data_bid) = layer.deref_block("data") else {
            continue;
        };
        if lname == "position" && ltype == CD_PROP_FLOAT3 {
            let raw = blend.block_data(data_bid);
            for chunk in raw.chunks_exact(12).take(count) {
                positions.push([
                    finite(h.read_f32(&chunk[0..4]), 0.0),
                    finite(h.read_f32(&chunk[4..8]), 0.0),
                    finite(h.read_f32(&chunk[8..12]), 0.0),
                ]);
            }
        } else if lname == "radius" && ltype == CD_PROP_FLOAT {
            let raw = blend.block_data(data_bid);
            for chunk in raw.chunks_exact(4).take(count) {
                radii.push(finite(h.read_f32(chunk), 0.02).clamp(0.001, 5.0));
            }
        }
    }
    if radii.len() < positions.len() {
        radii.resize(positions.len(), 0.025);
    }
    (positions, radii)
}
