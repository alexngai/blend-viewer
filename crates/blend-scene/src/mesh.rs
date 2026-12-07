//! Multi-era Blender mesh extractor:
//! - Era 3: Blender 5.0+ `Mesh.attribute_storage` (`AttributeStorage`)
//! - Era 2: Blender 3.6–4.x `CustomData` generic attribute layers (`vdata`/`pdata`/`ldata`)
//! - Era 1: Blender 2.8–3.5 legacy typed arrays (`mvert`, `mpoly`, `mloop`, `CD_MLOOPUV`)

use blend_dna::{BlendFile, BlockId, StructView};

use crate::ir::{MeshData, ShapeKeyTarget};

// Blender CustomData / Attribute data type constants (`DNA_customdata_types.h`)
const CD_MDEFORMVERT: i32 = 2;
const CD_PROP_INT32: i32 = 11;
const CD_MLOOPUV: i32 = 16;
const CD_PROP_BYTE_COLOR: i32 = 17;
const CD_PROP_COLOR: i32 = 47;
const CD_PROP_FLOAT3: i32 = 48;
const CD_PROP_FLOAT2: i32 = 49;
const CD_PROP_BOOL: i32 = 50;

// Blender 5.0+ AttributeStorage enums (`DNA_attribute_types.h` / `BKE_attribute_storage.hh`)
const ATTR_DOMAIN_POINT: i32 = 0;
const ATTR_DOMAIN_EDGE: i32 = 1;
const ATTR_DOMAIN_FACE: i32 = 2;
const ATTR_DOMAIN_CORNER: i32 = 3;

const ATTR_STORAGE_ARRAY: i32 = 0;
const ATTR_STORAGE_SINGLE: i32 = 1;

// `Attribute.data_type` is `bke::AttrType`, not a CustomData type.
const ATTR_TYPE_COLOR_BYTE: i32 = 9;
const ATTR_TYPE_COLOR_FLOAT: i32 = 10;

// Legacy MPoly.flag ME_SMOOTH bit
const ME_SMOOTH: i32 = 1;

/// Extracts a [`MeshData`] from a `Mesh` block across all 3 Blender mesh storage eras.
pub fn extract_mesh(
    blend: &BlendFile<'_>,
    mesh_bid: BlockId,
    material_resolver: &mut dyn FnMut(BlockId) -> usize,
) -> Option<MeshData> {
    let view = blend.block_view(mesh_bid)?;
    let name = view.id_name().unwrap_or_else(|| "Mesh".to_string());

    // Extract mesh-level material slots (`Material **mat`, `short totcol`)
    let materials = extract_material_slots(blend, &view, material_resolver);

    // Era 3 (Blender 5.0+ AttributeStorage), then Era 2 (3.6-4.x CustomData),
    // then Era 1 (2.8-3.5 legacy mvert/mpoly/mloop)
    let found = try_extract_era3_attribute_storage(blend, &view, &name)
        .or_else(|| try_extract_era2_customdata(blend, &view, &name))
        .or_else(|| try_extract_era1_legacy(blend, &view, &name));
    if let Some(mut mesh) = found {
        mesh.materials = materials;
        attach_deform_data(blend, &view, &mut mesh);
        // File topology is untrusted: every modifier indexes it directly.
        mesh.sanitize();
        return Some(mesh);
    }

    // Empty mesh (0 verts / 0 faces) is still valid
    Some(MeshData {
        name,
        positions: Vec::new(),
        face_offsets: vec![0],
        corner_verts: Vec::new(),
        corner_uvs: None,
        corner_colors: None,
        face_sharp: Vec::new(),
        face_material_indices: Vec::new(),
        materials,
        mesh_era: 2,
        vertex_group_names: Vec::new(),
        deform_weights: Vec::new(),
        edges: Vec::new(),
        shape_keys: Vec::new(),
    })
}

fn attach_deform_data(blend: &BlendFile<'_>, view: &StructView<'_>, mesh: &mut MeshData) {
    // Also extract primary Color Attribute (corner or vertex domain, byte or float RGBA)
    if mesh.corner_colors.is_none() && !mesh.corner_verts.is_empty() {
        let llayers = read_customdata_layers(blend, view, "loop_data", "ldata");
        let vlayers = read_customdata_layers(blend, view, "vert_data", "vdata");
        mesh.corner_colors =
            extract_colors_from_layers(blend, &llayers, &vlayers, &mesh.corner_verts);
    }

    // Also extract loose/profile edges for faceless meshes (e.g., Screw modifier profiles)
    if mesh.face_count() == 0 && !mesh.positions.is_empty() && mesh.edges.is_empty() {
        let elayers = read_customdata_layers(blend, view, "edge_data", "edata");
        let edge_count = view
            .get_int_any("edges_num")
            .or_else(|| view.get_int_any("totedge"))
            .unwrap_or(0)
            .clamp(0, 200_000) as usize;
        if let Some(el) = elayers.iter().find(|l| l.name == ".edge_verts") {
            let ints = blend.block_i32s(el.data_bid);
            for pair in ints.chunks_exact(2).take(edge_count) {
                if pair[0] >= 0 && pair[1] >= 0 {
                    mesh.edges.push([pair[0] as u32, pair[1] as u32]);
                }
            }
        } else if let Some(medge_bid) = view.deref_block("medge") {
            for i in 0..edge_count {
                if let Some(me) = blend
                    .block_view_at(medge_bid, i)
                    .or_else(|| blend.block_view_as(medge_bid, "MEdge", i))
                {
                    let v1 = me.get_int_any("v1").unwrap_or(-1);
                    let v2 = me.get_int_any("v2").unwrap_or(-1);
                    if v1 >= 0 && v2 >= 0 {
                        mesh.edges.push([v1 as u32, v2 as u32]);
                    }
                }
            }
        }
    }

    let mut vg_names = Vec::new();
    for (_, dg) in view.iter_listbase("vertex_group_names") {
        vg_names.push(dg.get_str("name").unwrap_or_default());
    }
    mesh.vertex_group_names = vg_names;

    // Extract Shape Keys (`Mesh.key` -> `Key.block` ListBase of `KeyBlock`)
    extract_shape_keys(blend, view, mesh);

    let vert_count = mesh.positions.len();
    if vert_count == 0 {
        return;
    }

    // Locate MDeformVert array: check vdata CustomData layer (CD_MDEFORMVERT = 2), then Mesh.dvert
    let vlayers = read_customdata_layers(blend, view, "vert_data", "vdata");
    let dvert_bid = vlayers
        .iter()
        .find(|l| l.layer_type == CD_MDEFORMVERT)
        .map(|l| l.data_bid)
        .or_else(|| view.deref_block("dvert"));

    let Some(dvert_bid) = dvert_bid else {
        return;
    };

    let mut weights_per_vert: Vec<Vec<(u32, f32)>> = Vec::with_capacity(vert_count);
    let mut any_weight = false;

    for i in 0..vert_count {
        let Some(dv) = blend
            .block_view_at(dvert_bid, i)
            .or_else(|| blend.block_view_as(dvert_bid, "MDeformVert", i))
        else {
            weights_per_vert.push(Vec::new());
            continue;
        };
        let tot = dv.get_int_any("totweight").unwrap_or(0).clamp(0, 64) as usize;
        if tot == 0 {
            weights_per_vert.push(Vec::new());
            continue;
        }
        let Some(dw_bid) = dv.deref_block("dw") else {
            weights_per_vert.push(Vec::new());
            continue;
        };
        let mut vw = Vec::with_capacity(tot);
        for j in 0..tot {
            if let Some(dw) = blend
                .block_view_at(dw_bid, j)
                .or_else(|| blend.block_view_as(dw_bid, "MDeformWeight", j))
            {
                let def_nr = dw.get_int_any("def_nr").unwrap_or(-1);
                let w = sanitize(dw.get_f32("weight").unwrap_or(0.0));
                if def_nr >= 0 && w > 0.0 {
                    vw.push((def_nr as u32, w));
                    any_weight = true;
                }
            }
        }
        weights_per_vert.push(vw);
    }

    if any_weight {
        mesh.deform_weights = weights_per_vert;
    }
}

fn extract_shape_keys(blend: &BlendFile<'_>, mesh_view: &StructView<'_>, mesh: &mut MeshData) {
    let vert_count = mesh.positions.len();
    if vert_count == 0 {
        return;
    }
    let Some(key_view) = mesh_view.deref_struct("key") else {
        return;
    };
    let refkey_bid = key_view.deref_block("refkey");
    let mut basis_coords: Option<Vec<[f32; 3]>> = None;
    let mut blocks: Vec<(String, f32, f32, f32, Vec<[f32; 3]>, bool)> = Vec::new();

    for (idx, (kb_bid, kb)) in key_view.iter_listbase("block").enumerate() {
        let name = kb.get_str("name").unwrap_or_else(|| format!("Key_{idx}"));
        let flag = kb.get_int_any("flag").unwrap_or(0);
        // `KEYBLOCK_MUTE = 1`
        let muted = (flag & 1) != 0;
        let totelem = kb.get_int_any("totelem").unwrap_or(0).max(0) as usize;
        if totelem < vert_count {
            continue;
        }
        let Some(data_bid) = kb.deref_block("data") else {
            continue;
        };
        let floats = blend.block_f32s(data_bid);
        if floats.len() < vert_count * 3 {
            continue;
        }
        let mut coords = Vec::with_capacity(vert_count);
        for i in 0..vert_count {
            coords.push([
                sanitize(floats[i * 3]),
                sanitize(floats[i * 3 + 1]),
                sanitize(floats[i * 3 + 2]),
            ]);
        }
        let is_basis = refkey_bid == Some(kb_bid) || (refkey_bid.is_none() && idx == 0);
        if is_basis {
            basis_coords = Some(coords);
        } else if !muted {
            let value = sanitize(kb.get_f32("curval").unwrap_or(0.0));
            let slider_min = sanitize(kb.get_f32("slidermin").unwrap_or(0.0));
            let slider_max = sanitize(kb.get_f32("slidermax").unwrap_or(1.0));
            blocks.push((name, value, slider_min, slider_max, coords, false));
        }
    }

    let basis = basis_coords.as_deref().unwrap_or(&mesh.positions);
    for (name, value, slider_min, slider_max, coords, _) in blocks.into_iter().take(16) {
        let mut deltas = Vec::with_capacity(vert_count);
        let mut any_nonzero = false;
        for i in 0..vert_count {
            let dx = coords[i][0] - basis[i][0];
            let dy = coords[i][1] - basis[i][1];
            let dz = coords[i][2] - basis[i][2];
            if dx.abs() > 1e-6 || dy.abs() > 1e-6 || dz.abs() > 1e-6 {
                any_nonzero = true;
            }
            deltas.push([dx, dy, dz]);
        }
        if any_nonzero {
            mesh.shape_keys.push(ShapeKeyTarget {
                name,
                value,
                slider_min,
                slider_max,
                deltas,
            });
        }
    }
}

fn read_rgba_color_block(
    blend: &BlendFile<'_>,
    bid: BlockId,
    layer_type: i32,
    count: usize,
) -> Vec<[f32; 4]> {
    let data = blend.block_data(bid);
    if layer_type == CD_PROP_BYTE_COLOR {
        let mut out = Vec::new();
        for chunk in data.chunks_exact(4).take(count) {
            // MLoopCol stores sRGB u8 RGBA -> convert RGB to linear for PBR
            let s2l = |c: u8| ((c as f32) / 255.0).powf(2.2);
            out.push([
                s2l(chunk[0]),
                s2l(chunk[1]),
                s2l(chunk[2]),
                (chunk[3] as f32) / 255.0,
            ]);
        }
        out
    } else {
        let h = blend.header();
        let mut out = Vec::new();
        for chunk in data.chunks_exact(16).take(count) {
            out.push([
                sanitize(h.read_f32(&chunk[0..4])).clamp(0.0, 10.0),
                sanitize(h.read_f32(&chunk[4..8])).clamp(0.0, 10.0),
                sanitize(h.read_f32(&chunk[8..12])).clamp(0.0, 10.0),
                sanitize(h.read_f32(&chunk[12..16])).clamp(0.0, 1.0),
            ]);
        }
        out
    }
}

fn extract_colors_from_layers(
    blend: &BlendFile<'_>,
    llayers: &[CdLayerInfo],
    vlayers: &[CdLayerInfo],
    corner_verts: &[u32],
) -> Option<Vec<[f32; 4]>> {
    // 1. Prefer corner-domain color attribute (MLoopCol / CD_PROP_BYTE_COLOR or CD_PROP_COLOR)
    let corner_layers: Vec<&CdLayerInfo> = llayers
        .iter()
        .filter(|l| l.layer_type == CD_PROP_BYTE_COLOR || l.layer_type == CD_PROP_COLOR)
        .collect();
    if let Some(chosen) = corner_layers
        .iter()
        .find(|l| l.active != 0)
        .or_else(|| corner_layers.first())
    {
        let mut cols = read_rgba_color_block(blend, chosen.data_bid, chosen.layer_type, corner_verts.len());
        if !cols.is_empty() {
            cols.resize(corner_verts.len(), [1.0, 1.0, 1.0, 1.0]);
            return Some(cols);
        }
    }

    // 2. Fallback to vertex-domain color attribute, broadcast to corners
    let vert_layers: Vec<&CdLayerInfo> = vlayers
        .iter()
        .filter(|l| l.layer_type == CD_PROP_BYTE_COLOR || l.layer_type == CD_PROP_COLOR)
        .collect();
    if let Some(chosen) = vert_layers
        .iter()
        .find(|l| l.active != 0)
        .or_else(|| vert_layers.first())
    {
        let vcount = (corner_verts.iter().copied().max().unwrap_or(0) as usize).saturating_add(1);
        let vcols = read_rgba_color_block(blend, chosen.data_bid, chosen.layer_type, vcount);
        if !vcols.is_empty() {
            let mut out = Vec::with_capacity(corner_verts.len());
            for &vi in corner_verts {
                out.push(vcols.get(vi as usize).copied().unwrap_or([1.0, 1.0, 1.0, 1.0]));
            }
            return Some(out);
        }
    }
    None
}

pub fn extract_material_slots(
    blend: &BlendFile<'_>,
    owner_view: &StructView<'_>,
    material_resolver: &mut dyn FnMut(BlockId) -> usize,
) -> Vec<Option<usize>> {
    // Blender caps material slots at MAXMAT (32767); a hostile count must not size `vec!`.
    let totcol = owner_view
        .get_int_any("totcol")
        .unwrap_or(0)
        .clamp(0, 32767) as usize;
    if totcol == 0 {
        return Vec::new();
    }
    let Some(mat_array_bid) = owner_view.deref_block("mat") else {
        return vec![None; totcol];
    };
    let ptrs = blend.block_ptrs(mat_array_bid);
    let mut slots = Vec::with_capacity(totcol);
    for i in 0..totcol {
        let ptr = ptrs.get(i).copied().unwrap_or(0);
        if ptr == 0 {
            slots.push(None);
        } else if let Some(mat_bid) = blend.resolve_ptr(owner_view.owner_id(), ptr) {
            slots.push(Some(material_resolver(mat_bid)));
        } else {
            slots.push(None);
        }
    }
    slots
}

fn read_face_offsets(blend: &BlendFile<'_>, view: &StructView<'_>, face_count: usize) -> Option<Vec<u32>> {
    let bid = view
        .deref_block("face_offset_indices")
        .or_else(|| view.deref_block("poly_offset_indices"))?;
    let raw = blend.block_i32s(bid);
    if raw.len() < face_count + 1 {
        return None;
    }
    let mut out = Vec::with_capacity(face_count + 1);
    for &v in &raw[..=face_count] {
        out.push(v.max(0) as u32);
    }
    Some(out)
}

fn read_vec3_block(blend: &BlendFile<'_>, bid: BlockId, count: usize) -> Vec<[f32; 3]> {
    let floats = blend.block_f32s(bid);
    let n = count.min(floats.len() / 3);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push([
            sanitize(floats[i * 3]),
            sanitize(floats[i * 3 + 1]),
            sanitize(floats[i * 3 + 2]),
        ]);
    }
    out
}

fn read_vec2_block(blend: &BlendFile<'_>, bid: BlockId, count: usize) -> Vec<[f32; 2]> {
    let floats = blend.block_f32s(bid);
    let n = count.min(floats.len() / 2);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push([sanitize(floats[i * 2]), sanitize(floats[i * 2 + 1])]);
    }
    out
}

fn read_u32_block(blend: &BlendFile<'_>, bid: BlockId, count: usize) -> Vec<u32> {
    let ints = blend.block_i32s(bid);
    ints.into_iter()
        .take(count)
        .map(|v| v.max(0) as u32)
        .collect()
}

fn read_bool_block(blend: &BlendFile<'_>, bid: BlockId, count: usize) -> Vec<bool> {
    blend
        .block_data(bid)
        .iter()
        .take(count)
        .map(|&b| b != 0)
        .collect()
}

fn sanitize(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

/// Era 3: Blender 5.0+ `Mesh.attribute_storage` (`AttributeStorage`).
fn try_extract_era3_attribute_storage(
    blend: &BlendFile<'_>,
    view: &StructView<'_>,
    name: &str,
) -> Option<MeshData> {
    let storage = view.sub_struct("attribute_storage")?;
    let attr_num = storage.get_count("dna_attributes_num")?;
    if attr_num == 0 {
        return None;
    }
    let attrs_bid = storage.deref_block("dna_attributes")?;

    let vert_count = view
        .get_count("verts_num")
        .or_else(|| view.get_count("totvert"))
        .unwrap_or(0);
    let face_count = view
        .get_count("faces_num")
        .or_else(|| view.get_count("totpoly"))
        .unwrap_or(0);
    let corner_count = view
        .get_count("corners_num")
        .or_else(|| view.get_count("totloop"))
        .unwrap_or(0);

    let face_offsets = read_face_offsets(blend, view, face_count).unwrap_or_else(|| vec![0]);
    let actual_faces = face_offsets.len().saturating_sub(1);

    let mut positions: Option<Vec<[f32; 3]>> = None;
    let mut corner_verts: Option<Vec<u32>> = None;
    let mut corner_uvs: Option<Vec<[f32; 2]>> = None;
    let mut face_sharp: Option<Vec<bool>> = None;
    let mut face_mat_idx: Option<Vec<u16>> = None;
    // Color attributes as (name, CustomData type, domain, payload, is_single).
    let mut colors: Vec<(String, i32, i32, BlockId, bool)> = Vec::new();
    let mut edges: Vec<[u32; 2]> = Vec::new();
    let edge_count = view
        .get_count("edges_num")
        .or_else(|| view.get_count("totedge"))
        .unwrap_or(0)
        .min(200_000);

    for i in 0..attr_num {
        let Some(attr) = blend
            .block_view_at(attrs_bid, i)
            .or_else(|| blend.block_view_as(attrs_bid, "Attribute", i))
        else {
            break;
        };
        let attr_name = attr.get_str("name").unwrap_or_default();
        let data_type = attr.get_int_any("data_type").unwrap_or(-1) as i32;
        let domain = attr.get_int_any("domain").unwrap_or(-1) as i32;
        let storage_type = attr.get_int_any("storage_type").unwrap_or(ATTR_STORAGE_ARRAY as i64) as i32;
        let Some(data_bid) = attr.deref_block("data") else {
            continue;
        };

        // Resolve AttributeArray or AttributeSingle wrapper if present
        let (payload_bid, is_single) = if storage_type == ATTR_STORAGE_SINGLE {
            let inner = blend
                .block_view(data_bid)
                .or_else(|| blend.block_view_as(data_bid, "AttributeSingle", 0))
                .and_then(|v| v.deref_block("data"))
                .unwrap_or(data_bid);
            (inner, true)
        } else {
            let wrapper = blend
                .block_view(data_bid)
                .or_else(|| blend.block_view_as(data_bid, "AttributeArray", 0));
            if let Some(w) = wrapper {
                if let Some(inner) = w.deref_block("data") {
                    let single = w.get_int_any("is_single").unwrap_or(0) != 0;
                    (inner, single)
                } else {
                    (data_bid, false)
                }
            } else {
                (data_bid, false)
            }
        };

        if attr_name == "position" && (domain == ATTR_DOMAIN_POINT || domain < 0) {
            positions = Some(read_vec3_block(blend, payload_bid, vert_count));
        } else if attr_name == ".corner_vert" && (domain == ATTR_DOMAIN_CORNER || domain < 0) {
            corner_verts = Some(read_u32_block(blend, payload_bid, corner_count));
        } else if attr_name == ".edge_verts" && actual_faces == 0 && (domain == ATTR_DOMAIN_EDGE || domain < 0) {
            // Loose/profile edges of faceless meshes (Skin, Screw); same rule as the CustomData path.
            let ints = blend.block_i32s(payload_bid);
            edges = ints
                .chunks_exact(2)
                .take(edge_count)
                .filter(|p| p[0] >= 0 && p[1] >= 0)
                .map(|p| [p[0] as u32, p[1] as u32])
                .collect();
        } else if attr_name == "sharp_face" && (domain == ATTR_DOMAIN_FACE || domain < 0) {
            if is_single {
                let val = blend.block_data(payload_bid).first().copied().unwrap_or(0) != 0;
                face_sharp = Some(vec![val; actual_faces]);
            } else {
                face_sharp = Some(read_bool_block(blend, payload_bid, actual_faces));
            }
        } else if attr_name == "material_index" && (domain == ATTR_DOMAIN_FACE || domain < 0) {
            if is_single {
                let val = blend.block_i32s(payload_bid).first().copied().unwrap_or(0).max(0) as u16;
                face_mat_idx = Some(vec![val; actual_faces]);
            } else {
                let vals = blend.block_i32s(payload_bid);
                face_mat_idx = Some(
                    vals.into_iter()
                        .take(actual_faces)
                        .map(|v| v.max(0) as u16)
                        .collect(),
                );
            }
        } else if data_type == ATTR_TYPE_COLOR_BYTE || data_type == ATTR_TYPE_COLOR_FLOAT {
            let cd_type =
                if data_type == ATTR_TYPE_COLOR_BYTE { CD_PROP_BYTE_COLOR } else { CD_PROP_COLOR };
            colors.push((attr_name, cd_type, domain, payload_bid, is_single));
        } else if corner_uvs.is_none()
            && domain == ATTR_DOMAIN_CORNER
            && (data_type == CD_PROP_FLOAT2 || attr_name.contains("UV"))
        {
            let uvs = read_vec2_block(blend, payload_bid, corner_count);
            if uvs.len() == corner_count && corner_count > 0 {
                corner_uvs = Some(uvs);
            }
        }
    }

    let positions = positions?;
    let corner_verts = corner_verts.unwrap_or_default();
    let mut sharp = face_sharp.unwrap_or_else(|| vec![false; actual_faces]);
    sharp.resize(actual_faces, false);
    let mut mats = face_mat_idx.unwrap_or_else(|| vec![0; actual_faces]);
    mats.resize(actual_faces, 0);

    // The active color attribute (as in the viewport), else the first one.
    let active = view.get_str("active_color_attribute");
    let chosen = colors
        .iter()
        .find(|c| Some(&c.0) == active.as_ref())
        .or_else(|| colors.first());
    let corner_colors = chosen.and_then(|&(_, cd_type, domain, bid, single)| {
        let n = match domain {
            ATTR_DOMAIN_CORNER => corner_verts.len(),
            ATTR_DOMAIN_POINT => vert_count,
            _ => return None,
        };
        let cols = read_rgba_color_block(blend, bid, cd_type, if single { 1 } else { n });
        let at = |i: usize| {
            let c = if single { cols.first() } else { cols.get(i) };
            c.copied().unwrap_or([1.0; 4])
        };
        Some(if domain == ATTR_DOMAIN_CORNER {
            (0..corner_verts.len()).map(at).collect()
        } else {
            corner_verts.iter().map(|&v| at(v as usize)).collect()
        })
    });

    Some(MeshData {
        name: name.to_string(),
        positions,
        face_offsets,
        corner_verts,
        corner_uvs,
        corner_colors,
        face_sharp: sharp,
        face_material_indices: mats,
        materials: Vec::new(),
        mesh_era: 3,
        vertex_group_names: Vec::new(),
        deform_weights: Vec::new(),
        edges,
        shape_keys: Vec::new(),
    })
}

struct CdLayerInfo {
    layer_type: i32,
    name: String,
    active: i32,
    data_bid: BlockId,
}

fn read_customdata_layers(
    blend: &BlendFile<'_>,
    mesh_view: &StructView<'_>,
    primary_field: &str,
    fallback_field: &str,
) -> Vec<CdLayerInfo> {
    let Some(cd) = mesh_view
        .sub_struct(primary_field)
        .or_else(|| mesh_view.sub_struct(fallback_field))
    else {
        return Vec::new();
    };
    let totlayer = cd.get_count("totlayer").unwrap_or(0);
    if totlayer == 0 {
        return Vec::new();
    }
    let Some(layers_bid) = cd.deref_block("layers") else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(totlayer);
    for i in 0..totlayer {
        let Some(layer) = blend
            .block_view_at(layers_bid, i)
            .or_else(|| blend.block_view_as(layers_bid, "CustomDataLayer", i))
        else {
            break;
        };
        let layer_type = layer.get_int_any("type").unwrap_or(-1) as i32;
        let name = layer.get_str("name").unwrap_or_default();
        let active = layer.get_int_any("active").unwrap_or(0) as i32;
        if let Some(data_bid) = layer.deref_block("data") {
            out.push(CdLayerInfo {
                layer_type,
                name,
                active,
                data_bid,
            });
        }
    }
    out
}

/// Era 2: Blender 3.6–4.x `CustomData` generic attribute layers.
fn try_extract_era2_customdata(
    blend: &BlendFile<'_>,
    view: &StructView<'_>,
    name: &str,
) -> Option<MeshData> {
    let vert_count = view
        .get_count("verts_num")
        .or_else(|| view.get_count("totvert"))
        .unwrap_or(0);
    let face_count = view
        .get_count("faces_num")
        .or_else(|| view.get_count("totpoly"))
        .unwrap_or(0);
    let corner_count = view
        .get_count("corners_num")
        .or_else(|| view.get_count("totloop"))
        .unwrap_or(0);

    let vlayers = read_customdata_layers(blend, view, "vert_data", "vdata");
    let players = read_customdata_layers(blend, view, "face_data", "pdata");
    let llayers = read_customdata_layers(blend, view, "loop_data", "ldata");

    // Position layer ("position", CD_PROP_FLOAT3 = 11)
    let pos_layer = vlayers
        .iter()
        .find(|l| l.name == "position" && l.layer_type == CD_PROP_FLOAT3);
    let positions = match pos_layer {
        Some(l) => read_vec3_block(blend, l.data_bid, vert_count),
        None => return None,
    };

    // Corner verts (".corner_vert", CD_PROP_INT32 = 12)
    let corner_verts = if let Some(l) = llayers
        .iter()
        .find(|l| l.name == ".corner_vert" && l.layer_type == CD_PROP_INT32)
    {
        read_u32_block(blend, l.data_bid, corner_count)
    } else if let Some(mloop_bid) = view.deref_block("mloop") {
        let mut verts = Vec::new();
        for i in 0..corner_count {
            let Some(ml) = blend
                .block_view_at(mloop_bid, i)
                .or_else(|| blend.block_view_as(mloop_bid, "MLoop", i))
            else {
                break;
            };
            verts.push(ml.get_int_any("v").unwrap_or(0).max(0) as u32);
        }
        verts
    } else {
        Vec::new()
    };

    // Face offsets
    let face_offsets = read_face_offsets(blend, view, face_count)
        .or_else(|| read_legacy_mpoly_offsets(blend, view, face_count))
        .unwrap_or_else(|| vec![0]);
    let actual_faces = face_offsets.len().saturating_sub(1);

    // Shading: "sharp_face" (CD_PROP_BOOL = 50).
    // In Blender 4.0+, absent `sharp_face` means all faces are smooth (sharp = false).
    let mut face_sharp = if let Some(l) = players
        .iter()
        .find(|l| l.name == "sharp_face" && l.layer_type == CD_PROP_BOOL)
    {
        read_bool_block(blend, l.data_bid, actual_faces)
    } else {
        vec![false; actual_faces]
    };
    face_sharp.resize(actual_faces, false);

    // Material index per face
    let mut face_material_indices = if let Some(l) = players
        .iter()
        .find(|l| l.name == "material_index" && l.layer_type == CD_PROP_INT32)
    {
        blend
            .block_i32s(l.data_bid)
            .into_iter()
            .take(actual_faces)
            .map(|v| v.max(0) as u16)
            .collect()
    } else {
        vec![0u16; actual_faces]
    };
    face_material_indices.resize(actual_faces, 0);

    // Primary UVs: CD_PROP_FLOAT2 (49) or legacy CD_MLOOPUV (16)
    let corner_uvs = extract_uvs_from_layers(blend, &llayers, corner_count);

    Some(MeshData {
        name: name.to_string(),
        positions,
        face_offsets,
        corner_verts,
        corner_uvs,
        corner_colors: None,
        face_sharp,
        face_material_indices,
        materials: Vec::new(),
        mesh_era: 2,
        vertex_group_names: Vec::new(),
        deform_weights: Vec::new(),
        edges: Vec::new(),
        shape_keys: Vec::new(),
    })
}

fn read_legacy_mpoly_offsets(
    blend: &BlendFile<'_>,
    view: &StructView<'_>,
    face_count: usize,
) -> Option<Vec<u32>> {
    let mpoly_bid = view.deref_block("mpoly")?;
    let mut offsets = Vec::new();
    let mut acc = 0u32;
    offsets.push(0);
    for i in 0..face_count {
        let mp = blend
            .block_view_at(mpoly_bid, i)
            .or_else(|| blend.block_view_as(mpoly_bid, "MPoly", i))?;
        let totloop = mp.get_count("totloop").unwrap_or(0).min(u32::MAX as usize) as u32;
        acc = acc.saturating_add(totloop);
        offsets.push(acc);
    }
    Some(offsets)
}

fn extract_uvs_from_layers(
    blend: &BlendFile<'_>,
    llayers: &[CdLayerInfo],
    corner_count: usize,
) -> Option<Vec<[f32; 2]>> {
    if corner_count == 0 {
        return None;
    }
    // Prefer CD_PROP_FLOAT2 (49), selecting active UV layer first if multiple exist
    let float2_layers: Vec<&CdLayerInfo> = llayers
        .iter()
        .filter(|l| l.layer_type == CD_PROP_FLOAT2)
        .collect();
    if let Some(chosen) = float2_layers
        .iter()
        .find(|l| l.active != 0)
        .or_else(|| float2_layers.first())
    {
        let uvs = read_vec2_block(blend, chosen.data_bid, corner_count);
        if uvs.len() == corner_count {
            return Some(uvs);
        }
    }

    // Legacy CD_MLOOPUV (16): struct MLoopUV { float uv[2]; int flag; }
    let mloopuv_layers: Vec<&CdLayerInfo> = llayers
        .iter()
        .filter(|l| l.layer_type == CD_MLOOPUV)
        .collect();
    if let Some(chosen) = mloopuv_layers
        .iter()
        .find(|l| l.active != 0)
        .or_else(|| mloopuv_layers.first())
    {
        let mut uvs = Vec::new();
        for i in 0..corner_count {
            let Some(uv_view) = blend
                .block_view_at(chosen.data_bid, i)
                .or_else(|| blend.block_view_as(chosen.data_bid, "MLoopUV", i))
            else {
                break;
            };
            let uv = uv_view.get_f32_array::<2>("uv").unwrap_or([0.0, 0.0]);
            uvs.push([sanitize(uv[0]), sanitize(uv[1])]);
        }
        if uvs.len() == corner_count {
            return Some(uvs);
        }
    }

    None
}

/// Era 1: Blender 2.8–3.5 legacy `MVert` / `MPoly` / `MLoop` arrays.
fn try_extract_era1_legacy(
    blend: &BlendFile<'_>,
    view: &StructView<'_>,
    name: &str,
) -> Option<MeshData> {
    let mvert_bid = view.deref_block("mvert")?;
    let vert_count = view
        .get_count("totvert")
        .unwrap_or(0);
    let poly_count = view
        .get_count("totpoly")
        .unwrap_or(0);
    let loop_count = view
        .get_count("totloop")
        .unwrap_or(0);

    let mut positions = Vec::new();
    for i in 0..vert_count {
        let mv = blend
            .block_view_at(mvert_bid, i)
            .or_else(|| blend.block_view_as(mvert_bid, "MVert", i))?;
        let co = mv.get_f32_array::<3>("co").unwrap_or([0.0, 0.0, 0.0]);
        positions.push([sanitize(co[0]), sanitize(co[1]), sanitize(co[2])]);
    }

    let mut raw_loops = Vec::new();
    if let Some(mloop_bid) = view.deref_block("mloop") {
        for i in 0..loop_count {
            let Some(ml) = blend
                .block_view_at(mloop_bid, i)
                .or_else(|| blend.block_view_as(mloop_bid, "MLoop", i))
            else {
                break;
            };
            raw_loops.push(ml.get_int_any("v").unwrap_or(0).max(0) as u32);
        }
    }

    let mut face_offsets = Vec::new();
    let mut corner_verts = Vec::new();
    let mut face_sharp = Vec::new();
    let mut face_material_indices = Vec::new();
    face_offsets.push(0);

    if let Some(mpoly_bid) = view.deref_block("mpoly") {
        for i in 0..poly_count {
            let Some(mp) = blend
                .block_view_at(mpoly_bid, i)
                .or_else(|| blend.block_view_as(mpoly_bid, "MPoly", i))
            else {
                break;
            };
            let loopstart = mp.get_int_any("loopstart").unwrap_or(0).max(0) as usize;
            let totloop = mp.get_count("totloop").unwrap_or(0);
            let mat_nr = mp.get_int_any("mat_nr").unwrap_or(0).max(0) as u16;
            let flag = mp.get_int_any("flag").unwrap_or(0) as i32;

            let end = loopstart.saturating_add(totloop).min(raw_loops.len());
            if loopstart <= end {
                corner_verts.extend_from_slice(&raw_loops[loopstart..end]);
            }
            face_offsets.push(corner_verts.len() as u32);
            face_sharp.push((flag & ME_SMOOTH) == 0);
            face_material_indices.push(mat_nr);
        }
    }

    let llayers = read_customdata_layers(blend, view, "loop_data", "ldata");
    let corner_uvs = extract_uvs_from_layers(blend, &llayers, corner_verts.len());

    Some(MeshData {
        name: name.to_string(),
        positions,
        face_offsets,
        corner_verts,
        corner_uvs,
        corner_colors: None,
        face_sharp,
        face_material_indices,
        materials: Vec::new(),
        mesh_era: 1,
        vertex_group_names: Vec::new(),
        deform_weights: Vec::new(),
        edges: Vec::new(),
        shape_keys: Vec::new(),
    })
}
