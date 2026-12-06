//! Minimal zero-dependency glTF 2.0 binary (`.glb`) exporter for `EvaluatedScene`.

use serde_json::{json, Value};

use crate::pack::EvaluatedScene;

/// Serializes an [`EvaluatedScene`] into a standards-compliant `.glb` (glTF 2.0 binary).
pub fn export_glb(scene: &EvaluatedScene) -> Vec<u8> {
    let mut bin = Vec::<u8>::new();
    let mut buffer_views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut meshes: Vec<Value> = Vec::new();
    let mut nodes: Vec<Value> = Vec::new();
    let mut images: Vec<Value> = Vec::new();
    let mut textures: Vec<Value> = Vec::new();
    let mut materials: Vec<Value> = Vec::new();

    // 1. Pack images into BIN buffer
    for img in &scene.packed_images {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let byte_offset = bin.len();
        bin.extend_from_slice(&img.bytes);
        let bv_idx = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": img.bytes.len(),
        }));
        let img_idx = images.len();
        images.push(json!({
            "name": img.name,
            "mimeType": img.mime_type,
            "bufferView": bv_idx,
        }));
        textures.push(json!({
            "source": img_idx,
        }));
    }

    // 2. Build glTF PBR materials
    for mat in &scene.manifest.materials {
        let mut pbr = json!({
            "baseColorFactor": mat.base_color,
            "metallicFactor": mat.metallic,
            "roughnessFactor": mat.roughness,
        });
        if let Some(tex_id) = mat.base_color_texture {
            pbr["baseColorTexture"] = json!({ "index": tex_id });
        }
        let mut gltf_mat = json!({
            "name": mat.name,
            "pbrMetallicRoughness": pbr,
        });
        if mat.emissive.iter().any(|&c| c > 0.0) {
            gltf_mat["emissiveFactor"] = json!(mat.emissive);
        }
        if let Some(norm_id) = mat.normal_texture {
            gltf_mat["normalTexture"] = json!({ "index": norm_id });
        }
        if mat.alpha < 0.999 {
            gltf_mat["alphaMode"] = json!("BLEND");
        }
        materials.push(gltf_mat);
    }

    // 3. Emit meshes & nodes from draw calls
    let mut root_nodes = Vec::<usize>::new();
    for dc in &scene.manifest.draw_calls {
        let p = &dc.primitive;
        let arena = &scene.geometry_arena;

        // Positions
        let pos_bytes = &arena[p.pos_offset..p.pos_offset + p.vert_count * 12];
        let pos_bv = push_bin_view(&mut bin, &mut buffer_views, pos_bytes, 34962);
        let pos_acc = accessors.len();
        accessors.push(json!({
            "bufferView": pos_bv,
            "componentType": 5126,
            "count": p.vert_count,
            "type": "VEC3",
            "min": p.local_aabb.min,
            "max": p.local_aabb.max,
        }));

        // Normals
        let norm_bytes = &arena[p.norm_offset..p.norm_offset + p.vert_count * 12];
        let norm_bv = push_bin_view(&mut bin, &mut buffer_views, norm_bytes, 34962);
        let norm_acc = accessors.len();
        accessors.push(json!({
            "bufferView": norm_bv,
            "componentType": 5126,
            "count": p.vert_count,
            "type": "VEC3",
        }));

        // UVs (flip V for glTF top-left origin vs Blender bottom-left origin)
        let uv_slice = &arena[p.uv_offset..p.uv_offset + p.vert_count * 8];
        let mut uv_flipped = Vec::with_capacity(uv_slice.len());
        for chunk in uv_slice.chunks_exact(8) {
            let u = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let v = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            uv_flipped.extend_from_slice(&u.to_le_bytes());
            uv_flipped.extend_from_slice(&(1.0 - v).to_le_bytes());
        }
        let uv_bv = push_bin_view(&mut bin, &mut buffer_views, &uv_flipped, 34962);
        let uv_acc = accessors.len();
        accessors.push(json!({
            "bufferView": uv_bv,
            "componentType": 5126,
            "count": p.vert_count,
            "type": "VEC2",
        }));

        // Indices
        let idx_bytes = &arena[p.idx_offset..p.idx_offset + p.idx_count * 4];
        let idx_bv = push_bin_view(&mut bin, &mut buffer_views, idx_bytes, 34963);
        let idx_acc = accessors.len();
        accessors.push(json!({
            "bufferView": idx_bv,
            "componentType": 5125,
            "count": p.idx_count,
            "type": "SCALAR",
        }));

        let mut prim_obj = json!({
            "attributes": {
                "POSITION": pos_acc,
                "NORMAL": norm_acc,
                "TEXCOORD_0": uv_acc,
            },
            "indices": idx_acc,
            "mode": 4,
        });
        if let Some(mi) = dc.material_index {
            prim_obj["material"] = json!(mi);
        }

        let mesh_idx = meshes.len();
        meshes.push(json!({
            "name": dc.object_name,
            "primitives": [prim_obj],
        }));

        let node_idx = nodes.len();
        nodes.push(json!({
            "name": dc.object_name,
            "mesh": mesh_idx,
            "matrix": dc.matrix_world,
        }));
        root_nodes.push(node_idx);
    }

    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let mut gltf = json!({
        "asset": {
            "version": "2.0",
            "generator": "blend-viewer",
        },
        "scene": 0,
        "scenes": [{
            "name": scene.manifest.scene_name,
            "nodes": root_nodes,
        }],
        "nodes": nodes,
        "meshes": meshes,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{
            "byteLength": bin.len(),
        }],
    });
    if !materials.is_empty() {
        gltf["materials"] = json!(materials);
    }
    if !textures.is_empty() {
        gltf["textures"] = json!(textures);
    }
    if !images.is_empty() {
        gltf["images"] = json!(images);
    }

    let mut json_bytes = serde_json::to_vec(&gltf).unwrap_or_default();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    // GLB header
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    // JSON chunk
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
    glb.extend_from_slice(&json_bytes);
    // BIN chunk
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
    glb.extend_from_slice(&bin);
    glb
}

fn push_bin_view(
    bin: &mut Vec<u8>,
    buffer_views: &mut Vec<Value>,
    data: &[u8],
    target: u32,
) -> usize {
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let byte_offset = bin.len();
    bin.extend_from_slice(data);
    let idx = buffer_views.len();
    buffer_views.push(json!({
        "buffer": 0,
        "byteOffset": byte_offset,
        "byteLength": data.len(),
        "target": target,
    }));
    idx
}
