//! Material & Principled BSDF fast-path extractor plus zero-decode `PackedFile` image capture.

use std::collections::HashMap;

use blend_dna::{BlendFile, BlockId, StructView};

use crate::ir::{MaterialData, PackedImageData, UnsupportedShaderNode, WorldData};
use crate::shader_graph::{transpile_surface_graph, SocketLinkMap};

/// Tracks deduplicated materials and packed images while extracting a scene.
pub struct MaterialContext {
    pub materials: Vec<MaterialData>,
    pub packed_images: Vec<PackedImageData>,
    pub unsupported_shader_nodes: Vec<UnsupportedShaderNode>,
    pub missing_external_files: Vec<String>,
    mat_map: HashMap<BlockId, usize>,
    img_map: HashMap<BlockId, usize>,
}

impl MaterialContext {
    pub fn new() -> Self {
        Self {
            materials: Vec::new(),
            packed_images: Vec::new(),
            unsupported_shader_nodes: Vec::new(),
            missing_external_files: Vec::new(),
            mat_map: HashMap::new(),
            img_map: HashMap::new(),
        }
    }

    pub fn resolve_material(&mut self, blend: &BlendFile<'_>, mat_bid: BlockId) -> usize {
        if let Some(&idx) = self.mat_map.get(&mat_bid) {
            return idx;
        }
        let mat = self.extract_material(blend, mat_bid);
        let idx = self.materials.len();
        self.materials.push(mat);
        self.mat_map.insert(mat_bid, idx);
        idx
    }

    fn extract_material(&mut self, blend: &BlendFile<'_>, mat_bid: BlockId) -> MaterialData {
        let Some(view) = blend.block_view(mat_bid) else {
            return MaterialData::default();
        };
        let name = view.id_name().unwrap_or_else(|| "Material".to_string());
        let r = sanitize_unit(view.get_f32("r").unwrap_or(0.8));
        let g = sanitize_unit(view.get_f32("g").unwrap_or(0.8));
        let b = sanitize_unit(view.get_f32("b").unwrap_or(0.8));
        let a = sanitize_unit(view.get_f32("a").or_else(|| view.get_f32("alpha")).unwrap_or(1.0));
        let metallic = sanitize_unit(view.get_f32("metallic").unwrap_or(0.0));
        let roughness = sanitize_unit(view.get_f32("roughness").unwrap_or(0.5));
        let use_nodes = view.get_int_any("use_nodes").unwrap_or(0) != 0;

        let mut mat = MaterialData {
            name: name.clone(),
            use_nodes,
            base_color: [r, g, b, a],
            metallic,
            roughness,
            emissive: [0.0, 0.0, 0.0],
            alpha: a,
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
            is_transparent: a < 0.999,
            base_color_texture: None,
            metallic_texture: None,
            roughness_texture: None,
            emissive_texture: None,
            normal_texture: None,
            alpha_texture: None,
            shader_graph: None,
        };

        if !use_nodes {
            return mat;
        }

        let Some(ntree) = view.deref_struct("nodetree") else {
            return mat;
        };

        // Collect all nodes keyed by BlockId and build incoming link map:
        // tosock_block_id -> (fromnode_block_id, fromsock_block_id)
        let mut nodes_by_bid: HashMap<BlockId, StructView<'_>> = HashMap::new();
        let mut output_node_bid: Option<BlockId> = None;

        for (nbid, nview) in ntree.iter_listbase("nodes") {
            let idname = nview.get_str("idname").unwrap_or_default();
            if idname == "ShaderNodeOutputMaterial" {
                // Prefer active output (NODE_DO_OUTPUT = 1 << 7, or first found)
                let flag = nview.get_int_any("flag").unwrap_or(0);
                if output_node_bid.is_none() || (flag & 128) != 0 {
                    output_node_bid = Some(nbid);
                }
            }
            nodes_by_bid.insert(nbid, nview);
        }

        let mut incoming_by_socket: HashMap<BlockId, BlockId> = HashMap::new();
        let mut incoming_full: SocketLinkMap = HashMap::new();
        for (_lbid, lview) in ntree.iter_listbase("links") {
            if let (Some(from_node), Some(to_sock)) =
                (lview.deref_block("fromnode"), lview.deref_block("tosock"))
            {
                incoming_by_socket.insert(to_sock, from_node);
                if let Some(from_sock) = lview.deref_block("fromsock") {
                    incoming_full.insert(to_sock, (from_node, from_sock));
                }
            }
        }

        let Some(out_bid) = output_node_bid else {
            return mat;
        };
        let Some(out_node) = nodes_by_bid.get(&out_bid) else {
            return mat;
        };

        // Check Surface, Volume, and Displacement output sockets
        let surface_node_bid = find_input_socket_link(out_node, "Surface", &incoming_by_socket);
        let volume_node_bid = find_input_socket_link(out_node, "Volume", &incoming_by_socket);
        let disp_node_bid = find_input_socket_link(out_node, "Displacement", &incoming_by_socket);

        if let Some(vbid) = volume_node_bid {
            if let Some(vnode) = nodes_by_bid.get(&vbid) {
                extract_volume_defaults(vnode, &mut mat);
            }
        }

        let primary_bid = surface_node_bid.or(volume_node_bid);
        let Some(surf_bid) = primary_bid else {
            return mat;
        };
        let Some(surf_node) = nodes_by_bid.get(&surf_bid).copied() else {
            return mat;
        };

        let surf_idname = surf_node.get_str("idname").unwrap_or_default();
        if surface_node_bid.is_some() {
            match surf_idname.as_str() {
                "ShaderNodeBsdfPrincipled" => {
                    self.extract_principled_bsdf(
                        blend,
                        &surf_node,
                        &nodes_by_bid,
                        &incoming_by_socket,
                        &mut mat,
                    );
                }
                "ShaderNodeBsdfDiffuse" => {
                    if let Some(rgba) = read_socket_rgba(&surf_node, "Color") {
                        mat.base_color = rgba;
                    }
                    mat.roughness = read_socket_float(&surf_node, "Roughness").unwrap_or(0.8);
                    mat.metallic = 0.0;
                    if let Some(src_bid) =
                        find_input_socket_link(&surf_node, "Color", &incoming_by_socket)
                    {
                        mat.base_color_texture =
                            self.try_resolve_direct_image(blend, src_bid, &nodes_by_bid);
                    }
                }
                "ShaderNodeEmission" => {
                    let strength = read_socket_float(&surf_node, "Strength").unwrap_or(1.0);
                    if let Some(rgba) = read_socket_rgba(&surf_node, "Color") {
                        mat.emissive = [rgba[0] * strength, rgba[1] * strength, rgba[2] * strength];
                        mat.base_color = rgba;
                    }
                }
                "ShaderNodeSubsurfaceScattering" => {
                    if let Some(rgba) = read_socket_rgba(&surf_node, "Color") {
                        mat.base_color = rgba;
                    }
                    mat.subsurface_weight = 1.0;
                    if let Some(sc) = read_socket_float(&surf_node, "Scale") {
                        mat.subsurface_scale = sc.clamp(0.0, 5.0);
                    }
                    if let Some(rad) = read_socket_vec3(&surf_node, "Radius") {
                        mat.subsurface_radius = rad;
                    }
                }
                "ShaderNodeBsdfSheen" | "ShaderNodeBsdfVelvet" => {
                    if let Some(rgba) = read_socket_rgba(&surf_node, "Color") {
                        mat.base_color = rgba;
                    }
                    mat.sheen_weight = 1.0;
                    mat.roughness = read_socket_float(&surf_node, "Roughness").unwrap_or(0.6);
                }
                "ShaderNodeMixShader"
                | "ShaderNodeAddShader"
                | "ShaderNodeBsdfGlass"
                | "ShaderNodeBsdfGlossy"
                | "ShaderNodeBsdfAnisotropic"
                | "ShaderNodeBsdfTransparent"
                | "ShaderNodeBsdfTranslucent" => {
                    // Fully handled by transpile_surface_graph below
                }
                other => {
                    self.unsupported_shader_nodes.push(UnsupportedShaderNode {
                        material_name: name.clone(),
                        node_idname: other.to_string(),
                    });
                    return mat;
                }
            }
        }

        // Run the bNodeTree -> GLSL subset transpiler for any non-trivial upstream graph
        let mut unsupported_out = Vec::new();
        let res = transpile_surface_graph(
            blend,
            &name,
            surf_bid,
            &surf_idname,
            &surf_node,
            volume_node_bid,
            disp_node_bid,
            &nodes_by_bid,
            &incoming_full,
            &mut |img_bid| self.resolve_image(blend, img_bid),
            &mut unsupported_out,
        );
        self.unsupported_shader_nodes.extend(unsupported_out);
        mat.shader_graph = res.graph;
        if res.is_transparent || mat.is_volume || mat.alpha < 0.999 || mat.transmission > 0.01 {
            mat.is_transparent = true;
        }

        mat
    }

    /// Extracts `Scene.world` background color, strength, optional packed environment texture,
    /// and procedural Nishita/Preetham `ShaderNodeTexSky` parameters.
    pub fn extract_world(
        &mut self,
        blend: &BlendFile<'_>,
        world_bid: BlockId,
        view_transform: String,
        exposure: f32,
    ) -> Option<WorldData> {
        let view = blend.block_view(world_bid)?;
        let name = view.id_name().unwrap_or_else(|| "World".to_string());
        let mut color = [
            sanitize_nonneg(view.get_f32("horr").unwrap_or(0.05)),
            sanitize_nonneg(view.get_f32("horg").unwrap_or(0.05)),
            sanitize_nonneg(view.get_f32("horb").unwrap_or(0.05)),
        ];
        let mut strength = 1.0f32;
        let mut env_texture = None;
        let mut has_sky = false;
        let mut sun_elevation = 0.2618f32; // ~15 deg
        let mut sun_rotation = 0.0f32;

        let use_nodes = view.get_int_any("use_nodes").unwrap_or(0) != 0;
        if use_nodes {
            if let Some(ntree) = view.deref_struct("nodetree") {
                let mut nodes_by_bid: HashMap<BlockId, StructView<'_>> = HashMap::new();
                let mut out_bid = None;
                for (nbid, nview) in ntree.iter_listbase("nodes") {
                    if nview.get_str("idname").as_deref() == Some("ShaderNodeOutputWorld") {
                        out_bid = Some(nbid);
                    }
                    nodes_by_bid.insert(nbid, nview);
                }
                let mut incoming: HashMap<BlockId, BlockId> = HashMap::new();
                for (_, lview) in ntree.iter_listbase("links") {
                    if let (Some(fn_b), Some(ts_b)) =
                        (lview.deref_block("fromnode"), lview.deref_block("tosock"))
                    {
                        incoming.insert(ts_b, fn_b);
                    }
                }
                if let Some(ob) = out_bid.and_then(|b| nodes_by_bid.get(&b)) {
                    if let Some(bg_bid) = find_input_socket_link(ob, "Surface", &incoming) {
                        if let Some(bg) = nodes_by_bid.get(&bg_bid) {
                            if let Some(rgba) = read_socket_rgba(bg, "Color") {
                                color = [rgba[0], rgba[1], rgba[2]];
                            }
                            if let Some(st) = read_socket_float(bg, "Strength") {
                                strength = st.clamp(0.0, 20.0);
                            }
                            if let Some(env_bid) = find_input_socket_link(bg, "Color", &incoming) {
                                if let Some(en) = nodes_by_bid.get(&env_bid) {
                                    let eid = en.get_str("idname").unwrap_or_default();
                                    if eid == "ShaderNodeTexEnvironment" || eid == "ShaderNodeTexImage" {
                                        if let Some(img_bid) = en.deref_block("id") {
                                            env_texture = self.resolve_image(blend, img_bid);
                                        }
                                    } else if eid == "ShaderNodeTexSky" {
                                        has_sky = true;
                                        if let Some(sbid) = en.deref_block("storage") {
                                            if let Some(sv) = blend
                                                .block_view_as(sbid, "NodeTexSky", 0)
                                                .or_else(|| blend.block_view(sbid))
                                            {
                                                let el = sv.get_f32("sun_elevation").unwrap_or(0.2618);
                                                let rot = sv.get_f32("sun_rotation").unwrap_or(0.0);
                                                if el.is_finite() {
                                                    sun_elevation = el;
                                                }
                                                if rot.is_finite() {
                                                    sun_rotation = rot;
                                                }
                                            }
                                        }
                                        // Default bright daytime sky tint for IBL
                                        color = [0.42, 0.58, 0.85];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        Some(WorldData {
            name,
            color,
            strength,
            env_texture,
            has_sky,
            sun_elevation,
            sun_rotation,
            view_transform,
            exposure,
        })
    }

    fn extract_principled_bsdf(
        &mut self,
        blend: &BlendFile<'_>,
        node: &StructView<'_>,
        nodes_by_bid: &HashMap<BlockId, StructView<'_>>,
        incoming_by_socket: &HashMap<BlockId, BlockId>,
        mat: &mut MaterialData,
    ) {
        // Defaults matched by socket NAME (resilient across Principled BSDF v1 -> v2 in Blender 4.0+)
        if let Some(rgba) = read_socket_rgba(node, "Base Color") {
            mat.base_color = rgba;
        }
        if let Some(m) = read_socket_float(node, "Metallic") {
            mat.metallic = m.clamp(0.0, 1.0);
        }
        if let Some(r) = read_socket_float(node, "Roughness") {
            mat.roughness = r.clamp(0.04, 1.0);
        }
        if let Some(cw) = read_socket_float(node, "Coat Weight")
            .or_else(|| read_socket_float(node, "Clearcoat"))
        {
            mat.coat_weight = cw.clamp(0.0, 1.0);
        }
        if let Some(cr) = read_socket_float(node, "Coat Roughness")
            .or_else(|| read_socket_float(node, "Clearcoat Roughness"))
        {
            mat.coat_roughness = cr.clamp(0.02, 1.0);
        }
        if let Some(tr) = read_socket_float(node, "Transmission Weight")
            .or_else(|| read_socket_float(node, "Transmission"))
        {
            mat.transmission = tr.clamp(0.0, 1.0);
        }
        if let Some(ior) = read_socket_float(node, "IOR") {
            mat.ior = ior.clamp(1.0, 3.0);
        }
        if let Some(sw) = read_socket_float(node, "Subsurface Weight")
            .or_else(|| read_socket_float(node, "Subsurface"))
        {
            mat.subsurface_weight = sw.clamp(0.0, 1.0);
        }
        if let Some(rad) = read_socket_vec3(node, "Subsurface Radius") {
            mat.subsurface_radius = rad;
        }
        if let Some(sc) = read_socket_float(node, "Subsurface Scale") {
            mat.subsurface_scale = sc.clamp(0.0, 5.0);
        }
        if let Some(sh) = read_socket_float(node, "Sheen Weight")
            .or_else(|| read_socket_float(node, "Sheen"))
        {
            mat.sheen_weight = sh.clamp(0.0, 1.0);
        }
        if let Some(alpha) = read_socket_float(node, "Alpha") {
            mat.alpha = alpha.clamp(0.0, 1.0);
            mat.base_color[3] = mat.alpha;
        }
        mat.is_transparent = mat.alpha < 0.999 || mat.transmission > 0.01 || mat.is_volume;
        let em_strength = read_socket_float(node, "Emission Strength").unwrap_or(0.0);
        if let Some(em) = read_socket_rgba(node, "Emission Color")
            .or_else(|| read_socket_rgba(node, "Emission"))
        {
            if em_strength > 0.0 {
                mat.emissive = [
                    em[0] * em_strength,
                    em[1] * em_strength,
                    em[2] * em_strength,
                ];
            }
        }

        // Fast-path direct TexImage links (non-trivial graphs are handled by transpile_surface_graph)
        if let Some(src) = find_input_socket_link(node, "Base Color", incoming_by_socket) {
            mat.base_color_texture = self.try_resolve_direct_image(blend, src, nodes_by_bid);
        }
        if let Some(src) = find_input_socket_link(node, "Metallic", incoming_by_socket) {
            mat.metallic_texture = self.try_resolve_direct_image(blend, src, nodes_by_bid);
        }
        if let Some(src) = find_input_socket_link(node, "Roughness", incoming_by_socket) {
            mat.roughness_texture = self.try_resolve_direct_image(blend, src, nodes_by_bid);
        }
        if let Some(src) = find_input_socket_link(node, "Emission Color", incoming_by_socket)
            .or_else(|| find_input_socket_link(node, "Emission", incoming_by_socket))
        {
            mat.emissive_texture = self.try_resolve_direct_image(blend, src, nodes_by_bid);
        }
        if let Some(src) = find_input_socket_link(node, "Alpha", incoming_by_socket) {
            mat.alpha_texture = self.try_resolve_direct_image(blend, src, nodes_by_bid);
        }
        if let Some(src) = find_input_socket_link(node, "Normal", incoming_by_socket) {
            if let Some(nview) = nodes_by_bid.get(&src) {
                if nview.get_str("idname").as_deref() == Some("ShaderNodeNormalMap") {
                    if let Some(img_node) =
                        find_input_socket_link(nview, "Color", incoming_by_socket)
                    {
                        mat.normal_texture =
                            self.try_resolve_direct_image(blend, img_node, nodes_by_bid);
                    }
                }
            }
        }
    }

    fn try_resolve_direct_image(
        &mut self,
        blend: &BlendFile<'_>,
        node_bid: BlockId,
        nodes_by_bid: &HashMap<BlockId, StructView<'_>>,
    ) -> Option<usize> {
        let nview = nodes_by_bid.get(&node_bid)?;
        if nview.get_str("idname").as_deref() != Some("ShaderNodeTexImage") {
            return None;
        }
        let img_bid = nview.deref_block("id")?;
        self.resolve_image(blend, img_bid)
    }

    fn resolve_image(&mut self, blend: &BlendFile<'_>, img_bid: BlockId) -> Option<usize> {
        if let Some(&idx) = self.img_map.get(&img_bid) {
            return Some(idx);
        }
        let img_view = blend.block_view(img_bid)?;
        let name = img_view.id_name().unwrap_or_else(|| "Image".to_string());
        let filepath = img_view
            .get_str("name")
            .or_else(|| img_view.get_str("filepath"))
            .unwrap_or_default();

        // Check `Image.packedfile` first, then `Image.packedfiles` list (`ImagePackedFile.packedfile`)
        let pf_view = img_view.deref_struct("packedfile").or_else(|| {
            img_view
                .iter_listbase("packedfiles")
                .next()
                .and_then(|(_, ipf)| ipf.deref_struct("packedfile"))
        });

        let Some(pf) = pf_view else {
            let missing = if !filepath.is_empty() {
                filepath.clone()
            } else {
                name.clone()
            };
            if !self.missing_external_files.contains(&missing) {
                self.missing_external_files.push(missing);
            }
            if filepath.is_empty() {
                return None;
            }
            // Unpacked: keep a pixel-less slot so materials reference it and the JS
            // `assetResolver` can fill it in from `filepath`.
            let idx = self.packed_images.len();
            self.packed_images.push(PackedImageData {
                mime_type: sniff_image_mime(&[], &filepath),
                name,
                filepath,
                byte_len: 0,
                bytes: Vec::new(),
            });
            self.img_map.insert(img_bid, idx);
            return Some(idx);
        };

        let size = pf.get_int_any("size").unwrap_or(0).max(0) as usize;
        let Some(data_bid) = pf.deref_block("data") else {
            return None;
        };
        let raw_slice = blend.block_data(data_bid);
        let len = size.min(raw_slice.len());
        if len == 0 {
            return None;
        }
        let bytes = raw_slice[..len].to_vec();
        let mime_type = sniff_image_mime(&bytes, &name);

        let idx = self.packed_images.len();
        self.packed_images.push(PackedImageData {
            name,
            filepath,
            mime_type,
            byte_len: bytes.len(),
            bytes,
        });
        self.img_map.insert(img_bid, idx);
        Some(idx)
    }
}

fn find_input_socket_link(
    node: &StructView<'_>,
    socket_name: &str,
    incoming_by_socket: &HashMap<BlockId, BlockId>,
) -> Option<BlockId> {
    for (sbid, sview) in node.iter_listbase("inputs") {
        let name = sview.get_str("name").unwrap_or_default();
        if name == socket_name {
            if let Some(&from_node) = incoming_by_socket.get(&sbid) {
                return Some(from_node);
            }
            // Also check socket's direct `link` pointer if populated
            if let Some(lview) = sview.deref_struct("link") {
                if let Some(from_node) = lview.deref_block("fromnode") {
                    return Some(from_node);
                }
            }
        }
    }
    None
}

fn read_socket_rgba(node: &StructView<'_>, socket_name: &str) -> Option<[f32; 4]> {
    for (_, sview) in node.iter_listbase("inputs") {
        if sview.get_str("name").as_deref() == Some(socket_name) {
            let dv = sview
                .deref_struct("default_value")
                .or_else(|| sview.deref_struct_as("default_value", "bNodeSocketValueRGBA"))?;
            let v = dv.get_f32_array::<4>("value")?;
            return Some([
                sanitize_nonneg(v[0]),
                sanitize_nonneg(v[1]),
                sanitize_nonneg(v[2]),
                sanitize_unit(v[3]),
            ]);
        }
    }
    None
}

fn read_socket_vec3(node: &StructView<'_>, socket_name: &str) -> Option<[f32; 3]> {
    for (_, sview) in node.iter_listbase("inputs") {
        if sview.get_str("name").as_deref() == Some(socket_name) {
            let dv = sview
                .deref_struct("default_value")
                .or_else(|| sview.deref_struct_as("default_value", "bNodeSocketValueVector"))?;
            let v = dv.get_f32_array::<3>("value")?;
            return Some([
                sanitize_nonneg(v[0]),
                sanitize_nonneg(v[1]),
                sanitize_nonneg(v[2]),
            ]);
        }
    }
    None
}

fn extract_volume_defaults(vnode: &StructView<'_>, mat: &mut MaterialData) {
    let idname = vnode.get_str("idname").unwrap_or_default();
    match idname.as_str() {
        "ShaderNodeVolumePrincipled"
        | "ShaderNodeVolumeScatter"
        | "ShaderNodeVolumeAbsorption"
        | "ShaderNodeMixShader"
        | "ShaderNodeAddShader" => {
            mat.is_volume = true;
            mat.is_transparent = true;
            if let Some(rgba) = read_socket_rgba(vnode, "Color") {
                mat.volume_color = [rgba[0], rgba[1], rgba[2]];
            }
            if let Some(d) = read_socket_float(vnode, "Density") {
                mat.volume_density = d.clamp(0.0, 50.0);
            } else {
                mat.volume_density = 1.0;
            }
            if let Some(g) = read_socket_float(vnode, "Anisotropy") {
                mat.volume_anisotropy = g.clamp(-0.95, 0.95);
            }
            let em_st = read_socket_float(vnode, "Emission Strength").unwrap_or(0.0).max(0.0);
            if em_st > 0.0 {
                let ec = read_socket_rgba(vnode, "Emission Color").unwrap_or([1.0, 1.0, 1.0, 1.0]);
                mat.volume_emission = [ec[0] * em_st, ec[1] * em_st, ec[2] * em_st];
            }
        }
        _ => {}
    }
}

fn read_socket_float(node: &StructView<'_>, socket_name: &str) -> Option<f32> {
    for (_, sview) in node.iter_listbase("inputs") {
        if sview.get_str("name").as_deref() == Some(socket_name) {
            let dv = sview
                .deref_struct("default_value")
                .or_else(|| sview.deref_struct_as("default_value", "bNodeSocketValueFloat"))?;
            let v = dv.get_f32("value")?;
            return Some(if v.is_finite() { v } else { 0.0 });
        }
    }
    None
}

fn sniff_image_mime(bytes: &[u8], name: &str) -> String {
    if bytes.starts_with(b"#?RADIANCE") || bytes.starts_with(b"#?RGBE") {
        "image/vnd.radiance".into()
    } else if bytes.starts_with(&[0x76, 0x2F, 0x31, 0x01]) {
        "image/x-exr".into()
    } else if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png".into()
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "image/jpeg".into()
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp".into()
    } else if bytes.starts_with(b"BM") {
        "image/bmp".into()
    } else {
        let lower = name.to_lowercase();
        if lower.ends_with(".hdr") || lower.ends_with(".pic") {
            "image/vnd.radiance".into()
        } else if lower.ends_with(".exr") {
            "image/x-exr".into()
        } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
            "image/jpeg".into()
        } else if lower.ends_with(".webp") {
            "image/webp".into()
        } else {
            "image/png".into()
        }
    }
}

fn sanitize_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.5
    }
}

fn sanitize_nonneg(v: f32) -> f32 {
    if v.is_finite() {
        v.max(0.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blend_dna::synth::SynthBlendBuilder;
    use blend_dna::{Endianness, ParseOptions};

    #[test]
    fn unpacked_image_gets_a_pixelless_slot_for_the_asset_resolver() {
        let mut b = SynthBlendBuilder::new_v0(8, Endianness::Little, 305);
        b.add_struct("ID", 66, vec![("char", "name[66]")]);
        let image = b.add_struct("Image", 1098, vec![("ID", "id"), ("char", "name[1024]"), ("void", "*packedfile")]);
        let mut im = vec![0u8; 1098];
        im[..8].copy_from_slice(b"IMbrick\0");
        im[66..66 + 19].copy_from_slice(b"//tex\\brick_COL.jpg");
        b.add_block(*b"IM\0\0", image, 0x10, 1, im);
        let bytes = b.build();
        let blend = BlendFile::parse(&bytes, &ParseOptions::default()).unwrap();
        let bid = blend.blocks_by_code(b"IM\0\0").next().unwrap();

        let mut ctx = MaterialContext::new();
        assert_eq!(ctx.resolve_image(&blend, bid), Some(0));
        assert_eq!(ctx.resolve_image(&blend, bid), Some(0), "cached, not duplicated");
        let img = &ctx.packed_images[0];
        assert_eq!((img.filepath.as_str(), img.byte_len), ("//tex\\brick_COL.jpg", 0));
        assert_eq!(img.mime_type, "image/jpeg");
        assert_eq!(ctx.missing_external_files, vec!["//tex\\brick_COL.jpg".to_string()]);
    }
}
