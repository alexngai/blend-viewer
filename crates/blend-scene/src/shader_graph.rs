//! Clean-room `bNodeTree` → GLSL ES 3.0 subset transpiler.
//!
//! Translates upstream shader nodes feeding a material's surface shader (`Principled BSDF`,
//! `Diffuse BSDF`, or `Emission`) into a compact `void bvGraph(inout BVSurface s)` GLSL
//! function that the WebGL2 renderer splices into its PBR fragment template.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use blend_dna::{BlendFile, BlockId, StructView};

use crate::ir::{ShaderGraphData, UnsupportedShaderNode};

/// Incoming link into a node input socket: `(from_node_bid, from_socket_bid)`.
pub type SocketLinkMap = HashMap<BlockId, (BlockId, BlockId)>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValType {
    Float,
    Vec3,
    Vec4,
}

#[derive(Debug, Clone)]
struct Expr {
    code: String,
    ty: ValType,
}

impl Expr {
    fn as_float(&self) -> String {
        match self.ty {
            ValType::Float => self.code.clone(),
            ValType::Vec3 => format!("dot({}, vec3(0.2126, 0.7152, 0.0722))", self.code),
            ValType::Vec4 => format!("dot(({}).rgb, vec3(0.2126, 0.7152, 0.0722))", self.code),
        }
    }

    fn as_vec3(&self) -> String {
        match self.ty {
            ValType::Float => format!("vec3({})", self.code),
            ValType::Vec3 => self.code.clone(),
            ValType::Vec4 => format!("({}).rgb", self.code),
        }
    }

    fn as_vec4(&self) -> String {
        match self.ty {
            ValType::Float => format!("vec4(vec3({}), 1.0)", self.code),
            ValType::Vec3 => format!("vec4({}, 1.0)", self.code),
            ValType::Vec4 => self.code.clone(),
        }
    }
}

struct Transpiler<'a, 'b> {
    blend: &'a BlendFile<'a>,
    mat_name: &'a str,
    nodes: &'a HashMap<BlockId, StructView<'a>>,
    links: &'a SocketLinkMap,
    resolve_image: &'b mut dyn FnMut(BlockId) -> Option<usize>,
    unsupported: &'b mut Vec<UnsupportedShaderNode>,

    body: String,
    textures: Vec<usize>,
    tex_slot_by_img: HashMap<usize, usize>,
    memo: HashMap<(BlockId, String), Expr>,
    visiting: HashSet<BlockId>,
    visited_nodes: HashSet<BlockId>,
    var_counter: usize,
    has_non_trivial_nodes: bool,
    is_transparent: bool,
}

/// Result of transpiling a material's surface shader graph.
pub struct TranspileResult {
    pub graph: Option<ShaderGraphData>,
    pub is_transparent: bool,
}

/// Attempts to transpile a material's surface shader tree (supporting `Principled BSDF`,
/// `Diffuse`, `Emission`, `Glass`, `Glossy`, `Transparent`, `Translucent`, `MixShader`, and
/// `AddShader`) into a [`ShaderGraphData`].
pub fn transpile_surface_graph<'a>(
    blend: &'a BlendFile<'a>,
    mat_name: &'a str,
    surf_bid: BlockId,
    surf_idname: &str,
    surf_node: &StructView<'a>,
    volume_bid: Option<BlockId>,
    disp_bid: Option<BlockId>,
    nodes: &'a HashMap<BlockId, StructView<'a>>,
    links: &'a SocketLinkMap,
    resolve_image: &mut dyn FnMut(BlockId) -> Option<usize>,
    unsupported: &mut Vec<UnsupportedShaderNode>,
) -> TranspileResult {
    let mut t = Transpiler {
        blend,
        mat_name,
        nodes,
        links,
        resolve_image,
        unsupported,
        body: String::new(),
        textures: Vec::new(),
        tex_slot_by_img: HashMap::new(),
        memo: HashMap::new(),
        visiting: HashSet::new(),
        visited_nodes: HashSet::new(),
        var_counter: 0,
        has_non_trivial_nodes: false,
        is_transparent: false,
    };

    let mut assignments = String::new();

    match surf_idname {
        "ShaderNodeBsdfPrincipled" => {
            if let Some(e) = t.eval_linked_input(surf_node, &["Base Color"], false) {
                let _ = writeln!(assignments, "  s.baseColor = {};", e.as_vec4());
            }
            if let Some(e) = t.eval_linked_input(surf_node, &["Metallic"], false) {
                let _ = writeln!(assignments, "  s.metallic = clamp({}, 0.0, 1.0);", e.as_float());
            }
            if let Some(e) = t.eval_linked_input(surf_node, &["Roughness"], false) {
                let _ = writeln!(
                    assignments,
                    "  s.roughness = clamp({}, 0.04, 1.0);",
                    e.as_float()
                );
            }
            if let Some(e) = t.eval_linked_input(surf_node, &["Coat Weight", "Clearcoat"], false) {
                let _ = writeln!(assignments, "  s.coatWeight = clamp({}, 0.0, 1.0);", e.as_float());
            }
            if let Some(e) =
                t.eval_linked_input(surf_node, &["Coat Roughness", "Clearcoat Roughness"], false)
            {
                let _ = writeln!(
                    assignments,
                    "  s.coatRoughness = clamp({}, 0.02, 1.0);",
                    e.as_float()
                );
            }
            if let Some(e) =
                t.eval_linked_input(surf_node, &["Transmission Weight", "Transmission"], false)
            {
                let _ = writeln!(
                    assignments,
                    "  s.transmission = clamp({}, 0.0, 1.0);",
                    e.as_float()
                );
                t.is_transparent = true;
            }
            if let Some(e) =
                t.eval_linked_input(surf_node, &["Subsurface Weight", "Subsurface"], false)
            {
                let _ = writeln!(
                    assignments,
                    "  s.subsurfaceWeight = clamp({}, 0.0, 1.0);",
                    e.as_float()
                );
            }
            if let Some(e) = t.eval_linked_input(surf_node, &["Subsurface Scale"], false) {
                let _ = writeln!(
                    assignments,
                    "  s.subsurfaceScale = clamp({}, 0.0, 5.0);",
                    e.as_float()
                );
            }
            if let Some(e) = t.eval_linked_input(surf_node, &["Sheen Weight", "Sheen"], false) {
                let _ = writeln!(
                    assignments,
                    "  s.sheenWeight = clamp({}, 0.0, 1.0);",
                    e.as_float()
                );
            }
            if let Some(e) = t.eval_linked_input(surf_node, &["Alpha"], false) {
                let _ = writeln!(assignments, "  s.alpha = clamp({}, 0.0, 1.0);", e.as_float());
                let _ = writeln!(assignments, "  s.baseColor.a = s.alpha;");
                t.is_transparent = true;
            }
            if let Some(e) = t.eval_linked_input(surf_node, &["Emission Color", "Emission"], false)
            {
                let strength =
                    read_socket_float_by_name(surf_node, "Emission Strength").unwrap_or(1.0);
                if let Some(se) = t.eval_linked_input(surf_node, &["Emission Strength"], false) {
                    let _ = writeln!(
                        assignments,
                        "  s.emissive = ({}) * max({}, 0.0);",
                        e.as_vec3(),
                        se.as_float()
                    );
                } else {
                    let _ = writeln!(
                        assignments,
                        "  s.emissive = ({}) * {};",
                        e.as_vec3(),
                        fmt_f(strength.max(0.0))
                    );
                }
            }
            if let Some(e) = t.eval_linked_input(surf_node, &["Normal"], true) {
                let _ = writeln!(assignments, "  s.normal = normalize({});", e.as_vec3());
            }
        }
        "ShaderNodeBsdfDiffuse" => {
            if let Some(e) = t.eval_linked_input(surf_node, &["Color"], false) {
                let _ = writeln!(assignments, "  s.baseColor = {};", e.as_vec4());
            }
            if let Some(e) = t.eval_linked_input(surf_node, &["Roughness"], false) {
                let _ = writeln!(
                    assignments,
                    "  s.roughness = clamp({}, 0.04, 1.0);",
                    e.as_float()
                );
            }
            if let Some(e) = t.eval_linked_input(surf_node, &["Normal"], true) {
                let _ = writeln!(assignments, "  s.normal = normalize({});", e.as_vec3());
            }
        }
        "ShaderNodeSubsurfaceScattering" => {
            if let Some(e) = t.eval_linked_input(surf_node, &["Color"], false) {
                let _ = writeln!(assignments, "  s.baseColor = {};", e.as_vec4());
            }
            if let Some(e) = t.eval_linked_input(surf_node, &["Scale"], false) {
                let _ = writeln!(
                    assignments,
                    "  s.subsurfaceScale = clamp({}, 0.0, 5.0);",
                    e.as_float()
                );
            }
            if let Some(e) = t.eval_linked_input(surf_node, &["Normal"], true) {
                let _ = writeln!(assignments, "  s.normal = normalize({});", e.as_vec3());
            }
        }
        "ShaderNodeBsdfSheen" | "ShaderNodeBsdfVelvet" => {
            if let Some(e) = t.eval_linked_input(surf_node, &["Color"], false) {
                let _ = writeln!(assignments, "  s.baseColor = {};", e.as_vec4());
            }
            if let Some(e) = t.eval_linked_input(surf_node, &["Roughness"], false) {
                let _ = writeln!(
                    assignments,
                    "  s.roughness = clamp({}, 0.04, 1.0);",
                    e.as_float()
                );
            }
        }
        "ShaderNodeEmission" => {
            let color_e = t.eval_linked_input(surf_node, &["Color"], false);
            let strength_e = t.eval_linked_input(surf_node, &["Strength"], false);
            if color_e.is_some() || strength_e.is_some() {
                let c = color_e
                    .map(|e| e.as_vec3())
                    .unwrap_or_else(|| "s.baseColor.rgb".to_string());
                let st = strength_e.map(|e| e.as_float()).unwrap_or_else(|| {
                    fmt_f(read_socket_float_by_name(surf_node, "Strength").unwrap_or(1.0))
                });
                let _ = writeln!(assignments, "  s.emissive = ({}) * max({}, 0.0);", c, st);
            }
        }
        "ShaderNodeMixShader"
        | "ShaderNodeAddShader"
        | "ShaderNodeBsdfGlass"
        | "ShaderNodeBsdfGlossy"
        | "ShaderNodeBsdfAnisotropic"
        | "ShaderNodeBsdfTransparent"
        | "ShaderNodeBsdfTranslucent" => {
            t.has_non_trivial_nodes = true;
            t.emit_bsdf_into(surf_bid, "s", 0);
        }
        "ShaderNodeVolumePrincipled"
        | "ShaderNodeVolumeScatter"
        | "ShaderNodeVolumeAbsorption" => {
            // Handled via volume_bid block below
        }
        _ => {
            return TranspileResult {
                graph: None,
                is_transparent: false,
            };
        }
    }

    // Volume output graph (procedural Density, Color, Emission, Anisotropy)
    if let Some(vbid) = volume_bid {
        if let Some(vnode) = nodes.get(&vbid) {
            let vid = vnode.get_str("idname").unwrap_or_default();
            if matches!(
                vid.as_str(),
                "ShaderNodeVolumePrincipled"
                    | "ShaderNodeVolumeScatter"
                    | "ShaderNodeVolumeAbsorption"
            ) {
                t.is_transparent = true;
                if let Some(e) = t.eval_linked_input(vnode, &["Color"], false) {
                    let _ = writeln!(assignments, "  s.volumeColor = {};", e.as_vec3());
                }
                if let Some(e) = t.eval_linked_input(vnode, &["Density"], false) {
                    let _ = writeln!(
                        assignments,
                        "  s.volumeDensity = clamp({}, 0.0, 50.0);",
                        e.as_float()
                    );
                }
                if let Some(e) = t.eval_linked_input(vnode, &["Anisotropy"], false) {
                    let _ = writeln!(
                        assignments,
                        "  s.volumeAnisotropy = clamp({}, -0.95, 0.95);",
                        e.as_float()
                    );
                }
                if let Some(e) = t.eval_linked_input(vnode, &["Emission Color"], false) {
                    let st = t
                        .eval_linked_input(vnode, &["Emission Strength"], false)
                        .map(|se| se.as_float())
                        .unwrap_or_else(|| {
                            fmt_f(
                                read_socket_float_by_name(vnode, "Emission Strength")
                                    .unwrap_or(1.0)
                                    .max(0.0),
                            )
                        });
                    let _ = writeln!(
                        assignments,
                        "  s.volumeEmission = ({}) * max({}, 0.0);",
                        e.as_vec3(),
                        st
                    );
                }
            }
        }
    }

    // Displacement output -> screen-space bump perturbation
    if let Some(dbid) = disp_bid {
        if let Some(dnode) = nodes.get(&dbid) {
            let did = dnode.get_str("idname").unwrap_or_default();
            if did == "ShaderNodeDisplacement" || did == "ShaderNodeVectorDisplacement" {
                t.has_non_trivial_nodes = true;
                let h = t.eval_input_by_ident(dnode, &["Height", "Vector"], ValType::Float, "0.0");
                let sc = t.eval_input_by_ident(dnode, &["Scale"], ValType::Float, "0.2");
                let _ = writeln!(
                    assignments,
                    "  s.normal = bv_bump(s.normal, vWorldPos, {}, 1.0, ({}) * 0.5, 0.0);",
                    h.as_float(),
                    sc.as_float()
                );
            }
        }
    }

    if !t.has_non_trivial_nodes || (t.body.is_empty() && assignments.is_empty()) {
        return TranspileResult {
            graph: None,
            is_transparent: t.is_transparent,
        };
    }

    let mut glsl = String::with_capacity(t.body.len() + assignments.len() + 64);
    glsl.push_str("void bvGraph(inout BVSurface s) {\n");
    glsl.push_str(&t.body);
    glsl.push_str(&assignments);
    glsl.push_str("}\n");

    TranspileResult {
        graph: Some(ShaderGraphData {
            glsl,
            textures: t.textures,
            node_count: t.visited_nodes.len(),
        }),
        is_transparent: t.is_transparent,
    }
}

impl<'a, 'b> Transpiler<'a, 'b> {
    fn next_var(&mut self, prefix: &str) -> String {
        self.var_counter += 1;
        format!("{}_{}", prefix, self.var_counter)
    }

    fn record_unsupported(&mut self, idname: &str) {
        if idname.is_empty() {
            return;
        }
        let already = self
            .unsupported
            .iter()
            .any(|u| u.material_name == self.mat_name && u.node_idname == idname);
        if !already {
            self.unsupported.push(UnsupportedShaderNode {
                material_name: self.mat_name.to_string(),
                node_idname: idname.to_string(),
            });
        }
    }

    fn alloc_tex_slot(&mut self, img_idx: usize) -> usize {
        if let Some(&slot) = self.tex_slot_by_img.get(&img_idx) {
            return slot;
        }
        let slot = self.textures.len();
        self.textures.push(img_idx);
        self.tex_slot_by_img.insert(img_idx, slot);
        slot
    }

    fn eval_linked_input(
        &mut self,
        node: &StructView<'a>,
        names: &[&str],
        is_normal: bool,
    ) -> Option<Expr> {
        for (sbid, sview) in node.iter_listbase("inputs") {
            let sname = sview.get_str("name").unwrap_or_default();
            let sident = sview.get_str("identifier").unwrap_or_default();
            if names.iter().any(|&n| sname == n || sident == n) {
                if let Some((from_node, from_sock)) = self.find_socket_source(sbid, &sview) {
                    // Check if this is just a trivial direct TexImage (or NormalMap -> TexImage)
                    if !is_normal && self.is_direct_unmapped_image(from_node) {
                        return None;
                    }
                    if is_normal && self.is_direct_normal_map_image(from_node) {
                        return None;
                    }
                    return self.eval_node_output(from_node, from_sock);
                }
            }
        }
        None
    }

    fn is_direct_unmapped_image(&self, node_bid: BlockId) -> bool {
        let Some(nview) = self.nodes.get(&node_bid) else {
            return false;
        };
        if nview.get_str("idname").as_deref() != Some("ShaderNodeTexImage") {
            return false;
        }
        // Only trivial if Vector input is unlinked
        for (sbid, sview) in nview.iter_listbase("inputs") {
            if sview.get_str("name").as_deref() == Some("Vector")
                && self.find_socket_source(sbid, &sview).is_some()
            {
                return false;
            }
        }
        true
    }

    fn is_direct_normal_map_image(&self, node_bid: BlockId) -> bool {
        let Some(nview) = self.nodes.get(&node_bid) else {
            return false;
        };
        if nview.get_str("idname").as_deref() != Some("ShaderNodeNormalMap") {
            return false;
        }
        // Only trivial if Color is directly a trivial unmapped TexImage and Strength is unlinked & ~1.0
        let mut color_trivial = false;
        for (sbid, sview) in nview.iter_listbase("inputs") {
            let nm = sview.get_str("name").unwrap_or_default();
            if nm == "Strength" {
                if self.find_socket_source(sbid, &sview).is_some() {
                    return false;
                }
                let st = read_socket_float(&sview).unwrap_or(1.0);
                if (st - 1.0).abs() > 0.05 {
                    return false;
                }
            } else if nm == "Color" {
                if let Some((src, _)) = self.find_socket_source(sbid, &sview) {
                    color_trivial = self.is_direct_unmapped_image(src);
                }
            }
        }
        color_trivial
    }

    fn find_socket_source(
        &self,
        sbid: BlockId,
        sview: &StructView<'a>,
    ) -> Option<(BlockId, BlockId)> {
        if let Some(&pair) = self.links.get(&sbid) {
            return Some(pair);
        }
        if let Some(lview) = sview.deref_struct("link") {
            if let (Some(fn_bid), Some(fs_bid)) =
                (lview.deref_block("fromnode"), lview.deref_block("fromsock"))
            {
                return Some((fn_bid, fs_bid));
            }
        }
        None
    }

    /// Evaluates a socket ONLY if linked; if unlinked, returns `implicit_expr` (needed for
    /// implicit-geometry inputs like `Bump.Normal` or `TexNoise.Vector`, whose Blender
    /// `default_value` is `[0,0,0]` even though unlinked means "use geometry normal/coords").
    fn eval_linked_or_implicit(
        &mut self,
        node: &StructView<'a>,
        idents: &[&str],
        ty: ValType,
        implicit_expr: &str,
    ) -> Expr {
        for (sbid, sview) in node.iter_listbase("inputs") {
            let ident = sview.get_str("identifier").unwrap_or_default();
            let name = sview.get_str("name").unwrap_or_default();
            if idents.iter().any(|&k| ident == k || name == k) {
                if let Some((from_node, from_sock)) = self.find_socket_source(sbid, &sview) {
                    if let Some(e) = self.eval_node_output(from_node, from_sock) {
                        return e;
                    }
                }
                break;
            }
        }
        Expr {
            code: implicit_expr.to_string(),
            ty,
        }
    }

    /// Evaluates a node input by index or identifier/name, falling back to its default value.
    fn eval_input_by_ident(
        &mut self,
        node: &StructView<'a>,
        idents: &[&str],
        default_ty: ValType,
        fallback: &str,
    ) -> Expr {
        for (sbid, sview) in node.iter_listbase("inputs") {
            let ident = sview.get_str("identifier").unwrap_or_default();
            let name = sview.get_str("name").unwrap_or_default();
            if idents.iter().any(|&k| ident == k || name == k) {
                if let Some((from_node, from_sock)) = self.find_socket_source(sbid, &sview) {
                    if let Some(e) = self.eval_node_output(from_node, from_sock) {
                        return e;
                    }
                }
                return read_socket_default(&sview, default_ty).unwrap_or_else(|| Expr {
                    code: fallback.to_string(),
                    ty: default_ty,
                });
            }
        }
        Expr {
            code: fallback.to_string(),
            ty: default_ty,
        }
    }

    /// Evaluates the N-th input socket of `node` (0-indexed), useful for duplicate-named inputs
    /// like `ShaderNodeMath` (`Value`, `Value`, `Value`) or `ShaderNodeVectorMath`.
    fn eval_input_at(
        &mut self,
        node: &StructView<'a>,
        index: usize,
        default_ty: ValType,
        fallback: &str,
    ) -> Expr {
        if let Some((sbid, sview)) = node.iter_listbase("inputs").nth(index) {
            if let Some((from_node, from_sock)) = self.find_socket_source(sbid, &sview) {
                if let Some(e) = self.eval_node_output(from_node, from_sock) {
                    return e;
                }
            }
            if let Some(def) = read_socket_default(&sview, default_ty) {
                return def;
            }
        }
        Expr {
            code: fallback.to_string(),
            ty: default_ty,
        }
    }

    fn eval_node_output(&mut self, node_bid: BlockId, out_sock_bid: BlockId) -> Option<Expr> {
        if self.visited_nodes.len() >= 64 {
            return None;
        }
        let nview = *self.nodes.get(&node_bid)?;
        let out_name = self
            .blend
            .block_view(out_sock_bid)
            .and_then(|sv| {
                sv.get_str("identifier")
                    .filter(|s| !s.is_empty())
                    .or_else(|| sv.get_str("name"))
            })
            .unwrap_or_default();

        let key = (node_bid, out_name.clone());
        if let Some(cached) = self.memo.get(&key) {
            return Some(cached.clone());
        }
        if !self.visiting.insert(node_bid) {
            return None; // Cycle protection
        }

        let idname = nview.get_str("idname").unwrap_or_default();
        self.visited_nodes.insert(node_bid);

        let res = match idname.as_str() {
            "NodeReroute" => {
                let (sbid, sview) = nview.iter_listbase("inputs").next()?;
                let (src, src_sock) = self.find_socket_source(sbid, &sview)?;
                self.eval_node_output(src, src_sock)
            }
            "ShaderNodeTexCoord" => {
                self.has_non_trivial_nodes = true;
                let expr = match out_name.as_str() {
                    "Generated" => "vGeneratedPos",
                    "Normal" => "normalize(vLocalNormal)",
                    "UV" => "vec3(vUv, 0.0)",
                    "Object" => "vLocalPos",
                    "Camera" => "normalize(vViewNormal)",
                    "Window" => "vec3(vUv, 0.0)",
                    "Reflection" => "reflect(-normalize(uCameraPos - vWorldPos), normalize(vWorldNormal))",
                    _ => "vLocalPos",
                };
                Some(Expr {
                    code: expr.to_string(),
                    ty: ValType::Vec3,
                })
            }
            "ShaderNodeUVMap" => {
                self.has_non_trivial_nodes = true;
                Some(Expr {
                    code: "vec3(vUv, 0.0)".to_string(),
                    ty: ValType::Vec3,
                })
            }
            "ShaderNodeValue" => {
                self.has_non_trivial_nodes = true;
                let v = nview
                    .iter_listbase("outputs")
                    .next()
                    .and_then(|(_, sv)| read_socket_float(&sv))
                    .unwrap_or(0.5);
                Some(Expr {
                    code: fmt_f(v),
                    ty: ValType::Float,
                })
            }
            "ShaderNodeRGB" => {
                self.has_non_trivial_nodes = true;
                let c = nview
                    .iter_listbase("outputs")
                    .next()
                    .and_then(|(_, sv)| read_socket_rgba(&sv))
                    .unwrap_or([0.5, 0.5, 0.5, 1.0]);
                Some(Expr {
                    code: format!(
                        "vec4({}, {}, {}, {})",
                        fmt_f(c[0]),
                        fmt_f(c[1]),
                        fmt_f(c[2]),
                        fmt_f(c[3])
                    ),
                    ty: ValType::Vec4,
                })
            }
            "ShaderNodeMapping" => self.emit_mapping(&nview),
            "ShaderNodeSeparateXYZ" => self.emit_separate_xyz(&nview, &out_name),
            "ShaderNodeCombineXYZ" => self.emit_combine_xyz(&nview),
            "ShaderNodeSeparateColor" | "ShaderNodeSeparateRGB" => {
                self.emit_separate_color(&nview, &out_name)
            }
            "ShaderNodeCombineColor" | "ShaderNodeCombineRGB" => self.emit_combine_color(&nview),
            "ShaderNodeMath" => self.emit_math(&nview),
            "ShaderNodeVectorMath" => self.emit_vector_math(&nview, &out_name),
            "ShaderNodeClamp" => self.emit_clamp(&nview),
            "ShaderNodeMapRange" => self.emit_map_range(&nview),
            "ShaderNodeRGBToBW" => {
                self.has_non_trivial_nodes = true;
                let col = self.eval_input_by_ident(&nview, &["Color"], ValType::Vec4, "vec4(0.5)");
                let v = self.next_var("bw");
                let _ = writeln!(self.body, "  float {} = {};", v, col.as_float());
                Some(Expr {
                    code: v,
                    ty: ValType::Float,
                })
            }
            "ShaderNodeInvert" => {
                self.has_non_trivial_nodes = true;
                let fac = self.eval_input_by_ident(&nview, &["Fac"], ValType::Float, "1.0");
                let col = self.eval_input_by_ident(&nview, &["Color"], ValType::Vec4, "vec4(0.0,0.0,0.0,1.0)");
                let v = self.next_var("inv");
                let _ = writeln!(
                    self.body,
                    "  vec4 {} = vec4(mix(({}).rgb, vec3(1.0) - ({}).rgb, clamp({}, 0.0, 1.0)), 1.0);",
                    v,
                    col.as_vec4(),
                    col.as_vec4(),
                    fac.as_float()
                );
                Some(Expr {
                    code: v,
                    ty: ValType::Vec4,
                })
            }
            "ShaderNodeGamma" => {
                self.has_non_trivial_nodes = true;
                let col = self.eval_input_by_ident(&nview, &["Color"], ValType::Vec3, "vec3(1.0)");
                let g = self.eval_input_by_ident(&nview, &["Gamma"], ValType::Float, "1.0");
                let v = self.next_var("gam");
                let _ = writeln!(
                    self.body,
                    "  vec4 {} = vec4(pow(max({}, vec3(0.0)), vec3(max({}, 0.001))), 1.0);",
                    v,
                    col.as_vec3(),
                    g.as_float()
                );
                Some(Expr {
                    code: v,
                    ty: ValType::Vec4,
                })
            }
            "ShaderNodeBrightContrast" => {
                self.has_non_trivial_nodes = true;
                let col = self.eval_input_by_ident(&nview, &["Color"], ValType::Vec3, "vec3(1.0)");
                let br = self.eval_input_by_ident(&nview, &["Bright"], ValType::Float, "0.0");
                let co = self.eval_input_by_ident(&nview, &["Contrast"], ValType::Float, "0.0");
                let v = self.next_var("bc");
                let _ = writeln!(
                    self.body,
                    "  vec4 {} = vec4(max(({} - 0.5) * (1.0 + {}) + 0.5 + {}, vec3(0.0)), 1.0);",
                    v,
                    col.as_vec3(),
                    co.as_float(),
                    br.as_float()
                );
                Some(Expr {
                    code: v,
                    ty: ValType::Vec4,
                })
            }
            "ShaderNodeHueSaturation" => self.emit_hue_sat(&nview),
            "ShaderNodeMix" => self.emit_mix(&nview, &out_name),
            "ShaderNodeMixRGB" => self.emit_mix_rgb(&nview),
            "ShaderNodeValToRGB" => self.emit_color_ramp(&nview, &out_name),
            "ShaderNodeTexNoise" => self.emit_tex_noise(&nview, &out_name),
            "ShaderNodeTexVoronoi" => self.emit_tex_voronoi(&nview, &out_name),
            "ShaderNodeTexWave" => self.emit_tex_wave(&nview, &out_name),
            "ShaderNodeTexBrick" => self.emit_tex_brick(&nview, &out_name),
            "ShaderNodeTexWhiteNoise" => self.emit_tex_white_noise(&nview, &out_name),
            "ShaderNodeTexChecker" => self.emit_tex_checker(&nview, &out_name),
            "ShaderNodeTexGradient" => self.emit_tex_gradient(&nview, &out_name),
            "ShaderNodeTexMagic" => self.emit_tex_magic(&nview, &out_name),
            "ShaderNodeTexSky" => self.emit_tex_sky(&nview),
            "ShaderNodeTexImage" => self.emit_tex_image(&nview, &out_name),
            "ShaderNodeLightPath" => self.emit_light_path(&out_name),
            "ShaderNodeBevel" => {
                self.has_non_trivial_nodes = true;
                Some(self.eval_linked_or_implicit(&nview, &["Normal"], ValType::Vec3, "s.normal"))
            }
            "ShaderNodeLayerWeight" => self.emit_layer_weight(&nview, &out_name),
            "ShaderNodeFresnel" => self.emit_fresnel(&nview),
            "ShaderNodeNewGeometry" => self.emit_new_geometry(&out_name),
            "ShaderNodeAmbientOcclusion" => self.emit_ao(&nview, &out_name),
            "ShaderNodeVertexColor" | "ShaderNodeAttribute" => {
                self.has_non_trivial_nodes = true;
                if out_name == "Alpha" || out_name == "Fac" {
                    Some(Expr { code: "vColor.a".to_string(), ty: ValType::Float })
                } else {
                    Some(Expr { code: "vColor".to_string(), ty: ValType::Vec4 })
                }
            }
            "ShaderNodeGroup" => self.emit_node_group(&nview, &out_name),
            "ShaderNodeBump" => self.emit_bump(&nview),
            "ShaderNodeNormalMap" => self.emit_normal_map(&nview),
            other => {
                self.record_unsupported(other);
                None
            }
        };

        self.visiting.remove(&node_bid);
        if let Some(ref e) = res {
            self.memo.insert(key, e.clone());
        }
        res
    }

    fn emit_mapping(&mut self, node: &StructView<'a>) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let vec_in = self.eval_linked_or_implicit(node, &["Vector"], ValType::Vec3, "vLocalPos");
        let loc = self.eval_input_by_ident(node, &["Location"], ValType::Vec3, "vec3(0.0)");
        let rot = self.eval_input_by_ident(node, &["Rotation"], ValType::Vec3, "vec3(0.0)");
        let scale = self.eval_input_by_ident(node, &["Scale"], ValType::Vec3, "vec3(1.0)");
        let vtype = node.get_int_any("custom1").unwrap_or(0);
        let v = self.next_var("map");
        match vtype {
            1 => {
                // TEXTURE: inverse transform
                let _ = writeln!(
                    self.body,
                    "  vec3 {} = (transpose(bv_euler_mat({})) * ({} - {})) / max(abs({}), vec3(1e-5));",
                    v,
                    rot.as_vec3(),
                    vec_in.as_vec3(),
                    loc.as_vec3(),
                    scale.as_vec3()
                );
            }
            2 => {
                // VECTOR: scale + rotate, no translation
                let _ = writeln!(
                    self.body,
                    "  vec3 {} = bv_euler_mat({}) * ({} * {});",
                    v,
                    rot.as_vec3(),
                    vec_in.as_vec3(),
                    scale.as_vec3()
                );
            }
            3 => {
                // NORMAL: normalize(rot * (v / scale))
                let _ = writeln!(
                    self.body,
                    "  vec3 {} = normalize(bv_euler_mat({}) * ({} / max(abs({}), vec3(1e-5))));",
                    v,
                    rot.as_vec3(),
                    vec_in.as_vec3(),
                    scale.as_vec3()
                );
            }
            _ => {
                // POINT (default): rot * (v * scale) + loc
                let _ = writeln!(
                    self.body,
                    "  vec3 {} = bv_euler_mat({}) * ({} * {}) + {};",
                    v,
                    rot.as_vec3(),
                    vec_in.as_vec3(),
                    scale.as_vec3(),
                    loc.as_vec3()
                );
            }
        }
        Some(Expr {
            code: v,
            ty: ValType::Vec3,
        })
    }

    fn emit_separate_xyz(&mut self, node: &StructView<'a>, out_name: &str) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let vec_in = self.eval_input_by_ident(node, &["Vector"], ValType::Vec3, "vec3(0.0)");
        let swiz = match out_name {
            "Y" => "y",
            "Z" => "z",
            _ => "x",
        };
        let v = self.next_var("sep");
        let _ = writeln!(self.body, "  float {} = ({}).{};", v, vec_in.as_vec3(), swiz);
        Some(Expr {
            code: v,
            ty: ValType::Float,
        })
    }

    fn emit_combine_xyz(&mut self, node: &StructView<'a>) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let x = self.eval_input_by_ident(node, &["X"], ValType::Float, "0.0");
        let y = self.eval_input_by_ident(node, &["Y"], ValType::Float, "0.0");
        let z = self.eval_input_by_ident(node, &["Z"], ValType::Float, "0.0");
        let v = self.next_var("comb");
        let _ = writeln!(
            self.body,
            "  vec3 {} = vec3({}, {}, {});",
            v,
            x.as_float(),
            y.as_float(),
            z.as_float()
        );
        Some(Expr {
            code: v,
            ty: ValType::Vec3,
        })
    }

    fn emit_separate_color(&mut self, node: &StructView<'a>, out_name: &str) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let col = self.eval_input_by_ident(node, &["Color", "Image"], ValType::Vec3, "vec3(0.0)");
        let swiz = match out_name {
            "Green" | "G" => "g",
            "Blue" | "B" => "b",
            _ => "r",
        };
        let v = self.next_var("sepc");
        let _ = writeln!(self.body, "  float {} = ({}).{};", v, col.as_vec3(), swiz);
        Some(Expr {
            code: v,
            ty: ValType::Float,
        })
    }

    fn emit_combine_color(&mut self, node: &StructView<'a>) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let r = self.eval_input_by_ident(node, &["Red", "R"], ValType::Float, "0.0");
        let g = self.eval_input_by_ident(node, &["Green", "G"], ValType::Float, "0.0");
        let b = self.eval_input_by_ident(node, &["Blue", "B"], ValType::Float, "0.0");
        let v = self.next_var("combc");
        let _ = writeln!(
            self.body,
            "  vec4 {} = vec4({}, {}, {}, 1.0);",
            v,
            r.as_float(),
            g.as_float(),
            b.as_float()
        );
        Some(Expr {
            code: v,
            ty: ValType::Vec4,
        })
    }

    fn emit_math(&mut self, node: &StructView<'a>) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let op = node.get_int_any("custom1").unwrap_or(0);
        let use_clamp = node.get_int_any("custom2").unwrap_or(0) != 0;
        let a = self.eval_input_at(node, 0, ValType::Float, "0.5").as_float();
        let b = self.eval_input_at(node, 1, ValType::Float, "0.5").as_float();
        let c = self.eval_input_at(node, 2, ValType::Float, "0.0").as_float();
        let expr = match op {
            0 => format!("({a} + {b})"),
            1 => format!("({a} - {b})"),
            2 => format!("({a} * {b})"),
            3 => format!("(abs({b}) > 1e-6 ? ({a} / {b}) : 0.0)"),
            4 => format!("sin({a})"),
            5 => format!("cos({a})"),
            6 => format!("tan({a})"),
            7 => format!("asin(clamp({a}, -1.0, 1.0))"),
            8 => format!("acos(clamp({a}, -1.0, 1.0))"),
            9 => format!("atan({a})"),
            10 => format!("pow(max({a}, 0.0), {b})"),
            11 => format!("(log(max({a}, 1e-6)) / max(log(max({b}, 1e-6)), 1e-6))"),
            12 => format!("min({a}, {b})"),
            13 => format!("max({a}, {b})"),
            14 => format!("floor({a} + 0.5)"),
            15 => format!("({a} < {b} ? 1.0 : 0.0)"),
            16 => format!("({a} > {b} ? 1.0 : 0.0)"),
            17 | 40 => format!("(abs({b}) > 1e-6 ? mod({a}, {b}) : 0.0)"),
            18 => format!("abs({a})"),
            19 => format!("atan({a}, {b})"),
            20 => format!("floor({a})"),
            21 => format!("ceil({a})"),
            22 => format!("fract({a})"),
            23 => format!("sqrt(max({a}, 0.0))"),
            24 => format!("inversesqrt(max({a}, 1e-6))"),
            25 => format!("sign({a})"),
            26 => format!("exp(clamp({a}, -20.0, 20.0))"),
            27 => format!("radians({a})"),
            28 => format!("degrees({a})"),
            29 => format!("sinh(clamp({a}, -10.0, 10.0))"),
            30 => format!("cosh(clamp({a}, -10.0, 10.0))"),
            31 => format!("tanh({a})"),
            32 => format!("trunc({a})"),
            33 => format!("(abs({b}) > 1e-6 ? floor({a} / {b}) * {b} : 0.0)"),
            35 => format!("(abs({a} - {b}) <= max({c}, 0.0) ? 1.0 : 0.0)"),
            36 => format!("({a} * {b} + {c})"),
            37 => format!("(abs({b}) > 1e-6 ? abs(mod({a} - {b}, 2.0 * {b}) - {b}) : 0.0)"),
            _ => format!("({a} + {b})"),
        };
        let v = self.next_var("m");
        if use_clamp {
            let _ = writeln!(self.body, "  float {v} = clamp({expr}, 0.0, 1.0);");
        } else {
            let _ = writeln!(self.body, "  float {v} = {expr};");
        }
        Some(Expr {
            code: v,
            ty: ValType::Float,
        })
    }

    fn emit_vector_math(&mut self, node: &StructView<'a>, out_name: &str) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let op = node.get_int_any("custom1").unwrap_or(0);
        let a = self.eval_input_at(node, 0, ValType::Vec3, "vec3(0.0)").as_vec3();
        let b = self.eval_input_at(node, 1, ValType::Vec3, "vec3(0.0)").as_vec3();
        let c = self.eval_input_at(node, 2, ValType::Vec3, "vec3(0.0)").as_vec3();
        let sc = self.eval_input_at(node, 3, ValType::Float, "1.0").as_float();

        let is_scalar = matches!(op, 7 | 8 | 9) || out_name == "Value";
        let v = self.next_var("vm");
        if is_scalar {
            let expr = match op {
                7 => format!("dot({a}, {b})"),
                8 => format!("distance({a}, {b})"),
                9 => format!("length({a})"),
                _ => format!("length({a})"),
            };
            let _ = writeln!(self.body, "  float {v} = {expr};");
            Some(Expr {
                code: v,
                ty: ValType::Float,
            })
        } else {
            let expr = match op {
                0 => format!("({a} + {b})"),
                1 => format!("({a} - {b})"),
                2 => format!("({a} * {b})"),
                3 => format!("({a} / max(abs({b}), vec3(1e-6)))"),
                4 => format!("cross({a}, {b})"),
                6 => format!("reflect({a}, normalize({b}))"),
                10 => format!("({a} * {sc})"),
                11 => format!("normalize({a} + vec3(1e-8))"),
                13 => format!("floor({a})"),
                14 => format!("ceil({a})"),
                15 => format!("mod({a}, max(abs({b}), vec3(1e-6)))"),
                16 => format!("fract({a})"),
                17 => format!("abs({a})"),
                18 => format!("min({a}, {b})"),
                19 => format!("max({a}, {b})"),
                21 => format!("sin({a})"),
                22 => format!("cos({a})"),
                23 => format!("tan({a})"),
                26 => format!("({a} * {b} + {c})"),
                _ => format!("({a} + {b})"),
            };
            let _ = writeln!(self.body, "  vec3 {v} = {expr};");
            Some(Expr {
                code: v,
                ty: ValType::Vec3,
            })
        }
    }

    fn emit_clamp(&mut self, node: &StructView<'a>) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let val = self.eval_input_by_ident(node, &["Value"], ValType::Float, "0.5").as_float();
        let lo = self.eval_input_by_ident(node, &["Min"], ValType::Float, "0.0").as_float();
        let hi = self.eval_input_by_ident(node, &["Max"], ValType::Float, "1.0").as_float();
        let v = self.next_var("clp");
        let _ = writeln!(self.body, "  float {v} = clamp({val}, min({lo}, {hi}), max({lo}, {hi}));");
        Some(Expr {
            code: v,
            ty: ValType::Float,
        })
    }

    fn emit_map_range(&mut self, node: &StructView<'a>) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let val = self.eval_input_by_ident(node, &["Value"], ValType::Float, "0.5").as_float();
        let fmin = self.eval_input_by_ident(node, &["From Min"], ValType::Float, "0.0").as_float();
        let fmax = self.eval_input_by_ident(node, &["From Max"], ValType::Float, "1.0").as_float();
        let tmin = self.eval_input_by_ident(node, &["To Min"], ValType::Float, "0.0").as_float();
        let tmax = self.eval_input_by_ident(node, &["To Max"], ValType::Float, "1.0").as_float();
        let clamp = node.get_int_any("custom1").unwrap_or(1) != 0;
        let v = self.next_var("mr");
        let fac = format!("(({val} - {fmin}) / (abs({fmax} - {fmin}) > 1e-6 ? ({fmax} - {fmin}) : 1.0))");
        if clamp {
            let _ = writeln!(self.body, "  float {v} = mix({tmin}, {tmax}, clamp({fac}, 0.0, 1.0));");
        } else {
            let _ = writeln!(self.body, "  float {v} = mix({tmin}, {tmax}, {fac});");
        }
        Some(Expr {
            code: v,
            ty: ValType::Float,
        })
    }

    fn emit_hue_sat(&mut self, node: &StructView<'a>) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let sat = self.eval_input_by_ident(node, &["Saturation"], ValType::Float, "1.0").as_float();
        let val = self.eval_input_by_ident(node, &["Value"], ValType::Float, "1.0").as_float();
        let fac = self.eval_input_by_ident(node, &["Fac"], ValType::Float, "1.0").as_float();
        let col = self.eval_input_by_ident(node, &["Color"], ValType::Vec3, "vec3(0.8)").as_vec3();
        let v = self.next_var("hsv");
        let _ = writeln!(
            self.body,
            "  vec3 {v}_c = {col}; float {v}_l = dot({v}_c, vec3(0.2126,0.7152,0.0722)); vec4 {v} = vec4(mix({v}_c, mix(vec3({v}_l), {v}_c, {sat}) * {val}, clamp({fac}, 0.0, 1.0)), 1.0);"
        );
        Some(Expr {
            code: v,
            ty: ValType::Vec4,
        })
    }

    fn emit_mix(&mut self, node: &StructView<'a>, out_name: &str) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let st = node
            .deref_struct_as("storage", "NodeShaderMix")
            .or_else(|| node.deref_struct("storage"));
        let data_type = st.as_ref().and_then(|s| s.get_int_any("data_type")).unwrap_or(2);
        let blend_type = st.as_ref().and_then(|s| s.get_int_any("blend_type")).unwrap_or(0);
        let clamp_factor = st.as_ref().and_then(|s| s.get_int_any("clamp_factor")).unwrap_or(1) != 0;
        let clamp_result = st.as_ref().and_then(|s| s.get_int_any("clamp_result")).unwrap_or(0) != 0;

        let fac_raw = self.eval_input_by_ident(node, &["Factor_Float", "Factor"], ValType::Float, "0.5").as_float();
        let fac = if clamp_factor {
            format!("clamp({fac_raw}, 0.0, 1.0)")
        } else {
            fac_raw
        };

        let v = self.next_var("mix");
        if data_type == 0 || out_name == "Result_Float" {
            let a = self.eval_input_by_ident(node, &["A_Float"], ValType::Float, "0.0").as_float();
            let b = self.eval_input_by_ident(node, &["B_Float"], ValType::Float, "0.0").as_float();
            let _ = writeln!(self.body, "  float {v} = mix({a}, {b}, {fac});");
            Some(Expr { code: v, ty: ValType::Float })
        } else if data_type == 1 || out_name == "Result_Vector" {
            let a = self.eval_input_by_ident(node, &["A_Vector"], ValType::Vec3, "vec3(0.0)").as_vec3();
            let b = self.eval_input_by_ident(node, &["B_Vector"], ValType::Vec3, "vec3(0.0)").as_vec3();
            let _ = writeln!(self.body, "  vec3 {v} = mix({a}, {b}, {fac});");
            Some(Expr { code: v, ty: ValType::Vec3 })
        } else {
            let a = self.eval_input_by_ident(node, &["A_Color"], ValType::Vec3, "vec3(0.5)").as_vec3();
            let b = self.eval_input_by_ident(node, &["B_Color"], ValType::Vec3, "vec3(0.5)").as_vec3();
            let expr = format!("bv_mix_color({blend_type}, {fac}, {a}, {b})");
            if clamp_result {
                let _ = writeln!(self.body, "  vec4 {v} = vec4(clamp({expr}, 0.0, 1.0), 1.0);");
            } else {
                let _ = writeln!(self.body, "  vec4 {v} = vec4({expr}, 1.0);");
            }
            Some(Expr { code: v, ty: ValType::Vec4 })
        }
    }

    fn emit_mix_rgb(&mut self, node: &StructView<'a>) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let blend_type = node.get_int_any("custom1").unwrap_or(0);
        let clamp_result = node.get_int_any("custom2").unwrap_or(0) != 0;
        let fac = self.eval_input_by_ident(node, &["Fac"], ValType::Float, "0.5").as_float();
        let a = self.eval_input_by_ident(node, &["Color1"], ValType::Vec3, "vec3(0.5)").as_vec3();
        let b = self.eval_input_by_ident(node, &["Color2"], ValType::Vec3, "vec3(0.5)").as_vec3();
        let v = self.next_var("mrgb");
        let expr = format!("bv_mix_color({blend_type}, clamp({fac}, 0.0, 1.0), {a}, {b})");
        if clamp_result {
            let _ = writeln!(self.body, "  vec4 {v} = vec4(clamp({expr}, 0.0, 1.0), 1.0);");
        } else {
            let _ = writeln!(self.body, "  vec4 {v} = vec4({expr}, 1.0);");
        }
        Some(Expr { code: v, ty: ValType::Vec4 })
    }

    fn emit_color_ramp(&mut self, node: &StructView<'a>, out_name: &str) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let fac = self.eval_input_by_ident(node, &["Fac"], ValType::Float, "0.5").as_float();
        let cb = node
            .deref_struct_as("storage", "ColorBand")
            .or_else(|| node.deref_struct("storage"));

        let mut stops: Vec<(f32, [f32; 4])> = Vec::new();
        let mut ipotype: i64 = 0; // 0=LINEAR, 1=EASE, 2=B_SPLINE, 3=CARDINAL, 4=CONSTANT
        if let Some(cb) = cb {
            let tot = cb.get_int_any("tot").unwrap_or(0).clamp(0, 32) as usize;
            ipotype = cb.get_int_any("ipotype").unwrap_or(0);
            if let Some(data_bytes) = cb.get_bytes("data") {
                let h = self.blend.header();
                // CBData layout: float r, g, b, a, pos; int cur (24 bytes)
                for i in 0..tot {
                    let off = i * 24;
                    if off + 20 <= data_bytes.len() {
                        let r = h.read_f32(&data_bytes[off..off + 4]);
                        let g = h.read_f32(&data_bytes[off + 4..off + 8]);
                        let b = h.read_f32(&data_bytes[off + 8..off + 12]);
                        let a = h.read_f32(&data_bytes[off + 12..off + 16]);
                        let pos = h.read_f32(&data_bytes[off + 16..off + 20]);
                        stops.push((pos, [r, g, b, a]));
                    }
                }
            }
        }
        if stops.is_empty() {
            stops.push((0.0, [0.0, 0.0, 0.0, 1.0]));
            stops.push((1.0, [1.0, 1.0, 1.0, 1.0]));
        }
        stops.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        let v = self.next_var("ramp");
        let fvar = format!("{v}_f");
        let _ = writeln!(self.body, "  float {fvar} = clamp({fac}, 0.0, 1.0);");
        let first = stops[0].1;
        let _ = writeln!(
            self.body,
            "  vec4 {v} = vec4({}, {}, {}, {});",
            fmt_f(first[0]),
            fmt_f(first[1]),
            fmt_f(first[2]),
            fmt_f(first[3])
        );
        for w in stops.windows(2) {
            let (p0, c0) = w[0];
            let (p1, c1) = w[1];
            let span = (p1 - p0).max(1e-5);
            if ipotype == 4 {
                // CONSTANT
                let _ = writeln!(
                    self.body,
                    "  if ({fvar} >= {}) {{ {v} = vec4({}, {}, {}, {}); }}",
                    fmt_f(p1),
                    fmt_f(c1[0]),
                    fmt_f(c1[1]),
                    fmt_f(c1[2]),
                    fmt_f(c1[3])
                );
            } else {
                let t_expr = if ipotype == 1 || ipotype == 2 || ipotype == 3 {
                    format!("smoothstep({}, {}, {fvar})", fmt_f(p0), fmt_f(p0 + span))
                } else {
                    format!("clamp(({fvar} - {}) / {}, 0.0, 1.0)", fmt_f(p0), fmt_f(span))
                };
                let _ = writeln!(
                    self.body,
                    "  if ({fvar} >= {}) {{ {v} = mix(vec4({},{},{},{}), vec4({},{},{},{}), {t_expr}); }}",
                    fmt_f(p0),
                    fmt_f(c0[0]), fmt_f(c0[1]), fmt_f(c0[2]), fmt_f(c0[3]),
                    fmt_f(c1[0]), fmt_f(c1[1]), fmt_f(c1[2]), fmt_f(c1[3]),
                );
            }
        }
        if out_name == "Alpha" {
            Some(Expr {
                code: format!("{v}.a"),
                ty: ValType::Float,
            })
        } else {
            Some(Expr {
                code: v,
                ty: ValType::Vec4,
            })
        }
    }

    fn emit_tex_noise(&mut self, node: &StructView<'a>, out_name: &str) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let vec = self.eval_linked_or_implicit(node, &["Vector"], ValType::Vec3, "vGeneratedPos").as_vec3();
        let scale = self.eval_input_by_ident(node, &["Scale"], ValType::Float, "5.0").as_float();
        let detail = self.eval_input_by_ident(node, &["Detail"], ValType::Float, "2.0").as_float();
        let rough = self.eval_input_by_ident(node, &["Roughness"], ValType::Float, "0.5").as_float();
        let lac = self.eval_input_by_ident(node, &["Lacunarity"], ValType::Float, "2.0").as_float();
        let dist = self.eval_input_by_ident(node, &["Distortion"], ValType::Float, "0.0").as_float();

        let v = self.next_var("noi");
        if out_name == "Color" {
            let _ = writeln!(
                self.body,
                "  vec4 {v} = vec4(bv_noise_col({vec}, {scale}, {detail}, {rough}, {lac}, {dist}), 1.0);"
            );
            Some(Expr { code: v, ty: ValType::Vec4 })
        } else {
            let _ = writeln!(
                self.body,
                "  float {v} = bv_noise_fac({vec}, {scale}, {detail}, {rough}, {lac}, {dist});"
            );
            Some(Expr { code: v, ty: ValType::Float })
        }
    }

    fn emit_tex_voronoi(&mut self, node: &StructView<'a>, out_name: &str) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let vec = self.eval_linked_or_implicit(node, &["Vector"], ValType::Vec3, "vGeneratedPos").as_vec3();
        let scale = self.eval_input_by_ident(node, &["Scale"], ValType::Float, "5.0").as_float();
        let rand = self.eval_input_by_ident(node, &["Randomness"], ValType::Float, "1.0").as_float();
        let metric = node
            .deref_struct_as("storage", "NodeTexVoronoi")
            .and_then(|s| s.get_int_any("distance"))
            .unwrap_or(0);

        let v = self.next_var("vor");
        let _ = writeln!(
            self.body,
            "  vec3 {v}_col; vec3 {v}_pos; float {v}_d = bv_voronoi({vec}, {scale}, clamp({rand}, 0.0, 1.0), {metric}, {v}_col, {v}_pos);"
        );
        match out_name {
            "Color" => Some(Expr {
                code: format!("vec4({v}_col, 1.0)"),
                ty: ValType::Vec4,
            }),
            "Position" => Some(Expr {
                code: format!("{v}_pos"),
                ty: ValType::Vec3,
            }),
            _ => Some(Expr {
                code: format!("{v}_d"),
                ty: ValType::Float,
            }),
        }
    }

    fn emit_tex_checker(&mut self, node: &StructView<'a>, out_name: &str) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let vec = self.eval_linked_or_implicit(node, &["Vector"], ValType::Vec3, "vGeneratedPos").as_vec3();
        let c1 = self.eval_input_by_ident(node, &["Color1"], ValType::Vec4, "vec4(0.8,0.8,0.8,1.0)").as_vec4();
        let c2 = self.eval_input_by_ident(node, &["Color2"], ValType::Vec4, "vec4(0.2,0.2,0.2,1.0)").as_vec4();
        let scale = self.eval_input_by_ident(node, &["Scale"], ValType::Float, "5.0").as_float();
        let v = self.next_var("chk");
        let _ = writeln!(
            self.body,
            "  vec3 {v}_p = floor(({vec}) * ({scale}) + 1e-4); float {v}_f = mod({v}_p.x + {v}_p.y + {v}_p.z, 2.0);"
        );
        if out_name == "Fac" {
            Some(Expr { code: format!("{v}_f"), ty: ValType::Float })
        } else {
            let _ = writeln!(self.body, "  vec4 {v} = mix({c1}, {c2}, {v}_f);");
            Some(Expr { code: v, ty: ValType::Vec4 })
        }
    }

    fn emit_tex_gradient(&mut self, node: &StructView<'a>, out_name: &str) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let vec = self.eval_linked_or_implicit(node, &["Vector"], ValType::Vec3, "vGeneratedPos").as_vec3();
        let v = self.next_var("grd");
        let _ = writeln!(self.body, "  float {v} = clamp(({vec}).x, 0.0, 1.0);");
        if out_name == "Color" {
            Some(Expr { code: format!("vec4(vec3({v}), 1.0)"), ty: ValType::Vec4 })
        } else {
            Some(Expr { code: v, ty: ValType::Float })
        }
    }

    fn emit_tex_image(&mut self, node: &StructView<'a>, out_name: &str) -> Option<Expr> {
        let img_bid = node.deref_block("id")?;
        let img_idx = (self.resolve_image)(img_bid)?;
        let slot = self.alloc_tex_slot(img_idx);
        let vec = self.eval_linked_or_implicit(node, &["Vector"], ValType::Vec3, "vec3(vUv, 0.0)");
        let v = self.next_var("tex");
        let _ = writeln!(
            self.body,
            "  vec4 {v} = bv_tex(uGTex{slot}, ({}).xy);",
            vec.as_vec3()
        );
        if out_name == "Alpha" {
            Some(Expr {
                code: format!("{v}.a"),
                ty: ValType::Float,
            })
        } else {
            Some(Expr {
                code: format!("vec4(bv_srgb_to_lin({v}.rgb), {v}.a)"),
                ty: ValType::Vec4,
            })
        }
    }

    fn emit_bump(&mut self, node: &StructView<'a>) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let strength = self.eval_input_by_ident(node, &["Strength"], ValType::Float, "1.0").as_float();
        let dist = self.eval_input_by_ident(node, &["Distance"], ValType::Float, "0.1").as_float();
        let height = self.eval_input_by_ident(node, &["Height"], ValType::Float, "0.0").as_float();
        let base_n = self.eval_linked_or_implicit(node, &["Normal"], ValType::Vec3, "s.normal").as_vec3();
        let invert = if node.get_int_any("custom1").unwrap_or(0) != 0 {
            "1.0"
        } else {
            "0.0"
        };
        let v = self.next_var("bmp");
        let _ = writeln!(
            self.body,
            "  vec3 {v} = bv_bump({base_n}, vWorldPos, {height}, clamp({strength}, 0.0, 1.0), {dist}, {invert});"
        );
        Some(Expr {
            code: v,
            ty: ValType::Vec3,
        })
    }

    fn emit_normal_map(&mut self, node: &StructView<'a>) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let strength = self.eval_input_by_ident(node, &["Strength"], ValType::Float, "1.0").as_float();
        let col = self.eval_input_by_ident(node, &["Color"], ValType::Vec3, "vec3(0.5,0.5,1.0)").as_vec3();
        let v = self.next_var("nrm");
        let _ = writeln!(
            self.body,
            "  vec3 {v} = bv_normal_map(s.normal, vWorldPos, vUv, {col}, max({strength}, 0.0));"
        );
        Some(Expr {
            code: v,
            ty: ValType::Vec3,
        })
    }

    fn emit_tex_wave(&mut self, node: &StructView<'a>, out_name: &str) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let vec = self.eval_linked_or_implicit(node, &["Vector"], ValType::Vec3, "vGeneratedPos").as_vec3();
        let scale = self.eval_input_by_ident(node, &["Scale"], ValType::Float, "5.0").as_float();
        let dist = self.eval_input_by_ident(node, &["Distortion"], ValType::Float, "0.0").as_float();
        let detail = self.eval_input_by_ident(node, &["Detail"], ValType::Float, "2.0").as_float();
        let phase = self.eval_input_by_ident(node, &["Phase Offset"], ValType::Float, "0.0").as_float();
        let wave_type = node
            .deref_struct_as("storage", "NodeTexWave")
            .and_then(|s| s.get_int_any("wave_type"))
            .unwrap_or(0);
        let v = self.next_var("wav");
        let _ = writeln!(
            self.body,
            "  float {v} = bv_wave({vec}, {scale}, {dist}, {detail}, {phase}, {wave_type});"
        );
        if out_name == "Color" {
            Some(Expr { code: format!("vec4(vec3({v}), 1.0)"), ty: ValType::Vec4 })
        } else {
            Some(Expr { code: v, ty: ValType::Float })
        }
    }

    fn emit_tex_brick(&mut self, node: &StructView<'a>, out_name: &str) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let vec = self.eval_linked_or_implicit(node, &["Vector"], ValType::Vec3, "vGeneratedPos").as_vec3();
        let c1 = self.eval_input_by_ident(node, &["Color1"], ValType::Vec3, "vec3(0.8,0.3,0.2)").as_vec3();
        let c2 = self.eval_input_by_ident(node, &["Color2"], ValType::Vec3, "vec3(0.5,0.2,0.15)").as_vec3();
        let mortar = self.eval_input_by_ident(node, &["Mortar"], ValType::Vec3, "vec3(0.15)").as_vec3();
        let scale = self.eval_input_by_ident(node, &["Scale"], ValType::Float, "5.0").as_float();
        let msize = self.eval_input_by_ident(node, &["Mortar Size"], ValType::Float, "0.02").as_float();
        let bw = self.eval_input_by_ident(node, &["Brick Width"], ValType::Float, "0.5").as_float();
        let rh = self.eval_input_by_ident(node, &["Row Height"], ValType::Float, "0.25").as_float();
        let v = self.next_var("brk");
        let _ = writeln!(
            self.body,
            "  float {v}_fac; vec3 {v}_col = bv_brick({vec}, {c1}, {c2}, {mortar}, {scale}, {msize}, {bw}, {rh}, {v}_fac);"
        );
        if out_name == "Fac" {
            Some(Expr { code: format!("{v}_fac"), ty: ValType::Float })
        } else {
            Some(Expr { code: format!("vec4({v}_col, 1.0)"), ty: ValType::Vec4 })
        }
    }

    fn emit_tex_white_noise(&mut self, node: &StructView<'a>, out_name: &str) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let vec = self.eval_linked_or_implicit(node, &["Vector"], ValType::Vec3, "vGeneratedPos").as_vec3();
        let v = self.next_var("wn");
        if out_name == "Color" {
            let _ = writeln!(self.body, "  vec4 {v} = vec4(bv_hash33({vec}), 1.0);");
            Some(Expr { code: v, ty: ValType::Vec4 })
        } else {
            let _ = writeln!(self.body, "  float {v} = bv_hash31({vec});");
            Some(Expr { code: v, ty: ValType::Float })
        }
    }

    fn emit_layer_weight(&mut self, node: &StructView<'a>, out_name: &str) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let blend = self.eval_input_by_ident(node, &["Blend"], ValType::Float, "0.5").as_float();
        let nrm = self.eval_linked_or_implicit(node, &["Normal"], ValType::Vec3, "s.normal").as_vec3();
        let v = self.next_var("lw");
        if out_name == "Facing" {
            let _ = writeln!(
                self.body,
                "  float {v} = 1.0 - pow(abs(dot(normalize({nrm}), normalize(uCameraPos - vWorldPos))), max(1.0 - clamp({blend}, 0.0, 0.999), 0.001));"
            );
        } else {
            // Fresnel
            let _ = writeln!(
                self.body,
                "  float {v}_b = clamp({blend}, 0.001, 0.999); float {v} = bv_fresnel(normalize({nrm}), normalize(uCameraPos - vWorldPos), 1.0 / (1.0 - {v}_b));"
            );
        }
        Some(Expr { code: v, ty: ValType::Float })
    }

    fn emit_fresnel(&mut self, node: &StructView<'a>) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let ior = self.eval_input_by_ident(node, &["IOR"], ValType::Float, "1.45").as_float();
        let nrm = self.eval_linked_or_implicit(node, &["Normal"], ValType::Vec3, "s.normal").as_vec3();
        let v = self.next_var("frs");
        let _ = writeln!(
            self.body,
            "  float {v} = bv_fresnel(normalize({nrm}), normalize(uCameraPos - vWorldPos), max({ior}, 1.0));"
        );
        Some(Expr { code: v, ty: ValType::Float })
    }

    fn emit_new_geometry(&mut self, out_name: &str) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        match out_name {
            "Position" => Some(Expr { code: "vWorldPos".to_string(), ty: ValType::Vec3 }),
            "Normal" | "True Normal" => Some(Expr { code: "normalize(vWorldNormal)".to_string(), ty: ValType::Vec3 }),
            "Incoming" => Some(Expr { code: "normalize(uCameraPos - vWorldPos)".to_string(), ty: ValType::Vec3 }),
            "Backfacing" => Some(Expr { code: "(gl_FrontFacing ? 0.0 : 1.0)".to_string(), ty: ValType::Float }),
            _ => Some(Expr { code: "vLocalPos".to_string(), ty: ValType::Vec3 }),
        }
    }

    fn emit_ao(&mut self, node: &StructView<'a>, out_name: &str) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let col = self.eval_input_by_ident(node, &["Color"], ValType::Vec3, "vec3(1.0)").as_vec3();
        let v = self.next_var("ao");
        let _ = writeln!(
            self.body,
            "  float {v}_f = clamp(0.65 + 0.35 * normalize(vWorldNormal).y, 0.25, 1.0);"
        );
        if out_name == "AO" {
            Some(Expr { code: format!("{v}_f"), ty: ValType::Float })
        } else {
            Some(Expr { code: format!("vec4(({col}) * {v}_f, 1.0)"), ty: ValType::Vec4 })
        }
    }

    fn emit_node_group(&mut self, node: &StructView<'a>, out_name: &str) -> Option<Expr> {
        // Basic single-level ShaderNodeGroup fallback: inspect the linked bNodeTree's GroupOutput
        let grp_tree = node.deref_struct("id")?;
        let mut g_nodes = HashMap::new();
        let mut out_bid = None;
        for (nbid, nview) in grp_tree.iter_listbase("nodes") {
            if nview.get_str("idname").as_deref() == Some("NodeGroupOutput") {
                out_bid = Some(nbid);
            }
            g_nodes.insert(nbid, nview);
        }
        let out_node = g_nodes.get(&out_bid?)?;
        for (_, sv) in out_node.iter_listbase("inputs") {
            let nm = sv.get_str("name").unwrap_or_default();
            if nm == out_name || out_name.is_empty() {
                if let Some(def) = read_socket_default(&sv, ValType::Vec4) {
                    self.has_non_trivial_nodes = true;
                    return Some(def);
                }
            }
        }
        None
    }

    fn emit_tex_magic(&mut self, node: &StructView<'a>, out_name: &str) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let vec_in = self.eval_linked_or_implicit(node, &["Vector"], ValType::Vec3, "vGeneratedPos");
        let scale = self.eval_input_by_ident(node, &["Scale"], ValType::Float, "5.0");
        let dist = self.eval_input_by_ident(node, &["Distortion"], ValType::Float, "1.0");
        let p = self.next_var("mgp");
        let x = self.next_var("mgx");
        let y = self.next_var("mgy");
        let z = self.next_var("mgz");
        let c = self.next_var("mgc");
        let _ = writeln!(self.body, "  vec3 {p} = ({}) * ({});", vec_in.as_vec3(), scale.as_float());
        let _ = writeln!(self.body, "  float {x} = sin(({p}.x + {p}.y + {p}.z) * 5.0);");
        let _ = writeln!(self.body, "  float {y} = cos((-{p}.x + {p}.y - {p}.z) * 5.0);");
        let _ = writeln!(self.body, "  float {z} = -cos((-{p}.x - {p}.y + {p}.z) * 5.0);");
        let _ = writeln!(self.body, "  float {x}2 = -cos({x} - {y} + {z}) * ({});", dist.as_float());
        let _ = writeln!(self.body, "  float {y}2 = cos({x} + {y} - {z}) * ({});", dist.as_float());
        let _ = writeln!(self.body, "  float {z}2 = sin(-{x} - {y} - {z}) * ({});", dist.as_float());
        let _ = writeln!(
            self.body,
            "  vec4 {c} = vec4(clamp(vec3(0.5 - 0.5 * sin({x}2), 0.5 - 0.5 * cos({y}2), 0.5 - 0.5 * sin({z}2)), 0.0, 1.0), 1.0);"
        );
        if out_name == "Fac" {
            Some(Expr {
                code: format!("dot({c}.rgb, vec3(0.3333))"),
                ty: ValType::Float,
            })
        } else {
            Some(Expr {
                code: c,
                ty: ValType::Vec4,
            })
        }
    }

    fn emit_tex_sky(&mut self, node: &StructView<'a>) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let dir = self.eval_linked_or_implicit(node, &["Vector"], ValType::Vec3, "s.normal");
        let v = self.next_var("sky");
        let _ = writeln!(
            self.body,
            "  vec3 {v}_d = normalize({});",
            dir.as_vec3()
        );
        let _ = writeln!(
            self.body,
            "  float {v}_h = clamp({v}_d.y * 0.5 + 0.5, 0.0, 1.0);"
        );
        let _ = writeln!(
            self.body,
            "  vec4 {v} = vec4(mix(vec3(0.75, 0.82, 0.90), vec3(0.16, 0.36, 0.78), pow({v}_h, 0.65)), 1.0);"
        );
        Some(Expr {
            code: v,
            ty: ValType::Vec4,
        })
    }

    fn emit_light_path(&mut self, out_name: &str) -> Option<Expr> {
        self.has_non_trivial_nodes = true;
        let code = match out_name {
            "Is Camera Ray" => "1.0".to_string(),
            "Ray Length" => "length(uCameraPos - vWorldPos)".to_string(),
            _ => "0.0".to_string(),
        };
        Some(Expr {
            code,
            ty: ValType::Float,
        })
    }

    /// Recursively emits a surface BSDF node (including `MixShader` and `AddShader`) into
    /// a GLSL `BVSurface` variable named `dst`.
    fn emit_bsdf_into(&mut self, node_bid: BlockId, dst: &str, depth: usize) {
        if depth > 6 {
            return;
        }
        let Some(&nview) = self.nodes.get(&node_bid) else {
            return;
        };
        let idname = nview.get_str("idname").unwrap_or_default();
        self.visited_nodes.insert(node_bid);

        match idname.as_str() {
            "ShaderNodeMixShader" => {
                let fac = self.eval_input_at(&nview, 0, ValType::Float, "0.5").as_float();
                let s1_var = self.next_var("bsdfA");
                let s2_var = self.next_var("bsdfB");
                let _ = writeln!(self.body, "  BVSurface {s1_var} = {dst};");
                let _ = writeln!(self.body, "  BVSurface {s2_var} = {dst};");
                if let Some((sbid, sv)) = nview.iter_listbase("inputs").nth(1) {
                    if let Some((src, _)) = self.find_socket_source(sbid, &sv) {
                        self.emit_bsdf_into(src, &s1_var, depth + 1);
                    }
                }
                if let Some((sbid, sv)) = nview.iter_listbase("inputs").nth(2) {
                    if let Some((src, _)) = self.find_socket_source(sbid, &sv) {
                        self.emit_bsdf_into(src, &s2_var, depth + 1);
                    }
                }
                let f = self.next_var("mxf");
                let _ = writeln!(self.body, "  float {f} = clamp({fac}, 0.0, 1.0);");
                let _ = writeln!(self.body, "  {dst}.baseColor = mix({s1_var}.baseColor, {s2_var}.baseColor, {f});");
                let _ = writeln!(self.body, "  {dst}.metallic = mix({s1_var}.metallic, {s2_var}.metallic, {f});");
                let _ = writeln!(self.body, "  {dst}.roughness = mix({s1_var}.roughness, {s2_var}.roughness, {f});");
                let _ = writeln!(self.body, "  {dst}.emissive = mix({s1_var}.emissive, {s2_var}.emissive, {f});");
                let _ = writeln!(self.body, "  {dst}.alpha = mix({s1_var}.alpha, {s2_var}.alpha, {f});");
                let _ = writeln!(self.body, "  {dst}.baseColor.a = {dst}.alpha;");
                let _ = writeln!(self.body, "  {dst}.coatWeight = mix({s1_var}.coatWeight, {s2_var}.coatWeight, {f});");
                let _ = writeln!(self.body, "  {dst}.coatRoughness = mix({s1_var}.coatRoughness, {s2_var}.coatRoughness, {f});");
                let _ = writeln!(self.body, "  {dst}.transmission = mix({s1_var}.transmission, {s2_var}.transmission, {f});");
                let _ = writeln!(self.body, "  {dst}.ior = mix({s1_var}.ior, {s2_var}.ior, {f});");
                let _ = writeln!(self.body, "  {dst}.subsurfaceWeight = mix({s1_var}.subsurfaceWeight, {s2_var}.subsurfaceWeight, {f});");
                let _ = writeln!(self.body, "  {dst}.sheenWeight = mix({s1_var}.sheenWeight, {s2_var}.sheenWeight, {f});");
                let _ = writeln!(self.body, "  {dst}.normal = normalize(mix({s1_var}.normal, {s2_var}.normal, {f}));");
            }
            "ShaderNodeAddShader" => {
                let s1_var = self.next_var("addA");
                let s2_var = self.next_var("addB");
                let _ = writeln!(self.body, "  BVSurface {s1_var} = {dst};");
                let _ = writeln!(self.body, "  BVSurface {s2_var} = {dst};");
                if let Some((sbid, sv)) = nview.iter_listbase("inputs").next() {
                    if let Some((src, _)) = self.find_socket_source(sbid, &sv) {
                        self.emit_bsdf_into(src, &s1_var, depth + 1);
                    }
                }
                if let Some((sbid, sv)) = nview.iter_listbase("inputs").nth(1) {
                    if let Some((src, _)) = self.find_socket_source(sbid, &sv) {
                        self.emit_bsdf_into(src, &s2_var, depth + 1);
                    }
                }
                let _ = writeln!(self.body, "  {dst}.baseColor = vec4(clamp({s1_var}.baseColor.rgb + {s2_var}.baseColor.rgb, 0.0, 2.0), clamp(max({s1_var}.alpha, {s2_var}.alpha), 0.0, 1.0));");
                let _ = writeln!(self.body, "  {dst}.emissive = {s1_var}.emissive + {s2_var}.emissive;");
                let _ = writeln!(self.body, "  {dst}.metallic = max({s1_var}.metallic, {s2_var}.metallic);");
                let _ = writeln!(self.body, "  {dst}.roughness = min({s1_var}.roughness, {s2_var}.roughness);");
                let _ = writeln!(self.body, "  {dst}.subsurfaceWeight = max({s1_var}.subsurfaceWeight, {s2_var}.subsurfaceWeight);");
                let _ = writeln!(self.body, "  {dst}.sheenWeight = max({s1_var}.sheenWeight, {s2_var}.sheenWeight);");
                let _ = writeln!(self.body, "  {dst}.alpha = {dst}.baseColor.a;");
            }
            "ShaderNodeSubsurfaceScattering" => {
                let col = self.eval_input_by_ident(&nview, &["Color"], ValType::Vec4, "vec4(0.85,0.65,0.55,1.0)").as_vec4();
                let sc = self.eval_input_by_ident(&nview, &["Scale"], ValType::Float, "0.1").as_float();
                let nrm = self.eval_linked_or_implicit(&nview, &["Normal"], ValType::Vec3, &format!("{dst}.normal")).as_vec3();
                let _ = writeln!(self.body, "  {dst}.baseColor = {col};");
                let _ = writeln!(self.body, "  {dst}.subsurfaceWeight = 1.0;");
                let _ = writeln!(self.body, "  {dst}.subsurfaceScale = clamp({sc}, 0.0, 5.0);");
                let _ = writeln!(self.body, "  {dst}.metallic = 0.0;");
                let _ = writeln!(self.body, "  {dst}.roughness = 0.45;");
                let _ = writeln!(self.body, "  {dst}.normal = normalize({nrm});");
            }
            "ShaderNodeBsdfSheen" | "ShaderNodeBsdfVelvet" => {
                let col = self.eval_input_by_ident(&nview, &["Color"], ValType::Vec4, "vec4(0.8,0.8,0.8,1.0)").as_vec4();
                let rough = self.eval_input_by_ident(&nview, &["Roughness"], ValType::Float, "0.6").as_float();
                let _ = writeln!(self.body, "  {dst}.baseColor = {col};");
                let _ = writeln!(self.body, "  {dst}.sheenWeight = 1.0;");
                let _ = writeln!(self.body, "  {dst}.roughness = clamp({rough}, 0.04, 1.0);");
            }
            "ShaderNodeBsdfGlass" => {
                self.is_transparent = true;
                let col = self.eval_input_by_ident(&nview, &["Color"], ValType::Vec4, "vec4(0.95,0.98,1.0,1.0)").as_vec4();
                let rough = self.eval_input_by_ident(&nview, &["Roughness"], ValType::Float, "0.05").as_float();
                let ior = self.eval_input_by_ident(&nview, &["IOR"], ValType::Float, "1.45").as_float();
                let nrm = self.eval_linked_or_implicit(&nview, &["Normal"], ValType::Vec3, &format!("{dst}.normal")).as_vec3();
                let _ = writeln!(self.body, "  {dst}.baseColor = {col};");
                let _ = writeln!(self.body, "  {dst}.metallic = 0.0;");
                let _ = writeln!(self.body, "  {dst}.roughness = clamp({rough}, 0.02, 1.0);");
                let _ = writeln!(self.body, "  {dst}.ior = max({ior}, 1.0);");
                let _ = writeln!(self.body, "  {dst}.transmission = 1.0;");
                let _ = writeln!(self.body, "  {dst}.alpha = 0.28;");
                let _ = writeln!(self.body, "  {dst}.baseColor.a = 0.28;");
                let _ = writeln!(self.body, "  {dst}.normal = normalize({nrm});");
            }
            "ShaderNodeBsdfGlossy" | "ShaderNodeBsdfAnisotropic" => {
                let col = self.eval_input_by_ident(&nview, &["Color"], ValType::Vec4, "vec4(0.9,0.9,0.9,1.0)").as_vec4();
                let rough = self.eval_input_by_ident(&nview, &["Roughness"], ValType::Float, "0.15").as_float();
                let nrm = self.eval_linked_or_implicit(&nview, &["Normal"], ValType::Vec3, &format!("{dst}.normal")).as_vec3();
                let _ = writeln!(self.body, "  {dst}.baseColor = {col};");
                let _ = writeln!(self.body, "  {dst}.metallic = 1.0;");
                let _ = writeln!(self.body, "  {dst}.roughness = clamp({rough}, 0.03, 1.0);");
                let _ = writeln!(self.body, "  {dst}.transmission = 0.0;");
                let _ = writeln!(self.body, "  {dst}.alpha = 1.0;");
                let _ = writeln!(self.body, "  {dst}.baseColor.a = 1.0;");
                let _ = writeln!(self.body, "  {dst}.normal = normalize({nrm});");
            }
            "ShaderNodeBsdfTransparent" => {
                self.is_transparent = true;
                let col = self.eval_input_by_ident(&nview, &["Color"], ValType::Vec4, "vec4(1.0)").as_vec4();
                let _ = writeln!(self.body, "  {dst}.baseColor = vec4(({col}).rgb, 0.0);");
                let _ = writeln!(self.body, "  {dst}.alpha = 0.0;");
                let _ = writeln!(self.body, "  {dst}.transmission = 1.0;");
            }
            "ShaderNodeBsdfTranslucent" => {
                self.is_transparent = true;
                let col = self.eval_input_by_ident(&nview, &["Color"], ValType::Vec4, "vec4(0.8,0.8,0.8,1.0)").as_vec4();
                let _ = writeln!(self.body, "  {dst}.baseColor = vec4(({col}).rgb, 0.65);");
                let _ = writeln!(self.body, "  {dst}.roughness = 0.7;");
                let _ = writeln!(self.body, "  {dst}.transmission = 0.45;");
                let _ = writeln!(self.body, "  {dst}.alpha = 0.65;");
            }
            "ShaderNodeBsdfDiffuse" => {
                let col = self.eval_input_by_ident(&nview, &["Color"], ValType::Vec4, "vec4(0.8,0.8,0.8,1.0)").as_vec4();
                let rough = self.eval_input_by_ident(&nview, &["Roughness"], ValType::Float, "0.8").as_float();
                let _ = writeln!(self.body, "  {dst}.baseColor = {col};");
                let _ = writeln!(self.body, "  {dst}.metallic = 0.0;");
                let _ = writeln!(self.body, "  {dst}.roughness = clamp({rough}, 0.04, 1.0);");
                let _ = writeln!(self.body, "  {dst}.alpha = 1.0;");
            }
            "ShaderNodeEmission" => {
                let col = self.eval_input_by_ident(&nview, &["Color"], ValType::Vec3, "vec3(1.0)").as_vec3();
                let st = self.eval_input_by_ident(&nview, &["Strength"], ValType::Float, "1.0").as_float();
                let _ = writeln!(self.body, "  {dst}.emissive = ({col}) * max({st}, 0.0);");
                let _ = writeln!(self.body, "  {dst}.baseColor = vec4(0.0, 0.0, 0.0, 1.0);");
                let _ = writeln!(self.body, "  {dst}.alpha = 1.0;");
            }
            "ShaderNodeBsdfPrincipled" => {
                let col = self.eval_input_by_ident(&nview, &["Base Color"], ValType::Vec4, "vec4(0.8,0.8,0.8,1.0)").as_vec4();
                let met = self.eval_input_by_ident(&nview, &["Metallic"], ValType::Float, "0.0").as_float();
                let rough = self.eval_input_by_ident(&nview, &["Roughness"], ValType::Float, "0.5").as_float();
                let alpha = self.eval_input_by_ident(&nview, &["Alpha"], ValType::Float, "1.0").as_float();
                let _ = writeln!(self.body, "  {dst}.baseColor = {col};");
                let _ = writeln!(self.body, "  {dst}.metallic = clamp({met}, 0.0, 1.0);");
                let _ = writeln!(self.body, "  {dst}.roughness = clamp({rough}, 0.04, 1.0);");
                let _ = writeln!(self.body, "  {dst}.alpha = clamp({alpha}, 0.0, 1.0);");
                let _ = writeln!(self.body, "  {dst}.baseColor.a = {dst}.alpha;");
            }
            other => {
                self.record_unsupported(other);
            }
        }
    }
}

fn read_socket_default(sview: &StructView<'_>, ty: ValType) -> Option<Expr> {
    match ty {
        ValType::Float => {
            let v = read_socket_float(sview)?;
            Some(Expr {
                code: fmt_f(v),
                ty: ValType::Float,
            })
        }
        ValType::Vec3 => {
            if let Some(v) = read_socket_vec3(sview) {
                return Some(Expr {
                    code: format!("vec3({}, {}, {})", fmt_f(v[0]), fmt_f(v[1]), fmt_f(v[2])),
                    ty: ValType::Vec3,
                });
            }
            if let Some(c) = read_socket_rgba(sview) {
                return Some(Expr {
                    code: format!("vec3({}, {}, {})", fmt_f(c[0]), fmt_f(c[1]), fmt_f(c[2])),
                    ty: ValType::Vec3,
                });
            }
            None
        }
        ValType::Vec4 => {
            if let Some(c) = read_socket_rgba(sview) {
                return Some(Expr {
                    code: format!(
                        "vec4({}, {}, {}, {})",
                        fmt_f(c[0]),
                        fmt_f(c[1]),
                        fmt_f(c[2]),
                        fmt_f(c[3])
                    ),
                    ty: ValType::Vec4,
                });
            }
            if let Some(v) = read_socket_vec3(sview) {
                return Some(Expr {
                    code: format!(
                        "vec4({}, {}, {}, 1.0)",
                        fmt_f(v[0]),
                        fmt_f(v[1]),
                        fmt_f(v[2])
                    ),
                    ty: ValType::Vec4,
                });
            }
            None
        }
    }
}

fn read_socket_float(sview: &StructView<'_>) -> Option<f32> {
    let dv = sview
        .deref_struct("default_value")
        .or_else(|| sview.deref_struct_as("default_value", "bNodeSocketValueFloat"))?;
    let v = dv.get_f32("value")?;
    Some(if v.is_finite() { v } else { 0.0 })
}

fn read_socket_float_by_name(node: &StructView<'_>, name: &str) -> Option<f32> {
    for (_, sview) in node.iter_listbase("inputs") {
        if sview.get_str("name").as_deref() == Some(name) {
            return read_socket_float(&sview);
        }
    }
    None
}

fn read_socket_vec3(sview: &StructView<'_>) -> Option<[f32; 3]> {
    let dv = sview
        .deref_struct("default_value")
        .or_else(|| sview.deref_struct_as("default_value", "bNodeSocketValueVector"))?;
    let v = dv.get_f32_array::<3>("value")?;
    Some([
        if v[0].is_finite() { v[0] } else { 0.0 },
        if v[1].is_finite() { v[1] } else { 0.0 },
        if v[2].is_finite() { v[2] } else { 0.0 },
    ])
}

fn read_socket_rgba(sview: &StructView<'_>) -> Option<[f32; 4]> {
    let dv = sview
        .deref_struct("default_value")
        .or_else(|| sview.deref_struct_as("default_value", "bNodeSocketValueRGBA"))?;
    let v = dv.get_f32_array::<4>("value")?;
    Some([
        if v[0].is_finite() { v[0] } else { 0.0 },
        if v[1].is_finite() { v[1] } else { 0.0 },
        if v[2].is_finite() { v[2] } else { 0.0 },
        if v[3].is_finite() { v[3] } else { 1.0 },
    ])
}

fn fmt_f(v: f32) -> String {
    let v = if v.is_finite() { v } else { 0.0 };
    let s = format!("{:.5}", v);
    let trimmed = s.trim_end_matches('0');
    if trimmed.ends_with('.') {
        format!("{trimmed}0")
    } else {
        trimmed.to_string()
    }
}
