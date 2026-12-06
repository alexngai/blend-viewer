//! Clean-room Geometry Nodes (`bNodeTree`) DAG compiler and baked Physics `PointCache`
//! (`PTCacheMem`) extractor for Cloth / SoftBody modifiers.

use std::collections::{HashMap, HashSet};

use blend_dna::{BlendFile, BlockId, StructView};

use crate::ir::{GeoNodeOp, PointCacheFrame};

fn finite(v: f32, default: f32) -> f32 {
    if v.is_finite() { v } else { default }
}

/// Compiles a Geometry Nodes `bNodeTree` (`NodesModifierData.node_group`) into a flat
/// `Vec<GeoNodeOp>` DAG + root output index.
///
/// Returns `None` if the tree is empty, has no connected `NodeGroupOutput`, or contains
/// an unsupported Geometry Node (preserving Graceful Modifier Stack Stop!).
pub fn extract_geometry_nodes(
    blend: &BlendFile<'_>,
    ntree_bid: BlockId,
    mat_resolver: &mut dyn FnMut(BlockId) -> usize,
) -> Option<(Vec<GeoNodeOp>, usize)> {
    let ntree = blend.block_view(ntree_bid)?;

    // Collect all nodes and links in the tree
    let mut nodes: HashMap<BlockId, String> = HashMap::new();
    let mut output_bid: Option<BlockId> = None;
    for (nbid, nview) in ntree.iter_listbase("nodes") {
        let idname = nview.get_str("idname").unwrap_or_default();
        if idname == "NodeGroupOutput" {
            output_bid = Some(nbid);
        }
        nodes.insert(nbid, idname);
    }
    let out_bid = output_bid?;

    // Map (to_node_bid, to_socket_bid) -> Vec<from_node_bid> (multi-input sockets like JoinGeometry!)
    let mut links_by_sock: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    for (_lbid, lview) in ntree.iter_listbase("links") {
        let flag = lview.get_int_any("flag").unwrap_or(0);
        // NODE_LINK_MUTED = 1 << 4
        if (flag & 16) != 0 {
            continue;
        }
        let Some(from_node) = lview.deref_block("fromnode") else { continue };
        let Some(to_sock) = lview.deref_block("tosock") else { continue };
        links_by_sock.entry(to_sock).or_default().push(from_node);
    }

    // Find first connected input socket on NodeGroupOutput
    let out_view = blend.block_view(out_bid)?;
    let mut root_src: Option<BlockId> = None;
    for (sbid, _sv) in out_view.iter_listbase("inputs") {
        if let Some(srcs) = links_by_sock.get(&sbid) {
            if let Some(&first) = srcs.first() {
                root_src = Some(first);
                break;
            }
        }
    }
    let root_node_bid = root_src?;

    let mut compiler = GnCompiler {
        blend,
        nodes,
        links_by_sock,
        mat_resolver,
        ops: Vec::new(),
        compiled: HashMap::new(),
        visiting: HashSet::new(),
    };
    let root_op = compiler.compile_node(root_node_bid)?;
    Some((compiler.ops, root_op))
}

struct GnCompiler<'a, 'b> {
    blend: &'a BlendFile<'a>,
    nodes: HashMap<BlockId, String>,
    links_by_sock: HashMap<BlockId, Vec<BlockId>>,
    mat_resolver: &'b mut dyn FnMut(BlockId) -> usize,
    ops: Vec<GeoNodeOp>,
    compiled: HashMap<BlockId, usize>,
    visiting: HashSet<BlockId>,
}

impl<'a, 'b> GnCompiler<'a, 'b> {
    fn push_op(&mut self, bid: BlockId, op: GeoNodeOp) -> usize {
        let idx = self.ops.len();
        self.ops.push(op);
        self.compiled.insert(bid, idx);
        idx
    }

    fn find_input_socket(&self, nview: &StructView<'_>, names: &[&str]) -> Option<BlockId> {
        for (sbid, sv) in nview.iter_listbase("inputs") {
            let sname = sv.get_str("name").unwrap_or_default();
            let ident = sv.get_str("identifier").unwrap_or_default();
            if names.iter().any(|&n| sname == n || ident == n) {
                return Some(sbid);
            }
        }
        None
    }

    fn linked_node(&self, nview: &StructView<'_>, names: &[&str]) -> Option<BlockId> {
        let sbid = self.find_input_socket(nview, names)?;
        self.links_by_sock.get(&sbid)?.first().copied()
    }

    fn linked_nodes(&self, nview: &StructView<'_>, names: &[&str]) -> Vec<BlockId> {
        let Some(sbid) = self.find_input_socket(nview, names) else {
            return Vec::new();
        };
        self.links_by_sock.get(&sbid).cloned().unwrap_or_default()
    }

    fn read_float(&self, nview: &StructView<'_>, names: &[&str], default: f32) -> f32 {
        let Some(sbid) = self.find_input_socket(nview, names) else { return default };
        let Some(sv) = self.blend.block_view(sbid) else { return default };
        let Some(dv_bid) = sv.deref_block("default_value") else { return default };
        let Some(dv) = self
            .blend
            .block_view_as(dv_bid, "bNodeSocketValueFloat", 0)
            .or_else(|| self.blend.block_view(dv_bid))
        else {
            return default;
        };
        finite(dv.get_f32("value").unwrap_or(default), default)
    }

    fn read_int(&self, nview: &StructView<'_>, names: &[&str], default: i32) -> i32 {
        let Some(sbid) = self.find_input_socket(nview, names) else { return default };
        let Some(sv) = self.blend.block_view(sbid) else { return default };
        let Some(dv_bid) = sv.deref_block("default_value") else { return default };
        let Some(dv) = self
            .blend
            .block_view_as(dv_bid, "bNodeSocketValueInt", 0)
            .or_else(|| self.blend.block_view(dv_bid))
        else {
            return default;
        };
        dv.get_int_any("value").unwrap_or(default as i64) as i32
    }

    fn read_bool(&self, nview: &StructView<'_>, names: &[&str], default: bool) -> bool {
        let Some(sbid) = self.find_input_socket(nview, names) else { return default };
        let Some(sv) = self.blend.block_view(sbid) else { return default };
        let Some(dv_bid) = sv.deref_block("default_value") else { return default };
        let Some(dv) = self
            .blend
            .block_view_as(dv_bid, "bNodeSocketValueBoolean", 0)
            .or_else(|| self.blend.block_view(dv_bid))
        else {
            return default;
        };
        dv.get_int_any("value").map(|v| v != 0).unwrap_or(default)
    }

    fn read_vec3(&self, nview: &StructView<'_>, names: &[&str], default: [f32; 3]) -> [f32; 3] {
        let Some(sbid) = self.find_input_socket(nview, names) else { return default };
        let Some(sv) = self.blend.block_view(sbid) else { return default };
        let Some(dv_bid) = sv.deref_block("default_value") else { return default };
        let Some(dv) = self
            .blend
            .block_view_as(dv_bid, "bNodeSocketValueVector", 0)
            .or_else(|| self.blend.block_view(dv_bid))
        else {
            return default;
        };
        let arr = dv.get_f32_array::<3>("value").unwrap_or(default);
        [
            finite(arr[0], default[0]),
            finite(arr[1], default[1]),
            finite(arr[2], default[2]),
        ]
    }

    fn read_material(&mut self, nview: &StructView<'_>, names: &[&str]) -> Option<usize> {
        let sbid = self.find_input_socket(nview, names)?;
        let sv = self.blend.block_view(sbid)?;
        let dv_bid = sv.deref_block("default_value")?;
        let dv = self
            .blend
            .block_view_as(dv_bid, "bNodeSocketValueMaterial", 0)
            .or_else(|| self.blend.block_view(dv_bid))?;
        let mat_bid = dv.deref_block("value")?;
        Some((self.mat_resolver)(mat_bid))
    }

    fn compile_node(&mut self, bid: BlockId) -> Option<usize> {
        if let Some(&idx) = self.compiled.get(&bid) {
            return Some(idx);
        }
        // `visiting` holds the current recursion path: cap its depth so a long node chain
        // can't overflow the WASM stack.
        if self.visiting.len() >= 64 || !self.visiting.insert(bid) {
            return None; // Depth / cycle guard
        }
        let idname = self.nodes.get(&bid)?.clone();
        let nview = self.blend.block_view(bid)?;

        let res = match idname.as_str() {
            "NodeGroupInput" => Some(self.push_op(bid, GeoNodeOp::GroupInput)),
            "GeometryNodeMeshCube" => {
                let size = self.read_vec3(&nview, &["Size"], [1.0, 1.0, 1.0]);
                let vx = self.read_int(&nview, &["Vertices X"], 2).clamp(2, 16) as usize;
                let vy = self.read_int(&nview, &["Vertices Y"], 2).clamp(2, 16) as usize;
                let vz = self.read_int(&nview, &["Vertices Z"], 2).clamp(2, 16) as usize;
                Some(self.push_op(
                    bid,
                    GeoNodeOp::MeshCube {
                        size,
                        verts_x: vx,
                        verts_y: vy,
                        verts_z: vz,
                    },
                ))
            }
            "GeometryNodeMeshUVSphere" => {
                let segments = self.read_int(&nview, &["Segments"], 16).clamp(3, 64) as usize;
                let rings = self.read_int(&nview, &["Rings"], 8).clamp(2, 32) as usize;
                let radius = self.read_float(&nview, &["Radius"], 1.0).max(1e-4);
                Some(self.push_op(bid, GeoNodeOp::MeshUvSphere { segments, rings, radius }))
            }
            "GeometryNodeMeshIcoSphere" => {
                let radius = self.read_float(&nview, &["Radius"], 1.0).max(1e-4);
                let subdivisions = self.read_int(&nview, &["Subdivisions"], 1).clamp(1, 4) as u8;
                Some(self.push_op(bid, GeoNodeOp::MeshIcoSphere { radius, subdivisions }))
            }
            "GeometryNodeMeshCone" => {
                let vertices = self.read_int(&nview, &["Vertices"], 16).clamp(3, 64) as usize;
                let radius_top = self.read_float(&nview, &["Radius Top"], 0.0).max(0.0);
                let radius_bottom = self.read_float(&nview, &["Radius Bottom"], 1.0).max(0.0);
                let depth = self.read_float(&nview, &["Depth"], 2.0).max(1e-4);
                Some(self.push_op(
                    bid,
                    GeoNodeOp::MeshCone {
                        vertices,
                        radius_top,
                        radius_bottom,
                        depth,
                    },
                ))
            }
            "GeometryNodeMeshCylinder" => {
                let vertices = self.read_int(&nview, &["Vertices"], 16).clamp(3, 64) as usize;
                let radius = self.read_float(&nview, &["Radius"], 1.0).max(1e-4);
                let depth = self.read_float(&nview, &["Depth"], 2.0).max(1e-4);
                Some(self.push_op(bid, GeoNodeOp::MeshCylinder { vertices, radius, depth }))
            }
            "GeometryNodeMeshGrid" => {
                let size_x = self.read_float(&nview, &["Size X"], 1.0).max(1e-4);
                let size_y = self.read_float(&nview, &["Size Y"], 1.0).max(1e-4);
                let verts_x = self.read_int(&nview, &["Vertices X"], 3).clamp(2, 64) as usize;
                let verts_y = self.read_int(&nview, &["Vertices Y"], 3).clamp(2, 64) as usize;
                Some(self.push_op(
                    bid,
                    GeoNodeOp::MeshGrid {
                        size_x,
                        size_y,
                        verts_x,
                        verts_y,
                    },
                ))
            }
            "GeometryNodeTransform" => {
                let src = self.linked_node(&nview, &["Geometry"])?;
                let input = self.compile_node(src)?;
                let translation = self.read_vec3(&nview, &["Translation"], [0.0, 0.0, 0.0]);
                let rotation = self.read_vec3(&nview, &["Rotation"], [0.0, 0.0, 0.0]);
                let scale = self.read_vec3(&nview, &["Scale"], [1.0, 1.0, 1.0]);
                Some(self.push_op(
                    bid,
                    GeoNodeOp::Transform {
                        input,
                        translation,
                        rotation,
                        scale,
                    },
                ))
            }
            "GeometryNodeJoinGeometry" => {
                let srcs = self.linked_nodes(&nview, &["Geometry"]);
                if srcs.is_empty() {
                    return None;
                }
                let mut inputs = Vec::with_capacity(srcs.len());
                for s in srcs {
                    inputs.push(self.compile_node(s)?);
                }
                Some(self.push_op(bid, GeoNodeOp::JoinGeometry { inputs }))
            }
            "GeometryNodeSubdivisionSurface" => {
                let src = self.linked_node(&nview, &["Mesh", "Geometry"])?;
                let input = self.compile_node(src)?;
                let level = self.read_int(&nview, &["Level"], 1).clamp(0, 4) as u8;
                Some(self.push_op(bid, GeoNodeOp::SubdivisionSurface { input, level }))
            }
            "GeometryNodeSetShadeSmooth" => {
                let src = self.linked_node(&nview, &["Geometry"])?;
                let input = self.compile_node(src)?;
                let smooth = self.read_bool(&nview, &["Shade Smooth"], true);
                Some(self.push_op(bid, GeoNodeOp::SetShadeSmooth { input, smooth }))
            }
            "GeometryNodeSetMaterial" => {
                let src = self.linked_node(&nview, &["Geometry"])?;
                let input = self.compile_node(src)?;
                let material_index = self.read_material(&nview, &["Material"]);
                Some(self.push_op(bid, GeoNodeOp::SetMaterial { input, material_index }))
            }
            "GeometryNodeSetPosition" => {
                let src = self.linked_node(&nview, &["Geometry"])?;
                let input = self.compile_node(src)?;
                let offset = self.read_vec3(&nview, &["Offset"], [0.0, 0.0, 0.0]);
                Some(self.push_op(bid, GeoNodeOp::SetPosition { input, offset }))
            }
            "GeometryNodeExtrudeMesh" => {
                let src = self.linked_node(&nview, &["Mesh", "Geometry"])?;
                let input = self.compile_node(src)?;
                let offset_scale = self.read_float(&nview, &["Offset Scale"], 0.25);
                Some(self.push_op(bid, GeoNodeOp::ExtrudeMesh { input, offset_scale }))
            }
            "GeometryNodeMeshToPoints" => {
                let src = self.linked_node(&nview, &["Mesh", "Geometry"])?;
                let input = self.compile_node(src)?;
                Some(self.push_op(bid, GeoNodeOp::MeshToPoints { input }))
            }
            "GeometryNodeDistributePointsOnFaces" => {
                let src = self.linked_node(&nview, &["Mesh", "Geometry"])?;
                let input = self.compile_node(src)?;
                let density = self.read_float(&nview, &["Density"], 2.0).clamp(0.0, 500.0);
                let seed = self.read_int(&nview, &["Seed"], 0);
                Some(self.push_op(bid, GeoNodeOp::DistributePointsOnFaces { input, density, seed }))
            }
            "GeometryNodeInstanceOnPoints" => {
                let psrc = self.linked_node(&nview, &["Points"])?;
                let isrc = self.linked_node(&nview, &["Instance"])?;
                let points = self.compile_node(psrc)?;
                let instance = self.compile_node(isrc)?;
                let rotation = self.read_vec3(&nview, &["Rotation"], [0.0, 0.0, 0.0]);
                let scale = self.read_vec3(&nview, &["Scale"], [1.0, 1.0, 1.0]);
                Some(self.push_op(
                    bid,
                    GeoNodeOp::InstanceOnPoints {
                        points,
                        instance,
                        rotation,
                        scale,
                    },
                ))
            }
            "GeometryNodeRealizeInstances" => {
                let src = self.linked_node(&nview, &["Geometry"])?;
                self.compile_node(src)
            }
            "NodeReroute" => {
                let src = self.linked_node(&nview, &["Input"])?;
                self.compile_node(src)
            }
            _ => None, // Unsupported Geometry Node -> triggers Graceful Modifier Stack Stop!
        };

        self.visiting.remove(&bid);
        res
    }
}

/// Extracts baked `PTCacheMem` position frames (`BPHYS_DATA_LOCATION`, index 1 in `data[8]`)
/// from a `PointCache` block (used by Cloth / SoftBody modifiers).
pub fn extract_point_cache_frames(blend: &BlendFile<'_>, pc_bid: BlockId) -> Vec<PointCacheFrame> {
    let Some(pc) = blend
        .block_view_as(pc_bid, "PointCache", 0)
        .or_else(|| blend.block_view(pc_bid))
    else {
        return Vec::new();
    };
    let h = blend.header();
    let ptr_size = h.pointer_size;
    let mut frames = Vec::new();

    for (_mbid, mem) in pc.iter_listbase("mem_cache") {
        let frame = mem.get_int_any("frame").unwrap_or(0) as i32;
        let totpoint = mem.get_int_any("totpoint").unwrap_or(0).clamp(0, 200_000) as usize;
        if totpoint == 0 {
            continue;
        }
        // `PTCacheMem.data` is `void *data[8]` where slot 1 = `BPHYS_DATA_LOCATION`
        let Some(data_field) = mem.get_bytes("data") else { continue };
        if data_field.len() < ptr_size * 2 {
            continue;
        }
        let loc_ptr = h.read_ptr(&data_field[ptr_size..ptr_size * 2]);
        let Some(loc_bid) = blend.resolve_ptr(Some(pc_bid), loc_ptr) else {
            continue;
        };
        let raw = blend.block_data(loc_bid);
        if raw.len() < totpoint * 12 {
            continue;
        }
        let mut positions = Vec::with_capacity(totpoint);
        for chunk in raw.chunks_exact(12).take(totpoint) {
            positions.push([
                finite(h.read_f32(&chunk[0..4]), 0.0),
                finite(h.read_f32(&chunk[4..8]), 0.0),
                finite(h.read_f32(&chunk[8..12]), 0.0),
            ]);
        }
        frames.push(PointCacheFrame { frame, positions });
    }
    frames.sort_by_key(|f| f.frame);
    frames
}
