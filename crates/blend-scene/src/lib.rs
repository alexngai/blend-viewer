//! `blend-scene`: Version-aware `.blend` SceneIR extractor and diagnostics engine.

pub mod anim;
pub mod curve;
pub mod extra_geo;
pub mod extract;
pub mod geo_nodes;
pub mod ir;
pub mod material;
pub mod mesh;
pub mod modifier;
pub mod shader_graph;

pub use extract::extract_scene;
pub use ir::*;

#[cfg(test)]
mod tests {
    use super::*;
    use blend_dna::synth::SynthBlendBuilder;
    use blend_dna::{BlendFile, Endianness, ParseOptions};

    /// Tests Era 1 (Blender 2.8–3.5 legacy MVert/MPoly/MLoop) using a synthetic v0 file.
    #[test]
    fn extracts_era1_legacy_mesh() {
        let mut b = SynthBlendBuilder::new_v0(8, Endianness::Little, 305);
        b.add_struct("ID", 64, vec![("char", "name[64]")]);
        let mvert_nr = b.add_struct("MVert", 12, vec![("float", "co[3]")]);
        let mloop_nr = b.add_struct("MLoop", 8, vec![("int", "v"), ("int", "e")]);
        let mpoly_nr = b.add_struct(
            "MPoly",
            16,
            vec![
                ("int", "loopstart"),
                ("int", "totloop"),
                ("short", "mat_nr"),
                ("char", "flag"),
                ("char", "_pad"),
                ("int", "_pad2"),
            ],
        );
        let mesh_nr = b.add_struct(
            "Mesh",
            100,
            vec![
                ("ID", "id"),
                ("int", "totvert"),
                ("int", "totpoly"),
                ("int", "totloop"),
                ("MVert", "*mvert"),
                ("MPoly", "*mpoly"),
                ("MLoop", "*mloop"),
            ],
        );
        let obj_nr = b.add_struct(
            "Object",
            144,
            vec![
                ("ID", "id"),
                ("short", "type"),
                ("short", "_pad"),
                ("void", "*data"),
                ("float", "obmat[4][4]"),
            ],
        );

        // Build Object block pointing to Mesh at 0x2000
        let mut ob = vec![0u8; 144];
        ob[..12].copy_from_slice(b"OBLegacyQuad");
        ob[64..66].copy_from_slice(&1i16.to_le_bytes()); // OB_MESH
        ob[68..76].copy_from_slice(&0x2000u64.to_le_bytes());
        // identity obmat at offset 76..140
        for (i, v) in [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]
        .into_iter()
        .enumerate()
        {
            ob[76 + i * 4..76 + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        b.add_block(*b"OB\0\0", obj_nr, 0x1000, 1, ob);

        // Build Mesh block
        let mut me = vec![0u8; 100];
        me[..10].copy_from_slice(b"MELegacyMe");
        me[64..68].copy_from_slice(&4i32.to_le_bytes()); // totvert
        me[68..72].copy_from_slice(&1i32.to_le_bytes()); // totpoly
        me[72..76].copy_from_slice(&4i32.to_le_bytes()); // totloop
        me[76..84].copy_from_slice(&1u64.to_le_bytes()); // mvert ptr
        me[84..92].copy_from_slice(&2u64.to_le_bytes()); // mpoly ptr
        me[92..100].copy_from_slice(&3u64.to_le_bytes()); // mloop ptr
        b.add_block(*b"ME\0\0", mesh_nr, 0x2000, 1, me);

        let mut verts = Vec::new();
        for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in p {
                verts.extend_from_slice(&c.to_le_bytes());
            }
        }
        b.add_block(*b"DATA", mvert_nr, 1, 4, verts);

        let mut poly = vec![0u8; 16];
        poly[0..4].copy_from_slice(&0i32.to_le_bytes()); // loopstart
        poly[4..8].copy_from_slice(&4i32.to_le_bytes()); // totloop
        poly[10] = 0; // flat
        b.add_block(*b"DATA", mpoly_nr, 2, 1, poly);

        let mut loops = Vec::new();
        for v in 0..4i32 {
            loops.extend_from_slice(&v.to_le_bytes());
            loops.extend_from_slice(&0i32.to_le_bytes());
        }
        b.add_block(*b"DATA", mloop_nr, 3, 4, loops);

        let bytes = b.build();
        let file = BlendFile::parse(&bytes, &ParseOptions::default()).unwrap();
        let scene = extract_scene(&file, 0.0);
        assert_eq!(scene.meshes.len(), 1);
        assert_eq!(scene.meshes[0].mesh_era, 1);
        assert_eq!(scene.meshes[0].positions.len(), 4);
        assert_eq!(scene.meshes[0].estimated_triangles(), 2);
        assert_eq!(scene.meshes[0].face_sharp, vec![true]);
    }

    /// Tests Era 3 (Blender 5.0+ v1 LargeBHead8 + AttributeStorage) using a synthetic v1 file.
    #[test]
    fn extracts_era3_blender5_attribute_storage() {
        let mut b = SynthBlendBuilder::new_v1_blender5(500);
        b.add_struct("ID", 64, vec![("char", "name[64]")]);
        let attr_arr_nr = b.add_struct(
            "AttributeArray",
            24,
            vec![("void", "*data"), ("int64_t", "size"), ("int", "is_single"), ("int", "_pad")],
        );
        let attr_nr = b.add_struct(
            "Attribute",
            88,
            vec![
                ("char", "name[64]"),
                ("int", "data_type"),
                ("int", "domain"),
                ("int", "storage_type"),
                ("int", "_pad"),
                ("void", "*data"),
            ],
        );
        b.add_struct(
            "AttributeStorage",
            16,
            vec![("Attribute", "*dna_attributes"), ("int", "dna_attributes_num"), ("int", "_pad")],
        );
        let mesh_nr = b.add_struct(
            "Mesh",
            100,
            vec![
                ("ID", "id"),
                ("int", "verts_num"),
                ("int", "faces_num"),
                ("int", "corners_num"),
                ("int", "*face_offset_indices"),
                ("AttributeStorage", "attribute_storage"),
            ],
        );
        let obj_nr = b.add_struct(
            "Object",
            144,
            vec![
                ("ID", "id"),
                ("short", "type"),
                ("short", "_pad"),
                ("void", "*data"),
                ("float", "object_to_world[4][4]"),
            ],
        );

        let mut ob = vec![0u8; 144];
        ob[..12].copy_from_slice(b"OBB5Triangle");
        ob[64..66].copy_from_slice(&1i16.to_le_bytes());
        ob[68..76].copy_from_slice(&0x3000u64.to_le_bytes());
        for (i, v) in [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 1.0,
        ]
        .into_iter()
        .enumerate()
        {
            ob[76 + i * 4..76 + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        b.add_block(*b"OB\0\0", obj_nr, 0x1000, 1, ob);

        let mut me = vec![0u8; 100];
        me[..10].copy_from_slice(b"MEB5TriMsh");
        me[64..68].copy_from_slice(&3i32.to_le_bytes()); // verts_num
        me[68..72].copy_from_slice(&1i32.to_le_bytes()); // faces_num
        me[72..76].copy_from_slice(&3i32.to_le_bytes()); // corners_num
        me[76..84].copy_from_slice(&10u64.to_le_bytes()); // face_offset_indices
        me[84..92].copy_from_slice(&11u64.to_le_bytes()); // dna_attributes
        me[92..96].copy_from_slice(&2i32.to_le_bytes()); // dna_attributes_num
        b.add_block(*b"ME\0\0", mesh_nr, 0x3000, 1, me);

        // face_offset_indices: [0, 3]
        let mut foi = Vec::new();
        foi.extend_from_slice(&0i32.to_le_bytes());
        foi.extend_from_slice(&3i32.to_le_bytes());
        b.add_block(*b"DATA", 0, 10, 2, foi);

        // 2 Attribute structs: "position" and ".corner_vert"
        let mut attrs = vec![0u8; 88 * 2];
        attrs[0..8].copy_from_slice(b"position");
        attrs[64..68].copy_from_slice(&11i32.to_le_bytes()); // CD_PROP_FLOAT3
        attrs[68..72].copy_from_slice(&0i32.to_le_bytes()); // POINT
        attrs[72..76].copy_from_slice(&0i32.to_le_bytes()); // ARRAY
        attrs[80..88].copy_from_slice(&20u64.to_le_bytes()); // AttributeArray ptr

        let off = 88;
        attrs[off..off + 12].copy_from_slice(b".corner_vert");
        attrs[off + 64..off + 68].copy_from_slice(&12i32.to_le_bytes()); // CD_PROP_INT32
        attrs[off + 68..off + 72].copy_from_slice(&3i32.to_le_bytes()); // CORNER
        attrs[off + 72..off + 76].copy_from_slice(&0i32.to_le_bytes()); // ARRAY
        attrs[off + 80..off + 88].copy_from_slice(&21u64.to_le_bytes());
        b.add_block(*b"DATA", attr_nr, 11, 2, attrs);

        // AttributeArray wrappers
        let mut arr_pos = vec![0u8; 24];
        arr_pos[0..8].copy_from_slice(&30u64.to_le_bytes());
        arr_pos[8..16].copy_from_slice(&3i64.to_le_bytes());
        b.add_block(*b"DATA", attr_arr_nr, 20, 1, arr_pos);

        let mut arr_cv = vec![0u8; 24];
        arr_cv[0..8].copy_from_slice(&31u64.to_le_bytes());
        arr_cv[8..16].copy_from_slice(&3i64.to_le_bytes());
        b.add_block(*b"DATA", attr_arr_nr, 21, 1, arr_cv);

        // Raw buffers
        let mut pos_buf = Vec::new();
        for p in [[0.0f32, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]] {
            for c in p {
                pos_buf.extend_from_slice(&c.to_le_bytes());
            }
        }
        b.add_block(*b"DATA", 0, 30, 9, pos_buf);

        let mut cv_buf = Vec::new();
        for v in [0i32, 1, 2] {
            cv_buf.extend_from_slice(&v.to_le_bytes());
        }
        b.add_block(*b"DATA", 0, 31, 3, cv_buf);

        let bytes = b.build();
        let file = BlendFile::parse(&bytes, &ParseOptions::default()).unwrap();
        let scene = extract_scene(&file, 0.0);
        assert_eq!(scene.diagnostics.file_format_version, 1);
        assert_eq!(scene.meshes.len(), 1);
        assert_eq!(scene.meshes[0].mesh_era, 3);
        assert_eq!(scene.meshes[0].positions.len(), 3);
        assert_eq!(scene.meshes[0].estimated_triangles(), 1);
        assert_eq!(scene.objects[0].matrix_world[12], 1.0);
        assert_eq!(scene.objects[0].matrix_world[13], 2.0);
        assert_eq!(scene.objects[0].matrix_world[14], 3.0);
    }

    /// Blender 5.x files don't store the world matrix: it is rebuilt from loc/rot/scale and the
    /// parent chain (`parent_world * parentinv * local`).
    #[test]
    fn rebuilds_parented_world_matrix_without_stored_obmat() {
        let mut b = SynthBlendBuilder::new_v1_blender5(500);
        b.add_struct("ID", 64, vec![("char", "name[64]")]);
        let obj_nr = b.add_struct(
            "Object",
            184,
            vec![
                ("ID", "id"),
                ("short", "type"),
                ("short", "rotmode"),
                ("void", "*data"),
                ("Object", "*parent"),
                ("float", "loc[3]"),
                ("float", "rot[3]"),
                ("float", "size[3]"),
                ("float", "parentinv[4][4]"),
            ],
        );
        let object = |name: &[u8], parent: u64, loc: [f32; 3], rot: [f32; 3], size: f32, inv_z: f32| {
            let mut ob = vec![0u8; 184];
            ob[..name.len()].copy_from_slice(name);
            ob[66..68].copy_from_slice(&1i16.to_le_bytes()); // rotmode XYZ Euler
            ob[76..84].copy_from_slice(&parent.to_le_bytes());
            let floats = loc.into_iter().chain(rot).chain([size; 3]);
            for (i, v) in floats.enumerate() {
                ob[84 + i * 4..88 + i * 4].copy_from_slice(&v.to_le_bytes());
            }
            let mut inv = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
            inv[14] = inv_z;
            for (i, v) in inv.into_iter().enumerate() {
                ob[120 + i * 4..124 + i * 4].copy_from_slice(&v.to_le_bytes());
            }
            ob
        };
        let half_pi = std::f32::consts::FRAC_PI_2;
        b.add_block(*b"OB\0\0", obj_nr, 0x1000, 1, object(b"OBParent", 0, [0.0, 0.0, 2.0], [0.0, 0.0, half_pi], 1.0, 0.0));
        b.add_block(*b"OB\0\0", obj_nr, 0x2000, 1, object(b"OBChild", 0x1000, [1.0, 0.0, 0.0], [0.0; 3], 2.0, -1.0));

        let bytes = b.build();
        let file = BlendFile::parse(&bytes, &ParseOptions::default()).unwrap();
        let scene = extract_scene(&file, 0.0);
        let child = scene.objects.iter().find(|o| o.name == "Child").unwrap();
        let m = child.matrix_world;
        // Parent rotates the child's +X (scaled by 2) onto +Y; translation (1,0,-1) -> (0,1,-1) + (0,0,2).
        for (got, want) in [m[0], m[1], m[2], m[12], m[13], m[14]].into_iter().zip([0.0, 2.0, 0.0, 0.0, 1.0, 1.0]) {
            assert!((got - want).abs() < 1e-5, "matrix_world = {m:?}");
        }
    }
}
