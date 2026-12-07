//! Hostile `.blend` inputs must never panic: in the shipped `panic = "abort"` WASM build a
//! panic kills the instance. Covers the parse -> extract -> evaluate pipeline end to end.

use blend_dna::synth::SynthBlendBuilder;
use blend_dna::{BlendFile, Endianness, ParseOptions};
use blend_eval::{evaluate_scene, EvalOptions, EvaluatedScene};
use blend_scene::extract_scene;

fn w64(b: &mut [u8], o: usize, v: u64) {
    b[o..o + 8].copy_from_slice(&v.to_le_bytes());
}
fn w32(b: &mut [u8], o: usize, v: i32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}
fn w16(b: &mut [u8], o: usize, v: i16) {
    b[o..o + 2].copy_from_slice(&v.to_le_bytes());
}
fn wf(b: &mut [u8], o: usize, v: f32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}
fn f32s(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn i32s(vals: &[i32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Runs the full pipeline; `Err` from the parser is fine, a panic is the failure.
fn run(bytes: &[u8]) {
    let opts = ParseOptions { max_decompressed_bytes: 1 << 20, ..Default::default() };
    if let Ok(file) = BlendFile::parse(bytes, &opts) {
        let scene = extract_scene(&file, 0.0);
        let _ = evaluate_scene(scene, &EvalOptions { max_triangles: 50_000 });
    }
}

struct Nrs {
    object: u32,
    mvert: u32,
    mloop: u32,
    mpoly: u32,
    mesh: u32,
    mirror: u32,
    smooth: u32,
    curve: u32,
    nurb: u32,
    beztriple: u32,
    bpoint: u32,
    collection: u32,
    colobj: u32,
}

/// Blender 3.5-style SDNA subset (v0, 64-bit, little-endian).
fn base() -> (SynthBlendBuilder, Nrs) {
    let mut b = SynthBlendBuilder::new_v0(8, Endianness::Little, 305);
    b.add_struct("ID", 64, vec![("char", "name[64]")]);
    b.add_struct("ListBase", 16, vec![("void", "*first"), ("void", "*last")]);
    let n = Nrs {
        object: b.add_struct(
            "Object",
            164,
            vec![
                ("ID", "id"),
                ("short", "type"),
                ("short", "_pad"),
                ("void", "*data"),
                ("float", "obmat[4][4]"),
                ("ListBase", "modifiers"),
                ("void", "*instance_collection"),
            ],
        ),
        mvert: b.add_struct("MVert", 12, vec![("float", "co[3]")]),
        mloop: b.add_struct("MLoop", 8, vec![("int", "v"), ("int", "e")]),
        mpoly: b.add_struct(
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
        ),
        mesh: b.add_struct(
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
        ),
        mirror: b.add_struct(
            "MirrorModifierData",
            96,
            vec![
                ("void", "*next"),
                ("void", "*prev"),
                ("int", "type"),
                ("int", "mode"),
                ("char", "name[64]"),
                ("int", "flag"),
                ("float", "tolerance"),
            ],
        ),
        smooth: b.add_struct(
            "SmoothModifierData",
            100,
            vec![
                ("void", "*next"),
                ("void", "*prev"),
                ("int", "type"),
                ("int", "mode"),
                ("char", "name[64]"),
                ("float", "fac"),
                ("int", "repeat"),
                ("int", "flag"),
            ],
        ),
        curve: b.add_struct("Curve", 80, vec![("ID", "id"), ("ListBase", "nurb")]),
        nurb: b.add_struct(
            "Nurb",
            56,
            vec![
                ("void", "*next"),
                ("void", "*prev"),
                ("int", "type"),
                ("int", "_pad"),
                ("int64_t", "pntsu"),
                ("int64_t", "pntsv"),
                ("void", "*bezt"),
                ("void", "*bp"),
            ],
        ),
        beztriple: b.add_struct("BezTriple", 36, vec![("float", "vec[3][3]")]),
        bpoint: b.add_struct("BPoint", 16, vec![("float", "vec[4]")]),
        collection: b.add_struct(
            "Collection",
            100,
            vec![("ID", "id"), ("ListBase", "gobject"), ("ListBase", "children"), ("int", "flag")],
        ),
        colobj: b.add_struct("CollectionObject", 24, vec![("void", "*next"), ("void", "*prev"), ("void", "*ob")]),
    };
    (b, n)
}

fn object(name: &[u8], ty: i16, data: u64, mods: (u64, u64)) -> Vec<u8> {
    let mut o = vec![0u8; 164];
    o[..name.len()].copy_from_slice(name);
    w16(&mut o, 64, ty);
    w64(&mut o, 68, data);
    for i in 0..4 {
        wf(&mut o, 76 + i * 20, 1.0); // identity obmat diagonal
    }
    w64(&mut o, 140, mods.0);
    w64(&mut o, 148, mods.1);
    o
}

fn mirror_mod(next: u64) -> Vec<u8> {
    mirror_axes(next, 8) // X axis
}

fn mirror_axes(next: u64, flag: i32) -> Vec<u8> {
    let mut m = vec![0u8; 96];
    w64(&mut m, 0, next);
    w32(&mut m, 16, 5); // eModifierType_Mirror
    w32(&mut m, 20, 1); // realtime
    m[24..30].copy_from_slice(b"Mirror");
    w32(&mut m, 88, flag);
    m
}

fn smooth_mod(next: u64) -> Vec<u8> {
    let mut m = vec![0u8; 100];
    w64(&mut m, 0, next);
    w32(&mut m, 16, 16); // eModifierType_Smooth
    w32(&mut m, 20, 1);
    m[24..30].copy_from_slice(b"Smooth");
    wf(&mut m, 88, 0.5);
    w32(&mut m, 92, 1);
    w32(&mut m, 96, 14);
    m
}

/// Era-1 quad (4 verts, 1 poly) using caller-controlled loop vertex indices.
fn add_era1_mesh(b: &mut SynthBlendBuilder, n: &Nrs, ptr: u64, loops: &[i32]) {
    let mut me = vec![0u8; 100];
    me[..6].copy_from_slice(b"MEQuad");
    w32(&mut me, 64, 4);
    w32(&mut me, 68, 1);
    w32(&mut me, 72, loops.len() as i32);
    w64(&mut me, 76, 1);
    w64(&mut me, 84, 2);
    w64(&mut me, 92, 3);
    b.add_block(*b"ME\0\0", n.mesh, ptr, 1, me);
    let quad = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0];
    b.add_block(*b"DATA", n.mvert, 1, 4, f32s(&quad));
    let mut poly = vec![0u8; 16];
    w32(&mut poly, 4, loops.len() as i32);
    b.add_block(*b"DATA", n.mpoly, 2, 1, poly);
    let lp: Vec<i32> = loops.iter().flat_map(|&v| [v, 0]).collect();
    b.add_block(*b"DATA", n.mloop, 3, loops.len(), i32s(&lp));
}

/// Quad mesh object with a Mirror -> Smooth modifier stack.
fn era1_modifiers(loops: &[i32]) -> Vec<u8> {
    let (mut b, n) = base();
    b.add_block(*b"OB\0\0", n.object, 0x1000, 1, object(b"OBQuad", 1, 0x2000, (0x10, 0x11)));
    b.add_block(*b"DATA", n.mirror, 0x10, 1, mirror_mod(0x11));
    b.add_block(*b"DATA", n.smooth, 0x11, 1, smooth_mod(0));
    add_era1_mesh(&mut b, &n, 0x2000, loops);
    b.build()
}

/// Blender 5.0-style AttributeStorage triangle mesh with a Smooth modifier.
/// Color attribute for `era3_smooth`: name, `AttrType` (9 byte / 10 float), domain, payload.
type Era3Color<'a> = (&'a str, i32, i32, Vec<u8>);

/// Blender 5.x (`AttributeStorage`) triangle with a Smooth modifier, plus `colors`; `active`
/// names `Mesh.active_color_attribute`.
fn era3_smooth(face_offsets: &[i32], colors: &[Era3Color], active: Option<&str>) -> Vec<u8> {
    let mut b = SynthBlendBuilder::new_v0(8, Endianness::Little, 305);
    b.add_struct("ID", 64, vec![("char", "name[64]")]);
    b.add_struct("ListBase", 16, vec![("void", "*first"), ("void", "*last")]);
    let object = b.add_struct(
        "Object",
        164,
        vec![
            ("ID", "id"),
            ("short", "type"),
            ("short", "_pad"),
            ("void", "*data"),
            ("float", "obmat[4][4]"),
            ("ListBase", "modifiers"),
            ("void", "*instance_collection"),
        ],
    );
    let smooth = b.add_struct(
        "SmoothModifierData",
        100,
        vec![
            ("void", "*next"),
            ("void", "*prev"),
            ("int", "type"),
            ("int", "mode"),
            ("char", "name[64]"),
            ("float", "fac"),
            ("int", "repeat"),
            ("int", "flag"),
        ],
    );
    let attr_arr = b.add_struct(
        "AttributeArray",
        24,
        vec![("void", "*data"), ("int64_t", "size"), ("int", "is_single"), ("int", "_pad")],
    );
    let attr = b.add_struct(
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
    let mesh = b.add_struct(
        "Mesh",
        108,
        vec![
            ("ID", "id"),
            ("int", "verts_num"),
            ("int", "faces_num"),
            ("int", "corners_num"),
            ("int", "*face_offset_indices"),
            ("AttributeStorage", "attribute_storage"),
            ("char", "*active_color_attribute"),
        ],
    );
    b.add_block(*b"OB\0\0", object, 0x1000, 1, object_era3());
    b.add_block(*b"DATA", smooth, 0x10, 1, smooth_mod(0));
    let mut me = vec![0u8; 108];
    me[..5].copy_from_slice(b"METri");
    w32(&mut me, 64, 3);
    w32(&mut me, 68, face_offsets.len() as i32 - 1);
    w32(&mut me, 72, 3);
    w64(&mut me, 76, 10);
    w64(&mut me, 84, 11);
    w32(&mut me, 92, 2 + colors.len() as i32);
    if active.is_some() {
        w64(&mut me, 100, 40);
    }
    b.add_block(*b"ME\0\0", mesh, 0x3000, 1, me);
    if let Some(name) = active {
        b.add_block(*b"DATA", 0, 40, name.len() + 1, [name.as_bytes(), &[0]].concat());
    }
    b.add_block(*b"DATA", 0, 10, face_offsets.len(), i32s(face_offsets));
    let mut attrs = vec![0u8; 88 * (2 + colors.len())];
    attrs[0..8].copy_from_slice(b"position");
    w32(&mut attrs, 64, 11);
    w64(&mut attrs, 80, 20);
    attrs[88..100].copy_from_slice(b".corner_vert");
    w32(&mut attrs, 88 + 64, 12);
    w32(&mut attrs, 88 + 68, 3);
    w64(&mut attrs, 88 + 80, 21);
    for (i, (name, ty, domain, payload)) in colors.iter().enumerate() {
        let at = 88 * (2 + i);
        attrs[at..at + name.len()].copy_from_slice(name.as_bytes());
        w32(&mut attrs, at + 64, *ty);
        w32(&mut attrs, at + 68, *domain);
        w64(&mut attrs, at + 80, 22 + i as u64);
        b.add_block(*b"DATA", 0, 32 + i as u64, payload.len(), payload.clone());
    }
    b.add_block(*b"DATA", attr, 11, 2 + colors.len(), attrs);
    for i in 0..2 + colors.len() as u64 {
        let mut a = vec![0u8; 24];
        w64(&mut a, 0, 30 + i);
        w64(&mut a, 8, 3);
        b.add_block(*b"DATA", attr_arr, 20 + i, 1, a);
    }
    b.add_block(*b"DATA", 0, 30, 9, f32s(&[0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0]));
    b.add_block(*b"DATA", 0, 31, 3, i32s(&[0, 1, 2]));
    b.build()
}

fn object_era3() -> Vec<u8> {
    object(b"OBTri", 1, 0x3000, (0x10, 0x10))
}

/// Curve (ob type 2, Bezier) or NURBS surface (ob type 3) with one Nurb.
fn curve_like(ob_type: i16, pntsu: i64, pntsv: i64) -> Vec<u8> {
    let (mut b, n) = base();
    b.add_block(*b"OB\0\0", n.object, 0x1000, 1, object(b"OBCurve", ob_type, 0x4000, (0, 0)));
    let mut cu = vec![0u8; 80];
    cu[..7].copy_from_slice(b"CUCurve");
    w64(&mut cu, 64, 0x41);
    w64(&mut cu, 72, 0x41);
    b.add_block(*b"CU\0\0", n.curve, 0x4000, 1, cu);
    let mut nu = vec![0u8; 56];
    let surface = ob_type == 3;
    w32(&mut nu, 16, if surface { 4 } else { 1 }); // CU_NURBS : CU_BEZIER
    nu[24..32].copy_from_slice(&pntsu.to_le_bytes());
    nu[32..40].copy_from_slice(&pntsv.to_le_bytes());
    w64(&mut nu, if surface { 48 } else { 40 }, 0x42);
    b.add_block(*b"DATA", n.nurb, 0x41, 1, nu);
    if surface {
        let pts: Vec<f32> = (0..4).flat_map(|i| [(i % 2) as f32, (i / 2) as f32, 0.0, 1.0]).collect();
        b.add_block(*b"DATA", n.bpoint, 0x42, 4, f32s(&pts));
    } else {
        let pts: Vec<f32> = (0..18).map(|i| (i % 9) as f32 * 0.1 + (i / 9) as f32).collect();
        b.add_block(*b"DATA", n.beztriple, 0x42, 2, f32s(&pts));
    }
    b.build()
}

#[test]
fn reviewed_crash_inputs_do_not_panic() {
    // Loop vertex 99 >= totvert 4, then Mirror indexes positions with it.
    run(&era1_modifiers(&[0, 1, 2, 99]));
    // Non-monotonic face offsets [0, 3, 1], then Smooth slices corners[3..1].
    run(&era3_smooth(&[0, 3, 1], &[], None));
    // "O€": byte 2 of the ID name falls inside a multi-byte char.
    let (mut b, n) = base();
    b.add_block(*b"OB\0\0", n.object, 0x1000, 1, object("O\u{20AC}".as_bytes(), 0, 0, (0, 0)));
    run(&b.build());
    // pntsu = 2^61 used to size Vec::with_capacity directly.
    run(&curve_like(2, 1 << 61, 0));
    // pntsu * pntsv = 2^64 wrapped to 0 and produced an empty patch.
    run(&curve_like(3, 1 << 32, 1 << 32));
}

#[test]
fn sanitize_keeps_valid_faces_and_drops_bad_ones() {
    use blend_scene::ir::MeshData;
    let mut m = MeshData {
        name: "m".into(),
        positions: vec![[0.0; 3]; 4],
        // tri ok | quad references vertex 9 | reversed range | 2 corners | tri ok
        face_offsets: vec![0, 3, 7, 5, 7, 10],
        corner_verts: vec![0, 1, 2, 0, 1, 2, 9, 1, 2, 3],
        corner_uvs: Some((0..10).map(|i| [i as f32, 0.0]).collect()),
        corner_colors: None,
        face_sharp: vec![true, false, false, false, true],
        face_material_indices: vec![1, 2, 3, 5, 4],
        materials: Vec::new(),
        mesh_era: 2,
        vertex_group_names: Vec::new(),
        deform_weights: Vec::new(),
        edges: vec![[0, 1], [2, 7]],
        shape_keys: Vec::new(),
    };
    m.sanitize();
    assert_eq!(m.face_offsets, vec![0, 3, 6]);
    assert_eq!(m.corner_verts, vec![0, 1, 2, 1, 2, 3]);
    let us: Vec<f32> = m.corner_uvs.unwrap().iter().map(|u| u[0]).collect();
    assert_eq!(us, vec![0.0, 1.0, 2.0, 7.0, 8.0, 9.0]);
    assert_eq!(m.face_sharp, vec![true, true]);
    assert_eq!(m.face_material_indices, vec![1, 4]);
    assert_eq!(m.edges, vec![[0, 1]]);
}

/// Deterministic mutation fuzzing: overwrite random aligned words of valid seed files with
/// boundary values (counts, indices, offsets, pointers) and random bytes.
/// `FUZZ_ITERS=200000 cargo test --release -p blend-eval --test hostile_inputs` for a deep run.
#[test]
fn mutated_files_never_panic() {
    let iters = std::env::var("FUZZ_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(1500);
    let seeds = [
        era1_modifiers(&[0, 1, 2, 3]),
        era3_smooth(&[0, 3], &[], None),
        era3_smooth(&[0, 3], &[("Col", 9, 3, vec![255; 12])], Some("Col")),
        curve_like(2, 2, 0),
        curve_like(3, 2, 2),
        props_file(1, 2, 64),
    ];
    const INTERESTING: [i32; 10] = [0, 1, -1, 2, 3, 99, 0x7FFF_FFFF, i32::MIN, 0x1_0000, 0xFF_FFFF];
    let mut seed: u64 = 0x5EED_B1E7_D00D_F00D;
    let mut rnd = move |n: usize| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as usize) % n
    };
    for base in &seeds {
        for _ in 0..iters {
            let mut bytes = base.clone();
            for _ in 0..1 + rnd(3) {
                let off = rnd(bytes.len() / 4) * 4;
                if rnd(4) == 0 {
                    bytes[off + rnd(4)] = rnd(256) as u8;
                } else {
                    w32(&mut bytes, off, INTERESTING[rnd(INTERESTING.len())]);
                }
            }
            run(&bytes);
        }
    }
}

fn eval(bytes: &[u8]) -> EvaluatedScene {
    let file = BlendFile::parse(bytes, &ParseOptions::default()).expect("parse");
    evaluate_scene(extract_scene(&file, 0.0), &EvalOptions::default())
}

/// A collection holding a quad plus `k` Empties that each instance that same collection:
/// k^8 instances within the renderer's depth cap.
fn instance_fanout(k: usize) -> Vec<u8> {
    let (mut b, n) = base();
    let mut root = object(b"OBRoot", 0, 0, (0, 0));
    w64(&mut root, 156, 0x5000);
    b.add_block(*b"OB\0\0", n.object, 0x1000, 1, root);
    b.add_block(*b"OB\0\0", n.object, 0x1100, 1, object(b"OBQuad", 1, 0x2000, (0, 0)));
    let mut gr = vec![0u8; 100];
    gr[..4].copy_from_slice(b"GRC1");
    w64(&mut gr, 64, 0x5100);
    w64(&mut gr, 72, 0x5100 + k as u64);
    b.add_block(*b"GR\0\0", n.collection, 0x5000, 1, gr);
    for i in 0..=k as u64 {
        let mut co = vec![0u8; 24];
        w64(&mut co, 0, if i == k as u64 { 0 } else { 0x5101 + i });
        w64(&mut co, 16, if i == k as u64 { 0x1100 } else { 0x1000 });
        b.add_block(*b"DATA", n.colobj, 0x5100 + i, 1, co);
    }
    add_era1_mesh(&mut b, &n, 0x2000, &[0, 1, 2, 3]);
    b.build()
}

/// Empty_i -> Collection_i -> Empty_{i+1} ... `depth` levels of collection instancing.
fn instance_chain(depth: u64) -> Vec<u8> {
    let (mut b, n) = base();
    for i in 0..depth {
        let mut ob = object(b"OBE", 0, 0, (0, 0));
        w64(&mut ob, 156, 0x90_0000 + i);
        b.add_block(*b"OB\0\0", n.object, 0x10_0000 + i, 1, ob);
        let mut gr = vec![0u8; 100];
        gr[..3].copy_from_slice(b"GRC");
        if i + 1 < depth {
            w64(&mut gr, 64, 1);
            w64(&mut gr, 72, 1);
        }
        b.add_block(*b"GR\0\0", n.collection, 0x90_0000 + i, 1, gr);
        if i + 1 < depth {
            let mut co = vec![0u8; 24];
            w64(&mut co, 16, 0x10_0000 + i + 1);
            b.add_block(*b"DATA", n.colobj, 1, 1, co);
        }
    }
    b.build()
}

/// A quad followed by `count` Mirror modifiers on X|Y|Z: 8x geometry per modifier.
fn mirror_stack(count: u64) -> Vec<u8> {
    let (mut b, n) = base();
    b.add_block(*b"OB\0\0", n.object, 0x1000, 1, object(b"OBQuad", 1, 0x2000, (0x100, 0x100 + count - 1)));
    for i in 0..count {
        let next = if i + 1 == count { 0 } else { 0x101 + i };
        b.add_block(*b"DATA", n.mirror, 0x100 + i, 1, mirror_axes(next, 8 | 16 | 32 | 128));
    }
    add_era1_mesh(&mut b, &n, 0x2000, &[0, 1, 2, 3]);
    b.build()
}

#[test]
fn amplifying_files_stay_within_budget() {
    // Was 2.4M draw calls / 1.4 GB at k=8; k=10 would have needed ~10 GB.
    let ev = eval(&instance_fanout(10));
    assert!(ev.manifest.draw_calls.len() <= 100_000);
    assert!(ev.manifest.diagnostics.truncated_by_budget);

    // Was 897 MB at 7 mirrors; 9 would have needed ~57 GB.
    let ev = eval(&mirror_stack(9));
    assert!(ev.manifest.diagnostics.stats.triangles <= EvalOptions::default().max_triangles);
    assert!(ev.manifest.diagnostics.truncated_by_budget);

    // One 100k-corner n-gon: fan-triangulated instead of O(n^2) ear clipping.
    let (mut b, n) = base();
    b.add_block(*b"OB\0\0", n.object, 0x1000, 1, object(b"OBNgon", 1, 0x2000, (0, 0)));
    let loops: Vec<i32> = (0..100_000).map(|i| i % 4).collect();
    add_era1_mesh(&mut b, &n, 0x2000, &loops);
    let start = std::time::Instant::now();
    let ev = eval(&b.build());
    assert_eq!(ev.manifest.diagnostics.stats.triangles, 99_998);
    assert!(start.elapsed().as_secs() < 5, "n-gon took {:?}", start.elapsed());
}

#[test]
fn deep_instance_chain_fits_wasm_default_stack() {
    let bytes = instance_chain(3000);
    std::thread::Builder::new()
        .stack_size(1 << 20) // wasm32-unknown-unknown default
        .spawn(move || eval(&bytes).manifest.objects.len())
        .unwrap()
        .join()
        .expect("stack overflow or panic");
}

/// `objects` Empties whose `id.properties` all point at one group: `id`, `level`, `ratio`,
/// `vec`, a 5000-byte string, a nested group, then `fill` 4000-byte strings. `IDProperty.name`
/// is declared `char name[name_len]`; past 64, `level` is named with 100 `k`s and no NUL.
fn props_file(objects: u64, fill: u64, name_len: usize) -> Vec<u8> {
    // IDProperty (v0, 64-bit): next 0, type 16, subtype 17, name 20, then data.pointer,
    // data.group first/last, data.val/val2, len, totallen.
    let data = 24 + name_len;
    let (group, val, len, size) = (data + 8, data + 24, data + 32, data + 40);
    let idprop = |next: u64, ty: u8, name: &str| {
        let mut p = vec![0u8; size];
        w64(&mut p, 0, next);
        p[16] = ty;
        p[20..20 + name.len()].copy_from_slice(name.as_bytes());
        p
    };

    let mut b = SynthBlendBuilder::new_v0(8, Endianness::Little, 405);
    b.add_struct("ID", 72, vec![("char", "name[64]"), ("IDProperty", "*properties")]);
    b.add_struct("ListBase", 16, vec![("void", "*first"), ("void", "*last")]);
    b.add_struct(
        "IDPropertyData",
        32,
        vec![("void", "*pointer"), ("ListBase", "group"), ("int", "val"), ("int", "val2")],
    );
    let name_decl = format!("name[{name_len}]");
    let idp = b.add_struct(
        "IDProperty",
        size as u16,
        vec![
            ("IDProperty", "*next"),
            ("IDProperty", "*prev"),
            ("char", "type"),
            ("char", "subtype"),
            ("short", "flag"),
            ("char", &name_decl),
            ("int", "_pad0"),
            ("IDPropertyData", "data"),
            ("int", "len"),
            ("int", "totallen"),
        ],
    );
    let ob = b.add_struct(
        "Object",
        140,
        vec![("ID", "id"), ("short", "type"), ("short", "_pad"), ("float", "obmat[4][4]")],
    );
    let object = || {
        let mut o = vec![0u8; 140];
        o[..3].copy_from_slice(b"OBE");
        w64(&mut o, 64, 0x2000);
        for k in 0..4 {
            wf(&mut o, 76 + k * 20, 1.0);
        }
        o
    };
    b.add_block(*b"OB\0\0", ob, 0x1000, 1, object());

    let count = 6 + fill;
    let next = |i: u64| if i + 1 < count { 0x2101 + i } else { 0 };
    let mut root = idprop(0, 6, "");
    w64(&mut root, group, 0x2100);
    w64(&mut root, group + 8, 0x2100 + count - 1);
    b.add_block(*b"DATA", idp, 0x2000, 1, root);

    let string = |b: &mut SynthBlendBuilder, i: u64, name: &str, ptr: u64, n: i32| {
        let mut p = idprop(next(i), 0, name);
        w64(&mut p, data, ptr);
        w32(&mut p, len, n);
        b.add_block(*b"DATA", idp, 0x2100 + i, 1, p);
    };
    string(&mut b, 0, "id", 0x3000, 7);
    b.add_block(*b"DATA", 0, 0x3000, 7, b"tile-7\0".to_vec());
    let level = if name_len > 64 { "k".repeat(100) } else { "level".into() };
    let mut p = idprop(next(1), 1, &level);
    w32(&mut p, val, 3);
    b.add_block(*b"DATA", idp, 0x2101, 1, p);
    let mut p = idprop(next(2), 8, "ratio");
    p[val..val + 8].copy_from_slice(&0.5f64.to_le_bytes());
    b.add_block(*b"DATA", idp, 0x2102, 1, p);
    let mut p = idprop(next(3), 5, "vec");
    p[17] = 2; // IDP_FLOAT elements
    w64(&mut p, data, 0x3001);
    w32(&mut p, len, 3);
    b.add_block(*b"DATA", idp, 0x2103, 1, p);
    b.add_block(*b"DATA", 0, 0x3001, 12, f32s(&[1.0, 2.0, 3.0]));
    string(&mut b, 4, "huge", 0x3002, 5001);
    b.add_block(*b"DATA", 0, 0x3002, 5001, [vec![b'x'; 5000], vec![0]].concat());
    b.add_block(*b"DATA", idp, 0x2105, 1, idprop(next(5), 6, "meta"));
    for i in 6..count {
        string(&mut b, i, &format!("f{i}"), 0x3003, 4001);
    }
    b.add_block(*b"DATA", 0, 0x3003, 4001, [vec![b'y'; 4000], vec![0]].concat());

    for i in 1..objects {
        b.add_block(*b"OB\0\0", ob, 0x1000 + i, 1, object());
    }
    b.build()
}

#[test]
fn custom_properties_reach_the_manifest() {
    use blend_scene::PropertyValue::*;
    let ev = eval(&props_file(1, 0, 64));
    let props = &ev.manifest.objects[0].properties;
    assert_eq!(props.get("id"), Some(&String("tile-7".into())));
    assert_eq!(props.get("level"), Some(&Number(3.0)));
    assert_eq!(props.get("ratio"), Some(&Number(0.5)));
    assert_eq!(props.get("vec"), Some(&Array(vec![1.0, 2.0, 3.0])));
    assert_eq!(props.len(), 4, "nested group and oversized string are left out");
    assert_eq!(ev.manifest.diagnostics.skipped_custom_properties, 1);
    let json = serde_json::to_value(&ev.manifest.objects[0]).unwrap();
    assert_eq!(json["properties"]["id"], "tile-7");

    // Past 256 properties the rest of the list is not read, and counts as one skip.
    let ev = eval(&props_file(1, 300, 64));
    assert_eq!(ev.manifest.objects[0].properties.len(), 4 + 250);
    assert_eq!(ev.manifest.diagnostics.skipped_custom_properties, 2);

    // NaN would serialize as `null`: left out.
    let mut bytes = props_file(1, 0, 64);
    let at = bytes.windows(8).position(|w| w == 0.5f64.to_le_bytes()).unwrap();
    bytes[at..at + 8].copy_from_slice(&f64::NAN.to_le_bytes());
    assert_eq!(eval(&bytes).manifest.objects[0].properties.get("ratio"), None);

    // A hostile 60,000-byte `name` field: keys are cut to Blender's 64 bytes.
    let ev = eval(&props_file(1, 0, 60_000));
    let props = &ev.manifest.objects[0].properties;
    assert_eq!(props.get(&"k".repeat(64)), Some(&Number(3.0)));
    assert_eq!(props.get("id"), Some(&String("tile-7".into())));
}

#[test]
fn shared_property_group_stays_within_budget() {
    // 2,000 objects share one group of 250 x 4 KB strings: ~2 GB if each copied its own.
    let objects = 2000;
    let ev = eval(&props_file(objects, 250, 64));
    let bytes: usize = ev
        .manifest
        .objects
        .iter()
        .flat_map(|o| o.properties.values())
        .map(|v| match v {
            blend_scene::PropertyValue::String(s) => s.len(),
            _ => 8,
        })
        .sum();
    assert!(bytes <= 4 << 20, "{bytes} bytes of properties");
    // Once the budget is spent, each object's list stops at once (one skip), instead of
    // walking all 256 entries: the work stays bounded however many objects share the group.
    let skipped = ev.manifest.diagnostics.skipped_custom_properties;
    assert!(skipped >= objects as usize - 10 && skipped <= objects as usize + 10, "{skipped}");
}

/// Blender 5.x keeps color attributes in `AttributeStorage` with `AttrType` data types.
#[test]
fn era3_color_attributes() {
    let colors = |bytes: &[u8]| {
        let file = BlendFile::parse(bytes, &ParseOptions::default()).expect("parse");
        extract_scene(&file, 0.0).meshes[0].corner_colors.clone()
    };
    // Byte color on corners: sRGB to linear, alpha as is.
    let byte = vec![255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 0, 255];
    let c = colors(&era3_smooth(&[0, 3], &[("Col", 9, 3, byte.clone())], None)).unwrap();
    assert_eq!(c, vec![[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 128.0 / 255.0], [0.0, 0.0, 0.0, 1.0]]);

    // Float color on points, chosen by `active_color_attribute` over the first one.
    let float = f32s(&[0.1, 0.2, 0.3, 1.0, 0.4, 0.5, 0.6, 1.0, 0.7, 0.8, 0.9, 1.0]);
    let both = [("Col", 9, 3, byte), ("Paint", 10, 0, float)];
    let c = colors(&era3_smooth(&[0, 3], &both, Some("Paint"))).unwrap();
    assert_eq!(c[2], [0.7, 0.8, 0.9, 1.0]);

    // A truncated payload pads with white instead of reading past the block.
    let c = colors(&era3_smooth(&[0, 3], &[("Col", 9, 3, vec![0; 4])], None)).unwrap();
    assert_eq!(c[1], [1.0; 4]);
}
