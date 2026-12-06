//! `blend-dna`: Clean-room, pure-Rust `.blend` container, decompression,
//! `BHead` v0/v1, per-ID `DATA` pointer table, and `DNA1` SDNA reader.

pub mod block;
pub mod decompress;
pub mod error;
pub mod file;
pub mod header;
pub mod sdna;
pub mod synth;
pub mod view;

pub use block::{BlockHeader, BlockId, Thumbnail};
pub use decompress::{detect_compression, Compression};
pub use error::DnaError;
pub use file::{BlendFile, ParseOptions};
pub use header::{BHeadKind, Endianness, FileHeader, FormatVersion};
pub use sdna::{FieldLayout, Sdna, StructDef};
pub use view::{ListBaseIter, StructView};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::SynthBlendBuilder;

    fn make_simple_v1_blend() -> Vec<u8> {
        let mut b = SynthBlendBuilder::new_v1_blender5(500);
        let id_nr = b.add_struct("ID", 64, vec![("char", "name[64]")]);
        let item_nr = b.add_struct(
            "TestObj",
            80,
            vec![("ID", "id"), ("float", "loc[3]"), ("void", "*data")],
        );
        let _ = id_nr;

        let mut obj_payload = vec![0u8; 80];
        obj_payload[..6].copy_from_slice(b"OBCube");
        // loc at offset 64..76
        obj_payload[64..68].copy_from_slice(&1.5f32.to_le_bytes());
        obj_payload[68..72].copy_from_slice(&2.5f32.to_le_bytes());
        obj_payload[72..76].copy_from_slice(&(-3.0f32).to_le_bytes());
        // pad? wait: ID(64) + float[3](12) = 76, ptr at 76..84 -> make struct size 84
        let _ = item_nr;

        let mut b2 = SynthBlendBuilder::new_v1_blender5(500);
        b2.add_struct("ID", 64, vec![("char", "name[64]")]);
        let obj_nr = b2.add_struct(
            "TestObj",
            84,
            vec![("ID", "id"), ("float", "loc[3]"), ("void", "*data")],
        );
        let payload_nr = b2.add_struct("Payload", 4, vec![("int", "val")]);

        // Two objects that each own a DATA block with the EXACT SAME synthetic old_ptr = 1!
        for (i, (name, val)) in [(b"OBOne\0", 111i32), (b"OBTwo\0", 222i32)]
            .into_iter()
            .enumerate()
        {
            let mut ob = vec![0u8; 84];
            ob[..name.len()].copy_from_slice(name);
            ob[64..68].copy_from_slice(&(i as f32).to_le_bytes());
            ob[76..84].copy_from_slice(&1u64.to_le_bytes()); // points to DATA old_ptr = 1
            b2.add_block(*b"OB\0\0", obj_nr, 0x1000 + i as u64 * 0x100, 1, ob);
            b2.add_block(*b"DATA", payload_nr, 1, 1, val.to_le_bytes().to_vec());
        }

        // Add a 2x2 TEST thumbnail
        let mut thumb = Vec::new();
        thumb.extend_from_slice(&2i32.to_le_bytes());
        thumb.extend_from_slice(&2i32.to_le_bytes());
        // bottom row: red, green; top row: blue, white
        thumb.extend_from_slice(&[255, 0, 0, 255, 0, 255, 0, 255]);
        thumb.extend_from_slice(&[0, 0, 255, 255, 255, 255, 255, 255]);
        b2.add_block(*b"TEST", 0, 0, 1, thumb);

        b2.build()
    }

    #[test]
    fn parses_v1_large_bhead8_and_scoped_data_blocks() {
        let bytes = make_simple_v1_blend();
        let file = BlendFile::parse(&bytes, &ParseOptions::default()).expect("parse v1");
        assert_eq!(file.header().format_version, FormatVersion::V1);
        assert_eq!(file.header().bhead_kind, BHeadKind::LargeBHead8);
        assert_eq!(file.header().version_raw, 500);
        assert_eq!(file.header().version_string, "5.0");

        let obs: Vec<_> = file.blocks_by_code(b"OB\0\0").collect();
        assert_eq!(obs.len(), 2);

        let v0 = file.block_view(obs[0]).unwrap();
        assert_eq!(v0.id_name().as_deref(), Some("One"));
        assert_eq!(
            v0.deref_struct("data").unwrap().get_i32("val"),
            Some(111)
        );

        let v1 = file.block_view(obs[1]).unwrap();
        assert_eq!(v1.id_name().as_deref(), Some("Two"));
        assert_eq!(
            v1.deref_struct("data").unwrap().get_i32("val"),
            Some(222)
        );

        // Verify TEST thumbnail was flipped top-to-bottom
        let thumb = file.thumbnail().expect("thumbnail");
        assert_eq!((thumb.width, thumb.height), (2, 2));
        // First pixel of top row should be blue (0, 0, 255, 255)
        assert_eq!(&thumb.rgba[0..4], &[0, 0, 255, 255]);
        // First pixel of bottom row should be red (255, 0, 0, 255)
        assert_eq!(&thumb.rgba[8..12], &[255, 0, 0, 255]);
    }

    #[test]
    fn parses_v0_32bit_big_endian() {
        let mut b = SynthBlendBuilder::new_v0(4, Endianness::Big, 293);
        let nr = b.add_struct("Pair", 8, vec![("int", "a"), ("float", "b")]);
        let mut payload = Vec::new();
        b.push_i32(&mut payload, 42);
        b.push_f32(&mut payload, 3.25);
        b.add_block(*b"OB\0\0", nr, 0x2000, 1, payload);
        let bytes = b.build();

        let file = BlendFile::parse(&bytes, &ParseOptions::default()).expect("parse v0 BE");
        assert_eq!(file.header().format_version, FormatVersion::V0);
        assert_eq!(file.header().bhead_kind, BHeadKind::BHead4);
        assert_eq!(file.header().endianness, Endianness::Big);
        assert_eq!(file.header().pointer_size, 4);
        let ob = file.blocks_by_code(b"OB\0\0").next().unwrap();
        let view = file.block_view(ob).unwrap();
        assert_eq!(view.get_i32("a"), Some(42));
        assert_eq!(view.get_f32("b"), Some(3.25));
    }

    #[test]
    fn parses_gzip_compressed_blend() {
        let raw = make_simple_v1_blend();
        // Wrap raw bytes in an RFC 1952 gzip container using miniz_oxide deflate
        let deflated = miniz_oxide::deflate::compress_to_vec(&raw, 6);
        let mut gz = Vec::new();
        gz.extend_from_slice(&[0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 3]);
        gz.extend_from_slice(&deflated);
        gz.extend_from_slice(&[0u8; 8]); // dummy CRC32 + ISIZE trailer

        let file = BlendFile::parse(&gz, &ParseOptions::default()).expect("parse gzip");
        assert_eq!(file.compression(), Compression::Gzip);
        assert_eq!(file.header().version_raw, 500);
        assert_eq!(file.blocks_by_code(b"OB\0\0").count(), 2);
    }

    #[test]
    fn enforces_decompressed_size_budget() {
        let raw = make_simple_v1_blend();
        let opts = ParseOptions {
            max_decompressed_bytes: 32,
            ..Default::default()
        };
        let err = BlendFile::parse(&raw, &opts).err().expect("must fail");
        assert!(matches!(err, DnaError::BudgetExceeded { .. }));
    }

    #[test]
    fn never_panics_on_truncation_or_corruption() {
        let raw = make_simple_v1_blend();
        // Every prefix truncation must cleanly return Ok or Err without panicking
        for len in 0..raw.len() {
            let _ = BlendFile::parse(&raw[..len], &ParseOptions::default());
        }
        // Deterministic bit-flips and random garbage
        let mut seed: u64 = 0xDEAD_BEEF_CAFE_BABE;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u8
        };
        for _ in 0..200 {
            let mut mutated = raw.clone();
            let flips = (next_u8() as usize % 8) + 1;
            for _ in 0..flips {
                let idx = (next_u8() as usize * 17) % mutated.len();
                mutated[idx] ^= next_u8().max(1);
            }
            let _ = BlendFile::parse(&mutated, &ParseOptions::default());
        }
    }
}
