//! Clean-room synthetic `.blend` writer for unit testing v0 (32/64-bit, LE/BE) and
//! v1 (Blender 5.0+ 17-byte header + `LargeBHead8`) containers as well as all 3 mesh eras.

use crate::header::{BHeadKind, Endianness, FormatVersion};

#[derive(Debug, Clone)]
pub struct SynthField {
    pub type_name: String,
    pub declarator: String,
}

#[derive(Debug, Clone)]
pub struct SynthStruct {
    pub name: String,
    pub fields: Vec<SynthField>,
}

/// Builder for generating valid minimal `.blend` byte buffers in tests.
pub struct SynthBlendBuilder {
    pub format_version: FormatVersion,
    pub pointer_size: usize,
    pub endianness: Endianness,
    pub version_raw: u32,
    types: Vec<(String, u16)>,
    structs: Vec<SynthStruct>,
    blocks: Vec<([u8; 4], u32, u64, usize, Vec<u8>)>,
}

impl SynthBlendBuilder {
    pub fn new_v0(pointer_size: usize, endianness: Endianness, version_raw: u32) -> Self {
        Self {
            format_version: FormatVersion::V0,
            pointer_size,
            endianness,
            version_raw,
            types: Self::default_primitives(),
            structs: Vec::new(),
            blocks: Vec::new(),
        }
    }

    pub fn new_v1_blender5(version_raw: u32) -> Self {
        Self {
            format_version: FormatVersion::V1,
            pointer_size: 8,
            endianness: Endianness::Little,
            version_raw,
            types: Self::default_primitives(),
            structs: Vec::new(),
            blocks: Vec::new(),
        }
    }

    fn default_primitives() -> Vec<(String, u16)> {
        vec![
            ("char".into(), 1),
            ("uchar".into(), 1),
            ("short".into(), 2),
            ("ushort".into(), 2),
            ("int".into(), 4),
            ("uint".into(), 4),
            ("float".into(), 4),
            ("double".into(), 8),
            ("int64_t".into(), 8),
            ("uint64_t".into(), 8),
            ("void".into(), 0),
        ]
    }

    pub fn add_struct(&mut self, name: &str, size: u16, fields: Vec<(&str, &str)>) -> u32 {
        if !self.types.iter().any(|(t, _)| t == name) {
            self.types.push((name.to_string(), size));
        }
        let idx = self.structs.len() as u32;
        self.structs.push(SynthStruct {
            name: name.to_string(),
            fields: fields
                .into_iter()
                .map(|(ty, decl)| SynthField {
                    type_name: ty.to_string(),
                    declarator: decl.to_string(),
                })
                .collect(),
        });
        idx
    }

    pub fn add_block(
        &mut self,
        code: [u8; 4],
        sdna_nr: u32,
        old_ptr: u64,
        count: usize,
        payload: Vec<u8>,
    ) {
        self.blocks.push((code, sdna_nr, old_ptr, count, payload));
    }

    pub fn push_u16(&self, buf: &mut Vec<u8>, v: u16) {
        match self.endianness {
            Endianness::Little => buf.extend_from_slice(&v.to_le_bytes()),
            Endianness::Big => buf.extend_from_slice(&v.to_be_bytes()),
        }
    }

    pub fn push_i32(&self, buf: &mut Vec<u8>, v: i32) {
        match self.endianness {
            Endianness::Little => buf.extend_from_slice(&v.to_le_bytes()),
            Endianness::Big => buf.extend_from_slice(&v.to_be_bytes()),
        }
    }

    pub fn push_u32(&self, buf: &mut Vec<u8>, v: u32) {
        match self.endianness {
            Endianness::Little => buf.extend_from_slice(&v.to_le_bytes()),
            Endianness::Big => buf.extend_from_slice(&v.to_be_bytes()),
        }
    }

    pub fn push_u64(&self, buf: &mut Vec<u8>, v: u64) {
        match self.endianness {
            Endianness::Little => buf.extend_from_slice(&v.to_le_bytes()),
            Endianness::Big => buf.extend_from_slice(&v.to_be_bytes()),
        }
    }

    pub fn push_i64(&self, buf: &mut Vec<u8>, v: i64) {
        match self.endianness {
            Endianness::Little => buf.extend_from_slice(&v.to_le_bytes()),
            Endianness::Big => buf.extend_from_slice(&v.to_be_bytes()),
        }
    }

    pub fn push_f32(&self, buf: &mut Vec<u8>, v: f32) {
        self.push_u32(buf, v.to_bits());
    }

    pub fn push_ptr(&self, buf: &mut Vec<u8>, ptr: u64) {
        if self.pointer_size == 8 {
            self.push_u64(buf, ptr);
        } else {
            self.push_u32(buf, ptr as u32);
        }
    }

    fn bhead_kind(&self) -> BHeadKind {
        match self.format_version {
            FormatVersion::V1 => BHeadKind::LargeBHead8,
            FormatVersion::V0 => {
                if self.pointer_size == 8 {
                    BHeadKind::SmallBHead8
                } else {
                    BHeadKind::BHead4
                }
            }
        }
    }

    fn write_bhead(
        &self,
        out: &mut Vec<u8>,
        code: [u8; 4],
        sdna_nr: u32,
        old_ptr: u64,
        len: usize,
        count: usize,
    ) {
        out.extend_from_slice(&code);
        match self.bhead_kind() {
            BHeadKind::BHead4 => {
                self.push_i32(out, len as i32);
                self.push_u32(out, old_ptr as u32);
                self.push_i32(out, sdna_nr as i32);
                self.push_i32(out, count as i32);
            }
            BHeadKind::SmallBHead8 => {
                self.push_i32(out, len as i32);
                self.push_u64(out, old_ptr);
                self.push_i32(out, sdna_nr as i32);
                self.push_i32(out, count as i32);
            }
            BHeadKind::LargeBHead8 => {
                self.push_i32(out, sdna_nr as i32);
                self.push_u64(out, old_ptr);
                self.push_i64(out, len as i64);
                self.push_i64(out, count as i64);
            }
        }
    }

    fn build_dna1(&self) -> Vec<u8> {
        let mut names: Vec<String> = Vec::new();
        for s in &self.structs {
            for f in &s.fields {
                if !names.contains(&f.declarator) {
                    names.push(f.declarator.clone());
                }
            }
        }

        let mut dna = Vec::new();
        dna.extend_from_slice(b"SDNA");

        // NAME
        dna.extend_from_slice(b"NAME");
        self.push_i32(&mut dna, names.len() as i32);
        for n in &names {
            dna.extend_from_slice(n.as_bytes());
            dna.push(0);
        }
        while dna.len() % 4 != 0 {
            dna.push(0);
        }

        // TYPE
        dna.extend_from_slice(b"TYPE");
        self.push_i32(&mut dna, self.types.len() as i32);
        for (t, _) in &self.types {
            dna.extend_from_slice(t.as_bytes());
            dna.push(0);
        }
        while dna.len() % 4 != 0 {
            dna.push(0);
        }

        // TLEN
        dna.extend_from_slice(b"TLEN");
        for (_, len) in &self.types {
            self.push_u16(&mut dna, *len);
        }
        while dna.len() % 4 != 0 {
            dna.push(0);
        }

        // STRC
        dna.extend_from_slice(b"STRC");
        self.push_i32(&mut dna, self.structs.len() as i32);
        for s in &self.structs {
            let type_idx = self
                .types
                .iter()
                .position(|(t, _)| t == &s.name)
                .expect("struct type registered") as u16;
            self.push_u16(&mut dna, type_idx);
            self.push_u16(&mut dna, s.fields.len() as u16);
            for f in &s.fields {
                let ft = self
                    .types
                    .iter()
                    .position(|(t, _)| t == &f.type_name)
                    .expect("field type registered") as u16;
                let fn_idx = names
                    .iter()
                    .position(|n| n == &f.declarator)
                    .expect("field name registered") as u16;
                self.push_u16(&mut dna, ft);
                self.push_u16(&mut dna, fn_idx);
            }
        }
        dna
    }

    pub fn build(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"BLENDER");
        let endian_ch = match self.endianness {
            Endianness::Little => b'v',
            Endianness::Big => b'V',
        };
        match self.format_version {
            FormatVersion::V0 => {
                out.push(if self.pointer_size == 8 { b'-' } else { b'_' });
                out.push(endian_ch);
                out.extend_from_slice(format!("{:03}", self.version_raw).as_bytes());
            }
            FormatVersion::V1 => {
                out.extend_from_slice(b"17-01");
                out.push(endian_ch);
                out.extend_from_slice(format!("{:04}", self.version_raw).as_bytes());
            }
        }

        for (code, sdna_nr, old_ptr, count, payload) in &self.blocks {
            self.write_bhead(&mut out, *code, *sdna_nr, *old_ptr, payload.len(), *count);
            out.extend_from_slice(payload);
        }

        let dna1 = self.build_dna1();
        self.write_bhead(&mut out, *b"DNA1", 0, 0, dna1.len(), 1);
        out.extend_from_slice(&dna1);

        self.write_bhead(&mut out, *b"ENDB", 0, 0, 0, 0);
        out
    }
}
