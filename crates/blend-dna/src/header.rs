use serde::Serialize;

use crate::error::DnaError;

/// Byte order of `.blend` numeric fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Endianness {
    Little,
    Big,
}

/// `.blend` container header format version.
///
/// - `V0`: 12-byte header (Blender ≤ 4.5), using `BHead4` or `SmallBHead8`.
/// - `V1`: 17-byte header (Blender 5.0+), using `LargeBHead8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum FormatVersion {
    V0 = 0,
    V1 = 1,
}

/// On-disk block header layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum BHeadKind {
    /// 20 bytes: `code[4] | len: i32 | old: u32 | sdna_nr: i32 | nr: i32`
    BHead4,
    /// 24 bytes: `code[4] | len: i32 | old: u64 | sdna_nr: i32 | nr: i32`
    SmallBHead8,
    /// 32 bytes: `code[4] | sdna_nr: i32 | old: u64 | len: i64 | nr: i64`
    LargeBHead8,
}

impl BHeadKind {
    pub const fn byte_size(self) -> usize {
        match self {
            BHeadKind::BHead4 => 20,
            BHeadKind::SmallBHead8 => 24,
            BHeadKind::LargeBHead8 => 32,
        }
    }
}

/// Parsed `.blend` file header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FileHeader {
    pub format_version: FormatVersion,
    pub pointer_size: usize,
    pub endianness: Endianness,
    /// Raw numeric version from header (e.g. `306` for 3.6, `402` for 4.2, `500` for 5.0).
    pub version_raw: u32,
    /// Human-readable version string (e.g. `"4.0"`, `"4.2"`, `"5.0"`).
    pub version_string: String,
    pub bhead_kind: BHeadKind,
    pub header_len: usize,
}

impl FileHeader {
    pub fn read_u16(&self, b: &[u8]) -> u16 {
        let arr = [b[0], b[1]];
        match self.endianness {
            Endianness::Little => u16::from_le_bytes(arr),
            Endianness::Big => u16::from_be_bytes(arr),
        }
    }

    pub fn read_i16(&self, b: &[u8]) -> i16 {
        self.read_u16(b) as i16
    }

    pub fn read_u32(&self, b: &[u8]) -> u32 {
        let arr = [b[0], b[1], b[2], b[3]];
        match self.endianness {
            Endianness::Little => u32::from_le_bytes(arr),
            Endianness::Big => u32::from_be_bytes(arr),
        }
    }

    pub fn read_i32(&self, b: &[u8]) -> i32 {
        self.read_u32(b) as i32
    }

    pub fn read_u64(&self, b: &[u8]) -> u64 {
        let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
        match self.endianness {
            Endianness::Little => u64::from_le_bytes(arr),
            Endianness::Big => u64::from_be_bytes(arr),
        }
    }

    pub fn read_i64(&self, b: &[u8]) -> i64 {
        self.read_u64(b) as i64
    }

    pub fn read_f32(&self, b: &[u8]) -> f32 {
        f32::from_bits(self.read_u32(b))
    }

    pub fn read_f64(&self, b: &[u8]) -> f64 {
        f64::from_bits(self.read_u64(b))
    }

    pub fn read_ptr(&self, b: &[u8]) -> u64 {
        if self.pointer_size == 8 {
            self.read_u64(b)
        } else {
            self.read_u32(b) as u64
        }
    }
}

fn format_version_string(raw: u32) -> String {
    let major = raw / 100;
    let minor = raw % 100;
    format!("{major}.{minor}")
}

fn parse_ascii_u32(bytes: &[u8]) -> Result<u32, DnaError> {
    let s = std::str::from_utf8(bytes)
        .map_err(|_| DnaError::InvalidHeader("non-UTF8 digits in header".into()))?;
    s.parse::<u32>()
        .map_err(|_| DnaError::InvalidHeader(format!("invalid numeric field '{s}' in header")))
}

/// Parses either a v0 (12-byte, Blender ≤ 4.5) or v1 (17-byte, Blender 5.0+) `.blend` header.
pub fn parse_header(data: &[u8]) -> Result<FileHeader, DnaError> {
    if data.len() < 12 {
        return Err(DnaError::UnexpectedEof {
            context: "file header",
        });
    }
    if &data[0..7] != b"BLENDER" {
        return Err(DnaError::InvalidMagic);
    }

    match data[7] {
        b'-' | b'_' => {
            // Format v0 (12 bytes)
            let pointer_size = if data[7] == b'-' { 8 } else { 4 };
            let endianness = match data[8] {
                b'v' => Endianness::Little,
                b'V' => Endianness::Big,
                other => {
                    return Err(DnaError::InvalidHeader(format!(
                        "unexpected v0 endianness marker 0x{other:02X}"
                    )));
                }
            };
            let version_raw = parse_ascii_u32(&data[9..12])?;
            let bhead_kind = if pointer_size == 8 {
                BHeadKind::SmallBHead8
            } else {
                BHeadKind::BHead4
            };
            Ok(FileHeader {
                format_version: FormatVersion::V0,
                pointer_size,
                endianness,
                version_raw,
                version_string: format_version_string(version_raw),
                bhead_kind,
                header_len: 12,
            })
        }
        b'0'..=b'9' => {
            // Format v1 (Blender 5.0+, 17 bytes: "BLENDER" + "17" + "-" + "01" + "v" + "0500")
            if data.len() < 17 {
                return Err(DnaError::UnexpectedEof {
                    context: "v1 file header",
                });
            }
            let header_len = parse_ascii_u32(&data[7..9])? as usize;
            if header_len < 17 || header_len > data.len() {
                return Err(DnaError::InvalidHeader(format!(
                    "invalid v1 header length {header_len}"
                )));
            }
            if data[9] != b'-' {
                return Err(DnaError::InvalidHeader(format!(
                    "expected '-' at v1 header offset 9, got 0x{:02X}",
                    data[9]
                )));
            }
            let fmt_ver = parse_ascii_u32(&data[10..12])?;
            if fmt_ver != 1 {
                return Err(DnaError::InvalidHeader(format!(
                    "unsupported blend container format version {fmt_ver}"
                )));
            }
            let endianness = match data[12] {
                b'v' => Endianness::Little,
                b'V' => Endianness::Big,
                other => {
                    return Err(DnaError::InvalidHeader(format!(
                        "unexpected v1 endianness marker 0x{other:02X}"
                    )));
                }
            };
            let version_raw = parse_ascii_u32(&data[13..17])?;
            Ok(FileHeader {
                format_version: FormatVersion::V1,
                pointer_size: 8,
                endianness,
                version_raw,
                version_string: format_version_string(version_raw),
                bhead_kind: BHeadKind::LargeBHead8,
                header_len,
            })
        }
        other => Err(DnaError::InvalidHeader(format!(
            "unexpected header byte at offset 7: 0x{other:02X}"
        ))),
    }
}
