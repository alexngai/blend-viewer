use crate::error::DnaError;
use crate::header::{BHeadKind, FileHeader};

/// Index of a parsed block inside [`crate::BlendFile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockId(pub usize);

/// Normalized block header covering `BHead4`, `SmallBHead8`, and `LargeBHead8`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockHeader {
    pub id: BlockId,
    pub code: [u8; 4],
    pub sdna_nr: u32,
    pub old_ptr: u64,
    pub byte_len: usize,
    pub count: usize,
    pub data_offset: usize,
    /// For `DATA` blocks, the immediately preceding non-`DATA` ID block that owns it.
    pub owner_id: Option<BlockId>,
}

impl BlockHeader {
    /// Returns the trimmed ASCII code (e.g. `"OB"`, `"ME"`, `"DATA"`, `"DNA1"`).
    pub fn code_str(&self) -> String {
        let end = self
            .code
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.code.len());
        String::from_utf8_lossy(&self.code[..end]).into_owned()
    }

    pub fn is_data(&self) -> bool {
        &self.code == b"DATA"
    }

    pub fn is_dna1(&self) -> bool {
        &self.code == b"DNA1"
    }

    pub fn is_endb(&self) -> bool {
        &self.code == b"ENDB"
    }

    pub fn is_test(&self) -> bool {
        &self.code == b"TEST"
    }

    /// True for top-level ID/meta blocks that establish ownership scope for following `DATA` blocks.
    pub fn is_id_owner(&self) -> bool {
        !self.is_data()
            && !self.is_dna1()
            && !self.is_endb()
            && !self.is_test()
            && &self.code != b"REND"
            && &self.code != b"GLOB"
    }
}

/// Decoded Blender `TEST` embedded preview thumbnail (RGBA, top-to-bottom).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Thumbnail {
    pub width: u32,
    pub height: u32,
    /// Row-major top-to-bottom RGBA8 pixels (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
}

/// Scans all block headers starting after `header.header_len` until `ENDB` or EOF.
pub fn parse_blocks(
    data: &[u8],
    header: &FileHeader,
    max_blocks: usize,
) -> Result<Vec<BlockHeader>, DnaError> {
    let bhead_size = header.bhead_kind.byte_size();
    let mut pos = header.header_len;
    let mut blocks = Vec::new();
    let mut current_owner: Option<BlockId> = None;

    while pos < data.len() {
        if blocks.len() >= max_blocks {
            return Err(DnaError::BudgetExceeded {
                kind: "block count",
                limit: max_blocks,
                actual: blocks.len() + 1,
            });
        }
        if data.len() - pos < bhead_size {
            return Err(DnaError::InvalidBlock {
                offset: pos,
                reason: "truncated block header",
            });
        }
        let h = &data[pos..pos + bhead_size];
        let code = [h[0], h[1], h[2], h[3]];

        let (sdna_nr_i64, old_ptr, len_i64, nr_i64) = match header.bhead_kind {
            BHeadKind::BHead4 => {
                // code[4] | len: i32 | old: u32 | sdna_nr: i32 | nr: i32
                let len = header.read_i32(&h[4..8]) as i64;
                let old = header.read_u32(&h[8..12]) as u64;
                let sdna = header.read_i32(&h[12..16]) as i64;
                let nr = header.read_i32(&h[16..20]) as i64;
                (sdna, old, len, nr)
            }
            BHeadKind::SmallBHead8 => {
                // code[4] | len: i32 | old: u64 | sdna_nr: i32 | nr: i32
                let len = header.read_i32(&h[4..8]) as i64;
                let old = header.read_u64(&h[8..16]);
                let sdna = header.read_i32(&h[16..20]) as i64;
                let nr = header.read_i32(&h[20..24]) as i64;
                (sdna, old, len, nr)
            }
            BHeadKind::LargeBHead8 => {
                // code[4] | sdna_nr: i32 | old: u64 | len: i64 | nr: i64
                let sdna = header.read_i32(&h[4..8]) as i64;
                let old = header.read_u64(&h[8..16]);
                let len = header.read_i64(&h[16..24]);
                let nr = header.read_i64(&h[24..32]);
                (sdna, old, len, nr)
            }
        };

        if len_i64 < 0 {
            return Err(DnaError::InvalidBlock {
                offset: pos,
                reason: "negative block byte length",
            });
        }
        if nr_i64 < 0 {
            return Err(DnaError::InvalidBlock {
                offset: pos,
                reason: "negative block element count",
            });
        }
        if sdna_nr_i64 < 0 {
            return Err(DnaError::InvalidBlock {
                offset: pos,
                reason: "negative sdna_nr",
            });
        }

        let byte_len = usize::try_from(len_i64).map_err(|_| DnaError::InvalidBlock {
            offset: pos,
            reason: "block byte length overflow",
        })?;
        let count = usize::try_from(nr_i64).map_err(|_| DnaError::InvalidBlock {
            offset: pos,
            reason: "block count overflow",
        })?;
        let sdna_nr = u32::try_from(sdna_nr_i64).map_err(|_| DnaError::InvalidBlock {
            offset: pos,
            reason: "sdna_nr overflow",
        })?;

        let data_offset = pos + bhead_size;
        let next_pos = data_offset
            .checked_add(byte_len)
            .ok_or(DnaError::InvalidBlock {
                offset: pos,
                reason: "block end offset overflow",
            })?;
        if next_pos > data.len() {
            return Err(DnaError::InvalidBlock {
                offset: pos,
                reason: "block payload extends past EOF",
            });
        }

        let id = BlockId(blocks.len());
        let is_data = &code == b"DATA";
        let owner_id = if is_data { current_owner } else { None };

        let block = BlockHeader {
            id,
            code,
            sdna_nr,
            old_ptr,
            byte_len,
            count,
            data_offset,
            owner_id,
        };

        let is_endb = block.is_endb();
        if block.is_id_owner() {
            current_owner = Some(id);
        } else if &code == b"GLOB" || &code == b"REND" {
            // GLOB / REND can also own following DATA blocks if any
            current_owner = Some(id);
        }

        blocks.push(block);
        pos = next_pos;

        if is_endb {
            break;
        }
    }

    Ok(blocks)
}

/// Parses Blender's `TEST` embedded RGBA preview thumbnail block.
///
/// Blender stores pixels bottom-to-top; this function flips rows to top-to-bottom RGBA8.
pub fn parse_thumbnail(payload: &[u8], header: &FileHeader) -> Option<Thumbnail> {
    if payload.len() < 8 {
        return None;
    }
    let w = header.read_i32(&payload[0..4]);
    let h = header.read_i32(&payload[4..8]);
    if w <= 0 || h <= 0 || w > 4096 || h > 4096 {
        return None;
    }
    let width = w as u32;
    let height = h as u32;
    let pixel_bytes = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)?;
    if payload.len() < 8usize.checked_add(pixel_bytes)? {
        return None;
    }
    let src = &payload[8..8 + pixel_bytes];
    let row_bytes = (width as usize) * 4;
    let mut rgba = vec![0u8; pixel_bytes];
    for y in 0..(height as usize) {
        let src_row = (height as usize - 1 - y) * row_bytes;
        let dst_row = y * row_bytes;
        rgba[dst_row..dst_row + row_bytes].copy_from_slice(&src[src_row..src_row + row_bytes]);
    }
    Some(Thumbnail {
        width,
        height,
        rgba,
    })
}
