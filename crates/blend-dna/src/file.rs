use std::borrow::Cow;
use std::collections::HashMap;

use crate::block::{parse_blocks, parse_thumbnail, BlockHeader, BlockId, Thumbnail};
use crate::decompress::{decompress_if_needed, Compression};
use crate::error::DnaError;
use crate::header::{parse_header, FileHeader};
use crate::sdna::Sdna;
use crate::view::StructView;

/// Configurable resource limits enforced during decompression and parsing.
#[derive(Debug, Clone)]
pub struct ParseOptions {
    /// Maximum allowed decompressed `.blend` byte length (default: 256 MiB).
    pub max_decompressed_bytes: usize,
    /// Maximum allowed block count (default: 2,000,000).
    pub max_blocks: usize,
    /// Maximum allowed SDNA struct count (default: 65,536).
    pub max_sdna_structs: usize,
}

impl Default for ParseOptions {
    fn default() -> Self {
        Self {
            max_decompressed_bytes: 256 * 1024 * 1024,
            max_blocks: 2_000_000,
            max_sdna_structs: 65_536,
        }
    }
}

/// Parsed `.blend` file with per-ID scoped `DATA` pointer resolution and SDNA schema.
pub struct BlendFile<'a> {
    data: Cow<'a, [u8]>,
    compression: Compression,
    header: FileHeader,
    blocks: Vec<BlockHeader>,
    sdna: Sdna,
    /// Globally unique top-level ID blocks keyed by their `old_ptr`.
    id_blocks: HashMap<u64, BlockId>,
    /// `DATA` blocks scoped to their owning ID block `(owner_id, old_ptr)`.
    owned_data: HashMap<(BlockId, u64), BlockId>,
    /// Fallback for unique `DATA` blocks referenced across IDs (only populated when unique).
    unique_data_fallback: HashMap<u64, Option<BlockId>>,
}

impl<'a> BlendFile<'a> {
    /// Parses a `.blend` byte slice (uncompressed, gzip, or seekable/concatenated zstd).
    pub fn parse(bytes: &'a [u8], options: &ParseOptions) -> Result<Self, DnaError> {
        let (data, compression) = decompress_if_needed(bytes, options.max_decompressed_bytes)?;
        let header = parse_header(&data)?;
        let blocks = parse_blocks(&data, &header, options.max_blocks)?;

        let dna_block = blocks
            .iter()
            .rev()
            .find(|b| b.is_dna1())
            .ok_or(DnaError::MissingDna1)?;
        let dna_payload = &data[dna_block.data_offset..dna_block.data_offset + dna_block.byte_len];
        let sdna = Sdna::parse(dna_payload, &header, options.max_sdna_structs)?;

        let mut id_blocks = HashMap::new();
        let mut owned_data = HashMap::new();
        let mut unique_data_fallback: HashMap<u64, Option<BlockId>> = HashMap::new();

        for b in &blocks {
            if b.old_ptr == 0 {
                continue;
            }
            if b.is_data() {
                if let Some(owner) = b.owner_id {
                    owned_data.insert((owner, b.old_ptr), b.id);
                }
                unique_data_fallback
                    .entry(b.old_ptr)
                    .and_modify(|slot| *slot = None)
                    .or_insert(Some(b.id));
            } else if !b.is_dna1() && !b.is_endb() && !b.is_test() {
                id_blocks.insert(b.old_ptr, b.id);
            }
        }

        Ok(Self {
            data,
            compression,
            header,
            blocks,
            sdna,
            id_blocks,
            owned_data,
            unique_data_fallback,
        })
    }

    pub fn compression(&self) -> Compression {
        self.compression
    }

    pub fn header(&self) -> &FileHeader {
        &self.header
    }

    pub fn sdna(&self) -> &Sdna {
        &self.sdna
    }

    pub fn decompressed_len(&self) -> usize {
        self.data.len()
    }

    pub fn blocks(&self) -> &[BlockHeader] {
        &self.blocks
    }

    pub fn block(&self, id: BlockId) -> &BlockHeader {
        &self.blocks[id.0]
    }

    pub fn block_data(&self, id: BlockId) -> &[u8] {
        let b = &self.blocks[id.0];
        &self.data[b.data_offset..b.data_offset + b.byte_len]
    }

    /// Iterates all blocks matching a 2- or 4-character block code (e.g. `b"OB\0\0"` or `b"DATA"`).
    pub fn blocks_by_code<'b>(&'b self, code: &'b [u8; 4]) -> impl Iterator<Item = BlockId> + 'b {
        self.blocks
            .iter()
            .filter(move |b| &b.code == code)
            .map(|b| b.id)
    }

    /// Resolves a Blender `old_ptr` using per-ID `DATA` scoping first, then global ID blocks,
    /// and finally unique `DATA` fallback if unambiguously unique.
    pub fn resolve_ptr(&self, owner: Option<BlockId>, ptr: u64) -> Option<BlockId> {
        if ptr == 0 {
            return None;
        }
        if let Some(owner_id) = owner {
            if let Some(&bid) = self.owned_data.get(&(owner_id, ptr)) {
                return Some(bid);
            }
        }
        if let Some(&bid) = self.id_blocks.get(&ptr) {
            return Some(bid);
        }
        self.unique_data_fallback.get(&ptr).copied().flatten()
    }

    /// Determines the ownership scope to propagate when traversing fields of `id`.
    fn scope_for_block(&self, id: BlockId) -> Option<BlockId> {
        let b = &self.blocks[id.0];
        if b.is_data() {
            b.owner_id
        } else {
            Some(id)
        }
    }

    /// Views the first element (`index = 0`) of a block using its own `sdna_nr`.
    pub fn block_view(&self, id: BlockId) -> Option<StructView<'_>> {
        self.block_view_at(id, 0)
    }

    /// Views element `index` of a block using its own `sdna_nr`.
    pub fn block_view_at(&self, id: BlockId, index: usize) -> Option<StructView<'_>> {
        let b = self.blocks.get(id.0)?;
        let sdef = self.sdna.struct_by_nr(b.sdna_nr)?;
        let start = index.checked_mul(sdef.size)?;
        let end = start.checked_add(sdef.size)?;
        let payload = self.block_data(id);
        let slice = payload.get(start..end)?;
        Some(StructView::new(self, self.scope_for_block(id), sdef, slice))
    }

    /// Views element `index` of a block using an explicitly named SDNA struct.
    pub fn block_view_as(
        &self,
        id: BlockId,
        struct_name: &str,
        index: usize,
    ) -> Option<StructView<'_>> {
        let sdef = self.sdna.struct_by_name(struct_name)?;
        let start = index.checked_mul(sdef.size)?;
        let end = start.checked_add(sdef.size)?;
        let payload = self.block_data(id);
        let slice = payload.get(start..end)?;
        Some(StructView::new(self, self.scope_for_block(id), sdef, slice))
    }

    /// Reads an array of raw pointers stored directly in a block (e.g. `Mesh.mat` `Material**`).
    pub fn block_ptrs(&self, id: BlockId) -> Vec<u64> {
        let payload = self.block_data(id);
        let ps = self.header.pointer_size;
        let n = payload.len() / ps;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(self.header.read_ptr(&payload[i * ps..i * ps + ps]));
        }
        out
    }

    /// Reads all little/big-endian `f32` values from a raw block payload.
    pub fn block_f32s(&self, id: BlockId) -> Vec<f32> {
        let payload = self.block_data(id);
        let n = payload.len() / 4;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(self.header.read_f32(&payload[i * 4..i * 4 + 4]));
        }
        out
    }

    /// Reads all little/big-endian `i32` values from a raw block payload.
    pub fn block_i32s(&self, id: BlockId) -> Vec<i32> {
        let payload = self.block_data(id);
        let n = payload.len() / 4;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(self.header.read_i32(&payload[i * 4..i * 4 + 4]));
        }
        out
    }

    /// Extracts Blender's embedded `TEST` RGBA thumbnail if present and valid.
    pub fn thumbnail(&self) -> Option<Thumbnail> {
        let bid = self.blocks.iter().find(|b| b.is_test())?.id;
        parse_thumbnail(self.block_data(bid), &self.header)
    }

    /// Extracts Blender's `FileGlobal.subversion` patch number if a `GLOB` block is present.
    pub fn subversion(&self) -> Option<i32> {
        let bid = self.blocks_by_code(b"GLOB").next()?;
        let view = self.block_view(bid)?;
        view.get_int_any("subversion").map(|v| v as i32)
    }

    /// Returns a formatted Blender version string including subversion when available
    /// (e.g. `"4.0.2"` or `"5.0.0"`).
    pub fn full_version_string(&self) -> String {
        match self.subversion() {
            Some(sub) if sub >= 0 => format!("{}.{sub}", self.header.version_string),
            _ => self.header.version_string.clone(),
        }
    }
}
