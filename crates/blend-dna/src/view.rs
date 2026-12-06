use std::collections::HashSet;

use crate::block::BlockId;
use crate::file::BlendFile;
use crate::sdna::{FieldLayout, StructDef};

/// Typed zero-copy view over a single SDNA struct instance inside a [`BlendFile`].
#[derive(Clone, Copy)]
pub struct StructView<'a> {
    blend: &'a BlendFile<'a>,
    owner_id: Option<BlockId>,
    struct_def: &'a StructDef,
    bytes: &'a [u8],
}

impl<'a> StructView<'a> {
    pub(crate) fn new(
        blend: &'a BlendFile<'a>,
        owner_id: Option<BlockId>,
        struct_def: &'a StructDef,
        bytes: &'a [u8],
    ) -> Self {
        Self {
            blend,
            owner_id,
            struct_def,
            bytes,
        }
    }

    pub fn blend(&self) -> &'a BlendFile<'a> {
        self.blend
    }

    pub fn owner_id(&self) -> Option<BlockId> {
        self.owner_id
    }

    pub fn struct_def(&self) -> &'a StructDef {
        self.struct_def
    }

    pub fn struct_name(&self) -> &'a str {
        &self.struct_def.name
    }

    pub fn raw_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Resolves a field path (supporting dotted embedded structs like `"id.name"`).
    pub fn resolve_field(&self, path: &str) -> Option<(StructView<'a>, &'a FieldLayout)> {
        let mut current = *self;
        let mut parts = path.split('.').peekable();
        while let Some(part) = parts.next() {
            let field = current.struct_def.field(part)?;
            if parts.peek().is_none() {
                return Some((current, field));
            }
            if field.is_pointer {
                return None;
            }
            let sub_idx = field.struct_idx?;
            let sub_def = self.blend.sdna().structs.get(sub_idx)?;
            let end = field.offset.checked_add(field.size)?;
            if end > current.bytes.len() {
                return None;
            }
            current = StructView::new(
                self.blend,
                current.owner_id,
                sub_def,
                &current.bytes[field.offset..end],
            );
        }
        None
    }

    pub fn has_field(&self, path: &str) -> bool {
        self.resolve_field(path).is_some()
    }

    pub fn sub_struct(&self, path: &str) -> Option<StructView<'a>> {
        let (parent, field) = self.resolve_field(path)?;
        if field.is_pointer {
            return None;
        }
        let sub_idx = field.struct_idx?;
        let sub_def = self.blend.sdna().structs.get(sub_idx)?;
        let end = field.offset.checked_add(field.size)?;
        if end > parent.bytes.len() {
            return None;
        }
        Some(StructView::new(
            self.blend,
            parent.owner_id,
            sub_def,
            &parent.bytes[field.offset..end],
        ))
    }

    pub fn get_bytes(&self, path: &str) -> Option<&'a [u8]> {
        let (parent, field) = self.resolve_field(path)?;
        let end = field.offset.checked_add(field.size)?;
        parent.bytes.get(field.offset..end)
    }

    pub fn get_i8(&self, path: &str) -> Option<i8> {
        let b = self.get_bytes(path)?;
        b.first().map(|&v| v as i8)
    }

    pub fn get_u8(&self, path: &str) -> Option<u8> {
        let b = self.get_bytes(path)?;
        b.first().copied()
    }

    pub fn get_i16(&self, path: &str) -> Option<i16> {
        let b = self.get_bytes(path)?;
        if b.len() < 2 {
            return None;
        }
        Some(self.blend.header().read_i16(&b[..2]))
    }

    pub fn get_u16(&self, path: &str) -> Option<u16> {
        let b = self.get_bytes(path)?;
        if b.len() < 2 {
            return None;
        }
        Some(self.blend.header().read_u16(&b[..2]))
    }

    pub fn get_i32(&self, path: &str) -> Option<i32> {
        let b = self.get_bytes(path)?;
        if b.len() < 4 {
            return None;
        }
        Some(self.blend.header().read_i32(&b[..4]))
    }

    pub fn get_u32(&self, path: &str) -> Option<u32> {
        let b = self.get_bytes(path)?;
        if b.len() < 4 {
            return None;
        }
        Some(self.blend.header().read_u32(&b[..4]))
    }

    pub fn get_i64(&self, path: &str) -> Option<i64> {
        let b = self.get_bytes(path)?;
        if b.len() < 8 {
            return None;
        }
        Some(self.blend.header().read_i64(&b[..8]))
    }

    pub fn get_u64(&self, path: &str) -> Option<u64> {
        let b = self.get_bytes(path)?;
        if b.len() < 8 {
            return None;
        }
        Some(self.blend.header().read_u64(&b[..8]))
    }

    /// Reads an integer field regardless of whether its SDNA storage type is
    /// `char`, `short`, `int`, or `int64_t`.
    pub fn get_int_any(&self, path: &str) -> Option<i64> {
        let (parent, field) = self.resolve_field(path)?;
        let end = field.offset.checked_add(field.elem_size)?;
        let b = parent.bytes.get(field.offset..end)?;
        let h = self.blend.header();
        match field.elem_size {
            1 => Some(b[0] as i8 as i64),
            2 => Some(h.read_i16(b) as i64),
            4 => Some(h.read_i32(b) as i64),
            8 => Some(h.read_i64(b)),
            _ => None,
        }
    }

    pub fn get_f32(&self, path: &str) -> Option<f32> {
        let b = self.get_bytes(path)?;
        if b.len() < 4 {
            return None;
        }
        Some(self.blend.header().read_f32(&b[..4]))
    }

    pub fn get_f64(&self, path: &str) -> Option<f64> {
        let b = self.get_bytes(path)?;
        if b.len() < 8 {
            return None;
        }
        Some(self.blend.header().read_f64(&b[..8]))
    }

    pub fn get_f32_array<const N: usize>(&self, path: &str) -> Option<[f32; N]> {
        let b = self.get_bytes(path)?;
        if b.len() < N * 4 {
            return None;
        }
        let h = self.blend.header();
        let mut out = [0.0f32; N];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = h.read_f32(&b[i * 4..i * 4 + 4]);
        }
        Some(out)
    }

    pub fn get_f32_vec(&self, path: &str) -> Option<Vec<f32>> {
        let (parent, field) = self.resolve_field(path)?;
        if field.elem_size != 4 {
            return None;
        }
        let end = field.offset.checked_add(field.size)?;
        let b = parent.bytes.get(field.offset..end)?;
        let h = self.blend.header();
        let mut out = Vec::with_capacity(field.array_len);
        for i in 0..field.array_len {
            out.push(h.read_f32(&b[i * 4..i * 4 + 4]));
        }
        Some(out)
    }

    pub fn get_i32_array<const N: usize>(&self, path: &str) -> Option<[i32; N]> {
        let b = self.get_bytes(path)?;
        if b.len() < N * 4 {
            return None;
        }
        let h = self.blend.header();
        let mut out = [0i32; N];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = h.read_i32(&b[i * 4..i * 4 + 4]);
        }
        Some(out)
    }

    pub fn get_ptr(&self, path: &str) -> Option<u64> {
        let (parent, field) = self.resolve_field(path)?;
        let ps = self.blend.header().pointer_size;
        let end = field.offset.checked_add(ps)?;
        let b = parent.bytes.get(field.offset..end)?;
        Some(self.blend.header().read_ptr(b))
    }

    /// Reads a null-terminated UTF-8 string from a fixed `char[N]` field, or
    /// follows a `char *` pointer if the field is a string pointer.
    pub fn get_str(&self, path: &str) -> Option<String> {
        let (parent, field) = self.resolve_field(path)?;
        if field.is_pointer && field.type_name == "char" {
            let ptr = parent.get_ptr(field.name.as_str())?;
            if ptr == 0 {
                return None;
            }
            let bid = self.blend.resolve_ptr(parent.owner_id, ptr)?;
            let data = self.blend.block_data(bid);
            let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
            return Some(String::from_utf8_lossy(&data[..end]).into_owned());
        }
        let end = field.offset.checked_add(field.size)?;
        let slice = parent.bytes.get(field.offset..end)?;
        let nul = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
        Some(String::from_utf8_lossy(&slice[..nul]).into_owned())
    }

    /// Convenience helper for Blender `ID.name`, stripping the 2-character type prefix
    /// (e.g. `"OBCube"` -> `"Cube"`).
    pub fn id_name(&self) -> Option<String> {
        // Strip the prefix on raw bytes: slicing the lossy-decoded `String` at byte 2
        // panics when a hostile name puts a multi-byte char across that boundary.
        let raw = self.get_bytes("id.name")?;
        let raw = &raw[..raw.iter().position(|&b| b == 0).unwrap_or(raw.len())];
        let name = raw.get(2..).unwrap_or(raw);
        Some(String::from_utf8_lossy(name).into_owned())
    }

    /// Reads a file-declared element count (`totvert`, `pntsu`, ...), clamped to
    /// `0..=decompressed file length`. No real array holds more elements than the file
    /// has bytes, so this bounds loops and keeps `i64 -> usize` from truncating on wasm32.
    pub fn get_count(&self, path: &str) -> Option<usize> {
        let max = self.blend.decompressed_len() as i64;
        Some(self.get_int_any(path)?.clamp(0, max) as usize)
    }

    /// Resolves a pointer field to its target [`BlockId`] using per-ID `DATA` scoping.
    pub fn deref_block(&self, path: &str) -> Option<BlockId> {
        let ptr = self.get_ptr(path)?;
        if ptr == 0 {
            return None;
        }
        self.blend.resolve_ptr(self.owner_id, ptr)
    }

    /// Follows a pointer field to the first element of the target block using the target
    /// block's own `sdna_nr`.
    pub fn deref_struct(&self, path: &str) -> Option<StructView<'a>> {
        let bid = self.deref_block(path)?;
        self.blend.block_view(bid)
    }

    /// Follows a pointer field and interprets the target block using a specific SDNA struct
    /// name (useful when Blender writes `sdna_nr == 0` on generic `DATA` blocks).
    pub fn deref_struct_as(&self, path: &str, struct_name: &str) -> Option<StructView<'a>> {
        let bid = self.deref_block(path)?;
        self.blend.block_view_as(bid, struct_name, 0)
    }

    /// Iterates a Blender `ListBase` field (`first` -> `next`) with built-in cycle protection.
    pub fn iter_listbase(&self, path: &str) -> ListBaseIter<'a> {
        let first_ptr = self
            .sub_struct(path)
            .and_then(|lb| lb.get_ptr("first"))
            .unwrap_or(0);
        ListBaseIter {
            blend: self.blend,
            owner_id: self.owner_id,
            next_ptr: first_ptr,
            forced_struct: None,
            visited: HashSet::new(),
            max_steps: 100_000,
        }
    }

    /// Iterates a Blender `ListBase` field, forcing every node to be viewed as `struct_name`.
    pub fn iter_listbase_as(&self, path: &str, struct_name: &'a str) -> ListBaseIter<'a> {
        let first_ptr = self
            .sub_struct(path)
            .and_then(|lb| lb.get_ptr("first"))
            .unwrap_or(0);
        ListBaseIter {
            blend: self.blend,
            owner_id: self.owner_id,
            next_ptr: first_ptr,
            forced_struct: Some(struct_name),
            visited: HashSet::new(),
            max_steps: 100_000,
        }
    }
}

/// Safe, cycle-protected iterator over a Blender intrusive `ListBase` doubly-linked list.
pub struct ListBaseIter<'a> {
    blend: &'a BlendFile<'a>,
    owner_id: Option<BlockId>,
    next_ptr: u64,
    forced_struct: Option<&'a str>,
    visited: HashSet<u64>,
    max_steps: usize,
}

impl<'a> Iterator for ListBaseIter<'a> {
    type Item = (BlockId, StructView<'a>);

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_ptr == 0 || self.max_steps == 0 {
            return None;
        }
        if !self.visited.insert(self.next_ptr) {
            return None;
        }
        self.max_steps -= 1;

        let bid = self.blend.resolve_ptr(self.owner_id, self.next_ptr)?;
        let view = match self.forced_struct {
            Some(name) => self.blend.block_view_as(bid, name, 0)?,
            None => self.blend.block_view(bid)?,
        };

        // Advance using `next` (or embedded `modifier.next` / `link.next` if needed)
        self.next_ptr = view
            .get_ptr("next")
            .or_else(|| view.get_ptr("modifier.next"))
            .or_else(|| view.get_ptr("link.next"))
            .unwrap_or(0);

        Some((bid, view))
    }
}
