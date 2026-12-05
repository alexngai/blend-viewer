use std::collections::HashMap;

use crate::error::DnaError;
use crate::header::FileHeader;

/// Parsed field declarator metadata derived from an SDNA `NAME` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldLayout {
    /// Clean identifier without leading `*`, function pointer wrappers, or `[N]` suffixes.
    pub name: String,
    /// Original SDNA declarator string (e.g. `*next`, `obmat[4][4]`, `(*func)()`).
    pub raw_name: String,
    pub type_idx: u16,
    pub type_name: String,
    /// Byte offset of this field inside its parent struct.
    pub offset: usize,
    /// Total byte size of this field (including array length).
    pub size: usize,
    /// Size of a single element (pointer_size if pointer, else type_len).
    pub elem_size: usize,
    /// Product of all array dimensions (1 for scalars).
    pub array_len: usize,
    pub array_dims: Vec<usize>,
    pub is_pointer: bool,
    pub pointer_depth: u8,
    /// If the field's type is itself an SDNA struct, its index in `Sdna::structs`.
    pub struct_idx: Option<usize>,
}

/// Precomputed layout of a single SDNA struct definition.
#[derive(Debug, Clone)]
pub struct StructDef {
    pub index: usize,
    pub type_idx: u16,
    pub name: String,
    pub size: usize,
    pub fields: Vec<FieldLayout>,
    field_map: HashMap<String, usize>,
}

impl StructDef {
    pub fn field(&self, name: &str) -> Option<&FieldLayout> {
        self.field_map.get(name).map(|&i| &self.fields[i])
    }
}

/// Parsed `DNA1` (SDNA) schema table.
#[derive(Debug, Clone)]
pub struct Sdna {
    pub names: Vec<String>,
    pub types: Vec<String>,
    pub type_lens: Vec<u16>,
    pub structs: Vec<StructDef>,
    struct_by_name: HashMap<String, usize>,
    struct_by_type_idx: HashMap<u16, usize>,
}

impl Sdna {
    pub fn struct_by_nr(&self, sdna_nr: u32) -> Option<&StructDef> {
        self.structs.get(sdna_nr as usize)
    }

    pub fn struct_by_name(&self, name: &str) -> Option<&StructDef> {
        self.struct_by_name.get(name).map(|&i| &self.structs[i])
    }

    pub fn struct_by_type_idx(&self, type_idx: u16) -> Option<&StructDef> {
        self.struct_by_type_idx
            .get(&type_idx)
            .map(|&i| &self.structs[i])
    }

    /// Parses a `DNA1` block payload into a precomputed [`Sdna`] lookup table.
    pub fn parse(
        data: &[u8],
        header: &FileHeader,
        max_structs: usize,
    ) -> Result<Self, DnaError> {
        let mut pos = 0usize;

        expect_tag(data, &mut pos, b"SDNA")?;

        // NAME section
        expect_tag(data, &mut pos, b"NAME")?;
        let name_count = read_i32_checked(data, &mut pos, header, "NAME count")?;
        let mut names = Vec::with_capacity(name_count.min(65536));
        for _ in 0..name_count {
            names.push(read_cstr(data, &mut pos, "NAME entry")?);
        }
        align4(&mut pos, data.len())?;

        // TYPE section
        expect_tag(data, &mut pos, b"TYPE")?;
        let type_count = read_i32_checked(data, &mut pos, header, "TYPE count")?;
        let mut types = Vec::with_capacity(type_count.min(65536));
        for _ in 0..type_count {
            types.push(read_cstr(data, &mut pos, "TYPE entry")?);
        }
        align4(&mut pos, data.len())?;

        // TLEN section
        expect_tag(data, &mut pos, b"TLEN")?;
        let tlen_bytes = type_count
            .checked_mul(2)
            .ok_or_else(|| DnaError::MalformedDna1("TLEN byte size overflow".into()))?;
        if data.len() - pos < tlen_bytes {
            return Err(DnaError::MalformedDna1("truncated TLEN section".into()));
        }
        let mut type_lens = Vec::with_capacity(type_count);
        for _ in 0..type_count {
            type_lens.push(header.read_u16(&data[pos..pos + 2]));
            pos += 2;
        }
        align4(&mut pos, data.len())?;

        // STRC section
        expect_tag(data, &mut pos, b"STRC")?;
        let struct_count = read_i32_checked(data, &mut pos, header, "STRC count")?;
        if struct_count > max_structs {
            return Err(DnaError::BudgetExceeded {
                kind: "SDNA struct count",
                limit: max_structs,
                actual: struct_count,
            });
        }

        // Pass 1: read raw struct descriptors so we know type_idx -> struct_idx before linking fields
        struct RawStruct {
            type_idx: u16,
            fields: Vec<(u16, u16)>,
        }
        let mut raw_structs = Vec::with_capacity(struct_count);
        let mut struct_by_type_idx = HashMap::with_capacity(struct_count);
        let mut struct_by_name = HashMap::with_capacity(struct_count);

        for s_idx in 0..struct_count {
            if data.len() - pos < 4 {
                return Err(DnaError::MalformedDna1("truncated struct header".into()));
            }
            let type_idx = header.read_u16(&data[pos..pos + 2]);
            let field_count = header.read_u16(&data[pos + 2..pos + 4]) as usize;
            pos += 4;

            if (type_idx as usize) >= types.len() {
                return Err(DnaError::MalformedDna1(format!(
                    "struct {s_idx} references out-of-range type_idx {type_idx}"
                )));
            }

            let fields_bytes = field_count
                .checked_mul(4)
                .ok_or_else(|| DnaError::MalformedDna1("struct fields size overflow".into()))?;
            if data.len() - pos < fields_bytes {
                return Err(DnaError::MalformedDna1(
                    "truncated struct field table".into(),
                ));
            }
            let mut fields = Vec::with_capacity(field_count);
            for _ in 0..field_count {
                let f_type = header.read_u16(&data[pos..pos + 2]);
                let f_name = header.read_u16(&data[pos + 2..pos + 4]);
                pos += 4;
                if (f_type as usize) >= types.len() || (f_name as usize) >= names.len() {
                    return Err(DnaError::MalformedDna1(format!(
                        "struct {s_idx} field references out-of-range type ({f_type}) or name ({f_name})"
                    )));
                }
                fields.push((f_type, f_name));
            }

            struct_by_type_idx.insert(type_idx, s_idx);
            struct_by_name.insert(types[type_idx as usize].clone(), s_idx);
            raw_structs.push(RawStruct { type_idx, fields });
        }

        // Pass 2: precompute exact byte offsets for every field in every struct
        let mut structs = Vec::with_capacity(struct_count);
        for (s_idx, raw) in raw_structs.into_iter().enumerate() {
            let s_name = types[raw.type_idx as usize].clone();
            let s_size = type_lens[raw.type_idx as usize] as usize;
            let mut fields = Vec::with_capacity(raw.fields.len());
            let mut field_map = HashMap::with_capacity(raw.fields.len());
            let mut offset = 0usize;

            for (f_idx, (f_type_idx, f_name_idx)) in raw.fields.into_iter().enumerate() {
                let raw_name = &names[f_name_idx as usize];
                let parsed = parse_declarator(raw_name)?;
                let type_name = types[f_type_idx as usize].clone();
                let elem_size = if parsed.is_pointer {
                    header.pointer_size
                } else {
                    type_lens[f_type_idx as usize] as usize
                };
                let size = elem_size.checked_mul(parsed.array_len).ok_or_else(|| {
                    DnaError::MalformedDna1(format!(
                        "field size overflow in {s_name}.{raw_name}"
                    ))
                })?;

                let field = FieldLayout {
                    name: parsed.clean_name.clone(),
                    raw_name: raw_name.clone(),
                    type_idx: f_type_idx,
                    type_name,
                    offset,
                    size,
                    elem_size,
                    array_len: parsed.array_len,
                    array_dims: parsed.array_dims,
                    is_pointer: parsed.is_pointer,
                    pointer_depth: parsed.pointer_depth,
                    struct_idx: struct_by_type_idx.get(&f_type_idx).copied(),
                };
                offset = offset.checked_add(size).ok_or_else(|| {
                    DnaError::MalformedDna1(format!("struct offset overflow in {s_name}"))
                })?;
                field_map.entry(parsed.clean_name).or_insert(f_idx);
                fields.push(field);
            }

            structs.push(StructDef {
                index: s_idx,
                type_idx: raw.type_idx,
                name: s_name,
                size: s_size.max(offset),
                fields,
                field_map,
            });
        }

        Ok(Sdna {
            names,
            types,
            type_lens,
            structs,
            struct_by_name,
            struct_by_type_idx,
        })
    }
}

struct ParsedDeclarator {
    clean_name: String,
    is_pointer: bool,
    pointer_depth: u8,
    array_dims: Vec<usize>,
    array_len: usize,
}

/// Parses an SDNA C-style field declarator such as `*next`, `**mat`, `co[3]`,
/// `obmat[4][4]`, or `(*func)()`.
fn parse_declarator(raw: &str) -> Result<ParsedDeclarator, DnaError> {
    let mut s = raw.trim();
    let mut pointer_depth: u8 = 0;

    // Leading '*' pointer markers
    while let Some(rest) = s.strip_prefix('*') {
        pointer_depth = pointer_depth.saturating_add(1);
        s = rest.trim_start();
    }

    // Function pointer pattern: "(*name)(...)" or "(*name[N])(...)"
    let mut is_fn_ptr = false;
    if let Some(rest) = s.strip_prefix('(') {
        if let Some(close_idx) = rest.find(')') {
            let inner = rest[..close_idx].trim();
            if let Some(inner_rest) = inner.strip_prefix('*') {
                is_fn_ptr = true;
                pointer_depth = pointer_depth.saturating_add(1);
                s = inner_rest.trim();
            }
        }
    }

    // Parse array dimensions `[N][M]...`
    let mut array_dims = Vec::new();
    let mut array_len = 1usize;
    let base_end = s.find('[').unwrap_or(s.len());
    let clean_name = s[..base_end]
        .trim_end_matches("()")
        .trim()
        .to_string();

    let mut tail = &s[base_end..];
    while let Some(open) = tail.find('[') {
        let after_open = &tail[open + 1..];
        let close = after_open.find(']').ok_or_else(|| {
            DnaError::MalformedDna1(format!("unclosed array bracket in '{raw}'"))
        })?;
        let dim_str = after_open[..close].trim();
        let dim = dim_str.parse::<usize>().map_err(|_| {
            DnaError::MalformedDna1(format!("invalid array dimension '{dim_str}' in '{raw}'"))
        })?;
        array_dims.push(dim);
        array_len = array_len.checked_mul(dim).ok_or_else(|| {
            DnaError::MalformedDna1(format!("array dimension overflow in '{raw}'"))
        })?;
        tail = &after_open[close + 1..];
    }

    Ok(ParsedDeclarator {
        clean_name,
        is_pointer: is_fn_ptr || pointer_depth > 0,
        pointer_depth,
        array_dims,
        array_len,
    })
}

fn expect_tag(data: &[u8], pos: &mut usize, tag: &[u8; 4]) -> Result<(), DnaError> {
    if data.len().saturating_sub(*pos) < 4 {
        return Err(DnaError::MalformedDna1(format!(
            "unexpected EOF expecting '{}'",
            String::from_utf8_lossy(tag)
        )));
    }
    if &data[*pos..*pos + 4] != tag {
        return Err(DnaError::MalformedDna1(format!(
            "expected '{}' at offset {}, found '{}'",
            String::from_utf8_lossy(tag),
            *pos,
            String::from_utf8_lossy(&data[*pos..*pos + 4])
        )));
    }
    *pos += 4;
    Ok(())
}

fn read_i32_checked(
    data: &[u8],
    pos: &mut usize,
    header: &FileHeader,
    ctx: &'static str,
) -> Result<usize, DnaError> {
    if data.len().saturating_sub(*pos) < 4 {
        return Err(DnaError::MalformedDna1(format!("truncated {ctx}")));
    }
    let val = header.read_i32(&data[*pos..*pos + 4]);
    *pos += 4;
    if val < 0 {
        return Err(DnaError::MalformedDna1(format!("negative {ctx}: {val}")));
    }
    Ok(val as usize)
}

fn read_cstr(data: &[u8], pos: &mut usize, ctx: &'static str) -> Result<String, DnaError> {
    let rem = &data[*pos..];
    let nul = rem
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| DnaError::MalformedDna1(format!("unterminated string in {ctx}")))?;
    let s = String::from_utf8_lossy(&rem[..nul]).into_owned();
    *pos += nul + 1;
    Ok(s)
}

fn align4(pos: &mut usize, len: usize) -> Result<(), DnaError> {
    let aligned = (*pos + 3) & !3;
    if aligned > len {
        return Err(DnaError::MalformedDna1(
            "4-byte alignment padding extends past DNA1 end".into(),
        ));
    }
    *pos = aligned;
    Ok(())
}
