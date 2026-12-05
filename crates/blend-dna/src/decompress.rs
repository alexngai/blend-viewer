use std::borrow::Cow;
use std::io::Read;

use serde::Serialize;

use crate::error::DnaError;

/// Detected outer compression wrapper of a `.blend` byte stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Compression {
    None,
    Gzip,
    Zstd,
}

const BLENDER_MAGIC: &[u8; 7] = b"BLENDER";
const GZIP_MAGIC: [u8; 2] = [0x1F, 0x8B];
const ZSTD_MAGIC: u32 = 0xFD2F_B528;
const ZSTD_SKIPPABLE_MIN: u32 = 0x184D_2A50;
const ZSTD_SKIPPABLE_MAX: u32 = 0x184D_2A5F;

/// Inspect leading magic bytes to determine compression format.
pub fn detect_compression(bytes: &[u8]) -> Result<Compression, DnaError> {
    if bytes.len() >= 7 && &bytes[..7] == BLENDER_MAGIC {
        return Ok(Compression::None);
    }
    if bytes.len() >= 2 && bytes[0] == GZIP_MAGIC[0] && bytes[1] == GZIP_MAGIC[1] {
        return Ok(Compression::Gzip);
    }
    if bytes.len() >= 4 {
        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if magic == ZSTD_MAGIC || (ZSTD_SKIPPABLE_MIN..=ZSTD_SKIPPABLE_MAX).contains(&magic) {
            return Ok(Compression::Zstd);
        }
    }
    Err(DnaError::InvalidMagic)
}

/// Decompresses gzip or concatenated/seekable zstd `.blend` streams while strictly
/// enforcing `max_decompressed_bytes`.
pub fn decompress_if_needed<'a>(
    bytes: &'a [u8],
    max_decompressed_bytes: usize,
) -> Result<(Cow<'a, [u8]>, Compression), DnaError> {
    let compression = detect_compression(bytes)?;
    match compression {
        Compression::None => {
            if bytes.len() > max_decompressed_bytes {
                return Err(DnaError::BudgetExceeded {
                    kind: "decompressed size",
                    limit: max_decompressed_bytes,
                    actual: bytes.len(),
                });
            }
            Ok((Cow::Borrowed(bytes), Compression::None))
        }
        Compression::Gzip => {
            let out = decompress_gzip(bytes, max_decompressed_bytes)?;
            Ok((Cow::Owned(out), Compression::Gzip))
        }
        Compression::Zstd => {
            let out = decompress_zstd_frames(bytes, max_decompressed_bytes)?;
            Ok((Cow::Owned(out), Compression::Zstd))
        }
    }
}

/// Minimal RFC 1952 gzip decoder supporting concatenated members and strict output limits.
fn decompress_gzip(input: &[u8], max_bytes: usize) -> Result<Vec<u8>, DnaError> {
    decompress_gzip_streaming(input, max_bytes)
}

/// Streaming RFC 1952 gzip decompressor using a 32 KiB wrapping ring buffer.
fn decompress_gzip_streaming(input: &[u8], max_bytes: usize) -> Result<Vec<u8>, DnaError> {
    use miniz_oxide::inflate::core::{decompress, DecompressorOxide};
    use miniz_oxide::inflate::TINFLStatus;

    let mut out = Vec::new();
    let mut pos = 0usize;

    while pos < input.len() {
        if input.len() - pos < 10 {
            return Err(DnaError::DecompressionError(
                "truncated gzip header".into(),
            ));
        }
        if input[pos] != 0x1F || input[pos + 1] != 0x8B {
            return Err(DnaError::DecompressionError(
                "invalid gzip member magic".into(),
            ));
        }
        if input[pos + 2] != 8 {
            return Err(DnaError::DecompressionError(
                "unsupported gzip compression method".into(),
            ));
        }
        let flg = input[pos + 3];
        pos += 10;

        if flg & 0x04 != 0 {
            if input.len() - pos < 2 {
                return Err(DnaError::DecompressionError("truncated gzip FEXTRA".into()));
            }
            let xlen = u16::from_le_bytes([input[pos], input[pos + 1]]) as usize;
            pos += 2;
            if input.len() - pos < xlen {
                return Err(DnaError::DecompressionError(
                    "truncated gzip FEXTRA payload".into(),
                ));
            }
            pos += xlen;
        }
        if flg & 0x08 != 0 {
            let nul = input[pos..]
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| DnaError::DecompressionError("unterminated gzip FNAME".into()))?;
            pos += nul + 1;
        }
        if flg & 0x10 != 0 {
            let nul = input[pos..]
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| {
                    DnaError::DecompressionError("unterminated gzip FCOMMENT".into())
                })?;
            pos += nul + 1;
        }
        if flg & 0x02 != 0 {
            if input.len() - pos < 2 {
                return Err(DnaError::DecompressionError("truncated gzip FHCRC".into()));
            }
            pos += 2;
        }

        let mut decomp = DecompressorOxide::new();
        // 32 KiB wrapping ring buffer (TINFL_LZ_DICT_SIZE = 32768)
        let mut ring = vec![0u8; 32768];
        let mut ring_pos = 0usize;

        loop {
            let (status, in_consumed, out_written) =
                decompress(&mut decomp, &input[pos..], &mut ring, ring_pos, 0);
            pos += in_consumed;
            if out_written > 0 {
                let new_len = out.len().saturating_add(out_written);
                if new_len > max_bytes {
                    return Err(DnaError::BudgetExceeded {
                        kind: "decompressed size",
                        limit: max_bytes,
                        actual: new_len,
                    });
                }
                out.extend_from_slice(&ring[ring_pos..ring_pos + out_written]);
                ring_pos = (ring_pos + out_written) & (ring.len() - 1);
            }
            match status {
                TINFLStatus::Done => break,
                TINFLStatus::HasMoreOutput => continue,
                TINFLStatus::NeedsMoreInput => {
                    return Err(DnaError::DecompressionError(
                        "truncated deflate stream inside gzip".into(),
                    ));
                }
                other => {
                    return Err(DnaError::DecompressionError(format!(
                        "gzip inflate error: {other:?}"
                    )));
                }
            }
        }

        // Skip 8-byte gzip trailer (CRC32 + ISIZE)
        if input.len() - pos < 8 {
            return Err(DnaError::DecompressionError(
                "truncated gzip trailer".into(),
            ));
        }
        pos += 8;
    }

    Ok(out)
}

/// Decodes concatenated standard zstd frames and skips skippable frames
/// (Blender writes seekable zstd files with multiple frames plus a trailing
/// `0x184D2A5E` skippable seek-table frame).
fn decompress_zstd_frames(input: &[u8], max_bytes: usize) -> Result<Vec<u8>, DnaError> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut buf = [0u8; 64 * 1024];

    while pos < input.len() {
        if input.len() - pos < 4 {
            return Err(DnaError::DecompressionError(
                "truncated zstd frame header".into(),
            ));
        }
        let magic = u32::from_le_bytes([
            input[pos],
            input[pos + 1],
            input[pos + 2],
            input[pos + 3],
        ]);

        if (ZSTD_SKIPPABLE_MIN..=ZSTD_SKIPPABLE_MAX).contains(&magic) {
            if input.len() - pos < 8 {
                return Err(DnaError::DecompressionError(
                    "truncated zstd skippable frame header".into(),
                ));
            }
            let frame_size = u32::from_le_bytes([
                input[pos + 4],
                input[pos + 5],
                input[pos + 6],
                input[pos + 7],
            ]) as usize;
            let next_pos = pos
                .checked_add(8)
                .and_then(|p| p.checked_add(frame_size))
                .ok_or_else(|| {
                    DnaError::DecompressionError("zstd skippable frame length overflow".into())
                })?;
            if next_pos > input.len() {
                return Err(DnaError::DecompressionError(
                    "truncated zstd skippable frame payload".into(),
                ));
            }
            pos = next_pos;
            continue;
        }

        if magic != ZSTD_MAGIC {
            return Err(DnaError::DecompressionError(format!(
                "unexpected zstd frame magic 0x{magic:08X} at offset {pos}"
            )));
        }

        let mut slice = &input[pos..];
        let start_len = slice.len();
        let mut decoder = ruzstd::StreamingDecoder::new(&mut slice)
            .map_err(|e| DnaError::DecompressionError(format!("zstd header error: {e}")))?;

        loop {
            match decoder.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let new_len = out.len().saturating_add(n);
                    if new_len > max_bytes {
                        return Err(DnaError::BudgetExceeded {
                            kind: "decompressed size",
                            limit: max_bytes,
                            actual: new_len,
                        });
                    }
                    out.extend_from_slice(&buf[..n]);
                }
                Err(e) => {
                    return Err(DnaError::DecompressionError(format!(
                        "zstd decode error: {e}"
                    )));
                }
            }
        }

        drop(decoder);
        let consumed = start_len - slice.len();
        if consumed == 0 {
            return Err(DnaError::DecompressionError(
                "zstd decoder made no progress".into(),
            ));
        }
        pos += consumed;
    }

    Ok(out)
}
