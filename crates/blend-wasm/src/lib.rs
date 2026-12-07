//! Zero-import `wasm32-unknown-unknown` C-ABI entrypoint for `<blend-viewer>`.
//!
//! Follows a Forma-style manual C-ABI (`bv_alloc`/`bv_dealloc` + session handles)
//! with zero WASI or `wasm-bindgen` imports and zero-copy access to the packed GPU
//! geometry arena and packed image slices in WASM linear memory.

use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;
use std::slice;

use blend_dna::{BlendFile, ParseOptions};
use blend_eval::{evaluate_scene, EvalOptions};
use blend_scene::extract_scene;
use serde::Deserialize;

struct Session {
    manifest_json: Vec<u8>,
    geometry_arena: Vec<u8>,
    packed_images: Vec<Vec<u8>>,
    thumbnail_rgba: Option<Vec<u8>>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct LoadOptionsJson {
    max_decompressed_bytes: Option<usize>,
    max_triangles: Option<usize>,
}

thread_local! {
    static SESSIONS: RefCell<Vec<Option<Session>>> = const { RefCell::new(Vec::new()) };
    static LAST_ERROR: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn set_last_error(msg: impl Into<String>) {
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = msg.into().into_bytes();
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|cell| cell.borrow_mut().clear());
}

/// Allocates `len` bytes in WASM linear memory aligned to 8 bytes.
#[no_mangle]
pub extern "C" fn bv_alloc(len: usize) -> *mut u8 {
    let size = len.max(1);
    let Ok(layout) = Layout::from_size_align(size, 8) else {
        return std::ptr::null_mut();
    };
    // SAFETY: layout has non-zero size and power-of-two alignment.
    unsafe { alloc(layout) }
}

/// Deallocates a buffer previously returned by [`bv_alloc`].
#[no_mangle]
pub extern "C" fn bv_dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    let size = len.max(1);
    if let Ok(layout) = Layout::from_size_align(size, 8) {
        // SAFETY: caller passes pointer and length matching `bv_alloc`.
        unsafe { dealloc(ptr, layout) };
    }
}

/// Parses and evaluates a `.blend` buffer in WASM linear memory.
///
/// Returns a 1-based session handle on success, or `0` on error (inspectable via
/// [`bv_last_error_ptr`] / [`bv_last_error_len`]).
#[no_mangle]
pub extern "C" fn bv_load(
    ptr: *const u8,
    len: usize,
    options_json_ptr: *const u8,
    options_json_len: usize,
) -> u32 {
    clear_last_error();
    if ptr.is_null() || len == 0 {
        set_last_error("empty .blend input buffer");
        return 0;
    }
    // SAFETY: caller allocated [ptr..ptr+len] in linear memory via `bv_alloc`.
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };

    let load_opts: LoadOptionsJson = if !options_json_ptr.is_null() && options_json_len > 0 {
        // SAFETY: caller allocated options JSON slice.
        let opt_bytes = unsafe { slice::from_raw_parts(options_json_ptr, options_json_len) };
        // Reject bad options instead of silently dropping every limit (e.g. a value > u32::MAX).
        match serde_json::from_slice(opt_bytes) {
            Ok(o) => o,
            Err(e) => {
                set_last_error(format!("invalid load options: {e}"));
                return 0;
            }
        }
    } else {
        LoadOptionsJson::default()
    };

    let mut parse_opts = ParseOptions::default();
    if let Some(max_bytes) = load_opts.max_decompressed_bytes {
        parse_opts.max_decompressed_bytes = max_bytes;
    }
    let mut eval_opts = EvalOptions::default();
    if let Some(max_tris) = load_opts.max_triangles {
        eval_opts.max_triangles = max_tris;
    }

    let blend = match BlendFile::parse(bytes, &parse_opts) {
        Ok(f) => f,
        Err(e) => {
            set_last_error(e.to_string());
            return 0;
        }
    };

    let ir = extract_scene(&blend, 0.0);
    // Drop `blend` (including any decompressed buffer) before packing geometry to minimize peak RAM
    drop(blend);

    let evaluated = evaluate_scene(ir, &eval_opts);
    let manifest_json = match serde_json::to_vec(&evaluated.manifest) {
        Ok(v) => v,
        Err(e) => {
            set_last_error(format!("failed to serialize manifest: {e}"));
            return 0;
        }
    };

    let session = Session {
        manifest_json,
        geometry_arena: evaluated.geometry_arena,
        packed_images: evaluated
            .packed_images
            .into_iter()
            .map(|img| img.bytes)
            .collect(),
        thumbnail_rgba: evaluated.thumbnail_rgba,
    };

    SESSIONS.with(|cell| {
        let mut list = cell.borrow_mut();
        if let Some((idx, slot)) = list.iter_mut().enumerate().find(|(_, s)| s.is_none()) {
            *slot = Some(session);
            (idx + 1) as u32
        } else {
            list.push(Some(session));
            list.len() as u32
        }
    })
}

fn with_session<R>(handle: u32, default: R, f: impl FnOnce(&Session) -> R) -> R {
    if handle == 0 {
        return default;
    }
    SESSIONS.with(|cell| {
        let list = cell.borrow();
        list.get((handle - 1) as usize)
            .and_then(|s| s.as_ref())
            .map(f)
            .unwrap_or(default)
    })
}

#[no_mangle]
pub extern "C" fn bv_get_manifest_ptr(handle: u32) -> *const u8 {
    with_session(handle, std::ptr::null(), |s| s.manifest_json.as_ptr())
}

#[no_mangle]
pub extern "C" fn bv_get_manifest_len(handle: u32) -> usize {
    with_session(handle, 0, |s| s.manifest_json.len())
}

#[no_mangle]
pub extern "C" fn bv_get_geometry_arena_ptr(handle: u32) -> *const u8 {
    with_session(handle, std::ptr::null(), |s| s.geometry_arena.as_ptr())
}

#[no_mangle]
pub extern "C" fn bv_get_geometry_arena_len(handle: u32) -> usize {
    with_session(handle, 0, |s| s.geometry_arena.len())
}

#[no_mangle]
pub extern "C" fn bv_get_packed_image_ptr(handle: u32, image_id: u32) -> *const u8 {
    with_session(handle, std::ptr::null(), |s| {
        s.packed_images
            .get(image_id as usize)
            .map(|b| b.as_ptr())
            .unwrap_or(std::ptr::null())
    })
}

#[no_mangle]
pub extern "C" fn bv_get_packed_image_len(handle: u32, image_id: u32) -> usize {
    with_session(handle, 0, |s| {
        s.packed_images
            .get(image_id as usize)
            .map(|b| b.len())
            .unwrap_or(0)
    })
}

#[no_mangle]
pub extern "C" fn bv_get_thumbnail_ptr(handle: u32) -> *const u8 {
    with_session(handle, std::ptr::null(), |s| {
        s.thumbnail_rgba
            .as_ref()
            .map(|b| b.as_ptr())
            .unwrap_or(std::ptr::null())
    })
}

#[no_mangle]
pub extern "C" fn bv_get_thumbnail_len(handle: u32) -> usize {
    with_session(handle, 0, |s| {
        s.thumbnail_rgba.as_ref().map(|b| b.len()).unwrap_or(0)
    })
}

#[no_mangle]
pub extern "C" fn bv_last_error_ptr() -> *const u8 {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn bv_last_error_len() -> usize {
    LAST_ERROR.with(|cell| cell.borrow().len())
}

#[no_mangle]
pub extern "C" fn bv_free(handle: u32) {
    if handle == 0 {
        return;
    }
    SESSIONS.with(|cell| {
        let mut list = cell.borrow_mut();
        if let Some(slot) = list.get_mut((handle - 1) as usize) {
            *slot = None;
        }
    });
}
