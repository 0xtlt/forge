//! Private functions for code from the Forge compiler, version 1.
//!
//! They have the contract of the four methods of Rust's global allocator, where
//! sizes are never zero. The names change with the contract, so objects for
//! another version do not link. [`fa_v1_layout_id`] covers the size classes and
//! the layout of the page header, for code that inlines the allocation sequences.
//!
//! The feature `private-shims` exports the symbols.

use crate::{DOMAIN, LAYOUT_ID, heap};

/// `n` bytes at a multiple of `a`, or null.
///
/// # Safety
///
/// `n` is not zero, and `a` is a power of two.
#[cfg_attr(feature = "private-shims", unsafe(no_mangle))]
pub unsafe extern "C" fn __forge_v1_alloc(n: usize, a: usize) -> *mut u8 {
    unsafe { DOMAIN.alloc(heap(), n, a) }
}

/// `n` zeroed bytes at a multiple of `a`, or null.
///
/// # Safety
///
/// As for [`__forge_v1_alloc`].
#[cfg_attr(feature = "private-shims", unsafe(no_mangle))]
pub unsafe extern "C" fn __forge_v1_zalloc(n: usize, a: usize) -> *mut u8 {
    unsafe { DOMAIN.alloc_zeroed(heap(), n, a) }
}

/// Frees a block.
///
/// # Safety
///
/// `p` is a live block with the current size `n` and the alignment `a`.
#[cfg_attr(feature = "private-shims", unsafe(no_mangle))]
pub unsafe extern "C" fn __forge_v1_free_sized(p: *mut u8, n: usize, a: usize) {
    unsafe { DOMAIN.free_sized(heap(), p, n, a) }
}

/// Changes the size of a block from `old` to `new`, or returns null and keeps the old block.
///
/// # Safety
///
/// `p` is a live block with the current size `old` and the alignment `a`, and `new` is not zero.
#[cfg_attr(feature = "private-shims", unsafe(no_mangle))]
pub unsafe extern "C" fn __forge_v1_realloc(
    p: *mut u8,
    old: usize,
    a: usize,
    new: usize,
) -> *mut u8 {
    unsafe { DOMAIN.realloc(heap(), p, old, a, new) }
}

/// A block of size class `k`, or null.
///
/// # Safety
///
/// `k` is a size class.
#[cfg_attr(feature = "private-shims", unsafe(no_mangle))]
pub unsafe extern "C" fn __forge_v1_alloc_class(k: usize) -> *mut u8 {
    unsafe { DOMAIN.alloc_class(heap(), k) }
}

/// A block of size class `k` with `bytes` zeroed bytes, or null.
///
/// # Safety
///
/// `k` is a size class, and `bytes` is at most `usable_stride(class_stride(k))` (which equals
/// `class_stride(k)` in normal mode and `class_stride(k) - 8` in `hardened` mode).
#[cfg_attr(feature = "private-shims", unsafe(no_mangle))]
pub unsafe extern "C" fn __forge_v1_alloc_zeroed_class(k: usize, bytes: usize) -> *mut u8 {
    unsafe { DOMAIN.alloc_zeroed_class(heap(), k, bytes) }
}

/// Frees a block whose size has class `k`.
///
/// The block can come from another class, after a resize in place.
///
/// # Safety
///
/// `p` is a live block, and `k` is a size class.
#[cfg_attr(feature = "private-shims", unsafe(no_mangle))]
pub unsafe extern "C" fn __forge_v1_free_class(p: *mut u8, k: usize) {
    unsafe { DOMAIN.free_class(heap(), p, k) }
}

/// Moves a block from small class `old_k` to `new_k`, copying `copy_bytes` bytes, or returns null
/// and leaves the old block untouched.
///
/// Sound even if `p` was previously shrunk in place and physically resides in another class.
///
/// # Safety
///
/// `p` is a live block, `old_k` and `new_k` are size classes, and `copy_bytes` fits in both the
/// old block's usable capacity and `usable_stride(class_stride(new_k))` (which equals
/// `class_stride(new_k)` in normal mode and `class_stride(new_k) - 8` in `hardened` mode).
#[cfg_attr(feature = "private-shims", unsafe(no_mangle))]
pub unsafe extern "C" fn __forge_v1_realloc_class(
    ptr: *mut u8,
    old_k: usize,
    new_k: usize,
    copy_bytes: usize,
) -> *mut u8 {
    unsafe { DOMAIN.realloc_class(heap(), ptr, old_k, new_k, copy_bytes) }
}

/// Identity of the size classes and of the page header in this runtime.
#[cfg_attr(any(feature = "private-shims", feature = "c-sdk"), unsafe(no_mangle))]
pub extern "C" fn fa_v1_layout_id() -> u64 {
    LAYOUT_ID
}

#[cfg(all(feature = "private-shims", not(feature = "hardened")))]
const LAYOUT_SENTINEL_NAME: &str = "__forge_v1_layout_668f1178dd671b4e";

#[cfg(all(feature = "private-shims", feature = "hardened"))]
const LAYOUT_SENTINEL_NAME: &str = "__forge_v1_layout_7ba62d5da4be0607";

#[cfg(feature = "private-shims")]
const _: () = {
    let bytes = LAYOUT_SENTINEL_NAME.as_bytes();
    let prefix = b"__forge_v1_layout_";
    assert!(bytes.len() == prefix.len() + 16);
    let mut i = 0;
    let mut parsed = 0u64;
    while i < 16 {
        let b = bytes[prefix.len() + i];
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as u64,
            b'a'..=b'f' => (b - b'a' + 10) as u64,
            _ => panic!("invalid hex digit in layout sentinel symbol"),
        };
        parsed = (parsed << 4) | digit;
        i += 1;
    }
    assert!(parsed == LAYOUT_ID);
};

/// Link-time sentinel symbol proving this archive matches [`LAYOUT_ID`].
#[cfg(all(feature = "private-shims", not(feature = "hardened")))]
#[unsafe(export_name = "__forge_v1_layout_668f1178dd671b4e")]
pub static FORGE_V1_LAYOUT_SENTINEL: u8 = 0;

/// Link-time sentinel symbol proving this hardened archive matches [`LAYOUT_ID`].
#[cfg(all(feature = "private-shims", feature = "hardened"))]
#[unsafe(export_name = "__forge_v1_layout_7ba62d5da4be0607")]
pub static FORGE_V1_LAYOUT_SENTINEL: u8 = 0;
