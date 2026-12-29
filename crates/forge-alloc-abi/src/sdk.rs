//! The C interface, version 1. `include/forge_alloc.h` documents the contract.
//!
//! The feature `c-sdk` exports the symbols. Every function accepts bad sizes and
//! alignments, and reports them like a lack of memory.

use crate::{DOMAIN, EntropyQuality, heap};
use core::ffi::{c_int, c_void};
use core::marker::{PhantomData, PhantomPinned};
use core::ptr::null_mut;
use core::sync::atomic::{AtomicUsize, Ordering};

/// One instance of the allocator. C code only sees pointers to it.
#[repr(C)]
#[allow(non_camel_case_types)]
pub struct fa_domain {
    _opaque: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Memory that moves between two languages, together with the function that frees it.
#[repr(C)]
#[allow(non_camel_case_types)]
#[derive(Debug)]
pub struct fa_buffer_v1 {
    /// 1.
    pub version: u32,
    /// Size of this structure.
    pub struct_bytes: u32,
    /// For the producer.
    pub owner: *mut c_void,
    /// The bytes, or null if there are none.
    pub data: *mut c_void,
    /// Bytes with contents.
    pub len: usize,
    /// Bytes at `data`.
    pub capacity: usize,
    /// Alignment of `data`.
    pub alignment: usize,
    /// Frees `data`. The consumer calls it once. It can be null if `data` is.
    pub release: Option<
        unsafe extern "C" fn(
            owner: *mut c_void,
            data: *mut c_void,
            capacity: usize,
            alignment: usize,
        ),
    >,
}

impl fa_buffer_v1 {
    /// Frees the contents and empties the buffer. False if it has another version.
    ///
    /// # Safety
    ///
    /// The caller owns the buffer, and its fields are right.
    pub unsafe fn destroy(&mut self) -> bool {
        if self.version != 1 || (self.struct_bytes as usize) < size_of::<Self>() {
            return false;
        }
        let data = core::mem::replace(&mut self.data, null_mut());
        let owner = core::mem::replace(&mut self.owner, null_mut());
        let capacity = core::mem::take(&mut self.capacity);
        let alignment = core::mem::replace(&mut self.alignment, 1);
        self.len = 0;
        if let Some(release) = self.release.take()
            && !data.is_null()
        {
            unsafe { release(owner, data, capacity, alignment) };
        }
        true
    }
}

/// References that C code holds. The default domain lives on without any.
static REFERENCES: AtomicUsize = AtomicUsize::new(0);

fn default_domain() -> *mut fa_domain {
    (&raw const DOMAIN).cast_mut().cast()
}

/// There is one domain so far. Any other pointer is an error of the caller.
fn valid(domain: *mut fa_domain, n: usize, a: usize) -> bool {
    domain == default_domain() && n != 0 && a.is_power_of_two()
}

/// The domain of this module, as a borrowed reference.
#[cfg_attr(feature = "c-sdk", unsafe(no_mangle))]
pub extern "C" fn fa_v1_default_domain() -> *mut fa_domain {
    default_domain()
}

/// Adds a reference.
///
/// # Safety
///
/// `domain` came from this module.
#[cfg_attr(feature = "c-sdk", unsafe(no_mangle))]
pub unsafe extern "C" fn fa_v1_domain_retain(domain: *mut fa_domain) {
    if domain == default_domain() {
        REFERENCES.fetch_add(1, Ordering::Relaxed);
    }
}

/// Drops a reference from [`fa_v1_domain_retain`].
///
/// # Safety
///
/// `domain` came from this module.
#[cfg_attr(feature = "c-sdk", unsafe(no_mangle))]
pub unsafe extern "C" fn fa_v1_domain_release(domain: *mut fa_domain) {
    if domain == default_domain() {
        REFERENCES.fetch_sub(1, Ordering::Release);
    }
}

/// `n` bytes at a multiple of `a`, or null.
///
/// # Safety
///
/// `domain` came from this module.
#[cfg_attr(feature = "c-sdk", unsafe(no_mangle))]
pub unsafe extern "C" fn fa_v1_alloc(domain: *mut fa_domain, n: usize, a: usize) -> *mut c_void {
    if !valid(domain, n, a) {
        return null_mut();
    }
    unsafe { DOMAIN.alloc(heap(), n, a).cast() }
}

/// `n` zeroed bytes at a multiple of `a`, or null.
///
/// # Safety
///
/// `domain` came from this module.
#[cfg_attr(feature = "c-sdk", unsafe(no_mangle))]
pub unsafe extern "C" fn fa_v1_zalloc(domain: *mut fa_domain, n: usize, a: usize) -> *mut c_void {
    if !valid(domain, n, a) {
        return null_mut();
    }
    unsafe { DOMAIN.alloc_zeroed(heap(), n, a).cast() }
}

/// Changes the size of a block, or returns null and keeps the old block.
///
/// # Safety
///
/// `p` is null or a live block of `domain` with the size `old_n` and the alignment `a`.
#[cfg_attr(feature = "c-sdk", unsafe(no_mangle))]
pub unsafe extern "C" fn fa_v1_realloc(
    domain: *mut fa_domain,
    p: *mut c_void,
    old_n: usize,
    a: usize,
    new_n: usize,
) -> *mut c_void {
    if !valid(domain, new_n, a) {
        return null_mut();
    }
    unsafe {
        if p.is_null() {
            return DOMAIN.alloc(heap(), new_n, a).cast();
        }
        DOMAIN.realloc(heap(), p.cast(), old_n, a, new_n).cast()
    }
}

/// Changes the size of a block at the same address. 1 on success, and 0 with no change otherwise.
///
/// # Safety
///
/// As for [`fa_v1_realloc`].
#[cfg_attr(feature = "c-sdk", unsafe(no_mangle))]
pub unsafe extern "C" fn fa_v1_resize_in_place(
    domain: *mut fa_domain,
    p: *mut c_void,
    _old_n: usize,
    a: usize,
    new_n: usize,
) -> c_int {
    if !valid(domain, new_n, a) || p.is_null() {
        return 0;
    }
    unsafe { DOMAIN.resize_in_place(p.cast(), new_n) as c_int }
}

/// Changes the size of a block without a copy. The address can change. Null, with the old block
/// unchanged, if the caller must allocate and copy.
///
/// # Safety
///
/// As for [`fa_v1_realloc`].
#[cfg_attr(feature = "c-sdk", unsafe(no_mangle))]
pub unsafe extern "C" fn fa_v1_remap(
    domain: *mut fa_domain,
    p: *mut c_void,
    _old_n: usize,
    a: usize,
    new_n: usize,
) -> *mut c_void {
    if !valid(domain, new_n, a) || p.is_null() {
        return null_mut();
    }
    unsafe { DOMAIN.remap(p.cast(), a, new_n).cast() }
}

/// Frees a block with the size and alignment of its last allocation or resize.
///
/// # Safety
///
/// `p` is null or a live block of `domain` with the size `n` and the alignment `a`.
#[cfg_attr(feature = "c-sdk", unsafe(no_mangle))]
pub unsafe extern "C" fn fa_v1_free_sized(
    domain: *mut fa_domain,
    p: *mut c_void,
    n: usize,
    a: usize,
) {
    if p.is_null() || !valid(domain, n, a) {
        return;
    }
    unsafe { DOMAIN.free_sized(heap(), p.cast(), n, a) }
}

/// Frees a block.
///
/// # Safety
///
/// `p` is null or a live block of `domain`.
#[cfg_attr(feature = "c-sdk", unsafe(no_mangle))]
pub unsafe extern "C" fn fa_v1_free(domain: *mut fa_domain, p: *mut c_void) {
    if p.is_null() || domain != default_domain() {
        return;
    }
    unsafe { DOMAIN.free(heap(), p.cast()) }
}

/// Takes back the blocks that other threads freed in the pages of this thread.
///
/// # Safety
///
/// `domain` came from this module.
#[cfg_attr(feature = "c-sdk", unsafe(no_mangle))]
pub unsafe extern "C" fn fa_v1_collect_thread(domain: *mut fa_domain, force: c_int) {
    if domain == default_domain() {
        unsafe { DOMAIN.collect_thread(heap(), force != 0) };
    }
}

/// Returns the memory of empty pages that no thread owns.
///
/// # Safety
///
/// `domain` came from this module.
#[cfg_attr(feature = "c-sdk", unsafe(no_mangle))]
pub unsafe extern "C" fn fa_v1_collect_domain(domain: *mut fa_domain, force: c_int) {
    if domain == default_domain() {
        DOMAIN.collect_domain(force != 0);
    }
}

/// Reports the quality of the entropy source used by `domain`.
///
/// Returns `0` (`FA_ENTROPY_UNINITIALIZED`) if `domain` is invalid or has not initialized yet,
/// `1` (`FA_ENTROPY_OS`) if operating system entropy succeeded, or `2` (`FA_ENTROPY_WEAK_FALLBACK`)
/// if initialization fell back to weak local mixing.
///
/// # Safety
///
/// `domain` came from this module, or is null.
#[cfg_attr(feature = "c-sdk", unsafe(no_mangle))]
pub unsafe extern "C" fn fa_v1_entropy_quality(domain: *mut fa_domain) -> c_int {
    if domain != default_domain() {
        return 0;
    }
    match DOMAIN.entropy_quality() {
        None => 0,
        Some(EntropyQuality::Os) => 1,
        Some(EntropyQuality::WeakFallback) => 2,
    }
}
