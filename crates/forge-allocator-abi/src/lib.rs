//! Entry points of the Forge allocator.
//!
//! * [`ForgeAlloc`] is the global allocator for Rust programs.
//! * [`shims`] has the private functions that code from the Forge compiler calls.
//! * [`sdk`] has the C interface that `include/forge_alloc.h` describes.
//!
//! All of them use one domain, which lives as long as the process or the module
//! that contains it.
//!
//! ```
//! use forge_allocator_abi::ForgeAlloc;
//!
//! #[global_allocator]
//! static GLOBAL: ForgeAlloc = ForgeAlloc::new();
//!
//! let squares: Vec<u64> = (0..1000).map(|n| n * n).collect();
//! assert_eq!(squares[999], 998_001);
//! ```
//!
//! # Limits
//!
//! * After `fork` in a process with several threads, the child can not allocate
//!   before `exec`.
//! * Signal handlers can not allocate.
//! * On Linux, initial-exec TLS requires static TLS storage. On musl, load
//!   libraries using `ForgeAlloc` at startup because a later `dlopen` can fail.
//! * A thread that is killed without its exit hooks keeps its pages.
//! * On Windows, deleting a fiber from a thread other than the one currently
//!   running it leaves that fiber's `ThreadHeap` and its active pages
//!   uncollected (bounded by the per-thread active page budget per deleted
//!   cross-thread fiber), because the FLS callback returns early when
//!   `tls::get() != heap`.
#![no_std]
#![warn(missing_docs)]

use core::alloc::{GlobalAlloc, Layout};
use core::ffi::c_void;
use core::ptr::{null_mut, without_provenance_mut};
use forge_allocator_core::{Domain, ThreadHeap};
use forge_allocator_os::{SystemOs, tls};

pub mod sdk;
pub mod shims;

pub use forge_allocator_core::{EntropyQuality, LAYOUT_ID, Stats};

static DOMAIN: Domain<SystemOs> = Domain::new(SystemOs);

/// The heap of this thread.
#[inline(always)]
fn heap() -> *mut ThreadHeap {
    let heap = tls::get().cast::<ThreadHeap>();
    if heap.is_null() { attach() } else { heap }
}

/// Creates the heap of this thread.
///
/// The detached heap takes its place first. Nested requests, for example from a C library that
/// allocates while it registers the hook, use that one and do not come back here.
#[cold]
#[inline(never)]
fn attach() -> *mut ThreadHeap {
    let detached = ThreadHeap::detached();
    // Activate the detached fallback before `tls::install` where the slot already exists
    // (Linux and Windows), so nested allocations during key creation never re-enter `attach`.
    let set_before = tls::set(detached.cast());
    if !tls::install(thread_exit) {
        return detached;
    }
    if !set_before && !tls::set(detached.cast()) {
        return detached;
    }
    let heap = DOMAIN.create_heap();
    if heap.is_null() {
        // Memory is short. The next request tries again.
        tls::set(null_mut());
        return detached;
    }
    if !tls::arm(heap.cast()) {
        // Without the hook, the pages of this thread would be lost. It stays detached.
        // SAFETY: the heap is new and unused.
        unsafe { DOMAIN.release_heap(heap) };
        return detached;
    }
    heap
}

/// Ends the heap of a thread. Later requests of the same thread use the detached heap.
unsafe extern "C" fn thread_exit(heap: *mut c_void) {
    let heap = heap.cast::<ThreadHeap>();
    let detached = ThreadHeap::detached();
    if tls::process_ends() {
        return;
    }
    // On Windows, FLS callbacks can run on another thread when a fiber is deleted.
    // Only detach and recycle when this thread still owns `heap`. Cross-thread fiber
    // deletion therefore leaks that fiber's `ThreadHeap` and active pages (bounded by
    // the per-thread active page budget) rather than racing with another thread's TLS.
    #[cfg(windows)]
    if tls::get().cast::<ThreadHeap>() != heap {
        return;
    }
    tls::set(detached.cast());
    if heap != detached {
        // SAFETY: the pointer came from `attach` on this thread, which lost it just now.
        unsafe { DOMAIN.release_heap(heap) };
    }
}

// Keep the call to attach out of the steady-state allocation path.
#[cold]
#[inline(never)]
unsafe fn alloc_on_first_use(layout: Layout) -> *mut u8 {
    unsafe { DOMAIN.alloc(attach(), layout.size(), layout.align()) }
}

#[cfg(not(feature = "hardened"))]
#[cold]
#[inline(never)]
unsafe fn free_on_first_use(block: *mut u8) {
    unsafe { DOMAIN.free(attach(), block) };
}

/// The Forge allocator as a Rust global allocator.
///
/// All values use the same domain.
#[derive(Clone, Copy, Debug, Default)]
pub struct ForgeAlloc;

impl ForgeAlloc {
    /// The allocator.
    pub const fn new() -> Self {
        Self
    }

    /// Takes back the blocks that other threads freed in the pages of this thread.
    ///
    /// Empty pages leave the thread. With `force`, all pages do.
    pub fn collect_thread(&self, force: bool) {
        // SAFETY: the heap belongs to this thread.
        unsafe { DOMAIN.collect_thread(heap(), force) };
    }

    /// Returns the memory of empty pages that no thread owns.
    ///
    /// With `force`, all of it goes now, and not only what waited long enough. Pages of running
    /// threads stay, until those threads call [`collect_thread`](Self::collect_thread) or end.
    pub fn collect_domain(&self, force: bool) {
        DOMAIN.collect_domain(force);
    }

    /// Current amounts of memory.
    pub fn stats(&self) -> Stats {
        DOMAIN.stats()
    }

    /// Quality of the entropy source recorded at domain startup, or `None` before startup.
    pub fn entropy_quality(&self) -> Option<EntropyQuality> {
        DOMAIN.entropy_quality()
    }
}

/// The address for a request of zero bytes: aligned, not null, and in no domain.
#[inline(always)]
fn empty(align: usize) -> *mut u8 {
    without_provenance_mut(align)
}

// SAFETY: the domain returns disjoint blocks with the size and alignment of the layout, keeps the old
// block when it can not resize, and never unwinds.
unsafe impl GlobalAlloc for ForgeAlloc {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == 0 {
            return empty(layout.align());
        }
        let current = tls::get().cast::<ThreadHeap>();
        if current.is_null() {
            return unsafe { alloc_on_first_use(layout) };
        }
        unsafe { DOMAIN.alloc(current, layout.size(), layout.align()) }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() == 0 {
            return empty(layout.align());
        }
        unsafe { DOMAIN.alloc_zeroed(heap(), layout.size(), layout.align()) }
    }

    #[inline]
    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        if layout.size() != 0 {
            #[cfg(not(feature = "hardened"))]
            unsafe {
                let current = tls::get().cast::<ThreadHeap>();
                if current.is_null() {
                    // A first operation that frees can only be a non-local free.
                    return free_on_first_use(block);
                }
                DOMAIN.free_sized(current, block, layout.size(), layout.align())
            }
            #[cfg(feature = "hardened")]
            unsafe {
                DOMAIN.free_sized(heap(), block, layout.size(), layout.align())
            }
        }
    }

    #[inline]
    unsafe fn realloc(&self, block: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        unsafe {
            if layout.size() == 0 {
                return match new_size {
                    0 => block,
                    _ => DOMAIN.alloc(heap(), new_size, layout.align()),
                };
            }
            if new_size == 0 {
                self.dealloc(block, layout);
                return empty(layout.align());
            }
            DOMAIN.realloc(heap(), block, layout.size(), layout.align(), new_size)
        }
    }
}

/// Panics have no place to go in a C program. There are none in the engine: the compiler only needs
/// this function to exist.
// Cargo test harnesses and ordinary libraries with unwinding link std,
// which already provides the panic handler. The standalone SDK uses panic=abort.
#[cfg(all(feature = "panic-abort", panic = "abort", not(test)))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    use forge_allocator_core::os::OsPlatform;
    SystemOs.fatal()
}
