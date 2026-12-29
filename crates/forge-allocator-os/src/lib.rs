//! The operating systems that the Forge allocator runs on.
//!
//! [`SystemOs`] gives the engine virtual memory, a clock and entropy. [`tls`]
//! keeps one pointer for each thread and calls a hook when a thread ends.
//!
//! No function here allocates. The bindings are the few that the crate needs, so
//! it has no dependencies.
#![no_std]
#![warn(missing_docs)]

use forge_allocator_core::Platform;
use forge_allocator_core::sync::Once;

#[cfg(unix)]
#[path = "unix.rs"]
mod imp;
#[cfg(windows)]
#[path = "windows.rs"]
mod imp;

pub mod tls;

/// The operating system of this process.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemOs;

/// The facts about this machine. Read once, by the first caller.
pub fn platform() -> Option<Platform> {
    use core::cell::UnsafeCell;

    struct Slot(UnsafeCell<Platform>);
    // SAFETY: written once, before `ONCE` says so.
    unsafe impl Sync for Slot {}
    static ONCE: Once = Once::new();
    static PLATFORM: Slot = Slot(UnsafeCell::new(Platform {
        page_size: 0,
        cache_line: 0,
        granularity: 0,
        processors: 0,
        commit_step: 0,
    }));

    let ready = ONCE.is_ready()
        || ONCE.call(imp::yield_now, || match imp::probe() {
            Some(platform) => {
                // SAFETY: `ONCE` runs this once, before any read.
                unsafe { PLATFORM.0.get().write(platform) };
                true
            }
            None => false,
        });
    // SAFETY: nothing writes after `ONCE` is ready.
    ready.then(|| unsafe { *PLATFORM.0.get() })
}

/// Size of a page, or the smallest one before [`platform`] succeeded.
#[cfg(unix)]
fn page_size() -> usize {
    platform().map_or(4096, |platform| platform.page_size)
}

/// Bits that differ between two runs, for systems that refuse real entropy.
fn weak_entropy(clock: u64) -> u64 {
    let local = 0u8;
    let stack = (&raw const local).addr() as u64;
    let code = (weak_entropy as *const ()).addr() as u64;
    (clock ^ stack.rotate_left(32) ^ code).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}
