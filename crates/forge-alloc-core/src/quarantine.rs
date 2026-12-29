//! Bounded FIFO quarantine for freed small and medium blocks in the `hardened` profile.
//!
//! Blocks in the quarantine have already had their occupation bit cleared (`1 -> 0`),
//! their tail canary verified, and their slot bytes scrubbed to zero. Their page's
//! `Hot::out` count still includes them until they are evicted and handed back to the
//! page's local or remote free list, which keeps the page descriptor, radix entries,
//! and occupation bitmap valid while the block waits.

use crate::os::Os;
use crate::page::PageDesc;
use crate::sync::Lock;
use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::ptr::null_mut;

/// Maximum total block bytes retained across all quarantine shards in a domain (1 MiB).
pub const QUARANTINE_CAP_BYTES: usize = 1 << 20;

/// FIFO ring capacity per shard (16 shards * 512 entries = 8,192 entries, 128 KiB in `.bss`).
pub const SHARD_SLOTS: usize = if cfg!(miri) { 64 } else { 512 };

/// Maximum entries popped in a single lock acquisition.
pub const DRAIN_BATCH: usize = 32;

/// One quarantined small/medium block awaiting delayed reuse.
#[derive(Clone, Copy)]
pub struct QuarantineEntry {
    pub page: *mut PageDesc,
    pub block: *mut u8,
}

impl QuarantineEntry {
    pub const EMPTY: Self = Self {
        page: null_mut(),
        block: null_mut(),
    };
}

struct Ring {
    head: usize,
    tail: usize,
    len: usize,
    bytes: usize,
    entries: [QuarantineEntry; SHARD_SLOTS],
}

/// One shard of the domain's bounded FIFO quarantine.
///
/// All fields initialize to zero so `Domain::new()` remains all-zero in `.bss`.
#[repr(C, align(128))]
pub struct QuarantineShard {
    lock: Lock,
    ring: UnsafeCell<Ring>,
}

impl QuarantineShard {
    pub const fn new() -> Self {
        Self {
            lock: Lock::new(),
            ring: UnsafeCell::new(Ring {
                head: 0,
                tail: 0,
                len: 0,
                bytes: 0,
                entries: [QuarantineEntry::EMPTY; SHARD_SLOTS],
            }),
        }
    }

    /// Attempts to enqueue `(page, block)` of `stride` bytes under `byte_cap`.
    ///
    /// Evicts oldest entries into `evicted` as needed so `bytes + stride <= byte_cap`
    /// and `len < SHARD_SLOTS`. Returns `(pushed, initialized_evictions)`. If `pushed` is `false`,
    /// `evicted` filled before enough room was freed; the caller must release those entries
    /// outside the lock and retry.
    ///
    /// # Safety
    ///
    /// `page` must remain valid while any of its blocks sit in the quarantine (guaranteed
    /// because `Hot::out` counts quarantined blocks).
    pub unsafe fn push<'a>(
        &self,
        os: &impl Os,
        page: *mut PageDesc,
        block: *mut u8,
        stride: usize,
        byte_cap: usize,
        evicted: &'a mut [MaybeUninit<QuarantineEntry>; DRAIN_BATCH],
    ) -> (bool, &'a [QuarantineEntry]) {
        let (pushed, count) = self.lock.with(os, || unsafe {
            let ring = &mut *self.ring.get();
            let mut count = 0;
            while ring.len > 0 && (ring.len == SHARD_SLOTS || ring.bytes + stride > byte_cap) {
                if count == DRAIN_BATCH {
                    return (false, count);
                }
                let entry = ring.entries[ring.head];
                ring.entries[ring.head] = QuarantineEntry::EMPTY;
                ring.head = (ring.head + 1) % SHARD_SLOTS;
                ring.len -= 1;
                ring.bytes -= (*entry.page).shared.stride as usize;
                evicted[count].write(entry);
                count += 1;
            }
            ring.entries[ring.tail] = QuarantineEntry { page, block };
            ring.tail = (ring.tail + 1) % SHARD_SLOTS;
            ring.len += 1;
            ring.bytes += stride;
            (true, count)
        });
        // SAFETY: both exits count only the entries written above. MaybeUninit<T>
        // has the size and alignment of T, and the slice borrows the caller's array.
        let initialized = unsafe { core::slice::from_raw_parts(evicted.as_ptr().cast(), count) };
        (pushed, initialized)
    }

    /// Pops up to `DRAIN_BATCH` oldest entries from this shard.
    pub fn pop_batch(&self, os: &impl Os, out: &mut [QuarantineEntry; DRAIN_BATCH]) -> usize {
        self.lock.with(os, || unsafe {
            let ring = &mut *self.ring.get();
            let mut count = 0;
            while ring.len > 0 && count < DRAIN_BATCH {
                let entry = ring.entries[ring.head];
                ring.entries[ring.head] = QuarantineEntry::EMPTY;
                ring.head = (ring.head + 1) % SHARD_SLOTS;
                ring.len -= 1;
                ring.bytes -= (*entry.page).shared.stride as usize;
                out[count] = entry;
                count += 1;
            }
            count
        })
    }

    /// Visits every entry currently in this shard and verifies its byte accounting.
    ///
    /// # Safety
    ///
    /// No other thread may access the domain during the call.
    pub unsafe fn audit(&self, mut visit: impl FnMut(QuarantineEntry)) -> Option<usize> {
        unsafe {
            let ring = &*self.ring.get();
            if ring.len > SHARD_SLOTS {
                return None;
            }
            let mut bytes = 0usize;
            for i in 0..ring.len {
                let idx = (ring.head + i) % SHARD_SLOTS;
                let entry = ring.entries[idx];
                if entry.page.is_null() || entry.block.is_null() {
                    return None;
                }
                bytes += (*entry.page).shared.stride as usize;
                visit(entry);
            }
            (bytes == ring.bytes).then_some(bytes)
        }
    }
}
