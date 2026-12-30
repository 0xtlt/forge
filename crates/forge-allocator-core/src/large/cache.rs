//! Bounded thread caches and shared size queues for retired large blocks.

// Standard extents from 36 to 64 KiB in 4 KiB steps, then powers of
// two through 1 MiB. Only powers of two participate in group refill.

use super::LargeDesc;
use crate::cold::Cold;
use crate::os::Os;
use crate::sync::Lock;
use core::cell::UnsafeCell;
use core::mem::replace;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

const SMALL_EXTENT: usize = 64 << 10;
const POWERS: usize = 5;
const CLASSES: usize = POWERS + 7;
const BATCH: usize = 8;
const LIMIT: usize = 1 << 20;
const LANES: usize = if cfg!(miri) { 2 } else { 32 };

pub(super) fn index(bytes: usize) -> Option<usize> {
    if (36 << 10..SMALL_EXTENT).contains(&bytes) && bytes % 4096 == 0 {
        Some(POWERS + ((bytes - (36 << 10)) >> 12))
    } else if (SMALL_EXTENT..=LIMIT).contains(&bytes) && bytes.is_power_of_two() {
        Some((bytes.trailing_zeros() - SMALL_EXTENT.trailing_zeros()) as usize)
    } else {
        None
    }
}

// Non-power-of-two requests can also use a larger exact class
// within the same waste limit as the general slots.
pub(super) fn fit(bytes: usize) -> usize {
    if bytes > SMALL_EXTENT && bytes < LIMIT {
        let next = bytes.next_power_of_two();
        if next - bytes <= bytes / 4 {
            return next;
        }
    }
    bytes
}

// Only the owner of the list touches links. Batches pass between
// locks by value, never by borrowing the other queue.
struct Bin {
    first: *mut LargeDesc,
    last: *mut LargeDesc,
    len: usize,
}

impl Bin {
    const EMPTY: Self = Self {
        first: null_mut(),
        last: null_mut(),
        len: 0,
    };

    unsafe fn append(&mut self, other: Self) {
        unsafe {
            if self.first.is_null() {
                self.first = other.first;
            } else {
                (*self.last).next = other.first;
            }
            self.last = other.last;
            self.len += other.len;
        }
    }

    unsafe fn push(&mut self, block: *mut LargeDesc) {
        unsafe {
            (*block).next = null_mut();
            self.append(Self {
                first: block,
                last: block,
                len: 1,
            });
        }
    }

    unsafe fn pop(&mut self) -> *mut LargeDesc {
        let first = self.first;
        if !first.is_null() {
            self.len -= 1;
            self.first = unsafe { (*first).next };
            if self.first.is_null() {
                self.last = null_mut();
            }
        }
        first
    }
}

#[repr(align(128))]
struct Queue {
    lock: Lock,
    bin: UnsafeCell<Bin>,
}

impl Queue {
    const fn new() -> Self {
        Self {
            lock: Lock::new(),
            bin: UnsafeCell::new(Bin::EMPTY),
        }
    }

    fn with<R>(&self, os: &impl Os, f: impl FnOnce(&mut Bin) -> R) -> R {
        // SAFETY: this queue has its own lock.
        self.lock.with(os, || f(unsafe { &mut *self.bin.get() }))
    }
}

#[repr(C)]
struct Local {
    // When there is room, keep credit for the next free to avoid
    // bouncing the domain counters between cores on every operation.
    reserved: usize,
    held: usize,
    count: usize,
    last: u32,
    receiving: bool,
    bins: [Bin; CLASSES],
}

impl Local {
    fn return_credit(&mut self, cold: &Cold) {
        let unused = self.reserved - self.held;
        if unused != 0 {
            cold.drop_local(unused, false);
            self.reserved = self.held;
        }
    }
}

#[repr(C, align(128))]
pub(crate) struct Cache {
    lock: Lock,
    local: UnsafeCell<Local>,
}

impl Cache {
    const fn new() -> Self {
        Self {
            lock: Lock::new(),
            local: UnsafeCell::new(Local {
                bins: [const { Bin::EMPTY }; CLASSES],
                reserved: 0,
                held: 0,
                count: 0,
                last: 0,
                receiving: false,
            }),
        }
    }

    fn with<R>(&self, os: &impl Os, f: impl FnOnce(&mut Local) -> R) -> R {
        // SAFETY: the owner and the domain collector serialize here.
        self.lock.with(os, || f(unsafe { &mut *self.local.get() }))
    }

    pub fn take(
        &self,
        os: &impl Os,
        cold: &Cold,
        bytes: usize,
        keep_credit: bool,
    ) -> *mut LargeDesc {
        let capacity = fit(bytes);
        let Some(i) = index(capacity) else {
            return null_mut();
        };
        self.with(os, |local| {
            let Some(bin) = local.bins.get_mut(i) else {
                return null_mut();
            };
            if bytes == SMALL_EXTENT {
                local.receiving = true;
            }
            // SAFETY: the cache owns all blocks on this list.
            let block = unsafe { bin.pop() };
            if !block.is_null() {
                local.held -= capacity;
                local.count -= 1;
                if !keep_credit {
                    local.return_credit(cold);
                }
            }
            block
        })
    }

    // Local blocks stay charged as live until transfer or release.
    // Statistics subtract them and report only occupied spare bytes.
    pub fn counts(&self, os: &impl Os) -> (usize, usize, usize) {
        self.with(os, |l| (l.count, l.held, l.reserved - l.held))
    }

    // Stop accepting transfers before the owner drains this lane at exit.
    pub fn close(&self, os: &impl Os) {
        self.with(os, |l| l.receiving = false);
    }

    // The sender has already detached and paid for the whole 64 KiB batch.
    // A recycled lane is a valid destination once its new owner uses this bin.
    unsafe fn accept(&self, cold: &Cold, batch: &mut Bin, now: u32) -> bool {
        self.lock.try_with(|| unsafe {
            let local = &mut *self.local.get();
            let bytes = batch.len * SMALL_EXTENT;
            if !local.receiving || local.held + bytes > LIMIT {
                return false;
            }
            let credit = (local.reserved - local.held).min(bytes);
            if credit != 0 {
                cold.drop_local(credit, false);
            }
            local.reserved += bytes - credit;
            local.held += bytes;
            local.count += batch.len;
            local.last = now;
            local.bins[0].append(replace(batch, Bin::EMPTY));
            true
        }) == Some(true)
    }

    pub fn evict(
        &self,
        os: &impl Os,
        cold: &Cold,
        now: u32,
        delay: u32,
        wait: bool,
    ) -> *mut LargeDesc {
        self.lock.for_collection(os, wait, || {
            // SAFETY: the cache lock protects the lists and their charges.
            let local = unsafe { &mut *self.local.get() };
            let mut block = null_mut();
            for bin in &mut local.bins {
                // SAFETY: the cache lock protects the list and its charge.
                unsafe {
                    if !bin.first.is_null() && now.wrapping_sub((*bin.first).freed) >= delay {
                        block = bin.pop();
                        local.held -= (*block).bytes;
                        local.count -= 1;
                        break;
                    }
                }
            }
            if !block.is_null() || now.wrapping_sub(local.last) >= delay {
                local.return_credit(cold);
            }
            block
        })
    }
}

pub(crate) struct Caches {
    owners: AtomicU32,
    sweep: AtomicUsize,
    pub lanes: [Cache; LANES],
    queues: [Queue; CLASSES],
}

impl Caches {
    pub const fn new() -> Self {
        Self {
            owners: AtomicU32::new(0),
            sweep: AtomicUsize::new(0),
            lanes: [const { Cache::new() }; LANES],
            queues: [const { Queue::new() }; CLASSES],
        }
    }

    pub fn clients(&self) -> usize {
        self.owners.load(Ordering::Relaxed).count_ones() as usize
    }

    pub fn next_lane(&self) -> &Cache {
        &self.lanes[self.sweep.fetch_add(1, Ordering::Relaxed) % LANES]
    }

    // The domain owns the storage, so collection never dereferences
    // a running thread's heap, even during exit and heap recycling.
    pub fn claim(&self) -> usize {
        let mut owners = self.owners.load(Ordering::Relaxed);
        loop {
            let i = owners.trailing_ones() as usize;
            if i == LANES {
                return usize::MAX;
            }
            match self.owners.compare_exchange_weak(
                owners,
                owners | (1 << i),
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return i,
                Err(next) => owners = next,
            }
        }
    }

    pub fn relinquish(&self, i: usize) {
        if i < LANES {
            self.owners.fetch_and(!(1 << i), Ordering::Release);
        }
    }

    // Transfer full 64 KiB batches. Other sizes keep one local block.
    pub unsafe fn put_local(
        &self,
        os: &impl Os,
        cold: &Cold,
        lane: usize,
        block: *mut LargeDesc,
        now: u32,
    ) -> Option<usize> {
        let cache = self.lanes.get(lane)?;
        // SAFETY: the caller retired this block and owns its descriptor.
        let bytes = unsafe { (*block).bytes };
        let i = index(bytes)?;
        let queue = self.queues.get(i)?;
        if cold.under_pressure() {
            return None;
        }
        let mut batch = Bin::EMPTY;
        cache.with(os, |local| {
            let bin = local.bins.get_mut(i)?;
            let limit = if bytes == SMALL_EXTENT { BATCH } else { 1 };
            if bin.len >= limit || local.held + bytes > LIMIT {
                return None;
            }
            let need = (local.held + bytes).saturating_sub(local.reserved);
            if need != 0 {
                // Charge return batches together where the budget allows.
                let chunk = if bytes == SMALL_EXTENT && unsafe { (*block).lane as usize != lane } {
                    ((BATCH - bin.len) * bytes).min(LIMIT - local.reserved)
                } else {
                    need
                };
                if cold.reserve_local(chunk) {
                    local.reserved += chunk;
                } else if chunk > need && cold.reserve_local(need) {
                    local.reserved += need;
                } else {
                    return None;
                }
            }
            local.last = now;
            local.held += bytes;
            local.count += 1;
            // SAFETY: the cache now owns the retired block.
            unsafe {
                (*block).freed = now;
                bin.push(block);
            }
            if bin.len == BATCH {
                batch = replace(bin, Bin::EMPTY);
                local.held -= BATCH * bytes;
                local.reserved -= BATCH * bytes;
                local.count -= BATCH;
            }
            Some(())
        })?;
        let n = batch.len;
        if n != 0 {
            // No nested locks or waiting on a busy producer. The last
            // block's issuing lane is only a locality hint for this batch.
            let destination = unsafe { (*block).lane as usize };
            if destination != lane
                && self
                    .lanes
                    .get(destination)
                    .is_some_and(|cache| unsafe { cache.accept(cold, &mut batch, now) })
            {
                return Some(0);
            }
            cold.drop_local(n * bytes, true);
            // SAFETY: this nonempty batch left the cache, still charged.
            queue.with(os, |bin| unsafe { bin.append(batch) });
        }
        Some(n)
    }

    // A concurrent return may have filled this queue since the miss.
    // Charge under its lock, then drop the lock before entering the VM.
    pub fn reserve_refill(&self, os: &impl Os, cold: &Cold, bytes: usize, total: usize) -> bool {
        index(bytes)
            .and_then(|i| self.queues.get(i))
            .is_some_and(|queue| queue.with(os, |bin| bin.len == 0 && cold.reserve_refill(total)))
    }

    // The entire refill was charged before mapping any pieces.
    pub unsafe fn put_reserved(&self, os: &impl Os, block: *mut LargeDesc) -> bool {
        // SAFETY: the caller owns this fresh, unpublished piece.
        let Some(queue) = index(unsafe { (*block).bytes }).and_then(|i| self.queues.get(i)) else {
            return false;
        };
        queue.with(os, |bin| unsafe { bin.push(block) });
        true
    }

    pub unsafe fn put(&self, os: &impl Os, cold: &Cold, i: usize, block: *mut LargeDesc) -> bool {
        let Some(queue) = self.queues.get(i) else {
            return false;
        };
        // SAFETY: the caller transfers a retired block of this class.
        queue.with(os, |bin| unsafe {
            if !cold.reserve_spare((*block).bytes, bin.len >= 3, self.clients()) {
                return false;
            }
            bin.push(block);
            true
        })
    }

    pub fn take(&self, os: &impl Os, bytes: usize, align: usize) -> *mut LargeDesc {
        let Some(i) = index(bytes) else {
            return null_mut();
        };
        let Some(queue) = self.queues.get(i) else {
            return null_mut();
        };
        queue.with(os, |bin| {
            // SAFETY: the queue owns the front until popped.
            unsafe {
                if !bin.first.is_null()
                    && (*bin.first).user_start_ref().addr().get() & (align - 1) == 0
                {
                    return bin.pop();
                }
            }
            null_mut()
        })
    }

    pub fn expired(&self, os: &impl Os, now: u32, delay: u32, wait: bool) -> *mut LargeDesc {
        for queue in &self.queues {
            // SAFETY: the queue owns the front until popped.
            let block = queue.lock.for_collection(os, wait, || unsafe {
                let bin = &mut *queue.bin.get();
                if !bin.first.is_null() && now.wrapping_sub((*bin.first).freed) >= delay {
                    bin.pop()
                } else {
                    null_mut()
                }
            });
            if !block.is_null() {
                return block;
            }
        }
        null_mut()
    }
}
