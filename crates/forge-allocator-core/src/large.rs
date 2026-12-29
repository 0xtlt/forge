//! Blocks with a reservation of their own.

use crate::arena::Arena;
use crate::domain::{Config, round_up};
use crate::os::{Os, Reservation};
use crate::radix::{Entry, Radix};
use crate::sync::Lock;
use core::cell::UnsafeCell;
use core::ptr::{NonNull, null_mut};
#[cfg(not(feature = "hardened"))]
use core::sync::atomic::{AtomicU64, Ordering};

/// Most addresses that a growing block reserves for its next growth.
const MAX_MARGIN: usize = 2 << 20;

/// Descriptor of one large block.
#[repr(C, align(64))]
pub struct LargeDesc {
    reservation: Reservation,
    /// Committed bytes from user start.
    bytes: usize,
    /// Leading guard offset from `reservation.start` to the user payload in `hardened` mode.
    #[cfg(feature = "hardened")]
    lead: usize,
    /// Time of the free, in milliseconds, while the block waits in [`Spare`].
    freed: u32,
    /// Only a never-issued piece of a fresh group may skip clearing on revival.
    fresh: bool,
    #[cfg(not(feature = "hardened"))]
    pub(crate) lane: u8, // Last issuing cache, or u8::MAX for an uncached allocation.
    /// Neighbor in the list of unused descriptors.
    pub next: *mut LargeDesc,
    /// Shared count of pieces still mapped at their original addresses.
    #[cfg(not(feature = "hardened"))]
    group: Option<NonNull<AtomicU64>>,
    #[cfg(not(feature = "hardened"))]
    slot: *const core::sync::atomic::AtomicPtr<u8>, // Stable across retirement and reuse.
}

impl LargeDesc {
    pub const EMPTY: LargeDesc = LargeDesc {
        reservation: Reservation {
            base: NonNull::dangling(),
            size: 0,
            start: NonNull::dangling(),
        },
        bytes: 0,
        #[cfg(feature = "hardened")]
        lead: 0,
        freed: 0,
        fresh: false,
        #[cfg(not(feature = "hardened"))]
        lane: u8::MAX,
        next: null_mut(),
        #[cfg(not(feature = "hardened"))]
        group: None,
        #[cfg(not(feature = "hardened"))]
        slot: core::ptr::null(),
    };

    /// First byte of the user payload.
    #[inline(always)]
    pub(crate) fn user_start_ref(&self) -> NonNull<u8> {
        #[cfg(feature = "hardened")]
        {
            // SAFETY: `lead` lies inside the reservation.
            unsafe { self.reservation.start.add(self.lead) }
        }
        #[cfg(not(feature = "hardened"))]
        {
            self.reservation.start
        }
    }

    /// First byte of the user payload.
    ///
    /// # Safety
    ///
    /// `large` is a valid descriptor.
    #[inline(always)]
    pub unsafe fn user_start(large: *mut LargeDesc) -> NonNull<u8> {
        unsafe { (*large).user_start_ref() }
    }

    /// Bytes that the block can hold.
    ///
    /// # Safety
    ///
    /// The caller uses the block alone.
    pub unsafe fn capacity(large: *mut LargeDesc) -> usize {
        unsafe { (*large).bytes }
    }
}

/// Blocks that wait for new use.
const SPARES: usize = 16;

#[cfg(not(feature = "hardened"))]
pub(crate) mod cache;

/// Freed large blocks that still have their memory.
///
/// Without them, a program that fills and frees a buffer in a loop pays for every page of it in
/// every round. All slots and queues share the domain's spare budget,
/// capped at 16 MiB and disabled under memory pressure.
pub struct Spare {
    lock: Lock,
    slots: UnsafeCell<[*mut LargeDesc; SPARES]>,
    #[cfg(not(feature = "hardened"))]
    pub caches: cache::Caches,
}

impl Spare {
    pub const fn new() -> Self {
        Self {
            lock: Lock::new(),
            slots: UnsafeCell::new([null_mut(); SPARES]),
            #[cfg(not(feature = "hardened"))]
            caches: cache::Caches::new(),
        }
    }

    /// Returns whether at least one slot is currently free.
    #[cfg(feature = "hardened")]
    pub fn has_slot(&self, os: &impl Os) -> bool {
        self.lock.with(os, || {
            // SAFETY: the lock gives this closure the slots.
            let slots = unsafe { &*self.slots.get() };
            slots.iter().any(|slot| slot.is_null())
        })
    }

    /// Adds a block that is in no map. False if there is no place.
    ///
    /// # Safety
    ///
    /// The caller gives the block of `large` up.
    pub unsafe fn put(
        &self,
        os: &impl Os,
        large: *mut LargeDesc,
        now: u32,
        #[cfg(not(feature = "hardened"))] cold: &crate::cold::Cold,
    ) -> bool {
        unsafe { (*large).freed = now };
        #[cfg(not(feature = "hardened"))]
        // SAFETY: the caller transferred a retired block.
        unsafe {
            if let Some(i) = cache::index((*large).bytes) {
                return self.caches.put(os, cold, i, large);
            }
        }
        self.lock.with(os, || {
            // SAFETY: the lock gives this closure the slots.
            let slots = unsafe { &mut *self.slots.get() };
            match slots.iter_mut().find(|slot| slot.is_null()) {
                Some(slot) => {
                    #[cfg(not(feature = "hardened"))]
                    let bytes = unsafe { (*large).bytes };
                    #[cfg(not(feature = "hardened"))]
                    if !cold.reserve_spare(bytes, false, self.caches.clients()) {
                        return false;
                    }
                    *slot = large;
                }
                None => return false,
            }
            true
        })
    }

    /// Takes the block with the lowest result of `rank`, or null.
    fn take_min(
        &self,
        os: &impl Os,
        wait: bool,
        rank: impl Fn(&LargeDesc) -> Option<usize>,
    ) -> *mut LargeDesc {
        self.lock.for_collection(os, wait, || {
            let mut lowest = usize::MAX;
            // SAFETY: the lock gives this closure the slots and the blocks in them.
            let slots = unsafe { &mut *self.slots.get() };
            let mut best = null_mut();
            for slot in slots {
                let Some(rank) = unsafe { slot.as_ref() }.and_then(&rank) else {
                    continue;
                };
                if rank < lowest {
                    lowest = rank;
                    best = slot;
                }
            }
            if !best.is_null() {
                return unsafe { best.replace(null_mut()) };
            }
            null_mut()
        })
    }

    /// Takes the smallest block that fits and wastes no more than a quarter, or null.
    pub fn take(&self, os: &impl Os, bytes: usize, align: usize) -> *mut LargeDesc {
        #[cfg(not(feature = "hardened"))]
        if cache::index(bytes).is_some() {
            return self.caches.take(os, bytes, align);
        }
        let block = self.take_min(os, true, |large| {
            let aligned = large.user_start_ref().addr().get() & (align - 1) == 0;
            (aligned && large.bytes >= bytes && large.bytes - bytes <= bytes / 4)
                .then_some(large.bytes)
        });
        #[cfg(not(feature = "hardened"))]
        if block.is_null() && cache::fit(bytes) != bytes {
            return self.caches.take(os, cache::fit(bytes), align);
        }
        block
    }

    /// Takes an expired queue head or the oldest expired general slot.
    pub fn take_expired(&self, os: &impl Os, now: u32, delay: u32, wait: bool) -> *mut LargeDesc {
        let age = |large: &LargeDesc| now.wrapping_sub(large.freed);
        #[cfg(not(feature = "hardened"))]
        {
            let block = self.caches.expired(os, now, delay, wait);
            if !block.is_null() {
                return block;
            }
        }
        self.take_min(os, wait, |large| {
            (age(large) >= delay).then(|| (u32::MAX - age(large)) as usize)
        })
    }
}

/// What large blocks need from their domain.
pub struct Large<'a, O> {
    pub os: &'a O,
    pub arena: &'a Arena,
    pub radix: &'a Radix,
    pub config: &'a Config,
}

impl<O: Os> Large<'_, O> {
    /// Largest alignment accepted for a large block.
    pub const MAX_ALIGN: usize = 1 << 46;

    /// The committed size of a block of `size` bytes.
    pub fn round(&self, size: usize) -> Option<usize> {
        let page = self.config.page_size;
        (size <= isize::MAX as usize - page).then(|| round_up(size, page))
    }

    /// Prepare a group for the exact-size queues. The VM explicitly
    /// permits releasing each piece independently. A failed preparation
    /// or admission gives back just that piece.
    #[cfg(not(feature = "hardened"))]
    pub fn replenish(&self, bytes: usize, spare: &Spare, cold: &crate::cold::Cold) {
        const GROUP: usize = 2 << 20;
        if !(65536..=1 << 20).contains(&bytes) || !bytes.is_power_of_two() {
            return;
        }
        // A partial group in another class can crowd out the blocks
        // returned at the end of a mixed-size allocation cycle.
        let room = cold.refill_room();
        if room < GROUP {
            return;
        }
        let Some(group) = self.arena.group(self.os) else {
            if self.os.group_limit() != 0 {
                self.replenish_batch(room, bytes, spare, cold);
            }
            return;
        };
        // Charge before mapping so concurrent refills cannot spend the same room.
        if spare.caches.reserve_refill(self.os, cold, bytes, GROUP) {
            if let Some(base) = self.os.reserve_group(GROUP, bytes) {
                // Count even the unprepared pieces before publishing the first one.
                // Another thread may take and release it while we finish the group.
                // The power-of-two check above makes this an exact division.
                let pieces = GROUP >> bytes.trailing_zeros();
                unsafe {
                    group.as_ref().store(pieces as u64, Ordering::Relaxed);
                    self.enqueue(base, GROUP, bytes, Some(group), spare, cold);
                }
                return;
            }
            cold.drop_spare(GROUP);
        }
        // SAFETY: the count is still zero and no piece was published.
        unsafe { self.arena.recycle_group(self.os, group) };
    }

    // Keep the larger refill off the normal separated-group path.
    #[cfg(not(feature = "hardened"))]
    #[cold]
    #[inline(never)]
    fn replenish_batch(&self, room: usize, bytes: usize, spare: &Spare, cold: &crate::cold::Cold) {
        let total = room & !(bytes - 1);
        if !spare.caches.reserve_refill(self.os, cold, bytes, total) {
            return;
        }
        if let Some(base) = self.os.reserve_batch(total, bytes) {
            // SAFETY: the batch has independent pieces and owns no slot.
            unsafe { self.enqueue(base, total, bytes, None, spare, cold) };
        } else {
            cold.drop_spare(total);
        }
    }

    /// # Safety
    ///
    /// The caller owns `total / bytes` independent, prepaid reservations from `base`.
    /// If present, the group count includes every piece, even on failure.
    #[cfg(not(feature = "hardened"))]
    #[inline(always)]
    unsafe fn enqueue(
        &self,
        base: NonNull<u8>,
        total: usize,
        bytes: usize,
        group: Option<NonNull<AtomicU64>>,
        spare: &Spare,
        cold: &crate::cold::Cold,
    ) {
        // Prepare the batch's radix nodes together. Interleaving page-aligned
        // nodes with small descriptors wastes nearly a page per node. On
        // failure we can still admit individual pieces with usable paths.
        let prepare = |addr, len| {
            self.radix
                .prepare(self.arena, self.os, addr, len, self.config.page_shift)
        };
        let addr = base.addr().get();
        let prepared = group.is_none() && Radix::covers(addr, total) && prepare(addr, total);
        let now = self.os.now_ms() as u32;
        let mut offset = 0;
        while offset < total {
            // SAFETY: all pieces are disjoint, aligned and accessible. The
            // radix path is prepared here but published only on revival.
            unsafe {
                let start = base.add(offset);
                let addr = start.addr().get();
                let reservation = Reservation {
                    start,
                    base: start,
                    size: bytes,
                };
                let desc = self.arena.large(self.os);
                if desc.is_null() {
                    cold.drop_spare(bytes);
                    self.os.release(reservation);
                    if let Some(group) = group {
                        self.drop_piece(group);
                    }
                } else {
                    desc.write(LargeDesc {
                        reservation,
                        bytes,
                        group,
                        freed: now,
                        fresh: true,
                        ..LargeDesc::EMPTY
                    });
                    let ready = prepared || (Radix::covers(addr, bytes) && prepare(addr, 1));
                    if !ready || cold.under_pressure() || !spare.caches.put_reserved(self.os, desc)
                    {
                        cold.drop_spare(bytes);
                        self.release(desc);
                    }
                }
            }
            offset += bytes;
        }
    }

    /// A zeroed block, or null. `margin` addresses behind it stay reserved for growth.
    pub fn alloc(&self, size: usize, align: usize, margin: usize, lane: u8) -> *mut u8 {
        let Some(bytes) = self.round(size) else {
            return null_mut();
        };
        let page = self.config.page_size;
        let align = align.max(page);
        if bytes == 0 || align > Self::MAX_ALIGN {
            return null_mut();
        }
        let large = self.arena.large(self.os);
        if large.is_null() {
            return null_mut();
        }
        #[cfg(feature = "hardened")]
        {
            let _ = (margin, lane);
            let lead = align;
            let Some(total) = lead.checked_add(bytes).and_then(|n| n.checked_add(page)) else {
                // SAFETY: `large` came from `arena.large` and was not published.
                unsafe { self.arena.recycle_large(self.os, large) };
                return null_mut();
            };
            let reserved = self.os.reserve(total, align);
            // SAFETY: the reservation is new, and the descriptor is unused.
            unsafe {
                if let Some(reservation) = reserved {
                    let user_start = reservation.start.add(lead);
                    let start = user_start.addr().get();
                    if Radix::covers(start, bytes)
                        && self
                            .radix
                            .prepare(self.arena, self.os, start, 1, self.config.page_shift)
                        && self.os.guard(reservation.start, lead).is_ok()
                        && (self.config.commit_step == 0 || self.os.commit(user_start, bytes))
                        && self.os.guard(user_start.add(bytes), page).is_ok()
                    {
                        large.write(LargeDesc {
                            reservation,
                            bytes,
                            lead,
                            ..LargeDesc::EMPTY
                        });
                        self.radix
                            .set_one(start, self.config.page_shift, Entry::Large(large));
                        return user_start.as_ptr();
                    }
                    self.os.release(reservation);
                }
                self.arena.recycle_large(self.os, large);
            }
            null_mut()
        }
        #[cfg(not(feature = "hardened"))]
        {
            let margin = margin & !(page - 1);
            let mut reserved = match margin {
                0 => None,
                _ => bytes
                    .checked_add(margin)
                    .and_then(|total| self.os.reserve(total, align)),
            };
            if reserved.is_none() {
                reserved = self.os.reserve(bytes, align);
            }
            // SAFETY: the reservation is new, and the descriptor is unused.
            unsafe {
                if let Some(reservation) = reserved {
                    let start = reservation.start.addr().get();
                    if Radix::covers(start, bytes)
                        && self
                            .radix
                            .prepare(self.arena, self.os, start, 1, self.config.page_shift)
                        && (self.config.commit_step == 0
                            || self.os.commit(reservation.start, bytes))
                    {
                        large.write(LargeDesc {
                            reservation,
                            bytes,
                            lane,
                            ..LargeDesc::EMPTY
                        });
                        self.radix
                            .set_one(start, self.config.page_shift, Entry::Large(large));
                        return reservation.start.as_ptr();
                    }
                    self.os.release(reservation);
                }
                self.arena.recycle_large(self.os, large);
            }
            null_mut()
        }
    }

    /// Takes the block out of the map. Only the caller can reach it from here.
    ///
    /// This comes before the release. Another thread can get the same addresses right after that.
    ///
    /// # Safety
    ///
    /// The caller gives the block of `large` up.
    #[cfg(not(feature = "hardened"))]
    pub unsafe fn retire(&self, large: *mut LargeDesc, leaf: &crate::radix::Leaf) {
        unsafe {
            let start = LargeDesc::user_start(large).addr().get();
            (*large).slot = self.radix.retire(start, self.config.page_shift, leaf);
        }
    }

    /// Atomically claims and removes `large` at `address` from the radix map.
    ///
    /// Returns `false` if another thread already claimed or freed this entry.
    #[cfg(feature = "hardened")]
    pub fn try_retire(&self, address: usize, large: *mut LargeDesc) -> bool {
        self.radix
            .take_large(address, self.config.page_shift, large)
    }

    /// Puts a spare in the map and reports whether it still contains only zeroes.
    ///
    /// # Safety
    ///
    /// The caller owns the retired block.
    pub unsafe fn revive(&self, large: *mut LargeDesc, lane: u8) -> (*mut u8, bool) {
        #[cfg(feature = "hardened")]
        let _ = lane;
        #[cfg(not(feature = "hardened"))]
        unsafe {
            (*large).lane = lane;
        }
        unsafe {
            let start = LargeDesc::user_start(large);
            // Consume freshness before publication, even for an ordinary allocation.
            let zeroed = core::mem::take(&mut (*large).fresh);
            #[cfg(not(feature = "hardened"))]
            if let Some(slot) = (*large).slot.as_ref() {
                slot.store(Entry::Large(large).encode(), Ordering::Release);
                return (start.as_ptr(), zeroed);
            }
            self.radix.set_one(
                start.addr().get(),
                self.config.page_shift,
                Entry::Large(large),
            );
            (start.as_ptr(), zeroed)
        }
    }

    /// # Safety
    ///
    /// The caller has just unmapped one piece and owns its count.
    #[cfg(not(feature = "hardened"))]
    unsafe fn drop_piece(&self, group: NonNull<AtomicU64>) {
        // The last release must observe all earlier decrements before the
        // arena can reuse the word as a non-atomic free-list link.
        if unsafe { group.as_ref().fetch_sub(1, Ordering::AcqRel) } == 1 {
            unsafe { self.arena.recycle_group(self.os, group) };
        }
    }

    /// Gives the memory of a retired block back.
    ///
    /// # Safety
    ///
    /// The caller owns the retired block.
    pub unsafe fn release(&self, large: *mut LargeDesc) {
        unsafe {
            self.os.release((*large).reservation);
            #[cfg(not(feature = "hardened"))]
            if let Some(group) = (*large).group {
                self.drop_piece(group);
            }
            self.arena.recycle_large(self.os, large);
        }
    }

    /// Changes the size at the same address.
    ///
    /// # Safety
    ///
    /// The caller uses the block alone.
    pub unsafe fn resize(&self, large: *mut LargeDesc, size: usize) -> bool {
        let Some(bytes) = self.round(size) else {
            return false;
        };
        #[cfg(feature = "hardened")]
        unsafe {
            let old_bytes = (*large).bytes;
            if bytes > old_bytes {
                return false;
            }
            let user_start = (*large).user_start_ref();
            if bytes < old_bytes {
                let page = self.config.page_size;
                let lead = (*large).lead;
                let reservation = (*large).reservation;
                if self.os.guard(user_start.add(bytes), page).is_err() {
                    return false;
                }
                (*large).reservation = self.os.trim(reservation, lead + bytes + page);
                (*large).bytes = bytes;
            }
            // Scrub only retained tail bytes inside the last kept OS page, never pages that are
            // being guarded or trimmed/unmapped.
            if bytes > size {
                crate::page::scrub(user_start.add(size).as_ptr(), bytes - size);
            }
            true
        }
        #[cfg(not(feature = "hardened"))]
        unsafe {
            let reservation = (*large).reservation;
            let start = reservation.start;
            if bytes <= (*large).bytes {
                if bytes != (*large).bytes {
                    (*large).reservation = self.os.trim(reservation, bytes);
                    (*large).bytes = bytes;
                }
                return true;
            }
            let room = reservation.size - (start.addr().get() - reservation.base.addr().get());
            if bytes <= room {
                let old = (*large).bytes;
                if self.config.commit_step != 0 && !self.os.commit(start.add(old), bytes - old) {
                    return false;
                }
                (*large).bytes = bytes;
                return true;
            }
            if reservation.base != start {
                return false;
            }
            match self.os.remap(reservation, bytes, false) {
                Some(grown) => {
                    (*large).reservation = grown;
                    (*large).bytes = bytes;
                    true
                }
                None => false,
            }
        }
    }

    /// Grows the block and lets the operating system move it. Null if that is not possible, with
    /// the block unchanged.
    ///
    /// # Safety
    ///
    /// The caller uses the block alone.
    pub unsafe fn remap(&self, large: *mut LargeDesc, size: usize, align: usize) -> *mut u8 {
        #[cfg(feature = "hardened")]
        {
            let _ = (large, size, align);
            null_mut()
        }
        #[cfg(not(feature = "hardened"))]
        {
            let Some(bytes) = self.round(size) else {
                return null_mut();
            };
            unsafe {
                let reservation = (*large).reservation;
                if reservation.base != reservation.start || align > self.config.page_size {
                    return null_mut();
                }
                // Everything that can fail comes first.
                let Some(path) = Radix::path(self.arena, self.os) else {
                    return null_mut();
                };
                let shift = self.config.page_shift;
                let old = reservation.start.addr().get();
                // The old entry goes before the move. Another thread can get the old addresses, and
                // publish its own entry there, before this call returns.
                self.radix.set_one(old, shift, Entry::Nothing);
                let moved = self.os.remap(reservation, bytes, true);
                let (current, result) = match moved {
                    Some(moved) if Radix::covers(moved.start.addr().get(), bytes) => {
                        if moved.start != reservation.start {
                            if let Some(group) = (*large).group.take() {
                                self.drop_piece(group);
                            }
                        }
                        (*large).reservation = moved;
                        (*large).bytes = bytes;
                        (moved, moved.start.as_ptr())
                    }
                    Some(_) => self.os.fatal(),
                    None => (reservation, null_mut()),
                };
                let start = current.start.addr().get();
                self.radix
                    .set_with(self.arena, self.os, path, start, shift, Entry::Large(large));
                result
            }
        }
    }

    /// Addresses to reserve behind a block that grows to `size`.
    pub fn margin(size: usize) -> usize {
        (size / 4).min(MAX_MARGIN)
    }
}
