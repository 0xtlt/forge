//! Empty pages that still have their memory.
//!
//! They wait for new use for a moment, because asking the operating system for
//! the same memory again is expensive. The delay follows the program: it grows
//! while returned pages are needed again at once, and shrinks while they are not.

use crate::os::Os;
use crate::page::{PageDesc, State};
use crate::sync::Lock;
use core::cell::UnsafeCell;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// First delay, in milliseconds.
const START_DELAY: u32 = 32;
const MAX_DELAY: u32 = 250;
/// A page that is needed again after this time, in milliseconds, was returned too early.
const QUICK: u32 = 100;
/// Returned pages between two changes of the delay.
const WINDOW: u32 = 256;
const MIN_CAP: usize = 512 << 10;
/// Minimum cap for cached spare large blocks.
const SPARE_MIN_CAP: usize = 4 << 20;
pub(crate) const MAX_CAP: usize = 16 << 20;
#[cfg(not(feature = "hardened"))]
const LOCAL_CAP: usize = MAX_CAP - SPARE_MIN_CAP;
/// The cap is the recent peak divided by this.
const PEAK_SHARE: usize = 32;
/// Time after which the older half of the peak is forgotten, in milliseconds.
const PEAK_WINDOW: u32 = 1000;

fn total_bytes(charge: u64) -> usize {
    charge as u32 as usize
}

fn local_bytes(charge: u64) -> usize {
    (charge >> 32) as usize
}

#[cfg(not(feature = "hardened"))]
fn local_charge(bytes: usize, transfer: bool) -> u64 {
    ((bytes as u64) << 32) + if transfer { 0 } else { bytes as u64 }
}

struct Lists {
    /// Oldest and newest page, for small and medium pages.
    ends: [(*mut PageDesc, *mut PageDesc); 2],
}

pub struct Cold {
    lock: Lock,
    sweeping: AtomicBool,
    last_sweep: AtomicU32,
    lists: UnsafeCell<Lists>,
    /// Bytes of empty pages in the lists.
    page_bytes: AtomicUsize,
    /// One charge updates both totals. Low 32 bits count all spare bytes,
    /// high 32 bits the subset held as local blocks or unused credit.
    spare_bytes: AtomicU64,
    /// Active pages and live or locally cached large blocks.
    used: AtomicUsize,
    peak: AtomicUsize,
    previous_peak: AtomicUsize,
    peak_since: AtomicU32,
    delay: AtomicU32,
    returned: AtomicU32,
    quick: AtomicU32,
    /// Last early reuse, for short bursts that outrun the normal cap.
    reused_at: AtomicU32,
    pressure: AtomicBool,
}

impl Lists {
    unsafe fn unlink(&mut self, kind: usize, page: *mut PageDesc) {
        unsafe {
            let (next, prev) = ((*page).owned.next, (*page).owned.prev);
            let ends = &mut self.ends[kind & 1];
            if prev.is_null() {
                ends.0 = next
            } else {
                (*prev).owned.next = next
            }
            if next.is_null() {
                ends.1 = prev
            } else {
                (*next).owned.prev = prev
            }
        }
    }
}

impl Cold {
    pub const fn new() -> Self {
        Self {
            lock: Lock::new(),
            sweeping: AtomicBool::new(false),
            last_sweep: AtomicU32::new(0),
            lists: UnsafeCell::new(Lists {
                ends: [(null_mut(), null_mut()); 2],
            }),
            page_bytes: AtomicUsize::new(0),
            spare_bytes: AtomicU64::new(0),
            used: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            previous_peak: AtomicUsize::new(0),
            peak_since: AtomicU32::new(0),
            delay: AtomicU32::new(0),
            returned: AtomicU32::new(0),
            quick: AtomicU32::new(0),
            reused_at: AtomicU32::new(0),
            pressure: AtomicBool::new(false),
        }
    }

    pub fn start(&self, now: u32) {
        self.delay.store(START_DELAY, Ordering::Relaxed);
        self.peak_since.store(now, Ordering::Relaxed);
    }

    // A lease, not a list lock. The winner can return memory to the OS
    // without holding any queue lock. Explicit collections bypass the lease.
    pub fn begin_sweep(&self, now: u32) -> bool {
        if self.last_sweep.load(Ordering::Relaxed) == now
            || self
                .sweeping
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
        {
            return false;
        }
        if self.last_sweep.swap(now, Ordering::Relaxed) == now {
            self.end_sweep();
            return false;
        }
        true
    }

    pub fn end_sweep(&self) {
        self.sweeping.store(false, Ordering::Release);
    }

    pub fn page_bytes(&self) -> usize {
        self.page_bytes.load(Ordering::Relaxed)
    }

    pub fn spare_bytes(&self) -> usize {
        total_bytes(self.spare_bytes.load(Ordering::Relaxed))
    }

    #[cfg(not(feature = "hardened"))]
    pub fn has_shared(&self) -> bool {
        let charge = self.spare_bytes.load(Ordering::Relaxed);
        total_bytes(charge) > local_bytes(charge)
    }

    pub fn bytes(&self) -> usize {
        self.page_bytes() + self.spare_bytes()
    }

    fn shared_spare_cap(&self, clients: usize, local: usize) -> usize {
        // The ordinary allowance must be available even when every local
        // cache is full. Only cold pages above their usual limit borrow it.
        let pages = (self.recent_peak() / PEAK_SHARE).clamp(MIN_CAP, MAX_CAP);
        let cap = (self.spare_cap() + local).max(clients << 20).min(MAX_CAP);
        cap.saturating_sub(self.page_bytes().saturating_sub(pages))
    }

    /// Local blocks and unused credit count toward the ceiling, but only
    /// shared spares can satisfy requests from other lanes.
    #[cfg(not(feature = "hardened"))]
    fn refill_room_for(&self, charge: u64) -> usize {
        let local = local_bytes(charge);
        let shared = total_bytes(charge) - local;
        self.shared_spare_cap(0, 0)
            .saturating_sub(shared)
            .min(MAX_CAP.saturating_sub(total_bytes(charge)))
    }

    #[cfg(not(feature = "hardened"))]
    pub fn refill_room(&self) -> usize {
        self.refill_room_for(self.spare_bytes.load(Ordering::Relaxed))
    }

    /// Recheck the shared allowance and ceiling when charging, before mapping.
    #[cfg(not(feature = "hardened"))]
    pub fn reserve_refill(&self, bytes: usize) -> bool {
        self.try_charge(|charge| {
            (bytes <= self.refill_room_for(charge)).then_some(charge + bytes as u64)
        })
    }

    /// Charge newly retired blocks and credit against both limits.
    #[cfg(not(feature = "hardened"))]
    pub fn reserve_local(&self, bytes: usize) -> bool {
        let cap = self.recent_peak().clamp(SPARE_MIN_CAP, MAX_CAP);
        let charge = local_charge(bytes, false);
        self.try_charge(|before| {
            let after = before + charge;
            (local_bytes(after) <= LOCAL_CAP && total_bytes(after) <= cap).then_some(after)
        })
    }

    #[cfg(not(feature = "hardened"))]
    pub fn drop_local(&self, bytes: usize, transfer: bool) {
        self.spare_bytes
            .fetch_sub(local_charge(bytes, transfer), Ordering::Relaxed);
    }

    /// Each lane can prepay at most 1 MiB. If the pool outgrows the
    /// local allowance, only the first eight lanes retain credit on a
    /// hit. They need no counter updates to release and reclaim it.
    #[cfg(not(feature = "hardened"))]
    pub fn keep_credit(lane: usize, clients: usize) -> bool {
        lane < (MAX_CAP / 2) >> 20 || clients <= LOCAL_CAP >> 20
    }

    /// Reserve shared space against the same snapshot as the local charges.
    pub fn reserve_spare(&self, bytes: usize, batch: bool, clients: usize) -> bool {
        if self.under_pressure() || bytes > MAX_CAP {
            return false;
        }
        self.try_charge(|current| {
            let mut cap = self.shared_spare_cap(clients, local_bytes(current));
            if batch {
                cap = cap.max(self.recent_peak().min(MAX_CAP));
            }
            (total_bytes(current) + bytes <= cap).then_some(current + bytes as u64)
        })
    }

    #[allow(deprecated, reason = "Rust 1.85 predates AtomicU64::try_update")]
    fn try_charge(&self, update: impl FnMut(u64) -> Option<u64>) -> bool {
        self.spare_bytes
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, update)
            .is_ok()
    }

    pub fn under_pressure(&self) -> bool {
        self.pressure.load(Ordering::Relaxed)
    }

    pub fn drop_spare(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        self.spare_bytes.fetch_sub(bytes as u64, Ordering::Relaxed);
    }

    pub fn used(&self) -> usize {
        self.used.load(Ordering::Relaxed)
    }

    /// Memory is short: keep little, and return it at once.
    pub fn set_pressure(&self, on: bool) {
        self.pressure.store(on, Ordering::Relaxed);
    }

    fn recent_peak(&self) -> usize {
        self.peak
            .load(Ordering::Relaxed)
            .max(self.previous_peak.load(Ordering::Relaxed))
    }

    /// Bytes of empty pages that may wait here.
    pub fn cap(&self, now: u32) -> usize {
        if self.pressure.load(Ordering::Relaxed) {
            return MIN_CAP;
        }
        let last = self.reused_at.load(Ordering::Relaxed);
        let floor = if last != 0 && now.wrapping_sub(last) < QUICK {
            MIN_CAP + SPARE_MIN_CAP.saturating_sub(self.spare_bytes())
        } else {
            MIN_CAP
        };
        (self.recent_peak() / PEAK_SHARE).clamp(floor, MAX_CAP)
    }

    /// Bytes of spare large blocks that may wait here.
    pub fn spare_cap(&self) -> usize {
        if self.pressure.load(Ordering::Relaxed) {
            return 0;
        }
        (self.recent_peak() / PEAK_SHARE).clamp(SPARE_MIN_CAP, MAX_CAP)
    }

    /// A page or large block of `bytes` starts to hold live memory.
    pub fn note_use(&self, bytes: usize) {
        let used = self.used.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.peak.fetch_max(used, Ordering::Relaxed);
    }

    /// A large block of `bytes` was freed.
    pub fn note_free(&self, bytes: usize) {
        self.used.fetch_sub(bytes, Ordering::Relaxed);
    }

    /// A live large block changed capacity from `old` to `new`.
    pub fn note_resize(&self, old: usize, new: usize) {
        match new.cmp(&old) {
            core::cmp::Ordering::Greater => self.note_use(new - old),
            core::cmp::Ordering::Less => self.note_free(old - new),
            core::cmp::Ordering::Equal => {}
        }
    }

    /// Returned grains are needed again. `purged_at` is zero if they never were in use.
    pub fn note_reuse(&self, purged_at: u32, now: u32) {
        if purged_at != 0 && now.wrapping_sub(purged_at) < QUICK {
            self.quick.fetch_add(1, Ordering::Relaxed);
            self.reused_at.store(now, Ordering::Relaxed);
        }
    }

    /// A page was returned. Adapts the delay once for each window.
    pub fn note_return(&self) {
        if self.returned.fetch_add(1, Ordering::Relaxed) + 1 != WINDOW {
            return;
        }
        self.returned.store(0, Ordering::Relaxed);
        let quick = self.quick.swap(0, Ordering::Relaxed);
        let delay = self.delay.load(Ordering::Relaxed);
        let next = if quick > WINDOW / 4 {
            (delay * 2).clamp(1, MAX_DELAY)
        } else if quick < WINDOW / 20 {
            delay / 2
        } else {
            delay
        };
        self.delay.store(next, Ordering::Relaxed);
    }

    /// Tries to retain an empty page. On failure it is no longer
    /// charged to used bytes and the caller must return it directly.
    ///
    /// # Safety
    ///
    /// The caller owns the page and gives it up. No block of it is live.
    pub unsafe fn put(&self, page: *mut PageDesc, now: u32) -> bool {
        unsafe {
            let bytes = (*page).owned.span_bytes as usize;
            let kind = ((*page).owned.grains != 1) as usize;
            (*page).owned.state = State::Cold;
            (*page).owned.cold_since = now;
            self.used.fetch_sub(bytes, Ordering::Relaxed);
            self.lock
                .try_with(|| {
                    if self.page_bytes() + bytes > self.cap(now) {
                        return false;
                    }
                    self.page_bytes.fetch_add(bytes, Ordering::Relaxed);
                    let ends = &mut (&mut (*self.lists.get()).ends)[kind & 1];
                    (*page).owned.next = null_mut();
                    (*page).owned.prev = ends.1;
                    if ends.1.is_null() {
                        ends.0 = page
                    } else {
                        (*ends.1).owned.next = page
                    }
                    ends.1 = page;
                    true
                })
                .unwrap_or(false)
        }
    }

    /// Re-inserts a cold page that was just taken via [`take`](Self::take) when reassignment
    /// failed before the page became active (so `used` was not incremented yet).
    ///
    /// # Safety
    ///
    /// `page` came from [`take`](Self::take) and was not handed out or returned.
    pub unsafe fn put_back(&self, os: &impl Os, page: *mut PageDesc) {
        unsafe {
            let bytes = (*page).owned.span_bytes as usize;
            let kind = ((*page).owned.grains != 1) as usize;
            (*page).owned.state = State::Cold;
            self.page_bytes.fetch_add(bytes, Ordering::Relaxed);
            self.lock.with(os, || {
                let ends = &mut (&mut (*self.lists.get()).ends)[kind & 1];
                (*page).owned.next = null_mut();
                (*page).owned.prev = ends.1;
                if ends.1.is_null() {
                    ends.0 = page
                } else {
                    (*ends.1).owned.next = page
                }
                ends.1 = page;
            });
        }
    }

    /// Takes the newest page with `grains` grains, or null.
    pub fn take(&self, grains: u32) -> *mut PageDesc {
        if self.page_bytes() == 0 {
            return null_mut();
        }
        let kind = (grains != 1) as usize;
        self.lock
            .try_with(|| {
                // SAFETY: the lock gives this closure the lists.
                unsafe {
                    let lists = &mut *self.lists.get();
                    let page = lists.ends[kind & 1].1;
                    if !page.is_null() {
                        lists.unlink(kind, page);
                        self.page_bytes
                            .fetch_sub((*page).owned.span_bytes as usize, Ordering::Relaxed);
                    }
                    page
                }
            })
            .unwrap_or(null_mut())
    }

    pub fn advance_peak(&self, now: u32) {
        if now.wrapping_sub(self.peak_since.load(Ordering::Relaxed)) > PEAK_WINDOW {
            self.peak_since.store(now, Ordering::Relaxed);
            let peak = self.peak.swap(self.used(), Ordering::Relaxed);
            self.previous_peak.store(peak, Ordering::Relaxed);
            self.set_pressure(false);
        }
    }

    /// Time that empty pages may wait now. Zero if too many wait or memory is short.
    pub fn delay(&self, now: u32) -> u32 {
        self.advance_peak(now);
        if self.pressure.load(Ordering::Relaxed) || self.page_bytes() > self.cap(now) {
            return 0;
        }
        self.delay.load(Ordering::Relaxed)
    }

    /// Time that spare large blocks may wait now. Zero if too many wait or memory is short.
    pub fn spare_delay(&self, now: u32) -> u32 {
        self.advance_peak(now);
        let charge = self.spare_bytes.load(Ordering::Relaxed);
        let cap = if cfg!(feature = "hardened") {
            self.spare_cap()
        } else {
            self.recent_peak()
                .max(SPARE_MIN_CAP + local_bytes(charge))
                .min(MAX_CAP)
        };
        if self.pressure.load(Ordering::Relaxed) || total_bytes(charge) > cap {
            return 0;
        }
        self.delay.load(Ordering::Relaxed)
    }

    /// Takes the oldest page if it waited for `delay`, or null.
    pub fn take_expired(&self, os: &impl Os, now: u32, delay: u32, wait: bool) -> *mut PageDesc {
        self.lock.for_collection(os, wait, || {
            // SAFETY: the lock gives this closure the lists.
            unsafe {
                let lists = &mut *self.lists.get();
                let age = |page: *mut PageDesc| now.wrapping_sub((*page).owned.cold_since);
                let (small, medium) = (lists.ends[0].0, lists.ends[1].0);
                let kind = match (small.is_null(), medium.is_null()) {
                    (true, true) => return null_mut(),
                    (false, false) => (age(medium) > age(small)) as usize,
                    (small_missing, _) => small_missing as usize,
                };
                let page = if kind == 0 { small } else { medium };
                if age(page) < delay {
                    return null_mut();
                }
                lists.unlink(kind, page);
                self.page_bytes
                    .fetch_sub((*page).owned.span_bytes as usize, Ordering::Relaxed);
                page
            }
        })
    }
}

#[cfg(all(test, not(feature = "hardened")))]
#[test]
fn refills_count_local_credit_toward_the_sixteen_mib_ceiling() {
    const MIB: usize = 1 << 20;
    let cold = Cold::new();
    // Raise the shared allowance to 16 MiB so only the total can bind.
    cold.note_use(512 * MIB);
    assert!(cold.reserve_local(12 * MIB));
    assert_eq!(cold.refill_room(), 4 * MIB);
    assert!(cold.reserve_refill(4 * MIB));
    assert!(!cold.reserve_refill(2 * MIB));
    assert_eq!(cold.spare_bytes(), 16 * MIB);
}
