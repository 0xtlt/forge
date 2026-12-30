//! The state of one thread.

use crate::classes::{CLASS_COUNT, FIRST_MEDIUM_CLASS, MEDIUM_PAGE, SMALL_PAGE};
use crate::page::PageDesc;
use core::mem::offset_of;
use core::ptr::null_mut;

// Only the smallest runs (16 to 56 blocks per page) turn over often
// enough to keep additional full pages on the same clock.
#[cfg(not(feature = "hardened"))]
const FIRST_SHORT: usize = FIRST_MEDIUM_CLASS - 16;
#[cfg(not(feature = "hardened"))]
pub(crate) const SLOTS: usize = CLASS_COUNT + 2 * (FIRST_MEDIUM_CLASS - FIRST_SHORT);
#[cfg(feature = "hardened")]
pub(crate) const SLOTS: usize = CLASS_COUNT;

fn is_medium(slot: usize) -> bool {
    (FIRST_MEDIUM_CLASS..CLASS_COUNT).contains(&slot)
}

/// Keep enough slots to cover the full range of small classes.
pub const MAX_ACTIVE: usize = FIRST_MEDIUM_CLASS;
/// Pages of 256 KiB among them.
pub const MAX_ACTIVE_MEDIUM: usize = 8;
/// Bytes that the kept pages may have reserved together.
pub const MAX_ACTIVE_BYTES: usize =
    (MAX_ACTIVE - MAX_ACTIVE_MEDIUM) * SMALL_PAGE + MAX_ACTIVE_MEDIUM * MEDIUM_PAGE;

// Four small pages and one medium page span 512 KiB. A heap may
// trade its medium page for another small page.
const COMPACT_ACTIVE: usize = 5;
const COMPACT_MEDIUM: usize = 1;
#[cfg(not(feature = "hardened"))]
const SUSTAINED_MISSES: u16 = 1024;

/// Never written, because no check on it succeeds.
#[repr(transparent)]
struct ReadOnly<T>(T);
// SAFETY: the two statics below are only read.
unsafe impl<T> Sync for ReadOnly<T> {}

static SENTINEL: ReadOnly<PageDesc> = ReadOnly(PageDesc::sentinel());
static DETACHED: ReadOnly<ThreadHeap> = ReadOnly(ThreadHeap {
    detached: true,
    ..ThreadHeap::EMPTY
});

const fn sentinel() -> *mut PageDesc {
    (&raw const SENTINEL).cast_mut().cast()
}

/// The pages that one thread allocates from.
///
/// Generated code reads `current`, which is at offset zero.
#[repr(C, align(128))]
pub struct ThreadHeap {
    /// Current pages followed by optional full pages. Empty slots hold the sentinel.
    pub(crate) current: [*mut PageDesc; SLOTS],
    // Small classes with a proven local return.
    #[cfg(not(feature = "hardened"))]
    pub(crate) reuse: u64,
    /// Last attached page. Sized frees can skip the class lookup while
    /// adjacent frees keep landing in the same page.
    #[cfg(not(feature = "hardened"))]
    pub(crate) recent: *mut PageDesc,
    /// Exclusive domain cache index, or out of range when all are busy.
    #[cfg(not(feature = "hardened"))]
    pub(crate) cache: usize,
    /// Previous direct allocation size, to recognize repeated demand.
    #[cfg(not(feature = "hardened"))]
    pub(crate) previous_large: usize,
    /// Consecutive requests of this size, including cache hits.
    #[cfg(not(feature = "hardened"))]
    pub(crate) repeated_large: u16,
    /// Requests in this run that missed the lane cache.
    #[cfg(not(feature = "hardened"))]
    pub(crate) missed_large: u16,
    /// Wait for sustained demand before reserving a group for this run.
    #[cfg(not(feature = "hardened"))]
    pub(crate) defer_refill: bool,
    /// Excess page attachments while using the smaller cache.
    #[cfg(not(feature = "hardened"))]
    turnover: u16,
    /// Reuse hints for irregular direct allocation sizes, indexed by page count.
    #[cfg(not(feature = "hardened"))]
    large_sizes: u64,
    /// Last radix leaf used to free a block outside the current page.
    pub(crate) leaf: crate::radix::Leaf,
    /// Classes with a page, in the order of the clock. The last place is for a page that just came.
    active: [u8; MAX_ACTIVE + 1],
    // Inverse of active for attached classes, updated on swap removal.
    positions: [u8; SLOTS],
    /// State of these pages when the clock passed last.
    seen: [usize; MAX_ACTIVE + 1],
    active_len: u32,
    active_medium: u32,
    hand: u32,
    /// Sample ordinary traffic even if it never changes the active set.
    pub(crate) ticks: u8,
    idle_since: u32,
    /// Depots that this thread uses first.
    pub(crate) shard: u32,
    /// Bytes given back to other threads since the last maintenance.
    pub(crate) credit: u32,
    /// The thread has no state: it starts, it ends, or it has no exit hook.
    pub(crate) detached: bool,
    /// Neighbor in the list of unused heaps.
    pub(crate) next: *mut ThreadHeap,
}

const _: () = assert!(offset_of!(ThreadHeap, current) == 0);
const _: () = assert!(FIRST_MEDIUM_CLASS <= 64 && SLOTS <= 256);

impl ThreadHeap {
    const EMPTY: ThreadHeap = ThreadHeap {
        current: [sentinel(); SLOTS],
        #[cfg(not(feature = "hardened"))]
        recent: sentinel(),
        #[cfg(not(feature = "hardened"))]
        reuse: 0,
        #[cfg(not(feature = "hardened"))]
        previous_large: 0,
        #[cfg(not(feature = "hardened"))]
        repeated_large: 0,
        #[cfg(not(feature = "hardened"))]
        missed_large: 0,
        #[cfg(not(feature = "hardened"))]
        defer_refill: false,
        #[cfg(not(feature = "hardened"))]
        turnover: 0,
        #[cfg(not(feature = "hardened"))]
        large_sizes: 0,
        #[cfg(not(feature = "hardened"))]
        cache: usize::MAX,
        leaf: crate::radix::Leaf::EMPTY,
        active: [0; MAX_ACTIVE + 1],
        positions: [0; SLOTS],
        seen: [0; MAX_ACTIVE + 1],
        active_len: 0,
        active_medium: 0,
        hand: 0,
        ticks: 0,
        idle_since: 0,
        shard: 0,
        credit: 0,
        detached: false,
        next: null_mut(),
    };

    /// The heap of threads without state. Requests through it use no page across two calls.
    #[inline(always)]
    pub fn detached() -> *mut ThreadHeap {
        (&raw const DETACHED).cast_mut().cast()
    }

    /// # Safety
    ///
    /// `heap` must point to unused memory for a `ThreadHeap`.
    pub(crate) unsafe fn init(heap: *mut ThreadHeap, shard: u32) {
        unsafe {
            heap.write(ThreadHeap {
                shard,
                ..Self::EMPTY
            })
        }
    }

    /// Current page of `class`, or the sentinel.
    ///
    /// # Safety
    ///
    /// The caller owns `heap` or it is the detached one, and `class` indexes a valid heap slot.
    #[inline(always)]
    pub unsafe fn current(heap: *mut ThreadHeap, class: usize) -> *mut PageDesc {
        debug_assert!(class < SLOTS);
        unsafe {
            (&raw const (*heap).current)
                .cast::<*mut PageDesc>()
                .add(class)
                .read()
        }
    }

    unsafe fn set_current(heap: *mut ThreadHeap, class: usize, page: *mut PageDesc) {
        debug_assert!(class < SLOTS);
        unsafe {
            (&raw mut (*heap).current)
                .cast::<*mut PageDesc>()
                .add(class)
                .write(page);
        }
    }

    unsafe fn active_class(heap: *mut ThreadHeap, slot: u32) -> usize {
        debug_assert!(slot as usize <= MAX_ACTIVE);
        unsafe {
            (&raw const (*heap).active)
                .cast::<u8>()
                .add(slot as usize)
                .read() as usize
        }
    }

    /// Whether `class` has a page here.
    pub(crate) unsafe fn has_page(heap: *mut ThreadHeap, class: usize) -> bool {
        unsafe { Self::current(heap, class) != sentinel() }
    }

    /// Makes `page` the current page of its class, which has none.
    ///
    /// Other pages must leave then until [`victim`](Self::victim) finds none.
    pub(crate) unsafe fn attach(heap: *mut ThreadHeap, class: usize, page: *mut PageDesc) {
        unsafe {
            let slot = (*heap).active_len;
            debug_assert!(slot as usize <= MAX_ACTIVE && !Self::has_page(heap, class));
            (&raw mut (*heap).active)
                .cast::<u8>()
                .add(slot as usize)
                .write(class as u8);
            (&raw mut (*heap).seen)
                .cast::<usize>()
                .add(slot as usize)
                .write(0);
            (&raw mut (*heap).positions)
                .cast::<u8>()
                .add(class)
                .write(slot as u8);
            (*heap).active_len = slot + 1;
            (*heap).active_medium += is_medium(class) as u32;
            Self::set_current(heap, class, page);
            #[cfg(not(feature = "hardened"))]
            {
                (*heap).recent = page;
            }
        }
    }

    #[cfg(not(feature = "hardened"))]
    #[inline]
    pub(crate) fn extras(class: usize) -> core::ops::Range<usize> {
        if (FIRST_SHORT..FIRST_MEDIUM_CLASS).contains(&class) {
            let start = CLASS_COUNT + 2 * (class - FIRST_SHORT);
            start..start + 2
        } else {
            0..0
        }
    }

    #[cfg(not(feature = "hardened"))]
    pub(crate) unsafe fn keep_full(heap: *mut ThreadHeap, class: usize) -> bool {
        unsafe { (*heap).active_len < MAX_ACTIVE as u32 && (*heap).reuse & (1u64 << class) != 0 }
    }

    #[cfg(not(feature = "hardened"))]
    pub(crate) unsafe fn rotate(heap: *mut ThreadHeap, class: usize, other: usize) {
        unsafe {
            let now = Self::current(heap, class);
            let spare = Self::current(heap, other);
            Self::set_current(heap, class, spare);
            Self::set_current(heap, other, now);
            (*heap).recent = spare;
        }
    }

    /// Takes the page of `class` out.
    pub(crate) unsafe fn detach(heap: *mut ThreadHeap, class: usize) -> *mut PageDesc {
        unsafe {
            let page = Self::current(heap, class);
            let last = (*heap).active_len - 1;
            let positions = (&raw mut (*heap).positions).cast::<u8>();
            let slot = positions.add(class).read() as u32;
            positions
                .add(Self::active_class(heap, last))
                .write(slot as u8);
            let active = (&raw mut (*heap).active).cast::<u8>();
            let seen = (&raw mut (*heap).seen).cast::<usize>();
            active
                .add(slot as usize)
                .write(active.add(last as usize).read());
            seen.add(slot as usize)
                .write(seen.add(last as usize).read());
            (*heap).active_len = last;
            (*heap).active_medium -= is_medium(class) as u32;
            #[cfg(not(feature = "hardened"))]
            if (*heap).recent == page {
                (*heap).recent = sentinel();
            }
            Self::set_current(heap, class, sentinel());
            page
        }
    }

    /// Any class with a page.
    pub(crate) unsafe fn any_class(heap: *mut ThreadHeap) -> Option<usize> {
        unsafe {
            match (*heap).active_len {
                0 => None,
                len => Some(Self::active_class(heap, len - 1)),
            }
        }
    }

    /// Sample one class per 8 ms at most. A state match is only a hint.
    /// The caller checks that the page really is empty before detaching.
    pub(crate) unsafe fn idle(heap: *mut ThreadHeap, now: u32) -> Option<usize> {
        unsafe {
            if (*heap).active_len == 0 || now.wrapping_sub((*heap).idle_since) < 8 {
                return None;
            }
            (*heap).idle_since = now;
            let slot = Self::advance(heap);
            let class = Self::active_class(heap, slot);
            Self::unchanged(heap, slot, class).then_some(class)
        }
    }

    unsafe fn advance(heap: *mut ThreadHeap) -> u32 {
        unsafe {
            let slot = if (*heap).hand < (*heap).active_len {
                (*heap).hand
            } else {
                0
            };
            (*heap).hand = slot + 1;
            slot
        }
    }

    unsafe fn unchanged(heap: *mut ThreadHeap, slot: u32, class: usize) -> bool {
        unsafe {
            let page = Self::current(heap, class);
            let state =
                (*page).hot.head.addr() ^ (*page).hot.cur.addr().rotate_left(20) ^ (*page).hot.out;
            let seen = (&raw mut (*heap).seen).cast::<usize>().add(slot as usize);
            seen.replace(state) == state
        }
    }

    // Remember alternating sizes as well as consecutive ones. A collision
    // only admits an extra block under the existing spare budget.
    #[cfg(not(feature = "hardened"))]
    pub(crate) unsafe fn seen_large(heap: *mut ThreadHeap, pages: usize) -> bool {
        unsafe {
            let bit = 1u64 << (pages % 64);
            let seen = (*heap).large_sizes & bit != 0;
            (*heap).large_sizes |= bit;
            seen
        }
    }

    // A worker cycling through many classes should not keep bouncing
    // pages through the depots. Once sustained misses justify a full
    // cache, keep that budget until the heap is recycled.
    #[cfg(not(feature = "hardened"))]
    pub(crate) unsafe fn compact_on_miss(heap: *mut ThreadHeap) -> bool {
        unsafe {
            if (*heap).turnover == SUSTAINED_MISSES {
                return false;
            }
            (*heap).turnover += 1;
            true
        }
    }

    // One sample per 64 frees. Discount one attachment per two frees
    // so occasional class changes do not gradually grow the cache.
    #[cfg(not(feature = "hardened"))]
    pub(crate) unsafe fn sample_turnover(heap: *mut ThreadHeap) {
        unsafe {
            // Forget isolated direct sizes when the free counter wraps.
            if (*heap).ticks == 0 {
                (*heap).large_sizes = 0;
            }
            if (*heap).turnover < SUSTAINED_MISSES {
                (*heap).turnover = (*heap).turnover.saturating_sub(32);
            }
        }
    }

    /// The class that must give its page up before the heap is inside its limits again.
    ///
    /// `keep` never gives its page up.
    pub(crate) unsafe fn victim(
        heap: *mut ThreadHeap,
        keep: usize,
        compact: bool,
    ) -> Option<usize> {
        unsafe {
            let len = (*heap).active_len;
            let medium = (*heap).active_medium as usize;
            let (limit, medium_limit) = if compact {
                (COMPACT_ACTIVE, COMPACT_MEDIUM)
            } else {
                (MAX_ACTIVE, MAX_ACTIVE_MEDIUM)
            };
            let medium_only = medium > medium_limit;
            // The two count limits imply MAX_ACTIVE_BYTES even when every
            // page is full. Refilling an attached page cannot exceed it.
            if !medium_only && len as usize <= limit {
                return None;
            }
            // Second chance: a page whose state changed since the last visit stays. Two rounds
            // without a candidate are enough to find one.
            let mut visits = 0;
            while visits < 2 * len {
                let slot = Self::advance(heap);
                visits += 1;
                let class = Self::active_class(heap, slot);
                if class == keep || (medium_only && !is_medium(class)) {
                    continue;
                }
                if visits > len || Self::unchanged(heap, slot, class) {
                    return Some(class);
                }
            }
            None
        }
    }
}
