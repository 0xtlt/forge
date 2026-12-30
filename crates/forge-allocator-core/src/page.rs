//! Pages: blocks of one class, one owner, and any number of threads that free.
//!
//! # Accounting
//!
//! The owner keeps this equation true, where `N` is the number of blocks:
//!
//! ```text
//! N = never reserved + locally free + out
//! out = live + reserved and not served yet + remote frees not taken back yet
//! ```
//!
//! # Remote frees
//!
//! In the standard profile each slot has a return bit in an off-page
//! bitmap allocated alongside the descriptor. A release OR publishes
//! the slot, an acquire exchange takes a word of slots back. No pointer to
//! user storage is read or written by either operation. A bit cannot be
//! published again until the previous return has been acquired and reissued.
//!
//! In hardened mode a non-owner links its scrubbed block into a stack. The head is
//! the number of the block (from 1) in [`Shared::remote`], and the link is inside
//! the block. The owner takes the whole stack with one swap. That makes the
//! compare-and-swap of [`PageDesc::publish`] free of the ABA problem: it never
//! reads the block behind the head, and a head that comes back is linked as it is.
//!
//! `out` still counts a block until the owner has taken it back. So a page with a
//! suspended `publish` can not become empty, and its descriptor stays valid.

use crate::segment::{Segment, Span};
use core::mem::offset_of;
use core::ptr::null_mut;
use core::sync::atomic::AtomicU64;
use core::sync::atomic::{AtomicU8, AtomicU32, Ordering};

/// Limit a batch to one commit step on systems with explicit commit.
/// Reserving a batch only moves counters and never touches payload.
const BATCH_BYTES: usize = if cfg!(feature = "hardened") {
    4096
} else {
    64 << 10
};
const BATCH_BLOCKS: usize = if cfg!(feature = "hardened") { 32 } else { 256 };
/// Failed attempts of `publish` before it pauses between attempts.
#[cfg(feature = "hardened")]
const EAGER_ATTEMPTS: u32 = 4;

/// Fields that only the owner uses. Generated code relies on the offsets.
#[repr(C, align(128))]
pub struct Hot {
    /// Next block of the reserved batch.
    pub cur: *mut u8,
    /// End of the reserved batch.
    pub end: *mut u8,
    /// First block of the page.
    pub lo: *mut u8,
    /// Size of all blocks. Zero in the sentinel.
    pub bytes: usize,
    /// First free block, or null. The link in a block is `next ^ key ^ (slot_addr >> 3)`.
    pub head: *mut u8,
    /// Blocks that are live, reserved or on their way back.
    pub out: usize,
    /// Secret of the links.
    pub key: usize,
    /// First block that was never reserved.
    pub next_batch: *mut u8,
}

const _: () = {
    assert!(size_of::<usize>() == 8, "the engine needs 64-bit addresses");
    assert!(offset_of!(Hot, cur) == 0);
    assert!(offset_of!(Hot, end) == 8);
    assert!(offset_of!(Hot, lo) == 16);
    assert!(offset_of!(Hot, bytes) == 24);
    assert!(offset_of!(Hot, head) == 32);
    assert!(offset_of!(Hot, out) == 40);
    assert!(offset_of!(Hot, key) == 48);
    assert!(offset_of!(Hot, next_batch) == 56);
    assert!(offset_of!(PageDesc, hot) == 0);
    assert!(offset_of!(PageDesc, shared) == 128);
    assert!(offset_of!(PageDesc, owned) == 256);
    assert!(align_of::<PageDesc>() == 128);
    assert!(size_of::<PageDesc>() <= crate::segment::DESC_STRIDE);
};

/// Fields that every thread with a live block can use.
///
/// Only `remote` and `shard` change while a block is live.
#[repr(C, align(128))]
pub struct Shared {
    /// Last block that another thread gave back, from 1, or zero.
    pub remote: AtomicU32,
    /// Size of one block.
    pub stride: u32,
    /// Secret of the links of remote frees.
    pub key_remote: u32,
    /// `ceil(2^32 / stride)`, for an exact division of an offset.
    inverse: u32,
    /// First block. Pointers to blocks derive from it.
    pub base: *mut u8,
    /// Size class.
    pub class: u8,
    /// Depot that had the page last. A hint for the threads that free.
    pub shard: AtomicU8,
    /// Off-page bitmap. Set bits mean returned slots in standard mode
    /// and live slots in hardened mode.
    pub bitmap: *mut AtomicU64,
    /// Per-page 128-bit secret used to derive slot tail canaries via one-way PRF.
    #[cfg(feature = "hardened")]
    pub canary_key: [u64; 2],
    /// Total number of slots in this page.
    #[cfg(feature = "hardened")]
    pub slot_count: u32,
}

/// Where a page is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum State {
    /// Not in use. Its grains belong to the segment.
    Free,
    /// Owned by one thread.
    Active,
    /// In a depot, for the next thread that needs its class.
    Depot,
    /// Empty, with its memory still in the process.
    Cold,
}

/// Fields for the slow paths. They belong to the owner, or to the lock of the list with the page.
#[repr(C, align(128))]
pub struct Owned {
    /// Remote frees that were taken and not linked yet, as a block number or zero.
    pub pending: u32,
    /// Bytes of one batch.
    batch_bytes: u32,
    /// Bytes from `base` that are committed.
    pub committed: u32,
    /// Size of the page.
    pub span_bytes: u32,
    /// Number of uses, part of the keys.
    generation: u32,
    /// Time of the move to the cold list, in milliseconds.
    pub cold_since: u32,
    /// Where the page is.
    pub state: State,
    /// Blocks that were never reserved read as zero.
    pub zeroed: bool,
    /// Position in the segment.
    pub first_grain: u8,
    /// Size in grains.
    pub grains: u8,
    /// Arena bucket of `shared.bitmap` (`0..BITMAP_BUCKETS`), valid while `shared.bitmap` is non-null.
    pub bitmap_bucket: u8,
    /// Owner of the grains.
    pub(crate) segment: *mut Segment,
    /// Neighbors in a list.
    pub next: *mut PageDesc,
    /// See `next`.
    pub prev: *mut PageDesc,
}

/// Descriptor of one page. It is never inside the page.
#[repr(C)]
pub struct PageDesc {
    /// The owner's line.
    pub hot: Hot,
    /// The line of the threads that free.
    pub shared: Shared,
    /// The rest.
    pub owned: Owned,
}

/// Result of [`PageDesc::reserve_batch`].
pub enum Batch {
    /// `cur..end` has at least one block.
    Ready,
    /// Every block was reserved before.
    Exhausted,
    /// More bytes must be committed first.
    NeedsCommit {
        /// Bytes from the start of the page that must be accessible.
        upto: usize,
    },
}

/// Encodes or decodes a local free-list link coupled to its storage slot address.
///
/// The representation is `next ^ key ^ (slot_addr >> 3)`, which is its own inverse.
#[inline(always)]
pub(crate) const fn mask_local_link(link: usize, key: usize, slot_addr: usize) -> usize {
    // Parenthesize `key ^ (slot_addr >> 3)` so the address-coupled mask can be computed in
    // parallel with loading `link` from the block on `pop_local`.
    link ^ (key ^ (slot_addr >> 3))
}

/// Spreads the bits of `value` (the finalizer of SplitMix64).
#[cfg(not(feature = "hardened"))]
pub(crate) const fn mix(value: u64) -> u64 {
    let value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(feature = "hardened")]
#[inline(always)]
const fn sipround(mut v0: u64, mut v1: u64, mut v2: u64, mut v3: u64) -> (u64, u64, u64, u64) {
    v0 = v0.wrapping_add(v1);
    v1 = v1.rotate_left(13);
    v1 ^= v0;
    v0 = v0.rotate_left(32);
    v2 = v2.wrapping_add(v3);
    v3 = v3.rotate_left(16);
    v3 ^= v2;
    v0 = v0.wrapping_add(v3);
    v3 = v3.rotate_left(21);
    v3 ^= v0;
    v2 = v2.wrapping_add(v1);
    v1 = v1.rotate_left(17);
    v1 ^= v2;
    v2 = v2.rotate_left(32);
    (v0, v1, v2, v3)
}

/// Non-invertible one-way SipHash-2-4 PRF over a single 64-bit message word.
#[cfg(feature = "hardened")]
#[inline(always)]
pub(crate) const fn prf1(k0: u64, k1: u64, m: u64) -> u64 {
    let mut v0 = k0 ^ 0x736f_6d65_7073_6575;
    let mut v1 = k1 ^ 0x646f_7261_6e64_6f6d;
    let mut v2 = k0 ^ 0x6c79_6765_6e65_7261;
    let mut v3 = k1 ^ 0x7465_6462_7974_6573;

    v3 ^= m;
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    v0 ^= m;

    let b = 8u64 << 56;
    v3 ^= b;
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    v0 ^= b;

    v2 ^= 0xff;
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    v0 ^ v1 ^ v2 ^ v3
}

/// Non-invertible one-way SipHash-2-4 PRF over two 64-bit message words.
#[cfg(feature = "hardened")]
#[inline]
pub(crate) const fn prf2(k0: u64, k1: u64, m0: u64, m1: u64) -> u64 {
    let mut v0 = k0 ^ 0x736f_6d65_7073_6575;
    let mut v1 = k1 ^ 0x646f_7261_6e64_6f6d;
    let mut v2 = k0 ^ 0x6c79_6765_6e65_7261;
    let mut v3 = k1 ^ 0x7465_6462_7974_6573;

    v3 ^= m0;
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    v0 ^= m0;

    v3 ^= m1;
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    v0 ^= m1;

    let b = 16u64 << 56;
    v3 ^= b;
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    v0 ^= b;

    v2 ^= 0xff;
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    (v0, v1, v2, v3) = sipround(v0, v1, v2, v3);
    v0 ^ v1 ^ v2 ^ v3
}

/// Scrubs `[ptr, ptr + len)` with zero bytes without dead-store elimination.
#[cfg(feature = "hardened")]
#[inline]
pub(crate) unsafe fn scrub(ptr: *mut u8, len: usize) {
    if len == 0 {
        return;
    }
    unsafe {
        ptr.write_bytes(0, len);
    }
    core::hint::black_box(ptr);
    core::sync::atomic::compiler_fence(Ordering::SeqCst);
}

impl PageDesc {
    /// A page without blocks. Every check on it fails, so the fast paths need no null test.
    pub(crate) const fn sentinel() -> PageDesc {
        PageDesc {
            hot: Hot {
                cur: null_mut(),
                end: null_mut(),
                lo: null_mut(),
                bytes: 0,
                head: null_mut(),
                out: 0,
                key: 0,
                next_batch: null_mut(),
            },
            shared: Shared {
                remote: AtomicU32::new(0),
                stride: 0,
                key_remote: 0,
                inverse: 0,
                base: null_mut(),
                class: 0,
                shard: AtomicU8::new(0),
                bitmap: null_mut(),
                #[cfg(feature = "hardened")]
                canary_key: [0, 0],
                #[cfg(feature = "hardened")]
                slot_count: 0,
            },
            owned: Owned {
                pending: 0,
                batch_bytes: 0,
                committed: 0,
                span_bytes: 0,
                generation: 0,
                cold_since: 0,
                state: State::Free,
                zeroed: false,
                first_grain: 0,
                grains: 0,
                bitmap_bucket: 0,
                segment: null_mut(),
                next: null_mut(),
                prev: null_mut(),
            },
        }
    }

    /// Describes new grains. [`assign`](Self::assign) must follow.
    ///
    /// # Safety
    ///
    /// The caller owns the grains. The descriptor is zeroed or was in use before.
    pub(crate) unsafe fn place(
        page: *mut PageDesc,
        span: &Span,
        base: *mut u8,
        bytes: usize,
        committed: usize,
    ) {
        unsafe {
            (*page).shared.base = base;
            let generation = (*page).owned.generation;
            (&raw mut (*page).owned).write(Owned {
                committed: committed as u32,
                span_bytes: bytes as u32,
                generation,
                zeroed: span.zeroed,
                first_grain: span.first as u8,
                grains: span.grains as u8,
                segment: span.segment,
                ..Self::sentinel().owned
            });
        }
    }

    /// Starts a use of an empty page for `class`.
    ///
    /// # Safety
    ///
    /// The caller owns the page, and no block of it is live. `shared.base` and the span fields of
    /// `owned` are set.
    pub unsafe fn assign(
        page: *mut PageDesc,
        class: usize,
        secret: u64,
        #[cfg(feature = "hardened")] canary_secret: u64,
    ) {
        unsafe {
            let stride = crate::classes::class_stride(class);
            let base = (*page).shared.base;
            let blocks = (*page).owned.span_bytes as usize / stride;
            let generation = (*page).owned.generation.wrapping_add(1);
            #[cfg(not(feature = "hardened"))]
            let key = mix(secret ^ page.addr() as u64 ^ ((generation as u64) << 48));
            #[cfg(feature = "hardened")]
            let (key, key_remote, canary_key) = {
                let page_addr = page.addr() as u64;
                let gen_u64 = generation as u64;
                let local = prf2(secret, secret ^ 0x9e37_79b9_7f4a_7c15, page_addr, gen_u64);
                let remote =
                    prf2(secret, secret ^ 0x517c_c1b7_2722_0a95, page_addr, gen_u64) as u32;
                let ck0 = prf2(
                    canary_secret,
                    canary_secret ^ 0xa5a5_5a5a_f0f0_0f0f,
                    page_addr,
                    gen_u64,
                );
                let ck1 = prf2(
                    canary_secret,
                    canary_secret ^ 0x3c6e_f372_fe94_f82b,
                    page_addr,
                    gen_u64,
                );
                (local, remote, [ck0, ck1])
            };

            (&raw mut (*page).hot).write(Hot {
                cur: base,
                end: base,
                lo: base,
                bytes: blocks * stride,
                head: null_mut(),
                out: 0,
                key: key as usize,
                next_batch: base,
            });
            (*page).shared.remote.store(0, Ordering::Relaxed);
            (*page).shared.stride = stride as u32;
            #[cfg(feature = "hardened")]
            {
                (*page).shared.key_remote = key_remote;
            }
            (*page).shared.inverse = (1u64 << 32).div_ceil(stride as u64) as u32;
            (*page).shared.class = class as u8;
            #[cfg(feature = "hardened")]
            {
                (*page).shared.canary_key = canary_key;
                (*page).shared.slot_count = blocks as u32;
            }
            (*page).owned.pending = 0;
            (*page).owned.batch_bytes =
                ((BATCH_BYTES / stride).clamp(1, BATCH_BLOCKS) * stride) as u32;
            (*page).owned.generation = generation;
            (*page).owned.state = State::Active;
        }
    }

    /// Links a block into the local list.
    ///
    /// Returns `false` if `block` is already at the head of the local free list (immediate
    /// double-free).
    ///
    /// # Safety
    ///
    /// The caller owns the page and gives up `block`, a live block of it.
    #[inline(always)]
    pub unsafe fn push_local(page: *mut PageDesc, block: *mut u8) -> bool {
        unsafe {
            let hot = &raw mut (*page).hot;
            let head = (*hot).head;
            if head.addr() == block.addr() {
                return false;
            }
            // The caller's pointer can be limited to its object. The link needs the page's own.
            let block = (*hot).lo.with_addr(block.addr());
            block
                .cast::<usize>()
                .write(mask_local_link(head.addr(), (*hot).key, block.addr()));
            (*hot).head = block;
            (*hot).out -= 1;
            true
        }
    }

    /// Takes the first block of the local list.
    ///
    /// # Safety
    ///
    /// The caller owns the page, and `head` is its list head and not null.
    #[cfg(not(feature = "hardened"))]
    #[inline(always)]
    pub unsafe fn pop_local(page: *mut PageDesc, head: *mut u8) {
        unsafe {
            let hot = &raw mut (*page).hot;
            let next = mask_local_link(head.cast::<usize>().read(), (*hot).key, head.addr());
            (*hot).head = head.with_addr(next);
            (*hot).out += 1;
        }
    }

    /// Takes the first block of the local list, validating that both `head` and any non-null
    /// decoded `next` link lie within `[lo, lo + bytes)` and are aligned to `stride`.
    ///
    /// Returns `false` if free-list link corruption is detected.
    ///
    /// # Safety
    ///
    /// The caller owns the page, and `head` is its list head and not null.
    #[cfg(feature = "hardened")]
    #[inline(always)]
    pub unsafe fn pop_local(page: *mut PageDesc, head: *mut u8) -> bool {
        unsafe {
            if Self::slot_index(page, head.addr()).is_none() {
                return false;
            }
            let hot = &raw mut (*page).hot;
            let next = mask_local_link(head.cast::<usize>().read(), (*hot).key, head.addr());
            if next != 0 && (next == head.addr() || Self::slot_index(page, next).is_none()) {
                return false;
            }
            head.cast::<usize>().write(0);
            (*hot).head = head.with_addr(next);
            (*hot).out += 1;
            true
        }
    }

    /// Derives the per-page, per-slot 64-bit tail canary via a one-way SipHash-2-4 PRF.
    #[cfg(feature = "hardened")]
    #[inline(always)]
    pub(crate) unsafe fn slot_canary(page: *const PageDesc, slot: usize) -> u64 {
        unsafe {
            let [k0, k1] = (*page).shared.canary_key;
            prf1(k0, k1, slot as u64)
        }
    }

    /// Validates that `address` is an exact, in-bounds slot start of `page` and returns its slot index.
    #[cfg(feature = "hardened")]
    #[inline(always)]
    pub(crate) unsafe fn slot_index(page: *const PageDesc, address: usize) -> Option<usize> {
        unsafe {
            let base = (*page).shared.base.addr();
            let stride = (*page).shared.stride as usize;
            let count = (*page).shared.slot_count as usize;
            let offset = address.wrapping_sub(base);
            if offset >= count * stride {
                return None;
            }
            let slot = Self::blocks(page, offset);
            (slot * stride == offset).then_some(slot)
        }
    }

    /// Atomically transitions a slot's occupation bit `0 -> 1` and writes its tail canary.
    ///
    /// Returns `false` if the slot index is out of bounds, misaligned, or already marked occupied.
    #[cfg(feature = "hardened")]
    #[inline]
    pub(crate) unsafe fn mark_allocated(page: *const PageDesc, block: *mut u8) -> bool {
        unsafe {
            let Some(slot) = Self::slot_index(page, block.addr()) else {
                return false;
            };
            let bitmap = (*page).shared.bitmap;
            if bitmap.is_null() {
                return false;
            }
            let word = &*bitmap.add(slot >> 6);
            let bit = 1u64 << (slot & 63);
            if word.fetch_or(bit, Ordering::AcqRel) & bit != 0 {
                return false;
            }
            let stride = (*page).shared.stride as usize;
            let canary_ptr = (*page)
                .shared
                .base
                .with_addr(block.addr())
                .add(stride - crate::classes::HARDENED_CANARY_BYTES)
                .cast::<u64>();
            canary_ptr.write(Self::slot_canary(page, slot));
            true
        }
    }

    /// Verifies that `block` is an exact, currently occupied slot whose tail canary is intact.
    #[cfg(feature = "hardened")]
    #[inline]
    pub(crate) unsafe fn verify_live(page: *const PageDesc, block: *mut u8) -> bool {
        unsafe {
            let Some(slot) = Self::slot_index(page, block.addr()) else {
                return false;
            };
            let bitmap = (*page).shared.bitmap;
            if bitmap.is_null() {
                return false;
            }
            let word = &*bitmap.add(slot >> 6);
            let bit = 1u64 << (slot & 63);
            if word.load(Ordering::Acquire) & bit == 0 {
                return false;
            }
            let stride = (*page).shared.stride as usize;
            let canary_ptr = (*page)
                .shared
                .base
                .with_addr(block.addr())
                .add(stride - crate::classes::HARDENED_CANARY_BYTES)
                .cast::<u64>();
            canary_ptr.read() == Self::slot_canary(page, slot)
        }
    }

    /// Validates exact slot alignment, atomically transitions the occupation bit `1 -> 0`,
    /// verifies the tail canary, and scrubs the entire slot to zero bytes.
    ///
    /// Returns `false` on interior pointer, double-free, or corrupted tail canary.
    #[cfg(feature = "hardened")]
    #[inline]
    pub(crate) unsafe fn mark_freed_and_scrub(page: *const PageDesc, block: *mut u8) -> bool {
        unsafe {
            let Some(slot) = Self::slot_index(page, block.addr()) else {
                return false;
            };
            let bitmap = (*page).shared.bitmap;
            if bitmap.is_null() {
                return false;
            }
            let word = &*bitmap.add(slot >> 6);
            let bit = 1u64 << (slot & 63);
            if word.fetch_and(!bit, Ordering::AcqRel) & bit == 0 {
                return false;
            }
            let stride = (*page).shared.stride as usize;
            let slot_ptr = (*page).shared.base.with_addr(block.addr());
            let canary_ptr = slot_ptr
                .add(stride - crate::classes::HARDENED_CANARY_BYTES)
                .cast::<u64>();
            if canary_ptr.read() != Self::slot_canary(page, slot) {
                return false;
            }
            scrub(slot_ptr, stride);
            true
        }
    }

    /// Whether `address` is inside the blocks of the page. False for the sentinel.
    ///
    /// # Safety
    ///
    /// The caller owns the page, or it is the sentinel.
    #[inline(always)]
    pub unsafe fn contains(page: *mut PageDesc, address: usize) -> bool {
        unsafe { address.wrapping_sub((*page).hot.lo.addr()) < (*page).hot.bytes }
    }

    /// Number of blocks in `bytes`, a multiple of the stride.
    ///
    /// The product is above the exact result by less than `bytes / 2^32`.
    ///
    /// # Safety
    ///
    /// `page` is in use.
    #[inline(always)]
    pub(crate) unsafe fn blocks(page: *const PageDesc, bytes: usize) -> usize {
        unsafe { ((bytes as u64 * (*page).shared.inverse as u64) >> 32) as usize }
    }

    /// Gives a block back from a thread that does not own the page.
    ///
    /// The page can disappear as soon as the block is visible to the owner. Nothing here uses the
    /// descriptor after the successful exchange, and callers must not either.
    ///
    /// # Safety
    ///
    /// The caller gives up `block`, a live block of `page`.
    #[inline]
    #[cfg(not(feature = "hardened"))]
    pub unsafe fn publish(page: *mut PageDesc, block: *mut u8) {
        unsafe {
            let slot = Self::blocks(page, block.addr() - (*page).shared.base.addr());
            let word = &*(*page).shared.bitmap.add(slot >> 6);
            word.fetch_or(1 << (slot & 63), Ordering::Release);
        }
    }

    /// Publishes a scrubbed block to the remote stack.
    ///
    /// # Safety
    ///
    /// The caller gives up this block and must not access the page afterwards.
    #[inline]
    #[cfg(feature = "hardened")]
    pub unsafe fn publish(page: *mut PageDesc, block: *mut u8) {
        unsafe {
            let shared = &raw const (*page).shared;
            let base = (*shared).base;
            let key = (*shared).key_remote;
            let offset = block.addr() - base.addr();
            let slot = Self::blocks(page, offset);
            let id = slot as u32 + 1;
            let link = base.with_addr(block.addr()).cast::<u32>();
            let remote = &(*shared).remote;

            let mut attempts = 0;
            let mut old = remote.load(Ordering::Acquire);
            loop {
                link.write(old ^ key);
                match remote.compare_exchange_weak(old, id, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => return,
                    Err(seen) => old = seen,
                }
                attempts += 1;
                if attempts > EAGER_ATTEMPTS {
                    core::hint::spin_loop();
                }
            }
        }
    }

    /// Whether a non-owner has published any slots. Only a hint until
    /// the owner takes the returns with an acquire operation.
    pub(crate) unsafe fn has_returns(page: *mut PageDesc) -> bool {
        unsafe {
            #[cfg(not(feature = "hardened"))]
            {
                Self::return_words(page)
                    .iter()
                    .any(|w| w.load(Ordering::Relaxed) != 0)
            }
            #[cfg(feature = "hardened")]
            {
                (*page).owned.pending != 0 || (*page).shared.remote.load(Ordering::Relaxed) != 0
            }
        }
    }

    /// # Safety
    ///
    /// The caller holds the page, including its bitmap, for the entire borrow.
    #[cfg(not(feature = "hardened"))]
    pub(crate) unsafe fn return_words<'a>(page: *mut PageDesc) -> &'a [AtomicU64] {
        unsafe {
            let count = Self::blocks(page, (*page).hot.bytes);
            core::slice::from_raw_parts((*page).shared.bitmap, count.div_ceil(64))
        }
    }

    /// A page in the depot has no open batch. While we hold the lock
    /// return bits can only accumulate, so a sum equal to out means no
    /// publisher or live slot remains. Acquire every contributing word.
    #[cfg(not(feature = "hardened"))]
    pub(crate) unsafe fn all_returned(page: *mut PageDesc) -> bool {
        unsafe {
            let count: u32 = Self::return_words(page)
                .iter()
                .map(|w| w.load(Ordering::Acquire).count_ones())
                .sum();
            count as usize == (*page).hot.out
        }
    }

    /// The caller has removed this fully returned page from its depot.
    #[cfg(not(feature = "hardened"))]
    pub(crate) unsafe fn clear_returns(page: *mut PageDesc) {
        unsafe {
            for word in Self::return_words(page) {
                word.store(0, Ordering::Relaxed);
            }
            (*page).hot.out = 0;
        }
    }

    /// Take at most one word at a time during refill. A consecutive run
    /// can go straight through the bump cursor without touching the blocks.
    /// `out` already includes the slots now reserved for the next callers.
    #[cfg(not(feature = "hardened"))]
    pub(crate) unsafe fn take_returns(page: *mut PageDesc, budget: u32, refill: bool) -> u32 {
        unsafe {
            let base = (*page).shared.base;
            let stride = (*page).shared.stride as usize;
            let mut taken = 0;
            for (i, word) in Self::return_words(page).iter().enumerate() {
                if taken >= budget {
                    break;
                }
                let mut mask = word.load(Ordering::Relaxed);
                if mask == 0 {
                    continue;
                }
                let left = budget - taken;
                let mut bits = if left >= 64 {
                    word.swap(0, Ordering::Acquire)
                } else {
                    while mask.count_ones() > left {
                        mask &= mask - 1;
                    }
                    word.fetch_and(!mask, Ordering::Acquire) & mask
                };
                let count = bits.count_ones();
                if count == 0 {
                    continue;
                }
                let hot = &raw mut (*page).hot;
                if refill {
                    let first = bits.trailing_zeros() as usize;
                    if (bits >> first).trailing_ones() == count {
                        let cur = base.add((i * 64 + first) * stride);
                        (*hot).cur = cur;
                        (*hot).end = cur.add(count as usize * stride);
                        (*page).owned.zeroed = false;
                        return count;
                    }
                }
                taken += count;
                if count as usize == (*hot).out {
                    // Nothing else is live, unserved or in flight.
                    (*hot).head = null_mut();
                    (*hot).out = 0;
                    (*hot).cur = base;
                    (*hot).end = base;
                    (*hot).next_batch = base;
                    (*page).owned.zeroed = false;
                    break;
                }
                while bits != 0 {
                    let slot = i * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    Self::push_local(page, base.add(slot * stride));
                }
                if refill {
                    break;
                }
            }
            taken
        }
    }

    /// Moves up to `budget` remote frees to the local list. Returns how many.
    ///
    /// # Safety
    ///
    /// The caller owns the page.
    #[cfg(not(feature = "hardened"))]
    pub unsafe fn drain(page: *mut PageDesc, budget: u32) -> u32 {
        unsafe { Self::take_returns(page, budget, false) }
    }

    /// Moves up to `budget` remote frees to the local list, validating every remote index is in
    /// bounds (`1..=slot_count`) and does not exceed `hot.out`.
    ///
    /// Returns `None` if a corrupted remote free-list link is encountered.
    ///
    /// # Safety
    ///
    /// The caller owns the page.
    #[cfg(feature = "hardened")]
    pub unsafe fn drain(page: *mut PageDesc, budget: u32) -> Option<u32> {
        unsafe {
            let shared = &raw const (*page).shared;
            let mut pending = (*page).owned.pending;
            if pending == 0 {
                if (*shared).remote.load(Ordering::Relaxed) == 0 {
                    return Some(0);
                }
                pending = (*shared).remote.swap(0, Ordering::AcqRel);
            }
            let stride = (*shared).stride as usize;
            let slot_count = (*shared).slot_count as usize;
            let hot = &raw mut (*page).hot;
            let out = (*hot).out;
            let mut head = (*hot).head;
            let mut taken = 0u32;
            while pending != 0 && taken < budget {
                let idx = (pending - 1) as usize;
                if idx >= slot_count || taken as usize >= out {
                    return None;
                }
                let block = (*shared).base.add(idx * stride);
                pending = block.cast::<u32>().read() ^ (*shared).key_remote;
                block
                    .cast::<usize>()
                    .write(mask_local_link(head.addr(), (*hot).key, block.addr()));
                head = block;
                taken += 1;
            }
            (*hot).head = head;
            (*hot).out = out - taken as usize;
            (*page).owned.pending = pending;
            Some(taken)
        }
    }

    /// Reserves the next blocks that were never used.
    ///
    /// # Safety
    ///
    /// The caller owns the page, and its last batch is used up.
    pub unsafe fn reserve_batch(page: *mut PageDesc) -> Batch {
        unsafe {
            let hot = &raw mut (*page).hot;
            let next = (*hot).next_batch;
            let used = next.addr() - (*hot).lo.addr();
            let batch = (*page).owned.batch_bytes as usize;
            let bytes = batch.min((*hot).bytes - used);
            if bytes == 0 {
                return Batch::Exhausted;
            }
            if used + bytes > (*page).owned.committed as usize {
                return Batch::NeedsCommit { upto: used + bytes };
            }
            let end = next.add(bytes);
            (*hot).cur = next;
            (*hot).end = end;
            (*hot).next_batch = end;
            (*hot).out += Self::blocks(page, bytes);
            Batch::Ready
        }
    }

    /// Takes back the blocks that were reserved and not served.
    ///
    /// # Safety
    ///
    /// The caller owns the page.
    pub unsafe fn cancel_batch(page: *mut PageDesc) {
        unsafe {
            let hot = &raw mut (*page).hot;
            #[cfg(not(feature = "hardened"))]
            if (*hot).end != (*hot).next_batch {
                // Recycled run in the middle of the page: the unused suffix
                // is free, but rolling back next_batch would lose live slots.
                let stride = (*page).shared.stride as usize;
                while (*hot).cur != (*hot).end {
                    Self::push_local(page, (*hot).cur);
                    (*hot).cur = (*hot).cur.add(stride);
                }
                (*hot).cur = (*hot).next_batch;
                (*hot).end = (*hot).next_batch;
                return;
            }
            let left = (*hot).end.addr() - (*hot).cur.addr();
            (*hot).out -= Self::blocks(page, left);
            (*hot).next_batch = (*hot).cur;
            (*hot).end = (*hot).cur;
        }
    }

    /// Whether the page can serve a block without a remote free that comes later.
    ///
    /// # Safety
    ///
    /// The caller owns the page or holds the lock of its list.
    pub unsafe fn has_room(page: *mut PageDesc) -> bool {
        unsafe {
            let hot = &raw const (*page).hot;
            !(*hot).head.is_null()
                || (*hot).next_batch.addr() - (*hot).lo.addr() < (*hot).bytes
                || Self::has_returns(page)
        }
    }

    /// Bytes that the page has reserved so far.
    ///
    /// # Safety
    ///
    /// The caller owns the page.
    pub unsafe fn engaged(page: *mut PageDesc) -> usize {
        unsafe { (*page).hot.next_batch.addr() - (*page).hot.lo.addr() }
    }
}

#[cfg(all(test, feature = "hardened"))]
mod tests {
    use super::*;

    #[test]
    fn siphash24_matches_reference_vector() {
        // Official SipHash-2-4 test vector for key 00..0f and 8-byte message 00..07.
        let k0 = u64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7]);
        let k1 = u64::from_le_bytes([8, 9, 10, 11, 12, 13, 14, 15]);
        let msg = u64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(prf1(k0, k1, msg), 0x93f5_f579_9a93_2462);
    }

    #[test]
    fn page_keys_and_canaries_are_distinct_across_slots_generations_and_secrets() {
        let mut backing = [0u8; 4096];
        let mut desc = PageDesc::sentinel();
        desc.shared.base = backing.as_mut_ptr();
        desc.owned.span_bytes = backing.len() as u32;
        let class = crate::classes::size_class(64, 8).unwrap();

        unsafe {
            PageDesc::assign(
                &raw mut desc,
                class,
                0x1111_2222_3333_4444,
                0xaaaa_bbbb_cccc_dddd,
            );
            let key_g1 = desc.hot.key;
            let remote_g1 = desc.shared.key_remote;
            let ck_g1 = desc.shared.canary_key;
            let c0_g1 = PageDesc::slot_canary(&raw const desc, 0);
            let c1_g1 = PageDesc::slot_canary(&raw const desc, 1);
            let c2_g1 = PageDesc::slot_canary(&raw const desc, 2);

            assert_ne!(c0_g1, c1_g1);
            assert_ne!(c1_g1, c2_g1);
            assert_ne!(c0_g1, c2_g1);

            // Reassigning increments generation -> new local key, remote key, and canaries.
            PageDesc::assign(
                &raw mut desc,
                class,
                0x1111_2222_3333_4444,
                0xaaaa_bbbb_cccc_dddd,
            );
            assert_ne!(desc.hot.key, key_g1);
            assert_ne!(desc.shared.key_remote, remote_g1);
            assert_ne!(desc.shared.canary_key, ck_g1);
            assert_ne!(PageDesc::slot_canary(&raw const desc, 0), c0_g1);

            // Changing `secret` alone changes page keys without changing `canary_key` or canaries.
            desc.owned.generation = 0;
            PageDesc::assign(
                &raw mut desc,
                class,
                0x9999_8888_7777_6666,
                0xaaaa_bbbb_cccc_dddd,
            );
            assert_ne!(desc.hot.key, key_g1);
            assert_eq!(desc.shared.canary_key, ck_g1);
            assert_eq!(PageDesc::slot_canary(&raw const desc, 0), c0_g1);

            // Changing `canary_secret` alone changes canaries without changing `hot.key`.
            desc.owned.generation = 0;
            PageDesc::assign(
                &raw mut desc,
                class,
                0x1111_2222_3333_4444,
                0x5555_6666_7777_8888,
            );
            assert_eq!(desc.hot.key, key_g1);
            assert_ne!(desc.shared.canary_key, ck_g1);
            assert_ne!(PageDesc::slot_canary(&raw const desc, 0), c0_g1);
        }
    }

    #[test]
    fn pop_local_and_drain_reject_corrupted_links() {
        let mut backing = [0u8; 4096];
        let mut desc = PageDesc::sentinel();
        desc.shared.base = backing.as_mut_ptr();
        desc.owned.span_bytes = backing.len() as u32;
        let class = crate::classes::size_class(64, 8).unwrap();
        let stride = crate::classes::class_stride(class);

        unsafe {
            PageDesc::assign(
                &raw mut desc,
                class,
                0x1234_5678_9abc_def0,
                0xfedc_ba98_7654_3210,
            );
            let slot0 = desc.shared.base;
            let slot1 = desc.shared.base.add(stride);
            desc.hot.out = 2;
            assert!(PageDesc::push_local(&raw mut desc, slot1));
            assert!(PageDesc::push_local(&raw mut desc, slot0));

            // Corrupt slot0's encoded next pointer to an out-of-bounds address.
            slot0.cast::<usize>().write(mask_local_link(
                desc.shared.base.addr() + desc.hot.bytes + stride,
                desc.hot.key,
                slot0.addr(),
            ));
            assert!(!PageDesc::pop_local(&raw mut desc, slot0));

            // Corrupt slot0's encoded next pointer to a misaligned interior address.
            slot0.cast::<usize>().write(mask_local_link(
                slot1.addr() + 1,
                desc.hot.key,
                slot0.addr(),
            ));
            assert!(!PageDesc::pop_local(&raw mut desc, slot0));

            // Corrupt remote pending index out of bounds (> slot_count).
            desc.hot.out = 1;
            desc.owned.pending = desc.shared.slot_count + 1;
            assert!(PageDesc::drain(&raw mut desc, 8).is_none());

            // Corrupt remote pending index to a valid slot, but with out == 0 (cycle/overflow).
            desc.hot.out = 0;
            desc.owned.pending = 1;
            assert!(PageDesc::drain(&raw mut desc, 8).is_none());
        }
    }
}
