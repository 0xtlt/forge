//! One instance of the allocator.

use crate::arena::Arena;
use crate::classes::{
    CLASS_COUNT, FIRST_MEDIUM_CLASS, SMALL_ALIGN_MAX, class_page_bytes, class_stride, size_class,
    stride_unchecked, usable_stride,
};
use crate::cold::Cold;
use crate::depot::Depot;
use crate::heap::ThreadHeap;
use crate::large::{Large, LargeDesc, Spare};
use crate::os::{EntropyQuality, Os, Purged};
use crate::page::{Batch, PageDesc, State};
#[cfg(feature = "hardened")]
use crate::quarantine::{DRAIN_BATCH, QUARANTINE_CAP_BYTES, QuarantineEntry, QuarantineShard};
use crate::radix::{Entry, Radix};
use crate::segment::{
    DENSE_BYTES, GRAIN_BYTES, Given, GrainZeroLayout, SEGMENT_BYTES, Segment, Segments,
};
use crate::sync::Once;
use core::cell::UnsafeCell;
use core::ptr::{NonNull, copy_nonoverlapping, null_mut};
use core::sync::atomic::{AtomicU8, AtomicU32, AtomicUsize, Ordering};

/// Most groups of threads with depots of their own.
pub const MAX_SHARDS: usize = if cfg!(miri) { 2 } else { 16 };
/// Remote frees that one refill takes back.
const DRAIN_BUDGET: u32 = 64;
/// Full pages that a search for room looks at.
const SEARCH_BUDGET: u32 = 16;
/// Full pages that one step of maintenance looks at.
const STEP_BUDGET: u32 = 4;
/// Remote bytes between maintenance steps. Charge a minimum per slot to
/// ensure progress even on pages of very small blocks.
const STEP_BYTES: u32 = 64 << 10;

/// `value` at the next multiple of `step`, a power of two. The caller knows that it fits.
///
/// Unlike `next_multiple_of`, this has no check for a step of zero, and so no panic.
pub(crate) const fn round_up(value: usize, step: usize) -> usize {
    (value + (step - 1)) & !(step - 1)
}

/// Facts about the machine that the paths need.
pub(crate) struct Config {
    pub page_size: usize,
    pub page_shift: u32,
    pub commit_step: usize,
    /// Pages of 64 KiB work with this page size.
    small_pages: bool,
    shard_mask: u32,
    secret: u64,
    #[cfg(feature = "hardened")]
    canary_secret: u64,
}

/// A block, or null.
#[derive(Clone, Copy)]
struct Block {
    start: *mut u8,
    /// The block reads as zero.
    zeroed: bool,
}

impl Block {
    const NONE: Block = Block {
        start: null_mut(),
        zeroed: false,
    };
}

/// Amounts of memory, for tests and diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Segments, including those reserved for dense runs.
    pub segments: usize,
    /// Segments without a page.
    pub unused_segments: usize,
    /// Bytes of the pages with blocks and of live large blocks.
    pub used_bytes: usize,
    /// Bytes of empty pages and freed large blocks that still have their memory.
    pub cold_bytes: usize,
    /// Blocks with a reservation of their own.
    pub large_blocks: usize,
    /// Bytes for descriptors from the operating system.
    pub metadata_bytes: usize,
    /// Entropy quality recorded at domain startup, or `None` before startup.
    pub entropy_quality: Option<EntropyQuality>,
}

/// One instance of the allocator, with everything that it owns.
///
/// A block belongs to the domain that created it, and only that domain can resize or free it. Any
/// thread can do that, whichever thread created the block.
///
/// A domain has pointers into itself from its first use on. It must stay where it is then, and only
/// shared references may lead to it. A `static` gives both.
///
/// Methods with a `heap` argument accept the heap of the calling thread or
/// [`ThreadHeap::detached`].
#[repr(C)]
pub struct Domain<O> {
    radix: Radix,
    arena: Arena,
    segments: Segments,
    cold: Cold,
    spare: Spare,
    depots: [[Depot; CLASS_COUNT]; MAX_SHARDS],
    #[cfg(feature = "hardened")]
    quarantine: [QuarantineShard; MAX_SHARDS],
    started: Once,
    config: UnsafeCell<Config>,
    next_shard: AtomicU32,
    // Only a cache sizing hint. Acquisition and release do not synchronize through it.
    #[cfg(not(feature = "hardened"))]
    active_heaps: AtomicU32,
    large_blocks: AtomicUsize,
    /// Encoded entropy quality: 0 = uninitialized, 1 = Os, 2 = WeakFallback.
    /// Stored as zero-initialized atomic so `Domain::new()` stays all-zero in `.bss`.
    entropy_quality: AtomicU8,
    os: O,
}

// SAFETY: locks and the ownership rules of the pages protect all shared state. `config` is written
// once, before `started` says so.
unsafe impl<O: Sync> Sync for Domain<O> {}
// SAFETY: nothing in a domain depends on the thread that created it.
unsafe impl<O: Send> Send for Domain<O> {}

impl<O: Os> Domain<O> {
    /// A domain that asks the operating system for nothing before its first use.
    pub const fn new(os: O) -> Self {
        Self {
            radix: Radix::new(),
            arena: Arena::new(),
            segments: Segments::new(),
            cold: Cold::new(),
            spare: Spare::new(),
            depots: [const { [const { Depot::new() }; CLASS_COUNT] }; MAX_SHARDS],
            #[cfg(feature = "hardened")]
            quarantine: [const { QuarantineShard::new() }; MAX_SHARDS],
            started: Once::new(),
            config: UnsafeCell::new(Config {
                page_size: 0,
                page_shift: 0,
                commit_step: 0,
                small_pages: false,
                shard_mask: 0,
                secret: 0,
                #[cfg(feature = "hardened")]
                canary_secret: 0,
            }),
            next_shard: AtomicU32::new(0),
            #[cfg(not(feature = "hardened"))]
            active_heaps: AtomicU32::new(0),
            large_blocks: AtomicUsize::new(0),
            entropy_quality: AtomicU8::new(0),
            os,
        }
    }

    /// The operating system of this domain.
    pub fn os(&self) -> &O {
        &self.os
    }

    /// Quality of the entropy source recorded when this domain initialized, or `None` before
    /// startup.
    pub fn entropy_quality(&self) -> Option<EntropyQuality> {
        match self.entropy_quality.load(Ordering::Acquire) {
            1 => Some(EntropyQuality::Os),
            2 => Some(EntropyQuality::WeakFallback),
            _ => None,
        }
    }

    #[cold]
    #[inline(never)]
    fn fatal(&self) -> ! {
        self.os.fatal()
    }

    /// Prepares the domain for its first use. Costs one load after that.
    #[inline]
    pub fn start(&self) -> bool {
        self.started.is_ready() || self.started.call(|| self.os.yield_now(), || self.init())
    }

    fn init(&self) -> bool {
        let Some(platform) = self.os.platform() else {
            return false;
        };
        let commit = platform.commit_step;
        if !platform.page_size.is_power_of_two()
            || platform.page_size < 4096
            || (commit != 0 && !commit.is_power_of_two())
        {
            return false;
        }
        let shards = platform.processors.clamp(1, MAX_SHARDS).next_power_of_two();
        let entropy = self.os.entropy();
        #[cfg(feature = "hardened")]
        let canary_entropy = {
            if entropy.quality != EntropyQuality::Os {
                self.fatal();
            }
            let second = self.os.entropy();
            if second.quality != EntropyQuality::Os {
                self.fatal();
            }
            second
        };
        // SAFETY: `started` runs this once, before any other access.
        unsafe {
            self.config.get().write(Config {
                page_size: platform.page_size,
                page_shift: platform.page_size.trailing_zeros(),
                commit_step: platform.commit_step,
                small_pages: platform.page_size <= GRAIN_BYTES,
                shard_mask: shards as u32 - 1,
                secret: entropy.value,
                #[cfg(feature = "hardened")]
                canary_secret: canary_entropy.value,
            });
        }
        self.entropy_quality
            .store(entropy.quality as u8, Ordering::Release);
        self.cold.start(self.now());
        true
    }

    #[inline(always)]
    fn config(&self) -> &Config {
        // SAFETY: every path comes through `start` or has a block from a path that did.
        unsafe { &*self.config.get() }
    }

    fn now(&self) -> u32 {
        self.os.now_ms() as u32
    }

    fn large(&self) -> Large<'_, O> {
        Large {
            os: &self.os,
            arena: &self.arena,
            radix: &self.radix,
            config: self.config(),
        }
    }

    #[inline(always)]
    unsafe fn drain_page(&self, page: *mut PageDesc, budget: u32) -> u32 {
        #[cfg(feature = "hardened")]
        match unsafe { PageDesc::drain(page, budget) } {
            Some(taken) => taken,
            None => self.fatal(),
        }
        #[cfg(not(feature = "hardened"))]
        unsafe {
            PageDesc::drain(page, budget)
        }
    }

    fn depot(&self, shard: u32, class: usize) -> &Depot {
        debug_assert!(class < CLASS_COUNT);
        // SAFETY: the mask is below `MAX_SHARDS`.
        unsafe {
            self.depots
                .get_unchecked((shard & self.config().shard_mask) as usize)
                .get_unchecked(class)
        }
    }

    // Thread heaps.

    /// Creates the state of a thread, or returns null.
    ///
    /// The caller must give it to [`release_heap`](Self::release_heap) when the thread ends, or
    /// its pages stay out of use.
    pub fn create_heap(&self) -> *mut ThreadHeap {
        if !self.start() {
            return null_mut();
        }
        let heap = self.arena.heap(&self.os);
        if !heap.is_null() {
            let shard = self.next_shard.fetch_add(1, Ordering::Relaxed) & self.config().shard_mask;
            // SAFETY: the arena gave unused memory for a heap.
            unsafe { ThreadHeap::init(heap, shard) };
            #[cfg(not(feature = "hardened"))]
            if self.os.prefer_compact_heaps() {
                self.active_heaps.fetch_add(1, Ordering::Relaxed);
            }
        }
        heap
    }

    /// Ends the use of a heap. Its pages go to the depots.
    ///
    /// # Safety
    ///
    /// `heap` came from [`create_heap`](Self::create_heap), and nothing uses it any more.
    pub unsafe fn release_heap(&self, heap: *mut ThreadHeap) {
        #[cfg(feature = "hardened")]
        unsafe {
            self.drain_quarantine(heap, true);
        }
        unsafe {
            let shard = (*heap).shard;
            while let Some(class) = ThreadHeap::any_class(heap) {
                let page = ThreadHeap::detach(heap, class);
                PageDesc::cancel_batch(page);
                while self.drain_page(page, u32::MAX) != 0 {}
                self.put_away(page, shard);
            }
            #[cfg(not(feature = "hardened"))]
            {
                let index = (*heap).cache;
                if let Some(cache) = self.spare.caches.lanes.get(index) {
                    cache.close(&self.os);
                    let now = self.now();
                    loop {
                        let block = cache.evict(&self.os, &self.cold, now, 0, true);
                        if block.is_null() {
                            break;
                        }
                        self.share_large(block, now, true);
                    }
                    self.spare.caches.relinquish(index);
                }
                if self.os.prefer_compact_heaps() {
                    self.active_heaps.fetch_sub(1, Ordering::Relaxed);
                }
            }
            self.arena.recycle_heap(&self.os, heap);
        }
        self.tend_cold();
    }

    // Allocation.

    /// A block of `size` bytes at a multiple of `align`, or null.
    ///
    /// # Safety
    ///
    /// `heap` belongs to the calling thread, and `align` is a power of two.
    #[inline(always)]
    pub unsafe fn alloc(&self, heap: *mut ThreadHeap, size: usize, align: usize) -> *mut u8 {
        match size_class(size, align) {
            Some(class) => unsafe { self.alloc_class(heap, class) },
            None => unsafe { self.alloc_large(heap, size, align, 0).start },
        }
    }

    /// Like [`alloc`](Self::alloc), with `size` bytes of zero.
    ///
    /// # Safety
    ///
    /// As for [`alloc`](Self::alloc).
    #[inline(always)]
    pub unsafe fn alloc_zeroed(&self, heap: *mut ThreadHeap, size: usize, align: usize) -> *mut u8 {
        unsafe {
            let block = match size_class(size, align) {
                Some(class) => self.take_class(heap, class),
                None => self.alloc_large(heap, size, align, 0),
            };
            if !block.start.is_null() && !block.zeroed {
                block.start.write_bytes(0, size);
            }
            block.start
        }
    }

    /// A block of size class `class`, or null.
    ///
    /// # Safety
    ///
    /// `heap` belongs to the calling thread, and `class` is below [`CLASS_COUNT`].
    #[inline(always)]
    pub unsafe fn alloc_class(&self, heap: *mut ThreadHeap, class: usize) -> *mut u8 {
        unsafe { self.take_class(heap, class).start }
    }

    /// Like [`alloc_class`](Self::alloc_class), with `bytes` bytes of zero.
    ///
    /// Skips zeroing when the block comes from untouched or OS-zeroed memory.
    ///
    /// # Safety
    ///
    /// `heap` belongs to the calling thread, `class` is below [`CLASS_COUNT`], and `bytes` is at
    /// most [`usable_stride`]`(`[`class_stride`]`(class))`.
    #[inline(always)]
    pub unsafe fn alloc_zeroed_class(
        &self,
        heap: *mut ThreadHeap,
        class: usize,
        bytes: usize,
    ) -> *mut u8 {
        unsafe {
            #[cfg(feature = "hardened")]
            if class >= CLASS_COUNT || bytes > usable_stride(stride_unchecked(class)) {
                self.fatal();
            }
            let block = self.take_class(heap, class);
            if !block.start.is_null() && !block.zeroed {
                block.start.write_bytes(0, bytes);
            }
            block.start
        }
    }

    #[inline(always)]
    unsafe fn take_class(&self, heap: *mut ThreadHeap, class: usize) -> Block {
        unsafe {
            let page = ThreadHeap::current(heap, class);
            let block = self.take(page);
            if block.start.is_null() {
                self.alloc_slow(heap, class)
            } else {
                block
            }
        }
    }

    /// Takes a block that is ready in `page`.
    #[inline(always)]
    unsafe fn take(&self, page: *mut PageDesc) -> Block {
        unsafe {
            let hot = &raw mut (*page).hot;
            let stride = (*page).shared.stride as usize;
            let cur = (*hot).cur;
            if cur.addr() < (*hot).end.addr() && (*hot).head.is_null() {
                (*hot).cur = cur.add(stride);
                #[cfg(feature = "hardened")]
                {
                    if !(*page).owned.zeroed {
                        crate::page::scrub(cur, usable_stride(stride));
                    }
                    if !PageDesc::mark_allocated(page, cur) {
                        self.fatal();
                    }
                }
                return Block {
                    start: cur,
                    zeroed: cfg!(feature = "hardened") || (*page).owned.zeroed,
                };
            }
            let head = (*hot).head;
            if !head.is_null() {
                #[cfg(not(feature = "hardened"))]
                {
                    if (*hot).out == 0 {
                        // The whole prefix is free. Reissue it in address order.
                        (*hot).head = null_mut();
                        (*hot).cur = (*hot).lo.add(stride);
                        (*hot).end = (*hot).next_batch;
                        (*hot).out = PageDesc::blocks(page, (*hot).end.addr() - (*hot).lo.addr());
                        (*page).owned.zeroed = false;
                        return Block {
                            start: (*hot).lo,
                            zeroed: false,
                        };
                    }
                    PageDesc::pop_local(page, head);
                }
                #[cfg(feature = "hardened")]
                if !PageDesc::pop_local(page, head) || !PageDesc::mark_allocated(page, head) {
                    self.fatal();
                }
                return Block {
                    start: head,
                    zeroed: false,
                };
            }
            Block::NONE
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn alloc_slow(&self, heap: *mut ThreadHeap, class: usize) -> Block {
        if !self.start() {
            return Block::NONE;
        }
        unsafe {
            let block = self.refill_and_take(heap, class);
            if !block.start.is_null() {
                return block;
            }
            self.relieve(heap);
            self.refill_and_take(heap, class)
        }
    }

    /// Frees what it can after the operating system refused memory.
    unsafe fn relieve(&self, heap: *mut ThreadHeap) {
        self.cold.set_pressure(true);
        #[cfg(feature = "hardened")]
        unsafe {
            self.drain_quarantine(heap, false);
        }
        unsafe { self.collect_thread(heap, true) };
        self.collect_domain(true);
    }

    unsafe fn refill_and_take(&self, heap: *mut ThreadHeap, class: usize) -> Block {
        unsafe {
            if !self.config().small_pages {
                return self.take_large(class);
            }
            if (*heap).detached {
                return self.take_detached(class);
            }
            let shard = (*heap).shard;
            #[cfg(feature = "hardened")]
            let slot = class;
            #[cfg(not(feature = "hardened"))]
            let mut slot = class;
            let replacing = ThreadHeap::has_page(heap, class);
            if replacing {
                let page = ThreadHeap::current(heap, class);
                match self.refill(page) {
                    Some(true) => return self.take(page),
                    Some(false) => {}
                    None => return Block::NONE,
                }
                // Rotate a returned block into the primary slot. Keep a full
                // page only if local returns are likely and the clock has room.
                #[cfg(not(feature = "hardened"))]
                for other in ThreadHeap::extras(class) {
                    if ThreadHeap::has_page(heap, other) {
                        let previous = ThreadHeap::current(heap, other);
                        if self.refill(previous) == Some(true) {
                            ThreadHeap::rotate(heap, class, other);
                            return self.take(previous);
                        }
                    } else if ThreadHeap::keep_full(heap, class) {
                        slot = other;
                    }
                }
                if slot == class {
                    self.surrender(ThreadHeap::detach(heap, class), shard);
                }
            }
            let page = self.acquire(shard, class, replacing);
            if page.is_null() {
                return Block::NONE;
            }
            if self.refill(page) != Some(true) {
                self.surrender(page, shard);
                return Block::NONE;
            }
            ThreadHeap::attach(heap, slot, page);
            #[cfg(not(feature = "hardened"))]
            if slot != class {
                ThreadHeap::rotate(heap, class, slot);
            }
            self.enforce_limits(heap, class);
            let block = self.take(page);
            self.tend_cold();
            block
        }
    }

    /// Takes a block for a thread without state. No page stays with the thread.
    unsafe fn take_detached(&self, class: usize) -> Block {
        unsafe {
            let page = self.acquire(0, class, false);
            if page.is_null() {
                return self.take_large(class);
            }
            let block = match self.refill(page) {
                Some(true) => self.take(page),
                _ => Block::NONE,
            };
            self.surrender(page, 0);
            block
        }
    }

    /// Serves a size class with a reservation of its own.
    fn take_large(&self, class: usize) -> Block {
        if class >= CLASS_COUNT {
            self.fatal();
        }
        let stride = class_stride(class);
        // The lowest bit of a stride is the largest alignment that its class promises.
        let align = (stride & stride.wrapping_neg()).min(SMALL_ALIGN_MAX);
        self.try_large(stride, align, 0, u8::MAX)
    }

    // Eight workers with a full page cache can tie up 40 MiB of spans.
    // Lanes alone miss heaps that only make small requests.
    #[cfg(not(feature = "hardened"))]
    #[inline]
    fn many_heaps(&self) -> bool {
        self.os.prefer_compact_heaps() && self.active_heaps.load(Ordering::Relaxed) >= 8
    }

    /// Gives pages up until the heap is inside its limits. The page of `keep` stays.
    unsafe fn enforce_limits(&self, heap: *mut ThreadHeap, keep: usize) {
        unsafe {
            #[cfg(not(feature = "hardened"))]
            let compact = self.many_heaps() && ThreadHeap::compact_on_miss(heap);
            #[cfg(feature = "hardened")]
            let compact = false;
            while let Some(class) = ThreadHeap::victim(heap, keep, compact) {
                self.surrender(ThreadHeap::detach(heap, class), (*heap).shard);
            }
        }
    }

    // Pages.

    /// Makes a block ready in a page that belongs to the caller. False if it has none, and `None`
    /// if the operating system refused memory.
    unsafe fn refill(&self, page: *mut PageDesc) -> Option<bool> {
        unsafe {
            if !(*page).hot.head.is_null() {
                return Some(true);
            }
            #[cfg(not(feature = "hardened"))]
            PageDesc::take_returns(page, DRAIN_BUDGET, true);
            #[cfg(feature = "hardened")]
            self.drain_page(page, DRAIN_BUDGET);
            if !(*page).hot.head.is_null() || (*page).hot.cur != (*page).hot.end {
                return Some(true);
            }
            loop {
                match PageDesc::reserve_batch(page) {
                    Batch::Ready => return Some(true),
                    Batch::Exhausted => return Some(false),
                    Batch::NeedsCommit { upto } => {
                        let old = (*page).owned.committed as usize;
                        let span = (*page).owned.span_bytes as usize;
                        let new = round_up(upto, self.config().commit_step).min(span);
                        let start = NonNull::new_unchecked((*page).shared.base.add(old));
                        if !self.os.commit(start, new - old) {
                            return None;
                        }
                        (*page).owned.committed = new as u32;
                    }
                }
            }
        }
    }

    /// A page for `class` that belongs to the caller, or null.
    unsafe fn acquire(&self, shard: u32, class: usize, replacing: bool) -> *mut PageDesc {
        let mut budget = SEARCH_BUDGET;
        for offset in 0..=self.config().shard_mask {
            let page = self
                .depot(shard + offset, class)
                .take(&self.os, &mut budget);
            if !page.is_null() {
                return page;
            }
        }
        unsafe { self.new_page(class, replacing) }
    }

    unsafe fn new_page(&self, class: usize, replacing: bool) -> *mut PageDesc {
        let bytes = class_page_bytes(class);
        let grains = (bytes / GRAIN_BYTES) as u32;
        let config = self.config();

        // SAFETY: class is a valid size class.
        let bucket = unsafe { *crate::arena::BITMAP_CLASS.get_unchecked(class) as usize };
        unsafe {
            let page = self.cold.take(grains);
            if !page.is_null() {
                if (*page).shared.bitmap.is_null() || (*page).owned.bitmap_bucket as usize != bucket
                {
                    let new_bitmap = self.arena.bitmap(&self.os, bucket);
                    if new_bitmap.is_null() {
                        self.cold.put_back(&self.os, page);
                        return null_mut();
                    }
                    let old_bitmap = (*page).shared.bitmap;
                    if !old_bitmap.is_null() {
                        self.arena.recycle_bitmap(
                            &self.os,
                            old_bitmap,
                            (*page).owned.bitmap_bucket as usize,
                        );
                    }
                    (*page).shared.bitmap = new_bitmap;
                    (*page).owned.bitmap_bucket = bucket as u8;
                }
                (*page).owned.zeroed = false;
                PageDesc::assign(
                    page,
                    class,
                    config.secret,
                    #[cfg(feature = "hardened")]
                    config.canary_secret,
                );
                self.cold.note_use(bytes);
                return page;
            }

            let bitmap = {
                let bitmap = self.arena.bitmap(&self.os, bucket);
                if bitmap.is_null() {
                    return null_mut();
                }
                bitmap
            };
            // Only a full small page followed by another request indicates a
            // dense stream. Keep first pages and small working sets sparse.
            let mut dense = cfg!(not(feature = "hardened"))
                && replacing
                && grains == 1
                && self.cold.used() >= DENSE_BYTES
                && !self.cold.under_pressure();
            let span = loop {
                if let Some(span) = self.segments.take(&self.os, grains, dense) {
                    break span;
                }
                if !self.new_segment(dense) {
                    if dense {
                        // Unsupported policy or failed optional reservation.
                        // Retry the ordinary list before mapping more memory.
                        dense = false;
                        continue;
                    }
                    self.arena.recycle_bitmap(&self.os, bitmap, bucket);
                    return null_mut();
                }
            };
            let page = Segment::desc(span.segment, span.first);
            let base = NonNull::new_unchecked(Segment::grain(span.segment, span.first));
            if span.needs_reuse {
                self.os.reuse(base, bytes);
            }
            if span.purged_at != 0 {
                self.cold.note_reuse(span.purged_at, self.now());
            }
            let committed = if config.commit_step == 0 { bytes } else { 0 };
            PageDesc::place(page, &span, base.as_ptr(), bytes, committed);

            {
                (*page).shared.bitmap = bitmap;
                (*page).owned.bitmap_bucket = bucket as u8;
            }
            PageDesc::assign(
                page,
                class,
                config.secret,
                #[cfg(feature = "hardened")]
                config.canary_secret,
            );
            self.radix
                .set(base.addr().get(), bytes, config.page_shift, page);
            self.cold.note_use(bytes);
            page
        }
    }

    fn new_segment(&self, dense: bool) -> bool {
        let config = self.config();
        let reservation = if dense {
            self.os.reserve_dense_segment(DENSE_BYTES, GRAIN_BYTES)
        } else {
            self.os.reserve_segment(SEGMENT_BYTES)
        };
        let Some(reservation) = reservation else {
            return false;
        };
        let start = reservation.start.addr().get();
        let layout = GrainZeroLayout::for_page_size(config.page_size);
        // SAFETY: the reservation is new and belongs to this thread until `add`.
        unsafe {
            let bytes = if dense {
                DENSE_BYTES + GRAIN_BYTES
            } else {
                SEGMENT_BYTES
            };
            let ready = Radix::covers(start, bytes)
                && self
                    .radix
                    .prepare(&self.arena, &self.os, start, bytes, config.page_shift)
                && (config.commit_step == 0
                    || self
                        .os
                        .commit(reservation.start.add(layout.dir_offset), layout.dir_commit))
                && (layout.leading_guard == 0
                    || self
                        .os
                        .guard(reservation.start, layout.leading_guard)
                        .is_ok())
                && (layout.trailing_guard == 0
                    || self
                        .os
                        .guard(
                            reservation.start.add(layout.trailing_guard_offset),
                            layout.trailing_guard,
                        )
                        .is_ok());
            if !ready {
                self.os.release(reservation);
                return false;
            }
            self.segments.add(
                &self.os,
                Segment::init(reservation, layout.dir_offset, dense),
            );
        }
        true
    }

    /// Gives up a page of the calling thread.
    unsafe fn surrender(&self, page: *mut PageDesc, shard: u32) {
        unsafe {
            PageDesc::cancel_batch(page);
            // A bounded drain cannot empty a busier page. Leave its returns
            // charged in the bitmap for the next owner or depot collection.
            if cfg!(feature = "hardened") || (*page).hot.out <= DRAIN_BUDGET as usize {
                self.drain_page(page, DRAIN_BUDGET);
            }
            self.put_away(page, shard);
        }
    }

    unsafe fn put_away(&self, page: *mut PageDesc, shard: u32) {
        unsafe {
            if (*page).hot.out == 0 {
                let now = self.now();
                if !self.cold.put(page, now) {
                    self.return_page(page, now, false, 1);
                }
            } else {
                self.depot(shard, (*page).shared.class as usize)
                    .put(&self.os, page, shard);
            }
        }
    }

    // Maintenance.

    // Normal traffic may run entirely on already attached pages. Sample
    // one candidate, and let at most one worker do shared maintenance.
    #[cold]
    unsafe fn sample_idle(&self, heap: *mut ThreadHeap) {
        unsafe {
            #[cfg(not(feature = "hardened"))]
            if self.os.prefer_compact_heaps() {
                ThreadHeap::sample_turnover(heap);
            }
            if let Some(class) = ThreadHeap::idle(heap, self.now()) {
                let page = ThreadHeap::current(heap, class);
                self.drain_page(page, DRAIN_BUDGET);
                let unserved = (*page).hot.end.addr() - (*page).hot.cur.addr();
                if (*page).hot.out * (*page).shared.stride as usize == unserved {
                    self.surrender(ThreadHeap::detach(heap, class), (*heap).shard);
                }
            }
        }
        self.tend_cold();
    }

    /// Return up to two expired small pages or one medium page, and one large block.
    fn tend_cold(&self) {
        let now = self.now();
        if !self.cold.begin_sweep(now) {
            return;
        }
        self.cold.advance_peak(now);
        if self.cold.page_bytes() != 0 {
            for _ in 0..2 {
                let page = self
                    .cold
                    .take_expired(&self.os, now, self.cold.delay(now), false);
                if page.is_null() {
                    break;
                }
                // SAFETY: the page left the list, so it belongs to this thread.
                unsafe {
                    let medium = (*page).owned.grains != 1;
                    self.return_page(page, now, true, 1);
                    if medium {
                        break;
                    }
                }
            }
        }
        if self.cold.spare_bytes() != 0 {
            let delay = self.cold.spare_delay(now);
            #[cfg(not(feature = "hardened"))]
            let evicted = self.evict_cached(self.spare.caches.next_lane(), now, delay, false);
            #[cfg(feature = "hardened")]
            let evicted = false;
            if !evicted {
                self.return_spare(now, delay, false);
            }
        }
        self.cold.end_sweep();
    }

    /// Gives a spare block to the operating system if it waited for `delay`.
    fn return_spare(&self, now: u32, delay: u32, wait: bool) -> bool {
        let large = self.spare.take_expired(&self.os, now, delay, wait);
        if large.is_null() {
            return false;
        }
        // SAFETY: the block left the list, so it belongs to this thread.
        unsafe {
            self.cold.drop_spare(LargeDesc::capacity(large));
            self.large().release(large);
        }
        true
    }

    /// Gives the memory of an empty page to the operating system.
    unsafe fn return_page(&self, page: *mut PageDesc, now: u32, strong: bool, keep: usize) {
        unsafe {
            let base = (*page).shared.base;
            let owned = &raw mut (*page).owned;
            let committed = (*owned).committed as usize;
            let span_bytes = (*owned).span_bytes as usize;
            let span = (
                (*owned).segment,
                (*owned).first_grain as u32,
                (*owned).grains as u32,
            );
            let zeroed = (*owned).zeroed;
            (*owned).state = State::Free;
            self.radix.set(
                base.addr(),
                span_bytes,
                self.config().page_shift,
                null_mut(),
            );

            {
                let bitmap = (*page).shared.bitmap;
                if !bitmap.is_null() {
                    let bucket = (*owned).bitmap_bucket as usize;
                    (*page).shared.bitmap = null_mut();
                    self.arena.recycle_bitmap(&self.os, bitmap, bucket);
                }
            }
            let mut given = self.segments.give(&self.os, span, None, now, keep);
            if matches!(given, Given::PurgeFirst) {
                // The cold cache has already declined this page. Discard its
                // backing directly instead of lazily freeing part of a huge page.
                // The span still pins the segment until the second give.
                let strong = strong || (*span.0).dense;
                // On a strong purge of a previously dirty span, purge the whole span so any
                // tail left committed by an earlier weak purge is decommitted too.
                let purge_bytes = if strong && !zeroed {
                    span_bytes
                } else {
                    committed
                };
                let purged = if purge_bytes == 0 {
                    if zeroed {
                        Purged::Zero
                    } else {
                        Purged::Unknown
                    }
                } else {
                    let purged = self
                        .os
                        .purge(NonNull::new_unchecked(base), purge_bytes, strong);
                    if purged == Purged::Zero && !zeroed && purge_bytes < span_bytes {
                        Purged::Unknown
                    } else {
                        purged
                    }
                };
                given = self.segments.give(&self.os, span, Some(purged), now, keep);
            }
            if let Given::Release(reservation) = given {
                self.os.release(reservation);
            }
        }
        self.cold.note_return();
    }

    /// Takes remote frees back in the depot that got the last ones.
    #[cold]
    #[inline(never)]
    unsafe fn step(&self, shard: u32, class: usize) {
        let depot = self.depot(shard, class);
        for full in [false, true] {
            let page = depot.take_refilled(&self.os, full, STEP_BUDGET);
            if !page.is_null() {
                // SAFETY: the page left the depot, so it belongs to this thread.
                unsafe {
                    #[cfg(feature = "hardened")]
                    while self.drain_page(page, u32::MAX) != 0 {}
                    #[cfg(not(feature = "hardened"))]
                    PageDesc::clear_returns(page);
                    self.put_away(page, shard);
                }
                if class >= FIRST_MEDIUM_CLASS {
                    break;
                }
            }
        }
        self.tend_cold();
    }

    /// Takes back every block that other threads freed in the pages of this heap.
    ///
    /// Empty pages leave the heap. With `force`, all pages do.
    ///
    /// # Safety
    ///
    /// `heap` belongs to the calling thread.
    pub unsafe fn collect_thread(&self, heap: *mut ThreadHeap, force: bool) {
        #[cfg(feature = "hardened")]
        if self.started.is_ready() {
            unsafe { self.drain_quarantine(heap, false) };
        }
        unsafe {
            if (*heap).detached {
                return;
            }
            #[cfg(not(feature = "hardened"))]
            self.drain_cache((*heap).cache);
            for class in 0..crate::heap::SLOTS {
                if !ThreadHeap::has_page(heap, class) {
                    continue;
                }
                let page = ThreadHeap::current(heap, class);
                while self.drain_page(page, u32::MAX) != 0 {}
                let unserved = (*page).hot.end.addr() - (*page).hot.cur.addr();
                if force || (*page).hot.out * (*page).shared.stride as usize == unserved {
                    self.surrender(ThreadHeap::detach(heap, class), (*heap).shard);
                }
            }
        }
        self.tend_cold();
    }

    /// Takes back every block that was freed in a page without an owner, and returns the memory of
    /// empty pages that waited long enough. With `force`, the memory of all empty pages goes.
    ///
    /// Pages of running threads are not touched. Those threads must call
    /// [`collect_thread`](Self::collect_thread) first for a complete collection.
    pub fn collect_domain(&self, force: bool) {
        if !self.started.is_ready() {
            return;
        }
        #[cfg(feature = "hardened")]
        unsafe {
            self.drain_quarantine(ThreadHeap::detached(), false);
        }
        for shard in 0..=self.config().shard_mask {
            for class in 0..CLASS_COUNT {
                let mut page = self.depot(shard, class).take_all(&self.os);
                while !page.is_null() {
                    // SAFETY: the pages left the depot, so they belong to this thread.
                    unsafe {
                        let next = (*page).owned.next;
                        while self.drain_page(page, u32::MAX) != 0 {}
                        self.put_away(page, shard);
                        page = next;
                    }
                }
            }
        }
        let now = self.now();
        let spare_delay = || if force { 0 } else { self.cold.spare_delay(now) };
        #[cfg(not(feature = "hardened"))]
        for cache in &self.spare.caches.lanes {
            while self.evict_cached(cache, now, spare_delay(), true) {}
        }
        while self.return_spare(now, spare_delay(), true) {}
        let page_delay = || if force { 0 } else { self.cold.delay(now) };
        loop {
            let page = self.cold.take_expired(&self.os, now, page_delay(), true);
            if page.is_null() {
                break;
            }
            // SAFETY: the page left the list, so it belongs to this thread.
            unsafe { self.return_page(page, now, force, !force as usize) };
        }
        if force {
            while let Some(reservation) = self.segments.take_unused(&self.os) {
                // SAFETY: the segment has no page and left the list.
                unsafe { self.os.release(reservation) };
            }
        }
    }

    // Large blocks.

    // A failed claim leaves the heap unassigned so it can retry after
    // another thread exits. Detached threads always use shared queues.
    #[cfg(not(feature = "hardened"))]
    unsafe fn cache_index(&self, heap: *mut ThreadHeap) -> usize {
        unsafe {
            if (*heap).cache == usize::MAX && !(*heap).detached {
                (*heap).cache = self.spare.caches.claim();
            }
            (*heap).cache
        }
    }

    #[cfg(not(feature = "hardened"))]
    fn drain_cache(&self, index: usize) {
        if let Some(cache) = self.spare.caches.lanes.get(index) {
            while self.evict_cached(cache, 0, 0, true) {}
        }
    }

    #[cfg(not(feature = "hardened"))]
    fn evict_cached(
        &self,
        cache: &crate::large::cache::Cache,
        now: u32,
        delay: u32,
        wait: bool,
    ) -> bool {
        let block = cache.evict(&self.os, &self.cold, now, delay, wait);
        if block.is_null() {
            return false;
        }
        // SAFETY: only this thread owns the evicted block.
        unsafe {
            self.large_blocks.fetch_sub(1, Ordering::Relaxed);
            self.cold.note_free(LargeDesc::capacity(block));
            self.large().release(block);
        }
        true
    }

    fn try_large(&self, size: usize, align: usize, margin: usize, lane: u8) -> Block {
        let large = self.large();
        let Some(bytes) = large.round(size) else {
            return Block::NONE;
        };
        let mut capacity = bytes;
        let mut block = Block::NONE;
        if self.cold.spare_bytes() != 0 {
            let spare = self.spare.take(&self.os, bytes, align);
            if !spare.is_null() {
                // SAFETY: the block left the list, so it belongs to this thread.
                unsafe {
                    capacity = LargeDesc::capacity(spare);
                    self.cold.drop_spare(capacity);
                    let (start, zeroed) = large.revive(spare, lane);
                    block = Block { start, zeroed };
                }
            }
        }
        if block.start.is_null() {
            block = Block {
                start: large.alloc(size, align, margin, lane),
                zeroed: true,
            };
        }
        if !block.start.is_null() {
            self.cold.note_use(capacity);
            self.large_blocks.fetch_add(1, Ordering::Relaxed);
        }
        block
    }

    #[cold]
    #[inline(never)]
    unsafe fn alloc_large(
        &self,
        heap: *mut ThreadHeap,
        size: usize,
        align: usize,
        margin: usize,
    ) -> Block {
        if size == 0 || size > isize::MAX as usize || align > Large::<O>::MAX_ALIGN || !self.start()
        {
            return Block::NONE;
        }
        let Some(bytes) = self.large().round(size) else {
            return Block::NONE;
        };
        if !Radix::covers(self.config().page_size, bytes) {
            return Block::NONE;
        }
        #[cfg(not(feature = "hardened"))]
        unsafe {
            if !(*heap).detached && align <= self.config().page_size && margin == 0 {
                use crate::cold::MAX_CAP;

                let run = if (*heap).previous_large == bytes {
                    (*heap).repeated_large.saturating_add(1)
                } else {
                    // The previous run may have emptied its queue while its
                    // blocks are still live. Leave room for them to come back.
                    let previous = usize::from((*heap).missed_large);
                    (*heap).defer_refill = bytes == 65536
                        || (previous >= 2
                            && previous.saturating_mul((*heap).previous_large) < MAX_CAP);
                    (*heap).previous_large = bytes;
                    (*heap).missed_large = 0;
                    1
                };
                (*heap).repeated_large = run;
                let caches = &self.spare.caches;
                let lane = self.cache_index(heap);
                if let Some(cache) = caches.lanes.get(lane) {
                    let keep_credit = Cold::keep_credit(lane, caches.clients());
                    let spare = cache.take(&self.os, &self.cold, bytes, keep_credit);
                    if !spare.is_null() {
                        let (start, zeroed) = self.large().revive(spare, lane as u8);
                        return Block { start, zeroed };
                    }
                }
                (*heap).missed_large = (*heap).missed_large.saturating_add(1);
                if run >= 2 && (65536..=1 << 20).contains(&bytes) && bytes.is_power_of_two() {
                    let spare = self.spare.take(&self.os, bytes, align);
                    if !spare.is_null() {
                        self.cold.drop_spare(bytes);
                        self.cold.note_use(bytes);
                        self.large_blocks.fetch_add(1, Ordering::Relaxed);
                        let (start, zeroed) = self.large().revive(spare, lane as u8);
                        return Block { start, zeroed };
                    }
                    // Reusing a temporary block in the lane does not put
                    // pressure on the shared spare budget.
                    let refill_misses = (MAX_CAP / bytes).clamp(8, 256) as u16;
                    if (*heap).missed_large >= refill_misses
                        || (!(*heap).defer_refill && !self.cold.has_shared())
                    {
                        self.large().replenish(bytes, &self.spare, &self.cold);
                    }
                }
            }
        }
        #[cfg(not(feature = "hardened"))]
        let lane = unsafe { (*heap).cache as u8 };
        #[cfg(feature = "hardened")]
        let lane = u8::MAX;
        let block = self.try_large(size, align, margin, lane);
        if !block.start.is_null() {
            return block;
        }
        unsafe { self.relieve(heap) };
        self.try_large(size, align, 0, lane)
    }

    unsafe fn resize_large(&self, large: *mut LargeDesc, new: usize) -> bool {
        unsafe {
            let old = LargeDesc::capacity(large);
            if self.large().resize(large, new) {
                self.cold.note_resize(old, LargeDesc::capacity(large));
                true
            } else {
                false
            }
        }
    }

    unsafe fn remap_large(&self, large: *mut LargeDesc, new: usize, align: usize) -> *mut u8 {
        unsafe {
            let old = LargeDesc::capacity(large);
            let moved = self.large().remap(large, new, align);
            if !moved.is_null() {
                self.cold.note_resize(old, LargeDesc::capacity(large));
            }
            moved
        }
    }

    #[cfg(not(feature = "hardened"))]
    unsafe fn free_large(&self, heap: *mut ThreadHeap, block: *mut LargeDesc) {
        unsafe {
            let large = self.large();
            let bytes = LargeDesc::capacity(block);
            large.retire(block, &(*heap).leaf);
            let now = self.now();
            // One-off sizes from many workers can fill the spare queues
            // before any worker needs them again. Keep powers of two and
            // repeated sizes on the normal reuse path.
            let keep = bytes.is_power_of_two()
                || !self.many_heaps()
                || (*heap).detached
                || ThreadHeap::seen_large(heap, bytes >> self.config().page_shift);
            if keep && (bytes <= 65536 || (*heap).previous_large == bytes) {
                if let Some(sent) = self.spare.caches.put_local(
                    &self.os,
                    &self.cold,
                    self.cache_index(heap),
                    block,
                    now,
                ) {
                    if sent != 0 {
                        self.large_blocks.fetch_sub(sent, Ordering::Relaxed);
                        self.cold.note_free(sent * bytes);
                    }
                    return;
                }
            }
            self.share_large(block, now, keep);
        }
    }

    // The local cache no longer owns the retired block. Account for it
    // once whether the shared queues get it or it goes straight back.
    #[cfg(not(feature = "hardened"))]
    unsafe fn share_large(&self, block: *mut LargeDesc, now: u32, keep: bool) {
        unsafe {
            self.large_blocks.fetch_sub(1, Ordering::Relaxed);
            self.cold.note_free(LargeDesc::capacity(block));
            if !keep || !self.spare.put(&self.os, block, now, &self.cold) {
                self.large().release(block);
                self.tend_cold();
            }
        }
    }

    #[cfg(feature = "hardened")]
    unsafe fn free_large_hardened(&self, addr: usize, block: *mut LargeDesc) {
        unsafe {
            let large = self.large();
            // Atomically claim the radix entry before touching/scrubbing the block or descriptor.
            // If another thread already claimed or freed it, abort immediately.
            if !large.try_retire(addr, block) {
                self.fatal();
            }
            if addr != LargeDesc::user_start(block).addr().get() {
                self.fatal();
            }
            self.large_blocks.fetch_sub(1, Ordering::Relaxed);
            let bytes = LargeDesc::capacity(block);
            self.cold.note_free(bytes);
            if self.cold.reserve_spare(bytes, false, 0) {
                if self.spare.has_slot(&self.os) {
                    crate::page::scrub(LargeDesc::user_start(block).as_ptr(), bytes);
                    if self.spare.put(&self.os, block, self.now()) {
                        return;
                    }
                }
                self.cold.drop_spare(bytes);
            }
            // Blocks going directly to `OsVm::release` are unmapped by the OS without scrubbing,
            // so untouched sparse pages are never faulted in.
            large.release(block);
        }
        self.tend_cold();
    }

    #[cfg(feature = "hardened")]
    unsafe fn release_quarantined(
        &self,
        heap: *mut ThreadHeap,
        entry: QuarantineEntry,
        do_step: bool,
    ) {
        unsafe {
            let page = entry.page;
            let block = entry.block;
            let class = (*page).shared.class as usize;
            if !(*heap).detached && ThreadHeap::current(heap, class) == page {
                if !PageDesc::push_local(page, block) {
                    self.fatal();
                }
                return;
            }
            let stride = (*page).shared.stride;
            let shard = (*page).shared.shard.load(Ordering::Relaxed) as u32;
            PageDesc::publish(page, block);
            if !do_step || (*heap).detached {
                return;
            }
            (*heap).credit += stride.max(STEP_BYTES / 64);
            if (*heap).credit >= STEP_BYTES {
                (*heap).credit = 0;
                self.step(shard, class);
            }
        }
    }

    #[cfg(feature = "hardened")]
    unsafe fn drain_quarantine(&self, heap: *mut ThreadHeap, do_step: bool) {
        let mut batch = [QuarantineEntry::EMPTY; DRAIN_BATCH];
        for shard in self.quarantine_shards() {
            loop {
                let count = shard.pop_batch(&self.os, &mut batch);
                if count == 0 {
                    break;
                }
                for entry in &batch[..count] {
                    unsafe { self.release_quarantined(heap, *entry, do_step) };
                }
            }
        }
    }

    #[cfg(feature = "hardened")]
    unsafe fn free_page_hardened(
        &self,
        heap: *mut ThreadHeap,
        page: *mut PageDesc,
        block: *mut u8,
    ) {
        unsafe {
            if !PageDesc::mark_freed_and_scrub(page, block) {
                self.fatal();
            }
            let stride = (*page).shared.stride as usize;
            let mask = self.config().shard_mask;
            let shard_idx = if (*heap).detached {
                0
            } else {
                ((*heap).shard & mask) as usize
            };
            let byte_cap = QUARANTINE_CAP_BYTES / (mask as usize + 1);
            let shard = self.quarantine.get_unchecked(shard_idx);
            let mut evicted = [core::mem::MaybeUninit::uninit(); DRAIN_BATCH];
            loop {
                let (pushed, entries) =
                    shard.push(&self.os, page, block, stride, byte_cap, &mut evicted);
                for entry in entries {
                    self.release_quarantined(heap, *entry, true);
                }
                if pushed {
                    break;
                }
            }
        }
    }

    // Free.

    /// Free using the last local page as a hint without decoding a dynamic layout.
    ///
    /// # Safety
    ///
    /// As for [`Self::free`].
    #[inline(always)]
    pub unsafe fn free_recent(&self, heap: *mut ThreadHeap, block: *mut u8) {
        #[cfg(not(feature = "hardened"))]
        unsafe {
            let page = (*heap).recent;
            if PageDesc::contains(page, block.addr()) {
                if !PageDesc::push_local(page, block) {
                    self.fatal();
                }
                return;
            }
        }
        unsafe { self.free(heap, block) }
    }

    /// Frees a block whose size and alignment are known.
    ///
    /// # Safety
    ///
    /// `block` is a live block of this domain, with the size and alignment of its last allocation or
    /// resize. `heap` belongs to the calling thread.
    #[inline(always)]
    pub unsafe fn free_sized(
        &self,
        heap: *mut ThreadHeap,
        block: *mut u8,
        size: usize,
        align: usize,
    ) {
        match size_class(size, align) {
            Some(class) => unsafe { self.free_class(heap, block, class) },
            None => unsafe { self.free(heap, block) },
        }
    }

    /// Frees a block that was probably allocated for `class`.
    ///
    /// # Safety
    ///
    /// `block` is a live block of this domain, `class` is below [`CLASS_COUNT`], and `heap` belongs
    /// to the calling thread.
    #[inline(always)]
    pub unsafe fn free_class(&self, heap: *mut ThreadHeap, block: *mut u8, class: usize) {
        unsafe {
            let page = ThreadHeap::current(heap, class);
            #[cfg(not(feature = "hardened"))]
            let page = if !PageDesc::contains(page, block.addr()) {
                ThreadHeap::extras(class)
                    .map(|i| ThreadHeap::current(heap, i))
                    .find(|&p| PageDesc::contains(p, block.addr()))
                    .unwrap_or(page)
            } else {
                page
            };
            if PageDesc::contains(page, block.addr()) {
                #[cfg(feature = "hardened")]
                {
                    self.free_page_hardened(heap, page, block);
                }
                #[cfg(not(feature = "hardened"))]
                {
                    if !PageDesc::push_local(page, block) {
                        self.fatal();
                    }
                    if class < crate::classes::FIRST_MEDIUM_CLASS {
                        (*heap).reuse |= 1u64 << class;
                    }
                    self.tick(heap);
                }
            } else {
                self.free(heap, block);
            }
        }
    }

    // Called only for an attached heap, after its last page access.
    #[inline(always)]
    unsafe fn tick(&self, heap: *mut ThreadHeap) {
        unsafe {
            (*heap).ticks = (*heap).ticks.wrapping_add(1);
            if (*heap).ticks % 64 == 0 {
                self.sample_idle(heap);
            }
        }
    }

    /// Frees a block.
    ///
    /// # Safety
    ///
    /// `block` is a live block of this domain, and `heap` belongs to the calling thread.
    #[inline(never)]
    pub unsafe fn free(&self, heap: *mut ThreadHeap, block: *mut u8) {
        unsafe {
            if !(*heap).detached {
                self.tick(heap);
            }
            let shift = self.config().page_shift;
            let entry = if (*heap).detached {
                self.radix.get(block.addr(), shift)
            } else {
                self.radix
                    .get_cached(block.addr(), shift, &mut (*heap).leaf)
            };
            let page = match entry {
                Entry::Page(page) => page,
                Entry::Large(large) => {
                    #[cfg(feature = "hardened")]
                    {
                        if block.addr() & (self.config().page_size - 1) != 0 {
                            self.fatal();
                        }
                        return self.free_large_hardened(block.addr(), large);
                    }
                    #[cfg(not(feature = "hardened"))]
                    return self.free_large(heap, large);
                }
                Entry::Nothing => self.os.fatal(),
            };
            #[cfg(feature = "hardened")]
            {
                self.free_page_hardened(heap, page, block);
            }
            #[cfg(not(feature = "hardened"))]
            {
                let class = (*page).shared.class as usize;
                if ThreadHeap::current(heap, class) == page
                    || ThreadHeap::extras(class).any(|i| ThreadHeap::current(heap, i) == page)
                {
                    (*heap).recent = page;
                    if !PageDesc::push_local(page, block) {
                        self.fatal();
                    }
                    return;
                }
                let stride = (*page).shared.stride;
                let shard = (*page).shared.shard.load(Ordering::Relaxed) as u32;
                PageDesc::publish(page, block);
                // From here, the page can belong to anyone or be gone.
                if (*heap).detached {
                    return;
                }
                // One step per 64 KiB, or every 256 slots for small blocks.
                (*heap).credit += stride.max(STEP_BYTES / 256);
                if (*heap).credit >= STEP_BYTES {
                    (*heap).credit = 0;
                    if !self.depot(shard, class).is_empty() {
                        self.step(shard, class);
                    }
                }
            }
        }
    }

    // Resize.

    /// What holds `block`, and how many bytes the block can hold.
    #[inline]
    unsafe fn lookup(&self, block: *mut u8) -> (Option<*mut LargeDesc>, usize) {
        unsafe {
            match self.radix.get(block.addr(), self.config().page_shift) {
                Entry::Page(page) => {
                    #[cfg(feature = "hardened")]
                    if !PageDesc::verify_live(page, block) {
                        self.fatal();
                    }
                    (None, usable_stride((*page).shared.stride as usize))
                }
                Entry::Large(large) => {
                    #[cfg(feature = "hardened")]
                    if block.addr() != LargeDesc::user_start(large).addr().get() {
                        self.fatal();
                    }
                    (Some(large), LargeDesc::capacity(large))
                }
                Entry::Nothing => self.os.fatal(),
            }
        }
    }

    /// Bytes that `block` can hold.
    ///
    /// # Safety
    ///
    /// `block` is a live block of this domain.
    pub unsafe fn usable_size(&self, block: *mut u8) -> usize {
        unsafe { self.lookup(block).1 }
    }

    /// Changes the size of a block between two small size classes, or returns null and leaves the
    /// old block untouched.
    ///
    /// Intended for growths (`new_class > old_class`); compiler lowering keeps shrinks on
    /// [`realloc`](Self::realloc) to preserve in-place shrinking and OOM-safe fallback. If called
    /// directly with `new_class < old_class`, returns `block` on OOM so shrinks still cannot fail.
    /// Returns `block` unchanged when `old_class == new_class`. Sound even if the block was
    /// previously shrunk in place and physically resides in another class or a large reservation.
    ///
    /// # Safety
    ///
    /// `block` is a live block of this domain, `old_class` and `new_class` are below
    /// [`CLASS_COUNT`], `copy_bytes` fits in both the old block's usable capacity and
    /// [`usable_stride`]`(`[`class_stride`]`(new_class))`, and `heap` belongs to the calling
    /// thread.
    #[inline(always)]
    pub unsafe fn realloc_class(
        &self,
        heap: *mut ThreadHeap,
        block: *mut u8,
        old_class: usize,
        new_class: usize,
        copy_bytes: usize,
    ) -> *mut u8 {
        #[cfg(feature = "hardened")]
        unsafe {
            if old_class >= CLASS_COUNT || new_class >= CLASS_COUNT {
                self.fatal();
            }
            let old_usable = {
                let page = ThreadHeap::current(heap, old_class);
                if PageDesc::contains(page, block.addr()) {
                    if !PageDesc::verify_live(page, block) {
                        self.fatal();
                    }
                    usable_stride(stride_unchecked(old_class))
                } else {
                    self.lookup(block).1
                }
            };
            let new_usable = usable_stride(stride_unchecked(new_class));
            if copy_bytes > old_usable || copy_bytes > new_usable {
                self.fatal();
            }
        }
        if old_class == new_class {
            return block;
        }
        unsafe {
            let moved = self.alloc_class(heap, new_class);
            if moved.is_null() {
                return if new_class < old_class {
                    block
                } else {
                    null_mut()
                };
            }
            copy_nonoverlapping(block, moved, copy_bytes);
            self.free_class(heap, block, old_class);
            moved
        }
    }

    /// Changes the size of a block. Moves it if necessary.
    ///
    /// Returns null on failure, and the old block stays valid then. Added bytes have no defined
    /// contents.
    ///
    /// # Safety
    ///
    /// As for [`free_sized`](Self::free_sized).
    #[inline(always)]
    pub unsafe fn realloc(
        &self,
        heap: *mut ThreadHeap,
        block: *mut u8,
        old: usize,
        align: usize,
        new: usize,
    ) -> *mut u8 {
        #[cfg(not(feature = "hardened"))]
        {
            let (from, to) = (size_class(old, align), size_class(new, align));
            if let (Some(from), Some(to)) = (from, to) {
                if from == to {
                    return block;
                }
                // A shrink may have left the allocation in a larger class.
                // Only bypass the capacity lookup for a known local growth.
                if from < to
                    && unsafe { PageDesc::contains(ThreadHeap::current(heap, from), block.addr()) }
                {
                    return unsafe { self.realloc_class(heap, block, from, to, old) };
                }
            }
        }
        unsafe { self.realloc_slow(heap, block, old, align, new) }
    }

    #[inline(never)]
    unsafe fn realloc_slow(
        &self,
        heap: *mut ThreadHeap,
        block: *mut u8,
        old: usize,
        align: usize,
        new: usize,
    ) -> *mut u8 {
        if new == 0 || new > isize::MAX as usize {
            return null_mut();
        }
        let to = size_class(new, align);
        unsafe {
            let known = size_class(old, align).filter(|class| {
                PageDesc::contains(ThreadHeap::current(heap, *class), block.addr())
            });
            let (large, capacity) = match known {
                Some(class) => {
                    #[cfg(feature = "hardened")]
                    {
                        let page = ThreadHeap::current(heap, class);
                        if !PageDesc::verify_live(page, block) {
                            self.fatal();
                        }
                    }
                    (None, usable_stride(stride_unchecked(class)))
                }
                None => self.lookup(block),
            };
            let mut margin = 0;
            match large {
                None if new <= capacity && new > capacity / 2 => {
                    #[cfg(feature = "hardened")]
                    if new < capacity {
                        crate::page::scrub(block.add(new), capacity - new);
                    }
                    return block;
                }
                Some(large) if to.is_none() => {
                    if self.resize_large(large, new) {
                        return block;
                    }
                    let moved = self.remap_large(large, new, align);
                    if !moved.is_null() {
                        return moved;
                    }
                    margin = Large::<O>::margin(new);
                }
                _ => {}
            }

            let moved = match to {
                Some(class) => self.alloc_class(heap, class),
                None => self.alloc_large(heap, new, align, margin).start,
            };
            if moved.is_null() {
                // A smaller block was only an improvement. The old one still holds `new` bytes.
                if new <= capacity {
                    #[cfg(feature = "hardened")]
                    if large.is_none() && new < capacity {
                        crate::page::scrub(block.add(new), capacity - new);
                    }
                    return block;
                }
                return null_mut();
            }
            copy_nonoverlapping(block, moved, old.min(new));
            match known {
                Some(class) => self.free_class(heap, block, class),
                None => self.free(heap, block),
            }
            moved
        }
    }

    /// Changes the size of a block at the same address, or changes nothing.
    ///
    /// # Safety
    ///
    /// `block` is a live block of this domain.
    pub unsafe fn resize_in_place(&self, block: *mut u8, new: usize) -> bool {
        if new == 0 || new > isize::MAX as usize {
            return false;
        }
        unsafe {
            match self.lookup(block) {
                (None, capacity) => {
                    #[cfg(feature = "hardened")]
                    if new < capacity {
                        crate::page::scrub(block.add(new), capacity - new);
                    }
                    new <= capacity
                }
                (Some(large), _) => self.resize_large(large, new),
            }
        }
    }

    /// Changes the size of a block without a copy of its contents, or returns null and changes
    /// nothing. The address can change.
    ///
    /// # Safety
    ///
    /// As for [`free_sized`](Self::free_sized).
    pub unsafe fn remap(&self, block: *mut u8, align: usize, new: usize) -> *mut u8 {
        unsafe {
            if self.resize_in_place(block, new) {
                return block;
            }
            match self.lookup(block) {
                (Some(large), _) if new != 0 && new <= isize::MAX as usize => {
                    self.remap_large(large, new, align)
                }
                _ => null_mut(),
            }
        }
    }

    // Diagnostics.

    /// Current amounts of memory.
    pub fn stats(&self) -> Stats {
        let (segments, unused_segments) = self.segments.count(&self.os);
        #[cfg(not(feature = "hardened"))]
        let (cached, held, unused) = self
            .spare
            .caches
            .lanes
            .iter()
            .map(|c| c.counts(&self.os))
            .fold((0, 0, 0), |(n, h, u), (a, b, c)| (n + a, h + b, u + c));
        #[cfg(feature = "hardened")]
        let (cached, held, unused) = (0, 0, 0);
        Stats {
            segments,
            unused_segments,
            used_bytes: self.cold.used().saturating_sub(held),
            cold_bytes: self.cold.bytes().saturating_sub(unused),
            large_blocks: self
                .large_blocks
                .load(Ordering::Relaxed)
                .saturating_sub(cached),
            metadata_bytes: self.arena.bytes(),
            entropy_quality: self.entropy_quality(),
        }
    }

    pub(crate) fn segments(&self) -> &Segments {
        &self.segments
    }

    #[cfg(feature = "hardened")]
    pub(crate) fn quarantine_shards(&self) -> &[QuarantineShard] {
        let active = self.config().shard_mask as usize + 1;
        &self.quarantine[..active]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::os::{Entropy, GuardError, OsPlatform, OsVm, Platform, Reservation};

    struct ZeroOs;

    unsafe impl OsVm for ZeroOs {
        fn reserve(&self, _: usize, _: usize) -> Option<Reservation> {
            None
        }
        unsafe fn release(&self, _: Reservation) {}
        unsafe fn commit(&self, _: NonNull<u8>, _: usize) -> bool {
            false
        }
        unsafe fn guard(&self, _: NonNull<u8>, _: usize) -> Result<(), GuardError> {
            Err(GuardError)
        }
        unsafe fn purge(&self, _: NonNull<u8>, _: usize, _: bool) -> Purged {
            Purged::Unknown
        }
        unsafe fn reuse(&self, _: NonNull<u8>, _: usize) {}
        unsafe fn trim(&self, r: Reservation, _: usize) -> Reservation {
            r
        }
        unsafe fn remap(&self, _: Reservation, _: usize, _: bool) -> Option<Reservation> {
            None
        }
    }

    unsafe impl OsPlatform for ZeroOs {
        fn platform(&self) -> Option<Platform> {
            None
        }
        fn entropy(&self) -> Entropy {
            Entropy {
                value: 0,
                quality: EntropyQuality::WeakFallback,
            }
        }
        fn now_ms(&self) -> u64 {
            0
        }
        fn yield_now(&self) {}
        fn fatal(&self) -> ! {
            unreachable!()
        }
    }

    #[test]
    fn domain_new_is_all_zero_bytes_for_bss_placement() {
        static STATIC_DOMAIN: Domain<ZeroOs> = Domain::new(ZeroOs);
        assert_eq!(STATIC_DOMAIN.entropy_quality(), None);
        #[cfg(not(miri))]
        {
            let bytes = unsafe {
                core::slice::from_raw_parts(
                    (&raw const STATIC_DOMAIN).cast::<u8>(),
                    size_of::<Domain<ZeroOs>>(),
                )
            };
            assert!(
                bytes.iter().all(|&b| b == 0),
                "Domain::new() contains non-zero byte(s) and would move out of .bss into .data"
            );
        }
    }
}
