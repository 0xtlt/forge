//! Memory for descriptors, map nodes and thread heaps.
//!
//! It comes from a small static area first, so that the first allocation of a
//! process needs no extra system call, and from the operating system then.
//! Unused objects go to a list for their kind. The memory is never returned.

use crate::heap::ThreadHeap;
use crate::large::LargeDesc;
use crate::os::Os;
use crate::radix::Node;
use crate::sync::Lock;
use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
#[cfg(not(feature = "hardened"))]
use core::ptr::NonNull;
use core::ptr::null_mut;
use core::sync::atomic::AtomicU64;
use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

const BOOT_BYTES: usize = 32 << 10;
/// Size of one request to the operating system.
const CHUNK_BYTES: usize = 64 << 10;
/// Large descriptors for threads without state when no other memory is left.
const RESERVED: usize = 32;
/// Number of power-of-two `AtomicU64` word buckets for page bitmaps (1..=128 words).
pub const BITMAP_BUCKETS: usize = 8;

/// Power-of-two bucket index (`0..BITMAP_BUCKETS`) for a page holding `blocks` slots.
const fn bitmap_bucket(blocks: usize) -> usize {
    let words = blocks.div_ceil(64);
    let words = if words == 0 { 1 } else { words };
    let bucket = words.next_power_of_two().trailing_zeros() as usize;
    assert!(bucket < BITMAP_BUCKETS);
    bucket
}

/// Compile-time proof that every class fits a bitmap bucket.
pub(crate) const BITMAP_CLASS: [u8; crate::CLASS_COUNT] = {
    let mut table = [0; crate::CLASS_COUNT];
    let mut class = 0;
    while class < table.len() {
        let slots = crate::class_page_bytes(class) / crate::class_stride(class);
        table[class] = bitmap_bucket(slots) as u8;
        class += 1;
    }
    table
};

#[repr(C, align(4096))]
struct Boot([u8; BOOT_BYTES]);

struct Lists {
    started: bool,
    next: *mut u8,
    left: usize,
    nodes: *mut Node,
    heaps: *mut ThreadHeap,
    large: *mut LargeDesc,
    bitmaps: [*mut u8; BITMAP_BUCKETS],
}

pub struct Arena {
    lock: Lock,
    lists: UnsafeCell<Lists>,
    boot: UnsafeCell<Boot>,
    /// All zero bytes, so that a static domain takes no room in the program file.
    reserve: UnsafeCell<MaybeUninit<[LargeDesc; RESERVED]>>,
    /// One bit for each used descriptor of `reserve`.
    reserve_used: AtomicU32,
    bytes: AtomicUsize,
    #[cfg(not(feature = "hardened"))]
    live_groups: AtomicUsize,
}

/// Takes the first object of an intrusive list.
macro_rules! pop {
    ($lists:expr, $list:ident, $link:expr) => {{
        let first = (*$lists).$list;
        if !first.is_null() {
            (*$lists).$list = $link(first).read();
        }
        first
    }};
}

impl Arena {
    pub const fn new() -> Self {
        Self {
            lock: Lock::new(),
            lists: UnsafeCell::new(Lists {
                started: false,
                next: null_mut(),
                left: 0,
                nodes: null_mut(),
                heaps: null_mut(),
                large: null_mut(),
                bitmaps: [null_mut(); BITMAP_BUCKETS],
            }),
            boot: UnsafeCell::new(Boot([0; BOOT_BYTES])),
            reserve: UnsafeCell::new(MaybeUninit::zeroed()),
            reserve_used: AtomicU32::new(0),
            bytes: AtomicUsize::new(0),
            #[cfg(not(feature = "hardened"))]
            live_groups: AtomicUsize::new(0),
        }
    }

    /// Bytes from the operating system.
    pub fn bytes(&self) -> usize {
        self.bytes.load(Ordering::Relaxed)
    }

    /// Zeroed memory, or null.
    fn fresh(&self, os: &impl Os, bytes: usize, align: usize) -> *mut u8 {
        let lists = self.lists.get();
        // SAFETY: the lock protects the lists. The boot area is only used through `next`.
        let carve = || unsafe {
            if !(*lists).started {
                (*lists).started = true;
                (*lists).next = self.boot.get().cast();
                (*lists).left = BOOT_BYTES;
            }
            let padding = (*lists).next.addr().wrapping_neg() & (align - 1);
            if padding + bytes > (*lists).left {
                return null_mut();
            }
            let object = (*lists).next.add(padding);
            (*lists).next = object.add(bytes);
            (*lists).left -= padding + bytes;
            object
        };
        let object = self.lock.with(os, carve);
        if !object.is_null() {
            return object;
        }

        let Some(platform) = os.platform() else {
            return null_mut();
        };
        let size = platform.page_size.max(CHUNK_BYTES);
        let Some(chunk) = os.reserve(size, platform.page_size) else {
            return null_mut();
        };
        // SAFETY: the chunk is new and has `size` bytes.
        unsafe {
            if platform.commit_step != 0 && !os.commit(chunk.start, size) {
                os.release(chunk);
                return null_mut();
            }
            let mut unused = None;
            let object = self.lock.with(os, || {
                let existing = carve();
                if !existing.is_null() {
                    unused = Some(chunk);
                    return existing;
                }
                (*lists).next = chunk.start.as_ptr();
                (*lists).left = size;
                self.bytes.fetch_add(size, Ordering::Relaxed);
                carve()
            });
            if let Some(unused) = unused {
                os.release(unused);
            }
            object
        }
    }

    /// A zeroed node, or null.
    pub fn node(&self, os: &impl Os) -> *mut Node {
        let lists = self.lists.get();
        // SAFETY: the list holds unused nodes, linked through their first word.
        unsafe {
            let node = self.lock.with(os, || {
                pop!(lists, nodes, |n: *mut Node| n.cast::<*mut Node>())
            });
            if !node.is_null() {
                node.cast::<*mut Node>().write(null_mut());
                return node;
            }
        }
        self.fresh(os, size_of::<Node>(), align_of::<Node>()).cast()
    }

    /// # Safety
    ///
    /// `node` came from [`node`](Self::node) and was never in the map.
    pub unsafe fn recycle_node(&self, os: &impl Os, node: *mut Node) {
        let lists = self.lists.get();
        self.lock.with(os, || unsafe {
            node.cast::<*mut Node>().write((*lists).nodes);
            (*lists).nodes = node;
        });
    }

    /// Memory for a heap, or null.
    pub fn heap(&self, os: &impl Os) -> *mut ThreadHeap {
        let lists = self.lists.get();
        // SAFETY: the list holds unused heaps.
        let heap = self.lock.with(os, || unsafe {
            pop!(lists, heaps, |h: *mut ThreadHeap| &raw const (*h).next)
        });
        if !heap.is_null() {
            return heap;
        }
        self.fresh(os, size_of::<ThreadHeap>(), align_of::<ThreadHeap>())
            .cast()
    }

    /// # Safety
    ///
    /// `heap` came from [`heap`](Self::heap), and nothing uses it.
    pub unsafe fn recycle_heap(&self, os: &impl Os, heap: *mut ThreadHeap) {
        let lists = self.lists.get();
        self.lock.with(os, || unsafe {
            (*heap).next = (*lists).heaps;
            (*lists).heaps = heap;
        });
    }

    /// Memory for a descriptor, or null.
    pub fn large(&self, os: &impl Os) -> *mut LargeDesc {
        let lists = self.lists.get();
        // SAFETY: the list holds unused descriptors.
        let large = self.lock.with(os, || unsafe {
            pop!(lists, large, |l: *mut LargeDesc| &raw const (*l).next)
        });
        if !large.is_null() {
            return large;
        }
        let large: *mut LargeDesc = self
            .fresh(os, size_of::<LargeDesc>(), align_of::<LargeDesc>())
            .cast();
        if large.is_null() {
            self.reserved()
        } else {
            large
        }
    }

    fn reserved(&self) -> *mut LargeDesc {
        let mut used = self.reserve_used.load(Ordering::Relaxed);
        while used != u32::MAX {
            let index = used.trailing_ones();
            match self.reserve_used.compare_exchange_weak(
                used,
                used | (1 << index),
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                // SAFETY: the index is below `RESERVED`.
                Ok(_) => {
                    return unsafe { self.reserve.get().cast::<LargeDesc>().add(index as usize) };
                }
                Err(seen) => used = seen,
            }
        }
        null_mut()
    }

    /// # Safety
    ///
    /// `large` came from [`large`](Self::large), and nothing uses it.
    pub unsafe fn recycle_large(&self, os: &impl Os, large: *mut LargeDesc) {
        let first = self.reserve.get().addr();
        let offset = large.addr().wrapping_sub(first);
        if offset < RESERVED * size_of::<LargeDesc>() {
            let bit = 1 << (offset / size_of::<LargeDesc>());
            self.reserve_used.fetch_and(!bit, Ordering::Release);
            return;
        }
        let lists = self.lists.get();
        self.lock.with(os, || unsafe {
            (*large).next = (*lists).large;
            (*lists).large = large;
        });
    }

    /// Claim one group before mapping it. Its piece count fits in the same
    /// single-word bucket as the smallest page bitmaps.
    #[cfg(not(feature = "hardened"))]
    pub fn group(&self, os: &impl Os) -> Option<NonNull<AtomicU64>> {
        let limit = os.group_limit();
        if limit == 0 {
            return None;
        }
        #[allow(deprecated, reason = "Rust 1.85 predates AtomicUsize::try_update")]
        self.live_groups
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                (n < limit).then_some(n + 1)
            })
            .ok()?;
        let group = NonNull::new(self.bitmap(os, 0));
        if group.is_none() {
            self.live_groups.fetch_sub(1, Ordering::Relaxed);
        }
        group
    }

    /// # Safety
    ///
    /// The group came from this arena and has no remaining pieces.
    #[cfg(not(feature = "hardened"))]
    pub unsafe fn recycle_group(&self, os: &impl Os, group: NonNull<AtomicU64>) {
        unsafe { self.recycle_bitmap(os, group.as_ptr(), 0) };
        self.live_groups.fetch_sub(1, Ordering::Relaxed);
    }

    /// Zeroed page bitmap of `1 << bucket` `AtomicU64` words, or null.
    pub fn bitmap(&self, os: &impl Os, bucket: usize) -> *mut AtomicU64 {
        if bucket >= BITMAP_BUCKETS {
            os.fatal();
        }
        let lists = self.lists.get();
        let reused = self.lock.with(os, || unsafe {
            let first = (*lists).bitmaps[bucket];
            if !first.is_null() {
                (*lists).bitmaps[bucket] = first.cast::<*mut u8>().read();
            }
            first
        });
        if !reused.is_null() {
            // SAFETY: recycled bitmaps belong to empty pages (all bits zero), except the
            // intrusive link stored in word 0 while sitting in `bitmaps[bucket]`.
            unsafe { reused.cast::<u64>().write(0) };
            return reused.cast();
        }
        let words = 1usize << bucket;
        let bytes = words * size_of::<AtomicU64>();
        let alignment = if cfg!(feature = "hardened") {
            align_of::<AtomicU64>()
        } else {
            128
        };
        self.fresh(os, bytes.max(alignment), alignment).cast()
    }

    /// Recycles an all-zero page bitmap of `1 << bucket` words.
    ///
    /// # Safety
    ///
    /// `bitmap` came from [`bitmap`](Self::bitmap) with the same `bucket`, nothing uses it,
    /// and all of its bits are currently zero.
    pub unsafe fn recycle_bitmap(&self, os: &impl Os, bitmap: *mut AtomicU64, bucket: usize) {
        if bucket >= BITMAP_BUCKETS {
            os.fatal();
        }
        let lists = self.lists.get();
        self.lock.with(os, || unsafe {
            bitmap.cast::<*mut u8>().write((*lists).bitmaps[bucket]);
            (*lists).bitmaps[bucket] = bitmap.cast();
        });
    }
}

const _: () = assert!(RESERVED == u32::BITS as usize);
