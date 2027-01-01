//! Segments of 64 KiB grains. Sparse segments have 63 data grains and
//! dense segments have 32, so one dense run can fill a whole huge page.
//!
//! The first grain holds the header and the descriptors of the pages that start
//! in the other grains. Nothing there is found through the address of a block
//! alone: the radix map says first that the address belongs to a page.

use crate::os::{Os, Purged, Reservation};
use crate::page::PageDesc;
use crate::sync::Lock;
use core::cell::UnsafeCell;
use core::ptr::null_mut;

pub const SEGMENT_BYTES: usize = 4 << 20;
pub const GRAIN_BYTES: usize = 64 << 10;
/// Distance between two descriptors.
pub const DESC_STRIDE: usize = 512;
const GRAINS: usize = SEGMENT_BYTES / GRAIN_BYTES;
/// Keep the directory separate from the entire dense payload.
pub const DENSE_BYTES: usize = 2 << 20;
const fn data_grains(dense: bool) -> u64 {
    if dense {
        ((1u64 << (DENSE_BYTES / GRAIN_BYTES)) - 1) << 1
    } else {
        !1
    }
}
/// Segments that one search looks at.
const SEARCH: u32 = 64;
/// Bytes of the first grain that are in use for the segment header and page descriptors.
pub const DIRECTORY_BYTES: usize = GRAINS * DESC_STRIDE;
/// Guard band size on each flank of the directory when `page_size <= 16 KiB`.
pub const BILATERAL_GUARD_BYTES: usize = (GRAIN_BYTES - DIRECTORY_BYTES) / 2;

/// Layout of grain 0 (64 KiB) for a given OS page size.
///
/// - `page_size <= 16 KiB` (4 KiB Linux/Windows, 16 KiB macOS): bilateral guards
///   `[0, 16 KiB)` + directory `[16 KiB, 48 KiB)` + `[48 KiB, 64 KiB)` (0 lost data grains).
/// - `page_size == 32 KiB`: directory `[0, 32 KiB)` + trailing guard `[32 KiB, 64 KiB)`.
/// - `page_size >= 64 KiB`: directory `[0, GRAIN_BYTES)`, no guards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrainZeroLayout {
    pub leading_guard: usize,
    pub dir_offset: usize,
    pub dir_commit: usize,
    pub trailing_guard_offset: usize,
    pub trailing_guard: usize,
}

impl GrainZeroLayout {
    pub const fn for_page_size(page_size: usize) -> Self {
        if page_size <= BILATERAL_GUARD_BYTES {
            Self {
                leading_guard: BILATERAL_GUARD_BYTES,
                dir_offset: BILATERAL_GUARD_BYTES,
                dir_commit: DIRECTORY_BYTES,
                trailing_guard_offset: BILATERAL_GUARD_BYTES + DIRECTORY_BYTES,
                trailing_guard: GRAIN_BYTES - (BILATERAL_GUARD_BYTES + DIRECTORY_BYTES),
            }
        } else if page_size < GRAIN_BYTES {
            let dir_commit = crate::domain::round_up(DIRECTORY_BYTES, page_size);
            Self {
                leading_guard: 0,
                dir_offset: 0,
                dir_commit,
                trailing_guard_offset: dir_commit,
                trailing_guard: GRAIN_BYTES - dir_commit,
            }
        } else {
            Self {
                leading_guard: 0,
                dir_offset: 0,
                dir_commit: GRAIN_BYTES,
                trailing_guard_offset: GRAIN_BYTES,
                trailing_guard: 0,
            }
        }
    }
}

/// Header of a segment. The lock of [`Segments`] protects the lists and grain maps.
#[repr(C, align(128))]
pub struct Segment {
    reservation: Reservation,
    /// Immutable from initialization until the reservation is released.
    pub(crate) dense: bool,
    /// Neighbors in the list for this policy. Segments with free grains come first.
    next: *mut Segment,
    prev: *mut Segment,
    /// Grains without a page.
    free: u64,
    /// Grains that can hold something other than zero.
    dirty: u64,
    /// Grains that need [`OsVm::reuse`](crate::os::OsVm::reuse).
    purged: u64,
    /// First grain of the page that holds each grain, or zero.
    pub(crate) starts: [u8; GRAINS],
    /// Time of the last purge of each grain, in milliseconds, or zero.
    purged_at: [u32; GRAINS],
}

const _: () = assert!(size_of::<Segment>() <= DESC_STRIDE && DIRECTORY_BYTES <= GRAIN_BYTES);

/// Grains for one page.
pub struct Span {
    pub segment: *mut Segment,
    pub first: u32,
    pub grains: u32,
    /// The grains were never used, or their memory was returned.
    pub zeroed: bool,
    pub needs_reuse: bool,
    /// Time of the last purge, or zero.
    pub purged_at: u32,
}

/// Result of [`Segments::give`].
pub enum Given {
    /// The grains wait for the next page.
    Kept,
    /// The segment has no page left. The caller must release it.
    Release(Reservation),
    /// Nothing happened. The memory of the grains must be purged before they go back.
    PurgeFirst,
}

struct List {
    first: *mut Segment,
    last: *mut Segment,
    count: usize,
    /// Segments without a page.
    unused: usize,
}

pub struct Segments {
    lock: Lock,
    // Keep sparse and dense streams separate without extending bounded searches.
    lists: [UnsafeCell<List>; 2],
}

fn mask(first: u32, grains: u32) -> u64 {
    ((1 << grains) - 1) << first
}

impl Segment {
    /// Descriptor of the page that starts at `grain`.
    pub unsafe fn desc(segment: *mut Segment, grain: u32) -> *mut PageDesc {
        unsafe {
            segment
                .cast::<u8>()
                .add(grain as usize * DESC_STRIDE)
                .cast()
        }
    }

    /// First byte of `grain`.
    pub unsafe fn grain(segment: *mut Segment, grain: u32) -> *mut u8 {
        unsafe {
            (*segment)
                .reservation
                .start
                .as_ptr()
                .add(grain as usize * GRAIN_BYTES)
        }
    }

    /// Writes the header of a new segment at `reservation.start + dir_offset`.
    ///
    /// # Safety
    ///
    /// The reservation is new, `dir_offset` is aligned to `align_of::<Segment>()`, and
    /// `[dir_offset, dir_offset + DIRECTORY_BYTES)` is committed.
    pub unsafe fn init(reservation: Reservation, dir_offset: usize, dense: bool) -> *mut Segment {
        let segment = unsafe { reservation.start.as_ptr().add(dir_offset).cast::<Segment>() };
        unsafe {
            segment.write(Segment {
                reservation,
                dense,
                next: null_mut(),
                prev: null_mut(),
                free: data_grains(dense),
                dirty: 0,
                purged: 0,
                starts: [0; GRAINS],
                purged_at: [0; GRAINS],
            });
        }
        segment
    }
}

impl List {
    unsafe fn unlink(&mut self, segment: *mut Segment) {
        unsafe {
            let (next, prev) = ((*segment).next, (*segment).prev);
            if prev.is_null() {
                self.first = next
            } else {
                (*prev).next = next
            }
            if next.is_null() {
                self.last = prev
            } else {
                (*next).prev = prev
            }
            self.count -= 1;
        }
    }

    unsafe fn push_first(&mut self, segment: *mut Segment) {
        unsafe {
            (*segment).prev = null_mut();
            (*segment).next = self.first;
            if self.first.is_null() {
                self.last = segment
            } else {
                (*self.first).prev = segment
            }
            self.first = segment;
            self.count += 1;
        }
    }

    unsafe fn push_last(&mut self, segment: *mut Segment) {
        unsafe {
            (*segment).next = null_mut();
            (*segment).prev = self.last;
            if self.last.is_null() {
                self.first = segment
            } else {
                (*self.last).next = segment
            }
            self.last = segment;
            self.count += 1;
        }
    }
}

impl Segments {
    pub const fn new() -> Self {
        Self {
            lock: Lock::new(),
            lists: [const {
                UnsafeCell::new(List {
                    first: null_mut(),
                    last: null_mut(),
                    count: 0,
                    unused: 0,
                })
            }; 2],
        }
    }

    /// Segments, and how many of them have no page.
    pub fn count(&self, os: &impl Os) -> (usize, usize) {
        self.lock.with(os, || unsafe {
            let [a, b] = self.lists.each_ref().map(|list| &*list.get());
            (a.count + b.count, a.unused + b.unused)
        })
    }

    /// Adds a segment without pages.
    ///
    /// # Safety
    ///
    /// `segment` comes from [`Segment::init`] and is in no list.
    pub unsafe fn add(&self, os: &impl Os, segment: *mut Segment) {
        self.lock.with(os, || unsafe {
            let list = self.lists[(*segment).dense as usize].get();
            (*list).push_first(segment);
            (*list).unused += 1;
        });
    }

    /// Takes neighboring grains for one page. Never asks the operating system.
    pub fn take(&self, os: &impl Os, grains: u32, dense: bool) -> Option<Span> {
        let list = self.lists[dense as usize].get();
        self.lock.with(os, || unsafe {
            let mut segment = (*list).first;
            for _ in 0..SEARCH {
                if segment.is_null() || (*segment).free == 0 {
                    return None;
                }
                let free = (*segment).free;
                // Single grains come from the low end and groups of four from the high end, so
                // that both keep fitting.
                let first = if grains == 1 {
                    free.trailing_zeros()
                } else {
                    let runs = free & (free >> 1) & (free >> 2) & (free >> 3);
                    if runs == 0 {
                        segment = (*segment).next;
                        continue;
                    }
                    63 - runs.leading_zeros()
                };
                let mask = mask(first, grains);
                if free == data_grains(dense) {
                    (*list).unused -= 1;
                }
                (*segment).free &= !mask;
                let span = Span {
                    segment,
                    first,
                    grains,
                    zeroed: (*segment).dirty & mask == 0,
                    needs_reuse: (*segment).purged & mask != 0,
                    purged_at: (*segment).purged_at[first as usize & (GRAINS - 1)],
                };
                (*segment).dirty |= mask;
                (*segment).purged &= !mask;
                for grain in first..first + grains {
                    (*segment).starts[grain as usize & (GRAINS - 1)] = first as u8;
                }
                if (*segment).free == 0 {
                    (*list).unlink(segment);
                    (*list).push_last(segment);
                }
                return Some(span);
            }
            None
        })
    }

    /// Gives the grains of a page back.
    ///
    /// Without `purged`, this only succeeds if the segment leaves the list, because then the purge
    /// would be a wasted call.
    ///
    /// # Safety
    ///
    /// The grains came from [`take`](Self::take), and nothing uses them.
    pub unsafe fn give(
        &self,
        os: &impl Os,
        (segment, first, grains): (*mut Segment, u32, u32),
        purged: Option<Purged>,
        now: u32,
        keep: usize,
    ) -> Given {
        self.lock.with(os, || unsafe {
            let list = self.lists[(*segment).dense as usize].get();
            let mask = mask(first, grains);
            // The retention budget is shared between both lists.
            let all = data_grains((*segment).dense);
            let leaves = (*segment).free | mask == all
                && self.lists.iter().map(|l| (*l.get()).unused).sum::<usize>() >= keep;
            if leaves {
                (*list).unlink(segment);
                return Given::Release((*segment).reservation);
            }
            match purged {
                None => return Given::PurgeFirst,
                Some(Purged::Unknown) => {}
                Some(Purged::NeedsReuse) => (*segment).purged |= mask,
                Some(Purged::Zero) => (*segment).dirty &= !mask,
            }
            for grain in first..first + grains {
                (*segment).starts[grain as usize & (GRAINS - 1)] = 0;
                (*segment).purged_at[grain as usize & (GRAINS - 1)] = now.max(1);
            }
            if (*segment).free == 0 {
                (*list).unlink(segment);
                (*list).push_first(segment);
            }
            (*segment).free |= mask;
            (*list).unused += ((*segment).free == all) as usize;
            Given::Kept
        })
    }

    /// Takes one segment without pages out. The caller must release it.
    pub fn take_unused(&self, os: &impl Os) -> Option<Reservation> {
        self.lock.with(os, || unsafe {
            let list = self
                .lists
                .iter()
                .map(UnsafeCell::get)
                .find(|list| (**list).unused != 0)?;
            let mut segment = (*list).first;
            while !segment.is_null() {
                if (*segment).free == data_grains((*segment).dense) {
                    (*list).unlink(segment);
                    (*list).unused -= 1;
                    return Some((*segment).reservation);
                }
                segment = (*segment).next;
            }
            None
        })
    }

    /// Calls `visit` for every page.
    ///
    /// # Safety
    ///
    /// No other thread may use the domain during the call.
    pub unsafe fn for_each_page(&self, mut visit: impl FnMut(*mut PageDesc)) {
        unsafe {
            for list in &self.lists {
                let mut segment = (*list.get()).first;
                while !segment.is_null() {
                    for (grain, start) in (*segment).starts.iter().enumerate() {
                        if grain != 0 && *start as usize == grain {
                            visit(Segment::desc(segment, grain as u32));
                        }
                    }
                    segment = (*segment).next;
                }
            }
        }
    }
}
