//! A deterministic operating system with checks and faults.

#![allow(dead_code)]

use forge_alloc_core::os::{
    Entropy, EntropyQuality, GuardError, OsPlatform, OsVm, Platform, Purged, Reservation,
};
use std::alloc::{Layout, System};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::ptr::NonNull;
use std::rc::Rc;

/// Miri runs a thousand times slower, so the tests look at fewer bytes there.
pub const STRIDE: usize = if cfg!(miri) { 61 } else { 1 };

/// What [`OsVm::purge`] does to a range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PurgeStyle {
    /// Linux with `MADV_FREE`.
    Lazy,
    /// macOS.
    Reusable,
    /// Windows.
    Decommit,
}

#[derive(Clone, Copy, Debug)]
pub struct Machine {
    pub page_size: usize,
    /// Zero, or the size of one commit.
    pub commit_step: usize,
    pub purge: PurgeStyle,
    /// Number of separated groups allowed before switching to batches.
    pub group_limit: usize,
    /// Reservations can shrink, and `remap` works.
    pub flexible: bool,
    /// Aligned reservations keep a margin in front.
    pub margin: bool,
    pub processors: usize,
    pub compact_heaps: bool,
}

pub const LINUX: Machine = Machine {
    page_size: 4096,
    commit_step: 0,
    purge: PurgeStyle::Lazy,
    group_limit: 8192,
    flexible: true,
    margin: false,
    processors: 4,
    compact_heaps: true,
};
pub const LINUX_32K: Machine = Machine {
    page_size: 32768,
    ..LINUX
};
pub const LINUX_64K: Machine = Machine {
    page_size: 65536,
    ..LINUX
};
pub const MACOS: Machine = Machine {
    page_size: 16384,
    purge: PurgeStyle::Reusable,
    group_limit: 0,
    processors: 14,
    compact_heaps: false,
    ..LINUX
};
pub const WINDOWS: Machine = Machine {
    commit_step: 65536,
    purge: PurgeStyle::Decommit,
    group_limit: 0,
    flexible: false,
    margin: true,
    compact_heaps: false,
    ..LINUX
};
/// Commits each page alone, to fail in as many places as possible.
pub const STRICT: Machine = Machine {
    commit_step: 4096,
    flexible: true,
    ..WINDOWS
};
pub const HUGE_PAGES: Machine = Machine {
    page_size: 2 << 20,
    ..LINUX
};

/// Which calls fail. Calls that can fail count from zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fault {
    Never,
    Once(usize),
    From(usize),
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Access {
    Reserved,
    Committed,
    Guarded,
    Purged,
    Gone,
}

// One system allocation can back several independently releasable mappings.
struct Backing {
    memory: NonNull<u8>,
    layout: Layout,
}

impl Drop for Backing {
    fn drop(&mut self) {
        unsafe { std::alloc::GlobalAlloc::dealloc(&System, self.memory.as_ptr(), self.layout) };
    }
}

struct Mapping {
    _backing: Rc<Backing>,
    memory: NonNull<u8>,
    // Maximum size after an in-place remap, excluding any neighboring pieces.
    room: usize,
    size: usize,
    pages: Vec<Access>,
    /// Pages watched for untouched-sentinel verification before `release` or `trim`.
    untouched: Vec<(usize, u8)>,
}

pub struct Sim {
    machine: Machine,
    mappings: RefCell<BTreeMap<usize, Mapping>>,
    pub fault: Cell<Fault>,
    pub calls: Cell<usize>,
    /// Bytes mapped by group and batch refills, including discarded pieces.
    pub refilled: Cell<usize>,
    pub faults: Cell<usize>,
    pub clock: Cell<u64>,
    pub purges: Cell<usize>,
    pub guards: Cell<usize>,
    pub entropy_quality: Cell<EntropyQuality>,
    entropy_seq: Cell<u64>,
}

/// Room behind a mapping, so that some can grow in place.
const SLACK: usize = 128 << 10;

impl Sim {
    pub fn new(machine: Machine) -> Self {
        Self {
            machine,
            mappings: RefCell::default(),
            fault: Cell::new(Fault::Never),
            calls: Cell::new(0),
            refilled: Cell::new(0),
            faults: Cell::new(0),
            clock: Cell::new(1000),
            purges: Cell::new(0),
            guards: Cell::new(0),
            entropy_quality: Cell::new(EntropyQuality::Os),
            entropy_seq: Cell::new(0),
        }
    }

    pub fn mapped(&self) -> usize {
        self.mappings
            .borrow()
            .values()
            .map(|mapping| mapping.size)
            .sum()
    }

    pub fn advance(&self, ms: u64) {
        self.clock.set(self.clock.get() + ms);
    }

    fn fails(&self) -> bool {
        let call = self.calls.get();
        self.calls.set(call + 1);
        let fails = match self.fault.get() {
            Fault::Never => false,
            Fault::Once(at) => call == at,
            Fault::From(at) => call >= at,
        };
        self.faults.set(self.faults.get() + fails as usize);
        fails
    }

    fn map(&self, size: usize, align: usize) -> Reservation {
        self.map_pieces(size, align, 1)
    }

    fn map_pieces(&self, size: usize, align: usize, pieces: usize) -> Reservation {
        let page = self.machine.page_size;
        assert!(size != 0 && size.is_multiple_of(page) && align.is_multiple_of(page));
        let before = if self.machine.margin && align > page {
            align
        } else {
            0
        };
        let size = before + size;
        let slack = if pieces == 1 { SLACK } else { 0 };
        let layout = Layout::from_size_align(size + slack, align).unwrap();
        // Not the global allocator: a test can replace that one.
        let memory =
            NonNull::new(unsafe { std::alloc::GlobalAlloc::alloc_zeroed(&System, layout) })
                .unwrap();
        let backing = Rc::new(Backing { memory, layout });
        let access = if self.machine.commit_step == 0 {
            Access::Committed
        } else {
            Access::Reserved
        };
        let piece = size / pieces;
        let mut mappings = self.mappings.borrow_mut();
        for offset in (0..size).step_by(piece) {
            let start = unsafe { memory.add(offset) };
            let old = mappings.insert(
                start.addr().get(),
                Mapping {
                    _backing: backing.clone(),
                    memory: start,
                    room: piece + slack,
                    size: piece,
                    pages: vec![access; piece / page],
                    untouched: Vec::new(),
                },
            );
            assert!(old.is_none());
        }
        Reservation {
            base: memory,
            size,
            start: unsafe { memory.add(before) },
        }
    }

    /// Runs `body` with the mapping of a range and the numbers of its pages.
    fn range<R>(
        &self,
        start: usize,
        bytes: usize,
        body: impl FnOnce(&mut Mapping, std::ops::Range<usize>) -> R,
    ) -> R {
        let mut mappings = self.mappings.borrow_mut();
        let (base, mapping) = mappings
            .range_mut(..=start)
            .next_back()
            .expect("no mapping");
        let offset = start - base;
        assert!(
            offset + bytes <= mapping.size,
            "the range leaves its mapping"
        );
        let page = self.machine.page_size;
        body(mapping, offset / page..(offset + bytes).div_ceil(page))
    }

    /// Checks that a block is in memory that the engine may use.
    pub fn assert_usable(&self, block: *mut u8, bytes: usize) {
        self.range(block.addr(), bytes, |mapping, pages| {
            for page in pages {
                assert_eq!(mapping.pages[page], Access::Committed, "block at {block:p}");
            }
        });
    }

    /// Checks that every page in `[start, start + bytes)` is guarded (`Access::Guarded`).
    pub fn assert_guarded(&self, start: usize, bytes: usize) {
        self.range(start, bytes, |mapping, pages| {
            for page in pages {
                assert_eq!(
                    mapping.pages[page],
                    Access::Guarded,
                    "expected guarded page {page} at {start:#x}"
                );
            }
        });
    }

    /// Marks the first byte of every page in `[start, start + bytes)` with a sentinel value and
    /// asserts on `release` / `trim` that the allocator never overwrote (faulted in / scrubbed)
    /// those pages before unmapping them.
    pub fn watch_untouched(&self, start: *mut u8, bytes: usize) {
        let page = self.machine.page_size;
        let sentinel = 0xA7u8;
        self.range(start.addr(), bytes, |mapping, pages| {
            for number in pages {
                assert_eq!(mapping.pages[number], Access::Committed);
                unsafe {
                    mapping.memory.add(number * page).as_ptr().write(sentinel);
                }
                mapping.untouched.push((number, sentinel));
            }
        });
    }

    fn verify_untouched(&self, mapping: &mut Mapping, range: std::ops::Range<usize>, op: &str) {
        let page = self.machine.page_size;
        mapping.untouched.retain(|&(number, sentinel)| {
            if range.contains(&number) {
                let got = unsafe { mapping.memory.add(number * page).as_ptr().read() };
                assert_eq!(
                    got, sentinel,
                    "untouched sparse page {number} was modified before {op} (got {got:#x}, expected {sentinel:#x})"
                );
                false
            } else {
                true
            }
        });
    }

    fn fill(&self, mapping: &Mapping, page: usize, value: u8) {
        let size = self.machine.page_size;
        unsafe {
            mapping
                .memory
                .add(page * size)
                .as_ptr()
                .write_bytes(value, size)
        };
    }
}

unsafe impl OsVm for Sim {
    fn reserve(&self, size: usize, align: usize) -> Option<Reservation> {
        (!self.fails()).then(|| self.map(size, align))
    }

    fn group_limit(&self) -> usize {
        self.machine.group_limit
    }

    fn reserve_group(&self, total: usize, block: usize) -> Option<NonNull<u8>> {
        if self.machine.group_limit == 0 || self.fails() {
            return None;
        }
        assert!(total.is_power_of_two() && total.is_multiple_of(block));
        assert!(block.is_multiple_of(self.machine.page_size));
        self.refilled.set(self.refilled.get() + total);
        Some(
            self.map_pieces(total, self.machine.page_size, total / block)
                .start,
        )
    }

    fn reserve_batch(&self, total: usize, block: usize) -> Option<NonNull<u8>> {
        if self.machine.group_limit == 0 || self.fails() {
            return None;
        }
        assert!(total.is_multiple_of(block) && total >= 2 << 20);
        self.refilled.set(self.refilled.get() + total);
        Some(
            self.map_pieces(total, self.machine.page_size, total / block)
                .start,
        )
    }

    unsafe fn release(&self, reservation: Reservation) {
        let base = reservation.base.addr().get();
        let mut mapping = self
            .mappings
            .borrow_mut()
            .remove(&base)
            .expect("release of no mapping");
        assert_eq!(mapping.size, reservation.size);
        let page_count = mapping.pages.len();
        self.verify_untouched(&mut mapping, 0..page_count, "release");
    }

    unsafe fn commit(&self, start: NonNull<u8>, bytes: usize) -> bool {
        assert_ne!(self.machine.commit_step, 0);
        let page = self.machine.page_size;
        assert!(start.addr().get().is_multiple_of(page) && bytes.is_multiple_of(page));
        if self.fails() {
            return false;
        }
        self.range(start.addr().get(), bytes, |mapping, pages| {
            for number in pages {
                if mapping.pages[number] == Access::Reserved {
                    let memory = unsafe {
                        std::slice::from_raw_parts(mapping.memory.add(number * page).as_ptr(), page)
                    };
                    assert!(
                        memory.iter().step_by(STRIDE).all(|byte| *byte == 0),
                        "write before commit"
                    );
                    mapping.pages[number] = Access::Committed;
                }
                assert_eq!(mapping.pages[number], Access::Committed);
            }
        });
        true
    }

    unsafe fn guard(&self, start: NonNull<u8>, bytes: usize) -> Result<(), GuardError> {
        let page = self.machine.page_size;
        assert!(bytes != 0 && start.addr().get().is_multiple_of(page) && bytes.is_multiple_of(page));
        if self.fails() {
            return Err(GuardError);
        }
        self.guards.set(self.guards.get() + 1);
        self.range(start.addr().get(), bytes, |mapping, pages| {
            for number in pages {
                if self.machine.commit_step == 0 {
                    assert_eq!(
                        mapping.pages[number],
                        Access::Committed,
                        "unexpected page state before guard"
                    );
                } else {
                    assert!(
                        matches!(mapping.pages[number], Access::Reserved | Access::Committed),
                        "unexpected page state {:?} before guard",
                        mapping.pages[number]
                    );
                    if mapping.pages[number] == Access::Committed {
                        self.fill(mapping, number, 0);
                    }
                }
                mapping.pages[number] = Access::Guarded;
            }
        });
        Ok(())
    }

    unsafe fn purge(&self, start: NonNull<u8>, bytes: usize, strong: bool) -> Purged {
        self.purges.set(self.purges.get() + 1);
        self.range(start.addr().get(), bytes, |mapping, pages| {
            let (value, access, result) = match self.machine.purge {
                PurgeStyle::Lazy if strong => (0, Access::Committed, Purged::Zero),
                PurgeStyle::Lazy => (0xDD, Access::Committed, Purged::Unknown),
                PurgeStyle::Reusable => (0xDD, Access::Purged, Purged::NeedsReuse),
                PurgeStyle::Decommit if strong => (0, Access::Reserved, Purged::Zero),
                PurgeStyle::Decommit => (0xDD, Access::Committed, Purged::Unknown),
            };
            for page in pages {
                if self.machine.purge == PurgeStyle::Decommit && strong {
                    assert!(
                        matches!(mapping.pages[page], Access::Committed | Access::Reserved),
                        "purge of unmapped memory"
                    );
                } else {
                    assert_eq!(
                        mapping.pages[page],
                        Access::Committed,
                        "purge of unused memory"
                    );
                }
                self.fill(mapping, page, value);
                mapping.pages[page] = access;
            }
            result
        })
    }

    unsafe fn reuse(&self, start: NonNull<u8>, bytes: usize) {
        self.range(start.addr().get(), bytes, |mapping, pages| {
            for page in pages {
                if mapping.pages[page] == Access::Purged {
                    mapping.pages[page] = Access::Committed;
                }
            }
        });
    }

    unsafe fn trim(&self, reservation: Reservation, keep: usize) -> Reservation {
        let before = reservation.start.addr().get() - reservation.base.addr().get();
        let end = reservation.start.addr().get() + keep;
        self.range(end, reservation.size - before - keep, |mapping, pages| {
            let first = pages.start;
            self.verify_untouched(mapping, pages.clone(), "trim");
            for page in pages {
                let flexible = self.machine.flexible;
                self.fill(mapping, page, if flexible { 0xEE } else { 0 });
                mapping.pages[page] = if flexible {
                    Access::Gone
                } else {
                    Access::Reserved
                };
            }
            if !self.machine.flexible {
                return reservation;
            }
            mapping.pages.truncate(first);
            mapping.size = before + keep;
            Reservation {
                size: before + keep,
                ..reservation
            }
        })
    }

    unsafe fn remap(
        &self,
        reservation: Reservation,
        size: usize,
        may_move: bool,
    ) -> Option<Reservation> {
        assert_eq!(reservation.base, reservation.start);
        if !self.machine.flexible || self.fails() {
            return None;
        }
        let base = reservation.base.addr().get();
        let room = self.range(base, 1, |mapping, _| mapping.room);
        if size <= room && self.calls.get().is_multiple_of(2) {
            self.range(base, 1, |mapping, _| {
                let old = mapping.size;
                let added = unsafe { mapping.memory.add(old) };
                unsafe { added.as_ptr().write_bytes(0, size - old) };
                mapping
                    .pages
                    .resize(size / self.machine.page_size, Access::Committed);
                mapping.size = size;
            });
            return Some(Reservation {
                size,
                ..reservation
            });
        }
        if !may_move {
            return None;
        }
        let moved = self.map(size, self.machine.page_size);
        self.range(moved.base.addr().get(), size, |mapping, pages| {
            mapping.pages[pages].fill(Access::Committed);
        });
        unsafe {
            moved
                .start
                .as_ptr()
                .copy_from_nonoverlapping(reservation.start.as_ptr(), reservation.size);
            self.release(reservation);
        }
        Some(moved)
    }
}

unsafe impl OsPlatform for Sim {
    fn platform(&self) -> Option<Platform> {
        Some(Platform {
            page_size: self.machine.page_size,
            cache_line: 64,
            granularity: self.machine.page_size,
            processors: self.machine.processors,
            commit_step: self.machine.commit_step,
        })
    }

    fn prefer_compact_heaps(&self) -> bool {
        self.machine.compact_heaps
    }

    fn entropy(&self) -> Entropy {
        let seq = self.entropy_seq.get();
        self.entropy_seq.set(seq.wrapping_add(1));
        Entropy {
            value: 0x0123_4567_89ab_cdefu64
                .wrapping_add(seq.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
            quality: self.entropy_quality.get(),
        }
    }

    fn now_ms(&self) -> u64 {
        self.clock.get()
    }

    fn yield_now(&self) {
        panic!("one thread never waits for a lock");
    }

    fn fatal(&self) -> ! {
        panic!("the engine found a broken contract");
    }
}

/// SplitMix64.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A number in an inclusive range.
    pub fn within(&mut self, low: usize, high: usize) -> usize {
        low + (self.next() % (high - low + 1) as u64) as usize
    }

    pub fn chance(&mut self, percent: usize) -> bool {
        self.within(0, 99) < percent
    }
}
