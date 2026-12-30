//! What the engine needs from the machine.

use core::ptr::NonNull;

/// Facts about the machine, read once when a domain starts.
#[derive(Clone, Copy, Debug)]
pub struct Platform {
    /// Unit of protection and of memory return, a power of two.
    pub page_size: usize,
    /// Size of a cache line.
    pub cache_line: usize,
    /// Unit of address reservation.
    pub granularity: usize,
    /// Processors that this process can use.
    pub processors: usize,
    /// Smallest amount worth one [`OsVm::commit`], a power of two from `page_size` on.
    /// Zero means that a reservation is accessible from the start.
    pub commit_step: usize,
}

/// A range of addresses.
#[derive(Clone, Copy, Debug)]
pub struct Reservation {
    /// What [`OsVm::release`] needs.
    pub base: NonNull<u8>,
    /// Size from `base`.
    pub size: usize,
    /// First address with the requested alignment.
    pub start: NonNull<u8>,
}

/// State of a range after [`OsVm::purge`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purged {
    /// Accessible again at once, with unknown contents.
    Unknown,
    /// Accessible after [`OsVm::reuse`], with unknown contents.
    NeedsReuse,
    /// Must be committed again if `commit_step` is not zero. Reads as zero.
    Zero,
}

/// Error returned when [`OsVm::guard`] fails to make a range inaccessible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuardError;

/// Quality of the entropy source used to initialize page keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EntropyQuality {
    /// Provided by the operating system cryptographic source.
    Os = 1,
    /// Operating system source failed; fell back to weak local mixing.
    WeakFallback = 2,
}

/// Random bits together with the quality of the source that produced them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entropy {
    /// The 64 random bits.
    pub value: u64,
    /// Whether the bits came from the operating system or a weak fallback.
    pub quality: EntropyQuality,
}

/// Virtual memory.
///
/// # Safety
///
/// The engine trusts the results. Ranges must be disjoint, accessible after
/// [`commit`](OsVm::commit) and zeroed when they are new. No method may call an
/// allocator or unwind.
pub unsafe trait OsVm {
    /// Reserves `size` bytes at a multiple of `align`. Both are multiples of the page size.
    fn reserve(&self, size: usize, align: usize) -> Option<Reservation>;

    /// Reserves a naturally aligned segment for independently used pages.
    /// `size` is a power of two and a multiple of the system page size.
    /// Most of the address range can remain untouched.
    fn reserve_segment(&self, size: usize) -> Option<Reservation> {
        self.reserve(size, size)
    }

    /// Optional reservation for a run of densely allocated small pages.
    /// Reserve `grain` bytes for the directory followed by `size` data bytes.
    /// Both sizes are powers of two and multiples of the OS page size.
    /// The start only needs grain alignment. Return `None` to fall back
    /// to ordinary segments.
    fn reserve_dense_segment(&self, _size: usize, _grain: usize) -> Option<Reservation> {
        None
    }

    /// Maximum number of live separated groups per domain, including
    /// groups with pieces in the spare cache. Zero disables grouping.
    fn group_limit(&self) -> usize {
        0
    }

    /// Optionally reserve a contiguous group of zeroed, accessible blocks.
    /// Each piece is page-aligned and is an independent reservation
    /// with base equal to start, including for trim, remap and release.
    /// `total` is a power of two divisible by `block`. Both sizes are
    /// multiples of the OS page size.
    fn reserve_group(&self, _total: usize, _block: usize) -> Option<NonNull<u8>> {
        None
    }

    /// Optional fallback when no separated group slot is available. Like
    /// [`reserve_group`](Self::reserve_group), each zeroed, accessible piece
    /// can be released, trimmed or remapped independently. Only page alignment
    /// is required. `total` is a multiple of `block`, both whole pages.
    fn reserve_batch(&self, _total: usize, _block: usize) -> Option<NonNull<u8>> {
        None
    }

    /// Gives a whole reservation back.
    ///
    /// # Safety
    ///
    /// Nothing may use the range after the call.
    unsafe fn release(&self, reservation: Reservation);

    /// Makes a part of a reservation accessible. Keeps the contents of pages that already were.
    ///
    /// # Safety
    ///
    /// The range must consist of whole pages inside one reservation.
    unsafe fn commit(&self, start: NonNull<u8>, bytes: usize) -> bool;

    /// Marks a page-aligned range inside one reservation as inaccessible.
    ///
    /// On Unix this applies `PROT_NONE`; on Windows it ensures the range stays decommitted
    /// (`PAGE_NOACCESS`). Returns `Err(GuardError)` if the operating system refuses the protection.
    ///
    /// # Safety
    ///
    /// The range must consist of whole pages inside one reservation, and nothing may read or write
    /// it afterward.
    unsafe fn guard(&self, start: NonNull<u8>, bytes: usize) -> Result<(), GuardError>;

    /// Offers the memory of a committed range back and keeps the addresses.
    ///
    /// `strong` asks for memory to leave the process now and not only under pressure.
    ///
    /// # Safety
    ///
    /// The range must consist of whole pages inside one reservation, with contents that nothing
    /// needs. When `strong` is false or `commit_step` is zero, every page in the range must be
    /// committed.
    unsafe fn purge(&self, start: NonNull<u8>, bytes: usize, strong: bool) -> Purged;

    /// Announces new use of a range after [`Purged::NeedsReuse`].
    ///
    /// # Safety
    ///
    /// The range must be one that was purged.
    unsafe fn reuse(&self, start: NonNull<u8>, bytes: usize);

    /// Gives up the end of a reservation and returns what is left.
    ///
    /// `keep` counts from `start`. If the platform cannot split a reservation, it drops the memory
    /// and keeps the addresses. They need a new commit in that case.
    ///
    /// # Safety
    ///
    /// Nothing may use the end of the range after the call.
    unsafe fn trim(&self, reservation: Reservation, keep: usize) -> Reservation;

    /// Changes the size of a reservation without a copy.
    ///
    /// On failure, the reservation is unchanged. With `may_move`, the result can have another address.
    ///
    /// # Safety
    ///
    /// `base` and `start` must be equal, and the caller must be the only user of the range.
    unsafe fn remap(
        &self,
        reservation: Reservation,
        size: usize,
        may_move: bool,
    ) -> Option<Reservation>;
}

/// Everything else.
///
/// # Safety
///
/// No method may call an allocator or unwind.
pub unsafe trait OsPlatform {
    /// Reads the facts about the machine. `None` makes every allocation fail.
    fn platform(&self) -> Option<Platform>;
    /// Prefer a smaller initial cache when many heaps are active at once.
    /// This policy must stay constant over the lifetime of the domain.
    fn prefer_compact_heaps(&self) -> bool {
        false
    }

    /// Random bits for the keys of the pages, with explicit source quality.
    fn entropy(&self) -> Entropy;
    /// Milliseconds from any starting point. A coarse clock is enough.
    fn now_ms(&self) -> u64;
    /// Lets another thread run.
    fn yield_now(&self);
    /// Ends the process after a broken contract.
    fn fatal(&self) -> !;
}

/// Both halves of the interface.
pub trait Os: OsVm + OsPlatform {}
impl<T: OsVm + OsPlatform> Os for T {}
