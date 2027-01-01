//! Linux and macOS.

use crate::{SystemOs, page_size, weak_entropy};
use core::ffi::{c_int, c_long, c_void};
use core::ptr::{NonNull, null_mut};
use forge_allocator_core::os::{
    Entropy, EntropyQuality, GuardError, OsPlatform, OsVm, Platform, Purged, Reservation,
};

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
compile_error!("forge-allocator-os supports Linux, macOS and Windows");

const PROT_NONE: c_int = 0;
const PROT_READ_WRITE: c_int = 1 | 2;
const MAP_PRIVATE: c_int = 2;

/// Linux `asm-generic` errno values for `getrandom(GRND_NONBLOCK)` fallback classification.
#[cfg(any(target_os = "linux", test))]
const LINUX_EPERM: c_int = 1;
#[cfg(any(target_os = "linux", test))]
const LINUX_EAGAIN: c_int = 11;
#[cfg(any(target_os = "linux", test))]
const LINUX_ENOSYS: c_int = 38;

/// Classifies the quality of `/dev/urandom` bytes read after Linux `getrandom(GRND_NONBLOCK)`
/// failed with `getrandom_errno`.
///
/// - `EAGAIN` indicates the kernel CSPRNG pool is not yet initialized, so `/dev/urandom` may return
///   unseeded bytes and must be reported as [`EntropyQuality::WeakFallback`].
/// - `ENOSYS` or `EPERM` indicates the syscall itself is unavailable or blocked (older kernel or
///   seccomp), so `/dev/urandom` still reports [`EntropyQuality::Os`].
/// - Any other errno is treated conservatively as [`EntropyQuality::WeakFallback`].
#[cfg(any(target_os = "linux", test))]
fn linux_urandom_fallback_quality(getrandom_errno: c_int) -> EntropyQuality {
    match getrandom_errno {
        LINUX_ENOSYS | LINUX_EPERM => EntropyQuality::Os,
        LINUX_EAGAIN => EntropyQuality::WeakFallback,
        _ => EntropyQuality::WeakFallback,
    }
}

unsafe extern "C" {
    fn mmap(
        at: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        off: i64,
    ) -> *mut c_void;
    fn munmap(at: *mut c_void, len: usize) -> c_int;
    fn mprotect(at: *mut c_void, len: usize, prot: c_int) -> c_int;
    fn madvise(at: *mut c_void, len: usize, advice: c_int) -> c_int;
    fn sysconf(name: c_int) -> c_long;
    fn sched_yield() -> c_int;
    fn abort() -> !;
}

#[cfg(target_os = "linux")]
mod sys {
    use super::*;

    pub const MAP_FLAGS: c_int = MAP_PRIVATE | 0x20 | 0x4000; // MAP_ANONYMOUS | MAP_NORESERVE
    pub const MAP_FD: c_int = -1;
    const SC_PAGESIZE: c_int = 30;
    const MADV_DONTNEED: c_int = 4;
    const MADV_FREE: c_int = 8;
    pub const MADV_NOHUGEPAGE: c_int = 15;
    const MREMAP_MAYMOVE: c_int = 1;
    const CLOCK_MONOTONIC_COARSE: c_int = 6;
    const GRND_NONBLOCK: c_int = 1;
    const O_RDONLY_CLOEXEC: c_int = 0o2000000;
    #[cfg(target_arch = "x86_64")]
    const SYS_GETRANDOM: c_long = 318;
    #[cfg(target_arch = "aarch64")]
    const SYS_GETRANDOM: c_long = 278;

    #[repr(C)]
    struct Timespec {
        seconds: i64,
        nanos: i64,
    }

    unsafe extern "C" {
        fn __errno_location() -> *mut c_int;
        fn mremap(at: *mut c_void, old: usize, new: usize, flags: c_int, ...) -> *mut c_void;
        fn sched_getaffinity(pid: c_int, len: usize, mask: *mut u64) -> c_int;
        fn clock_gettime(clock: c_int, time: *mut Timespec) -> c_int;
        fn syscall(number: c_long, ...) -> c_long;
        fn open(path: *const core::ffi::c_char, flags: c_int, ...) -> c_int;
        fn read(fd: c_int, to: *mut c_void, len: usize) -> isize;
        fn close(fd: c_int) -> c_int;
    }

    pub unsafe fn errno_location() -> *mut c_int {
        unsafe { __errno_location() }
    }

    pub fn page_size() -> c_long {
        unsafe { sysconf(SC_PAGESIZE) }
    }

    /// The C libraries can allocate or read files to count processors. The affinity mask needs
    /// neither, and respects the limits of a container with fixed processors.
    pub fn processors() -> usize {
        let mut mask = [0u64; 16];
        let len = size_of_val(&mask);
        // SAFETY: the kernel writes `len` bytes at most.
        if unsafe { sched_getaffinity(0, len, mask.as_mut_ptr()) } < 0 {
            return 1;
        }
        mask.iter().map(|word| word.count_ones() as usize).sum()
    }

    /// The line size is not available to programs on every CPU. 64 bytes is right for nearly all.
    pub fn cache_line() -> usize {
        64
    }

    pub fn now_ms() -> u64 {
        let mut time = Timespec {
            seconds: 0,
            nanos: 0,
        };
        unsafe { clock_gettime(CLOCK_MONOTONIC_COARSE, &mut time) };
        time.seconds as u64 * 1000 + time.nanos as u64 / 1_000_000
    }

    pub fn entropy() -> Option<Entropy> {
        let mut bits = 0u64;
        let to = (&raw mut bits).cast::<c_void>();
        // SAFETY: both calls write 8 bytes at most; caller holds `ErrnoGuard`.
        unsafe {
            let err_slot = errno_location();
            *err_slot = 0;
            let n = syscall(SYS_GETRANDOM, to, size_of::<u64>(), GRND_NONBLOCK);
            if n == size_of::<u64>() as c_long {
                return Some(Entropy {
                    value: bits,
                    quality: EntropyQuality::Os,
                });
            }
            let getrandom_errno = if n < 0 { *err_slot } else { LINUX_EAGAIN };
            let file = open(c"/dev/urandom".as_ptr(), O_RDONLY_CLOEXEC);
            if file < 0 {
                return None;
            }
            let len = read(file, to, size_of::<u64>());
            close(file);
            (len == size_of::<u64>() as isize).then_some(Entropy {
                value: bits,
                quality: linux_urandom_fallback_quality(getrandom_errno),
            })
        }
    }

    pub unsafe fn purge(start: *mut c_void, bytes: usize, strong: bool) -> Purged {
        unsafe {
            if !strong && madvise(start, bytes, MADV_FREE) == 0 {
                return Purged::Unknown;
            }
            // Also for kernels that refuse `MADV_FREE`.
            if madvise(start, bytes, MADV_DONTNEED) == 0 {
                Purged::Zero
            } else {
                Purged::Unknown
            }
        }
    }

    pub unsafe fn reuse(_start: *mut c_void, _bytes: usize) {}

    pub unsafe fn remap(start: *mut c_void, old: usize, new: usize, may_move: bool) -> *mut c_void {
        unsafe { mremap(start, old, new, if may_move { MREMAP_MAYMOVE } else { 0 }) }
    }
}

#[cfg(target_os = "macos")]
mod sys {
    use super::*;
    use core::ffi::{c_char, c_uint};

    pub const MAP_FLAGS: c_int = MAP_PRIVATE | 0x1000; // MAP_ANON
    /// `VM_MAKE_TAG(240)`: the first tag for applications. Tools like `vmmap` show it.
    pub const MAP_FD: c_int = (240u32 << 24) as c_int;
    const SC_PAGESIZE: c_int = 29;
    const MADV_FREE: c_int = 5;
    const MADV_FREE_REUSABLE: c_int = 7;
    const MADV_FREE_REUSE: c_int = 8;
    const CLOCK_MONOTONIC_RAW_APPROX: c_uint = 5;

    unsafe extern "C" {
        fn __error() -> *mut c_int;
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> c_int;
        fn clock_gettime_nsec_np(clock: c_uint) -> u64;
        fn arc4random_buf(to: *mut c_void, len: usize);
    }

    pub unsafe fn errno_location() -> *mut c_int {
        unsafe { __error() }
    }

    /// Reads a number of 4 or 8 bytes.
    fn sysctl(name: &core::ffi::CStr) -> Option<usize> {
        let mut value = 0u64;
        let mut len = size_of::<u64>();
        // SAFETY: the kernel writes `len` bytes at most. Both architectures are little endian, so
        // a short value is right without a conversion.
        let status = unsafe {
            sysctlbyname(
                name.as_ptr(),
                (&raw mut value).cast(),
                &mut len,
                null_mut(),
                0,
            )
        };
        (status == 0 && value != 0).then_some(value as usize)
    }

    pub fn page_size() -> c_long {
        unsafe { sysconf(SC_PAGESIZE) }
    }

    pub fn processors() -> usize {
        sysctl(c"hw.logicalcpu").unwrap_or(1)
    }

    pub fn cache_line() -> usize {
        sysctl(c"hw.cachelinesize").unwrap_or(128)
    }

    pub fn now_ms() -> u64 {
        unsafe { clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW_APPROX) / 1_000_000 }
    }

    pub fn entropy() -> Option<Entropy> {
        let mut bits = 0u64;
        unsafe { arc4random_buf((&raw mut bits).cast(), size_of::<u64>()) };
        Some(Entropy {
            value: bits,
            quality: EntropyQuality::Os,
        })
    }

    /// The kernel takes the pages when it needs them, but stops counting them for this process at
    /// once. So there is nothing stronger to ask for.
    pub unsafe fn purge(start: *mut c_void, bytes: usize, _strong: bool) -> Purged {
        unsafe {
            if madvise(start, bytes, MADV_FREE_REUSABLE) == 0 {
                return Purged::NeedsReuse;
            }
            madvise(start, bytes, MADV_FREE);
        }
        Purged::Unknown
    }

    pub unsafe fn reuse(start: *mut c_void, bytes: usize) {
        unsafe { madvise(start, bytes, MADV_FREE_REUSE) };
    }

    pub unsafe fn remap(_: *mut c_void, _: usize, _: usize, _: bool) -> *mut c_void {
        null_mut()
    }
}

/// Preserves the calling thread's `errno` across internal OS calls.
struct ErrnoGuard {
    slot: *mut c_int,
    saved: c_int,
}

impl ErrnoGuard {
    fn save() -> Self {
        // SAFETY: the thread always has an `errno` slot.
        let slot = unsafe { sys::errno_location() };
        let saved = unsafe { *slot };
        Self { slot, saved }
    }
}

impl Drop for ErrnoGuard {
    fn drop(&mut self) {
        // SAFETY: `slot` belongs to this thread.
        unsafe {
            if *self.slot != self.saved {
                *self.slot = self.saved;
            }
        }
    }
}

pub fn probe() -> Option<Platform> {
    let _errno = ErrnoGuard::save();
    let page_size = usize::try_from(sys::page_size()).ok()?;
    Some(Platform {
        page_size,
        cache_line: sys::cache_line(),
        granularity: page_size,
        processors: sys::processors(),
        // The kernel gives each page its memory at the first access.
        commit_step: 0,
    })
}

pub fn yield_now() {
    unsafe { sched_yield() };
}

fn map(bytes: usize) -> Option<NonNull<u8>> {
    // SAFETY: a new private mapping at an address that the kernel chooses.
    let start = unsafe {
        mmap(
            null_mut(),
            bytes,
            PROT_READ_WRITE,
            sys::MAP_FLAGS,
            sys::MAP_FD,
            0,
        )
    };
    checked(start)
}

/// `MAP_FAILED` is the highest address, and some stubs return null.
fn checked(start: *mut c_void) -> Option<NonNull<u8>> {
    if start.addr() == usize::MAX {
        None
    } else {
        NonNull::new(start.cast())
    }
}

unsafe fn unmap(start: NonNull<u8>, bytes: usize) {
    if bytes != 0 {
        unsafe { munmap(start.as_ptr().cast(), bytes) };
    }
}

// SAFETY: mappings are disjoint, accessible and zeroed. No call allocates.
unsafe impl OsVm for SystemOs {
    fn reserve(&self, size: usize, align: usize) -> Option<Reservation> {
        let _errno = ErrnoGuard::save();
        let whole = |start| Reservation {
            base: start,
            size,
            start,
        };
        // Kernels place mappings side by side, so the next segment is often aligned by itself.
        let start = map(size)?;
        if start.addr().get() & (align - 1) == 0 {
            return Some(whole(start));
        }
        // SAFETY: the mapping is new. The trimmed parts are outside of the result.
        unsafe {
            unmap(start, size);
            let larger = size.checked_add(align - page_size())?;
            let start = map(larger)?;
            let before = start.addr().get().wrapping_neg() & (align - 1);
            let aligned = start.add(before);
            unmap(start, before);
            unmap(aligned.add(size), larger - before - size);
            Some(whole(aligned))
        }
    }

    #[cfg(target_os = "linux")]
    fn reserve_segment(&self, size: usize) -> Option<Reservation> {
        let reservation = self.reserve(size, size)?;
        let _errno = ErrnoGuard::save();
        // Medium pages grow down from the high end. With THP set to
        // `always`, the first write there can fault in an entire 2 MiB page.
        // Advise the whole mapping before the directory guards split it.
        // The mapping remains usable if the kernel refuses this hint.
        // SAFETY: this new, page-aligned mapping has not been published.
        unsafe {
            madvise(
                reservation.start.as_ptr().cast(),
                size,
                sys::MADV_NOHUGEPAGE,
            );
        }
        Some(reservation)
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn reserve_dense_segment(&self, size: usize, grain: usize) -> Option<Reservation> {
        const HUGE_PAGE: usize = 2 << 20;
        if !grain.is_power_of_two() || grain > HUGE_PAGE || size % HUGE_PAGE != 0 || size == 0 {
            return None;
        }
        let _errno = ErrnoGuard::save();
        let page = page_size();
        if grain < page {
            return None;
        }
        // Keep the directory and its guards outside the first huge page.
        // The kernel's normal THP policy decides whether to promote the data.
        let kept = size.checked_add(grain)?;
        let mapped = kept.checked_add(HUGE_PAGE - page)?;
        let base = map(mapped)?;
        let before = base.addr().get().wrapping_add(grain).wrapping_neg() & (HUGE_PAGE - 1);
        // SAFETY: before is a page multiple at most HUGE_PAGE - page.
        // Only the middle, still exclusively owned, is returned.
        unsafe {
            let start = base.add(before);
            unmap(base, before);
            unmap(start.add(kept), mapped - before - kept);
            Some(Reservation {
                base: start,
                size: kept,
                start,
            })
        }
    }

    #[cfg(target_os = "linux")]
    fn group_limit(&self) -> usize {
        // Each separated group costs a VMA. Leave most of a 65,530-map
        // budget for the rest of the process and for splits on partial free.
        8192
    }

    #[cfg(target_os = "linux")]
    fn reserve_group(&self, total: usize, block: usize) -> Option<NonNull<u8>> {
        const HUGE_PAGE: usize = 2 << 20;
        let page = page_size();
        // The divisors of HUGE_PAGE are exactly the powers of two up to it.
        if total != HUGE_PAGE || block >= total || block < page || !block.is_power_of_two() {
            return None;
        }
        // Straddle a huge-page boundary so a sparse write cannot fault
        // the whole group. Leave one or two pages on each side: on 4 KiB
        // pages even a 64 KiB single block cannot fill the gap and merge
        // with the group. The spare queues only require page alignment.
        let _errno = ErrnoGuard::save();
        let start = map(total + 3 * page)?;
        let before = if (start.addr().get() + page) % HUGE_PAGE == 0 {
            2 * page
        } else {
            page
        };
        // SAFETY: both trims cover whole pages outside the retained group.
        unsafe {
            let group = start.add(before);
            unmap(start, before);
            unmap(group.add(total), 3 * page - before);
            // Keep the system policy for smaller huge pages and for
            // buffers that inherit this mapping's flags on mremap.
            Some(group)
        }
    }

    #[cfg(target_os = "linux")]
    fn reserve_batch(&self, total: usize, _block: usize) -> Option<NonNull<u8>> {
        let _errno = ErrnoGuard::save();
        // Keep the entire mapping so consecutive batches can merge.
        let start = map(total)?;
        // SAFETY: the whole range is ours and no piece has been published.
        unsafe {
            if madvise(start.as_ptr().cast(), total, sys::MADV_NOHUGEPAGE) != 0 {
                unmap(start, total);
                return None;
            }
        }
        Some(start)
    }

    unsafe fn release(&self, reservation: Reservation) {
        let _errno = ErrnoGuard::save();
        unsafe { unmap(reservation.base, reservation.size) };
    }

    unsafe fn commit(&self, _start: NonNull<u8>, _bytes: usize) -> bool {
        true
    }

    unsafe fn guard(&self, start: NonNull<u8>, bytes: usize) -> Result<(), GuardError> {
        if bytes == 0 {
            return Ok(());
        }
        let _errno = ErrnoGuard::save();
        if unsafe { mprotect(start.as_ptr().cast(), bytes, PROT_NONE) } == 0 {
            Ok(())
        } else {
            Err(GuardError)
        }
    }

    unsafe fn purge(&self, start: NonNull<u8>, bytes: usize, strong: bool) -> Purged {
        let _errno = ErrnoGuard::save();
        unsafe { sys::purge(start.as_ptr().cast(), bytes, strong) }
    }

    unsafe fn reuse(&self, start: NonNull<u8>, bytes: usize) {
        let _errno = ErrnoGuard::save();
        unsafe { sys::reuse(start.as_ptr().cast(), bytes) };
    }

    unsafe fn trim(&self, reservation: Reservation, keep: usize) -> Reservation {
        let _errno = ErrnoGuard::save();
        unsafe { unmap(reservation.start.add(keep), reservation.size - keep) };
        Reservation {
            size: keep,
            ..reservation
        }
    }

    unsafe fn remap(
        &self,
        reservation: Reservation,
        size: usize,
        may_move: bool,
    ) -> Option<Reservation> {
        let _errno = ErrnoGuard::save();
        let old = reservation.base.as_ptr().cast();
        let start = checked(unsafe { sys::remap(old, reservation.size, size, may_move) })?;
        Some(Reservation {
            base: start,
            size,
            start,
        })
    }
}

// SAFETY: no call allocates.
unsafe impl OsPlatform for SystemOs {
    fn platform(&self) -> Option<Platform> {
        crate::platform()
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[inline]
    fn prefer_compact_heaps(&self) -> bool {
        true
    }

    fn entropy(&self) -> Entropy {
        let _errno = ErrnoGuard::save();
        sys::entropy().unwrap_or_else(|| Entropy {
            value: weak_entropy(sys::now_ms()),
            quality: EntropyQuality::WeakFallback,
        })
    }

    fn now_ms(&self) -> u64 {
        sys::now_ms()
    }

    fn yield_now(&self) {
        yield_now();
    }

    fn fatal(&self) -> ! {
        unsafe { abort() }
    }
}

/// Keys with a destructor, for [`tls`](crate::tls).
pub mod exit {
    use super::*;

    #[cfg(target_os = "linux")]
    type Key = core::ffi::c_uint;
    #[cfg(target_os = "macos")]
    type Key = core::ffi::c_ulong;

    /// Gets the value of the key.
    pub type Hook = unsafe extern "C" fn(*mut c_void);

    unsafe extern "C" {
        fn pthread_key_create(key: *mut Key, hook: Option<Hook>) -> c_int;
        fn pthread_setspecific(key: Key, value: *const c_void) -> c_int;
        #[cfg(target_os = "macos")]
        fn pthread_getspecific(key: Key) -> *mut c_void;
    }

    /// Destructors of keys only run when one thread ends, never at the end of the process.
    pub fn process_ends() -> bool {
        false
    }

    pub fn create(hook: Hook) -> Option<usize> {
        let mut key: Key = 0;
        // SAFETY: the call writes the key on success.
        (unsafe { pthread_key_create(&mut key, Some(hook)) } == 0).then_some(key as usize)
    }

    /// Stores `value`, which nothing here reads through. An unknown key is an error, not a hazard.
    pub fn set(key: usize, value: *mut u8) -> bool {
        unsafe { pthread_setspecific(key as Key, value.cast()) == 0 }
    }

    /// # Safety
    ///
    /// `key` came from [`create`].
    #[cfg(target_os = "macos")]
    #[inline(always)]
    pub unsafe fn get(key: usize) -> *mut u8 {
        unsafe { pthread_getspecific(key as Key).cast() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn groups_are_page_aligned_but_never_huge_page_aligned() {
        const GROUP: usize = 2 << 20;
        for shift in 16..=20 {
            let block = 1 << shift;
            let base = SystemOs.reserve_group(GROUP, block).unwrap();
            assert_eq!(base.addr().get() % page_size(), 0);
            assert_ne!(base.addr().get() % GROUP, 0);
            for offset in (0..GROUP).step_by(block).rev() {
                // SAFETY: each piece is a separate reservation, released once.
                unsafe {
                    let start = base.add(offset);
                    SystemOs.release(Reservation {
                        base: start,
                        size: block,
                        start,
                    });
                }
            }
        }
        assert!(SystemOs.reserve_group(GROUP, GROUP).is_none());
        assert!(SystemOs.reserve_group(GROUP / 2, 65536).is_none());
    }

    #[test]
    fn linux_getrandom_fallback_errno_classification() {
        assert_eq!(
            linux_urandom_fallback_quality(LINUX_EAGAIN),
            EntropyQuality::WeakFallback,
            "EAGAIN means kernel CSPRNG pool is unseeded"
        );
        assert_eq!(
            linux_urandom_fallback_quality(LINUX_ENOSYS),
            EntropyQuality::Os,
            "ENOSYS means older kernel without getrandom; /dev/urandom is OS entropy"
        );
        assert_eq!(
            linux_urandom_fallback_quality(LINUX_EPERM),
            EntropyQuality::Os,
            "EPERM means seccomp-filtered getrandom; /dev/urandom is OS entropy"
        );
        // Unexpected errno values conservatively report WeakFallback.
        assert_eq!(
            linux_urandom_fallback_quality(0),
            EntropyQuality::WeakFallback
        );
        assert_eq!(
            linux_urandom_fallback_quality(22), // EINVAL
            EntropyQuality::WeakFallback
        );
    }
}
