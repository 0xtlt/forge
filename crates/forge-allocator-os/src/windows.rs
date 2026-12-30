//! Windows.

use crate::{SystemOs, weak_entropy};
use core::ffi::c_void;
use core::ptr::{NonNull, null_mut};
use forge_allocator_core::os::{
    Entropy, EntropyQuality, GuardError, OsPlatform, OsVm, Platform, Purged, Reservation,
};

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_DECOMMIT: u32 = 0x4000;
const MEM_RELEASE: u32 = 0x8000;
const MEM_RESET: u32 = 0x8_0000;
const PAGE_NOACCESS: u32 = 1;
const PAGE_READWRITE: u32 = 4;
/// One call to the kernel for each batch would be slow. This is the size of a small page.
const COMMIT_STEP: usize = 64 << 10;
/// Attempts to reserve an aligned range before the reservation keeps its margin.
const ALIGNED_ATTEMPTS: u32 = 4;

#[repr(C)]
struct SystemInfo {
    architecture: u32,
    page_size: u32,
    minimum_address: *mut c_void,
    maximum_address: *mut c_void,
    processor_mask: usize,
    processors: u32,
    processor_type: u32,
    granularity: u32,
    processor_level: u16,
    processor_revision: u16,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetSystemInfo(info: *mut SystemInfo);
    fn VirtualAlloc(at: *mut c_void, len: usize, kind: u32, protect: u32) -> *mut c_void;
    fn VirtualFree(at: *mut c_void, len: usize, kind: u32) -> i32;
    fn GetTickCount64() -> u64;
    fn SwitchToThread() -> i32;
    fn GetCurrentProcess() -> *mut c_void;
    fn TerminateProcess(process: *mut c_void, code: u32) -> i32;
    fn FlsAlloc(hook: Option<exit::Hook>) -> u32;
    fn FlsSetValue(index: u32, value: *const c_void) -> i32;
}

#[link(name = "bcryptprimitives", kind = "raw-dylib")]
unsafe extern "system" {
    fn ProcessPrng(to: *mut u8, len: usize) -> i32;
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    fn RtlDllShutdownInProgress() -> u8;
}

pub fn probe() -> Option<Platform> {
    let mut info = SystemInfo {
        architecture: 0,
        page_size: 0,
        minimum_address: null_mut(),
        maximum_address: null_mut(),
        processor_mask: 0,
        processors: 0,
        processor_type: 0,
        granularity: 0,
        processor_level: 0,
        processor_revision: 0,
    };
    unsafe { GetSystemInfo(&mut info) };
    let page_size = info.page_size as usize;
    Some(Platform {
        page_size,
        cache_line: 64,
        granularity: info.granularity as usize,
        processors: info.processors as usize,
        commit_step: COMMIT_STEP.max(page_size),
    })
}

pub fn yield_now() {
    unsafe { SwitchToThread() };
}

fn reserve_at(at: *mut c_void, bytes: usize) -> Option<NonNull<u8>> {
    // SAFETY: the call only takes addresses that are free.
    NonNull::new(unsafe { VirtualAlloc(at, bytes, MEM_RESERVE, PAGE_NOACCESS) }.cast())
}

// SAFETY: reservations are disjoint, and committed pages start with zero. No call allocates.
unsafe impl OsVm for SystemOs {
    fn reserve(&self, size: usize, align: usize) -> Option<Reservation> {
        let whole = |start| Reservation {
            base: start,
            size,
            start,
        };
        let granularity = crate::platform()?.granularity;
        if align <= granularity {
            return reserve_at(null_mut(), size).map(whole);
        }
        // A reservation can not be split. So find a free range with a larger one, release it, and
        // take the aligned part before another thread does.
        let larger = size.checked_add(align - granularity)?;
        let mut attempt = 0;
        loop {
            let base = reserve_at(null_mut(), larger)?;
            let before = base.addr().get().wrapping_neg() & (align - 1);
            // SAFETY: the offset is below the alignment, so it stays inside.
            let start = unsafe { base.add(before) };
            if attempt == ALIGNED_ATTEMPTS {
                return Some(Reservation {
                    base,
                    size: larger,
                    start,
                });
            }
            // SAFETY: the reservation is new and unused.
            unsafe { VirtualFree(base.as_ptr().cast(), 0, MEM_RELEASE) };
            if let Some(start) = reserve_at(start.as_ptr().cast(), size) {
                return Some(whole(start));
            }
            attempt += 1;
        }
    }

    unsafe fn release(&self, reservation: Reservation) {
        unsafe { VirtualFree(reservation.base.as_ptr().cast(), 0, MEM_RELEASE) };
    }

    unsafe fn commit(&self, start: NonNull<u8>, bytes: usize) -> bool {
        unsafe { !VirtualAlloc(start.as_ptr().cast(), bytes, MEM_COMMIT, PAGE_READWRITE).is_null() }
    }

    unsafe fn guard(&self, start: NonNull<u8>, bytes: usize) -> Result<(), GuardError> {
        if bytes == 0 {
            return Ok(());
        }
        // Reserved pages are already `PAGE_NOACCESS`; `MEM_DECOMMIT` keeps them uncommitted and
        // also drops any committed pages back to `PAGE_NOACCESS`.
        if unsafe { VirtualFree(start.as_ptr().cast(), bytes, MEM_DECOMMIT) } != 0 {
            Ok(())
        } else {
            Err(GuardError)
        }
    }

    unsafe fn purge(&self, start: NonNull<u8>, bytes: usize, strong: bool) -> Purged {
        let start = start.as_ptr().cast();
        unsafe {
            if !strong && !VirtualAlloc(start, bytes, MEM_RESET, PAGE_READWRITE).is_null() {
                return Purged::Unknown;
            }
            if VirtualFree(start, bytes, MEM_DECOMMIT) != 0 {
                Purged::Zero
            } else {
                Purged::Unknown
            }
        }
    }

    unsafe fn reuse(&self, _start: NonNull<u8>, _bytes: usize) {}

    unsafe fn trim(&self, reservation: Reservation, keep: usize) -> Reservation {
        let used =
            reservation.size - (reservation.start.addr().get() - reservation.base.addr().get());
        if used > keep {
            let end = unsafe { reservation.start.add(keep) };
            unsafe { VirtualFree(end.as_ptr().cast(), used - keep, MEM_DECOMMIT) };
        }
        reservation
    }

    unsafe fn remap(&self, _: Reservation, _: usize, _: bool) -> Option<Reservation> {
        None
    }
}

// SAFETY: no call uses the global allocator.
unsafe impl OsPlatform for SystemOs {
    fn platform(&self) -> Option<Platform> {
        crate::platform()
    }

    fn entropy(&self) -> Entropy {
        let mut bits = [0; 8];
        // SAFETY: `ProcessPrng` writes `bits.len()` bytes.
        if unsafe { ProcessPrng(bits.as_mut_ptr(), bits.len()) } != 0 {
            Entropy {
                value: u64::from_ne_bytes(bits),
                quality: EntropyQuality::Os,
            }
        } else {
            Entropy {
                value: weak_entropy(self.now_ms()),
                quality: EntropyQuality::WeakFallback,
            }
        }
    }

    fn now_ms(&self) -> u64 {
        unsafe { GetTickCount64() }
    }

    fn yield_now(&self) {
        yield_now();
    }

    fn fatal(&self) -> ! {
        unsafe { TerminateProcess(GetCurrentProcess(), 3) };
        loop {
            core::hint::spin_loop();
        }
    }
}

/// Fiber local slots with a destructor, for [`tls`](crate::tls).
pub mod exit {
    use super::*;

    /// On 64-bit Windows, `extern "C"` and `extern "system"` are the same convention.
    pub type Hook = unsafe extern "C" fn(*mut c_void);

    /// Whether the process ends. Its other threads are gone then, maybe with a lock.
    pub fn process_ends() -> bool {
        unsafe { RtlDllShutdownInProgress() != 0 }
    }

    pub fn create(hook: Hook) -> Option<usize> {
        let index = unsafe { FlsAlloc(Some(hook)) };
        (index != u32::MAX).then_some(index as usize)
    }

    /// Stores `value`, which nothing here reads through. An unknown key is an error, not a hazard.
    pub fn set(key: usize, value: *mut u8) -> bool {
        unsafe { FlsSetValue(key as u32, value.cast()) != 0 }
    }
}
