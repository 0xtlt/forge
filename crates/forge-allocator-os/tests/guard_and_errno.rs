//! Real-OS verification of segment directory guards, `ErrnoGuard`, and OS entropy quality.
#![cfg(unix)]

use core::ffi::c_int;
use core::ptr::NonNull;
use forge_allocator_core::os::{EntropyQuality, OsPlatform, OsVm};
use forge_allocator_core::Domain;
use forge_allocator_os::SystemOs;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn __errno_location() -> *mut c_int;
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn __error() -> *mut c_int;
}

fn errno_ptr() -> *mut c_int {
    #[cfg(target_os = "linux")]
    unsafe {
        __errno_location()
    }
    #[cfg(target_os = "macos")]
    unsafe {
        __error()
    }
}

fn set_errno(val: c_int) {
    unsafe { *errno_ptr() = val };
}

fn get_errno() -> c_int {
    unsafe { *errno_ptr() }
}

#[test]
fn guard_and_segment_creation_preserve_errno_and_report_os_entropy() {
    let platform = SystemOs.platform().expect("platform probe");
    let page = platform.page_size;

    // 1. Direct `OsVm::guard` succeeds on a mapped page and preserves `errno`.
    set_errno(73);
    let res = SystemOs
        .reserve(2 * page, page)
        .expect("reserve two pages");
    assert_eq!(get_errno(), 73);
    unsafe {
        let second = res.start.add(page);
        assert!(SystemOs.guard(second, page).is_ok());
        assert_eq!(get_errno(), 73);

        // 2. Failing `guard` (unaligned address -> EINVAL) returns Err(()) and preserves `errno`.
        let unaligned = NonNull::new_unchecked(res.start.as_ptr().add(1));
        assert!(SystemOs.guard(unaligned, page).is_err());
        assert_eq!(get_errno(), 73);

        SystemOs.release(res);
    }
    assert_eq!(get_errno(), 73);

    // 3. Real `Domain<SystemOs>` segment creation preserves `errno` and records OS entropy.
    static DOMAIN: Domain<SystemOs> = Domain::new(SystemOs);
    set_errno(91);
    let heap = DOMAIN.create_heap();
    assert!(!heap.is_null());
    assert_eq!(get_errno(), 91);
    assert_eq!(DOMAIN.entropy_quality(), Some(EntropyQuality::Os));
    unsafe {
        let p = DOMAIN.alloc(heap, 64, 8);
        assert!(!p.is_null());
        assert_eq!(get_errno(), 91);
        p.write_bytes(0xAB, 64);
        DOMAIN.free_sized(heap, p, 64, 8);
        DOMAIN.release_heap(heap);
    }
    DOMAIN.collect_domain(true);
    assert_eq!(get_errno(), 91);
}
