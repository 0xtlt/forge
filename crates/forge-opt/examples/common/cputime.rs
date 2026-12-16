// Process user and kernel CPU time in seconds.
#[cfg(unix)]
#[repr(C)]
struct Timeval {
    sec: i64,
    usec: i32,
    _pad: i32,
}
#[cfg(unix)]
#[repr(C)]
struct Rusage {
    utime: Timeval,
    stime: Timeval,
    rest: [i64; 14],
}
#[cfg(unix)]
unsafe extern "C" {
    fn getrusage(who: i32, usage: *mut Rusage) -> i32;
}
#[cfg(unix)]
#[allow(dead_code)]
pub fn user_cpu() -> f64 {
    let mut r = Rusage { utime: Timeval { sec: 0, usec: 0, _pad: 0 }, stime: Timeval { sec: 0, usec: 0, _pad: 0 }, rest: [0; 14] };
    unsafe { getrusage(0, &mut r) };
    r.utime.sec as f64 + r.utime.usec as f64 * 1e-6 + r.stime.sec as f64 + r.stime.usec as f64 * 1e-6
}

#[cfg(windows)]
pub fn user_cpu() -> f64 {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessTimes(process: *mut c_void, created: *mut u64, exited: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
    }
    let (mut created, mut exited, mut kernel, mut user) = (0, 0, 0, 0);
    let ok = unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) };
    assert_ne!(ok, 0, "GetProcessTimes failed: {}", std::io::Error::last_os_error());
    (kernel + user) as f64 * 1e-7
}
