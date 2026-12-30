//! One pointer for each thread, and a hook for the end of a thread.
//!
//! The pointer is null in a new thread. [`get`] works at any time, also before
//! [`install`] and while the thread ends.
//!
//! Linux and Windows read a static thread variable without calling the dynamic
//! loader or registering a Rust destructor. On macOS the pointer is the value
//! of the key itself, which stays readable while dyld creates or destroys the
//! thread variables of the program.

use crate::imp::exit;
#[cfg(not(target_os = "macos"))]
use crate::imp::yield_now;
use core::sync::atomic::{AtomicUsize, Ordering};
#[cfg(not(target_os = "macos"))]
use forge_allocator_core::sync::Once;

/// Called with the pointer given to [`arm`] when a thread ends.
pub use crate::imp::exit::Hook;

/// The key plus one, or zero before [`install`].
static KEY: AtomicUsize = AtomicUsize::new(0);
#[cfg(not(target_os = "macos"))]
static INSTALLED: Once = Once::new();

/// Registers the hook. Only the first call does, and its hook is for the whole process.
#[cfg(not(target_os = "macos"))]
pub fn install(hook: Hook) -> bool {
    INSTALLED.is_ready()
        || INSTALLED.call(yield_now, || match exit::create(hook) {
            Some(key) => {
                KEY.store(key + 1, Ordering::Release);
                true
            }
            None => false,
        })
}

/// Registers the hook. Only the first call does, and its hook is for the whole process.
///
/// On macOS, the TLS slot does not exist until the key is created, so a concurrent or nested call
/// while creation is in progress returns `false` without spinning.
#[cfg(target_os = "macos")]
pub fn install(hook: Hook) -> bool {
    use core::sync::atomic::AtomicU32;

    const EMPTY: u32 = 0;
    const RUNNING: u32 = 1;
    const READY: u32 = 2;
    const FAILED: u32 = 3;
    static STATE: AtomicU32 = AtomicU32::new(EMPTY);

    match STATE.load(Ordering::Acquire) {
        READY => return true,
        RUNNING | FAILED => return false,
        _ => {}
    }
    if STATE
        .compare_exchange(EMPTY, RUNNING, Ordering::Acquire, Ordering::Acquire)
        .is_err()
    {
        return STATE.load(Ordering::Acquire) == READY;
    }
    match exit::create(hook) {
        Some(key) => {
            // Publish `READY` before `KEY` so a concurrent thread that observes `KEY != 0`
            // in `tls::set` (with Acquire) is guaranteed to observe `READY` in `install`
            // and never gets stuck detached.
            STATE.store(READY, Ordering::Release);
            KEY.store(key + 1, Ordering::Release);
            true
        }
        None => {
            STATE.store(FAILED, Ordering::Release);
            false
        }
    }
}

/// Whether the hook must do nothing, because the process ends and not only the thread.
pub fn process_ends() -> bool {
    exit::process_ends()
}

#[cfg(not(target_os = "macos"))]
mod slot {
    use core::arch::asm;

    // The loader gives every thread a zeroed pointer before its first allocation.
    // Only use the symbol for its section offset, never as an ordinary static.
    #[cfg_attr(windows, unsafe(link_section = ".tls$FG"))]
    #[cfg_attr(target_os = "linux", unsafe(link_section = ".tbss.forge"))]
    static mut CURRENT: usize = 0;

    // Keep the load/store in the addressing sequence so the hot path is
    // the same as compiler TLS. ELF initial-exec avoids __tls_get_addr,
    // which can itself allocate. On Windows the TEB's TLS array (0x58)
    // has one block per image, indexed by _tls_index.
    macro_rules! access {
        ($linux:literal, $windows:literal, $arm:literal, $($args:tt)*) => {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            asm!(
                "mov {p}, qword ptr [rip + {current}@GOTTPOFF]",
                $linux,
                p = out(reg) _, current = sym CURRENT, $($args)*
            );
            #[cfg(all(windows, target_arch = "x86_64"))]
            asm!(
                "mov {idx:e}, dword ptr [rip + _tls_index]",
                "mov {p}, qword ptr gs:[0x58]",
                "mov {p}, [{p} + 8*{idx}]",
                $windows,
                p = out(reg) _, idx = out(reg) _, current = sym CURRENT, $($args)*
            );
            #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
            asm!(
                "adrp {p}, :gottprel:{current}",
                "ldr {p}, [{p}, :gottprel_lo12:{current}]",
                "mrs {tp}, tpidr_el0",
                concat!($arm, " {value}, [{tp}, {p}]"),
                p = out(reg) _, tp = out(reg) _, current = sym CURRENT, $($args)*
            );
            #[cfg(all(windows, target_arch = "aarch64"))]
            asm!(
                "adrp {idx}, _tls_index",
                "ldr {idx:w}, [{idx}, :lo12:_tls_index]",
                "ldr {p}, [x18, #0x58]",
                "ldr {p}, [{p}, {idx}, lsl #3]",
                "add {p}, {p}, :secrel_hi12:{current}",
                concat!($arm, " {value}, [{p}, :secrel_lo12:{current}]"),
                p = out(reg) _, idx = out(reg) _, current = sym CURRENT, $($args)*
            );
        };
    }

    #[inline(always)]
    pub fn get() -> *mut u8 {
        let value;
        // SAFETY: the aligned slot belongs to the calling thread and starts null.
        unsafe {
            access!(
                "mov {value}, qword ptr fs:[{p}]",
                "mov {value}, [{p} + {current}@SECREL32]",
                "ldr",
                value = out(reg) value, options(nostack, readonly, preserves_flags),
            );
        }
        value
    }

    pub fn set(value: *mut u8) -> bool {
        // SAFETY: no other thread can access this thread's slot.
        unsafe {
            access!(
                "mov qword ptr fs:[{p}], {value}",
                "mov [{p} + {current}@SECREL32], {value}",
                "str",
                value = in(reg) value, options(nostack, preserves_flags),
            );
        }
        true
    }
}

#[cfg(target_os = "macos")]
mod slot {
    use super::{KEY, Ordering, exit};
    use core::ptr::null_mut;

    #[inline(always)]
    pub fn get() -> *mut u8 {
        match KEY.load(Ordering::Relaxed) {
            0 => null_mut(),
            // SAFETY: `install` created the key.
            key => unsafe { exit::get(key - 1) },
        }
    }

    pub fn set(value: *mut u8) -> bool {
        match KEY.load(Ordering::Acquire) {
            0 => false,
            key => exit::set(key - 1, value),
        }
    }
}

/// The pointer of this thread.
#[inline(always)]
pub fn get() -> *mut u8 {
    slot::get()
}

/// Changes the pointer of this thread. False if the system has no memory for it.
///
/// On macOS, the hook also runs with a pointer that came from here and not from [`arm`].
pub fn set(value: *mut u8) -> bool {
    slot::set(value)
}

/// Changes the pointer of this thread, and asks for a call of the hook with it.
///
/// False if that is not possible. The pointer is unchanged then.
pub fn arm(value: *mut u8) -> bool {
    match KEY.load(Ordering::Acquire) {
        0 => false,
        key => exit::set(key - 1, value) && slot::set(value),
    }
}
