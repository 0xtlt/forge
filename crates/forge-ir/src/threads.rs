//! Process-wide thread budget and worker pools respecting FIFO, pipe, and
//! Windows semaphore jobservers (`CARGO_MAKEFLAGS` / `MAKEFLAGS` / `MFLAGS`)
//! and `FORGE_CODEGEN_THREADS`.

use std::any::Any;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Duration;

/// How often a pool that could use more threads asks for one.
const POLL: Duration = Duration::from_millis(3);

#[derive(Debug, PartialEq, Eq)]
struct Config {
    /// The most threads one pool uses.
    cap: usize,
    /// The same when the jobserver cannot be opened.
    without_fifo: usize,
    fifo: Option<PathBuf>,
    /// The descriptors of an inherited pipe jobserver: (read, write). They
    /// are not this process's own: [`Pipe::open`] duplicates them.
    pipe: Option<(i32, i32)>,
    /// The name of an inherited Windows named-semaphore jobserver.
    semaphore: Option<String>,
}

fn configure(var: impl Fn(&str) -> Option<String>, cores: usize) -> Config {
    configure_for(var, cores, cfg!(windows))
}

fn configure_for(var: impl Fn(&str) -> Option<String>, cores: usize, windows: bool) -> Config {
    let explicit = var("FORGE_CODEGEN_THREADS").and_then(|v| v.trim().parse().ok()).filter(|&n: &usize| n > 0);
    // The variables jobserver clients read, in their order.
    let flags = ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"].iter().find_map(|name| var(name));
    let auth = flags.as_deref().and_then(|flags| {
        // (As in make, the last one wins.)
        flags.split_whitespace().rev().find_map(|f| f.strip_prefix("--jobserver-auth=").or_else(|| f.strip_prefix("--jobserver-fds=")))
    });
    let shared = auth.is_some() || var("CARGO_MAKEFLAGS").is_some();
    // Under a jobserver no token can be taken from, an extra thread would be
    // one `make -j` does not know of.
    let without_fifo = if auth.is_some() { 1 } else { explicit.unwrap_or(if shared { 1 } else { cores }) };
    let pipe = auth.and_then(|a| {
        let (read, write) = a.split_once(',')?;
        Some((read.trim().parse().ok().filter(|&fd: &i32| fd >= 0)?, write.trim().parse().ok().filter(|&fd: &i32| fd >= 0)?))
    });
    let semaphore = if windows {
        auth.filter(|a| !a.is_empty() && !a.starts_with("fifo:") && !a.contains(',') && !a.contains('\0'))
            .map(str::to_owned)
    } else {
        None
    };
    match auth.and_then(|a| a.strip_prefix("fifo:")) {
        Some(path) => Config { cap: explicit.unwrap_or(cores), without_fifo, fifo: Some(path.into()), pipe: None, semaphore: None },
        None if pipe.is_some() => Config { cap: explicit.unwrap_or(cores), without_fifo, fifo: None, pipe, semaphore: None },
        None if semaphore.is_some() => Config { cap: explicit.unwrap_or(cores), without_fifo, fifo: None, pipe: None, semaphore },
        None => Config { cap: without_fifo, without_fifo, fifo: None, pipe: None, semaphore: None },
    }
}

/// The open file description is this process's own, unlike that of an
/// inherited pipe: not blocking here does not change it for the others.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
fn open_fifo(path: &std::path::Path) -> Option<File> {
    use std::os::unix::fs::{FileTypeExt, OpenOptionsExt};
    let file = File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(path).ok()?;
    file.metadata().is_ok_and(|m| m.file_type().is_fifo()).then_some(file)
}

#[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
fn open_fifo(_: &std::path::Path) -> Option<File> {
    None
}

/// A pipe jobserver shared with cargo and the other rustcs.
///
/// Its open file description is inherited: making it non-blocking here would
/// make it non-blocking for cargo and every sibling too, so it stays as it
/// is, and only a helper thread reads it. A read can still wait for a byte
/// after `poll` said there was one (a sibling can take that one first), and
/// a byte it takes is a token this process must give back before it ends. So:
///
/// * the helper reads only while a pool wants a thread ([`Pipe::want`]) and
///   the process has room for one more: the tokens of the process (`ready`
///   and `taken`) never exceed the extra threads it may run, whatever the
///   number of pools;
/// * when the last pool stops wanting, it does not return before the helper
///   is out of its read: it interrupts the read with `SIGUSR1` (as the
///   `jobserver` crate rustc uses does: in rustc, its handler, which does not
///   restart reads, is already there) until the helper is back, with or
///   without a token, and that token is back in the pipe;
/// * tokens are written back without the lock held.
///
/// Between pools no read is pending and every token is back, so a process
/// that ends once its pools are done keeps none. The calling thread of a pool
/// has the token of the process and never waits for one.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
struct Pipe {
    shared: std::sync::Arc<PipeShared>,
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
struct PipeShared {
    /// This process's own duplicates of the inherited descriptors.
    read: std::os::fd::OwnedFd,
    write: std::os::fd::OwnedFd,
    /// The most tokens the process holds at once: its extra threads.
    room: usize,
    state: Mutex<PipeState>,
    changed: Condvar,
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
#[derive(Default)]
struct PipeState {
    /// The pools that want more threads.
    wanted: usize,
    /// Tokens read and not taken yet: at most `wanted`.
    ready: Vec<u8>,
    /// Tokens taken from `ready` and not given back yet.
    taken: usize,
    /// The helper is in a read, or has a token it is giving back.
    busy: bool,
    helper: Option<JoinHandle<()>>,
    /// The helper must end: the `Pipe` is dropped.
    closing: bool,
    /// The pipe broke: no helper reads it any more.
    closed: bool,
}

/// How often a pool that ends interrupts the helper's read again, in case
/// the signal came just before the read.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
const INTERRUPT_EVERY: Duration = Duration::from_millis(1);

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
enum Got {
    Token(u8),
    Interrupted,
    Closed,
}

/// Whether the handler of `SIGUSR1` now interrupts a read and stays: not the
/// default (which ends the process), not ignored, and neither restarting
/// reads nor reset to the default once it ran (`SA_RESETHAND`: the next
/// signal would end the process). `None` when there is none yet; else the
/// handler too.
///
/// macOS does not report `SA_RESETHAND` (`sigaction` leaves it out of
/// `sa_flags`), so there a handler that passes may still reset itself: see
/// [`interrupts`] for how that is never relied on.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
fn handler() -> Option<(libc::sighandler_t, bool)> {
    // SAFETY: `sigaction` only reports into a live structure.
    unsafe {
        let mut cur: libc::sigaction = std::mem::zeroed();
        if libc::sigaction(libc::SIGUSR1, std::ptr::null(), &mut cur) != 0 {
            return Some((libc::SIG_IGN, false));
        }
        match cur.sa_sigaction {
            libc::SIG_DFL => None,
            libc::SIG_IGN => Some((libc::SIG_IGN, false)),
            action => Some((action, cur.sa_flags & (libc::SA_RESTART | libc::SA_RESETHAND) == 0)),
        }
    }
}

/// The handler of `SIGUSR1` that [`interrupts`] accepted (installed, or
/// found and trusted); `SIG_DFL` until then. A signal is only ever sent to
/// it: one installed since may reset itself even where `sigaction` does not
/// tell (macOS).
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
static ACCEPTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(libc::SIG_DFL);

/// Whether a `SIGUSR1` now goes to the handler [`interrupts`] accepted, and
/// that handler still interrupts a read and stays.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
fn accepted() -> bool {
    matches!(handler(), Some((action, true)) if action != libc::SIG_DFL && action == ACCEPTED.load(Ordering::SeqCst))
}

/// Set by [`trust_existing_sigusr1`].
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
static TRUSTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells this crate that a `SIGUSR1` handler already installed in this
/// process (or installed later by the host, before the first pool) interrupts
/// reads and never resets itself, like the one of the `jobserver` crate that
/// rustc installs. Call it before the first pool.
///
/// Only macOS needs it: there `sigaction` does not report `SA_RESETHAND`, so
/// a handler this crate did not install is not used without it (the pipe
/// jobserver then gives no extra thread) rather than risk a second signal to
/// a handler that reset itself, which would end the process. Elsewhere the
/// flags are checked and this does nothing.
pub fn trust_existing_sigusr1() {
    #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
    TRUSTED.store(true, Ordering::SeqCst);
}

/// Whether `SIGUSR1` interrupts the helper's read: with no handler yet, this
/// installs one that does nothing and does not restart reads (the one of the
/// `jobserver` crate is the same); one that is ignored, restarts reads or
/// resets itself cannot be used, and then there is no helper. On macOS,
/// where a handler that resets itself cannot be told apart, one this did not
/// install is used only after [`trust_existing_sigusr1`]: otherwise no
/// `SIGUSR1` is ever sent.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
fn interrupts() -> bool {
    extern "C" fn nothing(_: libc::c_int) {}
    static INTERRUPTS: OnceLock<bool> = OnceLock::new();
    // SAFETY: `sigaction` with live structures; the handler does nothing.
    *INTERRUPTS.get_or_init(|| {
        let (action, usable) = handler().unwrap_or_else(|| unsafe {
            let mut new: libc::sigaction = std::mem::zeroed();
            new.sa_sigaction = nothing as extern "C" fn(libc::c_int) as libc::sighandler_t;
            libc::sigemptyset(&mut new.sa_mask);
            let installed = libc::sigaction(libc::SIGUSR1, &new, std::ptr::null_mut()) == 0;
            (new.sa_sigaction, installed)
        });
        let usable = usable && (action == nothing as extern "C" fn(libc::c_int) as libc::sighandler_t || cfg!(not(target_vendor = "apple")) || TRUSTED.load(Ordering::SeqCst));
        if usable {
            ACCEPTED.store(action, Ordering::SeqCst);
        }
        usable
    })
}

/// The pipe `fd` is an end of, as `proc_pidfdinfo` describes it: (this end,
/// the other end).
#[cfg(target_vendor = "apple")]
fn pipe_ends(fd: &std::os::fd::OwnedFd) -> Option<(u64, u64)> {
    use std::os::fd::AsRawFd;
    /// `struct pipe_fdinfo` of `<sys/proc_info.h>`: `proc_fileinfo` (24
    /// bytes), then `pipe_info`, whose `vinfo_stat` (136 bytes) comes before
    /// `pipe_handle` and `pipe_peerhandle`.
    #[repr(C)]
    struct PipeFdInfo {
        _fileinfo: [u8; 24],
        _stat: [u8; 136],
        handle: u64,
        peer: u64,
        _status: i32,
        _reserved: i32,
    }
    const PROC_PIDFDPIPEINFO: libc::c_int = 6;
    const SIZE: libc::c_int = size_of::<PipeFdInfo>() as libc::c_int;
    const _: () = assert!(SIZE == 184);
    // SAFETY: plain integers; `proc_pidfdinfo` fills at most `SIZE` bytes.
    unsafe {
        let mut info: PipeFdInfo = std::mem::zeroed();
        let n = libc::proc_pidfdinfo(libc::getpid(), fd.as_raw_fd(), PROC_PIDFDPIPEINFO, (&raw mut info).cast(), SIZE);
        (n == SIZE && info.handle != 0).then_some((info.handle, info.peer))
    }
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
impl PipeShared {
    fn lock(&self) -> std::sync::MutexGuard<'_, PipeState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether the helper should get one more token.
    fn wants(&self, state: &PipeState) -> bool {
        !state.closing && !state.closed && state.ready.len() < state.wanted && state.ready.len() + state.taken < self.room
    }

    /// Never with the lock held. (On a description another process made
    /// non-blocking, a full pipe is waited for: the token is not dropped.)
    fn write(&self, token: u8) {
        use std::os::fd::AsRawFd;
        let fd = self.write.as_raw_fd();
        loop {
            // SAFETY: one byte from a live buffer to a descriptor this owns.
            if unsafe { libc::write(fd, (&raw const token).cast(), 1) } == 1 {
                return;
            }
            match std::io::Error::last_os_error().kind() {
                std::io::ErrorKind::Interrupted => {}
                std::io::ErrorKind::WouldBlock => {
                    let mut poll = libc::pollfd { fd, events: libc::POLLOUT, revents: 0 };
                    // SAFETY: one valid `pollfd`.
                    if unsafe { libc::poll(&mut poll, 1, -1) } < 0 && std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                        return;
                    }
                }
                _ => return,
            }
        }
    }

    /// Waits for a token until `SIGUSR1`. (On a description another process
    /// made non-blocking, `poll` waits instead.)
    fn read(&self) -> Got {
        use std::os::fd::AsRawFd;
        let fd = self.read.as_raw_fd();
        loop {
            let mut token = 0u8;
            // SAFETY: one byte into a live buffer from a descriptor this owns.
            match unsafe { libc::read(fd, (&raw mut token).cast(), 1) } {
                1 => return Got::Token(token),
                0 => return Got::Closed,
                _ => match std::io::Error::last_os_error().kind() {
                    std::io::ErrorKind::Interrupted => return Got::Interrupted,
                    std::io::ErrorKind::WouldBlock => {}
                    _ => return Got::Closed,
                },
            }
            let mut poll = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
            // SAFETY: one valid `pollfd`.
            if unsafe { libc::poll(&mut poll, 1, -1) } < 0 {
                return match std::io::Error::last_os_error().kind() {
                    std::io::ErrorKind::Interrupted => Got::Interrupted,
                    _ => Got::Closed,
                };
            }
        }
    }

    fn helper(&self) {
        // SAFETY: a live signal set; only unblocks `SIGUSR1` on this thread.
        let unblocked = unsafe {
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut set);
            libc::sigaddset(&mut set, libc::SIGUSR1);
            libc::pthread_sigmask(libc::SIG_UNBLOCK, &set, std::ptr::null_mut()) == 0
        };
        let mut state = self.lock();
        if !unblocked {
            // A read nothing could interrupt: none.
            state.closed = true;
            self.changed.notify_all();
            return;
        }
        loop {
            while !state.closing && !self.wants(&state) {
                state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            if state.closing {
                return;
            }
            state.busy = true;
            drop(state);
            let got = self.read();
            state = self.lock();
            match got {
                Got::Token(token) if self.wants(&state) => state.ready.push(token),
                Got::Token(token) => {
                    // Still busy: the pool that waits for the helper waits
                    // for this too.
                    drop(state);
                    self.write(token);
                    state = self.lock();
                }
                Got::Interrupted => {}
                Got::Closed => state.closed = true,
            }
            state.busy = false;
            self.changed.notify_all();
            if state.closed {
                // No token will come: the pools go on with what they have.
                return;
            }
        }
    }

    /// Until the helper is out of its read and has given back what it read,
    /// when no pool wants a token any more.
    ///
    /// If something else changed the handler of `SIGUSR1` since
    /// [`interrupts`] accepted it (to any other handler: one that resets
    /// itself cannot be told apart on macOS), no signal is sent: the helper reads no more after
    /// the read it is in (`closed`), and this returns with it still `busy`.
    fn settle<'a>(&'a self, mut state: std::sync::MutexGuard<'a, PipeState>) -> std::sync::MutexGuard<'a, PipeState> {
        use std::os::unix::thread::JoinHandleExt;
        while state.busy && (state.wanted == 0 || state.closing) {
            if !accepted() {
                state.closed = true;
                break;
            }
            if let Some(helper) = &state.helper {
                // SAFETY: the helper is running while it is busy, and
                // `SIGUSR1` still has the accepted handler, which interrupts
                // its read (checked just above).
                unsafe { libc::pthread_kill(helper.as_pthread_t() as libc::pthread_t, libc::SIGUSR1) };
            }
            state = self.changed.wait_timeout(state, INTERRUPT_EVERY).unwrap_or_else(|e| e.into_inner()).0;
        }
        state
    }
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
impl Pipe {
    /// Only the two ends of one pipe this process has, which it duplicates:
    /// what they are cannot change under it. `room` is the most tokens it
    /// takes at once.
    fn open((read, write): (i32, i32), room: usize) -> Option<Pipe> {
        use std::os::fd::{FromRawFd, OwnedFd};
        if !interrupts() {
            return None;
        }
        // SAFETY: `F_DUPFD_CLOEXEC` on any number only fails or makes a new
        // descriptor, which nothing else owns; the status flags the
        // duplicate shares are left as they are.
        let dup = |fd| unsafe {
            let new = libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0);
            (new >= 0).then(|| OwnedFd::from_raw_fd(new))
        };
        let (read, write) = (dup(read)?, dup(write)?);
        // SAFETY: `fcntl` and `fstat` on a descriptor this owns only report.
        let describe = |fd: &OwnedFd| unsafe {
            use std::os::fd::AsRawFd;
            let mut stat: libc::stat = std::mem::zeroed();
            let flags = libc::fcntl(fd.as_raw_fd(), libc::F_GETFL);
            (flags >= 0 && libc::fstat(fd.as_raw_fd(), &mut stat) == 0 && stat.st_mode & libc::S_IFMT == libc::S_IFIFO).then_some((stat, flags & libc::O_ACCMODE))
        };
        let ((read_stat, read_mode), (write_stat, write_mode)) = (describe(&read)?, describe(&write)?);
        // Both ends of a pipe (and a FIFO) are one inode, except on macOS,
        // where each end of a pipe is one of its own and knows the other.
        let same = (read_stat.st_dev, read_stat.st_ino) == (write_stat.st_dev, write_stat.st_ino);
        #[cfg(target_vendor = "apple")]
        let same = same || matches!((pipe_ends(&read), pipe_ends(&write)), (Some((r, r_peer)), Some((w, w_peer))) if r_peer == w && w_peer == r);
        let readable = matches!(read_mode, libc::O_RDONLY | libc::O_RDWR);
        let writable = matches!(write_mode, libc::O_WRONLY | libc::O_RDWR);
        (same && readable && writable).then(|| Pipe {
            shared: std::sync::Arc::new(PipeShared {
                read,
                write,
                room,
                state: Mutex::new(PipeState::default()),
                changed: Condvar::new(),
            }),
        })
    }

    /// Does not wait.
    fn take(&self) -> Option<u8> {
        let mut state = self.shared.lock();
        let token = state.ready.pop()?;
        state.taken += 1;
        drop(state);
        self.shared.changed.notify_all();
        Some(token)
    }

    /// A token [`Pipe::take`] gave.
    fn give(&self, token: u8) {
        self.shared.write(token);
        self.shared.lock().taken -= 1;
        self.shared.changed.notify_all();
    }

    /// Has the helper read tokens until the guard is dropped.
    fn want(&self) -> Want<'_> {
        let mut state = self.shared.lock();
        state.wanted += 1;
        if state.helper.is_none() && !state.closed {
            let shared = self.shared.clone();
            state.helper = std::thread::Builder::new().name("forge-jobserver".into()).spawn(move || shared.helper()).ok();
        }
        drop(state);
        self.shared.changed.notify_all();
        Want(self)
    }
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
impl Drop for Pipe {
    /// Ends the helper; the descriptors are closed with the last reference.
    fn drop(&mut self) {
        let shared = &self.shared;
        let mut state = shared.lock();
        state.closing = true;
        shared.changed.notify_all();
        let mut state = shared.settle(state);
        let helper = state.helper.take();
        // A helper still in a read nothing can interrupt is left to end on
        // its own (it has its reference to the descriptors).
        let stuck = state.busy;
        let back = std::mem::take(&mut state.ready);
        drop(state);
        for token in back {
            shared.write(token);
        }
        if let Some(helper) = helper.filter(|_| !stuck) {
            let _ = helper.join();
        }
    }
}

/// A pool that wants more threads.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
struct Want<'a>(&'a Pipe);

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
impl Drop for Want<'_> {
    fn drop(&mut self) {
        let shared = &self.0.shared;
        let mut state = shared.lock();
        state.wanted -= 1;
        // Tokens no pool takes go back now, not when the process ends.
        let keep = state.ready.len().min(state.wanted);
        let back = state.ready.split_off(keep);
        // Still the process's until they are in the pipe, as in `give`.
        state.taken += back.len();
        shared.changed.notify_all();
        drop(shared.settle(state));
        for &token in &back {
            shared.write(token);
        }
        if !back.is_empty() {
            shared.lock().taken -= back.len();
            shared.changed.notify_all();
        }
    }
}

#[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
enum Pipe {}

#[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
impl Pipe {
    fn open(_: (i32, i32), _: usize) -> Option<Pipe> {
        None
    }
    fn take(&self) -> Option<u8> {
        match *self {}
    }
    fn give(&self, _: u8) {
        match *self {}
    }
    fn want(&self) {
        match *self {}
    }
}

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;

    pub(super) type Handle = *mut c_void;

    pub(super) const SYNCHRONIZE: u32 = 0x0010_0000;
    pub(super) const SEMAPHORE_MODIFY_STATE: u32 = 0x0002;
    pub(super) const WAIT_OBJECT_0: u32 = 0;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub(super) fn OpenSemaphoreW(dwDesiredAccess: u32, bInheritHandle: i32, lpName: *const u16) -> Handle;
        pub(super) fn WaitForSingleObject(hHandle: Handle, dwMilliseconds: u32) -> u32;
        pub(super) fn ReleaseSemaphore(hSemaphore: Handle, lReleaseCount: i32, lpPreviousCount: *mut i32) -> i32;
        pub(super) fn CloseHandle(hObject: Handle) -> i32;
    }
}

/// A Windows named-semaphore jobserver shared with cargo or make.
///
/// Each token is one count of the semaphore: [`Semaphore::take`] does a
/// non-blocking wait (`dwMilliseconds = 0`), and [`Semaphore::give`] releases
/// one count back. No thread ever blocks on it and no token is held between
/// pools.
#[cfg(windows)]
struct Semaphore {
    handle: win32::Handle,
}

// SAFETY: A Win32 semaphore HANDLE is kernel-synchronized and safe to wait on
// and release concurrently across threads; `CloseHandle` runs only on drop
// when the last `Arc<Semaphore>` is gone.
#[cfg(windows)]
unsafe impl Send for Semaphore {}
#[cfg(windows)]
unsafe impl Sync for Semaphore {}

#[cfg(windows)]
impl Semaphore {
    fn open(name: &str) -> Option<Semaphore> {
        if name.is_empty() || name.contains('\0') {
            return None;
        }
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        // SAFETY: `wide` is a valid NUL-terminated UTF-16 string; `OpenSemaphoreW`
        // returns either a valid semaphore handle owned by this process or NULL.
        let handle = unsafe { win32::OpenSemaphoreW(win32::SYNCHRONIZE | win32::SEMAPHORE_MODIFY_STATE, 0, wide.as_ptr()) };
        (!handle.is_null()).then_some(Semaphore { handle })
    }

    /// Does not wait.
    fn take(&self) -> bool {
        // SAFETY: `self.handle` is a valid open semaphore handle.
        unsafe { win32::WaitForSingleObject(self.handle, 0) == win32::WAIT_OBJECT_0 }
    }

    /// Gives back one token that [`Semaphore::take`] acquired.
    fn give(&self) {
        // SAFETY: `self.handle` is a valid open semaphore handle with `SEMAPHORE_MODIFY_STATE`.
        unsafe {
            win32::ReleaseSemaphore(self.handle, 1, std::ptr::null_mut());
        }
    }
}

#[cfg(windows)]
impl Drop for Semaphore {
    fn drop(&mut self) {
        // SAFETY: `self.handle` is owned by this `Semaphore` and closed once here.
        unsafe {
            win32::CloseHandle(self.handle);
        }
    }
}

#[cfg(not(windows))]
enum Semaphore {}

#[cfg(not(windows))]
impl Semaphore {
    fn open(_: &str) -> Option<Semaphore> {
        None
    }
    fn take(&self) -> bool {
        match *self {}
    }
    fn give(&self) {
        match *self {}
    }
}

struct Budget {
    /// Persistent workers are dropped first so every worker exits before
    /// `fifo` / `pipe` / `semaphore` are closed (matters for non-`'static` test budgets).
    pool: WorkerPool,
    cap: usize,
    /// Threads the pools added to the ones that called them.
    extra: Arc<AtomicUsize>,
    fifo: Option<Arc<File>>,
    pipe: Option<Arc<Pipe>>,
    semaphore: Option<Arc<Semaphore>>,
}

/// The right to run one more thread.
struct Permit {
    extra: Arc<AtomicUsize>,
    fifo: Option<Arc<File>>,
    pipe: Option<Arc<Pipe>>,
    semaphore: Option<Arc<Semaphore>>,
    token: Option<u8>,
}

impl Drop for Permit {
    fn drop(&mut self) {
        if let Some(token) = self.token {
            if let Some(fifo) = &self.fifo {
                let mut f = &**fifo;
                let _ = f.write_all(&[token]);
            } else if let Some(pipe) = &self.pipe {
                pipe.give(token);
            } else if let Some(semaphore) = &self.semaphore {
                semaphore.give();
            }
        }
        self.extra.fetch_sub(1, Ordering::Release);
    }
}

struct RunSync {
    active: AtomicUsize,
    finished: AtomicBool,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    done_lock: Mutex<()>,
    done_cv: Condvar,
    /// Notifies a waiting grower thread as soon as the calling thread or any
    /// worker finishes.
    grow_lock: Mutex<bool>,
    grow_cv: Condvar,
}

impl RunSync {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            active: AtomicUsize::new(0),
            finished: AtomicBool::new(false),
            panic: Mutex::new(None),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
            grow_lock: Mutex::new(false),
            grow_cv: Condvar::new(),
        })
    }

    fn mark_finished(&self) {
        if !self.finished.swap(true, Ordering::Release) {
            *self.grow_lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
            self.grow_cv.notify_all();
        }
    }

    fn worker_done(&self) {
        if self.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _g = self.done_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.done_cv.notify_all();
        }
    }

    fn wait_all(&self) {
        if self.active.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut g = self.done_lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.active.load(Ordering::Acquire) != 0 {
            g = self.done_cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

#[derive(Clone, Copy)]
struct TaskPtr(*const (dyn Fn() + Sync));

// SAFETY: points to a `Sync` closure on the calling thread's stack, alive for
// the entire `Budget::run` call, which joins the grower and waits for
// `sync.active == 0` before returning.
unsafe impl Send for TaskPtr {}

struct Job {
    task: TaskPtr,
    permit: Permit,
    sync: Arc<RunSync>,
}

struct PoolState {
    queue: VecDeque<Job>,
    idle: usize,
    spawned: usize,
    closing: bool,
}

struct PoolInner {
    max_workers: usize,
    state: Mutex<PoolState>,
    wake: Condvar,
}

struct WorkerPool {
    inner: Arc<PoolInner>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl WorkerPool {
    fn new(max_workers: usize) -> Self {
        Self {
            inner: Arc::new(PoolInner {
                max_workers,
                state: Mutex::new(PoolState {
                    queue: VecDeque::new(),
                    idle: 0,
                    spawned: 0,
                    closing: false,
                }),
                wake: Condvar::new(),
            }),
            threads: Mutex::new(Vec::new()),
        }
    }

    fn dispatch(&self, job: Job) {
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let need_spawn = state.queue.len() >= state.idle && state.spawned < self.inner.max_workers && !state.closing;
        if need_spawn {
            state.spawned += 1;
        }
        state.queue.push_back(job);
        if !need_spawn {
            self.inner.wake.notify_one();
            return;
        }
        drop(state);

        let inner = self.inner.clone();
        match std::thread::Builder::new().name("forge-worker".into()).spawn(move || worker_loop(inner)) {
            Ok(handle) => {
                self.threads.lock().unwrap_or_else(|e| e.into_inner()).push(handle);
            }
            Err(_) => {
                let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                state.spawned -= 1;
                if let Some(job) = state.queue.pop_back() {
                    drop(state);
                    // Drop permit before signaling worker_done.
                    let sync = job.sync;
                    drop(job.permit);
                    sync.worker_done();
                } else {
                    self.inner.wake.notify_one();
                }
            }
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            state.closing = true;
            self.inner.wake.notify_all();
        }
        let threads = std::mem::take(&mut *self.threads.lock().unwrap_or_else(|e| e.into_inner()));
        for handle in threads {
            let _ = handle.join();
        }
    }
}

fn worker_loop(inner: Arc<PoolInner>) {
    struct WorkerDone<'a> {
        sync: &'a RunSync,
        permit: Option<Permit>,
    }

    impl Drop for WorkerDone<'_> {
        fn drop(&mut self) {
            // Stop the grower before it can re-acquire the released permit.
            self.sync.mark_finished();
            drop(self.permit.take());
            self.sync.worker_done();
        }
    }

    loop {
        let job = {
            let mut state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = state.queue.pop_front() {
                    break job;
                }
                if state.closing {
                    return;
                }
                state.idle += 1;
                state = inner.wake.wait(state).unwrap_or_else(|e| e.into_inner());
                state.idle -= 1;
            }
        };
        let Job { task, permit, sync } = job;
        let _done = WorkerDone { sync: &sync, permit: Some(permit) };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: `Budget::run` waits for `sync.active == 0` before returning.
            unsafe { (*task.0)() };
        }));
        if let Err(payload) = res {
            let mut slot = sync.panic.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(payload);
            } else {
                drop(slot);
                if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(payload))) {
                    // This payload may also panic when dropped. Keep the worker alive.
                    std::mem::forget(payload);
                }
            }
        }
    }
}

impl Budget {
    fn new(config: Config) -> Budget {
        let fifo = config.fifo.as_deref().and_then(open_fifo).map(Arc::new);
        let pipe = if fifo.is_none() { config.pipe.and_then(|fds| Pipe::open(fds, config.cap.saturating_sub(1))).map(Arc::new) } else { None };
        let semaphore = if fifo.is_none() && pipe.is_none() { config.semaphore.as_deref().and_then(Semaphore::open).map(Arc::new) } else { None };
        let cap = if fifo.is_some() || pipe.is_some() || semaphore.is_some() { config.cap } else { config.without_fifo };
        Budget {
            pool: WorkerPool::new(cap.saturating_sub(1)),
            cap,
            extra: Arc::new(AtomicUsize::new(0)),
            fifo,
            pipe,
            semaphore,
        }
    }

    fn make_permit(&self, token: Option<u8>) -> Permit {
        Permit {
            extra: self.extra.clone(),
            fifo: self.fifo.clone(),
            pipe: self.pipe.clone(),
            semaphore: self.semaphore.clone(),
            token,
        }
    }

    /// Does not wait.
    fn try_permit(&self) -> Option<Permit> {
        self.extra.try_update(Ordering::Acquire, Ordering::Relaxed, |n| (n + 1 < self.cap).then_some(n + 1)).ok()?;
        let mut permit = self.make_permit(None);
        if let Some(fifo) = &self.fifo {
            let mut f = &**fifo;
            let mut byte = [0];
            match f.read(&mut byte) {
                Ok(1) => permit.token = Some(byte[0]),
                _ => return None,
            }
        } else if let Some(pipe) = &self.pipe {
            permit.token = Some(pipe.take()?);
        } else if let Some(semaphore) = &self.semaphore {
            if !semaphore.take() {
                return None;
            }
            permit.token = Some(0);
        }
        Some(permit)
    }

    /// Acquire up to `want` permits without blocking (single syscall for FIFO).
    fn try_permits(&self, want: usize, out: &mut Vec<Permit>) {
        if want == 0 {
            return;
        }
        let available = |n| self.cap.saturating_sub(1).saturating_sub(n);
        let Ok(previous) = self.extra.try_update(Ordering::Acquire, Ordering::Relaxed, |n| {
            let take = want.min(available(n));
            (take != 0).then_some(n + take)
        }) else {
            return;
        };
        let reserved = want.min(available(previous));
        if let Some(fifo) = &self.fifo {
            let mut buf = [0u8; 64];
            let mut left = reserved;
            let mut got = 0usize;
            let mut f = &**fifo;
            while left > 0 {
                let chunk = left.min(buf.len());
                match f.read(&mut buf[..chunk]) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        for &tok in &buf[..n] {
                            out.push(self.make_permit(Some(tok)));
                        }
                        got += n;
                        left -= n;
                        if n < chunk {
                            break;
                        }
                    }
                }
            }
            if got < reserved {
                self.extra.fetch_sub(reserved - got, Ordering::Release);
            }
        } else if let Some(pipe) = &self.pipe {
            let mut got = 0usize;
            for _ in 0..reserved {
                match pipe.take() {
                    Some(tok) => {
                        out.push(self.make_permit(Some(tok)));
                        got += 1;
                    }
                    None => break,
                }
            }
            if got < reserved {
                self.extra.fetch_sub(reserved - got, Ordering::Release);
            }
        } else if let Some(semaphore) = &self.semaphore {
            let mut got = 0usize;
            for _ in 0..reserved {
                if semaphore.take() {
                    out.push(self.make_permit(Some(0)));
                    got += 1;
                } else {
                    break;
                }
            }
            if got < reserved {
                self.extra.fetch_sub(reserved - got, Ordering::Release);
            }
        } else {
            for _ in 0..reserved {
                out.push(self.make_permit(None));
            }
        }
    }

    /// `f` on a thread of its own, which has its permit until it ends.
    fn try_spawn<T: Send + 'static>(&'static self, f: impl FnOnce() -> T + Send + 'static) -> Option<JoinHandle<T>> {
        let permit = self.try_permit()?;
        std::thread::Builder::new()
            .spawn(move || {
                let _permit = permit;
                f()
            })
            .ok()
    }

    fn run(&self, max: usize, worker: impl Fn() + Sync) -> usize {
        let max = max.min(self.cap);
        if max <= 1 {
            worker();
            return 1;
        }
        let sync = RunSync::new();
        let started = AtomicUsize::new(1);
        let task_ref: &(dyn Fn() + Sync) = &worker;
        // Erase lifetime for dispatch into the persistent worker pool.
        // SAFETY: `WaitAll` below guarantees `sync.wait_all()` runs before
        // `Budget::run` exits on both normal return and unwind.
        let task_ptr = TaskPtr(unsafe {
            std::mem::transmute::<*const (dyn Fn() + Sync), *const (dyn Fn() + Sync)>(task_ref as *const _)
        });

        let dispatch_permits = |permits: &mut Vec<Permit>| {
            for permit in permits.drain(..) {
                started.fetch_add(1, Ordering::Relaxed);
                sync.active.fetch_add(1, Ordering::AcqRel);
                self.pool.dispatch(Job { task: task_ptr, permit, sync: sync.clone() });
            }
        };

        let want = self.pipe.as_deref().map(Pipe::want);
        let mut permits = Vec::with_capacity(max - 1);
        self.try_permits(max - 1, &mut permits);
        dispatch_permits(&mut permits);

        struct WaitAll<'a>(&'a RunSync);
        impl Drop for WaitAll<'_> {
            fn drop(&mut self) {
                self.0.mark_finished();
                self.0.wait_all();
            }
        }
        struct MarkFinished<'a>(&'a RunSync);
        impl Drop for MarkFinished<'_> {
            fn drop(&mut self) {
                self.0.mark_finished();
            }
        }

        // Declared outside `std::thread::scope` so that if a grower thread is
        // spawned, `scope` joins the grower (after `_mark` signals it) BEFORE
        // `_wait` waits for all dispatched pool workers to finish.
        let _wait = WaitAll(&sync);

        let caller_res = if started.load(Ordering::Relaxed) < max {
            let sync_ref = &sync;
            let started_ref = &started;
            std::thread::scope(|s| {
                s.spawn(move || {
                    let _want = want;
                    let mut more = Vec::new();
                    let mut over = sync_ref.grow_lock.lock().unwrap_or_else(|e| e.into_inner());
                    while !*over && started_ref.load(Ordering::Relaxed) < max {
                        over = sync_ref.grow_cv.wait_timeout(over, POLL).unwrap_or_else(|e| e.into_inner()).0;
                        if *over {
                            break;
                        }
                        let cur = started_ref.load(Ordering::Relaxed);
                        if cur < max {
                            self.try_permits(max - cur, &mut more);
                            for permit in more.drain(..) {
                                started_ref.fetch_add(1, Ordering::Relaxed);
                                sync_ref.active.fetch_add(1, Ordering::AcqRel);
                                self.pool.dispatch(Job { task: task_ptr, permit, sync: sync_ref.clone() });
                            }
                        }
                    }
                });
                let _mark = MarkFinished(&sync);
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(&worker))
            })
        } else {
            #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
            drop(want);
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(&worker))
        };

        drop(_wait);

        // `WaitAll` has dropped, so all pool workers have finished and released
        // their permits.
        if let Err(payload) = caller_res {
            std::panic::resume_unwind(payload);
        }
        if let Some(payload) = sync.panic.lock().unwrap_or_else(|e| e.into_inner()).take() {
            std::panic::resume_unwind(payload);
        }
        started.load(Ordering::Relaxed)
    }
}

fn budget() -> &'static Budget {
    static BUDGET: OnceLock<Budget> = OnceLock::new();
    BUDGET.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        Budget::new(configure(|name| std::env::var(name).ok().filter(|v| !v.is_empty()), cores))
    })
}

/// The most threads a pool of this process can have. One: there is no
/// point in preparing work for several.
pub fn limit() -> usize {
    budget().cap
}

/// Runs `worker` on the calling thread and, while the process has threads to
/// spare, on others: at most `max` in all. `worker` takes its work from a
/// queue the threads share and returns when there is none left: the number of
/// threads can be one, and can grow until the calling thread returns from it.
/// Returns how many there were.
pub fn run(max: usize, worker: impl Fn() + Sync) -> usize {
    budget().run(max, worker)
}

/// Runs `f` ahead, on another thread, if the process has one to spare now.
/// The pools `f` runs count that thread as their calling one.
pub fn try_spawn<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<JoinHandle<T>> {
    budget().try_spawn(f)
}

/// [`run`] on exactly `threads` threads: for a caller that was told how many.
pub fn run_exactly(threads: usize, worker: impl Fn() + Sync) {
    std::thread::scope(|s| {
        for _ in 1..threads {
            s.spawn(&worker);
        }
        worker();
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(vars: &[(&str, &str)]) -> Config {
        configure(|name| vars.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string()), 14)
    }

    fn config_for(vars: &[(&str, &str)], windows: bool) -> Config {
        configure_for(|name| vars.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string()), 14, windows)
    }

    fn observe(budget: &Budget, max: usize, items: usize) -> (usize, usize) {
        let (next, active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
        let used = budget.run(max, || {
            while next.fetch_add(1, Ordering::Relaxed) < items {
                peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(5));
                active.fetch_sub(1, Ordering::SeqCst);
            }
        });
        assert_eq!(budget.extra.load(Ordering::SeqCst), 0);
        (used, peak.into_inner())
    }

    #[test]
    fn jobserver_config_parsing() {
        let pipe = |cap| Config { cap, without_fifo: 1, fifo: None, pipe: Some((3, 4)), semaphore: None };
        let sem = |name: &str, cap| Config { cap, without_fifo: 1, fifo: None, pipe: None, semaphore: Some(name.into()) };
        let fifo = |p: &str, cap| Config { cap, without_fifo: 1, fifo: Some(p.into()), pipe: None, semaphore: None };
        let one = Config { cap: 1, without_fifo: 1, fifo: None, pipe: None, semaphore: None };

        assert_eq!((config(&[]).cap, config(&[("CARGO_MAKEFLAGS", "-j")]).cap, config(&[("MAKEFLAGS", "k")]).cap, config(&[("FORGE_CODEGEN_THREADS", "3")]).cap), (14, 1, 14, 3));
        assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3"), ("CARGO_MAKEFLAGS", "-j")]).cap, 3);
        assert_eq!(config(&[("CARGO_MAKEFLAGS", "--jobserver-auth=3,4"), ("MAKEFLAGS", "--jobserver-auth=fifo:/x")]), pipe(14));
        assert_eq!(config(&[("CARGO_MAKEFLAGS", "-j --jobserver-fds=3,4 --jobserver-auth=fifo:/x/y")]), fifo("/x/y", 14));
        assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3"), ("MAKEFLAGS", "--jobserver-auth=fifo:/x/y")]), fifo("/x/y", 3));
        for flags in ["--jobserver-auth=3,4", "--jobserver-fds=3,4", "-j --jobserver-fds=3,4 --jobserver-auth=3,4"] {
            for var in ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"] {
                assert_eq!(config(&[(var, flags)]), pipe(14));
                assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3"), (var, flags)]), pipe(3));
                assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3"), (var, "--jobserver-auth=")]), one);
            }
        }
        for bad in ["0", "many", "-1"] {
            assert_eq!(config(&[("FORGE_CODEGEN_THREADS", bad), ("CARGO_MAKEFLAGS", "--jobserver-auth=3,4")]), pipe(14));
        }
        // Windows semaphore parsing vs Unix rejection.
        for flags in ["--jobserver-auth=sem_1", "--jobserver-fds=sem_1", "--jobserver-fds=3,4 --jobserver-auth=sem_1"] {
            assert_eq!(config_for(&[("CARGO_MAKEFLAGS", flags)], true), sem("sem_1", 14));
            assert_eq!(config_for(&[("FORGE_CODEGEN_THREADS", "4"), ("CARGO_MAKEFLAGS", flags)], true), sem("sem_1", 4));
            assert_eq!(config_for(&[("FORGE_CODEGEN_THREADS", "4"), ("CARGO_MAKEFLAGS", flags)], false), one);
        }
        for bad in ["--jobserver-auth=", "--jobserver-auth=bad\0sem", "--jobserver-auth=a,b", "--jobserver-auth=-1,4"] {
            assert_eq!(config_for(&[("FORGE_CODEGEN_THREADS", "4"), ("CARGO_MAKEFLAGS", bad)], true), one);
        }
        // Unopenable jobservers fall back to cap 1.
        assert_eq!(Budget::new(fifo("/nonexistent/fifo", 14)).cap, 1);
        assert_eq!(Budget::new(Config { cap: 14, without_fifo: 1, fifo: None, pipe: Some((1_000_000, 1_000_001)), semaphore: None }).cap, 1);
        assert_eq!(Budget::new(sem("forge_ir_nonexistent_sem", 14)).cap, 1);
    }

    #[test]
    fn budget_bounds_nesting_spawn_and_panics() {
        let plain = |cap| Budget::new(Config { cap, without_fifo: cap, fifo: None, pipe: None, semaphore: None });
        assert_eq!(observe(&plain(1), 14, 4), (1, 1));
        let b3 = plain(3);
        let (used, peak) = observe(&b3, 14, 30);
        assert!(used == 3 && peak <= 3);
        assert_eq!(observe(&b3, 2, 10).0, 2);

        // Contending batch reservations stay within budget.
        let b2 = plain(2);
        let barrier = std::sync::Barrier::new(4);
        let acquired = AtomicUsize::new(0);
        std::thread::scope(|s| {
            let (b2, barrier, acquired) = (&b2, &barrier, &acquired);
            let hs: Vec<_> = (0..4).map(|id| s.spawn(move || {
                let (mut ok, mut permits) = (true, Vec::with_capacity(1));
                for _ in 0..256 {
                    barrier.wait();
                    b2.try_permits(2, &mut permits);
                    acquired.fetch_add(permits.len(), Ordering::Relaxed);
                    barrier.wait();
                    if id == 0 {
                        ok &= acquired.swap(0, Ordering::Relaxed) == 1 && b2.extra.load(Ordering::Relaxed) == 1;
                    }
                    barrier.wait();
                    permits.clear();
                }
                ok
            })).collect();
            for h in hs { assert!(h.join().unwrap()); }
        });
        assert_eq!(b2.extra.load(Ordering::Relaxed), 0);

        // Nested pools share one budget.
        let b4 = plain(4);
        let (outer, active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
        b4.run(4, || while outer.fetch_add(1, Ordering::Relaxed) < 8 {
            let inner = AtomicUsize::new(0);
            b4.run(14, || while inner.fetch_add(1, Ordering::Relaxed) < 8 {
                peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(1));
                active.fetch_sub(1, Ordering::SeqCst);
            });
        });
        assert!(peak.into_inner() <= 4 && b4.extra.load(Ordering::SeqCst) == 0);

        // try_spawn holds a permit until completion (including panic).
        let leak = |cap| -> &'static Budget { Box::leak(Box::new(plain(cap))) };
        assert!(leak(1).try_spawn(|| ()).is_none());
        let two = leak(2);
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let ahead = two.try_spawn(move || wait.recv().is_ok()).unwrap();
        assert!(two.try_spawn(|| ()).is_none());
        assert_eq!(two.run(8, || std::thread::sleep(Duration::from_millis(5))), 1);
        go.send(()).unwrap();
        assert!(ahead.join().unwrap() && two.extra.load(Ordering::SeqCst) == 0);
        assert!(two.try_spawn(|| panic!("expected")).unwrap().join().is_err() && two.extra.load(Ordering::SeqCst) == 0);

        // Panicking worker propagates and returns permits; redundant panic payload drop does not strand jobs.
        let first = AtomicUsize::new(0);
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| b3.run(8, || if first.fetch_add(1, Ordering::SeqCst) == 0 { panic!("expected"); }))).is_err());
        assert_eq!(b3.extra.load(Ordering::SeqCst), 0);

        struct PanicsOnDrop;
        impl Drop for PanicsOnDrop { fn drop(&mut self) { panic!("drop"); } }
        static P_TASK: &(dyn Fn() + Sync) = &|| std::panic::panic_any(PanicsOnDrop);
        static F_TASK: &(dyn Fn() + Sync) = &|| {};
        let sync = RunSync::new();
        *sync.panic.lock().unwrap() = Some(Box::new("first"));
        sync.active.store(2, Ordering::Relaxed);
        let inner = b3.pool.inner.clone();
        {
            let mut st = inner.state.lock().unwrap();
            for task in [P_TASK, F_TASK] {
                st.queue.push_back(Job { task: TaskPtr(task), permit: b3.try_permit().unwrap(), sync: sync.clone() });
            }
            st.closing = true;
        }
        worker_loop(inner);
        assert_eq!((sync.active.load(Ordering::Relaxed), sync.finished.load(Ordering::Relaxed), b3.extra.load(Ordering::Relaxed)), (0, true, 0));
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    mod unix_tests {
        use super::*;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        use std::os::unix::process::CommandExt;

        fn pipe() -> (OwnedFd, OwnedFd) {
            let mut fds = [0; 2];
            // SAFETY: two descriptors into a live array, owned immediately.
            unsafe { assert_eq!(libc::pipe(fds.as_mut_ptr()), 0); (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) }
        }
        fn write_fd(fd: &OwnedFd, bytes: &[u8]) {
            // SAFETY: live buffer.
            assert_eq!(unsafe { libc::write(fd.as_raw_fd(), bytes.as_ptr().cast(), bytes.len()) }, bytes.len() as isize);
        }

        struct Jobserver { read: OwnedFd, write: OwnedFd }
        impl Jobserver {
            fn new(tokens: &[u8]) -> Self { let (read, write) = pipe(); write_fd(&write, tokens); Self { read, write } }
            fn fds(&self) -> (i32, i32) { (self.read.as_raw_fd(), self.write.as_raw_fd()) }
            fn count(&self) -> usize {
                let mut n: libc::c_int = 0;
                // SAFETY: FIONREAD into live c_int.
                assert_eq!(unsafe { libc::ioctl(self.read.as_raw_fd(), libc::FIONREAD, &mut n) }, 0);
                n as usize
            }
            fn take(&self) -> u8 {
                let mut b = 0u8;
                // SAFETY: 1 byte into live buffer.
                assert_eq!(unsafe { libc::read(self.read.as_raw_fd(), (&raw mut b).cast(), 1) }, 1);
                b
            }
            fn tokens(&self) -> Vec<u8> {
                let mut t: Vec<u8> = (0..self.count()).map(|_| self.take()).collect();
                write_fd(&self.write, &t);
                t.sort();
                t
            }
        }

        fn assert_settled(budget: &Budget) {
            if let Some(p) = &budget.pipe {
                let s = p.shared.lock();
                assert!(!s.busy && (s.wanted, s.ready.len(), s.taken) == (0, 0, 0));
            }
        }
        fn pipe_config(fds: (i32, i32), vars: &[(&str, &str)]) -> Config {
            let flags = format!("-j --jobserver-fds={0},{1} --jobserver-auth={0},{1}", fds.0, fds.1);
            let mut v = vars.to_vec();
            v.push(("CARGO_MAKEFLAGS", &flags));
            config(&v)
        }

        #[test]
        fn fifo_jobserver_tokens_and_late_arrival() {
            let path = std::env::temp_dir().join(format!("forge-ir-threads-{}", std::process::id()));
            let _ = std::fs::remove_file(&path);
            assert!(std::process::Command::new("mkfifo").arg(&path).status().unwrap().success());
            let mut server = open_fifo(&path).unwrap();
            let budget = Budget::new(Config { cap: 14, without_fifo: 1, fifo: Some(path.clone()), pipe: None, semaphore: None });
            assert_eq!(observe(&budget, 8, 4), (1, 1));
            server.write_all(b"ab").unwrap();
            let (used, peak) = observe(&budget, 8, 40);
            assert!(used == 3 && peak <= 3);
            let mut back = [0; 8];
            assert_eq!(server.read(&mut back).unwrap(), 2);
            back[..2].sort();
            assert_eq!(&back[..2], b"ab");
            let late = std::thread::scope(|s| {
                s.spawn(|| { std::thread::sleep(Duration::from_millis(30)); (&server).write_all(b"c").unwrap(); });
                observe(&budget, 8, 40)
            });
            assert_eq!(late.0, 2);
            assert_eq!(server.read(&mut back).unwrap(), 1);
            std::fs::remove_file(path).unwrap();
        }

        #[test]
        fn pipe_jobserver_tokens_validation_contention_empty_and_panic() {
            // Validation of pipe fd pairs and FD_CLOEXEC duplication.
            let (one, other) = (Jobserver::new(b""), Jobserver::new(b""));
            let (read, write) = one.fds();
            let file = File::open(std::env::current_exe().unwrap()).unwrap();
            assert!(Pipe::open((read, write), 3).is_some());
            assert!(Pipe::open((read, other.write.as_raw_fd()), 3).is_none());
            assert!(Pipe::open((write, read), 3).is_none());
            assert!(Pipe::open((read, file.as_raw_fd()), 3).is_none());
            // SAFETY: fcntl query on owned fds.
            let flags = |fd| unsafe { (libc::fcntl(fd, libc::F_GETFL), libc::fcntl(fd, libc::F_GETFD)) };
            let before = (flags(read), flags(write));
            let p = Pipe::open((read, write), 3).unwrap();
            let own = (p.shared.read.as_raw_fd(), p.shared.write.as_raw_fd());
            assert!(own.0 != read && own.1 != write && (flags(own.0).1 & libc::FD_CLOEXEC != 0) && (flags(own.1).1 & libc::FD_CLOEXEC != 0));
            drop(p);
            assert_eq!((flags(read), flags(write)), before);

            // Normal token use + FORGE_CODEGEN_THREADS cap.
            let js = Jobserver::new(b"abc");
            let budget = Budget::new(pipe_config(js.fds(), &[]));
            let (used, peak) = observe(&budget, 8, 80);
            assert!(used == 4 && (2..=4).contains(&peak));
            assert_settled(&budget);
            assert_eq!(js.tokens(), b"abc");
            let capped = Budget::new(pipe_config(js.fds(), &[("FORGE_CODEGEN_THREADS", "2")]));
            let (used, peak) = observe(&capped, 8, 40);
            assert!(used == 2 && peak <= 2);
            assert_settled(&capped);

            // Empty pipe never stalls, late token arrives, settled helper leaves subsequent tokens untouched.
            let empty = Jobserver::new(b"");
            let eb = Budget::new(pipe_config(empty.fds(), &[]));
            assert_eq!(observe(&eb, 8, 4), (1, 1));
            assert_settled(&eb);
            let late = std::thread::scope(|s| {
                s.spawn(|| { std::thread::sleep(Duration::from_millis(30)); write_fd(&empty.write, b"x"); });
                observe(&eb, 8, 40)
            });
            assert_eq!(late.0, 2);
            assert_settled(&eb);
            assert_eq!(empty.tokens(), b"x");

            // Panicking worker returns all tokens.
            let pjs = Jobserver::new(b"ab");
            let pb = Budget::new(pipe_config(pjs.fds(), &[]));
            let (next, active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
            let main = std::thread::current().id();
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pb.run(8, || {
                while next.fetch_add(1, Ordering::SeqCst) < 200 {
                    peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(2));
                    active.fetch_sub(1, Ordering::SeqCst);
                    if std::thread::current().id() != main && peak.load(Ordering::SeqCst) == 3 { panic!("expected"); }
                }
            }))).is_err());
            assert_eq!((peak.into_inner(), pb.extra.load(Ordering::SeqCst)), (3, 0));
            assert_settled(&pb);
            assert_eq!(pjs.tokens(), b"ab");
        }

        const SIGNAL_CHILD: &str = "FORGE_IR_THREADS_TEST_SIGNAL_CHILD";

        fn in_child(test_fn: &str, js: &Jobserver, block: bool) {
            let (r, w) = js.fds();
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            let full = format!("{}::{test_fn}", module_path!().split_once("::").unwrap().1);
            cmd.args([full.as_str(), "--exact", "--test-threads=1", "--nocapture"])
                .env(SIGNAL_CHILD, format!("{r},{w}"))
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            if block {
                // SAFETY: async-signal-safe sigprocmask between fork and exec.
                unsafe {
                    cmd.pre_exec(|| {
                        let mut set: libc::sigset_t = std::mem::zeroed();
                        libc::sigemptyset(&mut set);
                        libc::sigaddset(&mut set, libc::SIGUSR1);
                        if libc::sigprocmask(libc::SIG_BLOCK, &set, std::ptr::null_mut()) == 0 { Ok(()) } else { Err(std::io::Error::last_os_error()) }
                    });
                }
            }
            let mut child = cmd.spawn().unwrap();
            let deadline = std::time::Instant::now() + Duration::from_secs(30);
            let status = loop {
                if let Some(st) = child.try_wait().unwrap() { break Some(st); }
                if std::time::Instant::now() > deadline { let _ = child.kill(); let _ = child.wait(); break None; }
                std::thread::sleep(Duration::from_millis(5));
            };
            let mut out = String::new();
            let _ = child.stdout.take().unwrap().read_to_string(&mut out);
            let _ = child.stderr.take().unwrap().read_to_string(&mut out);
            assert!(status.is_some_and(|s| s.success()), "{status:?}\n{out}");
        }

        fn signal_child() -> Option<(i32, i32)> {
            let fds = std::env::var(SIGNAL_CHILD).ok()?;
            let (r, w) = fds.split_once(',')?;
            Some((r.parse().unwrap(), w.parse().unwrap()))
        }

        fn run_until_helper_interrupted(budget: &Budget) {
            let pipe = budget.pipe.as_ref().expect("pipe jobserver");
            let main = std::thread::current().id();
            let started = AtomicBool::new(false);
            let used = budget.run(8, || {
                if std::thread::current().id() == main {
                    loop {
                        let st = pipe.shared.lock();
                        assert!(!st.closed);
                        if started.load(Ordering::SeqCst) && st.busy { break; }
                        drop(st);
                        std::thread::sleep(Duration::from_millis(1));
                    }
                } else {
                    started.store(true, Ordering::SeqCst);
                    let mut st = pipe.shared.lock();
                    while !st.closed && (st.wanted > 0 || st.busy) {
                        st = pipe.shared.changed.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                }
            });
            assert_eq!(used, 2);
            assert_settled(budget);
        }

        #[test]
        fn sigusr1_blocked_and_trusted_handlers_interrupt_helper() {
            if let Some(fds) = signal_child() {
                let budget: &'static Budget = Box::leak(Box::new(Budget::new(Config { cap: 14, without_fifo: 1, fifo: None, pipe: Some(fds), semaphore: None })));
                assert!(budget.pipe.is_some());
                for _ in 0..3 { run_until_helper_interrupted(budget); }
                return;
            }
            let js = Jobserver::new(b"a");
            in_child("sigusr1_blocked_and_trusted_handlers_interrupt_helper", &js, true);
            assert_eq!(js.tokens(), b"a");
        }

        #[test]
        fn sigusr1_resethand_handler_is_never_signalled() {
            if let Some(fds) = signal_child() {
                static SIGNALS: AtomicUsize = AtomicUsize::new(0);
                extern "C" fn once(_: libc::c_int) { SIGNALS.fetch_add(1, Ordering::SeqCst); }
                // SAFETY: installs simple atomic-incrementing SIGUSR1 handler.
                unsafe {
                    let mut action: libc::sigaction = std::mem::zeroed();
                    action.sa_sigaction = once as extern "C" fn(libc::c_int) as libc::sighandler_t;
                    action.sa_flags = libc::SA_RESETHAND;
                    libc::sigemptyset(&mut action.sa_mask);
                    assert_eq!(libc::sigaction(libc::SIGUSR1, &action, std::ptr::null_mut()), 0);
                }
                let budget: &'static Budget = Box::leak(Box::new(Budget::new(Config { cap: 14, without_fifo: 1, fifo: None, pipe: Some(fds), semaphore: None })));
                assert!(budget.pipe.is_none() && budget.cap == 1);
                assert_eq!(observe(budget, 8, 10), (1, 1));
                assert_eq!(SIGNALS.load(Ordering::SeqCst), 0);
                return;
            }
            let js = Jobserver::new(b"abc");
            in_child("sigusr1_resethand_handler_is_never_signalled", &js, false);
            assert_eq!(js.tokens(), b"abc");
        }
    }

    #[cfg(windows)]
    mod win_tests {
        use super::*;
        const WAIT_TIMEOUT: u32 = 0x0000_0102;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CreateSemaphoreW(a: *mut std::ffi::c_void, init: i32, max: i32, name: *const u16) -> win32::Handle;
        }
        struct WinJobserver { name: String, handle: win32::Handle }
        // SAFETY: Win32 semaphore HANDLE is kernel-synchronized.
        unsafe impl Send for WinJobserver {}
        unsafe impl Sync for WinJobserver {}
        impl WinJobserver {
            fn new(initial: i32, max: i32) -> Self {
                static NEXT: AtomicUsize = AtomicUsize::new(0);
                let name = format!("forge_ir_threads_test_{}_{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
                let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
                // SAFETY: valid NUL-terminated UTF-16 string.
                let handle = unsafe { CreateSemaphoreW(std::ptr::null_mut(), initial, max, wide.as_ptr()) };
                assert!(!handle.is_null());
                Self { name, handle }
            }
            fn release(&self, count: i32) {
                // SAFETY: owned semaphore handle.
                assert_ne!(unsafe { win32::ReleaseSemaphore(self.handle, count, std::ptr::null_mut()) }, 0);
            }
            fn assert_count(&self, expected: usize) {
                for _ in 0..expected {
                    assert_eq!(unsafe { win32::WaitForSingleObject(self.handle, 0) }, win32::WAIT_OBJECT_0);
                }
                let extra = unsafe { win32::WaitForSingleObject(self.handle, 0) };
                if expected > 0 { self.release(expected as i32); }
                assert_eq!(extra, WAIT_TIMEOUT);
            }
        }
        impl Drop for WinJobserver {
            fn drop(&mut self) { unsafe { win32::CloseHandle(self.handle); } }
        }
        fn sem_config(name: &str, vars: &[(&str, &str)]) -> Config {
            let flags = format!("-j --jobserver-auth={name}");
            let mut v = vars.to_vec();
            v.push(("CARGO_MAKEFLAGS", &flags));
            config(&v)
        }
        #[test]
        fn semaphore_tokens_cap_and_panic_return() {
            let js = WinJobserver::new(0, 8);
            let b = Budget::new(sem_config(&js.name, &[]));
            assert!(b.semaphore.is_some() && b.cap == 14);
            assert_eq!(observe(&b, 8, 4), (1, 1));
            js.release(2);
            let (used, peak) = observe(&b, 8, 40);
            assert!(used == 3 && peak <= 3);
            js.assert_count(2);
            let capped = Budget::new(sem_config(&js.name, &[("FORGE_CODEGEN_THREADS", "2")]));
            assert_eq!(observe(&capped, 8, 40).0, 2);
            js.assert_count(2);
            assert!(Semaphore::open("").is_none() && Semaphore::open("bad\0name").is_none());
        }
    }
}
