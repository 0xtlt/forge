//! How many threads this process may use, and the worker pools that stay
//! within it.
//!
//! The backend usually runs in one of many rustc processes. A pool with a
//! thread per core in each of them is cores x rustcs threads, so every pool
//! of the backend goes through [`run`], which only uses the threads
//! the process was given:
//!
//! * under a FIFO jobserver (`CARGO_MAKEFLAGS=--jobserver-auth=fifo:...`:
//!   what `forge` gives each rustc, and GNU make 4.4), one thread per token
//!   besides the calling thread. Workers join as tokens become available and
//!   give them back when they are done;
//! * under the pipe jobserver plain cargo makes (`--jobserver-auth=R,W`), the
//!   same, with the tokens read by a helper thread (see [`Pipe`]): the pipe
//!   is shared with cargo and the other rustcs, so its descriptors stay
//!   blocking, and only the helper ever waits on them. With
//!   `FORGE_NO_JOBSERVER_THREADS=1`, the calling thread only, as before;
//! * under any other jobserver, the calling thread only;
//! * without a jobserver, every core, shared by all the pools of the process.
//!
//! `FORGE_CODEGEN_THREADS=<n>` is the limit where there can be extra threads:
//! under a FIFO or pipe jobserver, they still need tokens, and under any
//! other one there are none to be had, whatever the variable says.
//!
//! What is compiled does not depend on any of this.

use std::fs::File;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Duration;

/// How often a pool that could use more threads asks for one.
const POLL: Duration = Duration::from_millis(2);

#[derive(Debug, PartialEq, Eq)]
struct Config {
    /// The most threads one pool uses.
    cap: usize,
    /// The same when `fifo` cannot be opened.
    without_fifo: usize,
    fifo: Option<PathBuf>,
    /// The descriptors of an inherited pipe jobserver: (read, write).
    pipe: Option<(i32, i32)>,
}

fn configure(var: impl Fn(&str) -> Option<String>, cores: usize) -> Config {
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
    // The A/B switch back to one thread on a pipe.
    let pipe_threads = var("FORGE_NO_JOBSERVER_THREADS").is_none_or(|v| v.trim() == "0");
    let pipe = auth.filter(|_| pipe_threads).and_then(|a| {
        let (read, write) = a.split_once(',')?;
        Some((read.trim().parse().ok().filter(|&fd: &i32| fd >= 0)?, write.trim().parse().ok().filter(|&fd: &i32| fd >= 0)?))
    });
    match auth.and_then(|a| a.strip_prefix("fifo:")) {
        Some(path) => Config { cap: explicit.unwrap_or(cores), without_fifo, fifo: Some(path.into()), pipe: None },
        None if pipe.is_some() => Config { cap: explicit.unwrap_or(cores), without_fifo, fifo: None, pipe },
        None => Config { cap: without_fifo, without_fifo, fifo: None, pipe: None },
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
/// Its descriptors are inherited, and so is their open file description:
/// making them non-blocking here would make them non-blocking for cargo and
/// every sibling too, so they stay as they are. Only a helper thread reads
/// them, and only while a pool wants more threads ([`Pipe::want`]). The
/// tokens it reads wait in `ready` until a pool takes one. A token the helper
/// gets when no pool wants one any more (it can be blocked in `read` when
/// the pool ends, if a sibling took the byte `poll` saw) goes straight back
/// into the pipe, and so do the ready ones when the last pool stops wanting.
/// The calling thread of a pool has the token of the process and never
/// waits for one.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
struct Pipe {
    shared: std::sync::Arc<PipeShared>,
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
struct PipeShared {
    read: i32,
    write: i32,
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
    /// The helper is waiting on the pipe.
    reading: bool,
    helper: bool,
}

/// How long the helper waits on the pipe before it looks whether a pool
/// still wants a token.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
const PIPE_POLL_MS: i32 = 20;

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
enum Got {
    Token(u8),
    Nothing,
    Closed,
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
impl PipeShared {
    fn lock(&self) -> std::sync::MutexGuard<'_, PipeState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn give(&self, token: u8) {
        loop {
            // SAFETY: one byte from a live buffer to a descriptor `Pipe::open` checked.
            let n = unsafe { libc::write(self.write, (&raw const token).cast(), 1) };
            if n == 1 || std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                return;
            }
        }
    }

    /// Waits for a token for a while; blocks longer only when another
    /// process took the byte `poll` saw.
    fn read(&self) -> Got {
        let mut fd = libc::pollfd { fd: self.read, events: libc::POLLIN, revents: 0 };
        // SAFETY: one valid `pollfd`.
        match unsafe { libc::poll(&mut fd, 1, PIPE_POLL_MS) } {
            0 => return Got::Nothing,
            n if n < 0 => {
                return if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted { Got::Nothing } else { Got::Closed };
            }
            _ if fd.revents & (libc::POLLNVAL | libc::POLLERR) != 0 => return Got::Closed,
            _ => {}
        }
        let mut token = 0u8;
        // SAFETY: one byte into a live buffer from a descriptor `Pipe::open` checked.
        match unsafe { libc::read(self.read, (&raw mut token).cast(), 1) } {
            1 => Got::Token(token),
            0 => Got::Closed,
            _ => match std::io::Error::last_os_error().kind() {
                std::io::ErrorKind::Interrupted | std::io::ErrorKind::WouldBlock => Got::Nothing,
                _ => Got::Closed,
            },
        }
    }

    fn helper(&self) {
        let mut state = self.lock();
        loop {
            while state.wanted <= state.ready.len() {
                state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.reading = true;
            drop(state);
            let read = self.read();
            state = self.lock();
            state.reading = false;
            match read {
                Got::Token(token) if state.ready.len() < state.wanted => state.ready.push(token),
                Got::Token(token) => self.give(token),
                Got::Nothing => {}
                Got::Closed => {
                    // No token will come: the pools go on with what they have.
                    state.helper = false;
                    self.changed.notify_all();
                    return;
                }
            }
            self.changed.notify_all();
        }
    }
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
impl Pipe {
    /// Only the two ends of a pipe this process has.
    fn open((read, write): (i32, i32)) -> Option<Pipe> {
        // SAFETY: `fcntl` and `fstat` on any descriptor number only report.
        let mode = |fd| unsafe {
            let mut stat: libc::stat = std::mem::zeroed();
            let flags = libc::fcntl(fd, libc::F_GETFL);
            (flags >= 0 && libc::fstat(fd, &mut stat) == 0 && stat.st_mode & libc::S_IFMT == libc::S_IFIFO).then_some(flags & libc::O_ACCMODE)
        };
        let readable = matches!(mode(read)?, libc::O_RDONLY | libc::O_RDWR);
        let writable = matches!(mode(write)?, libc::O_WRONLY | libc::O_RDWR);
        (readable && writable).then(|| Pipe {
            shared: std::sync::Arc::new(PipeShared {
                read,
                write,
                state: Mutex::new(PipeState::default()),
                changed: Condvar::new(),
            }),
        })
    }

    /// Does not wait.
    fn take(&self) -> Option<u8> {
        let token = self.shared.lock().ready.pop()?;
        self.shared.changed.notify_all();
        Some(token)
    }

    fn give(&self, token: u8) {
        self.shared.give(token);
    }

    /// Has the helper read tokens until the guard is dropped.
    fn want(&self) -> Want<'_> {
        let mut state = self.shared.lock();
        state.wanted += 1;
        if !state.helper {
            let shared = self.shared.clone();
            state.helper = std::thread::Builder::new().name("forge-jobserver".into()).spawn(move || shared.helper()).is_ok();
        }
        self.shared.changed.notify_all();
        Want(self)
    }

    /// Waits until the helper is not reading.
    #[cfg(test)]
    fn idle(&self) {
        let mut state = self.shared.lock();
        while state.reading {
            state = self.shared.changed.wait(state).unwrap_or_else(|e| e.into_inner());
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
        while state.ready.len() > state.wanted {
            let token = state.ready.pop().unwrap();
            shared.give(token);
        }
        shared.changed.notify_all();
    }
}

#[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
enum Pipe {}

#[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
impl Pipe {
    fn open(_: (i32, i32)) -> Option<Pipe> {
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

struct Budget {
    cap: usize,
    /// Threads the pools added to the ones that called them.
    extra: AtomicUsize,
    fifo: Option<File>,
    pipe: Option<Pipe>,
}

/// The right to run one more thread.
struct Permit<'a> {
    budget: &'a Budget,
    token: Option<u8>,
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        if let Some(token) = self.token {
            if let Some(mut fifo) = self.budget.fifo.as_ref() {
                let _ = fifo.write_all(&[token]);
            } else if let Some(pipe) = &self.budget.pipe {
                pipe.give(token);
            }
        }
        self.budget.extra.fetch_sub(1, Ordering::Release);
    }
}

impl Budget {
    fn new(config: Config) -> Budget {
        let fifo = config.fifo.as_deref().and_then(open_fifo);
        let pipe = if fifo.is_none() { config.pipe.and_then(Pipe::open) } else { None };
        let cap = if fifo.is_some() || pipe.is_some() { config.cap } else { config.without_fifo };
        Budget { cap, extra: AtomicUsize::new(0), fifo, pipe }
    }

    /// Does not wait.
    fn try_permit(&self) -> Option<Permit<'_>> {
        self.extra.try_update(Ordering::Acquire, Ordering::Relaxed, |n| (n + 1 < self.cap).then_some(n + 1)).ok()?;
        let mut permit = Permit { budget: self, token: None };
        if let Some(mut fifo) = self.fifo.as_ref() {
            let mut byte = [0];
            match fifo.read(&mut byte) {
                Ok(1) => permit.token = Some(byte[0]),
                _ => return None,
            }
        } else if let Some(pipe) = &self.pipe {
            permit.token = Some(pipe.take()?);
        }
        Some(permit)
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
        let started = &AtomicUsize::new(1);
        let finished = &(Mutex::new(false), Condvar::new());
        /// The first thread that returns found the queue empty: the pool
        /// does not grow any more. (Also when a worker panics: the scope
        /// waits for the monitor.)
        struct Finish<'a>(&'a (Mutex<bool>, Condvar));
        impl Drop for Finish<'_> {
            fn drop(&mut self) {
                *self.0.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                self.0.1.notify_all();
            }
        }
        let worker = &worker;
        std::thread::scope(|s| {
            let grow = move || {
                while started.load(Ordering::Relaxed) < max {
                    let Some(permit) = self.try_permit() else { return };
                    started.fetch_add(1, Ordering::Relaxed);
                    s.spawn(move || {
                        let _permit = permit;
                        let _finish = Finish(finished);
                        worker();
                    });
                }
            };
            // Until the pool stops growing.
            let want = self.pipe.as_ref().map(Pipe::want);
            grow();
            let _finish = Finish(finished);
            if started.load(Ordering::Relaxed) < max {
                s.spawn(move || {
                    let _want = want;
                    let mut over = finished.0.lock().unwrap_or_else(|e| e.into_inner());
                    while !*over && started.load(Ordering::Relaxed) < max {
                        over = finished.1.wait_timeout(over, POLL).unwrap_or_else(|e| e.into_inner()).0;
                        if !*over {
                            grow();
                        }
                    }
                });
            } else {
                drop(want);
            }
            worker();
        });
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

    /// Runs a pool that wants `max` threads for `items` items of some length;
    /// returns (threads used, the most that ran at once).
    fn observe(budget: &Budget, max: usize, items: usize) -> (usize, usize) {
        let (next, active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
        let used = budget.run(max, || {
            while next.fetch_add(1, Ordering::Relaxed) < items {
                peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(5));
                active.fetch_sub(1, Ordering::SeqCst);
            }
        });
        assert_eq!(budget.extra.load(Ordering::SeqCst), 0, "a permit was not given back");
        (used, peak.into_inner())
    }

    #[test]
    fn cargo_s_pipe_means_its_tokens_and_no_jobserver_every_core() {
        let pipe = |cap| Config { cap, without_fifo: 1, fifo: None, pipe: Some((3, 4)) };
        let one = Config { cap: 1, without_fifo: 1, fifo: None, pipe: None };
        assert_eq!(config(&[]).cap, 14);
        assert_eq!(config(&[("CARGO_MAKEFLAGS", "-j --jobserver-fds=3,4 --jobserver-auth=3,4")]), pipe(14));
        assert_eq!(config(&[("CARGO_MAKEFLAGS", "-j")]).cap, 1);
        assert_eq!(config(&[("MAKEFLAGS", " -j8 --jobserver-auth=3,4")]), pipe(14));
        // `make` without `-j`.
        assert_eq!(config(&[("MAKEFLAGS", "k")]).cap, 14);
        assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3")]).cap, 3);
        for flags in ["--jobserver-auth=3,4", "--jobserver-fds=3,4", "-j --jobserver-fds=3,4 --jobserver-auth=3,4"] {
            for name in ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"] {
                assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3"), (name, flags)]), pipe(3));
                assert_eq!(config(&[("FORGE_NO_JOBSERVER_THREADS", "0"), (name, flags)]), pipe(14));
                // The way back to one thread.
                assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3"), ("FORGE_NO_JOBSERVER_THREADS", "1"), (name, flags)]), one);
                // No token, no thread: also when the variable asks for more.
                assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3"), (name, "--jobserver-auth=a_semaphore")]), one);
            }
        }
        assert_eq!(config(&[("CARGO_MAKEFLAGS", "--jobserver-auth=-1,4")]), one);
        assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3"), ("CARGO_MAKEFLAGS", "-j")]).cap, 3);
        let fifo = config(&[("FORGE_CODEGEN_THREADS", "3"), ("MAKEFLAGS", "--jobserver-auth=fifo:/x/y")]);
        assert_eq!(fifo, Config { cap: 3, without_fifo: 1, fifo: Some("/x/y".into()), pipe: None });
        for bad in ["0", "many", "-1"] {
            assert_eq!(config(&[("FORGE_CODEGEN_THREADS", bad), ("CARGO_MAKEFLAGS", "--jobserver-auth=3,4")]), pipe(14));
        }
        let fifo = config(&[("CARGO_MAKEFLAGS", "-j --jobserver-fds=3,4 --jobserver-auth=fifo:/x/y")]);
        assert_eq!(fifo, Config { cap: 14, without_fifo: 1, fifo: Some("/x/y".into()), pipe: None });
        // Cargo's variable comes before the one of the make that ran it.
        assert_eq!(config(&[("CARGO_MAKEFLAGS", "--jobserver-auth=3,4"), ("MAKEFLAGS", "--jobserver-auth=fifo:/x")]), pipe(14));
        // A FIFO that is not there any more.
        assert_eq!(Budget::new(fifo).cap, 1);
        // Descriptors that are not a pipe.
        assert_eq!(Budget::new(Config { cap: 14, without_fifo: 1, fifo: None, pipe: Some((1_000_000, 1_000_001)) }).cap, 1);
    }

    #[test]
    fn a_pool_never_exceeds_the_budget() {
        let budget = Budget::new(Config { cap: 1, without_fifo: 1, fifo: None, pipe: None });
        assert_eq!(observe(&budget, 14, 4), (1, 1));
        let budget = Budget::new(Config { cap: 3, without_fifo: 3, fifo: None, pipe: None });
        let (used, peak) = observe(&budget, 14, 30);
        assert_eq!(used, 3);
        assert!(peak <= 3);
        assert_eq!(observe(&budget, 2, 10).0, 2);
    }

    #[test]
    fn nested_pools_share_the_budget() {
        // The deferred libraries of a link, each compiled by a pool.
        let budget = Budget::new(Config { cap: 4, without_fifo: 4, fifo: None, pipe: None });
        let (outer, active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
        budget.run(4, || {
            while outer.fetch_add(1, Ordering::Relaxed) < 8 {
                let inner = AtomicUsize::new(0);
                budget.run(14, || {
                    while inner.fetch_add(1, Ordering::Relaxed) < 8 {
                        peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(1));
                        active.fetch_sub(1, Ordering::SeqCst);
                    }
                });
            }
        });
        assert!(peak.into_inner() <= 4);
        assert_eq!(budget.extra.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_thread_that_runs_ahead_has_a_permit_until_it_ends() {
        let budget = |cap| -> &'static Budget { Box::leak(Box::new(Budget::new(Config { cap, without_fifo: cap, fifo: None, pipe: None }))) };
        assert!(budget(1).try_spawn(|| ()).is_none());
        let two = budget(2);
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let ahead = two.try_spawn(move || wait.recv().is_ok()).unwrap();
        assert!(two.try_spawn(|| ()).is_none());
        assert_eq!(two.run(8, || std::thread::sleep(Duration::from_millis(10))), 1);
        go.send(()).unwrap();
        assert!(ahead.join().unwrap());
        assert_eq!(two.extra.load(Ordering::SeqCst), 0);
        // Also when it panics.
        assert!(two.try_spawn(|| panic!("as expected")).unwrap().join().is_err());
        assert_eq!(two.extra.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_panicking_worker_ends_the_pool() {
        let budget = Budget::new(Config { cap: 3, without_fifo: 3, fifo: None, pipe: None });
        let first = AtomicUsize::new(0);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            budget.run(8, || {
                if first.fetch_add(1, Ordering::SeqCst) == 0 {
                    panic!("as expected");
                }
            });
        }));
        assert!(result.is_err());
        assert_eq!(budget.extra.load(Ordering::SeqCst), 0);
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn fifo_tokens_are_the_extra_threads_and_come_back() {
        let path = std::env::temp_dir().join(format!("forge-ir-threads-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        assert!(std::process::Command::new("mkfifo").arg(&path).status().unwrap().success());
        let mut server = open_fifo(&path).unwrap();
        let budget = Budget::new(Config { cap: 14, without_fifo: 1, fifo: Some(path.clone()), pipe: None });
        // No token (`-j1`): the calling thread does the work.
        assert_eq!(observe(&budget, 8, 4), (1, 1));
        let ahead: &'static Budget = Box::leak(Box::new(Budget::new(Config { cap: 14, without_fifo: 1, fifo: Some(path.clone()), pipe: None })));
        assert!(ahead.try_spawn(|| ()).is_none());
        server.write_all(b"ab").unwrap();
        let (used, peak) = observe(&budget, 8, 40);
        assert_eq!(used, 3);
        assert!(peak <= 3);
        let mut back = [0; 8];
        assert_eq!(server.read(&mut back).unwrap(), 2);
        back[..2].sort();
        assert_eq!(&back[..2], b"ab");
        // A token that comes while the pool runs.
        let late = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(30));
                (&server).write_all(b"c").unwrap();
            });
            observe(&budget, 8, 40)
        });
        assert_eq!(late.0, 2);
        assert_eq!(server.read(&mut back).unwrap(), 1);
        std::fs::remove_file(path).unwrap();
    }

    /// A pipe jobserver holding `tokens`, as cargo makes one. (Its ends stay
    /// open: a helper may still have them.)
    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    fn pipe_jobserver(tokens: &[u8]) -> (i32, i32) {
        let mut fds = [0; 2];
        // SAFETY: two descriptors into a live array.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        // SAFETY: a live buffer.
        assert_eq!(unsafe { libc::write(fds[1], tokens.as_ptr().cast(), tokens.len()) }, tokens.len() as isize);
        (fds[0], fds[1])
    }

    /// The tokens in the pipe once the helper is done with it, sorted; puts
    /// them back.
    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    fn tokens_left(budget: &Budget, (read, write): (i32, i32)) -> Vec<u8> {
        if let Some(pipe) = &budget.pipe {
            pipe.idle();
        }
        let mut n: libc::c_int = 0;
        // SAFETY: `FIONREAD` into a live `c_int`.
        assert_eq!(unsafe { libc::ioctl(read, libc::FIONREAD, &mut n) }, 0);
        let mut tokens = vec![0; n as usize];
        // SAFETY: the bytes there are, into a buffer that large.
        assert_eq!(unsafe { libc::read(read, tokens.as_mut_ptr().cast(), tokens.len()) }, n as isize);
        // SAFETY: as above.
        assert_eq!(unsafe { libc::write(write, tokens.as_ptr().cast(), tokens.len()) }, n as isize);
        tokens.sort();
        tokens
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    fn pipe_config(fds: (i32, i32), vars: &[(&str, &str)]) -> Config {
        let flags = format!("-j --jobserver-fds={0},{1} --jobserver-auth={0},{1}", fds.0, fds.1);
        let mut vars = vars.to_vec();
        vars.push(("CARGO_MAKEFLAGS", &flags));
        config(&vars)
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn pipe_tokens_are_the_extra_threads_and_come_back() {
        let fds = pipe_jobserver(b"abc");
        let budget = Budget::new(pipe_config(fds, &[]));
        assert_eq!(budget.cap, 14);
        let (used, peak) = observe(&budget, 8, 80);
        assert_eq!(used, 4);
        assert!((2..=4).contains(&peak), "{peak}");
        assert_eq!(tokens_left(&budget, fds), b"abc");
        // Again: the helper is still there.
        assert_eq!(observe(&budget, 8, 80).0, 4);
        assert_eq!(tokens_left(&budget, fds), b"abc");
        // `FORGE_CODEGEN_THREADS` still caps the pools.
        let capped = Budget::new(pipe_config(fds, &[("FORGE_CODEGEN_THREADS", "2")]));
        let (used, peak) = observe(&capped, 8, 40);
        assert_eq!(used, 2);
        assert!(peak <= 2);
        assert_eq!(tokens_left(&capped, fds), b"abc");
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn an_empty_pipe_never_holds_a_pool_up() {
        let fds = pipe_jobserver(b"");
        let budget = Budget::new(pipe_config(fds, &[]));
        let started = std::time::Instant::now();
        assert_eq!(observe(&budget, 8, 4), (1, 1));
        assert!(started.elapsed() < Duration::from_millis(500));
        assert!(tokens_left(&budget, fds).is_empty());
        // A token that comes while the pool runs.
        let late = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(30));
                // SAFETY: one byte from a live buffer.
                assert_eq!(unsafe { libc::write(fds.1, b"x".as_ptr().cast(), 1) }, 1);
            });
            observe(&budget, 8, 40)
        });
        assert_eq!(late.0, 2);
        assert_eq!(tokens_left(&budget, fds), b"x");
        // A token the helper reads when no pool wants it any more goes back.
        let empty = pipe_jobserver(b"");
        let budget = Budget::new(pipe_config(empty, &[]));
        for _ in 0..20 {
            observe(&budget, 8, 1);
            // SAFETY: one byte from a live buffer.
            assert_eq!(unsafe { libc::write(empty.1, b"y".as_ptr().cast(), 1) }, 1);
            assert_eq!(tokens_left(&budget, empty), b"y");
            let mut byte = 0u8;
            // SAFETY: one byte into a live buffer; the pipe has it.
            assert_eq!(unsafe { libc::read(empty.0, (&raw mut byte).cast(), 1) }, 1);
        }
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn a_panicking_worker_gives_its_pipe_tokens_back() {
        let fds = pipe_jobserver(b"ab");
        let budget = Budget::new(pipe_config(fds, &[]));
        let (next, active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
        let main = std::thread::current().id();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            budget.run(8, || {
                while next.fetch_add(1, Ordering::SeqCst) < 200 {
                    peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(2));
                    active.fetch_sub(1, Ordering::SeqCst);
                    // A worker with a token of its own.
                    if std::thread::current().id() != main && peak.load(Ordering::SeqCst) == 3 {
                        panic!("as expected");
                    }
                }
            });
        }));
        assert!(result.is_err());
        assert_eq!(peak.into_inner(), 3);
        assert_eq!(budget.extra.load(Ordering::SeqCst), 0);
        assert_eq!(tokens_left(&budget, fds), b"ab");
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn no_jobserver_threads_means_one_thread_on_a_pipe() {
        let fds = pipe_jobserver(b"abc");
        let budget = Budget::new(pipe_config(fds, &[("FORGE_NO_JOBSERVER_THREADS", "1")]));
        assert!(budget.pipe.is_none());
        assert_eq!(budget.cap, 1);
        assert_eq!(observe(&budget, 8, 20), (1, 1));
        assert_eq!(tokens_left(&budget, fds), b"abc");
    }
}
