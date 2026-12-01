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
//! * under any other jobserver (the pipe plain cargo makes), the calling
//!   thread only: the pipe is shared with cargo, and nothing can be taken
//!   from it on macOS without the risk of blocking;
//! * without a jobserver, every core, shared by all the pools of the process.
//!
//! `FORGE_CODEGEN_THREADS=<n>` is the limit where there can be extra threads:
//! under a FIFO jobserver, they still need tokens, and under any other one
//! there are none to be had, whatever the variable says.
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
    match auth.and_then(|a| a.strip_prefix("fifo:")) {
        Some(path) => Config { cap: explicit.unwrap_or(cores), without_fifo, fifo: Some(path.into()) },
        None => Config { cap: without_fifo, without_fifo, fifo: None },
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

struct Budget {
    cap: usize,
    /// Threads the pools added to the ones that called them.
    extra: AtomicUsize,
    fifo: Option<File>,
}

/// The right to run one more thread.
struct Permit<'a> {
    budget: &'a Budget,
    token: Option<u8>,
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        if let (Some(token), Some(mut fifo)) = (self.token, self.budget.fifo.as_ref()) {
            let _ = fifo.write_all(&[token]);
        }
        self.budget.extra.fetch_sub(1, Ordering::Release);
    }
}

impl Budget {
    fn new(config: Config) -> Budget {
        let fifo = config.fifo.as_deref().and_then(open_fifo);
        let cap = if fifo.is_some() { config.cap } else { config.without_fifo };
        Budget { cap, extra: AtomicUsize::new(0), fifo }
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
            grow();
            let _finish = Finish(finished);
            if started.load(Ordering::Relaxed) < max {
                s.spawn(move || {
                    let mut over = finished.0.lock().unwrap_or_else(|e| e.into_inner());
                    while !*over && started.load(Ordering::Relaxed) < max {
                        over = finished.1.wait_timeout(over, POLL).unwrap_or_else(|e| e.into_inner()).0;
                        if !*over {
                            grow();
                        }
                    }
                });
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
    fn cargo_s_pipe_means_one_thread_and_no_jobserver_every_core() {
        assert_eq!(config(&[]).cap, 14);
        assert_eq!(config(&[("CARGO_MAKEFLAGS", "-j --jobserver-fds=3,4 --jobserver-auth=3,4")]).cap, 1);
        assert_eq!(config(&[("CARGO_MAKEFLAGS", "-j")]).cap, 1);
        assert_eq!(config(&[("MAKEFLAGS", " -j8 --jobserver-auth=3,4")]).cap, 1);
        // `make` without `-j`.
        assert_eq!(config(&[("MAKEFLAGS", "k")]).cap, 14);
        assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3")]).cap, 3);
        // No token, no thread: also when the variable asks for more.
        for flags in ["--jobserver-auth=3,4", "--jobserver-fds=3,4", "-j --jobserver-fds=3,4 --jobserver-auth=3,4", "--jobserver-auth=a_semaphore"] {
            for name in ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"] {
                assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3"), (name, flags)]), Config { cap: 1, without_fifo: 1, fifo: None });
            }
        }
        assert_eq!(config(&[("FORGE_CODEGEN_THREADS", "3"), ("CARGO_MAKEFLAGS", "-j")]).cap, 3);
        let fifo = config(&[("FORGE_CODEGEN_THREADS", "3"), ("MAKEFLAGS", "--jobserver-auth=fifo:/x/y")]);
        assert_eq!(fifo, Config { cap: 3, without_fifo: 1, fifo: Some("/x/y".into()) });
        for bad in ["0", "many", "-1"] {
            assert_eq!(config(&[("FORGE_CODEGEN_THREADS", bad), ("CARGO_MAKEFLAGS", "--jobserver-auth=3,4")]).cap, 1);
        }
        let fifo = config(&[("CARGO_MAKEFLAGS", "-j --jobserver-fds=3,4 --jobserver-auth=fifo:/x/y")]);
        assert_eq!(fifo, Config { cap: 14, without_fifo: 1, fifo: Some("/x/y".into()) });
        // Cargo's variable comes before the one of the make that ran it.
        assert_eq!(config(&[("CARGO_MAKEFLAGS", "--jobserver-auth=3,4"), ("MAKEFLAGS", "--jobserver-auth=fifo:/x")]).fifo, None);
        // A FIFO that is not there any more.
        assert_eq!(Budget::new(fifo).cap, 1);
    }

    #[test]
    fn a_pool_never_exceeds_the_budget() {
        let budget = Budget::new(Config { cap: 1, without_fifo: 1, fifo: None });
        assert_eq!(observe(&budget, 14, 4), (1, 1));
        let budget = Budget::new(Config { cap: 3, without_fifo: 3, fifo: None });
        let (used, peak) = observe(&budget, 14, 30);
        assert_eq!(used, 3);
        assert!(peak <= 3);
        assert_eq!(observe(&budget, 2, 10).0, 2);
    }

    #[test]
    fn nested_pools_share_the_budget() {
        // The deferred libraries of a link, each compiled by a pool.
        let budget = Budget::new(Config { cap: 4, without_fifo: 4, fifo: None });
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
        let budget = |cap| -> &'static Budget { Box::leak(Box::new(Budget::new(Config { cap, without_fifo: cap, fifo: None }))) };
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
        let budget = Budget::new(Config { cap: 3, without_fifo: 3, fifo: None });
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
        let budget = Budget::new(Config { cap: 14, without_fifo: 1, fifo: Some(path.clone()) });
        // No token (`-j1`): the calling thread does the work.
        assert_eq!(observe(&budget, 8, 4), (1, 1));
        let ahead: &'static Budget = Box::leak(Box::new(Budget::new(Config { cap: 14, without_fifo: 1, fifo: Some(path.clone()) })));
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
}
