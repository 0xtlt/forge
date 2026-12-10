//! One CPU budget for every `forge` build of the machine.
//!
//! Cargo's jobserver bounds one build. Several builds at once (worktrees,
//! agents) would each use every core, so each rustc the wrapper starts also
//! holds one of the machine's slots: the files
//! `$FORGE_HOME/scheduler/slots/<n>`, locked while the slot is held. The
//! kernel drops the lock of processes that die, however they die: a slot
//! cannot leak, and needs no cleanup. (The process ids in the file are only
//! meaningful while the file is locked.)
//!
//! The compiler that uses a slot holds it too: it inherits the locked
//! descriptors, so that a wrapper killed without its rustc does not free a
//! slot that is in use. (Windows does not share locks with children: there,
//! the compiler is in a job that ends with its wrapper, and cargo in one that
//! ends with the front-end.)
//!
//! A build uses the first `slots` files, as many as its power mode gives the
//! machine (`power.rs`). They are taken from the last one down, so that a
//! `max` build leaves the first ones to an `eco` build while it can.
//!
//! ## Threads of one rustc
//!
//! rustc takes a jobserver token per extra thread (parallel front-end,
//! codegen workers), and so do Forge's pools (`forge_ir::threads`). Cargo's
//! tokens are per build, so the wrapper gives rustc a jobserver of its own:
//! a FIFO whose tokens are machine slots the wrapper took for it
//! ([`Broker`]). Slots are added while rustc uses the ones it has, and taken
//! back when another rustc waits for its first. The slots of one build,
//! first and extra ones, are also bounded by its `-j`: a second set of files
//! in the build's own directory, `$FORGE_HOME/scheduler/builds/<id>`, which
//! the front-end removes (or the next one, if it could not). Whoever uses the
//! directory (the front-end, cargo, a wrapper, its rustc) holds a shared lock
//! on its `owner` file, and it is only removed under an exclusive one.
//!
//! Under a jobserver from outside (`make -j`), rustc keeps that one: its
//! threads are the ones that jobserver has tokens for.
//!
//! Anything that fails here costs the scheduling, not the build.

// What only the brokers use.
#![cfg_attr(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")), allow(dead_code))]

use std::fs::{self, File, TryLockError};
use std::io::{self, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DIR: &str = "__FORGE_SCHEDULER";
const SLOTS: &str = "__FORGE_SCHEDULER_SLOTS";
const BUILD: &str = "__FORGE_SCHEDULER_BUILD";
const JOBS: &str = "__FORGE_SCHEDULER_JOBS";
/// Set when cargo uses a jobserver from outside.
const JOBSERVER: &str = "__FORGE_SCHEDULER_JOBSERVER";
/// Set for what runs inside a rustc that holds a slot: a build started from
/// a proc-macro would wait for slots its own rustc holds.
const HELD: &str = "__FORGE_SCHEDULER_HELD";

/// How long a wrapper sleeps between two attempts at first, and at most.
const WAIT: (Duration, Duration) = (Duration::from_millis(1), Duration::from_millis(20));
/// How long it waits before it looks at who holds the slots.
const SUSPICION: Duration = Duration::from_secs(3);

fn open(path: &Path) -> io::Result<File> {
    File::options().create(true).truncate(false).read(true).write(true).open(path)
}

/// `Ok(false)`: somebody else has it.
fn try_lock(file: &File) -> io::Result<bool> {
    match file.try_lock() {
        Ok(()) => Ok(true),
        Err(TryLockError::WouldBlock) => Ok(false),
        Err(TryLockError::Error(e)) => Err(e),
    }
}

/// Is the file locked by somebody?
fn is_locked(path: &Path) -> bool {
    open(path).is_ok_and(|f| match try_lock(&f) {
        Ok(true) => f.unlock().is_err(),
        other => other.is_ok(),
    })
}

/// Lets the programs this process starts from now on have `file`, and with it
/// the locks on it (they belong to the open file, not to the process). On
/// purpose, rustc's linker too: it uses the slot's CPU until the link is done.
#[cfg(unix)]
fn share_with_children(file: &File) {
    use std::os::fd::AsRawFd;
    // SAFETY: a descriptor of ours. (A failure only costs the sharing.)
    unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETFD, 0) };
}

#[cfg(not(unix))]
fn share_with_children(_: &File) {}

/// An open lock file.
#[derive(Debug)]
struct Handle {
    file: File,
    /// Locked by this process, through this handle: locking it again would
    /// succeed.
    held: AtomicBool,
}

impl Handle {
    fn new(file: File) -> Arc<Handle> {
        Arc::new(Handle { file, held: AtomicBool::new(false) })
    }

    fn try_lock(self: &Arc<Handle>) -> io::Result<Option<Slot>> {
        if self.held.swap(true, Ordering::Acquire) {
            return Ok(None);
        }
        match try_lock(&self.file) {
            Ok(true) => Ok(Some(Slot(self.clone()))),
            other => {
                self.held.store(false, Ordering::Release);
                other.map(|_| None)
            }
        }
    }

    fn lock_shared(self: &Arc<Handle>) -> io::Result<Slot> {
        self.file.lock_shared()?;
        self.held.store(true, Ordering::Relaxed);
        Ok(Slot(self.clone()))
    }
}

/// A lock. Held until dropped, or until this process and those that share
/// the file end.
#[derive(Debug)]
struct Slot(Arc<Handle>);

impl Slot {
    /// Notes another process that holds it.
    fn note(&self, pid: u32) {
        let _ = writeln!(&self.0.file, "{pid}");
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        // Closing the file is not enough while another process has a copy
        // of the descriptor: one that is being started, or one a compiler
        // left behind.
        let _ = self.0.file.unlock();
        self.0.held.store(false, Ordering::Release);
    }
}

fn is_fd_limit(err: &io::Error) -> bool {
    #[cfg(unix)]
    {
        matches!(err.raw_os_error(), Some(libc::EMFILE | libc::ENFILE))
    }
    #[cfg(not(unix))]
    {
        let _ = err;
        false
    }
}

/// A set of `n` locks: the files `0..n` of a directory.
#[derive(Clone, Debug)]
struct Pool {
    dir: PathBuf,
    n: usize,
    /// The files to use, if they have to be these open ones.
    open: Option<Arc<[Arc<Handle>]>>,
}

impl Pool {
    fn new(dir: PathBuf, n: usize) -> Pool {
        Pool { dir, n: n.max(1), open: None }
    }

    fn handle(&self, k: usize) -> io::Result<Arc<Handle>> {
        Ok(Handle::new(open(&self.dir.join(k.to_string()))?))
    }

    /// The same files, kept open so children can inherit their locks.
    /// If opening hits the process open-file limit, degrades gracefully to the
    /// slots already opened (leaving descriptor headroom for the broker FIFO
    /// and child spawn).
    fn kept_open(&self) -> io::Result<Pool> {
        const HEADROOM: usize = 32;
        let mut open = Vec::with_capacity(self.n);
        for k in (0..self.n).rev() {
            match self.handle(k) {
                Ok(h) => open.push(h),
                Err(e) if is_fd_limit(&e) && open.len() > HEADROOM => {
                    open.truncate(open.len() - HEADROOM);
                    break;
                }
                Err(e) => return Err(e),
            }
        }
        Ok(Pool { open: Some(open.into()), ..self.clone() })
    }

    /// Does not wait.
    fn try_acquire(&self) -> io::Result<Option<Slot>> {
        let count = self.open.as_ref().map_or(self.n, |open| open.len());
        for i in 0..count {
            let handle = match &self.open {
                Some(open) => open[i].clone(),
                None => self.handle(self.n - 1 - i)?,
            };
            if let Some(slot) = handle.try_lock()? {
                // Whatever a dead holder left is overwritten.
                let file = &mut &handle.file;
                let _ = file.set_len(0).and_then(|()| file.rewind());
                slot.note(std::process::id());
                return Ok(Some(slot));
            }
        }
        Ok(None)
    }

    /// The processes that hold slots.
    fn holders(&self) -> Vec<u32> {
        (0..self.n)
            .map(|k| self.dir.join(k.to_string()))
            .filter(|path| is_locked(path))
            .filter_map(|path| fs::read_to_string(path).ok())
            .flat_map(|pids| pids.split_whitespace().filter_map(|pid| pid.parse().ok()).collect::<Vec<_>>())
            .collect()
    }
}

/// The right to run one thread.
#[derive(Debug)]
pub struct Permit {
    build: Option<Slot>,
    machine: Slot,
}

#[derive(Clone, Debug)]
pub struct Scheduler {
    root: PathBuf,
    machine: Pool,
    build: Option<Pool>,
    /// Kept open by brokers so [`Scheduler::contended`] probes `flock` without
    /// `open`/`close` syscalls on every tick. Never shared with child processes.
    waiting: Option<Arc<File>>,
}

impl Scheduler {
    fn new(root: &Path, slots: usize, build: Option<(&Path, usize)>) -> Scheduler {
        Scheduler {
            root: root.into(),
            machine: Pool::new(root.join("slots"), slots),
            build: build.filter(|(dir, _)| dir.is_dir()).map(|(dir, n)| Pool::new(dir.into(), n)),
            waiting: None,
        }
    }

    /// The same, with the files of the slots open.
    fn kept_open(&self) -> io::Result<Scheduler> {
        let waiting = open(&self.root.join("waiting")).ok().map(Arc::new);
        Ok(Scheduler {
            root: self.root.clone(),
            machine: self.machine.kept_open()?,
            build: self.build.as_ref().map(Pool::kept_open).transpose()?,
            waiting,
        })
    }

    fn share_with_children(&self) {
        for handle in [Some(&self.machine), self.build.as_ref()].into_iter().flatten().filter_map(|pool| pool.open.as_ref()).flat_map(|open| open.iter()) {
            share_with_children(&handle.file);
        }
    }

    /// The scheduler the front-end set up for this build, and the lock that
    /// keeps the build's directory.
    fn from_env() -> Option<(Scheduler, Option<Slot>)> {
        if std::env::var_os(HELD).is_some() {
            return None;
        }
        let number = |name: &str| std::env::var(name).ok()?.parse().ok();
        let build = std::env::var_os(BUILD).map(PathBuf::from).zip(number(JOBS));
        let alive = build.as_ref().and_then(|(dir, _)| keep(dir));
        let build = build.as_ref().filter(|_| alive.is_some()).map(|(dir, n)| (dir.as_path(), *n));
        Some((Scheduler::new(Path::new(&std::env::var_os(DIR)?), number(SLOTS)?, build), alive))
    }

    /// Does not wait.
    fn try_acquire(&self) -> io::Result<Option<Permit>> {
        let build = match &self.build {
            Some(pool) => match pool.try_acquire()? {
                None => return Ok(None),
                slot => slot,
            },
            None => None,
        };
        Ok(self.machine.try_acquire()?.map(|slot| Permit { build, machine: slot }))
    }

    #[cfg(test)]
    fn acquire(&self) -> io::Result<Permit> {
        let (permit, _) = self.acquire_with_memory_policy(0, None)?;
        Ok(permit)
    }

    fn acquire_with_memory(
        &self,
        est_rss: u64,
        explicit_cap: Option<u64>,
        mem_enabled: bool,
    ) -> io::Result<(Permit, Option<MemoryReservation>)> {
        let policy = mem_enabled.then(|| mem::active_policy(explicit_cap)).flatten();
        self.acquire_with_memory_policy(est_rss, policy)
    }

    fn acquire_with_memory_policy(
        &self,
        est_rss: u64,
        policy: Option<mem::PolicySource>,
    ) -> io::Result<(Permit, Option<MemoryReservation>)> {
        let started = Instant::now();
        let mut checked = started;
        let mut waiting = None;
        let mut pause = WAIT.0;
        loop {
            if let Some(permit) = self.try_acquire()? {
                if let Some(ref src) = policy {
                    // Acquire the cheap CPU slot FIRST, then check memory
                    // reservation so CPU-contended waiters do not hammer
                    // `mem.lock`, `/proc`, and `mem-state.tsv`.
                    match mem::try_reserve(&self.root, src, est_rss) {
                        Ok(mem::ReserveOutcome::Reserved(reservation)) => {
                            return Ok((permit, Some(reservation)));
                        }
                        Ok(mem::ReserveOutcome::AdmitBypass) => {
                            return Ok((permit, None));
                        }
                        Ok(mem::ReserveOutcome::Denied) => {
                            // Memory refused: release the CPU slot immediately
                            // and drop `waiting` so active heavy jobs keep all
                            // idle cores to finish faster and free RAM.
                            drop(permit);
                            waiting = None;
                        }
                        Err(_) => {
                            // Memory-subsystem I/O error: disable only memory
                            // gating while keeping CPU scheduling active.
                            return Ok((permit, None));
                        }
                    }
                } else {
                    return Ok((permit, None));
                }
            } else if waiting.is_none() {
                // Seen by the brokers ([`Scheduler::contended`]).
                waiting = Some(Handle::new(open(&self.root.join("waiting"))?).lock_shared()?);
            }
            std::thread::sleep(pause);
            pause = (pause * 2).min(WAIT.1);
            // A build stopped from its terminal keeps its slots for as
            // long as it is stopped, and uses no CPU.
            if checked.elapsed() >= SUSPICION {
                checked = Instant::now();
                if stopped(&self.machine.holders()) {
                    return Err(io::Error::other("a holder of a slot is stopped"));
                }
            }
        }
    }

    /// Does a rustc wait for its first slot?
    fn contended(&self) -> bool {
        // (Two brokers that look at the same time can take each other for
        // one: they are wrong until they look again.)
        if let Some(f) = &self.waiting {
            return match try_lock(f) {
                Ok(true) => f.unlock().is_err(),
                other => other.is_ok(),
            };
        }
        is_locked(&self.root.join("waiting"))
    }
}

/// Keeps the directory of a build from being removed. None: it was.
fn keep(dir: &Path) -> Option<Slot> {
    let owner = dir.join("owner");
    let file = File::options().read(true).write(true).open(&owner).ok()?;
    let slot = Handle::new(file).lock_shared().ok()?;
    // It can have been removed until the lock was ours.
    owner.exists().then_some(slot)
}

/// Is one of these processes stopped (`^Z`, SIGSTOP)? On Linux, from
/// `/proc` (a slim container has no `ps`).
#[cfg(target_os = "linux")]
pub(crate) fn stopped(pids: &[u32]) -> bool {
    pids.iter().any(|pid| fs::read(format!("/proc/{pid}/stat")).is_ok_and(|bytes| proc_stat_stopped(&String::from_utf8_lossy(&bytes))))
}

/// The state in `/proc/<pid>/stat` follows the command name, which is in
/// parentheses and may hold any character: `T` stopped, `t` traced.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn proc_stat_stopped(stat: &str) -> bool {
    stat.rsplit_once(')').is_some_and(|(_, rest)| rest.trim_start().starts_with(['T', 't']))
}

#[cfg(all(unix, not(target_os = "linux")))]
pub(crate) fn stopped(pids: &[u32]) -> bool {
    let list: Vec<String> = pids.iter().map(u32::to_string).collect();
    !list.is_empty()
        && Command::new("ps")
            .args(["-o", "stat=", "-p", &list.join(",")])
            .output()
            .is_ok_and(|out| String::from_utf8_lossy(&out.stdout).lines().any(|l| l.trim_start().starts_with(['T', 't'])))
}

#[cfg(not(unix))]
pub(crate) fn stopped(_: &[u32]) -> bool {
    false
}

/// Identifies a crate and build profile for per-crate peak RSS weight tracking.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct JobProfile {
    pub crate_name: String,
    pub profile: String,
}

impl JobProfile {
    pub fn new(crate_name: &str, profile: &str) -> Self {
        let sanitize = |s: &str| -> String {
            s.chars()
                .map(|c| if c.is_ascii_control() || c.is_whitespace() || c == '\t' { '_' } else { c })
                .collect()
        };
        Self { crate_name: sanitize(crate_name), profile: sanitize(profile) }
    }
}

/// The slot, memory reservation, and extra threads of one rustc. Dropped once it ended.
#[derive(Debug, Default)]
pub struct Lease {
    #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
    broker: Option<Broker>,
    permit: Option<Permit>,
    mem: Option<MemoryReservation>,
    alive: Option<Slot>,
    scheduler_root: Option<PathBuf>,
    job: Option<JobProfile>,
    record_rss: bool,
    #[cfg(windows)]
    job_obj: Option<job::Job>,
}

impl Lease {
    /// Waits for a CPU slot and memory budget for `job`.
    pub fn acquire_for(job: Option<JobProfile>) -> Lease {
        match Scheduler::from_env() {
            Some((scheduler, alive)) => {
                let jobserver = std::env::var_os(JOBSERVER).is_some();
                let mem_enabled = mem::memory_gating_enabled();
                let explicit_cap = mem::max_memory_from_env();
                let est_rss = if mem_enabled {
                    job.as_ref().map_or(mem::DEFAULT_ESTIMATED_RSS, |j| mem::lookup_crate_rss(&scheduler.root, j))
                } else {
                    mem::DEFAULT_ESTIMATED_RSS
                };
                Lease::of_with_memory(&scheduler, alive, jobserver, job, est_rss, explicit_cap, mem_enabled)
            }
            None => Lease::default(),
        }
    }

    /// `jobserver`: rustc has one that is not cargo's own.
    #[cfg_attr(not(test), allow(dead_code))]
    fn of(scheduler: &Scheduler, alive: Option<Slot>, jobserver: bool) -> Lease {
        Lease::of_with_memory(scheduler, alive, jobserver, None, mem::DEFAULT_ESTIMATED_RSS, None, false)
    }

    fn of_with_memory(
        scheduler: &Scheduler,
        alive: Option<Slot>,
        jobserver: bool,
        job: Option<JobProfile>,
        est_rss: u64,
        explicit_cap: Option<u64>,
        mem_enabled: bool,
    ) -> Lease {
        let Ok((permit, mem)) = scheduler.acquire_with_memory(est_rss, explicit_cap, mem_enabled) else {
            return Lease::default();
        };
        // Targets where rustc's FIFO is known to behave; elsewhere, rustc
        // keeps the jobserver of cargo.
        #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
        let broker = if jobserver { None } else { Broker::start(scheduler) };
        #[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
        let _ = jobserver;
        Lease {
            #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
            broker,
            permit: Some(permit),
            mem,
            alive,
            scheduler_root: Some(scheduler.root.clone()),
            job,
            record_rss: mem_enabled,
            #[cfg(windows)]
            job_obj: None,
        }
    }

    /// Starts the rustc, which holds what this lease does for as long as it
    /// runs.
    pub fn spawn(&mut self, cmd: &mut Command) -> io::Result<Child> {
        let Some(permit) = &self.permit else { return cmd.spawn() };
        cmd.env(HELD, "1");
        for slot in [Some(&permit.machine), permit.build.as_ref(), self.alive.as_ref()].into_iter().flatten() {
            share_with_children(&slot.0.file);
        }
        if let Some(mem) = &self.mem {
            mem.share_with_children();
        }
        #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
        if let Some(broker) = &self.broker {
            broker.scheduler.share_with_children();
            cmd.env("CARGO_MAKEFLAGS", format!("-j --jobserver-auth=fifo:{}", broker.fifo.display()));
        }
        #[cfg(windows)]
        let child = match job::spawn(cmd) {
            Ok((child, job)) => {
                self.job_obj = Some(job);
                child
            }
            // Nothing would end it with this wrapper: it has no slot.
            Err(_) => {
                *self = Lease::default();
                return cmd.env_remove(HELD).spawn();
            }
        };
        #[cfg(not(windows))]
        let child = cmd.spawn()?;
        permit.machine.note(child.id());
        Ok(child)
    }

    /// Waits for `child` to finish, measures its peak RSS, updates the
    /// per-crate RSS estimate on success, and releases the lease.
    pub fn wait_and_record(self, child: Child) -> io::Result<ExitStatus> {
        let (status, peak_rss) = if self.record_rss && self.scheduler_root.is_some() && self.job.is_some() {
            mem::wait_with_rusage(child)?
        } else {
            let mut child = child;
            (child.wait()?, None)
        };
        if self.record_rss
            && status.success()
            && let Some(rss) = peak_rss
            && let (Some(root), Some(job)) = (&self.scheduler_root, &self.job)
        {
            mem::record_crate_rss(root, job, rss);
        }
        Ok(status)
    }
}

use mem::MemoryReservation;

mod mem {
    use super::*;
    use std::collections::HashMap;
    use std::io::Read;

    /// Default estimated peak RSS for an unseen crate (256 MiB).
    pub(super) const DEFAULT_ESTIMATED_RSS: u64 = 256 << 20;
    /// Minimum safety headroom to preserve for OS/Cargo/linkers (1.5 GiB).
    const MIN_HEADROOM_BYTES: u64 = 1536 << 20;
    /// Minimum fraction of total RAM kept as safety headroom (15%).
    const HEADROOM_PERCENT: u64 = 15;
    /// Absolute RSS threshold for treating a crate as heavy (2 GiB).
    const HEAVY_ABSOLUTE_BYTES: u64 = 2 << 30;
    /// Relative RSS threshold (% of memory budget) for serializing heavy crates.
    const HEAVY_BUDGET_PERCENT: u64 = 35;
    /// Maximum persisted crate weight entries in `rss-weights.tsv`.
    const MAX_WEIGHT_ENTRIES: usize = 1024;
    /// Floor for recorded crate RSS to avoid noisy tiny measurements (16 MiB).
    const MIN_RECORDED_RSS: u64 = 16 << 20;
    /// Max time to spin on `mem.lock` during reservation before admitting
    /// without blocking forever (e.g. if a holder was suspended with `^Z`).
    const MEM_LOCK_ACQUIRE_TIMEOUT: Duration = Duration::from_millis(750);
    /// Max time to spin on `mem.lock` during `Drop` or weight recording.
    const MEM_LOCK_DROP_TIMEOUT: Duration = Duration::from_millis(250);

    static MEM_SEQ: AtomicU64 = AtomicU64::new(0);

    /// Generates a collision-resistant marker name (`{pid}-{seq}-{ns}-{rand}`)
    /// so containers with overlapping PID namespaces sharing one `FORGE_HOME`
    /// never collide.
    fn unique_marker_token() -> String {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};

        let pid = std::process::id();
        let seq = MEM_SEQ.fetch_add(1, Ordering::Relaxed);
        let ns = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let mut h = RandomState::new().build_hasher();
        h.write_u32(pid);
        h.write_u64(seq);
        h.write_u128(ns);
        let rand = h.finish();
        format!("{pid}-{seq}-{ns}-{rand:016x}")
    }

    /// Acquires an exclusive lock on `file` with non-blocking `try_lock()` and
    /// exponential backoff (`WAIT.0`..`WAIT.1`) bounded by `timeout`.
    /// Returns `Ok(true)` if acquired, `Ok(false)` if still contended at timeout.
    fn try_lock_with_timeout(file: &File, timeout: Duration) -> io::Result<bool> {
        let started = Instant::now();
        let mut pause = WAIT.0;
        loop {
            if try_lock(file)? {
                return Ok(true);
            }
            let remaining = timeout.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                return Ok(false);
            }
            std::thread::sleep(pause.min(remaining));
            pause = (pause * 2).min(WAIT.1);
        }
    }

    pub(super) fn memory_gating_enabled() -> bool {
        std::env::var("FORGE_SCHEDULER_MEM").ok().as_deref() != Some("0")
    }

    pub(super) fn max_memory_from_env() -> Option<u64> {
        std::env::var("FORGE_MAX_MEMORY").ok().and_then(|s| parse_memory_limit(&s))
    }

    /// Parses a memory cap such as `8G`, `8GiB`, `4096M`, `4096MiB`, `1.5G`, or raw bytes.
    pub(super) fn parse_memory_limit(raw: &str) -> Option<u64> {
        let s = raw.trim();
        if s.is_empty() {
            return None;
        }
        let lower = s.to_ascii_lowercase();
        let (num_str, mult): (&str, u64) = if let Some(p) = lower.strip_suffix("tib").or_else(|| lower.strip_suffix("tb")).or_else(|| lower.strip_suffix('t')) {
            (p, 1u64 << 40)
        } else if let Some(p) = lower.strip_suffix("gib").or_else(|| lower.strip_suffix("gb")).or_else(|| lower.strip_suffix('g')) {
            (p, 1u64 << 30)
        } else if let Some(p) = lower.strip_suffix("mib").or_else(|| lower.strip_suffix("mb")).or_else(|| lower.strip_suffix('m')) {
            (p, 1u64 << 20)
        } else if let Some(p) = lower.strip_suffix("kib").or_else(|| lower.strip_suffix("kb")).or_else(|| lower.strip_suffix('k')) {
            (p, 1u64 << 10)
        } else if let Some(p) = lower.strip_suffix('b') {
            (p, 1)
        } else {
            (lower.as_str(), 1)
        };
        let num_str = num_str.trim();
        if num_str.is_empty() {
            return None;
        }
        if let Ok(n) = num_str.parse::<u64>() {
            return (n > 0).then(|| n.checked_mul(mult)).flatten();
        }
        let v: f64 = num_str.parse().ok()?;
        if !v.is_finite() || v <= 0.0 {
            return None;
        }
        let bytes = v * (mult as f64);
        (bytes.is_finite() && bytes >= 1.0 && bytes < u64::MAX as f64).then_some(bytes as u64)
    }

    /// Snapshot of effective system memory (already taking the tighter bound of
    /// host RAM and cgroup limit on Linux).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct MemorySnapshot {
        pub total_bytes: u64,
        pub available_bytes: u64,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct MemoryPolicy {
        pub budget_bytes: u64,
        pub headroom_bytes: u64,
    }

    impl MemoryPolicy {
        pub(super) fn from_snapshot(snap: MemorySnapshot, explicit_cap: Option<u64>) -> Self {
            let pct_headroom = (snap.total_bytes / 100).saturating_mul(HEADROOM_PERCENT);
            // Keep >= max(15%, 1.5 GiB) headroom, capped at 40% of total RAM so
            // small containers (e.g. 2 GiB) still retain a usable budget.
            let headroom_bytes = pct_headroom.max(MIN_HEADROOM_BYTES).min(snap.total_bytes / 100 * 40);
            let auto_budget = snap.total_bytes.saturating_sub(headroom_bytes).max(1);
            let budget_bytes = explicit_cap.unwrap_or(auto_budget).max(1);
            Self { budget_bytes, headroom_bytes }
        }

        pub(super) fn is_heavy(&self, est_rss: u64) -> bool {
            est_rss >= HEAVY_ABSOLUTE_BYTES
                || u128::from(est_rss).saturating_mul(100) >= u128::from(self.budget_bytes).saturating_mul(u128::from(HEAVY_BUDGET_PERCENT))
        }

        pub(super) fn max_concurrent_heavy(&self, est_rss: u64) -> usize {
            if u128::from(est_rss).saturating_mul(100) >= u128::from(self.budget_bytes).saturating_mul(u128::from(HEAVY_BUDGET_PERCENT)) {
                1
            } else {
                let by_budget = (self.budget_bytes / est_rss.max(1)) as usize;
                by_budget.clamp(1, 2)
            }
        }

        /// Admission check for a new compilation job.
        ///
        /// **Forward-progress guarantee**: whenever `active_jobs == 0`, always
        /// returns `true` so a large crate on a small machine can never deadlock.
        pub(super) fn can_admit(
            &self,
            active_jobs: usize,
            reserved_rss: u64,
            active_heavy: usize,
            est_rss: u64,
            live_available: u64,
        ) -> bool {
            if active_jobs == 0 {
                return true;
            }
            if live_available < self.headroom_bytes {
                return false;
            }
            if reserved_rss.saturating_add(est_rss) > self.budget_bytes {
                return false;
            }
            if self.is_heavy(est_rss) && active_heavy >= self.max_concurrent_heavy(est_rss) {
                return false;
            }
            true
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub(super) enum PolicySource {
        Live { explicit_cap: Option<u64> },
        #[cfg(test)]
        Fixed { policy: MemoryPolicy, live_available: u64 },
        #[cfg(test)]
        Unavailable,
    }

    impl PolicySource {
        fn evaluate(&self) -> Option<(MemoryPolicy, u64)> {
            match *self {
                PolicySource::Live { explicit_cap } => match system_memory() {
                    Some(snap) => Some((MemoryPolicy::from_snapshot(snap, explicit_cap), snap.available_bytes)),
                    None => explicit_cap.map(|cap| {
                        (MemoryPolicy { budget_bytes: cap.max(1), headroom_bytes: 0 }, u64::MAX)
                    }),
                },
                #[cfg(test)]
                PolicySource::Fixed { policy, live_available } => Some((policy, live_available)),
                #[cfg(test)]
                PolicySource::Unavailable => None,
            }
        }
    }

    pub(super) fn active_policy(explicit_cap: Option<u64>) -> Option<PolicySource> {
        if explicit_cap.is_some() || system_memory().is_some() {
            Some(PolicySource::Live { explicit_cap })
        } else {
            None
        }
    }

    /// Parses Linux `/proc/meminfo` (values in KiB).
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn parse_proc_meminfo(text: &str) -> Option<MemorySnapshot> {
        let mut total_kib = None;
        let mut avail_kib = None;
        let mut free_kib = 0u64;
        let mut buffers_kib = 0u64;
        let mut cached_kib = 0u64;
        let mut reclaimable_kib = 0u64;
        for line in text.lines() {
            let Some((key, rest)) = line.split_once(':') else { continue };
            let Some(val) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) else { continue };
            match key {
                "MemTotal" => total_kib = Some(val),
                "MemAvailable" => avail_kib = Some(val),
                "MemFree" => free_kib = val,
                "Buffers" => buffers_kib = val,
                "Cached" => cached_kib = val,
                "SReclaimable" => reclaimable_kib = val,
                _ => {}
            }
        }
        let total = total_kib.filter(|&k| k > 0)?.saturating_mul(1024);
        let avail = avail_kib
            .unwrap_or_else(|| free_kib.saturating_add(buffers_kib).saturating_add(cached_kib).saturating_add(reclaimable_kib))
            .saturating_mul(1024)
            .min(total);
        Some(MemorySnapshot { total_bytes: total, available_bytes: avail })
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn parse_cgroup_v2_path(proc_self_cgroup: &str) -> Option<String> {
        proc_self_cgroup
            .lines()
            .find_map(|l| l.strip_prefix("0::"))
            .map(|p| p.trim().to_owned())
            .filter(|p| !p.is_empty())
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn parse_cgroup_v1_memory_path(proc_self_cgroup: &str) -> Option<String> {
        for line in proc_self_cgroup.lines() {
            let mut parts = line.splitn(3, ':');
            let _id = parts.next()?;
            let controllers = parts.next()?;
            let path = parts.next()?;
            if controllers.split(',').any(|c| c == "memory") {
                let p = path.trim();
                if !p.is_empty() {
                    return Some(p.to_owned());
                }
            }
        }
        None
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn parse_cgroup_limit(text: &str) -> Option<u64> {
        let s = text.trim();
        if s.is_empty() || s == "max" {
            return None;
        }
        let val: u64 = s.parse().ok()?;
        // Cgroup v1 reports ~2^63-4096 when unlimited.
        if val == 0 || val >= (1u64 << 60) {
            return None;
        }
        Some(val)
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn parse_cgroup_inactive_file(stat_text: &str, v1: bool) -> u64 {
        let mut fallback = 0u64;
        for line in stat_text.lines() {
            let mut parts = line.split_whitespace();
            let (Some(k), Some(v)) = (parts.next(), parts.next()) else { continue };
            let Ok(bytes) = v.parse::<u64>() else { continue };
            if v1 && k == "total_inactive_file" {
                return bytes;
            }
            if k == "inactive_file" {
                if !v1 {
                    return bytes;
                }
                fallback = bytes;
            }
        }
        fallback
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    fn cgroup_candidate_dirs(root: &Path, rel: Option<&str>) -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        if let Some(rel) = rel {
            let trimmed = rel.trim_start_matches('/');
            let mut cur = if trimmed.is_empty() { root.to_path_buf() } else { root.join(trimmed) };
            loop {
                if cur.starts_with(root) && !dirs.contains(&cur) {
                    dirs.push(cur.clone());
                }
                if cur == root {
                    break;
                }
                let Some(parent) = cur.parent() else { break };
                cur = parent.to_path_buf();
            }
        }
        let root_buf = root.to_path_buf();
        if !dirs.contains(&root_buf) {
            dirs.push(root_buf);
        }
        dirs
    }

    /// Reads cgroup v2 (`memory.max` + `memory.current`) or cgroup v1
    /// (`memory/memory.limit_in_bytes` + `memory.usage_in_bytes`) headroom under `cgroup_root`.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn cgroup_memory_in_root(cgroup_root: &Path, proc_self_cgroup: &str, host_total: u64) -> Option<MemorySnapshot> {
        let mut best_limit: Option<u64> = None;
        let mut best_avail: Option<u64> = None;
        // Try cgroup v2 first.
        let v2_rel = parse_cgroup_v2_path(proc_self_cgroup);
        for dir in cgroup_candidate_dirs(cgroup_root, v2_rel.as_deref()) {
            let Ok(max_text) = fs::read_to_string(dir.join("memory.max")) else { continue };
            let Some(limit) = parse_cgroup_limit(&max_text) else { continue };
            if limit > host_total {
                continue;
            }
            let Ok(cur_text) = fs::read_to_string(dir.join("memory.current")) else { continue };
            let Ok(current) = cur_text.trim().parse::<u64>() else { continue };
            let inactive_file = fs::read_to_string(dir.join("memory.stat"))
                .ok()
                .map_or(0, |s| parse_cgroup_inactive_file(&s, false));
            let effective_used = current.saturating_sub(inactive_file);
            let avail = limit.saturating_sub(effective_used);
            best_limit = Some(best_limit.map_or(limit, |prev| prev.min(limit)));
            best_avail = Some(best_avail.map_or(avail, |prev| prev.min(avail)));
        }
        if let (Some(total_bytes), Some(available_bytes)) = (best_limit, best_avail) {
            return Some(MemorySnapshot { total_bytes, available_bytes });
        }
        // Fallback: cgroup v1 (`<cgroup_root>/memory`).
        let v1_root = cgroup_root.join("memory");
        let v1_rel = parse_cgroup_v1_memory_path(proc_self_cgroup);
        for dir in cgroup_candidate_dirs(&v1_root, v1_rel.as_deref()) {
            let Ok(limit_text) = fs::read_to_string(dir.join("memory.limit_in_bytes")) else { continue };
            let Some(limit) = parse_cgroup_limit(&limit_text) else { continue };
            if limit > host_total {
                continue;
            }
            let Ok(usage_text) = fs::read_to_string(dir.join("memory.usage_in_bytes")) else { continue };
            let Ok(usage) = usage_text.trim().parse::<u64>() else { continue };
            let inactive_file = fs::read_to_string(dir.join("memory.stat"))
                .ok()
                .map_or(0, |s| parse_cgroup_inactive_file(&s, true));
            let effective_used = usage.saturating_sub(inactive_file);
            let avail = limit.saturating_sub(effective_used);
            best_limit = Some(best_limit.map_or(limit, |prev| prev.min(limit)));
            best_avail = Some(best_avail.map_or(avail, |prev| prev.min(avail)));
        }
        best_limit.zip(best_avail).map(|(total_bytes, available_bytes)| MemorySnapshot { total_bytes, available_bytes })
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn combine_host_and_cgroup(host: MemorySnapshot, cgroup: Option<MemorySnapshot>) -> MemorySnapshot {
        match cgroup {
            Some(cg) => {
                let total = host.total_bytes.min(cg.total_bytes);
                let avail = host.available_bytes.min(cg.available_bytes).min(total);
                MemorySnapshot { total_bytes: total, available_bytes: avail }
            }
            None => host,
        }
    }

    #[cfg(target_os = "linux")]
    pub(super) fn system_memory() -> Option<MemorySnapshot> {
        let meminfo = fs::read_to_string("/proc/meminfo").ok()?;
        let host = parse_proc_meminfo(&meminfo)?;
        let proc_cgroup = fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
        let cg = cgroup_memory_in_root(Path::new("/sys/fs/cgroup"), &proc_cgroup, host.total_bytes);
        Some(combine_host_and_cgroup(host, cg))
    }

    #[cfg(target_os = "macos")]
    pub(super) fn system_memory() -> Option<MemorySnapshot> {
        use std::ffi::{c_char, c_int, c_void};
        unsafe extern "C" {
            fn sysctlbyname(name: *const c_char, old: *mut c_void, old_len: *mut usize, new: *mut c_void, new_len: usize) -> c_int;
            static mach_task_self_: libc::mach_port_t;
            fn mach_host_self() -> libc::mach_port_t;
            fn mach_port_deallocate(task: libc::mach_port_t, name: libc::mach_port_t) -> libc::kern_return_t;
        }
        let mut total: u64 = 0;
        let mut len = size_of::<u64>();
        // SAFETY: `total` is `len` bytes and `sysctlbyname` only writes to it.
        let rc = unsafe { sysctlbyname(c"hw.memsize".as_ptr(), (&raw mut total).cast(), &mut len, std::ptr::null_mut(), 0) };
        if rc != 0 || len != size_of::<u64>() || total == 0 {
            return None;
        }
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_size = u64::try_from(page_size).ok().filter(|&p| p > 0)?;
        let mut vm: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
        let mut count = libc::HOST_VM_INFO64_COUNT;
        // SAFETY: `host` is a send right acquired from `mach_host_self()`, passed
        // with a zeroed `vm_statistics64` buffer sized by `HOST_VM_INFO64_COUNT`,
        // and deallocated immediately after the call.
        let kr = unsafe {
            let host = mach_host_self();
            let kr = libc::host_statistics64(host, libc::HOST_VM_INFO64, (&raw mut vm).cast(), &mut count);
            mach_port_deallocate(mach_task_self_, host);
            kr
        };
        if kr != libc::KERN_SUCCESS {
            return None;
        }
        // On XNU, `vm.free_count` already includes `vm.speculative_count`.
        // Reclaimable memory is free + inactive + purgeable pages.
        let avail_pages = u64::from(vm.free_count)
            .saturating_add(u64::from(vm.inactive_count))
            .saturating_add(u64::from(vm.purgeable_count));
        let available_bytes = avail_pages.saturating_mul(page_size).min(total);
        Some(MemorySnapshot { total_bytes: total, available_bytes })
    }

    #[cfg(windows)]
    pub(super) fn system_memory() -> Option<MemorySnapshot> {
        #[repr(C)]
        #[derive(Default)]
        struct MemoryStatusEx {
            length: u32,
            memory_load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page_file: u64,
            avail_page_file: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
        }
        let mut status = MemoryStatusEx { length: size_of::<MemoryStatusEx>() as u32, ..Default::default() };
        // SAFETY: `status.length` equals `size_of::<MemoryStatusEx>()` and the API only writes to `status`.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        (ok != 0 && status.total_phys > 0).then_some(MemorySnapshot {
            total_bytes: status.total_phys,
            available_bytes: status.avail_phys.min(status.total_phys),
        })
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    pub(super) fn system_memory() -> Option<MemorySnapshot> {
        None
    }

    /// Converts a platform `rusage.ru_maxrss` value to bytes.
    /// Apple platforms report bytes; Linux/Android/BSD report KiB.
    pub(super) fn ru_maxrss_to_bytes_for(raw: i64, is_bytes: bool) -> Option<u64> {
        let val = u64::try_from(raw).ok().filter(|&v| v > 0)?;
        Some(if is_bytes { val } else { val.saturating_mul(1024) })
    }

    #[cfg(unix)]
    pub(super) fn ru_maxrss_to_bytes(raw: i64) -> Option<u64> {
        ru_maxrss_to_bytes_for(raw, cfg!(target_vendor = "apple"))
    }

    /// Waits for `child` and returns its exit status together with its peak RSS in bytes.
    #[cfg(unix)]
    pub(super) fn wait_with_rusage(child: Child) -> io::Result<(ExitStatus, Option<u64>)> {
        use std::os::unix::process::ExitStatusExt;
        let pid = child.id() as libc::pid_t;
        let mut status: libc::c_int = 0;
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        loop {
            // SAFETY: `pid` is our direct child process, `status` and `usage` are valid writable pointers.
            let rc = unsafe { libc::wait4(pid, &mut status, 0, &mut usage) };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            break;
        }
        // `child` has no Unix Drop that reaps; dropping it closes any remaining stdio pipes.
        drop(child);
        Ok((ExitStatus::from_raw(status), ru_maxrss_to_bytes(usage.ru_maxrss as i64)))
    }

    #[cfg(windows)]
    pub(super) fn wait_with_rusage(mut child: Child) -> io::Result<(ExitStatus, Option<u64>)> {
        use std::ffi::c_void;
        use std::os::windows::io::AsRawHandle;

        #[repr(C)]
        #[derive(Default)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn K32GetProcessMemoryInfo(process: *mut c_void, counters: *mut ProcessMemoryCounters, cb: u32) -> i32;
        }

        let status = child.wait()?;
        let mut counters = ProcessMemoryCounters { cb: size_of::<ProcessMemoryCounters>() as u32, ..Default::default() };
        // SAFETY: `child` holds an open process handle until dropped; `cb` matches struct size.
        let ok = unsafe { K32GetProcessMemoryInfo(child.as_raw_handle(), &mut counters, counters.cb) };
        let peak = (ok != 0 && counters.peak_working_set_size > 0).then_some(counters.peak_working_set_size as u64);
        Ok((status, peak))
    }

    #[cfg(not(any(unix, windows)))]
    pub(super) fn wait_with_rusage(mut child: Child) -> io::Result<(ExitStatus, Option<u64>)> {
        Ok((child.wait()?, None))
    }

    /// Smooths a newly measured peak RSS against the prior estimate: reacts
    /// immediately upward so growing crates don't under-reserve, and decays
    /// smoothly downward (`3/4 * old + 1/4 * new`) so stale spikes fade out.
    pub(super) fn smooth_rss(prev: Option<u64>, measured: u64) -> u64 {
        let measured = measured.max(MIN_RECORDED_RSS);
        match prev {
            None => measured,
            Some(old) if measured >= old => measured,
            Some(old) => (old.saturating_mul(3).saturating_add(measured)) / 4,
        }
    }

    pub(super) fn lookup_crate_rss(root: &Path, job: &JobProfile) -> u64 {
        let Ok(text) = fs::read_to_string(root.join("rss-weights.tsv")) else {
            return DEFAULT_ESTIMATED_RSS;
        };
        for line in text.lines() {
            let mut fields = line.split('\t');
            let (Some(krate), Some(profile), Some(bytes)) = (fields.next(), fields.next(), fields.next()) else {
                continue;
            };
            if krate == job.crate_name && profile == job.profile && let Ok(v) = bytes.parse::<u64>() && v > 0 {
                return v;
            }
        }
        DEFAULT_ESTIMATED_RSS
    }

    pub(super) fn record_crate_rss(root: &Path, job: &JobProfile, measured_bytes: u64) {
        if measured_bytes == 0 || job.crate_name.is_empty() {
            return;
        }
        if fs::create_dir_all(root).is_err() {
            return;
        }
        let Ok(lock) = open(&root.join("rss-weights.lock")) else { return };
        if !try_lock_with_timeout(&lock, MEM_LOCK_DROP_TIMEOUT).unwrap_or(false) {
            return;
        }
        let path = root.join("rss-weights.tsv");
        let mut entries: HashMap<(String, String), (u64, u64)> = HashMap::new();
        if let Ok(text) = fs::read_to_string(&path) {
            for line in text.lines() {
                let mut fields = line.split('\t');
                let (Some(krate), Some(profile), Some(bytes), Some(ts)) =
                    (fields.next(), fields.next(), fields.next(), fields.next())
                else {
                    continue;
                };
                if let (Ok(bytes), Ok(ts)) = (bytes.parse::<u64>(), ts.parse::<u64>()) {
                    entries.insert((krate.to_owned(), profile.to_owned()), (bytes, ts));
                }
            }
        }
        let key = (job.crate_name.clone(), job.profile.clone());
        let prev = entries.get(&key).map(|&(b, _)| b);
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        entries.insert(key, (smooth_rss(prev, measured_bytes), now));
        let mut list: Vec<_> = entries.into_iter().collect();
        if list.len() > MAX_WEIGHT_ENTRIES {
            list.sort_by_key(|a| std::cmp::Reverse(a.1.1));
            list.truncate(MAX_WEIGHT_ENTRIES);
        }
        let mut out = String::with_capacity(list.len() * 40);
        for ((krate, profile), (bytes, ts)) in list {
            use std::fmt::Write as _;
            let _ = writeln!(out, "{krate}\t{profile}\t{bytes}\t{ts}");
        }
        let tmp = root.join(format!(".rss-weights-{}.tmp", unique_marker_token()));
        if fs::write(&tmp, out).is_ok() {
            if fs::rename(&tmp, &path).is_err() {
                let _ = fs::remove_file(&tmp);
            }
        } else {
            let _ = fs::remove_file(&tmp);
        }
        let _ = lock.unlock();
    }

    /// Active cross-process memory reservation. Held until the compilation finishes
    /// (or until both wrapper and child `rustc` exit/die).
    #[derive(Debug)]
    pub(super) struct MemoryReservation {
        root: PathBuf,
        token: String,
        marker_path: PathBuf,
        marker: Option<File>,
        drop_lock_timeout: Duration,
    }

    impl MemoryReservation {
        pub(super) fn share_with_children(&self) {
            if let Some(file) = &self.marker {
                share_with_children(file);
            }
        }
    }

    impl Drop for MemoryReservation {
        fn drop(&mut self) {
            if let Some(file) = self.marker.take() {
                let _ = file.unlock();
                drop(file);
            }
            if let Ok(lock) = open(&self.root.join("mem.lock"))
                && try_lock_with_timeout(&lock, self.drop_lock_timeout).unwrap_or(false)
            {
                let active_dir = self.root.join("mem-active");
                let mut entries = load_live_reservations(&self.root, &active_dir, Some(&self.token));
                entries.retain(|e| e.token != self.token);
                let _ = save_reservations(&self.root, &entries);
                let _ = fs::remove_file(&self.marker_path);
                let _ = lock.unlock();
            } else {
                let _ = fs::remove_file(&self.marker_path);
            }
        }
    }

    /// Outcome of [`try_reserve`].
    #[derive(Debug)]
    pub(super) enum ReserveOutcome {
        /// Admitted with a tracked cross-process memory reservation.
        Reserved(MemoryReservation),
        /// Admitted without a reservation (unavailable memory snapshot or
        /// `mem.lock` contention timeout).
        AdmitBypass,
        /// Denied by memory policy; caller should release CPU slot and back off.
        Denied,
    }

    struct ActiveEntry {
        token: String,
        pid: u32,
        est_rss: u64,
        heavy: bool,
    }

    fn marker_is_alive(path: &Path) -> bool {
        let Ok(file) = File::options().read(true).write(true).open(path) else {
            return false;
        };
        match try_lock(&file) {
            Ok(false) => true,
            Ok(true) => {
                let _ = file.unlock();
                drop(file);
                let _ = fs::remove_file(path);
                false
            }
            Err(_) => false,
        }
    }

    fn load_live_reservations(root: &Path, active_dir: &Path, skip_token: Option<&str>) -> Vec<ActiveEntry> {
        let mut live = Vec::new();
        let Ok(mut file) = File::open(root.join("mem-state.tsv")) else {
            return live;
        };
        let mut text = String::new();
        if file.read_to_string(&mut text).is_err() {
            return live;
        }
        for line in text.lines() {
            let mut fields = line.split('\t');
            let (Some(token), Some(pid), Some(est_rss), Some(heavy)) =
                (fields.next(), fields.next(), fields.next(), fields.next())
            else {
                continue;
            };
            if skip_token == Some(token) {
                continue;
            }
            let (Ok(pid), Ok(est_rss)) = (pid.parse::<u32>(), est_rss.parse::<u64>()) else {
                continue;
            };
            let heavy = heavy == "1";
            if marker_is_alive(&active_dir.join(token)) {
                live.push(ActiveEntry { token: token.to_owned(), pid, est_rss, heavy });
            }
        }
        live
    }

    fn save_reservations(root: &Path, entries: &[ActiveEntry]) -> io::Result<()> {
        let mut file = open(&root.join("mem-state.tsv"))?;
        file.set_len(0)?;
        file.rewind()?;
        let mut buf = String::with_capacity(entries.len() * 40);
        for e in entries {
            use std::fmt::Write as _;
            let _ = writeln!(buf, "{}\t{}\t{}\t{}", e.token, e.pid, e.est_rss, u8::from(e.heavy));
        }
        file.write_all(buf.as_bytes())
    }

    /// Sweeps any unlocked stale files in `<root>/mem-active/`.
    pub(super) fn sweep_stale_markers(root: &Path) {
        let active_dir = root.join("mem-active");
        let Ok(rd) = fs::read_dir(&active_dir) else { return };
        let Ok(lock) = open(&root.join("mem.lock")) else { return };
        if lock.try_lock().is_err() {
            return;
        }
        for entry in rd.flatten() {
            let path = entry.path();
            let _ = marker_is_alive(&path);
        }
        let live = load_live_reservations(root, &active_dir, None);
        let _ = save_reservations(root, &live);
        let _ = lock.unlock();
    }

    /// Atomically checks memory policy against live active jobs and reserves
    /// `est_rss` if permitted. Returns [`ReserveOutcome::Denied`] when the
    /// caller should release its CPU slot and wait.
    pub(super) fn try_reserve(
        root: &Path,
        source: &PolicySource,
        est_rss: u64,
    ) -> io::Result<ReserveOutcome> {
        try_reserve_with_timeouts(root, source, est_rss, MEM_LOCK_ACQUIRE_TIMEOUT, MEM_LOCK_DROP_TIMEOUT)
    }

    pub(super) fn try_reserve_with_timeouts(
        root: &Path,
        source: &PolicySource,
        est_rss: u64,
        acquire_timeout: Duration,
        drop_timeout: Duration,
    ) -> io::Result<ReserveOutcome> {
        // When no memory snapshot is available (and no explicit cap), admit
        // immediately rather than looping forever.
        let Some((policy, live_available)) = source.evaluate() else {
            return Ok(ReserveOutcome::AdmitBypass);
        };
        let active_dir = root.join("mem-active");
        if !active_dir.is_dir() {
            fs::create_dir_all(&active_dir)?;
        }
        let lock = open(&root.join("mem.lock"))?;
        if !try_lock_with_timeout(&lock, acquire_timeout)? {
            return Ok(ReserveOutcome::AdmitBypass);
        }
        let result = (|| {
            let mut live = load_live_reservations(root, &active_dir, None);
            let active_jobs = live.len();
            let reserved_rss: u64 = live.iter().fold(0u64, |acc, e| acc.saturating_add(e.est_rss));
            let active_heavy = live.iter().filter(|e| e.heavy).count();
            if !policy.can_admit(active_jobs, reserved_rss, active_heavy, est_rss, live_available) {
                let _ = save_reservations(root, &live);
                return Ok(ReserveOutcome::Denied);
            }
            let pid = std::process::id();
            let token = unique_marker_token();
            let marker_path = active_dir.join(&token);
            let marker = open(&marker_path)?;
            if !try_lock(&marker)? {
                return Ok(ReserveOutcome::Denied);
            }
            let heavy = policy.is_heavy(est_rss);
            live.push(ActiveEntry { token: token.clone(), pid, est_rss, heavy });
            save_reservations(root, &live)?;
            Ok(ReserveOutcome::Reserved(MemoryReservation {
                root: root.to_path_buf(),
                token,
                marker_path,
                marker: Some(marker),
                drop_lock_timeout: drop_timeout,
            }))
        })();
        let _ = lock.unlock();
        result
    }
}

/// A process that ends with this one.
#[cfg(windows)]
mod job {
    use std::ffi::c_void;
    use std::io;
    use std::os::windows::io::{AsHandle, AsRawHandle, FromRawHandle, OwnedHandle};
    use std::os::windows::process::CommandExt;
    use std::process::{Child, Command};

    #[repr(C)]
    #[derive(Default)]
    struct Limits {
        times: [i64; 2],
        flags: u32,
        working_set: [usize; 2],
        active_processes: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
        io: [u64; 6],
        memory: [usize; 4],
    }

    const EXTENDED_LIMIT_INFORMATION: i32 = 9;
    const KILL_ON_JOB_CLOSE: u32 = 0x2000;
    const CREATE_SUSPENDED: u32 = 0x4;
    const SNAPSHOT_THREADS: u32 = 0x4;
    const THREAD_SUSPEND_RESUME: u32 = 0x2;

    /// `THREADENTRY32`.
    #[repr(C)]
    #[derive(Default)]
    struct Thread {
        size: u32,
        usage: u32,
        id: u32,
        process: u32,
        priority: [i32; 2],
        flags: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(job: *mut c_void, class: i32, info: *const c_void, len: u32) -> i32;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        fn CreateToolhelp32Snapshot(flags: u32, process: u32) -> *mut c_void;
        fn Thread32First(snapshot: *mut c_void, thread: *mut Thread) -> i32;
        fn Thread32Next(snapshot: *mut c_void, thread: *mut Thread) -> i32;
        fn OpenThread(access: u32, inherit: i32, id: u32) -> *mut c_void;
        fn ResumeThread(thread: *mut c_void) -> u32;
        fn WaitForSingleObject(handle: *mut c_void, milliseconds: u32) -> u32;
    }

    /// Starts `cmd` in a job of its own, which it is in before it runs: it is
    /// suspended until then. It does not run at all when this fails.
    pub fn spawn(cmd: &mut Command) -> io::Result<(Child, Job)> {
        let handle = create()?;
        limit(&handle, KILL_ON_JOB_CLOSE)?;
        let child = cmd.creation_flags(CREATE_SUSPENDED).spawn();
        cmd.creation_flags(0);
        let mut child = child?;
        match assign(&handle, &child).and_then(|process| resume(child.id()).map(|()| process)) {
            Ok(process) => Ok((child, Job { handle, process })),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                Err(e)
            }
        }
    }

    fn create() -> io::Result<OwnedHandle> {
        // SAFETY: no attributes (no child inherits it), no name.
        let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: a handle that is ours.
        Ok(unsafe { OwnedHandle::from_raw_handle(handle) })
    }

    fn limit(job: &OwnedHandle, flags: u32) -> io::Result<()> {
        let limits = Limits { flags, ..Limits::default() };
        // SAFETY: a valid handle, and the structure of this class.
        let set = unsafe { SetInformationJobObject(job.as_raw_handle(), EXTENDED_LIMIT_INFORMATION, (&raw const limits).cast(), size_of::<Limits>() as u32) };
        if set == 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
    }

    fn assign(job: &OwnedHandle, child: &Child) -> io::Result<OwnedHandle> {
        let process = child.as_handle().try_clone_to_owned()?;
        // SAFETY: two valid handles.
        if unsafe { AssignProcessToJobObject(job.as_raw_handle(), process.as_raw_handle()) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(process)
    }

    /// Resumes the first thread of a process. (std keeps its handle to itself.)
    fn resume(process: u32) -> io::Result<()> {
        // SAFETY: every thread of the system; a handle that is ours.
        let snapshot = unsafe { CreateToolhelp32Snapshot(SNAPSHOT_THREADS, 0) };
        if snapshot as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        let snapshot = unsafe { OwnedHandle::from_raw_handle(snapshot) };
        let mut thread = Thread { size: size_of::<Thread>() as u32, ..Thread::default() };
        // SAFETY (the loop): a valid snapshot, and a structure that says its size.
        let mut more = unsafe { Thread32First(snapshot.as_raw_handle(), &mut thread) };
        while more != 0 {
            if thread.process == process {
                // SAFETY: the process is not over, nor is its first thread.
                let handle = unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, thread.id) };
                if handle.is_null() {
                    return Err(io::Error::last_os_error());
                }
                let handle = unsafe { OwnedHandle::from_raw_handle(handle) };
                // SAFETY: a valid handle.
                match unsafe { ResumeThread(handle.as_raw_handle()) } {
                    u32::MAX => return Err(io::Error::last_os_error()),
                    // One that something else (an antivirus) started.
                    0 => {}
                    _ => return Ok(()),
                }
            }
            thread.size = size_of::<Thread>() as u32;
            more = unsafe { Thread32Next(snapshot.as_raw_handle(), &mut thread) };
        }
        Err(io::Error::other("the process has no suspended thread"))
    }

    /// What is in it ends with this process, or when this is dropped while
    /// the process it was made for runs.
    #[derive(Debug)]
    pub struct Job {
        handle: OwnedHandle,
        process: OwnedHandle,
    }

    impl Drop for Job {
        fn drop(&mut self) {
            // SAFETY: a valid handle.
            if unsafe { WaitForSingleObject(self.process.as_raw_handle(), 0) } == 0 {
                // It ended. The servers of the linker live on.
                let _ = limit(&self.handle, 0);
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::time::{Duration, Instant};

        #[test]
        fn a_process_runs_once_it_is_in_its_job_and_ends_with_it() {
            let mut cmd = Command::new("cmd");
            cmd.args(["/c", "exit 7"]);
            let (mut child, job) = spawn(&mut cmd).unwrap();
            assert_eq!(child.wait().unwrap().code(), Some(7));
            drop(job);
            // The command is not left suspending what it starts.
            assert_eq!(cmd.status().unwrap().code(), Some(7));
            let mut cmd = Command::new("ping");
            let (mut child, job) = spawn(cmd.args(["-n", "60", "127.0.0.1"]).stdout(std::process::Stdio::null())).unwrap();
            std::thread::sleep(Duration::from_millis(100));
            assert!(child.try_wait().unwrap().is_none());
            let t = Instant::now();
            drop(job);
            child.wait().unwrap();
            assert!(t.elapsed() < Duration::from_secs(20));
        }
    }
}

/// Cargo, started by [`Build::spawn`].
pub struct Cargo {
    pub child: Child,
    #[cfg(windows)]
    _job: Option<job::Job>,
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
use broker::Broker;

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
mod broker {
    use super::*;
    use std::io::Read;
    use std::os::unix::fs::OpenOptionsExt;
    use std::sync::{Condvar, Mutex};
    use std::thread::JoinHandle;

    /// How often a broker checks its FIFO during a burst and its grace period.
    const TICK: Duration = Duration::from_millis(3);
    const IDLE_TICK: Duration = Duration::from_millis(10);
    /// How many uncontended idle ticks to keep extra tokens warm in the FIFO
    /// across short serial gaps between parallel backend phases (~60 ms).
    const IDLE_GRACE: u8 = 20;

    /// Serves the jobserver of one rustc.
    #[derive(Debug)]
    pub struct Broker {
        pub fifo: PathBuf,
        /// The private directory of `fifo` in a shared temporary directory,
        /// removed after it.
        _tmp: Option<crate::private_tmp::PrivateDir>,
        /// Whose files rustc shares: it uses the slots its threads run on.
        pub scheduler: Arc<Scheduler>,
        over: Arc<(Mutex<bool>, Condvar)>,
        thread: Option<JoinHandle<()>>,
    }

    fn make_fifo(path: &Path) -> io::Result<File> {
        let name = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).map_err(io::Error::other)?;
        // SAFETY: a C string.
        if unsafe { libc::mkfifo(name.as_ptr(), 0o600 as libc::mode_t) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // Not blocking: this open file description is not rustc's.
        File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(path)
    }

    impl Broker {
        /// `None`: rustc keeps the jobserver of cargo.
        pub fn start(scheduler: &Scheduler) -> Option<Broker> {
            let scheduler = Arc::new(scheduler.kept_open().ok()?);
            let name = format!("jobserver-{}", std::process::id());
            // The path is a word of `CARGO_MAKEFLAGS`.
            let usable = |dir: &Path| dir.to_str().is_some_and(|d| !d.contains(char::is_whitespace));
            let home = scheduler.build.as_ref().map(|b| b.dir.clone()).filter(|dir| usable(dir));
            let (fifo, tmp) = match home {
                Some(dir) => (dir.join(name), None),
                // Not at a predictable path of a shared `/tmp`, where another
                // user could have put a symlink or a FIFO of their own.
                None => {
                    let tmp = crate::private_tmp::PrivateDir::new("jobserver").ok().filter(|tmp| usable(tmp.path()))?;
                    (tmp.path().join(name), Some(tmp))
                }
            };
            let _ = fs::remove_file(&fifo);
            let file = make_fifo(&fifo).ok()?;
            let over = Arc::new((Mutex::new(false), Condvar::new()));
            let mut broker = Broker { fifo, _tmp: tmp, scheduler: scheduler.clone(), over: over.clone(), thread: None };
            let max = scheduler.build.as_ref().map_or(scheduler.machine.n, |b| b.n.min(scheduler.machine.n)) - 1;
            if max > 0 {
                broker.thread = Some(std::thread::Builder::new().spawn(move || serve(&scheduler, file, max, &over)).ok()?);
            }
            Some(broker)
        }
    }

    impl Drop for Broker {
        fn drop(&mut self) {
            *self.over.0.lock().unwrap() = true;
            self.over.1.notify_all();
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
            let _ = fs::remove_file(&self.fifo);
        }
    }

    fn serve(scheduler: &Scheduler, mut fifo: File, max: usize, over: &(Mutex<bool>, Condvar)) {
        // One per token rustc has, in the FIFO or in use.
        let mut granted: Vec<Permit> = Vec::new();
        let mut idle_ticks: u8 = 0;
        loop {
            let mut tokens = [b'+'; 256];
            let idle = fifo.read(&mut tokens).unwrap_or(0);
            let contended = scheduler.contended();
            let in_grace = idle_ticks < IDLE_GRACE;
            let mut give = if contended {
                idle_ticks = 0;
                0
            } else if idle > 0 && in_grace {
                // Keep tokens warm across short serial gaps between parallel
                // phases. The waiting lock signals demand for machine slots
                // without probing the whole pool on every tick.
                idle_ticks += 1;
                idle
            } else {
                // One spare token: rustc's next thread does not wait for a tick.
                idle.min(1)
            };
            granted.truncate(granted.len() - (idle - give).min(granted.len()));
            if idle == 0 {
                idle_ticks = 0;
                if !contended {
                    // Start with one spare token; once rustc consumes it,
                    // grant all available uncontended slots up to `max` so
                    // parallel optimizer/codegen phases hit full width in one tick.
                    let want = if granted.is_empty() { 1 } else { max - granted.len() };
                    for _ in 0..want {
                        let Ok(Some(permit)) = scheduler.try_acquire() else { break };
                        granted.push(permit);
                        give += 1;
                    }
                }
            }
            if give > 0 {
                const PLUS: [u8; 64] = [b'+'; 64];
                let mut rem = give;
                while rem > 0 {
                    let n = rem.min(PLUS.len());
                    if fifo.write_all(&PLUS[..n]).is_err() {
                        break;
                    }
                    rem -= n;
                }
            }
            // Keep polling quickly while any tokens are in use. Once the
            // grace period ends, an idle broker holds at most one spare.
            let delay = if granted.is_empty() || (idle == 1 && granted.len() == 1 && !in_grace) {
                IDLE_TICK
            } else {
                TICK
            };
            let guard = over.0.lock().unwrap();
            if *guard || *over.1.wait_timeout(guard, delay).unwrap().0 {
                return;
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn until(what: &str, mut done: impl FnMut() -> bool) {
            let t = Instant::now();
            while !done() {
                assert!(t.elapsed() < Duration::from_secs(10), "{what}");
                std::thread::sleep(Duration::from_millis(2));
            }
        }

        #[test]
        fn a_rustc_gets_the_slots_nobody_uses_and_gives_them_back() {
            let dir = crate::store::test_dir("scheduler-broker");
            let build = Build::start(&dir, 4, 3).unwrap();
            let scheduler = build.scheduler();
            let first = scheduler.acquire().unwrap();
            let broker = Broker::start(&scheduler).unwrap();
            let mut client = File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(&broker.fifo).unwrap();
            let mut token = [0];
            // `-j 3`: two threads besides the first, though the machine has three.
            let mut held = 0;
            until("two tokens", || {
                held += client.read(&mut token).unwrap_or(0);
                held == 2
            });
            std::thread::sleep(TICK * 4);
            assert_eq!(client.read(&mut token).unwrap_or(0), 0);
            assert!(scheduler.try_acquire().unwrap().is_none());
            // Another build's rustc takes the last slot of the machine, and
            // a second one waits until rustc gives a token back.
            let other = Scheduler::new(&dir, 4, None);
            let taken = other.acquire().unwrap();
            std::thread::scope(|s| {
                let waiter = s.spawn(|| other.acquire().unwrap());
                std::thread::sleep(TICK * 4);
                assert!(!waiter.is_finished());
                client.write_all(b"+").unwrap();
                drop(waiter.join().unwrap());
            });
            drop((taken, broker, first));
            // The end of the rustc gives everything back, the token it did
            // not return too.
            let all: Vec<_> = (0..4).map(|_| other.try_acquire().unwrap().unwrap()).collect();
            assert!(other.try_acquire().unwrap().is_none());
            drop((all, build));
            assert_eq!(fs::read_dir(dir.join("builds")).unwrap().count(), 0);
            fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        fn broker_ramps_to_full_width_and_yields_on_contention() {
            let dir = crate::store::test_dir("scheduler-broker-ramp");
            let build = Build::start(&dir, 8, 8).unwrap();
            let scheduler = build.scheduler();
            let first = scheduler.acquire().unwrap();
            let broker = Broker::start(&scheduler).unwrap();
            let mut client = File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(&broker.fifo).unwrap();
            let mut buf = [b'+'; 7];
            // Consuming the spare lets the broker ramp up to full width.
            until("first token", || client.read(&mut buf[..1]).unwrap_or(0) == 1);
            let mut held = 1;
            until("all extra tokens", || {
                held += client.read(&mut buf[..7 - held]).unwrap_or(0);
                held == 7
            });
            let other = Scheduler::new(&dir, 8, None);
            assert!(other.try_acquire().unwrap().is_none());

            // Register a waiter before returning tokens so the broker sees
            // contention even if it reads the returned tokens immediately.
            let waiting = Handle::new(open(&dir.join("waiting")).unwrap()).lock_shared().unwrap();
            client.write_all(&buf).unwrap();
            let mut got = Vec::new();
            until("all returned slots released under contention", || {
                got.extend(other.try_acquire().unwrap());
                got.len() == held
            });
            drop(waiting);
            drop((got, broker, first, build));
            fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        fn without_a_build_the_fifo_is_in_a_private_directory_removed_after_it() {
            use std::os::unix::fs::{FileTypeExt, PermissionsExt};
            let dir = crate::store::test_dir("scheduler-broker-tmp");
            fs::create_dir_all(dir.join("slots")).unwrap();
            let scheduler = Scheduler::new(&dir, 2, None);
            let broker = Broker::start(&scheduler).unwrap();
            let private = broker.fifo.parent().unwrap().to_path_buf();
            assert_ne!(private, std::env::temp_dir());
            assert!(private.starts_with(std::env::temp_dir()));
            let meta = fs::symlink_metadata(&private).unwrap();
            assert!(meta.is_dir());
            assert_eq!(meta.permissions().mode() & 0o777, 0o700);
            assert!(fs::symlink_metadata(&broker.fifo).unwrap().file_type().is_fifo());
            drop(broker);
            assert!(!private.exists());
            fs::remove_dir_all(dir).unwrap();
        }
    }
}

/// The front-end's side: one build.
pub struct Build {
    root: PathBuf,
    dir: PathBuf,
    slots: usize,
    jobs: usize,
    /// Locked for as long as the build runs.
    owner: Option<Slot>,
    /// Cargo is given a jobserver from outside.
    jobserver: bool,
}

impl Build {
    /// `root`: the scheduler's directory.
    pub fn start(root: &Path, slots: usize, jobs: usize) -> io::Result<Build> {
        let builds = root.join("builds");
        fs::create_dir_all(root.join("slots"))?;
        fs::create_dir_all(&builds)?;
        // A directory whose owner nobody has locked is a dead build's: not
        // one that is just being made, under this lock.
        let making = open(&root.join("builds.lock"))?;
        making.lock()?;
        for entry in fs::read_dir(&builds)?.flatten() {
            let owner = File::options().write(true).open(entry.path().join("owner"));
            let dead = match &owner {
                Ok(f) => try_lock(f).unwrap_or(false),
                Err(e) => e.kind() == io::ErrorKind::NotFound,
            };
            if dead {
                // (Still locked: see `keep`.)
                let _ = fs::remove_dir_all(entry.path());
            }
        }
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let dir = builds.join(format!("{}-{nanos}", std::process::id()));
        fs::create_dir(&dir)?;
        let owner = Handle::new(open(&dir.join("owner"))?).lock_shared()?;
        if mem::memory_gating_enabled() {
            mem::sweep_stale_markers(root);
        }
        Ok(Build { root: root.into(), dir, slots, jobs, owner: Some(owner), jobserver: false })
    }

    /// Cargo uses a jobserver from outside, which its rustcs keep.
    pub fn with_jobserver(mut self, jobserver: bool) -> Build {
        self.jobserver = jobserver;
        self
    }

    /// Cargo and what it runs keep the build's directory, if this process
    /// is killed before they end.
    pub fn configure(&self, cmd: &mut Command) {
        cmd.env(DIR, &self.root).env(SLOTS, self.slots.to_string()).env(BUILD, &self.dir).env(JOBS, self.jobs.to_string());
        if self.jobserver {
            cmd.env(JOBSERVER, "1");
        } else {
            cmd.env_remove(JOBSERVER);
        }
        if let Some(owner) = &self.owner {
            share_with_children(&owner.0.file);
        }
    }

    /// Starts cargo. `build`: `cmd` is configured for it. Where cargo cannot
    /// hold the lock on the build's directory, it ends with this process.
    pub fn spawn(build: Option<&Build>, cmd: &mut Command) -> io::Result<Cargo> {
        #[cfg(windows)]
        if build.is_some() {
            match job::spawn(cmd) {
                Ok((child, job)) => return Ok(Cargo { child, _job: Some(job) }),
                // It could outlive the lock: it does not use the directory.
                Err(_) => disable(cmd),
            }
        }
        let _ = build;
        Ok(Cargo {
            child: cmd.spawn()?,
            #[cfg(windows)]
            _job: None,
        })
    }

    #[cfg(test)]
    fn scheduler(&self) -> Scheduler {
        Scheduler::new(&self.root, self.slots, Some((&self.dir, self.jobs)))
    }
}

impl Drop for Build {
    fn drop(&mut self) {
        let Some(owner) = self.owner.take().map(|owner| owner.0.clone()) else { return };
        // Not while a wrapper that cargo left behind uses it.
        if let Ok(Some(_lock)) = owner.try_lock() {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}

/// No scheduling for what `cmd` runs, whatever this process inherited.
pub fn disable(cmd: &mut Command) {
    cmd.env_remove(DIR).env_remove(SLOTS).env_remove(BUILD).env_remove(JOBS).env_remove(JOBSERVER);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn concurrent_builds_share_the_slots() {
        let dir = crate::store::test_dir("scheduler-share");
        let builds: Vec<Build> = (0..4).map(|_| Build::start(&dir, 3, 8).unwrap()).collect();
        let (active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|s| {
            for build in &builds {
                for _ in 0..4 {
                    s.spawn(|| {
                        for _ in 0..4 {
                            let permit = build.scheduler().acquire().unwrap();
                            peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                            std::thread::sleep(Duration::from_millis(3));
                            active.fetch_sub(1, Ordering::SeqCst);
                            drop(permit);
                        }
                    });
                }
            }
        });
        assert_eq!(peak.into_inner(), 3);
        drop(builds);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_build_stays_within_its_own_jobs() {
        let dir = crate::store::test_dir("scheduler-jobs");
        let (one, two) = (Build::start(&dir, 4, 1).unwrap(), Build::start(&dir, 4, 8).unwrap());
        let first = one.scheduler().try_acquire().unwrap().unwrap();
        assert!(one.scheduler().try_acquire().unwrap().is_none());
        let rest: Vec<_> = (0..3).map(|_| two.scheduler().try_acquire().unwrap().unwrap()).collect();
        assert!(two.scheduler().try_acquire().unwrap().is_none());
        drop(rest);
        assert!(one.scheduler().try_acquire().unwrap().is_none());
        drop(first);
        // A build with fewer slots for the machine uses the first ones, and
        // the others leave them free while they can.
        let eco = Scheduler::new(&dir, 2, None);
        let max: Vec<_> = (0..2).map(|_| two.scheduler().try_acquire().unwrap().unwrap()).collect();
        let small: Vec<_> = (0..2).map(|_| eco.try_acquire().unwrap().unwrap()).collect();
        assert!(eco.try_acquire().unwrap().is_none());
        drop((max, small, one, two));
        fs::remove_dir_all(dir).unwrap();
    }

    const HOLDER: &str = "FORGE_TEST_SCHEDULER_HOLDER";
    const ORPHAN: &str = "FORGE_TEST_SCHEDULER_ORPHAN";

    fn this_test_binary(test: &str) -> Command {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", &format!("scheduler::tests::{test}")]).stdout(std::process::Stdio::null());
        cmd
    }

    /// Not a test of its own: the compiler of the next one. It ends when it
    /// is told to.
    #[test]
    fn helper_compiles_until_told() {
        let Some(dir) = std::env::var_os(ORPHAN) else { return };
        // It has a second thread, where it can be given a token for one.
        #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
        {
            use std::io::Read;
            let flags = std::env::var("CARGO_MAKEFLAGS").unwrap();
            let mut fifo = File::options().read(true).write(true).open(flags.split("fifo:").nth(1).unwrap()).unwrap();
            fifo.read_exact(&mut [0]).unwrap();
            fs::write(Path::new(&dir).join("token"), b"").unwrap();
        }
        let t = Instant::now();
        while !Path::new(&dir).join("end").exists() && t.elapsed() < Duration::from_secs(60) {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Not a test of its own: the process the next one kills.
    #[test]
    fn helper_holds_a_slot_until_killed() {
        let Some(dir) = std::env::var_os(HOLDER) else { return };
        let dir = Path::new(&dir);
        let build = Build::start(dir, 2, 2).unwrap();
        let mut lease = Lease::of(&build.scheduler(), keep(&build.dir), false);
        let mut compiler = lease.spawn(this_test_binary("helper_compiles_until_told").env(ORPHAN, dir)).unwrap();
        while cfg!(any(target_vendor = "apple", target_os = "linux", target_os = "android")) && !dir.join("token").exists() {
            std::thread::sleep(Duration::from_millis(5));
        }
        fs::write(dir.join("held.tmp"), compiler.id().to_string()).unwrap();
        fs::rename(dir.join("held.tmp"), dir.join("held")).unwrap();
        compiler.wait().unwrap();
        std::thread::sleep(Duration::from_secs(60));
    }

    #[test]
    fn a_killed_wrapper_s_slots_and_directory_are_its_compiler_s_until_it_ends() {
        let dir = crate::store::test_dir("scheduler-killed");
        let mut child = this_test_binary("helper_holds_a_slot_until_killed").env(HOLDER, &dir).spawn().unwrap();
        let t = Instant::now();
        while !dir.join("held").exists() {
            assert!(t.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(5));
        }
        // (Elsewhere, the compiler has one slot and the other is free.)
        let extra = cfg!(any(target_vendor = "apple", target_os = "linux", target_os = "android"));
        let scheduler = Scheduler::new(&dir, 2, None);
        let _other = if extra { None } else { scheduler.try_acquire().unwrap() };
        assert!(scheduler.try_acquire().unwrap().is_none());
        // (On Windows, a locked file cannot be read.)
        #[cfg(unix)]
        {
            let compiler: u32 = fs::read_to_string(dir.join("held")).unwrap().parse().unwrap();
            let holders = scheduler.machine.holders();
            assert!(holders.contains(&child.id()) && holders.contains(&compiler), "{holders:?}");
            assert!(!stopped(&holders));
        }
        let builds = || fs::read_dir(dir.join("builds")).unwrap().count();
        // A build that starts meanwhile leaves it alone.
        drop(Build::start(&dir, 2, 2).unwrap());
        assert_eq!(builds(), 1);
        // Concurrent callers wait for it...
        let got = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| {
                    let permit = scheduler.acquire().unwrap();
                    got.fetch_add(1, Ordering::SeqCst);
                    drop(permit);
                });
            }
            std::thread::sleep(Duration::from_millis(100));
            assert_eq!(got.load(Ordering::SeqCst), 0);
            assert!(scheduler.contended());
            // ...also once it is dead (SIGKILL on Unix), while its compiler
            // runs. (On Windows, that one is dead too.)
            child.kill().unwrap();
            child.wait().unwrap();
            if cfg!(unix) {
                std::thread::sleep(Duration::from_millis(100));
                assert_eq!(got.load(Ordering::SeqCst), 0);
                drop(Build::start(&dir, 2, 2).unwrap());
                assert_eq!(builds(), 1);
                fs::write(dir.join("end"), b"").unwrap();
            }
        });
        assert_eq!(got.into_inner(), 3);
        assert!(!scheduler.contended());
        // The dead processes' ids were in the file; the new holder's is now.
        let _permit = scheduler.try_acquire().unwrap().unwrap();
        #[cfg(unix)]
        assert_eq!(scheduler.machine.holders(), [std::process::id()]);
        let build = Build::start(&dir, 2, 2).unwrap();
        assert_eq!(builds(), 1);
        drop((build, _permit, _other));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_wrapper_keeps_the_directory_of_its_build() {
        let dir = crate::store::test_dir("scheduler-alive");
        let build = Build::start(&dir, 2, 2).unwrap();
        let path = build.dir.clone();
        let wrapper = keep(&path).unwrap();
        // Cargo ended before its wrapper, and so did the front-end.
        drop(build);
        assert!(path.join("owner").exists());
        drop(Build::start(&dir, 2, 2).unwrap());
        assert!(path.join("owner").exists());
        drop(wrapper);
        drop(Build::start(&dir, 2, 2).unwrap());
        assert!(!path.exists());
        assert!(keep(&path).is_none());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_slot_is_held_once_by_the_files_kept_open() {
        let dir = crate::store::test_dir("scheduler-open");
        let build = Build::start(&dir, 3, 2).unwrap();
        let scheduler = build.scheduler().kept_open().unwrap();
        // Locking a file again through the same descriptor would succeed.
        let held = [scheduler.try_acquire().unwrap().unwrap(), scheduler.try_acquire().unwrap().unwrap()];
        assert!(scheduler.try_acquire().unwrap().is_none());
        drop(held);
        drop(build.scheduler().try_acquire().unwrap().unwrap());
        // A shorter id over a longer text.
        let slot = scheduler.machine.try_acquire().unwrap().unwrap();
        slot.note(1);
        drop(slot);
        let _slot = scheduler.machine.try_acquire().unwrap().unwrap();
        #[cfg(unix)]
        assert_eq!(scheduler.machine.holders(), [std::process::id()]);
        drop((_slot, build));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_pool_kept_open_uses_every_slot() {
        let dir = crate::store::test_dir("scheduler-open-all");
        fs::create_dir_all(dir.join("slots")).unwrap();
        // More than the previous 64-file cap: every slot is pre-opened so
        // children inherit all of them and try_acquire does not open per tick.
        let n = 80;
        let scheduler = Scheduler::new(&dir, n, None).kept_open().unwrap();
        let open = scheduler.machine.open.as_ref().expect("kept_open populates open handles");
        assert_eq!(open.len(), n, "kept_open only opened {} of {n} slots", open.len());
        let held: Vec<_> = std::iter::from_fn(|| scheduler.try_acquire().unwrap()).collect();
        assert_eq!(held.len(), n, "a kept-open pool stopped at {} of {n} slots", held.len());
        for permit in &held {
            assert!(
                open.iter().any(|h| Arc::ptr_eq(h, &permit.machine.0)),
                "acquired slot was opened outside Pool::open and would not be inherited",
            );
        }
        drop(held);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn proc_stat_names_the_state_after_the_command() {
        assert!(proc_stat_stopped("1234 (sleep) T 1 1234 1234 0 -1"));
        assert!(proc_stat_stopped("1234 (a) b) t 1 1234"));
        assert!(!proc_stat_stopped("1234 (rustc) S 1 1234 1234 0 -1"));
        assert!(!proc_stat_stopped("1234 (T) R 1"));
        assert!(!proc_stat_stopped("garbage"));
    }

    #[cfg(unix)]
    #[test]
    fn a_stopped_process_is_noticed() {
        let mut child = Command::new("sleep").arg("60").spawn().unwrap();
        // The shell's `kill`: a slim Linux image has no `/bin/kill`.
        let signal = |name: &str| assert!(Command::new("sh").args(["-c", &format!("kill {name} {}", child.id())]).status().unwrap().success());
        assert!(!stopped(&[child.id()]));
        signal("-STOP");
        let t = Instant::now();
        while !stopped(&[std::process::id(), child.id()]) {
            assert!(t.elapsed() < Duration::from_secs(10));
        }
        signal("-CONT");
        child.kill().unwrap();
        child.wait().unwrap();
        assert!(!stopped(&[]));
    }

    #[test]
    fn parse_memory_limit_handles_units_and_rejects_invalid() {
        assert_eq!(mem::parse_memory_limit("8G"), Some(8 << 30));
        assert_eq!(mem::parse_memory_limit("8GiB"), Some(8 << 30));
        assert_eq!(mem::parse_memory_limit("8gb"), Some(8 << 30));
        assert_eq!(mem::parse_memory_limit("4096M"), Some(4096 << 20));
        assert_eq!(mem::parse_memory_limit("4096MiB"), Some(4096 << 20));
        assert_eq!(mem::parse_memory_limit(" 512K "), Some(512 << 10));
        assert_eq!(mem::parse_memory_limit("1.5G"), Some(1536 << 20));
        assert_eq!(mem::parse_memory_limit("1T"), Some(1u64 << 40));
        assert_eq!(mem::parse_memory_limit("1048576"), Some(1048576));
        assert_eq!(mem::parse_memory_limit("1048576B"), Some(1048576));
        assert_eq!(mem::parse_memory_limit(""), None);
        assert_eq!(mem::parse_memory_limit("0"), None);
        assert_eq!(mem::parse_memory_limit("0G"), None);
        assert_eq!(mem::parse_memory_limit("-4G"), None);
        assert_eq!(mem::parse_memory_limit("NaN"), None);
        assert_eq!(mem::parse_memory_limit("abc"), None);
    }

    #[test]
    fn proc_meminfo_and_cgroup_v2_v1_take_tighter_bound() {
        let meminfo = "\
MemTotal:       32768000 kB
MemFree:         4000000 kB
MemAvailable:   16384000 kB
Buffers:          500000 kB
Cached:          8000000 kB
";
        let host = mem::parse_proc_meminfo(meminfo).unwrap();
        assert_eq!(host.total_bytes, 32_768_000 * 1024);
        assert_eq!(host.available_bytes, 16_384_000 * 1024);

        // Fallback when MemAvailable is absent (older kernels).
        let legacy = "MemTotal: 8000000 kB\nMemFree: 1000000 kB\nBuffers: 200000 kB\nCached: 800000 kB\n";
        let legacy_snap = mem::parse_proc_meminfo(legacy).unwrap();
        assert_eq!(legacy_snap.available_bytes, 2_000_000 * 1024);

        // Cgroup v2 with parent limit and leaf `max` + reclaimable `inactive_file`.
        let dir = crate::store::test_dir("scheduler-cgroup-v2");
        let parent = dir.join("user.slice");
        let leaf = parent.join("app.scope");
        fs::create_dir_all(&leaf).unwrap();
        fs::write(parent.join("memory.max"), format!("{}\n", 4u64 << 30)).unwrap();
        fs::write(parent.join("memory.current"), format!("{}\n", 3u64 << 30)).unwrap();
        fs::write(parent.join("memory.stat"), format!("anon {}\ninactive_file {}\n", 1u64 << 30, 1u64 << 30)).unwrap();
        fs::write(leaf.join("memory.max"), "max\n").unwrap();
        fs::write(leaf.join("memory.current"), format!("{}\n", 512u64 << 20)).unwrap();

        let cg_v2 = mem::cgroup_memory_in_root(&dir, "0::/user.slice/app.scope\n", host.total_bytes).unwrap();
        assert_eq!(cg_v2.total_bytes, 4u64 << 30);
        // effective_used = 3 GiB - 1 GiB inactive_file = 2 GiB => avail = 2 GiB.
        assert_eq!(cg_v2.available_bytes, 2u64 << 30);
        let combined = mem::combine_host_and_cgroup(host, Some(cg_v2));
        assert_eq!(combined.total_bytes, 4u64 << 30);
        assert_eq!(combined.available_bytes, 2u64 << 30);
        fs::remove_dir_all(&dir).unwrap();

        // Cgroup v1 fallback when v2 files are absent.
        let dir1 = crate::store::test_dir("scheduler-cgroup-v1");
        let v1_dir = dir1.join("memory/docker/abc");
        fs::create_dir_all(&v1_dir).unwrap();
        fs::write(v1_dir.join("memory.limit_in_bytes"), format!("{}\n", 6u64 << 30)).unwrap();
        fs::write(v1_dir.join("memory.usage_in_bytes"), format!("{}\n", 5u64 << 30)).unwrap();
        fs::write(v1_dir.join("memory.stat"), format!("total_inactive_file {}\n", 2u64 << 30)).unwrap();

        let cg_v1 = mem::cgroup_memory_in_root(&dir1, "4:memory:/docker/abc\n", host.total_bytes).unwrap();
        assert_eq!(cg_v1.total_bytes, 6u64 << 30);
        assert_eq!(cg_v1.available_bytes, 3u64 << 30);
        // Unlimited v1 sentinel (~2^63) is ignored.
        assert_eq!(mem::parse_cgroup_limit("9223372036854771712\n"), None);
        fs::remove_dir_all(&dir1).unwrap();
    }

    #[test]
    fn ru_maxrss_unit_conversion_linux_vs_macos() {
        // Linux reports KiB.
        assert_eq!(mem::ru_maxrss_to_bytes_for(1024, false), Some(1024 * 1024));
        // macOS reports bytes.
        assert_eq!(mem::ru_maxrss_to_bytes_for(1024 * 1024, true), Some(1024 * 1024));
        assert_eq!(mem::ru_maxrss_to_bytes_for(0, false), None);
        assert_eq!(mem::ru_maxrss_to_bytes_for(-5, true), None);
    }

    #[test]
    fn memory_policy_gates_budget_heavy_crates_and_guarantees_forward_progress() {
        let snap = mem::MemorySnapshot { total_bytes: 16 << 30, available_bytes: 12 << 30 };
        let policy = mem::MemoryPolicy::from_snapshot(snap, Some(4 << 30));
        assert_eq!(policy.budget_bytes, 4 << 30);

        // Forward-progress guarantee: active_jobs == 0 ALWAYS admits even if
        // est_rss > budget AND live_available == 0!
        assert!(policy.can_admit(0, 0, 0, 10 << 30, 0));

        // Live available below headroom blocks a 2nd concurrent job.
        assert!(!policy.can_admit(1, 256 << 20, 0, 256 << 20, policy.headroom_bytes - 1));
        assert!(policy.can_admit(1, 256 << 20, 0, 256 << 20, policy.headroom_bytes));

        // Reserved RSS + est_rss exceeding budget blocks admission.
        assert!(!policy.can_admit(2, 3500 << 20, 0, 700 << 20, 12 << 30));
        assert!(policy.can_admit(2, 3000 << 20, 0, 700 << 20, 12 << 30));

        // Heavy crate (>= 35% of 4 GiB = 1.4 GiB) is serialized (max 1 concurrent).
        let heavy = 1536 << 20; // 1.5 GiB
        assert!(policy.is_heavy(heavy));
        assert_eq!(policy.max_concurrent_heavy(heavy), 1);
        assert!(!policy.can_admit(1, heavy, 1, heavy, 12 << 30));
        // A small crate still fits alongside 1 heavy crate while within budget.
        assert!(policy.can_admit(1, heavy, 1, 256 << 20, 12 << 30));

        // On a large 32 GiB budget, a 2.5 GiB crate (>= 2 GiB, < 35%) is capped at 2 concurrent.
        let large_snap = mem::MemorySnapshot { total_bytes: 64 << 30, available_bytes: 48 << 30 };
        let large_policy = mem::MemoryPolicy::from_snapshot(large_snap, Some(32 << 30));
        let giant = 2560 << 20;
        assert!(large_policy.is_heavy(giant));
        assert_eq!(large_policy.max_concurrent_heavy(giant), 2);
        assert!(large_policy.can_admit(1, giant, 1, giant, 48 << 30));
        assert!(!large_policy.can_admit(2, giant * 2, 2, giant, 48 << 30));
    }

    #[test]
    fn crate_rss_weights_persist_and_smooth() {
        let dir = crate::store::test_dir("scheduler-rss-weights");
        let job = JobProfile::new("my_crate", "opt3-link");
        // Unseen crate gets default baseline (256 MiB).
        assert_eq!(mem::lookup_crate_rss(&dir, &job), mem::DEFAULT_ESTIMATED_RSS);

        // First observation sets estimate immediately.
        mem::record_crate_rss(&dir, &job, 800 << 20);
        assert_eq!(mem::lookup_crate_rss(&dir, &job), 800 << 20);

        // Higher observation reacts immediately upward.
        mem::record_crate_rss(&dir, &job, 1200 << 20);
        assert_eq!(mem::lookup_crate_rss(&dir, &job), 1200 << 20);

        // Lower observation decays smoothly: (1200 * 3 + 400) / 4 = 1000 MiB.
        mem::record_crate_rss(&dir, &job, 400 << 20);
        assert_eq!(mem::lookup_crate_rss(&dir, &job), 1000 << 20);

        // Distinct profile key does not collide.
        let check_job = JobProfile::new("my_crate", "check");
        assert_eq!(mem::lookup_crate_rss(&dir, &check_job), mem::DEFAULT_ESTIMATED_RSS);

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn memory_reservations_gate_concurrent_jobs_and_clean_dead_entries() {
        let dir = crate::store::test_dir("scheduler-mem-gate");
        let build = Build::start(&dir, 4, 4).unwrap();
        let policy = mem::MemoryPolicy { budget_bytes: 1024 << 20, headroom_bytes: 256 << 20 };
        let src = mem::PolicySource::Fixed { policy, live_available: 4096 << 20 };

        // 4 threads each need 600 MiB under a 1 GiB budget => peak concurrency must be 1.
        let (active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let sched = build.scheduler();
                    let (permit, mem_res) = sched.acquire_with_memory_policy(600 << 20, Some(src)).unwrap();
                    peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(25));
                    active.fetch_sub(1, Ordering::SeqCst);
                    drop((permit, mem_res));
                });
            }
        });
        assert_eq!(peak.into_inner(), 1, "600 MiB jobs under 1 GiB budget must serialize");

        // Forward progress: a 2 GiB crate under a 1 GiB budget still acquires when idle.
        let (permit, mem_res) = build.scheduler().acquire_with_memory_policy(2048 << 20, Some(src)).unwrap();
        drop((permit, mem_res));

        // Simulate a crashed/SIGKILLed holder: an unlocked stale marker in mem-state.tsv.
        let active_dir = dir.join("mem-active");
        fs::create_dir_all(&active_dir).unwrap();
        fs::write(active_dir.join("999999-0"), b"").unwrap();
        fs::write(dir.join("mem-state.tsv"), format!("999999-0\t999999\t{}\t1\n", 1024u64 << 20)).unwrap();

        // Next reservation must prune the dead entry and admit immediately.
        let res = mem::try_reserve(&dir, &src, 600 << 20).unwrap();
        assert!(matches!(res, mem::ReserveOutcome::Reserved(_)), "dead reservation must be pruned automatically");
        assert!(!active_dir.join("999999-0").exists(), "stale marker file should be removed");
        drop((res, build));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn unavailable_memory_snapshot_admits_immediately() {
        let dir = crate::store::test_dir("scheduler-mem-unavail");
        let build = Build::start(&dir, 2, 2).unwrap();
        let src = mem::PolicySource::Unavailable;

        let t = Instant::now();
        let outcome = mem::try_reserve(&dir, &src, 600 << 20).unwrap();
        assert!(matches!(outcome, mem::ReserveOutcome::AdmitBypass));
        assert!(t.elapsed() < Duration::from_secs(2));

        let t = Instant::now();
        let (permit, mem_res) = build.scheduler().acquire_with_memory_policy(600 << 20, Some(src)).unwrap();
        assert!(mem_res.is_none());
        assert!(t.elapsed() < Duration::from_secs(2));
        drop((permit, build));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mem_lock_contention_does_not_hang_reserve_or_drop() {
        let dir = crate::store::test_dir("scheduler-mem-lock-timeout");
        fs::create_dir_all(&dir).unwrap();
        let policy = mem::MemoryPolicy { budget_bytes: 2048 << 20, headroom_bytes: 256 << 20 };
        let src = mem::PolicySource::Fixed { policy, live_available: 4096 << 20 };

        // Acquire a real reservation first with short lock timeouts.
        let res = match mem::try_reserve_with_timeouts(
            &dir,
            &src,
            256 << 20,
            Duration::from_millis(80),
            Duration::from_millis(80),
        )
        .unwrap()
        {
            mem::ReserveOutcome::Reserved(r) => r,
            other => panic!("expected Reserved, got {other:?}"),
        };
        let active_dir = dir.join("mem-active");
        let markers: Vec<PathBuf> = fs::read_dir(&active_dir).unwrap().map(|e| e.unwrap().path()).collect();
        assert_eq!(markers.len(), 1);
        let marker_name = markers[0].file_name().unwrap().to_string_lossy().into_owned();
        // Token format: `{pid}-{seq}-{ns}-{rand:016x}`.
        assert_eq!(marker_name.split('-').count(), 4, "unexpected marker token format: {marker_name}");

        // Hold `mem.lock` externally to simulate a suspended (`^Z`) holder.
        let external_lock = open(&dir.join("mem.lock")).unwrap();
        external_lock.lock().unwrap();

        // A concurrent `try_reserve` must NOT hang: it times out and bypasses cleanly.
        let t = Instant::now();
        let outcome = mem::try_reserve_with_timeouts(
            &dir,
            &src,
            256 << 20,
            Duration::from_millis(80),
            Duration::from_millis(80),
        )
        .unwrap();
        assert!(matches!(outcome, mem::ReserveOutcome::AdmitBypass));
        assert!(t.elapsed() < Duration::from_secs(2), "try_reserve hung on contended mem.lock");

        // Dropping the existing reservation must NOT hang and must still unlink its marker file.
        let t = Instant::now();
        drop(res);
        assert!(t.elapsed() < Duration::from_secs(2), "MemoryReservation::drop hung on contended mem.lock");
        assert!(!markers[0].exists(), "marker file must still be unlinked even when mem.lock is contended");

        let _ = external_lock.unlock();
        drop(external_lock);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn memory_io_error_keeps_cpu_scheduling_active() {
        let dir = crate::store::test_dir("scheduler-mem-io-err");
        let build = Build::start(&dir, 2, 2).unwrap();
        // Place a regular file at `mem-active` so `create_dir_all` fails with I/O error.
        fs::write(dir.join("mem-active"), b"not a directory").unwrap();

        let sched = build.scheduler();
        let lease = Lease::of_with_memory(
            &sched,
            keep(&build.dir),
            true,
            Some(JobProfile::new("demo", "dev")),
            256 << 20,
            Some(4 << 30),
            true,
        );
        assert!(lease.permit.is_some(), "CPU scheduling must remain active on memory I/O error");
        assert!(lease.mem.is_none(), "memory reservation should be disabled on I/O error");
        drop((lease, build));
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn memory_gating_disabled_skips_rss_weight_recording() {
        let dir = crate::store::test_dir("scheduler-mem-disabled");
        let build = Build::start(&dir, 2, 2).unwrap();
        let sched = build.scheduler();
        let mut lease = Lease::of_with_memory(
            &sched,
            keep(&build.dir),
            true,
            Some(JobProfile::new("demo", "dev")),
            256 << 20,
            None,
            false,
        );
        let child = lease.spawn(&mut Command::new("true")).unwrap();
        let status = lease.wait_and_record(child).unwrap();
        assert!(status.success());
        assert!(!dir.join("rss-weights.tsv").exists(), "FORGE_SCHEDULER_MEM=0 must not write rss-weights.tsv");
        assert!(!dir.join("rss-weights.lock").exists(), "FORGE_SCHEDULER_MEM=0 must not take rss-weights.lock");
        drop(build);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cpu_first_wait_loop_leaves_no_waiting_contention_or_slot_leaks() {
        let dir = crate::store::test_dir("scheduler-cpu-first");
        let build = Build::start(&dir, 2, 2).unwrap();
        let sched = build.scheduler();
        let policy = mem::MemoryPolicy { budget_bytes: 1024 << 20, headroom_bytes: 256 << 20 };
        let src = mem::PolicySource::Fixed { policy, live_available: 4096 << 20 };

        // Hold 1 CPU slot + 800 MiB memory reservation so a 2nd job can get a
        // CPU slot, gets denied by memory, and must release both CPU slot and `waiting`.
        let (p1, m1) = sched.acquire_with_memory_policy(800 << 20, Some(src)).unwrap();
        std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                let (p2, m2) = sched.acquire_with_memory_policy(800 << 20, Some(src)).unwrap();
                drop((p2, m2));
            });
            std::thread::sleep(Duration::from_millis(60));
            assert!(!waiter.is_finished(), "second 800 MiB job should wait on memory");
            // While waiting on memory, the second CPU slot must NOT stay locked,
            // and `waiting` must NOT stay contended.
            assert!(!sched.contended(), "memory-blocked waiter must not signal CPU contention");
            drop((p1, m1));
            waiter.join().unwrap();
        });
        assert!(!sched.contended());
        // Both CPU slots must be completely free afterwards.
        let both = [sched.try_acquire().unwrap().unwrap(), sched.try_acquire().unwrap().unwrap()];
        assert!(sched.try_acquire().unwrap().is_none());
        drop((both, build));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn system_memory_reports_nonzero_on_host() {
        let snap = mem::system_memory().expect("host should report memory snapshot");
        assert!(snap.total_bytes > 0);
        assert!(snap.available_bytes <= snap.total_bytes);
    }

    #[cfg(unix)]
    #[test]
    fn wait_with_rusage_measures_child_rss() {
        let child = Command::new("true").spawn().unwrap();
        let (status, rss) = mem::wait_with_rusage(child).unwrap();
        assert!(status.success());
        assert!(rss.is_some_and(|bytes| bytes > 0), "expected nonzero child peak RSS: {rss:?}");
    }
}
