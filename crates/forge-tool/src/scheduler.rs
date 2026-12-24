//! Machine-wide CPU and memory scheduler for concurrent `forge` builds.
//!
//! Each `rustc` holds a locked slot file under `$FORGE_HOME/scheduler/slots/<n>`
//! (inherited by the child on Unix; bound to a Job Object on Windows) so crashed
//! processes never leak slots. A FIFO jobserver ([`Broker`]) grants extra uncontended
//! slots for parallel `rustc`/Forge threads within the build's `-j` limit.
//! Any scheduling failure degrades gracefully instead of breaking the build.

// Suppress dead-code lints for broker-only helpers on targets without a FIFO broker.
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
/// Set when cargo uses an external jobserver (e.g. `make -j`).
const JOBSERVER: &str = "__FORGE_SCHEDULER_JOBSERVER";
/// Set inside a scheduled `rustc` so nested proc-macro builds do not deadlock on its own slot.
const HELD: &str = "__FORGE_SCHEDULER_HELD";

const WAIT: (Duration, Duration) = (Duration::from_millis(1), Duration::from_millis(20));
/// Delay before checking whether a slot/memory holder is stopped (`^Z`).
const SUSPICION: Duration = Duration::from_secs(3);

/// Opens or creates a scheduler file private to its owner (`0600` on Unix).
fn open_private(path: &Path, truncate: bool, read: bool) -> io::Result<File> {
    let mut options = File::options();
    options.create(true).truncate(truncate).read(read).write(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)
}

fn open(path: &Path) -> io::Result<File> {
    open_private(path, false, true)
}

fn write_private(path: &Path, data: &[u8]) -> io::Result<()> {
    open_private(path, true, false)?.write_all(data)
}

/// Creates `root` (`0700`) and any missing parent `$FORGE_HOME`; tightens legacy
/// world-readable scheduler directories owned by the current user back to `0700`.
fn create_root(root: &Path) -> io::Result<()> {
    crate::store::create_private_dir_all(root)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
        if let Ok(dir) = File::options().read(true).custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW).open(root)
            && let Ok(md) = dir.metadata()
            // SAFETY: `geteuid` cannot fail.
            && md.uid() == unsafe { libc::geteuid() }
            && md.mode() & 0o077 != 0
        {
            let _ = dir.set_permissions(fs::Permissions::from_mode(0o700));
        }
    }
    Ok(())
}

/// Returns `Ok(false)` if another holder already owns the lock.
fn try_lock(file: &File) -> io::Result<bool> {
    match file.try_lock() {
        Ok(()) => Ok(true),
        Err(TryLockError::WouldBlock) => Ok(false),
        Err(TryLockError::Error(e)) => Err(e),
    }
}

fn is_file_locked(file: &File) -> bool {
    match try_lock(file) {
        Ok(true) => file.unlock().is_err(),
        other => other.is_ok(),
    }
}

fn is_locked(path: &Path) -> bool {
    open(path).is_ok_and(|f| is_file_locked(&f))
}

/// Clears `CLOEXEC` so child processes (including `rustc` and its linker) inherit the lock.
#[cfg(unix)]
fn share_with_children(file: &File) {
    use std::os::fd::AsRawFd;
    // SAFETY: a descriptor of ours. (A failure only costs the sharing.)
    unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETFD, 0) };
}

#[cfg(not(unix))]
fn share_with_children(_: &File) {}

#[derive(Debug)]
struct Handle {
    file: File,
    /// Prevents this process from double-locking the same open file description.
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

/// Lock held until dropped or until this process and all inheriting children exit.
#[derive(Debug)]
struct Slot(Arc<Handle>);

impl Slot {
    fn note(&self, pid: u32) {
        let _ = writeln!(&self.0.file, "{pid}");
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        // Explicitly unlock in case a child still holds a duplicated descriptor.
        let _ = self.0.file.unlock();
        self.0.held.store(false, Ordering::Release);
    }
}

#[cfg(unix)]
fn is_fd_limit(err: &io::Error) -> bool {
    matches!(err.raw_os_error(), Some(libc::EMFILE | libc::ENFILE))
}

#[cfg(not(unix))]
fn is_fd_limit(_: &io::Error) -> bool {
    false
}

/// Pool of `n` numbered lock files (`0..n`), acquired top-down so larger builds leave
/// low-numbered slots free for smaller (`eco`) builds.
#[derive(Clone, Debug)]
struct Pool {
    dir: PathBuf,
    n: usize,
    open: Option<Arc<[Arc<Handle>]>>,
}

impl Pool {
    fn new(dir: PathBuf, n: usize) -> Pool {
        Pool { dir, n: n.max(1), open: None }
    }

    fn handle(&self, k: usize) -> io::Result<Arc<Handle>> {
        Ok(Handle::new(open(&self.dir.join(k.to_string()))?))
    }

    /// Pre-opens slot files for child lock inheritance, truncating with headroom on `EMFILE`/`ENFILE`.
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

    fn try_acquire(&self) -> io::Result<Option<Slot>> {
        let count = self.open.as_ref().map_or(self.n, |open| open.len());
        for i in 0..count {
            let handle = match &self.open {
                Some(open) => open[i].clone(),
                None => self.handle(self.n - 1 - i)?,
            };
            if let Some(slot) = handle.try_lock()? {
                let file = &mut &handle.file;
                let _ = file.set_len(0).and_then(|()| file.rewind());
                slot.note(std::process::id());
                return Ok(Some(slot));
            }
        }
        Ok(None)
    }

    fn holders(&self) -> Vec<u32> {
        (0..self.n)
            .map(|k| self.dir.join(k.to_string()))
            .filter(|path| is_locked(path))
            .filter_map(|path| fs::read_to_string(path).ok())
            .flat_map(|pids| pids.split_whitespace().filter_map(|pid| pid.parse().ok()).collect::<Vec<_>>())
            .collect()
    }
}

/// Right to run one thread.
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
    /// Pre-opened by brokers so `contended()` probes `flock` without `open`/`close` per tick.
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

    fn kept_open(&self) -> io::Result<Scheduler> {
        Ok(Scheduler {
            root: self.root.clone(),
            machine: self.machine.kept_open()?,
            build: self.build.as_ref().map(Pool::kept_open).transpose()?,
            waiting: open(&self.root.join("waiting")).ok().map(Arc::new),
        })
    }

    fn share_with_children(&self) {
        for handle in [Some(&self.machine), self.build.as_ref()].into_iter().flatten().filter_map(|p| p.open.as_ref()).flat_map(|o| o.iter()) {
            share_with_children(&handle.file);
        }
    }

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

    fn try_acquire(&self) -> io::Result<Option<Permit>> {
        let build = match &self.build {
            Some(pool) => match pool.try_acquire()? {
                None => return Ok(None),
                slot => slot,
            },
            None => None,
        };
        Ok(self.machine.try_acquire()?.map(|machine| Permit { build, machine }))
    }

    /// Waits for memory budget first (without claiming a CPU slot or signaling `waiting`),
    /// then acquires a CPU slot while retaining the memory reservation.
    fn acquire_with_memory_policy(
        &self,
        est_rss: u64,
        policy: Option<mem::PolicySource>,
    ) -> io::Result<(Permit, Option<MemoryReservation>, Option<mem::Held>)> {
        let mut gate = policy.map(|source| mem::Gate::new(&self.root, source, est_rss));
        let mut admitted = gate.is_none();
        let mut reservation = None;
        let mut checked = Instant::now();
        let mut waiting = None;
        let mut pause = WAIT.0;
        loop {
            if !admitted && let Some(g) = &mut gate {
                match g.poll() {
                    mem::Admit::Reserved(r) => {
                        reservation = Some(r);
                        admitted = true;
                        pause = WAIT.0;
                    }
                    mem::Admit::Bypass => {
                        admitted = true;
                        pause = WAIT.0;
                    }
                    mem::Admit::Wait => {}
                }
            }
            if admitted {
                if let Some(permit) = self.try_acquire()? {
                    return Ok((permit, reservation, gate.as_ref().and_then(mem::Gate::held)));
                }
                if waiting.is_none() {
                    waiting = Some(Handle::new(open(&self.root.join("waiting"))?).lock_shared()?);
                }
            }
            std::thread::sleep(pause);
            pause = (pause * 2).min(if admitted { WAIT.1 } else { mem::POLL });
            if checked.elapsed() >= SUSPICION {
                checked = Instant::now();
                let mut holders = self.machine.holders();
                if !admitted {
                    holders.extend(mem::holders(&self.root));
                }
                if stopped(&holders) {
                    return Err(io::Error::other("a holder of a slot is stopped"));
                }
            }
        }
    }

    fn contended(&self) -> bool {
        self.waiting.as_deref().map_or_else(|| is_locked(&self.root.join("waiting")), is_file_locked)
    }
}

/// Acquires a shared lock on `dir/owner` to prevent deletion; returns `None` if already removed.
fn keep(dir: &Path) -> Option<Slot> {
    let owner = dir.join("owner");
    let slot = Handle::new(File::options().read(true).write(true).open(&owner).ok()?).lock_shared().ok()?;
    owner.exists().then_some(slot)
}

/// Returns whether any of `pids` is stopped (`SIGSTOP`/`^Z`) or traced.
#[cfg(target_os = "linux")]
pub(crate) fn stopped(pids: &[u32]) -> bool {
    pids.iter().any(|pid| fs::read(format!("/proc/{pid}/stat")).is_ok_and(|b| proc_stat_stopped(&String::from_utf8_lossy(&b))))
}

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

/// Crate and build profile key for per-crate peak RSS weight tracking.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct JobProfile {
    pub crate_name: String,
    pub profile: String,
}

impl JobProfile {
    pub fn new(crate_name: &str, profile: &str) -> Self {
        let sanitize = |s: &str| s.chars().map(|c| if c.is_ascii_control() || c.is_whitespace() { '_' } else { c }).collect();
        Self { crate_name: sanitize(crate_name), profile: sanitize(profile) }
    }
}

/// CPU slot, memory reservation, and optional jobserver broker for one `rustc`.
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
    job_obj: Option<crate::child_job::Job>,
}

impl Lease {
    /// Waits for a CPU slot and memory budget for `job`.
    pub fn acquire_for(job: Option<JobProfile>) -> Lease {
        let Some((scheduler, alive)) = Scheduler::from_env() else { return Lease::default() };
        let jobserver = std::env::var_os(JOBSERVER).is_some();
        let mem_enabled = mem::memory_gating_enabled();
        let (est_rss, policy) = if mem_enabled {
            let est = job.as_ref().map_or(mem::DEFAULT_ESTIMATED_RSS, |j| mem::lookup_crate_rss(&scheduler.root, j));
            (est, mem::active_policy(mem::max_memory_from_env()))
        } else {
            (mem::DEFAULT_ESTIMATED_RSS, None)
        };
        let session = std::env::var_os("__FORGE_SESSION").map(PathBuf::from);
        Lease::of_with_memory(&scheduler, alive, jobserver, job, est_rss, policy, mem_enabled, session.as_deref())
    }

    #[allow(clippy::too_many_arguments)]
    fn of_with_memory(
        scheduler: &Scheduler,
        alive: Option<Slot>,
        jobserver: bool,
        job: Option<JobProfile>,
        est_rss: u64,
        policy: Option<mem::PolicySource>,
        record_rss: bool,
        session: Option<&Path>,
    ) -> Lease {
        let Ok((permit, mem, held)) = scheduler.acquire_with_memory_policy(est_rss, policy) else {
            return Lease::default();
        };
        if let (Some(held), Some(session)) = (held, session) {
            mem::log_wait(session, job.as_ref().map_or("", |j| &j.crate_name), held);
        }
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
            record_rss,
            #[cfg(windows)]
            job_obj: None,
        }
    }

    /// Spawns `cmd` inheriting this lease's locks and jobserver.
    pub fn spawn(&mut self, cmd: &mut Command) -> io::Result<Child> {
        let Some(permit) = &self.permit else { return crate::child::spawn(cmd) };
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
        let child = match crate::child_job::spawn(cmd) {
            Ok((child, job)) => {
                self.job_obj = Some(job);
                child
            }
            Err(_) => {
                *self = Lease::default();
                return cmd.env_remove(HELD).spawn();
            }
        };
        #[cfg(not(windows))]
        let child = crate::child::spawn(cmd)?;
        permit.machine.note(child.id());
        Ok(child)
    }

    /// Waits for `child`, updates per-crate RSS estimate on success, and releases the lease.
    pub fn wait_and_record(self, mut child: Child) -> io::Result<ExitStatus> {
        let (status, peak_rss) = if self.record_rss && self.scheduler_root.is_some() && self.job.is_some() {
            mem::wait_with_rusage(child)?
        } else {
            (child.wait()?, None)
        };
        if self.record_rss
            && status.success()
            && let (Some(rss), Some(root), Some(job)) = (peak_rss, &self.scheduler_root, &self.job)
        {
            mem::record_crate_rss(root, job, rss);
        }
        Ok(status)
    }
}

use mem::MemoryReservation;
pub(crate) use mem::SESSION_KIND as MEMORY_WAIT;

mod mem {
    use super::*;
    use std::collections::HashMap;

    pub(super) const DEFAULT_ESTIMATED_RSS: u64 = 256 << 20;
    const MIN_HEADROOM_BYTES: u64 = 1536 << 20;
    const HEADROOM_PERCENT: u64 = 15;
    const HEAVY_ABSOLUTE_BYTES: u64 = 2 << 30;
    const HEAVY_BUDGET_PERCENT: u64 = 35;
    const HEAVY_SLOT_BYTES: u64 = 12 << 30;
    const MAX_WEIGHT_ENTRIES: usize = 1024;
    const MIN_RECORDED_RSS: u64 = 16 << 20;
    pub(super) const MEM_LOCK_ACQUIRE_TIMEOUT: Duration = Duration::from_millis(750);
    pub(super) const MEM_LOCK_DROP_TIMEOUT: Duration = Duration::from_millis(250);
    pub(super) const POLL: Duration = Duration::from_millis(50);
    /// Wait threshold before claiming FIFO priority ahead of newer jobs.
    const STARVING: Duration = Duration::from_secs(3);
    /// Interval between locked table refreshes while denied (quick-look reads skip `mem.lock`).
    const LOOK: Duration = Duration::from_secs(1);
    /// Duration an unchanged `mem.mark` must persist before bypassing a stuck `mem.lock`.
    const STUCK: Duration = Duration::from_secs(3);
    pub(super) const NOTICE: Duration = Duration::from_secs(1);
    /// Session-log record prefix: `memwait <crate> <value> <ms> low|budget|heavy`.
    pub(crate) const SESSION_KIND: &str = "memwait";

    static MEM_SEQ: AtomicU64 = AtomicU64::new(0);

    /// Prefix distinguishing claim tokens from digit-prefixed reservation tokens;
    /// preserved across 4-field rewrites by older `forge` versions.
    const CLAIM: &str = "claim-";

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
        format!("{pid}-{seq}-{ns}-{:016x}", h.finish())
    }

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

    /// Acquires `mem.lock` within `timeout` and stamps `mem.mark` (separate file so Windows can read it).
    fn lock_mem(root: &Path, timeout: Duration) -> io::Result<Option<File>> {
        let lock = open(&root.join("mem.lock"))?;
        if !try_lock_with_timeout(&lock, timeout)? {
            return Ok(None);
        }
        let _ = write_private(&root.join("mem.mark"), unique_marker_token().as_bytes());
        Ok(Some(lock))
    }

    fn mem_mark(root: &Path) -> Vec<u8> {
        fs::read(root.join("mem.mark")).unwrap_or_default()
    }

    pub(super) fn memory_gating_enabled() -> bool {
        std::env::var("FORGE_SCHEDULER_MEM").ok().as_deref() != Some("0")
    }

    pub(super) fn max_memory_from_env() -> Option<u64> {
        std::env::var("FORGE_MAX_MEMORY").ok().and_then(|s| parse_memory_limit(&s))
    }

    pub(super) fn parse_memory_limit(raw: &str) -> Option<u64> {
        let lower = raw.trim().to_ascii_lowercase();
        if lower.is_empty() {
            return None;
        }
        let (num_str, mult) = [
            ("tib", 1u64 << 40), ("tb", 1 << 40), ("t", 1 << 40),
            ("gib", 1 << 30), ("gb", 1 << 30), ("g", 1 << 30),
            ("mib", 1 << 20), ("mb", 1 << 20), ("m", 1 << 20),
            ("kib", 1 << 10), ("kb", 1 << 10), ("k", 1 << 10),
            ("b", 1),
        ]
        .into_iter()
        .find_map(|(suf, m)| lower.strip_suffix(suf).map(|p| (p, m)))
        .unwrap_or((lower.as_str(), 1));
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

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct MemorySnapshot {
        pub total_bytes: u64,
        pub available_bytes: u64,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct MemoryPolicy {
        pub budget_bytes: u64,
        pub headroom_bytes: u64,
        /// Capped at detected auto-budget so an oversized cap cannot raise heavy concurrency above 2.
        pub(super) heavy_budget_bytes: u64,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Refusal {
        Low(u64),
        Budget(u64),
        Heavy(u64),
    }

    #[derive(Clone, Copy, Debug)]
    pub(super) struct Held {
        pub waited: Duration,
        pub why: Refusal,
    }

    impl MemoryPolicy {
        pub(super) fn from_snapshot(snap: MemorySnapshot, explicit_cap: Option<u64>) -> Self {
            let pct_headroom = (snap.total_bytes / 100).saturating_mul(HEADROOM_PERCENT);
            // Keep >= max(15%, 1.5 GiB), capped at 40% so small containers retain a usable budget.
            let headroom_bytes = pct_headroom.max(MIN_HEADROOM_BYTES).min(snap.total_bytes / 100 * 40);
            let auto_budget = snap.total_bytes.saturating_sub(headroom_bytes).max(1);
            let budget_bytes = explicit_cap.unwrap_or(auto_budget).max(1);
            Self { budget_bytes, headroom_bytes, heavy_budget_bytes: budget_bytes.min(auto_budget) }
        }

        pub(super) fn without_snapshot(cap: u64) -> Self {
            Self { budget_bytes: cap.max(1), headroom_bytes: 0, heavy_budget_bytes: 0 }
        }

        fn needs_serialization(&self, est_rss: u64) -> bool {
            100 * u128::from(est_rss) >= u128::from(HEAVY_BUDGET_PERCENT) * u128::from(self.budget_bytes)
        }

        pub(super) fn is_heavy(&self, est_rss: u64) -> bool {
            est_rss >= HEAVY_ABSOLUTE_BYTES || self.needs_serialization(est_rss)
        }

        fn max_concurrent_heavy(&self, est_rss: u64, largest_active: u64) -> u64 {
            if self.needs_serialization(est_rss) {
                return 1;
            }
            let per_crate = HEAVY_SLOT_BYTES.max(est_rss.max(largest_active).saturating_mul(2));
            (self.heavy_budget_bytes / per_crate).max(2)
        }

        pub(super) fn critical_bytes(&self) -> u64 {
            self.headroom_bytes / 3
        }

        /// Returns why a job must wait, or `None` if admitted. Always admits when idle
        /// (forward progress); below `headroom_bytes`, degrades concurrency down to 1 at `critical_bytes`.
        pub(super) fn refusal(
            &self,
            active: impl Iterator<Item = (u64, bool)>,
            est_rss: u64,
            live_available: u64,
        ) -> Option<Refusal> {
            let mut active = active.peekable();
            active.peek()?;
            let mut committed = est_rss;
            let (mut active_heavy, mut largest_heavy) = (0, 0);
            for (rss, heavy) in active {
                committed = committed.saturating_add(rss);
                if heavy {
                    active_heavy += 1;
                    largest_heavy = largest_heavy.max(rss);
                }
            }
            if live_available < self.headroom_bytes && committed > live_available.saturating_sub(self.critical_bytes()) {
                return Some(Refusal::Low(live_available));
            }
            if committed > self.budget_bytes {
                return Some(Refusal::Budget(self.budget_bytes));
            }
            if self.is_heavy(est_rss) {
                let limit = self.max_concurrent_heavy(est_rss, largest_heavy);
                if active_heavy >= limit {
                    return Some(Refusal::Heavy(limit));
                }
            }
            None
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
                    None => explicit_cap.map(|cap| (MemoryPolicy::without_snapshot(cap), u64::MAX)),
                },
                #[cfg(test)]
                PolicySource::Fixed { policy, live_available } => Some((policy, live_available)),
                #[cfg(test)]
                PolicySource::Unavailable => None,
            }
        }
    }

    pub(super) fn active_policy(explicit_cap: Option<u64>) -> Option<PolicySource> {
        (explicit_cap.is_some() || system_memory().is_some()).then_some(PolicySource::Live { explicit_cap })
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn parse_proc_meminfo(text: &str) -> Option<MemorySnapshot> {
        let (mut total, mut avail, mut fallback) = (None, None, 0u64);
        for line in text.lines() {
            let Some((key, rest)) = line.split_once(':') else { continue };
            let Some(val) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) else { continue };
            match key {
                "MemTotal" => total = Some(val),
                "MemAvailable" => avail = Some(val),
                "MemFree" | "Buffers" | "Cached" | "SReclaimable" => fallback = fallback.saturating_add(val),
                _ => {}
            }
        }
        let total_bytes = total.filter(|&k| k > 0)?.saturating_mul(1024);
        let available_bytes = avail.unwrap_or(fallback).saturating_mul(1024).min(total_bytes);
        Some(MemorySnapshot { total_bytes, available_bytes })
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn parse_cgroup_limit(text: &str) -> Option<u64> {
        // Rejects "max", 0, and cgroup v1's unlimited sentinel (~2^63-4096).
        text.trim().parse::<u64>().ok().filter(|&v| v > 0 && v < (1u64 << 60))
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    fn parse_cgroup_inactive_file(stat_text: &str, v1: bool) -> u64 {
        let mut fallback = 0u64;
        for line in stat_text.lines() {
            let mut p = line.split_whitespace();
            let (Some(k), Some(Ok(b))) = (p.next(), p.next().map(str::parse::<u64>)) else { continue };
            if k == if v1 { "total_inactive_file" } else { "inactive_file" } {
                return b;
            }
            if v1 && k == "inactive_file" {
                fallback = b;
            }
        }
        fallback
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    fn cgroup_candidate_dirs(root: &Path, rel: Option<&str>) -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        if let Some(rel) = rel.map(|r| r.trim_start_matches('/')).filter(|r| !r.is_empty()) {
            let mut cur = root.join(rel);
            while cur.starts_with(root) {
                dirs.push(cur.clone());
                if cur == root || !cur.pop() {
                    break;
                }
            }
        }
        if !dirs.iter().any(|d| d == root) {
            dirs.push(root.to_path_buf());
        }
        dirs
    }

    /// Reads cgroup v2 or v1 memory limits under `cgroup_root`.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn cgroup_memory_in_root(cgroup_root: &Path, proc_self_cgroup: &str, host_total: u64) -> Option<MemorySnapshot> {
        let scan = |root: &Path, rel: Option<&str>, lim_f: &str, cur_f: &str, v1: bool| -> Option<MemorySnapshot> {
            let (mut best_limit, mut best_avail): (Option<u64>, Option<u64>) = (None, None);
            for dir in cgroup_candidate_dirs(root, rel) {
                let Ok(max_text) = fs::read_to_string(dir.join(lim_f)) else { continue };
                let Some(limit) = parse_cgroup_limit(&max_text).filter(|&l| l <= host_total) else { continue };
                let Some(cur) = fs::read_to_string(dir.join(cur_f)).ok().and_then(|s| s.trim().parse::<u64>().ok()) else { continue };
                let inactive = fs::read_to_string(dir.join("memory.stat")).ok().map_or(0, |s| parse_cgroup_inactive_file(&s, v1));
                let avail = limit.saturating_sub(cur.saturating_sub(inactive));
                best_limit = Some(best_limit.map_or(limit, |p| p.min(limit)));
                best_avail = Some(best_avail.map_or(avail, |p| p.min(avail)));
            }
            best_limit.zip(best_avail).map(|(total_bytes, available_bytes)| MemorySnapshot { total_bytes, available_bytes })
        };
        let v2_rel = proc_self_cgroup.lines().find_map(|l| l.strip_prefix("0::").map(str::trim).filter(|p| !p.is_empty()));
        scan(cgroup_root, v2_rel, "memory.max", "memory.current", false).or_else(|| {
            let v1_rel = proc_self_cgroup.lines().find_map(|line| {
                let mut parts = line.splitn(3, ':');
                let (_, ctrls, path) = (parts.next()?, parts.next()?, parts.next()?.trim());
                (ctrls.split(',').any(|c| c == "memory") && !path.is_empty()).then_some(path)
            });
            scan(&cgroup_root.join("memory"), v1_rel, "memory.limit_in_bytes", "memory.usage_in_bytes", true)
        })
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) fn combine_host_and_cgroup(host: MemorySnapshot, cgroup: Option<MemorySnapshot>) -> MemorySnapshot {
        cgroup.map_or(host, |cg| {
            let total_bytes = host.total_bytes.min(cg.total_bytes);
            MemorySnapshot { total_bytes, available_bytes: host.available_bytes.min(cg.available_bytes).min(total_bytes) }
        })
    }

    #[cfg(target_os = "linux")]
    pub(super) fn system_memory() -> Option<MemorySnapshot> {
        let host = parse_proc_meminfo(&fs::read_to_string("/proc/meminfo").ok()?)?;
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
        let page_size = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok().filter(|&p| p > 0)?;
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
        let avail_pages = xnu_available_pages(
            vm.free_count.into(),
            vm.speculative_count.into(),
            vm.inactive_count.into(),
            vm.external_page_count.into(),
            vm.purgeable_count.into(),
        );
        Some(MemorySnapshot { total_bytes: total, available_bytes: avail_pages.saturating_mul(page_size).min(total) })
    }

    /// Available XNU pages: non-speculative free pages plus the larger of idle (`inactive + speculative`)
    /// and droppable (`external + purgeable`) sets, since their overlap is unknown.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(super) fn xnu_available_pages(free: u64, speculative: u64, inactive: u64, external: u64, purgeable: u64) -> u64 {
        let idle = inactive.saturating_add(speculative);
        let droppable = external.saturating_add(purgeable);
        free.saturating_sub(speculative).saturating_add(idle.max(droppable))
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

    pub(super) fn ru_maxrss_to_bytes_for(raw: i64, is_bytes: bool) -> Option<u64> {
        let val = u64::try_from(raw).ok().filter(|&v| v > 0)?;
        Some(if is_bytes { val } else { val.saturating_mul(1024) })
    }

    #[cfg(unix)]
    pub(super) fn ru_maxrss_to_bytes(raw: i64) -> Option<u64> {
        ru_maxrss_to_bytes_for(raw, cfg!(target_vendor = "apple"))
    }

    #[cfg(unix)]
    pub(super) fn wait_with_rusage(child: Child) -> io::Result<(ExitStatus, Option<u64>)> {
        use std::os::unix::process::ExitStatusExt;
        let pid = child.id() as libc::pid_t;
        let mut status: libc::c_int = 0;
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        loop {
            // SAFETY: `pid` is our direct child process, `status` and `usage` are valid writable pointers.
            if unsafe { libc::wait4(pid, &mut status, 0, &mut usage) } < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            break;
        }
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

    /// Reacts immediately upward; decays downward as `(3 * old + new) / 4`.
    pub(super) fn smooth_rss(prev: Option<u64>, measured: u64) -> u64 {
        let measured = measured.max(MIN_RECORDED_RSS);
        match prev {
            Some(old) if measured < old => (old.saturating_mul(3).saturating_add(measured)) / 4,
            _ => measured,
        }
    }

    pub(super) fn lookup_crate_rss(root: &Path, job: &JobProfile) -> u64 {
        let Ok(text) = fs::read_to_string(root.join("rss-weights.tsv")) else {
            return DEFAULT_ESTIMATED_RSS;
        };
        text.lines()
            .find_map(|line| {
                let mut f = line.split('\t');
                let (krate, profile, bytes) = (f.next()?, f.next()?, f.next()?);
                (krate == job.crate_name && profile == job.profile).then(|| bytes.parse::<u64>().ok().filter(|&v| v > 0)).flatten()
            })
            .unwrap_or(DEFAULT_ESTIMATED_RSS)
    }

    pub(super) fn record_crate_rss(root: &Path, job: &JobProfile, measured_bytes: u64) {
        if measured_bytes == 0 || job.crate_name.is_empty() || crate::store::create_private_dir_all(root).is_err() {
            return;
        }
        let Ok(lock) = open(&root.join("rss-weights.lock")) else { return };
        if !try_lock_with_timeout(&lock, MEM_LOCK_DROP_TIMEOUT).unwrap_or(false) {
            return;
        }
        let path = root.join("rss-weights.tsv");
        let mut entries: HashMap<(String, String), (u64, u64)> = fs::read_to_string(&path)
            .unwrap_or_default()
            .lines()
            .filter_map(|line| {
                let mut f = line.split('\t');
                Some(((f.next()?.to_owned(), f.next()?.to_owned()), (f.next()?.parse().ok()?, f.next()?.parse().ok()?)))
            })
            .collect();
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
        {
            use std::fmt::Write as _;
            for ((krate, profile), (bytes, ts)) in list {
                let _ = writeln!(out, "{krate}\t{profile}\t{bytes}\t{ts}");
            }
        }
        let tmp = root.join(format!(".rss-weights-{}.tmp", unique_marker_token()));
        if crate::store::create_private_file(&tmp).and_then(|mut f| f.write_all(out.as_bytes())).and_then(|()| fs::rename(&tmp, &path)).is_err() {
            let _ = fs::remove_file(&tmp);
        }
        let _ = lock.unlock();
    }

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

        fn release(mut self) {
            if let Some(file) = self.marker.take() {
                let _ = file.unlock();
                drop(file);
                let _ = fs::remove_file(&self.marker_path);
            }
        }
    }

    impl Drop for MemoryReservation {
        fn drop(&mut self) {
            let Some(file) = self.marker.take() else { return };
            let _ = file.unlock();
            drop(file);
            let lock = lock_mem(&self.root, self.drop_lock_timeout).ok().flatten();
            if lock.is_some() {
                let (entries, _) = load_live_reservations(&self.root, &self.root.join("mem-active"), Some(&self.token), false);
                let _ = save_reservations(&self.root, &entries);
            }
            let _ = fs::remove_file(&self.marker_path);
            if let Some(lock) = lock {
                let _ = lock.unlock();
            }
        }
    }

    #[derive(Debug)]
    pub(super) enum ReserveOutcome {
        Reserved(MemoryReservation),
        AdmitBypass,
        Denied(Refusal),
        Busy(Vec<u8>),
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Look {
        Full,
        Claim,
        Quick,
    }

    struct ActiveEntry {
        token: String,
        pid: u32,
        est_rss: u64,
        heavy: bool,
    }

    impl ActiveEntry {
        fn parse(line: &str) -> Option<ActiveEntry> {
            let mut f = line.split('\t');
            Some(ActiveEntry {
                token: f.next()?.to_owned(),
                pid: f.next()?.parse().ok()?,
                est_rss: f.next()?.parse().ok()?,
                heavy: f.next()? == "1",
            })
        }

        fn is_claim(&self) -> bool {
            self.token.starts_with(CLAIM)
        }
    }

    fn marker_is_alive(path: &Path) -> bool {
        let Ok(file) = File::options().read(true).write(true).open(path) else { return false };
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

    /// Loads live `mem-state.tsv` entries in order; without `every_claim`, stops probing claims
    /// after the first live one so wait checks scale with active jobs, not queued waiters.
    fn load_live_reservations(root: &Path, active_dir: &Path, skip_token: Option<&str>, every_claim: bool) -> (Vec<ActiveEntry>, bool) {
        let (mut live, mut left_out) = (Vec::new(), false);
        let Ok(text) = fs::read_to_string(root.join("mem-state.tsv")) else { return (live, left_out) };
        let mut first_claim = false;
        for line in text.lines() {
            let Some(entry) = ActiveEntry::parse(line).filter(|e| skip_token != Some(e.token.as_str())) else {
                left_out = true;
                continue;
            };
            let claim = entry.is_claim();
            if (claim && first_claim && !every_claim) || marker_is_alive(&active_dir.join(&entry.token)) {
                first_claim |= claim;
                live.push(entry);
            } else {
                left_out = true;
            }
        }
        (live, left_out)
    }

    fn save_reservations(root: &Path, entries: &[ActiveEntry]) -> io::Result<()> {
        let mut file = open(&root.join("mem-state.tsv"))?;
        file.set_len(0)?;
        file.rewind()?;
        let mut buf = String::with_capacity(entries.len() * 40);
        {
            use std::fmt::Write as _;
            for e in entries {
                let _ = writeln!(buf, "{}\t{}\t{}\t{}", e.token, e.pid, e.est_rss, u8::from(e.heavy));
            }
        }
        file.write_all(buf.as_bytes())
    }

    /// PIDs of active reservations plus the oldest claim (read lock-free for `stopped()` checks).
    pub(super) fn holders(root: &Path) -> Vec<u32> {
        let text = fs::read_to_string(root.join("mem-state.tsv")).unwrap_or_default();
        let mut first_claim = false;
        text.lines()
            .filter_map(|line| {
                let mut f = line.split('\t');
                if f.next()?.starts_with(CLAIM) && std::mem::replace(&mut first_claim, true) {
                    return None;
                }
                f.next()?.parse().ok()
            })
            .collect()
    }

    pub(super) fn sweep_stale_markers(root: &Path) -> bool {
        let active_dir = root.join("mem-active");
        let Ok(rd) = fs::read_dir(&active_dir) else { return true };
        let entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        let state_nonempty = fs::metadata(root.join("mem-state.tsv")).is_ok_and(|md| md.len() > 0);
        if entries.is_empty() && !state_nonempty {
            return true;
        }
        let Ok(Some(lock)) = lock_mem(root, Duration::ZERO) else { return false };
        for path in &entries {
            let _ = marker_is_alive(path);
        }
        let (live, _) = load_live_reservations(root, &active_dir, None, true);
        let _ = save_reservations(root, &live);
        let _ = lock.unlock();
        live.is_empty()
    }

    fn verdict(
        policy: &MemoryPolicy,
        table: &[ActiveEntry],
        claim: Option<&MemoryReservation>,
        est_rss: u64,
        live_available: u64,
    ) -> Option<Refusal> {
        let own = claim.map(|c| c.token.as_str());
        let ahead = table.iter().position(|e| Some(e.token.as_str()) == own).unwrap_or(table.len());
        let first = table[..ahead].iter().find(|e| e.is_claim());
        let active = table.iter().filter(|e| !e.is_claim()).chain(first).map(|e| (e.est_rss, e.heavy));
        policy.refusal(active, est_rss, live_available)
    }

    /// Atomically evaluates memory policy against active entries + oldest claim, reserving `est_rss`
    /// or registering a claim when starving. On `Look::Quick`, denials skip `mem.lock`.
    pub(super) fn try_reserve_as(
        root: &Path,
        source: &PolicySource,
        est_rss: u64,
        claim: &mut Option<MemoryReservation>,
        look: Look,
        acquire_timeout: Duration,
        drop_timeout: Duration,
    ) -> io::Result<ReserveOutcome> {
        let Some((policy, live_available)) = source.evaluate() else {
            return Ok(ReserveOutcome::AdmitBypass);
        };
        if look == Look::Quick {
            let text = fs::read_to_string(root.join("mem-state.tsv")).unwrap_or_default();
            let table: Vec<ActiveEntry> = text.lines().filter_map(ActiveEntry::parse).collect();
            if let Some(why) = verdict(&policy, &table, claim.as_ref(), est_rss, live_available) {
                return Ok(ReserveOutcome::Denied(why));
            }
        }
        let active_dir = root.join("mem-active");
        if !active_dir.is_dir() {
            crate::store::create_private_dir_all(&active_dir)?;
        }
        let Some(lock) = lock_mem(root, acquire_timeout)? else {
            return Ok(ReserveOutcome::Busy(mem_mark(root)));
        };
        let result = (|| {
            let (mut live, mut changed) = load_live_reservations(root, &active_dir, None, false);
            let heavy = policy.is_heavy(est_rss);
            if let Some(why) = verdict(&policy, &live, claim.as_ref(), est_rss, live_available) {
                if look == Look::Claim && claim.is_none() {
                    *claim = register(root, &active_dir, &mut live, est_rss, heavy, true, drop_timeout).ok();
                    changed |= claim.is_some();
                }
                if changed {
                    let _ = save_reservations(root, &live);
                }
                return Ok(ReserveOutcome::Denied(why));
            }
            // Lock new reservation marker before replacing/releasing the claim under `mem.lock`.
            let reservation = register(root, &active_dir, &mut live, est_rss, heavy, false, drop_timeout)?;
            if let Some(own) = claim.as_ref() {
                live.retain(|e| e.token != own.token);
            }
            if let Err(err) = save_reservations(root, &live) {
                reservation.release();
                return Err(err);
            }
            if let Some(own) = claim.take() {
                own.release();
            }
            Ok(ReserveOutcome::Reserved(reservation))
        })();
        let _ = lock.unlock();
        result
    }

    fn register(
        root: &Path,
        active_dir: &Path,
        live: &mut Vec<ActiveEntry>,
        est_rss: u64,
        heavy: bool,
        claim: bool,
        drop_timeout: Duration,
    ) -> io::Result<MemoryReservation> {
        let token = if claim { format!("{CLAIM}{}", unique_marker_token()) } else { unique_marker_token() };
        let marker_path = active_dir.join(&token);
        let marker = open(&marker_path)?;
        if !try_lock(&marker)? {
            return Err(io::Error::other("a new memory marker is locked"));
        }
        live.push(ActiveEntry { token: token.clone(), pid: std::process::id(), est_rss, heavy });
        Ok(MemoryReservation { root: root.to_path_buf(), token, marker_path, marker: Some(marker), drop_lock_timeout: drop_timeout })
    }

    pub(super) enum Admit {
        Reserved(MemoryReservation),
        Bypass,
        Wait,
    }

    pub(super) struct Gate<'a> {
        root: &'a Path,
        source: PolicySource,
        est_rss: u64,
        since: Option<Instant>,
        held: Option<Held>,
        claim: Option<MemoryReservation>,
        looked: Option<Instant>,
        busy: Option<(Instant, Vec<u8>)>,
        pub(super) acquire_timeout: Duration,
        pub(super) stuck: Duration,
    }

    impl<'a> Gate<'a> {
        pub(super) fn new(root: &'a Path, source: PolicySource, est_rss: u64) -> Gate<'a> {
            Gate { root, source, est_rss, since: None, held: None, claim: None, looked: None, busy: None, acquire_timeout: MEM_LOCK_ACQUIRE_TIMEOUT, stuck: STUCK }
        }

        pub(super) fn poll(&mut self) -> Admit {
            let look = if self.claim.is_none() && self.since.is_some_and(|s| s.elapsed() >= STARVING) {
                Look::Claim
            } else if self.looked.is_some_and(|at| at.elapsed() < LOOK) {
                Look::Quick
            } else {
                Look::Full
            };
            let outcome = try_reserve_as(self.root, &self.source, self.est_rss, &mut self.claim, look, self.acquire_timeout, MEM_LOCK_DROP_TIMEOUT);
            let busy = self.busy.take();
            let admit = match outcome {
                Ok(ReserveOutcome::Reserved(r)) => Admit::Reserved(r),
                Ok(ReserveOutcome::Denied(why)) => {
                    if look != Look::Quick {
                        self.looked = Some(Instant::now());
                    }
                    self.held = Some(Held { waited: Duration::ZERO, why });
                    self.since.get_or_insert_with(Instant::now);
                    Admit::Wait
                }
                Ok(ReserveOutcome::Busy(mark)) => {
                    let since = busy.filter(|(_, last)| *last == mark).map_or_else(Instant::now, |(s, _)| s);
                    if since.elapsed() >= self.stuck {
                        self.claim = None;
                        Admit::Bypass
                    } else {
                        self.busy = Some((since, mark));
                        Admit::Wait
                    }
                }
                Ok(ReserveOutcome::AdmitBypass) | Err(_) => {
                    self.claim = None;
                    Admit::Bypass
                }
            };
            if let (Some(held), Some(since)) = (&mut self.held, self.since) {
                held.waited = since.elapsed();
            }
            admit
        }

        pub(super) fn held(&self) -> Option<Held> {
            self.held
        }
    }

    /// Appends a wait notice to the front-end's session log (never stderr, which cargo replays).
    pub(super) fn log_wait(session: &Path, crate_name: &str, held: Held) {
        if held.waited < NOTICE {
            return;
        }
        let (value, why) = match held.why {
            Refusal::Low(available) => (available, "low"),
            Refusal::Budget(budget) => (budget, "budget"),
            Refusal::Heavy(limit) => (limit, "heavy"),
        };
        let line = format!("{SESSION_KIND}\t{crate_name}\t{value}\t{}\t{why}\n", held.waited.as_millis());
        if let Ok(mut f) = File::options().create(!cfg!(windows)).append(true).open(session) {
            let _ = f.write_all(line.as_bytes());
        }
    }
}

/// Cargo process spawned by [`Build::spawn`].
pub struct Cargo {
    pub child: Child,
    #[cfg(windows)]
    _job: Option<crate::child_job::Job>,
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

    const TICK: Duration = Duration::from_millis(3);
    const IDLE_TICK: Duration = Duration::from_millis(10);
    /// Uncontended idle ticks to keep extra tokens warm across serial compiler phases (~60 ms).
    const IDLE_GRACE: u8 = 20;

    #[derive(Debug)]
    pub struct Broker {
        pub fifo: PathBuf,
        _tmp: Option<crate::private_tmp::PrivateDir>,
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
        File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(path)
    }

    impl Broker {
        pub fn start(scheduler: &Scheduler) -> Option<Broker> {
            let scheduler = Arc::new(scheduler.kept_open().ok()?);
            let name = format!("jobserver-{}", std::process::id());
            let usable = |dir: &Path| dir.to_str().is_some_and(|d| !d.contains(char::is_whitespace));
            let home = scheduler.build.as_ref().map(|b| b.dir.clone()).filter(|d| usable(d));
            let (fifo, tmp) = match home {
                Some(dir) => (dir.join(name), None),
                None => {
                    let tmp = crate::private_tmp::PrivateDir::new("jobserver").ok().filter(|t| usable(t.path()))?;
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
                idle_ticks += 1;
                idle
            } else {
                idle.min(1)
            };
            granted.truncate(granted.len() - (idle - give).min(granted.len()));
            if idle == 0 {
                idle_ticks = 0;
                if !contended {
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
            let delay = if granted.is_empty() || (idle == 1 && granted.len() == 1 && !in_grace) { IDLE_TICK } else { TICK };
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

        fn start_broker(tag: &str, slots: usize, jobs: usize) -> (PathBuf, Build, Scheduler, Permit, Broker, File) {
            let dir = crate::store::test_dir(tag);
            let build = Build::start(&dir, slots, jobs).unwrap();
            let sched = build.scheduler();
            let first = sched.acquire().unwrap();
            let broker = Broker::start(&sched).unwrap();
            let client = File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(&broker.fifo).unwrap();
            (dir, build, sched, first, broker, client)
        }

        #[test]
        fn broker_respects_jobs_limit_yields_to_waiters_and_releases_on_drop() {
            let (dir, build, sched, first, broker, mut client) = start_broker("scheduler-broker", 4, 3);
            let (mut tok, mut held) = ([0], 0);
            until("two tokens", || { held += client.read(&mut tok).unwrap_or(0); held == 2 });
            std::thread::sleep(TICK * 4);
            assert!(client.read(&mut tok).unwrap_or(0) == 0 && sched.try_acquire().unwrap().is_none());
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
            let all: Vec<_> = (0..4).map(|_| other.try_acquire().unwrap().unwrap()).collect();
            assert!(other.try_acquire().unwrap().is_none());
            drop((all, build));
            assert_eq!(fs::read_dir(dir.join("builds")).unwrap().count(), 0);
            fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        fn broker_ramps_to_full_width_and_yields_on_contention() {
            let (dir, build, _sched, first, broker, mut client) = start_broker("scheduler-broker-ramp", 8, 8);
            let mut buf = [b'+'; 7];
            until("first token", || client.read(&mut buf[..1]).unwrap_or(0) == 1);
            let mut held = 1;
            until("all extra tokens", || { held += client.read(&mut buf[..7 - held]).unwrap_or(0); held == 7 });
            let other = Scheduler::new(&dir, 8, None);
            assert!(other.try_acquire().unwrap().is_none());
            let waiting = Handle::new(open(&dir.join("waiting")).unwrap()).lock_shared().unwrap();
            client.write_all(&buf).unwrap();
            let mut got = Vec::new();
            until("all returned slots released", || { got.extend(other.try_acquire().unwrap()); got.len() == held });
            drop((waiting, got, client, broker, first, build));
            fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        fn without_a_build_the_fifo_is_in_a_private_directory_removed_after_it() {
            use std::os::unix::fs::{FileTypeExt, PermissionsExt};
            let dir = crate::store::test_dir("scheduler-broker-tmp");
            fs::create_dir_all(dir.join("slots")).unwrap();
            let broker = Broker::start(&Scheduler::new(&dir, 2, None)).unwrap();
            let private = broker.fifo.parent().unwrap().to_path_buf();
            let meta = fs::symlink_metadata(&private).unwrap();
            assert!(private != std::env::temp_dir() && private.starts_with(std::env::temp_dir()));
            assert!(meta.is_dir() && meta.permissions().mode() & 0o777 == 0o700 && fs::symlink_metadata(&broker.fifo).unwrap().file_type().is_fifo());
            drop(broker);
            assert!(!private.exists());
            fs::remove_dir_all(dir).unwrap();
        }
    }
}

/// Stamp written on clean build exit to amortize stale-build/marker sweeps for `SWEEP_INTERVAL`.
const SWEEP_STAMP: &str = "sweep.stamp";
const SWEEP_INTERVAL: Duration = Duration::from_secs(60);

fn sweep_is_fresh(root: &Path, now: SystemTime, ttl: Duration) -> bool {
    !ttl.is_zero()
        && fs::metadata(root.join(SWEEP_STAMP))
            .ok()
            .and_then(|md| md.modified().ok())
            .and_then(|mtime| now.duration_since(mtime).ok())
            .is_some_and(|age| age < ttl)
}

/// Front-end build registration.
pub struct Build {
    root: PathBuf,
    dir: PathBuf,
    slots: usize,
    jobs: usize,
    owner: Option<Slot>,
    jobserver: bool,
    write_sweep_stamp: bool,
}

impl Build {
    pub fn start(root: &Path, slots: usize, jobs: usize) -> io::Result<Build> {
        Self::start_with_ttl(root, slots, jobs, SWEEP_INTERVAL)
    }

    fn create_build_dir(builds: &Path) -> io::Result<(PathBuf, Slot)> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let dir = builds.join(format!("{}-{nanos}", std::process::id()));
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut private = fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut private, 0o700);
        private.create(&dir)?;
        let owner = Handle::new(open(&dir.join("owner"))?).lock_shared()?;
        Ok((dir, owner))
    }

    fn start_with_ttl(root: &Path, slots: usize, jobs: usize, sweep_ttl: Duration) -> io::Result<Build> {
        let (builds, slots_dir) = (root.join("builds"), root.join("slots"));
        if sweep_is_fresh(root, SystemTime::now(), sweep_ttl) && slots_dir.is_dir() {
            let fast = (|| -> io::Result<Build> {
                let making = open(&root.join("builds.lock"))?;
                making.lock_shared()?;
                let (dir, owner) = Self::create_build_dir(&builds)?;
                Ok(Build { root: root.into(), dir, slots, jobs, owner: Some(owner), jobserver: false, write_sweep_stamp: false })
            })();
            match fast {
                Ok(build) => return Ok(build),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        create_root(root)?;
        crate::store::create_private_dir_all(&slots_dir)?;
        crate::store::create_private_dir_all(&builds)?;
        let making = open(&root.join("builds.lock"))?;
        making.lock()?;
        let mut other_live = false;
        for entry in fs::read_dir(&builds)?.flatten() {
            let owner = File::options().write(true).open(entry.path().join("owner"));
            let dead = match &owner {
                Ok(f) => try_lock(f).unwrap_or(false),
                Err(e) => e.kind() == io::ErrorKind::NotFound,
            };
            if dead {
                let _ = fs::remove_dir_all(entry.path());
            } else {
                other_live = true;
            }
        }
        let (dir, owner) = Self::create_build_dir(&builds)?;
        let mem_clean = !mem::memory_gating_enabled() || mem::sweep_stale_markers(root);
        Ok(Build { root: root.into(), dir, slots, jobs, owner: Some(owner), jobserver: false, write_sweep_stamp: !other_live && mem_clean })
    }

    pub fn with_jobserver(mut self, jobserver: bool) -> Build {
        self.jobserver = jobserver;
        self
    }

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

    pub fn spawn(build: Option<&Build>, cmd: &mut Command) -> io::Result<Cargo> {
        #[cfg(windows)]
        if build.is_some() {
            match crate::child_job::spawn(cmd) {
                Ok((child, job)) => return Ok(Cargo { child, _job: Some(job) }),
                Err(_) => disable(cmd),
            }
        }
        let _ = build;
        Ok(Cargo {
            child: crate::child::spawn(cmd)?,
            #[cfg(windows)]
            _job: None,
        })
    }
}

impl Drop for Build {
    fn drop(&mut self) {
        let Some(owner) = self.owner.take().map(|o| o.0.clone()) else { return };
        if let Ok(Some(_lock)) = owner.try_lock() {
            let _ = fs::remove_dir_all(&self.dir);
            if self.write_sweep_stamp {
                let _ = write_private(&self.root.join(SWEEP_STAMP), b"");
            }
        } else {
            let _ = fs::remove_file(self.root.join(SWEEP_STAMP));
        }
    }
}

/// Clears scheduler environment variables from `cmd`.
pub fn disable(cmd: &mut Command) {
    cmd.env_remove(DIR).env_remove(SLOTS).env_remove(BUILD).env_remove(JOBS).env_remove(JOBSERVER);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    const HOLDER: &str = "FORGE_TEST_SCHEDULER_HOLDER";
    const ORPHAN: &str = "FORGE_TEST_SCHEDULER_ORPHAN";
    const MEMWAIT: &str = "FORGE_TEST_SCHEDULER_MEMWAIT";

    struct TempDir(PathBuf);
    impl TempDir { fn new(name: &str) -> Self { Self(crate::store::test_dir(name)) } }
    impl std::ops::Deref for TempDir { type Target = Path; fn deref(&self) -> &Path { &self.0 } }
    impl Drop for TempDir { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); } }

    impl Scheduler { pub(super) fn acquire(&self) -> io::Result<Permit> { self.acquire_with_memory_policy(0, None).map(|(p, _, _)| p) } }
    impl Build { pub(super) fn scheduler(&self) -> Scheduler { Scheduler::new(&self.root, self.slots, Some((&self.dir, self.jobs))) } }

    fn fixed_policy(budget_bytes: u64, headroom_bytes: u64) -> mem::MemoryPolicy { mem::MemoryPolicy { budget_bytes, headroom_bytes, heavy_budget_bytes: budget_bytes } }
    fn fixed_src(b: u64, h: u64, av: u64) -> mem::PolicySource { mem::PolicySource::Fixed { policy: fixed_policy(b, h), live_available: av } }
    fn try_reserve_t(root: &Path, src: &mem::PolicySource, est: u64, claim: &mut Option<MemoryReservation>, look: mem::Look, t: Duration) -> mem::ReserveOutcome { mem::try_reserve_as(root, src, est, claim, look, t, t).unwrap() }
    fn unwrap_reserved(o: mem::ReserveOutcome) -> MemoryReservation { match o { mem::ReserveOutcome::Reserved(r) => r, other => panic!("expected Reserved, got {other:?}") } }
    fn claim_count(root: &Path) -> usize { fs::read_to_string(root.join("mem-state.tsv")).unwrap().lines().filter(|l| l.starts_with("claim-")).count() }
    fn this_test_binary(test: &str) -> Command { let mut c = Command::new(std::env::current_exe().unwrap()); c.args(["--exact", &format!("scheduler::tests::{test}")]).stdout(std::process::Stdio::null()); c }
    fn measure_peak<G>(n: usize, hold: Duration, acquire: impl Fn(usize) -> G + Sync) -> usize {
        let (active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|s| for i in 0..n {
            let (a, p, acq) = (&active, &peak, &acquire);
            s.spawn(move || { let _g = acq(i); p.fetch_max(a.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst); std::thread::sleep(hold); a.fetch_sub(1, Ordering::SeqCst); });
        });
        peak.into_inner()
    }

    #[test]
    fn concurrent_builds_share_slots_and_respect_per_build_jobs() {
        let dir = TempDir::new("scheduler-share");
        let builds: Vec<Build> = (0..4).map(|_| Build::start(&dir, 3, 8).unwrap()).collect();
        assert_eq!(measure_peak(12, Duration::from_millis(5), |i| builds[i % 4].scheduler().acquire().unwrap()), 3);
        drop(builds);
        let (one, two) = (Build::start(&dir, 4, 1).unwrap(), Build::start(&dir, 4, 8).unwrap());
        let first = one.scheduler().try_acquire().unwrap().unwrap();
        let rest: Vec<_> = (0..3).map(|_| two.scheduler().try_acquire().unwrap().unwrap()).collect();
        assert!(one.scheduler().try_acquire().unwrap().is_none() && two.scheduler().try_acquire().unwrap().is_none());
        drop(rest);
        assert!(one.scheduler().try_acquire().unwrap().is_none());
        drop(first);
        let eco = Scheduler::new(&dir, 2, None);
        let _held = [two.scheduler(), two.scheduler(), eco.clone(), eco.clone()].map(|s| s.try_acquire().unwrap().unwrap());
        assert!(eco.try_acquire().unwrap().is_none());
    }

    #[test]
    fn helper_compiles_until_told() {
        let Some(dir) = std::env::var_os(ORPHAN) else { return };
        #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
        { use std::io::Read; File::options().read(true).write(true).open(std::env::var("CARGO_MAKEFLAGS").unwrap().split("fifo:").nth(1).unwrap()).unwrap().read_exact(&mut [0]).unwrap(); fs::write(Path::new(&dir).join("token"), b"").unwrap(); }
        let t = Instant::now();
        while !Path::new(&dir).join("end").exists() && t.elapsed() < Duration::from_secs(60) { std::thread::sleep(Duration::from_millis(5)); }
    }

    #[test]
    fn helper_holds_a_slot_until_killed() {
        let Some(dir_os) = std::env::var_os(HOLDER) else { return };
        let dir = Path::new(&dir_os);
        let build = Build::start(dir, 2, 2).unwrap();
        let mut lease = Lease::of_with_memory(&build.scheduler(), keep(&build.dir), false, None, mem::DEFAULT_ESTIMATED_RSS, None, false, None);
        let mut compiler = lease.spawn(this_test_binary("helper_compiles_until_told").env(ORPHAN, dir)).unwrap();
        while cfg!(any(target_vendor = "apple", target_os = "linux", target_os = "android")) && !dir.join("token").exists() { std::thread::sleep(Duration::from_millis(5)); }
        fs::write(dir.join("held.tmp"), compiler.id().to_string()).unwrap();
        fs::rename(dir.join("held.tmp"), dir.join("held")).unwrap();
        compiler.wait().unwrap();
        std::thread::sleep(Duration::from_secs(60));
    }

    #[test]
    fn a_killed_wrapper_s_slots_and_directory_are_its_compiler_s_until_it_ends() {
        let dir = TempDir::new("scheduler-killed");
        let mut child = this_test_binary("helper_holds_a_slot_until_killed").env(HOLDER, dir.as_os_str()).spawn().unwrap();
        let t = Instant::now();
        while !dir.join("held").exists() { assert!(t.elapsed() < Duration::from_secs(20)); std::thread::sleep(Duration::from_millis(5)); }
        let sched = Scheduler::new(&dir, 2, None);
        let _other = (!cfg!(any(target_vendor = "apple", target_os = "linux", target_os = "android"))).then(|| sched.try_acquire().unwrap());
        assert!(sched.try_acquire().unwrap().is_none());
        #[cfg(unix)]
        {
            let compiler: u32 = fs::read_to_string(dir.join("held")).unwrap().parse().unwrap();
            let h = sched.machine.holders();
            assert!(h.contains(&child.id()) && h.contains(&compiler) && !stopped(&h), "{h:?}");
        }
        let builds = || fs::read_dir(dir.join("builds")).unwrap().count();
        drop(Build::start(&dir, 2, 2).unwrap());
        assert_eq!(builds(), 1);
        let got = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..3 { s.spawn(|| { let _p = sched.acquire().unwrap(); got.fetch_add(1, Ordering::SeqCst); }); }
            std::thread::sleep(Duration::from_millis(100));
            assert!(got.load(Ordering::SeqCst) == 0 && sched.contended());
            child.kill().unwrap();
            child.wait().unwrap();
            if cfg!(unix) {
                std::thread::sleep(Duration::from_millis(100));
                drop(Build::start(&dir, 2, 2).unwrap());
                assert!(got.load(Ordering::SeqCst) == 0 && builds() == 1);
                fs::write(dir.join("end"), b"").unwrap();
            }
        });
        let _permit = sched.try_acquire().unwrap().unwrap();
        #[cfg(unix)]
        assert_eq!(sched.machine.holders(), [std::process::id()]);
        let _build = Build::start(&dir, 2, 2).unwrap();
        assert!(got.into_inner() == 3 && !sched.contended() && builds() == 1);
    }

    #[test]
    fn wrapper_keeps_build_dir_and_kept_open_pool_uses_every_slot_once() {
        let dir = TempDir::new("scheduler-open");
        let build = Build::start(&dir, 3, 2).unwrap();
        let (path, wrapper, sched) = (build.dir.clone(), keep(&build.dir).unwrap(), build.scheduler().kept_open().unwrap());
        let held = [sched.try_acquire().unwrap().unwrap(), sched.try_acquire().unwrap().unwrap()];
        assert!(sched.try_acquire().unwrap().is_none());
        drop(held);
        sched.machine.try_acquire().unwrap().unwrap().note(1);
        let _slot = sched.machine.try_acquire().unwrap().unwrap();
        #[cfg(unix)]
        assert_eq!(sched.machine.holders(), [std::process::id()]);
        drop((_slot, sched, build));
        drop(Build::start(&dir, 2, 2).unwrap());
        assert!(path.join("owner").exists());
        drop(wrapper);
        drop(Build::start(&dir, 2, 2).unwrap());
        assert!(!path.exists() && keep(&path).is_none());

        let dir_all = TempDir::new("scheduler-open-all");
        fs::create_dir_all(dir_all.join("slots")).unwrap();
        let all_sched = Scheduler::new(&dir_all, 80, None).kept_open().unwrap();
        let open = all_sched.machine.open.as_ref().unwrap();
        let permits: Vec<_> = std::iter::from_fn(|| all_sched.try_acquire().unwrap()).collect();
        assert!(open.len() == 80 && permits.len() == 80 && permits.iter().all(|p| open.iter().any(|h| Arc::ptr_eq(h, &p.machine.0))));
    }

    #[test]
    fn proc_stat_and_stopped_process_detection() {
        for (l, ok) in [("1234 (sleep) T 1 1234", true), ("1234 (a) b) t 1 1234", true), ("1234 (rustc) S 1 1234", false), ("1234 (T) R 1", false), ("garbage", false)] { assert_eq!(proc_stat_stopped(l), ok, "{l}"); }
        #[cfg(unix)]
        {
            let mut child = Command::new("sleep").arg("60").spawn().unwrap();
            let sig = |s: &str| assert!(Command::new("sh").args(["-c", &format!("kill {s} {}", child.id())]).status().unwrap().success());
            assert!(!stopped(&[child.id()]) && !stopped(&[]));
            sig("-STOP");
            let t = Instant::now();
            while !stopped(&[std::process::id(), child.id()]) { assert!(t.elapsed() < Duration::from_secs(10)); }
            sig("-CONT");
            child.kill().unwrap();
            child.wait().unwrap();
        }
    }

    #[test]
    fn parse_memory_limit_platform_metrics_and_cgroup_bounds() {
        for (raw, exp) in [
            ("8G", Some(8 << 30)), ("8GiB", Some(8 << 30)), ("8gb", Some(8 << 30)), ("4096M", Some(4096 << 20)), ("4096MiB", Some(4096 << 20)), (" 512K ", Some(512 << 10)),
            ("1.5G", Some(1536 << 20)), ("1T", Some(1u64 << 40)), ("1048576", Some(1048576)), ("1048576B", Some(1048576)), ("", None), ("0", None), ("0G", None), ("-4G", None), ("NaN", None), ("abc", None),
        ] { assert_eq!(mem::parse_memory_limit(raw), exp, "{raw}"); }
        for (raw, bytes, exp) in [(1024, false, Some(1024 * 1024)), (1024 * 1024, true, Some(1024 * 1024)), (0, false, None), (-5, true, None)] { assert_eq!(mem::ru_maxrss_to_bytes_for(raw, bytes), exp); }
        let (page, pages) = (16u64 << 10, |m: u64| (m << 20) / (16u64 << 10));
        let headroom = mem::MemoryPolicy::from_snapshot(mem::MemorySnapshot { total_bytes: 48 << 30, available_bytes: 0 }, None).headroom_bytes;
        let (free, spec, inact, ext, purg) = (pages(1024), pages(16), pages(3072), pages(18 << 10), pages(64));
        let now = mem::xnu_available_pages(free, spec, inact, ext, purg);
        assert!((free + inact + purg) * page < headroom && now == free - spec + ext + purg && now * page > headroom);
        assert_eq!((mem::xnu_available_pages(free, 0, pages(10 << 10), pages(2048), 0), mem::xnu_available_pages(100, 100, 0, 100, 0), mem::xnu_available_pages(0, 0, 0, 0, 0)), (free + pages(10 << 10), 100, 0));
        let snap = mem::system_memory().expect("host memory snapshot");
        assert!(snap.total_bytes > 0 && snap.available_bytes <= snap.total_bytes);
        #[cfg(unix)]
        { let (st, rss) = mem::wait_with_rusage(Command::new("true").spawn().unwrap()).unwrap(); assert!(st.success() && rss.is_some_and(|b| b > 0)); }

        let host = mem::parse_proc_meminfo("MemTotal: 32768000 kB\nMemFree: 4000000 kB\nMemAvailable: 16384000 kB\nBuffers: 500000 kB\nCached: 8000000 kB\n").unwrap();
        let legacy = mem::parse_proc_meminfo("MemTotal: 8000000 kB\nMemFree: 1000000 kB\nBuffers: 200000 kB\nCached: 800000 kB\n").unwrap();
        let put = |base: &Path, files: &[(&str, String)]| { fs::create_dir_all(base).unwrap(); for (k, v) in files { fs::write(base.join(k), v).unwrap(); } };
        let (d2, d1) = (TempDir::new("scheduler-cgroup-v2"), TempDir::new("scheduler-cgroup-v1"));
        put(&d2.join("user.slice"), &[("memory.max", format!("{}\n", 4u64 << 30)), ("memory.current", format!("{}\n", 3u64 << 30)), ("memory.stat", format!("anon {}\ninactive_file {}\n", 1u64 << 30, 1u64 << 30))]);
        put(&d2.join("user.slice/app.scope"), &[("memory.max", "max\n".into()), ("memory.current", format!("{}\n", 512u64 << 20))]);
        put(&d1.join("memory/docker/abc"), &[("memory.limit_in_bytes", format!("{}\n", 6u64 << 30)), ("memory.usage_in_bytes", format!("{}\n", 5u64 << 30)), ("memory.stat", format!("total_inactive_file {}\n", 2u64 << 30))]);
        let cg2 = mem::cgroup_memory_in_root(&d2, "0::/user.slice/app.scope\n", host.total_bytes).unwrap();
        let (comb, cg1) = (mem::combine_host_and_cgroup(host, Some(cg2)), mem::cgroup_memory_in_root(&d1, "4:memory:/docker/abc\n", host.total_bytes).unwrap());
        assert_eq!((host.total_bytes, host.available_bytes, legacy.available_bytes), (32_768_000 * 1024, 16_384_000 * 1024, 2_000_000 * 1024));
        assert_eq!((cg2.total_bytes, cg2.available_bytes, comb.total_bytes, comb.available_bytes), (4 << 30, 2 << 30, 4 << 30, 2 << 30));
        assert_eq!((cg1.total_bytes, cg1.available_bytes, mem::parse_cgroup_limit("9223372036854771712\n")), (6 << 30, 3 << 30, None));
    }

    #[test]
    fn memory_policy_refusal_heavy_scaling_and_gradual_degradation() {
        use mem::Refusal::{Budget, Heavy, Low};
        let host = |g: u64, cap| mem::MemoryPolicy::from_snapshot(mem::MemorySnapshot { total_bytes: g << 30, available_bytes: g << 30 }, cap);
        let policy = mem::MemoryPolicy::from_snapshot(mem::MemorySnapshot { total_bytes: 16 << 30, available_bytes: 12 << 30 }, Some(4 << 30));
        let (floor, small, heavy, free, full) = (policy.critical_bytes(), 256 << 20, 1536 << 20, 12 << 30, 4 << 30);
        let tight = floor + 2 * small - 1;
        for (running, est, avail, exp) in [
            (&[][..], 10 << 30, 0, None), (&[small], small, policy.headroom_bytes, None), (&[small], small, floor + 2 * small, None),
            (&[small], small, tight, Some(Low(tight))), (&[16 << 20], 16 << 20, floor, Some(Low(floor))), (&[heavy], heavy, free, Some(Heavy(1))), (&[heavy], small, free, None),
            (&[1500 << 20, 1500 << 20], 700 << 20, free, None), (&[1750 << 20, 1750 << 20], 700 << 20, free, Some(Budget(full))), (&[full], heavy, floor, Some(Low(floor))), (&[full], heavy, free, Some(Budget(full))),
        ] { assert_eq!(policy.refusal(running.iter().map(|&r| (r, policy.is_heavy(r))), est, avail), exp); }
        let est = 2560 << 20;
        let check = |p: mem::MemoryPolicy, lim: usize| { let r = |n| p.refusal(std::iter::repeat_n((est, true), n), est, u64::MAX); assert_eq!((r(lim - 1), r(lim)), (None, Some(Heavy(lim as u64))), "{p:?}"); };
        for (g, cap, lim) in [(8, None, 1), (16, None, 2), (48, None, 3), (64, None, 4), (94, None, 6), (128, None, 9), (94, Some(63 << 30), 5), (16, Some(256 << 30), 2), (48, Some(256 << 30), 3)] { check(host(g, cap), lim); }
        check(mem::MemoryPolicy::without_snapshot(256 << 30), 2);
        let (p60, s2, l10, b21) = (fixed_policy(60 << 30, 0), 2 << 30, 10 << 30, 21 << 30);
        for (running, inc, exp) in [(&[s2; 4][..], s2, None), (&[s2; 3], l10, Some(Heavy(3))), (&[s2, l10, s2], s2, Some(Heavy(3))), (&[l10; 3], s2 - 1, None), (&[s2], b21 - 1, None), (&[s2], b21, Some(Heavy(1))), (&[b21, s2], s2, Some(Heavy(2)))] {
            assert_eq!(p60.refusal(running.iter().map(|&r| (r, true)), inc, u64::MAX), exp);
        }
        let (p48, slots, unit) = (host(48, None), 14, 512u64 << 20);
        let fits = |k, av| p48.refusal(std::iter::repeat_n((unit, false), k), unit, av).is_none();
        let (steady, burst) = (|av: u64| (0..slots).take_while(|&k| fits(k, av.saturating_sub(k as u64 * unit))).count(), |av: u64| (0..slots).take_while(|&k| fits(k, av)).count());
        assert_eq!([24, 9, 6, 4, 2].map(|g| steady(g << 30)), [14, 7, 4, 2, 1]);
        for g in 0..=24u64 { let (av, k) = (g << 30, burst(g << 30)); assert!(steady(av) >= 1 && k >= 1 && steady((g + 1) << 30) >= steady(av) && (k == 1 || av >= p48.headroom_bytes || av - k as u64 * unit >= p48.critical_bytes())); }
    }

    #[test]
    fn crate_rss_weights_persist_and_smooth() {
        let (dir, job) = (TempDir::new("scheduler-rss-weights"), JobProfile::new("my_crate", "opt3-link"));
        assert_eq!(mem::lookup_crate_rss(&dir, &job), mem::DEFAULT_ESTIMATED_RSS);
        for (m, exp) in [(800 << 20, 800 << 20), (1200 << 20, 1200 << 20), (400 << 20, 1000 << 20)] { mem::record_crate_rss(&dir, &job, m); assert_eq!(mem::lookup_crate_rss(&dir, &job), exp); }
        assert_eq!(mem::lookup_crate_rss(&dir, &JobProfile::new("my_crate", "check")), mem::DEFAULT_ESTIMATED_RSS);
    }

    #[cfg(unix)]
    #[test]
    fn scheduler_and_created_forge_home_are_private() {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &Path| fs::symlink_metadata(p).unwrap().permissions().mode() & 0o777;
        let dir = TempDir::new("scheduler-private");
        let (home, root) = (dir.join("forge-home"), dir.join("forge-home/scheduler"));
        let build = Build::start(&root, 2, 2).unwrap();
        let sched = build.scheduler().kept_open().unwrap();
        let _held = (sched.acquire().unwrap(), unwrap_reserved(try_reserve_t(&root, &fixed_src(2048 << 20, 256 << 20, 4096 << 20), 256 << 20, &mut None, mem::Look::Full, mem::MEM_LOCK_ACQUIRE_TIMEOUT)));
        mem::record_crate_rss(&root, &JobProfile::new("foo", "dev"), 512 << 20);
        let (mut seen, mut todo) = (Vec::new(), vec![root.clone()]);
        while let Some(d) = todo.pop() {
            for e in fs::read_dir(&d).unwrap().flatten() {
                let (p, is_dir) = (e.path(), e.file_type().unwrap().is_dir());
                assert_eq!(mode(&p), if is_dir { 0o700 } else { 0o600 }, "{}", p.display());
                if is_dir { todo.push(p.clone()); }
                seen.push(p.strip_prefix(&root).unwrap().to_path_buf());
            }
        }
        assert_eq!((mode(&home), mode(&root)), (0o700, 0o700));
        for n in ["slots/0", "slots/1", "waiting", "builds.lock", "mem.lock", "mem.mark", "mem-state.tsv", "rss-weights.lock", "rss-weights.tsv"] { assert!(seen.contains(&PathBuf::from(n)), "{n}"); }
        assert!(seen.iter().any(|p| p.starts_with("mem-active") && p != Path::new("mem-active")) && seen.iter().any(|p| p.starts_with("builds") && p.ends_with("owner")));
        let (home2, root2) = (dir.join("existing-home"), dir.join("existing-home/scheduler"));
        fs::create_dir_all(&root2).unwrap();
        for p in [&home2, &root2] { fs::set_permissions(p, fs::Permissions::from_mode(0o755)).unwrap(); }
        drop(Build::start(&root2, 2, 2).unwrap());
        assert_eq!((mode(&home2), mode(&root2)), (0o755, 0o700));
    }

    #[test]
    fn memory_gating_concurrency_dead_pruning_and_fail_open() {
        let dir = TempDir::new("scheduler-mem-gate");
        let build = Build::start(&dir, 4, 4).unwrap();
        let (src, t) = (fixed_src(1024 << 20, 256 << 20, 4096 << 20), mem::MEM_LOCK_ACQUIRE_TIMEOUT);
        assert_eq!(measure_peak(4, Duration::from_millis(25), |_| build.scheduler().acquire_with_memory_policy(600 << 20, Some(src)).unwrap()), 1);
        drop(build.scheduler().acquire_with_memory_policy(2048 << 20, Some(src)).unwrap());
        let active_dir = dir.join("mem-active");
        fs::create_dir_all(&active_dir).unwrap();
        fs::write(active_dir.join("999999-0"), b"").unwrap();
        fs::write(dir.join("mem-state.tsv"), format!("999999-0\t999999\t{}\t1\n", 1024u64 << 20)).unwrap();
        drop(unwrap_reserved(try_reserve_t(&dir, &src, 600 << 20, &mut None, mem::Look::Full, t)));
        assert!(!active_dir.join("999999-0").exists() && matches!(try_reserve_t(&dir, &mem::PolicySource::Unavailable, 600 << 20, &mut None, mem::Look::Full, t), mem::ReserveOutcome::AdmitBypass));
        assert!(build.scheduler().acquire_with_memory_policy(600 << 20, Some(mem::PolicySource::Unavailable)).unwrap().1.is_none());

        let io_dir = TempDir::new("scheduler-mem-io-err");
        let b2 = Build::start(&io_dir, 2, 2).unwrap();
        fs::write(io_dir.join("mem-active"), b"not a dir").unwrap();
        let demo = || Some(JobProfile::new("demo", "dev"));
        let lease = Lease::of_with_memory(&b2.scheduler(), keep(&b2.dir), true, demo(), 256 << 20, Some(mem::PolicySource::Live { explicit_cap: Some(4 << 30) }), true, None);
        assert!(lease.permit.is_some() && lease.mem.is_none());
        drop(lease);
        #[cfg(unix)]
        {
            let mut off = Lease::of_with_memory(&b2.scheduler(), keep(&b2.dir), true, demo(), 256 << 20, None, false, None);
            let child = off.spawn(&mut Command::new("true")).unwrap();
            assert!(off.wait_and_record(child).unwrap().success() && !io_dir.join("rss-weights.tsv").exists() && !io_dir.join("rss-weights.lock").exists());
        }
    }

    #[test]
    fn memory_wait_leaves_cpu_slots_uncontended_and_reports_held() {
        let dir = TempDir::new("scheduler-memory-first");
        let build = Build::start(&dir, 2, 2).unwrap();
        let (sched, src) = (build.scheduler(), fixed_src(1024 << 20, 256 << 20, 4096 << 20));
        let (p1, m1, held) = sched.acquire_with_memory_policy(800 << 20, Some(src)).unwrap();
        assert!(held.is_none());
        std::thread::scope(|s| {
            let waiter = s.spawn(|| sched.acquire_with_memory_policy(800 << 20, Some(src)).unwrap());
            for _ in 0..3 {
                let other = sched.try_acquire().unwrap().expect("memory-blocked job took a CPU slot");
                std::thread::sleep(Duration::from_millis(40));
                assert!(!sched.contended());
                drop(other);
            }
            assert!(!waiter.is_finished());
            drop((p1, m1));
            let held = waiter.join().unwrap().2.expect("memory held the job back");
            assert!(held.waited >= WAIT.0 && held.why == mem::Refusal::Budget(1024 << 20));
        });
        let _both = [sched.try_acquire().unwrap().unwrap(), sched.try_acquire().unwrap().unwrap()];
        assert!(!sched.contended() && sched.try_acquire().unwrap().is_none());
    }

    #[test]
    fn mem_lock_timeout_stuck_vs_busy_and_quick_look() {
        use mem::Look::{Claim, Full, Quick};
        use mem::ReserveOutcome::{Busy, Denied};
        let (dir, src, t) = (TempDir::new("scheduler-mem-lock"), fixed_src(1000 << 20, 0, u64::MAX), Duration::from_millis(50));
        let res = |mib: u64, c: &mut Option<MemoryReservation>, l| try_reserve_t(&dir, &src, mib << 20, c, l, t);
        let running = unwrap_reserved(res(600, &mut None, Full));
        let markers: Vec<_> = fs::read_dir(dir.join("mem-active")).unwrap().map(|e| e.unwrap().path()).collect();
        assert_eq!((markers.len(), markers[0].file_name().unwrap().to_string_lossy().split('-').count()), (1, 4));
        let ext = open(&dir.join("mem.lock")).unwrap();
        ext.lock().unwrap();
        let Busy(mark) = res(600, &mut None, Full) else { panic!("expected Busy") };
        let mut claim = None;
        assert!(matches!(res(600, &mut None, Quick), Denied(_)) && !mark.is_empty() && mark == fs::read(dir.join("mem.mark")).unwrap());
        assert!(matches!(res(600, &mut claim, Claim), Busy(_)) && claim.is_none() && matches!(res(300, &mut None, Quick), Busy(_)));
        let started = Instant::now();
        drop(running);
        assert!(started.elapsed() < Duration::from_secs(2) && !markers[0].exists());

        let (acq, stuck) = (Duration::from_millis(20), Duration::from_millis(250));
        let new_gate = || { let mut g = mem::Gate::new(&dir, src, 100 << 20); (g.acquire_timeout, g.stuck) = (acq, stuck); g };
        let (mut gate, started) = (new_gate(), Instant::now());
        for i in 0.. { fs::write(dir.join("mem.mark"), format!("{i}")).unwrap(); assert!(matches!(gate.poll(), mem::Admit::Wait)); if started.elapsed() >= stuck * 2 { break; } }
        let started = Instant::now();
        fs::write(dir.join("mem.mark"), "kept").unwrap();
        let admit = loop { match gate.poll() { mem::Admit::Wait => continue, other => break other } };
        ext.unlock().unwrap();
        assert!(matches!(admit, mem::Admit::Bypass) && started.elapsed() >= stuck);
        assert!(matches!(new_gate().poll(), mem::Admit::Reserved(_)));
        assert_eq!(fs::read_to_string(dir.join("mem-state.tsv")).unwrap(), "");
    }

    fn look_as_an_older_forge(dir: &Path) {
        let lock = open(&dir.join("mem.lock")).unwrap();
        assert!(try_lock(&lock).unwrap());
        let kept: String = fs::read_to_string(dir.join("mem-state.tsv")).unwrap_or_default().lines().filter_map(|line| {
            let f: Vec<&str> = line.split('\t').take(4).collect();
            let m = dir.join("mem-active").join(*f.first().filter(|_| f.len() == 4)?);
            let file = File::options().read(true).write(true).open(&m).ok()?;
            if try_lock(&file).unwrap() { drop(file); let _ = fs::remove_file(&m); return None; }
            Some(f.join("\t") + "\n")
        }).collect();
        fs::write(dir.join("mem-state.tsv"), kept).unwrap();
        lock.unlock().unwrap();
    }

    #[test]
    fn starving_claims_fifo_heavy_peak_older_forge_and_quiet_wait() {
        use mem::Look::{Claim, Full, Quick};
        use mem::ReserveOutcome::Denied;
        let (dir, src, t) = (TempDir::new("scheduler-mem-starving"), fixed_src(1000 << 20, 0, u64::MAX), Duration::from_millis(500));
        let res = |mib: u64, c: &mut Option<MemoryReservation>, l| try_reserve_t(&dir, &src, mib << 20, c, l, t);
        let mut running = (0..3).map(|_| unwrap_reserved(res(300, &mut None, Full))).collect::<Vec<_>>().into_iter();
        let (mut large, mut second, mut quitter) = (None, None, None);
        assert!(matches!(res(340, &mut large, Full), Denied(mem::Refusal::Budget(_))) && large.is_none());
        assert!(matches!(res(340, &mut large, Claim), Denied(_)) && large.is_some() && claim_count(&dir) == 1);
        drop(running.next());
        assert!(matches!(res(100, &mut None, Full), Denied(_)));
        let small = unwrap_reserved(res(60, &mut None, Full));
        assert!(matches!(res(300, &mut second, Claim), Denied(_)) && claim_count(&dir) == 2);
        let large_res = unwrap_reserved(res(340, &mut large, Claim));
        assert!(large.is_none() && claim_count(&dir) == 1);
        drop((running, small, large_res));
        assert!(matches!(res(750, &mut None, Full), Denied(_)));
        let (tiny, second_res) = (unwrap_reserved(res(340, &mut None, Full)), unwrap_reserved(res(300, &mut second, Claim)));
        assert!(matches!(res(900, &mut quitter, Claim), Denied(_)) && claim_count(&dir) == 1);
        drop((quitter, tiny, second_res));
        assert_eq!(fs::read_to_string(dir.join("mem-state.tsv")).unwrap(), "");

        // Heavy claimant lowers heavy limit on both Quick and Full looks.
        let hsrc = fixed_src(60 << 30, 0, u64::MAX);
        let hres = |gib: u64, c: &mut Option<MemoryReservation>, l| try_reserve_t(&dir, &hsrc, gib << 30, c, l, t);
        let mut hrun: Vec<_> = (0..3).map(|_| unwrap_reserved(hres(2, &mut None, Full))).collect();
        let mut hclaim = None;
        assert!(matches!(hres(10, &mut hclaim, Claim), Denied(mem::Refusal::Heavy(3))) && hclaim.is_some());
        drop(hrun.pop());
        for look in [Quick, Full] { assert!(matches!(hres(2, &mut None, look), Denied(mem::Refusal::Heavy(3)))); }
        drop((unwrap_reserved(hres(10, &mut hclaim, Full)), hrun));
        assert!(hclaim.is_none());

        // Older forge 4-field rewrites + quiet wait (preserves mtime & ignores dead trailing claim until first) + holders().
        let (state, active_dir) = (dir.join("mem-state.tsv"), dir.join("mem-active"));
        let old = |c: &mut Option<MemoryReservation>| { look_as_an_older_forge(&dir); res(600, c, Claim) };
        let (run, mut a, mut b) = (unwrap_reserved(old(&mut None)), None, None);
        assert!(matches!(old(&mut a), Denied(_)) && matches!(old(&mut b), Denied(_)));
        look_as_an_older_forge(&dir);
        let text = fs::read_to_string(&state).unwrap();
        assert!(text.lines().all(|l| l.split('\t').count() == 4) && text.lines().count() == 3 && claim_count(&dir) == 2);
        drop(run);
        assert!(matches!(old(&mut b), Denied(_)));
        let a_res = unwrap_reserved(old(&mut a));
        let (cm, rm): (Vec<_>, Vec<_>) = fs::read_dir(&active_dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).partition(|m| m.starts_with("claim-"));
        assert!(a.is_none() && cm.len() == 1 && rm.len() == 1 && rm[0].starts_with(|c: char| c.is_ascii_digit()));
        let dead = "claim-999999-0";
        fs::write(active_dir.join(dead), b"").unwrap();
        let (mut f, long_ago) = (File::options().append(true).open(&state).unwrap(), UNIX_EPOCH + Duration::from_secs(1 << 30));
        writeln!(f, "{dead}\t999999\t{}\t0", 600u64 << 20).unwrap();
        f.set_modified(long_ago).unwrap();
        drop(f);
        assert!(matches!(res(600, &mut None, Full), Denied(_)) && matches!(res(600, &mut b, Claim), Denied(_)));
        assert!(fs::metadata(&state).unwrap().modified().unwrap() == long_ago && active_dir.join(dead).exists());
        drop(a_res);
        let b_res = unwrap_reserved(res(600, &mut b, Claim));
        assert!(b.is_none() && fs::read_to_string(&state).unwrap().contains(dead) && matches!(res(600, &mut None, Full), Denied(_)));
        assert!(!fs::read_to_string(&state).unwrap().contains(dead) && !active_dir.join(dead).exists());
        drop(b_res);
        look_as_an_older_forge(&dir);
        assert!(fs::read_to_string(&state).unwrap().is_empty() && fs::read_dir(&active_dir).unwrap().next().is_none());
        fs::write(&state, "1-0-0-0\t11\t1\t0\nclaim-2-0-0-0\t22\t1\t0\n3-0-0-0\t33\t1\t1\nclaim-4-0-0-0\t44\t1\t0\n5-0\n").unwrap();
        assert_eq!(mem::holders(&dir), [11, 22, 33]);
    }

    #[test]
    fn many_memory_waiters_neither_bypass_nor_stall() {
        let dir = TempDir::new("scheduler-mem-many-waiters");
        let build = Build::start(&dir, 8, 8).unwrap();
        let (src, bypassed, started) = (fixed_src(1000 << 20, 0, u64::MAX), AtomicUsize::new(0), Instant::now());
        let peak = measure_peak(48, Duration::from_millis(400), |_| {
            let r = build.scheduler().acquire_with_memory_policy(250 << 20, Some(src)).unwrap();
            if r.1.is_none() { bypassed.fetch_add(1, Ordering::SeqCst); }
            r
        });
        assert!(bypassed.into_inner() == 0 && peak <= 4 && started.elapsed() < Duration::from_secs(20) && fs::read_to_string(dir.join("mem-state.tsv")).unwrap().is_empty());
    }

    #[test]
    fn helper_waits_for_memory() {
        let Ok(mode) = std::env::var(MEMWAIT) else { return };
        let job = || Some(JobProfile::new("demo", "dev"));
        let (first, t) = (Lease::acquire_for(job()), Instant::now());
        assert!(first.permit.is_some());
        std::thread::scope(|s| {
            s.spawn(move || { std::thread::sleep(Duration::from_millis(1500)); drop(first); });
            let second = Lease::acquire_for(job());
            assert!(second.permit.is_some() && if mode == "gated" { t.elapsed() >= mem::NOTICE } else { t.elapsed() < Duration::from_secs(1) });
        });
    }

    #[test]
    fn memory_wait_logging_reaches_session_and_never_stderr() {
        let dir = TempDir::new("scheduler-mem-log");
        let (build, session) = (Build::start(&dir, 4, 4).unwrap(), dir.join("session"));
        fs::write(&session, "").unwrap();
        for (p, gated) in [(Some(fixed_src(8 << 30, 1 << 30, 16 << 30)), true), (None, false)] {
            let l = Lease::of_with_memory(&build.scheduler(), keep(&build.dir), true, Some(JobProfile::new("demo", "dev")), 512 << 20, p, gated, Some(&session));
            assert!(l.permit.is_some() && l.mem.is_some() == gated);
        }
        assert_eq!(fs::read_to_string(&session).unwrap(), "");
        for ms in [999, 1000] { mem::log_wait(&session, "demo", mem::Held { waited: Duration::from_millis(ms), why: mem::Refusal::Heavy(5) }); }
        assert_eq!(fs::read_to_string(&session).unwrap(), "memwait\tdemo\t5\t1000\theavy\n");
        for (mode, switch) in [("gated", None), ("off", Some("0"))] {
            let sub = TempDir::new(&format!("scheduler-memwait-{mode}"));
            let (b, sess, mut cmd) = (Build::start(&sub, 2, 2).unwrap(), sub.join("session"), this_test_binary("helper_waits_for_memory"));
            fs::write(&sess, "").unwrap();
            b.configure(&mut cmd);
            cmd.env(MEMWAIT, mode).env("__FORGE_SESSION", &sess).env("FORGE_MAX_MEMORY", "1").env_remove(HELD).env_remove(JOBSERVER);
            match switch { Some(v) => cmd.env("FORGE_SCHEDULER_MEM", v), None => cmd.env_remove("FORGE_SCHEDULER_MEM") };
            let out = cmd.stderr(std::process::Stdio::piped()).spawn().unwrap().wait_with_output().unwrap();
            assert!(out.status.success() && out.stderr.is_empty(), "{mode}: {}", String::from_utf8_lossy(&out.stderr));
            let log = fs::read_to_string(&sess).unwrap();
            let waits: Vec<Vec<&str>> = log.lines().map(|l| l.split('\t').collect()).filter(|f: &Vec<&str>| f[0] == MEMORY_WAIT).collect();
            if mode == "gated" { assert!(waits.len() == 1 && waits[0].len() == 5 && waits[0][1] == "demo" && waits[0][3].parse::<u64>().unwrap() >= 1000 && ["low", "budget"].contains(&waits[0][4])); }
            else { assert!(waits.is_empty() && !sub.join("mem-state.tsv").exists()); }
        }
    }

    #[test]
    fn lazy_sweep_amortization_recovery_and_empty_mem_skip() {
        let dir = TempDir::new("scheduler-lazy-sweep");
        drop(Build::start(&dir, 2, 2).unwrap());
        let (stamp, stale) = (dir.join(SWEEP_STAMP), dir.join("builds/stale-dead"));
        assert!(stamp.is_file());
        #[cfg(unix)]
        { use std::os::unix::fs::PermissionsExt; assert_eq!(fs::symlink_metadata(&stamp).unwrap().permissions().mode() & 0o777, 0o600); }
        fs::create_dir(&stale).unwrap();
        let fast = Build::start_with_ttl(&dir, 2, 2, SWEEP_INTERVAL).unwrap();
        let fast_dir = fast.dir.clone();
        assert!(fast_dir.join("owner").is_file() && stale.exists());
        drop(fast);
        assert!(!fast_dir.exists() && stale.exists());
        drop(Build::start_with_ttl(&dir, 2, 2, Duration::ZERO).unwrap());
        assert!(!stale.exists() && fs::read_dir(dir.join("builds")).unwrap().count() == 0);
        fs::remove_dir_all(dir.join("builds")).unwrap();
        assert!(Build::start(&dir, 2, 2).unwrap().dir.join("owner").is_file());
        let empty = TempDir::new("scheduler-mem-sweep-empty");
        fs::create_dir_all(empty.join("mem-active")).unwrap();
        assert!(fs::read_dir(dir.join("builds")).unwrap().count() == 0 && mem::sweep_stale_markers(&empty) && !empty.join("mem.lock").exists() && !empty.join("mem-state.tsv").exists());
    }
}
