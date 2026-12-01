//! One CPU budget for every `forge` build of the machine.
//!
//! Cargo's jobserver bounds one build. Several builds at once (worktrees,
//! agents) would each use every core, so each rustc the wrapper starts also
//! holds one of the machine's slots: the files
//! `$FORGE_HOME/scheduler/slots/<n>`, locked while the slot is held. The
//! kernel drops the lock of a process that dies, however it dies: a slot
//! cannot leak, and needs no cleanup. (The process id in the file is only
//! meaningful while the file is locked.)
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
//! the front-end removes (or the next one, if it could not).
//!
//! Anything that fails here costs the scheduling, not the build.

use std::fs::{self, File, TryLockError};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DIR: &str = "__FORGE_SCHEDULER";
const SLOTS: &str = "__FORGE_SCHEDULER_SLOTS";
const BUILD: &str = "__FORGE_SCHEDULER_BUILD";
const JOBS: &str = "__FORGE_SCHEDULER_JOBS";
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

/// A set of `n` locks: the files `0..n` of a directory.
#[derive(Clone, Debug)]
struct Pool {
    dir: PathBuf,
    n: usize,
}

/// Held until dropped, or until the process ends.
#[derive(Debug)]
struct Slot(File);

impl Drop for Slot {
    fn drop(&mut self) {
        // Closing the file is not enough while a process that is being
        // started has a copy of the descriptor (until it runs its program).
        let _ = self.0.unlock();
    }
}

impl Pool {
    /// Does not wait.
    fn try_acquire(&self) -> io::Result<Option<Slot>> {
        for k in (0..self.n).rev() {
            let mut file = open(&self.dir.join(k.to_string()))?;
            if try_lock(&file)? {
                // Whatever a dead holder left is overwritten.
                let _ = file.set_len(0).and_then(|()| writeln!(file, "{}", std::process::id()));
                return Ok(Some(Slot(file)));
            }
        }
        Ok(None)
    }

    /// The processes that hold slots.
    fn holders(&self) -> Vec<u32> {
        (0..self.n)
            .map(|k| self.dir.join(k.to_string()))
            .filter(|path| is_locked(path))
            .filter_map(|path| fs::read_to_string(path).ok()?.trim().parse().ok())
            .collect()
    }
}

/// The right to run one thread.
#[derive(Debug)]
pub struct Permit {
    _build: Option<Slot>,
    _machine: Slot,
}

#[derive(Clone, Debug)]
pub struct Scheduler {
    root: PathBuf,
    machine: Pool,
    build: Option<Pool>,
}

impl Scheduler {
    fn new(root: &Path, slots: usize, build: Option<(&Path, usize)>) -> Scheduler {
        Scheduler {
            root: root.into(),
            machine: Pool { dir: root.join("slots"), n: slots.max(1) },
            build: build.filter(|(dir, _)| dir.is_dir()).map(|(dir, n)| Pool { dir: dir.into(), n: n.max(1) }),
        }
    }

    /// The scheduler the front-end set up for this build.
    fn from_env() -> Option<Scheduler> {
        if std::env::var_os(HELD).is_some() {
            return None;
        }
        let number = |name: &str| std::env::var(name).ok()?.parse().ok();
        let build = std::env::var_os(BUILD).map(PathBuf::from).zip(number(JOBS));
        Some(Scheduler::new(Path::new(&std::env::var_os(DIR)?), number(SLOTS)?, build.as_ref().map(|(dir, n)| (dir.as_path(), *n))))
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
        Ok(self.machine.try_acquire()?.map(|slot| Permit { _build: build, _machine: slot }))
    }

    fn acquire(&self) -> io::Result<Permit> {
        let started = Instant::now();
        let mut checked = started;
        let mut waiting = None;
        let mut pause = WAIT.0;
        loop {
            if let Some(permit) = self.try_acquire()? {
                return Ok(permit);
            }
            if waiting.is_none() {
                // Seen by the brokers ([`Scheduler::contended`]).
                let file = open(&self.root.join("waiting"))?;
                file.lock_shared()?;
                waiting = Some(Slot(file));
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
        is_locked(&self.root.join("waiting"))
    }
}

/// Is one of these processes stopped (`^Z`, SIGSTOP)?
#[cfg(unix)]
fn stopped(pids: &[u32]) -> bool {
    let list: Vec<String> = pids.iter().map(u32::to_string).collect();
    !list.is_empty()
        && Command::new("ps")
            .args(["-o", "stat=", "-p", &list.join(",")])
            .output()
            .is_ok_and(|out| String::from_utf8_lossy(&out.stdout).lines().any(|l| l.trim_start().starts_with(['T', 't'])))
}

#[cfg(not(unix))]
fn stopped(_: &[u32]) -> bool {
    false
}

/// The slot and the extra threads of one rustc. Dropped once it ended.
#[derive(Debug, Default)]
pub struct Lease {
    #[cfg(unix)]
    broker: Option<Broker>,
    permit: Option<Permit>,
}

impl Lease {
    /// Waits for a slot, for a rustc this wrapper is about to start.
    pub fn acquire() -> Lease {
        let Some(scheduler) = Scheduler::from_env() else { return Lease::default() };
        let Ok(permit) = scheduler.acquire() else { return Lease::default() };
        Lease {
            #[cfg(unix)]
            broker: Broker::start(scheduler),
            permit: Some(permit),
        }
    }

    pub fn configure(&self, cmd: &mut Command) {
        if self.permit.is_some() {
            cmd.env(HELD, "1");
        }
        #[cfg(unix)]
        if let Some(broker) = &self.broker {
            cmd.env("CARGO_MAKEFLAGS", format!("-j --jobserver-auth=fifo:{}", broker.fifo.display()));
        }
    }
}

#[cfg(unix)]
use broker::Broker;

#[cfg(unix)]
mod broker {
    use super::*;
    use std::io::Read;
    use std::os::unix::fs::OpenOptionsExt;
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread::JoinHandle;

    /// How often a broker looks at what its rustc does with its tokens.
    const TICK: Duration = Duration::from_millis(20);

    /// Serves the jobserver of one rustc.
    #[derive(Debug)]
    pub struct Broker {
        pub fifo: PathBuf,
        over: Arc<(Mutex<bool>, Condvar)>,
        thread: Option<JoinHandle<()>>,
    }

    fn make_fifo(path: &Path) -> io::Result<File> {
        use std::ffi::{CString, c_char, c_int};
        #[cfg(target_vendor = "apple")]
        type Mode = u16;
        #[cfg(not(target_vendor = "apple"))]
        type Mode = u32;
        unsafe extern "C" {
            fn mkfifo(path: *const c_char, mode: Mode) -> c_int;
        }
        const O_NONBLOCK: i32 = if cfg!(target_vendor = "apple") { 0x4 } else { 0o4000 };
        let name = CString::new(path.as_os_str().as_encoded_bytes()).map_err(io::Error::other)?;
        // SAFETY: a C string.
        if unsafe { mkfifo(name.as_ptr(), 0o600) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // Not blocking: this open file description is not rustc's.
        File::options().read(true).write(true).custom_flags(O_NONBLOCK).open(path)
    }

    impl Broker {
        /// `None`: rustc keeps the jobserver of cargo.
        pub fn start(scheduler: Scheduler) -> Option<Broker> {
            let name = format!("jobserver-{}", std::process::id());
            // The path is a word of `CARGO_MAKEFLAGS`.
            let usable = |dir: &Path| dir.to_str().is_some_and(|d| !d.contains(char::is_whitespace));
            let home = scheduler.build.as_ref().map(|b| b.dir.clone()).filter(|dir| usable(dir));
            let dir = home.or_else(|| Some(std::env::temp_dir()).filter(|dir| usable(dir)))?;
            let fifo = dir.join(if dir == std::env::temp_dir() { format!("forge-{name}") } else { name });
            let _ = fs::remove_file(&fifo);
            let file = make_fifo(&fifo).ok()?;
            let over = Arc::new((Mutex::new(false), Condvar::new()));
            let mut broker = Broker { fifo, over: over.clone(), thread: None };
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
        loop {
            let mut tokens = [b'+'; 256];
            let idle = fifo.read(&mut tokens).unwrap_or(0);
            let contended = scheduler.contended();
            // One spare token: rustc's next thread does not wait for a tick.
            let mut give = if contended { 0 } else { idle.min(1) };
            granted.truncate(granted.len() - (idle - give).min(granted.len()));
            if idle == 0 && !contended {
                // rustc has a use for all of them: twice as many.
                for _ in 0..granted.len().max(1) {
                    if granted.len() == max {
                        break;
                    }
                    let Ok(Some(permit)) = scheduler.try_acquire() else { break };
                    granted.push(permit);
                    give += 1;
                }
            }
            if give > 0 {
                let _ = fifo.write_all(&vec![b'+'; give]);
            }
            let guard = over.0.lock().unwrap();
            if *guard || *over.1.wait_timeout(guard, TICK).unwrap().0 {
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
            let broker = Broker::start(scheduler.clone()).unwrap();
            let mut client = File::options().read(true).write(true).custom_flags(if cfg!(target_vendor = "apple") { 4 } else { 0o4000 }).open(&broker.fifo).unwrap();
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
}

impl Build {
    /// `root`: the scheduler's directory.
    pub fn start(root: &Path, slots: usize, jobs: usize) -> io::Result<Build> {
        let builds = root.join("builds");
        fs::create_dir_all(root.join("slots"))?;
        fs::create_dir_all(&builds)?;
        // A directory whose owner is not locked is a dead build's: not one
        // that is just being made, under this lock.
        let making = open(&root.join("builds.lock"))?;
        making.lock()?;
        for entry in fs::read_dir(&builds)?.flatten() {
            let owner = File::options().write(true).open(entry.path().join("owner"));
            let dead = match &owner {
                Ok(f) => try_lock(f).unwrap_or(false),
                Err(e) => e.kind() == io::ErrorKind::NotFound,
            };
            drop(owner);
            if dead {
                let _ = fs::remove_dir_all(entry.path());
            }
        }
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let dir = builds.join(format!("{}-{nanos}", std::process::id()));
        fs::create_dir(&dir)?;
        let owner = open(&dir.join("owner"))?;
        owner.lock()?;
        Ok(Build { root: root.into(), dir, slots, jobs, owner: Some(Slot(owner)) })
    }

    pub fn configure(&self, cmd: &mut Command) {
        cmd.env(DIR, &self.root).env(SLOTS, self.slots.to_string()).env(BUILD, &self.dir).env(JOBS, self.jobs.to_string());
    }

    #[cfg(test)]
    fn scheduler(&self) -> Scheduler {
        Scheduler::new(&self.root, self.slots, Some((&self.dir, self.jobs)))
    }
}

impl Drop for Build {
    fn drop(&mut self) {
        drop(self.owner.take());
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// No scheduling for what `cmd` runs, whatever this process inherited.
pub fn disable(cmd: &mut Command) {
    cmd.env_remove(DIR).env_remove(SLOTS).env_remove(BUILD).env_remove(JOBS);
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

    /// Not a test of its own: the process the next one kills.
    #[test]
    fn helper_holds_a_slot_until_killed() {
        let Some(dir) = std::env::var_os("FORGE_TEST_SCHEDULER_HOLDER") else { return };
        let build = Build::start(Path::new(&dir), 1, 1).unwrap();
        let _permit = build.scheduler().acquire().unwrap();
        fs::write(Path::new(&dir).join("held"), b"").unwrap();
        std::thread::sleep(Duration::from_secs(60));
    }

    #[test]
    fn a_killed_build_leaves_no_slot_and_no_directory_behind() {
        let dir = crate::store::test_dir("scheduler-killed");
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "scheduler::tests::helper_holds_a_slot_until_killed"])
            .env("FORGE_TEST_SCHEDULER_HOLDER", &dir)
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let t = Instant::now();
        while !dir.join("held").exists() {
            assert!(t.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(5));
        }
        let scheduler = Scheduler::new(&dir, 1, None);
        assert!(scheduler.try_acquire().unwrap().is_none());
        assert_eq!(scheduler.machine.holders(), [child.id()]);
        assert!(!stopped(&scheduler.machine.holders()));
        // A build that starts meanwhile leaves it alone.
        drop(Build::start(&dir, 1, 1).unwrap());
        assert_eq!(fs::read_dir(dir.join("builds")).unwrap().count(), 1);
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
            // ...and have its slot once it is dead (SIGKILL on Unix).
            child.kill().unwrap();
            child.wait().unwrap();
        });
        assert_eq!(got.into_inner(), 3);
        assert!(!scheduler.contended());
        // The dead process's id was in the file; the new holder's is now.
        let _permit = scheduler.try_acquire().unwrap().unwrap();
        assert_eq!(scheduler.machine.holders(), [std::process::id()]);
        let build = Build::start(&dir, 1, 1).unwrap();
        assert_eq!(fs::read_dir(dir.join("builds")).unwrap().count(), 1);
        drop((build, _permit));
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_stopped_process_is_noticed() {
        let mut child = Command::new("sleep").arg("60").spawn().unwrap();
        let signal = |name: &str| assert!(Command::new("kill").args([name, &child.id().to_string()]).status().unwrap().success());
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
}
