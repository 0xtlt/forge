//! Process-group (Unix) and job-object (Windows) child management with ETXTBSY retry and interrupt handling.

use std::io;
use std::process::{Child, Command, ExitStatus, Output};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::time::Duration;
#[cfg(unix)]
use std::time::Instant;

const ETXTBSY_MAX_ATTEMPTS: usize = 10;

/// Retries `op` on transient Linux `ETXTBSY` (`ExecutableFileBusy`).
fn retry_busy<T>(mut op: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    let mut delay = Duration::from_millis(1);
    for _ in 1..ETXTBSY_MAX_ATTEMPTS {
        match op() {
            Err(e) if e.kind() == io::ErrorKind::ExecutableFileBusy => {
                std::thread::sleep(delay);
                delay = (delay * 2).min(Duration::from_millis(5));
            }
            other => return other,
        }
    }
    op()
}

pub(crate) fn spawn(cmd: &mut Command) -> io::Result<Child> {
    retry_busy(|| cmd.spawn())
}

pub(crate) fn output(cmd: &mut Command) -> io::Result<Output> {
    retry_busy(|| cmd.output())
}

pub(crate) fn status(cmd: &mut Command) -> io::Result<ExitStatus> {
    retry_busy(|| cmd.status())
}

static INTERRUPTED: AtomicI32 = AtomicI32::new(0);
static BUSY: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
const RUNNING_GROUPS: usize = 128;

#[cfg(any(unix, windows))]
pub(crate) const KILL_WAIT: Duration = Duration::from_secs(1);

/// Active child process groups (leader PID, 0 = free), cleared just before reaping.
#[cfg(unix)]
static RUNNING: [AtomicI32; RUNNING_GROUPS] = [const { AtomicI32::new(0) }; RUNNING_GROUPS];

#[cfg(unix)]
fn keep_group(pid: i32) {
    for slot in &RUNNING {
        if slot.compare_exchange(0, pid, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
            return;
        }
    }
}

#[cfg(unix)]
fn release_group(pid: i32) {
    for slot in &RUNNING {
        let _ = slot.compare_exchange(pid, 0, Ordering::SeqCst, Ordering::SeqCst);
    }
}

#[cfg(unix)]
fn end_groups() {
    for slot in &RUNNING {
        let pid = slot.load(Ordering::SeqCst);
        // SAFETY: `getpgrp` only reads.
        if pid > 1 && pid != unsafe { libc::getpgrp() } {
            // SAFETY: a group of one of our children, which is not reaped
            // while its id is in `RUNNING`.
            unsafe { libc::kill(-pid, libc::SIGKILL) };
        }
    }
}

fn own_group(cmd: &mut Command) {
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(cmd, 0);
    #[cfg(not(unix))]
    let _ = cmd;
}

/// First SIGINT/SIGTERM while `BUSY` sets `INTERRUPTED`; a second one kills all running groups and exits.
pub fn catch_interrupts() {
    #[cfg(unix)]
    {
        extern "C" fn on_signal(signal: libc::c_int) {
            if !BUSY.load(Ordering::SeqCst) {
                // SAFETY: `_exit` is async-signal-safe.
                unsafe { libc::_exit(128 + signal) };
            }
            if INTERRUPTED.swap(signal, Ordering::SeqCst) != 0 {
                end_groups();
                // SAFETY: `getpgrp`, `kill` and `_exit` are async-signal-safe.
                unsafe { libc::_exit(128 + signal) };
            }
        }
        let handler = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        // SAFETY: the handler only touches atomics and calls `getpgrp`,
        // `kill` and `_exit`.
        unsafe {
            libc::signal(libc::SIGINT, handler);
            libc::signal(libc::SIGTERM, handler);
        }
    }
}

pub fn set_busy(busy: bool) {
    BUSY.store(busy, Ordering::SeqCst);
}

pub fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::SeqCst) != 0
}

pub fn interrupted_code() -> i32 {
    match INTERRUPTED.load(Ordering::SeqCst) {
        0 => 130,
        signal => 128 + signal,
    }
}

#[cfg(unix)]
fn group_alive(pid: i32) -> bool {
    // SAFETY: signal 0 only checks that the group exists.
    if unsafe { libc::kill(-pid, 0) } != 0 {
        return false;
    }
    #[cfg(target_os = "linux")]
    if let Some(running) = group_runs(pid) {
        return running;
    }
    true
}

#[cfg(target_os = "linux")]
fn group_runs(group: i32) -> Option<bool> {
    for entry in std::fs::read_dir("/proc").ok()?.flatten() {
        let Some(pid) = entry.file_name().to_str().and_then(|name| name.parse::<i32>().ok()) else { continue };
        // SAFETY: `getpgid` only reads.
        if unsafe { libc::getpgid(pid) } != group {
            continue;
        }
        let Ok(stat) = std::fs::read(entry.path().join("stat")) else { continue };
        let Some(end) = stat.iter().rposition(|&b| b == b')') else { continue };
        let rest = String::from_utf8_lossy(&stat[end + 1..]);
        let mut fields = rest.split_ascii_whitespace();
        let (state, _parent, its_group) = (fields.next(), fields.next(), fields.next());
        if its_group.and_then(|g| g.parse().ok()) == Some(group) && !matches!(state, Some("Z" | "X")) {
            return Some(true);
        }
    }
    Some(false)
}

/// Child and its process group (Unix) or job object (Windows); leader stays unreaped on Unix until `stop`.
pub struct Group {
    child: Child,
    #[cfg(windows)]
    job: Option<crate::child_job::GroupJob>,
    status: Option<ExitStatus>,
}

impl Group {
    pub fn spawn(cmd: &mut Command) -> io::Result<Group> {
        own_group(cmd);
        #[cfg(windows)]
        let (child, job) = crate::child_job::GroupJob::spawn(cmd)?;
        #[cfg(not(windows))]
        let child = spawn(cmd)?;
        #[cfg(unix)]
        if let Ok(pid) = i32::try_from(child.id()) {
            keep_group(pid);
        }
        Ok(Group {
            child,
            #[cfg(windows)]
            job,
            status: None,
        })
    }

    pub fn leader_exited(&mut self) -> bool {
        if self.status.is_some() {
            return true;
        }
        #[cfg(unix)]
        {
            // SAFETY: `info` is a valid, zeroed `siginfo_t`; WNOWAIT leaves
            // the child to be waited for.
            let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
            let waited = unsafe { libc::waitid(libc::P_PID, self.child.id() as libc::id_t, &mut info, libc::WEXITED | libc::WNOHANG | libc::WNOWAIT) };
            waited != 0 || info.si_signo == libc::SIGCHLD
        }
        #[cfg(not(unix))]
        match self.child.try_wait() {
            Ok(None) => false,
            Ok(Some(status)) => {
                self.status = Some(status);
                true
            }
            Err(_) => true,
        }
    }

    #[cfg(unix)]
    fn id(&self) -> Option<i32> {
        let pid = i32::try_from(self.child.id()).ok()?;
        // SAFETY: `getpgrp` only reads.
        (self.status.is_none() && pid > 1 && pid != unsafe { libc::getpgrp() }).then_some(pid)
    }

    #[cfg(unix)]
    fn alive(&self) -> bool {
        self.id().is_some_and(group_alive)
    }

    #[cfg(unix)]
    fn signal(&self, signal: libc::c_int) {
        if let Some(group) = self.id() {
            // SAFETY: the group is this child's (see `id`).
            unsafe { libc::kill(-group, signal) };
        }
    }

    pub fn finish_step(&mut self, grace: Duration) -> io::Result<ExitStatus> {
        #[cfg(windows)]
        if let Some(status) = self.status {
            if let Some(job) = self.job.take() {
                job.finish()?;
            }
            return Ok(status);
        }
        self.stop(grace)
    }

    pub fn stop(&mut self, grace: Duration) -> io::Result<ExitStatus> {
        #[cfg(windows)]
        if let Some(job) = self.job.take() {
            let stopped = job.terminate();
            if let Some(status) = self.status {
                return Ok(status);
            }
            stopped?;
            let status = self.child.try_wait()?.ok_or(io::ErrorKind::TimedOut)?;
            self.status = Some(status);
            return Ok(status);
        }
        if let Some(status) = self.status {
            return Ok(status);
        }
        #[cfg(unix)]
        if self.id().is_none() {
            let _ = self.child.kill();
        } else {
            self.signal(libc::SIGTERM);
            let deadline = Instant::now() + grace;
            let mut pause = Duration::from_micros(200);
            let mut again = self.leader_exited();
            let mut alive = self.alive();
            while alive && Instant::now() < deadline {
                if !again && self.leader_exited() {
                    again = true;
                    self.signal(libc::SIGTERM);
                }
                std::thread::sleep(pause);
                pause = (pause * 2).min(Duration::from_millis(10));
                alive = self.alive();
            }
            if !again && self.leader_exited() {
                self.signal(libc::SIGTERM);
                alive = self.alive();
            }
            if alive {
                self.signal(libc::SIGKILL);
                let kill_deadline = Instant::now() + KILL_WAIT;
                let mut kill_pause = Duration::from_micros(200);
                while self.alive() && Instant::now() < kill_deadline {
                    std::thread::sleep(kill_pause);
                    kill_pause = (kill_pause * 2).min(Duration::from_millis(10));
                    self.signal(libc::SIGKILL);
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = grace;
            let _ = self.child.kill();
        }
        #[cfg(unix)]
        if let Ok(pid) = i32::try_from(self.child.id()) {
            release_group(pid);
        }
        let status = self.child.wait()?;
        self.status = Some(status);
        Ok(status)
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.job.is_none() && self.status.is_none() {
            let _ = self.child.kill();
        }
        #[cfg(not(windows))]
        let _ = self.stop(Duration::ZERO);
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn sh(script: &str) -> Group {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", script]);
        Group::spawn(&mut cmd).unwrap()
    }

    fn wait_until<T>(msg: &str, mut f: impl FnMut() -> Option<T>) -> T {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(v) = f() {
                return v;
            }
            assert!(Instant::now() < deadline, "{msg}");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn pid_in(file: &std::path::Path) -> i32 {
        wait_until("shell never started", || std::fs::read_to_string(file).ok()?.trim().parse().ok())
    }

    fn is_gone(pid: i32) -> bool {
        #[cfg(target_os = "linux")]
        match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            Ok(stat) => stat.rsplit_once(')').and_then(|(_, r)| r.split_ascii_whitespace().next()).is_some_and(|s| matches!(s, "Z" | "X")),
            Err(_) => true,
        }
        #[cfg(not(target_os = "linux"))]
        {
            if unsafe { libc::kill(pid, 0) } != 0 {
                return true;
            }
            Command::new("ps").args(["-o", "state=", "-p", &pid.to_string()]).output().ok().is_some_and(|out| {
                let s = String::from_utf8_lossy(&out.stdout);
                s.trim().is_empty() || s.trim().starts_with('Z')
            })
        }
    }

    fn goes_away(pid: i32) -> bool {
        (0..500).any(|_| {
            std::thread::sleep(Duration::from_millis(2));
            is_gone(pid)
        })
    }

    #[test]
    fn stop_and_drop_end_whole_group() {
        let dir = crate::private_tmp::PrivateDir::new("child").unwrap();
        let pid_file = dir.path().join("pid");
        let mut group = sh(&format!("sleep 60 & echo $! > '{}'; wait", pid_file.display()));
        let grandchild = pid_in(&pid_file);
        assert!(!group.leader_exited());
        let start = Instant::now();
        assert!(!group.stop(Duration::from_secs(5)).unwrap().success());
        assert!(start.elapsed() < Duration::from_secs(4) && goes_away(grandchild));

        let pid_file2 = dir.path().join("pid2");
        let group = sh(&format!("sleep 60 & echo $! > '{}'; wait", pid_file2.display()));
        let grandchild2 = pid_in(&pid_file2);
        drop(group);
        assert!(goes_away(grandchild2));
    }

    #[test]
    fn stop_kills_what_ignores_sigterm() {
        for delay_ms in [0, 150] {
            let dir = crate::private_tmp::PrivateDir::new("child-term").unwrap();
            let ready = dir.path().join("ready");
            let mut group = sh(&format!("sleep {}; trap '' TERM; touch '{}'; while :; do sleep 1; done", delay_ms as f64 / 1000.0, ready.display()));
            wait_until("shell never ignored SIGTERM", || ready.exists().then_some(()));
            let start = Instant::now();
            let status = group.stop(Duration::from_millis(150)).unwrap();
            assert_eq!(std::os::unix::process::ExitStatusExt::signal(&status), Some(libc::SIGKILL), "{delay_ms} ms");
            assert!(start.elapsed() < Duration::from_secs(5));
        }
    }

    #[test]
    fn exited_leader_status_and_leftover_children() {
        let mut group = sh("exit 7");
        wait_until("leader never ended", || group.leader_exited().then_some(()));
        assert!(group.leader_exited() && group.id().is_some() && !group.alive());
        #[cfg(target_os = "linux")]
        {
            assert_eq!(group_runs(group.id().unwrap()), Some(false));
            // SAFETY: `getpgrp` only reads.
            assert_eq!(group_runs(unsafe { libc::getpgrp() }), Some(true));
        }
        assert_eq!(group.stop(Duration::from_secs(5)).unwrap().code(), Some(7));
        assert!(group.id().is_none() && !group.alive());
        assert_eq!(group.stop(Duration::ZERO).unwrap().code(), Some(7));

        let dir = crate::private_tmp::PrivateDir::new("child-left").unwrap();
        let pid_file = dir.path().join("pid");
        let mut group = sh(&format!("sleep 60 & echo $! > '{}'; exit 3", pid_file.display()));
        let left = pid_in(&pid_file);
        wait_until("leader never ended", || group.leader_exited().then_some(()));
        assert!(group.alive());
        assert_eq!(group.stop(Duration::from_secs(5)).unwrap().code(), Some(3));
        assert!(goes_away(left));
    }

    #[test]
    fn stop_waits_for_sigkilled_grandchild() {
        let dir = crate::private_tmp::PrivateDir::new("child-sigkill").unwrap();
        let (pid_file, ready) = (dir.path().join("pid"), dir.path().join("ready"));
        let mut group = sh(&format!(
            "(trap '' TERM; touch '{}'; while :; do sleep 1; done) & echo $! > '{}'; while [ ! -e '{}' ]; do sleep 0.01; done; exit 0",
            ready.display(), pid_file.display(), ready.display(),
        ));
        let grandchild = pid_in(&pid_file);
        wait_until("leader never ended", || group.leader_exited().then_some(()));
        assert!(group.alive());
        assert_eq!(group.stop(Duration::from_millis(50)).unwrap().code(), Some(0));
        assert!(is_gone(grandchild), "grandchild {grandchild} still running after stop");
    }
}

#[cfg(test)]
mod retry_tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn retry_busy_retries_only_etxtbsy_up_to_bound() {
        let mut n = 0;
        let ok = retry_busy(|| {
            n += 1;
            if n < 4 { Err(io::Error::from(io::ErrorKind::ExecutableFileBusy)) } else { Ok(42) }
        });
        assert_eq!((ok.unwrap(), n), (42, 4));

        n = 0;
        let err = retry_busy::<()>(|| {
            n += 1;
            Err(io::Error::from(io::ErrorKind::ExecutableFileBusy))
        })
        .unwrap_err();
        assert_eq!((err.kind(), n), (io::ErrorKind::ExecutableFileBusy, ETXTBSY_MAX_ATTEMPTS));

        for kind in [io::ErrorKind::NotFound, io::ErrorKind::PermissionDenied] {
            n = 0;
            let start = Instant::now();
            let err = retry_busy::<()>(|| {
                n += 1;
                Err(io::Error::from(kind))
            })
            .unwrap_err();
            assert_eq!((err.kind(), n), (kind, 1));
            assert!(start.elapsed() < Duration::from_millis(50));
        }
    }
}
