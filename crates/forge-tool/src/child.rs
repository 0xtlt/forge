//! Child processes that stop with everything they started.
//!
//! `forge watch` and `forge test --fast` start programs they may have to
//! stop: a build a new edit makes useless, a test that hangs. On Unix each
//! one leads its own process group, so one signal reaches cargo, rustc and
//! whatever a test spawned. That takes the children out of the terminal's
//! foreground group: Ctrl-C no longer reaches them, and [`catch_interrupts`]
//! lets the caller stop them itself.

use std::io;
use std::process::{Child, Command, ExitStatus};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
#[cfg(unix)]
use std::time::Instant;

static INTERRUPTED: AtomicBool = AtomicBool::new(false);
static BUSY: AtomicBool = AtomicBool::new(false);

/// Makes `cmd` the leader of a new process group (Unix).
pub fn own_group(cmd: &mut Command) {
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(cmd, 0);
    #[cfg(not(unix))]
    let _ = cmd;
}

/// From now on SIGINT and SIGTERM only raise [`interrupted`] while
/// [`set_busy`] is on, so that the caller stops its children first. They
/// end the process as usual otherwise, and the second one always does.
pub fn catch_interrupts() {
    #[cfg(unix)]
    {
        extern "C" fn on_signal(signal: libc::c_int) {
            if !BUSY.load(Ordering::SeqCst) || INTERRUPTED.swap(true, Ordering::SeqCst) {
                // SAFETY: `_exit` is async-signal-safe.
                unsafe { libc::_exit(128 + signal) };
            }
        }
        let handler = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        // SAFETY: the handler only touches atomics and calls `_exit`.
        unsafe {
            libc::signal(libc::SIGINT, handler);
            libc::signal(libc::SIGTERM, handler);
        }
    }
}

/// Whether children are running that an interrupt must not orphan.
pub fn set_busy(busy: bool) {
    BUSY.store(busy, Ordering::SeqCst);
}

/// Whether the user asked to stop (see [`catch_interrupts`]).
pub fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::SeqCst)
}

/// The exit code of a run the user interrupted.
pub const INTERRUPTED_CODE: i32 = 130;

/// Is any process of the group `pid` led still running?
#[cfg(unix)]
fn group_alive(pid: i32) -> bool {
    // SAFETY: signal 0 only checks that the group exists.
    if unsafe { libc::kill(-pid, 0) } != 0 {
        return false;
    }
    // Linux counts the dead that nobody reaped yet, and in a container
    // whose first process is not an init, nobody ever does.
    #[cfg(target_os = "linux")]
    if let Some(running) = group_runs(pid) {
        return running;
    }
    true
}

/// Whether a process of the group is not a zombie, from `/proc` (none if
/// it cannot be read).
#[cfg(target_os = "linux")]
fn group_runs(group: i32) -> Option<bool> {
    for entry in std::fs::read_dir("/proc").ok()?.flatten() {
        if !entry.file_name().as_encoded_bytes().first().is_some_and(u8::is_ascii_digit) {
            continue;
        }
        let Ok(stat) = std::fs::read(entry.path().join("stat")) else { continue };
        // `pid (name) state parent group ...`: the name can hold anything.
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

/// Kills what is left of the group `child` led, the leader included.
pub fn kill_group(child: &mut Child) {
    #[cfg(unix)]
    // SAFETY: the group is the one `own_group` created for this child.
    unsafe {
        libc::kill(-(child.id() as i32), libc::SIGKILL);
    }
    #[cfg(not(unix))]
    let _ = child.kill();
}

/// Stops `child` and its group: SIGTERM, then SIGKILL for what is still
/// there after `grace`. Returns the leader's status.
pub fn terminate(child: &mut Child, grace: Duration) -> io::Result<ExitStatus> {
    #[cfg(unix)]
    {
        let pid = child.id() as i32;
        let mut status = child.try_wait()?;
        // SAFETY: as in `kill_group`.
        unsafe { libc::kill(-pid, libc::SIGTERM) };
        let deadline = Instant::now() + grace;
        let mut pause = Duration::from_micros(200);
        loop {
            if status.is_none() {
                status = child.try_wait()?;
            }
            if (status.is_some() && !group_alive(pid)) || Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(pause);
            pause = (pause * 2).min(Duration::from_millis(10));
        }
        kill_group(child);
        match status {
            Some(status) => Ok(status),
            None => child.wait(),
        }
    }
    #[cfg(not(unix))]
    {
        let _ = grace;
        let _ = child.kill();
        child.wait()
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn sh(script: &str) -> Child {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", script]);
        own_group(&mut cmd);
        cmd.spawn().unwrap()
    }

    #[test]
    fn terminate_stops_the_whole_group() {
        // The leader waits on a grandchild that would outlive it.
        let dir = crate::private_tmp::PrivateDir::new("child").unwrap();
        let pid_file = dir.path().join("pid");
        let mut child = sh(&format!("sleep 60 & echo $! > '{}'; wait", pid_file.display()));
        let deadline = Instant::now() + Duration::from_secs(10);
        let grandchild: i32 = loop {
            if let Some(pid) = std::fs::read_to_string(&pid_file).ok().and_then(|s| s.trim().parse().ok()) {
                break pid;
            }
            assert!(Instant::now() < deadline, "the shell never started");
            std::thread::sleep(Duration::from_millis(5));
        };
        let start = Instant::now();
        let status = terminate(&mut child, Duration::from_secs(5)).unwrap();
        assert!(!status.success());
        assert!(start.elapsed() < Duration::from_secs(4), "SIGTERM was enough");
        // The grandchild is gone too: no longer there, or a zombie that
        // waits for an init to reap it.
        let zombie = || std::fs::read_to_string(format!("/proc/{grandchild}/stat")).is_ok_and(|stat| stat.rsplit_once(')').is_some_and(|(_, rest)| rest.trim_start().starts_with('Z')));
        let gone = (0..500).any(|_| {
            std::thread::sleep(Duration::from_millis(2));
            (unsafe { libc::kill(grandchild, 0) } != 0) || zombie()
        });
        assert!(gone);
    }

    #[test]
    fn terminate_kills_what_ignores_sigterm() {
        let mut child = sh("trap '' TERM; while :; do sleep 1; done");
        std::thread::sleep(Duration::from_millis(100));
        let start = Instant::now();
        let status = terminate(&mut child, Duration::from_millis(150)).unwrap();
        assert_eq!(std::os::unix::process::ExitStatusExt::signal(&status), Some(libc::SIGKILL));
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn terminate_returns_the_status_of_a_child_that_ended() {
        let mut child = sh("exit 7");
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(terminate(&mut child, Duration::from_millis(50)).unwrap().code(), Some(7));
    }
}
