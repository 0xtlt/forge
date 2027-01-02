//! Always exercise the driver boundary. The end-to-end cases use an
//! installed Blood v0.0.28, v0.0.26, v0.0.25 or v0.0.19 (set FORGE_BLOOD_BIN to require it).
#![cfg(unix)]
mod blood;
mod common;

use blood::compiler;
use forge::ir::c_payload::{self, SourceLang};
use std::ffi::OsStr;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");
const MATH: &str = include_str!("blood/math.blood");
const HUB: &str = r#"
[hub]
schema = 1
package = "demo"
major = 1
default = "counter"
[modules.app]
lang = "blood"
root = "package.blood"
[targets.counter]
kind = "bin"
entry = "app"
"#;

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("forge blood {} {id}", std::process::id()));
        let mut private = fs::DirBuilder::new();
        private.mode(0o700).create(&dir).unwrap();
        let s = Self(dir.canonicalize().unwrap());
        for sub in ["home", "work", "tmp"] {
            private.create(s.0.join(sub)).unwrap();
        }
        s.put("package.blood", include_str!("blood/package.blood"));
        s.put("main.blood", include_str!("blood/main.blood"));
        s.put("math.blood", MATH);
        s
    }

    fn put(&self, name: &str, body: &str) {
        fs::write(self.0.join("work").join(name), body).unwrap();
    }

    fn command(&self, program: impl AsRef<OsStr>) -> Command {
        let mut cmd = Command::new(program);
        for (k, _) in std::env::vars_os() {
            if ["FORGE_", "__FORGE_", "BLOOD_", "B2_"]
                .iter()
                .any(|prefix| k.to_string_lossy().starts_with(prefix))
            {
                cmd.env_remove(k);
            }
        }
        #[cfg(target_os = "macos")]
        blood::use_xcode(&mut cmd);
        cmd.current_dir(self.0.join("work"))
            .env("HOME", self.0.join("home"))
            .env("XDG_CACHE_HOME", self.0.join("home/cache"))
            .env("TMPDIR", self.0.join("tmp"))
            .env("FORGE_HOME", self.0.join("forge"))
            .env("FORGE_STORE", self.0.join("store"))
            .env("FORGE_THREADS", "2")
            .env("BLOOD_CALLS", "off")
            .env("BLOOD_JOBS", "2");
        cmd
    }

    fn fake(&self, body: &str) -> Command {
        let driver = self.0.join("test blood");
        common::write_executable(&driver, &format!("#!/bin/sh\nset -eu\n{body}\n"));
        let mut cmd = self.command(FORGE);
        cmd.arg("blood").arg("--forge-frontend").arg(driver);
        cmd
    }
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn ok(o: &Output) {
    assert!(o.status.success(), "{o:?}");
}

#[test]
fn forwarding_help_and_status() {
    let s = Scratch::new();
    let help = s.command(FORGE).args(["help", "blood"]).output().unwrap();
    ok(&help);
    assert!(String::from_utf8_lossy(&help.stdout).contains("--forge-mode"));
    let out = s
        .fake(r#"printf '%s\n' "$@"; echo diagnostic >&2; exit 42"#)
        .env("FORGE_BLOOD_BIN", "/not/the/compiler")
        .env("FORGE_BLOOD", "forge")
        .args([
            "--forge-mode=off",
            "run",
            "--",
            "a b",
            "--forge-explain",
            "",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(42));
    assert_eq!(out.stdout, b"run\n--\na b\n--forge-explain\n\n");
    assert_eq!(out.stderr, b"diagnostic\n");
    let out = s
        .fake("exit 36")
        .args(["--forge-mode=forge", "build"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(36));
    let out = s
        .fake("exit 0")
        .args(["--forge-mode=forge", "build", "--emit=ir"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let out = s
        .command(FORGE)
        .args(["blood", "--forge-frontend=/missing/blood", "build"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(127));
    let out = s
        .fake(r#"mkdir "$TMPDIR/blood-run-script"; kill -TERM $$"#)
        .args(["run", "sample.blood"])
        .output()
        .unwrap();
    assert_eq!(out.status.signal(), Some(libc::SIGTERM));
    assert_eq!(fs::read_dir(s.0.join("tmp")).unwrap().count(), 0);
    let out = s
        .fake("exit 0")
        .arg("build")
        .arg(OsStr::from_bytes(b"\xff"))
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(err(&out).contains("UTF-8"));
}

#[test]
fn a_successful_driver_without_a_verified_application_is_an_error() {
    let s = Scratch::new();
    let out = s.fake(r#"
test "$BLOOD_DEV_BACKEND:$BLOOD_RELEASE_CC:$BLOOD_DEV_CC:$BLOOD_DIRECT_LD:$BLOOD_OBJ_CACHE" = llvm:clang:clang:0:0
test "$1" = --db && test ! -e "$2"
exit 0"#)
        .env("BLOOD_RELEASE_CC", "libllvm").env("BLOOD_DEV_BACKEND", "arm64")
        .args(["--forge-mode=forge", "build", "--release"]).output().unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(err(&out).contains("no verified application"), "{out:?}");
    assert_eq!(fs::read_dir(s.0.join("tmp")).unwrap().count(), 0);
}

impl Scratch {
    /// A driver that leaves a file of `bytes` in its database, for a program
    /// that does not compile. In a directory of its own for each `dir`.
    fn database(&self, dir: &str, bytes: u64) -> Output {
        self.database_until("exit 3", dir, bytes)
    }

    fn database_until(&self, end: &str, dir: &str, bytes: u64) -> Output {
        let dir = self.0.join("work").join(dir);
        fs::create_dir_all(&dir).unwrap();
        // Another script would have another database.
        self.fake(
            r#"test "$1" = --db
mkdir -p "$2/k2-objects"
printf x | dd of="$2/k2-objects/$$.o" ibs=1 obs=1 seek="$LAST" 2>/dev/null
eval "$END""#,
        )
        .env("LAST", (bytes - 1).to_string())
        .env("END", end)
        .args(["build", "--release"])
        .current_dir(dir)
        .output()
        .unwrap()
    }

    fn store(&self, args: &[&str]) -> Output {
        let mut cmd = self.command(FORGE);
        cmd.arg("store").args(args).output().unwrap()
    }

    /// What `forge store ARGS` says of the databases.
    #[track_caller]
    fn databases(&self, args: &[&str]) -> String {
        let out = self.store(args);
        ok(&out);
        let said = String::from_utf8(out.stdout).unwrap();
        let mut lines = said.lines().filter(|line| line.contains("Blood"));
        let line = lines.next().unwrap_or_default().to_owned();
        assert_eq!(lines.next(), None);
        line
    }

    /// The lock files of the databases, the least recently used one first.
    fn locks(&self) -> Vec<PathBuf> {
        let dir = fs::read_dir(self.0.join("store/blood"));
        let mut all: Vec<_> = dir
            .into_iter()
            .flatten()
            .map(|e| e.unwrap().path().join("lock"))
            .filter(|lock| lock.exists())
            .collect();
        all.sort_by_key(|lock| fs::metadata(lock).unwrap().modified().unwrap());
        all
    }
}

fn hours_ago(lock: &std::path::Path, hours: u64) {
    let file = fs::File::options().write(true).open(lock).unwrap();
    let ago = std::time::Duration::from_secs(hours * 3600);
    file.set_modified(std::time::SystemTime::now() - ago)
        .unwrap();
}

fn has_clang() -> bool {
    let clang = Command::new("clang").arg("--version").output();
    clang.is_ok_and(|out| out.status.success())
}

#[test]
fn store_commands_count_and_collect_the_databases() {
    if !has_clang() {
        return;
    }
    let s = Scratch::new();
    assert_eq!(s.databases(&["status"]), "");
    assert_eq!(s.databases(&["gc", "--all"]), "");
    assert!(!s.0.join("store/blood").exists());
    for dir in ["a", "b", "c", "d", "e"] {
        assert_eq!(s.database(dir, 1_000_000).status.code(), Some(3));
    }
    assert_eq!(
        s.databases(&["status"]),
        "Blood databases  5.0 MB / 10.74 GB (5 databases)"
    );
    assert_eq!(
        s.databases(&["gc"]),
        "removed 0 Blood databases (0 B); 5 left (5.0 MB)"
    );
    // By age, but never above 14 days.
    let locks = s.locks();
    hours_ago(&locks[0], 24 * 15);
    hours_ago(&locks[1], 24 * 13);
    assert_eq!(
        s.databases(&["gc", "--older-than", "90d"]),
        "removed 1 Blood database (1.0 MB); 4 left (4.0 MB)"
    );
    assert_eq!(
        s.databases(&["gc", "--older-than=12d"]),
        "removed 1 Blood database (1.0 MB); 3 left (3.0 MB)"
    );
    assert_eq!(s.locks(), locks[2..]);
    // Down to the size, which is measured here: the oldest goes, unless a
    // build has it.
    let held = fs::File::open(&locks[2]).unwrap();
    held.lock().unwrap();
    fs::write(&locks[3], format!("{:020} {:020}\n", 1, 1)).unwrap();
    hours_ago(&locks[3], 1);
    hours_ago(&locks[2], 2);
    assert_eq!(
        s.databases(&["gc", "--max-size", "2500K"]),
        "removed 1 Blood database (1.0 MB); 2 left (2.0 MB, 1 in use)"
    );
    assert_eq!(s.locks(), [&locks[2..3], &locks[4..]].concat());
    assert_eq!(
        s.databases(&["gc", "--all"]),
        "removed 1 Blood database (1.0 MB); 1 left (1.0 MB, 1 in use)"
    );
    drop(held);
    // What Forge does not know stays.
    let dir = locks[2].parent().unwrap();
    fs::write(dir.join("notes"), "mine").unwrap();
    fs::write(s.0.join("store/blood/notes"), "mine").unwrap();
    assert_eq!(
        s.databases(&["gc", "--max-size=0"]),
        "removed 1 Blood database (1.0 MB); 0 left (0 B)"
    );
    assert_eq!(fs::read(dir.join("notes")).unwrap(), b"mine");
    assert_eq!(fs::read(s.0.join("store/blood/notes")).unwrap(), b"mine");
    assert_eq!(fs::read_dir(dir).unwrap().count(), 1);
    assert_eq!(
        s.databases(&["status"]),
        "Blood databases  0 B / 10.74 GB (0 databases)"
    );

    // Another collection chooses.
    s.database("a", 1_000_000);
    let gate = fs::File::open(s.0.join("store/blood/gc.lock")).unwrap();
    gate.lock().unwrap();
    let out = s.store(&["gc", "--all", "--lock-timeout=0"]);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    assert!(err(&out).contains("cannot collect the Blood databases"));
    // It delays a build, but does not stop it.
    assert_eq!(s.database("b", 1_000_000).status.code(), Some(3));
    assert_eq!(s.locks().len(), 2);
    drop(gate);

    // Somewhere else: nothing is counted, collected or kept there.
    let (root, far) = (s.0.join("store/blood"), s.0.join("far"));
    fs::rename(&root, &far).unwrap();
    std::os::unix::fs::symlink(&far, &root).unwrap();
    assert!(s.databases(&["status"]).contains("not counted ("));
    let out = s.store(&["gc", "--all"]);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    assert_eq!(s.database("c", 1_000_000).status.code(), Some(3));
    assert_eq!(s.locks().len(), 2);
}

#[test]
fn builds_keep_the_databases_below_the_limit() {
    if !has_clang() {
        return;
    }
    // 10 GiB, down to 90 % once above it.
    let s = Scratch::new();
    for dir in ["a", "b", "c"] {
        let out = s.database(dir, 4_000_000_000);
        assert_eq!(out.status.code(), Some(3));
        assert!(!err(&out).contains("limit"), "{out:?}");
    }
    assert_eq!(
        s.databases(&["status"]),
        "Blood databases  8.00 GB / 10.74 GB (2 databases)"
    );
    ok(&s.store(&["gc", "--all"]));

    ok(&s.store(&["config", "set", "--max-size", "3500K"]));
    let mut newest = Vec::new();
    for round in 0..8 {
        s.database(&format!("dir{round}"), 1_000_000);
        let locks = s.locks();
        assert_eq!(locks.len(), (round + 1).min(3));
        newest.push(locks.last().unwrap().clone());
        assert!(locks.iter().eq(&newest[newest.len() - locks.len()..]));
    }
    assert_eq!(
        s.databases(&["status"]),
        "Blood databases  3.0 MB / 3.5 MB (3 databases)"
    );
    // Growth counts once the last measurement is old.
    s.database("dir7", 1_000_000);
    assert_eq!(s.locks().len(), 3);
    fs::write(&newest[7], format!("{:020} {:020}\n", 1_000_000, 1)).unwrap();
    s.database("dir7", 1_000_000);
    assert_eq!(s.locks(), newest[7..]);

    // An interrupted build leaves that to the next one.
    let out = s.database_until("kill -TERM $$", "late", 1_000_000);
    assert_eq!(out.status.signal(), Some(libc::SIGTERM));
    assert_eq!(s.locks().len(), 2);
    s.database("late", 1_000_000);
    assert_eq!(s.locks().len(), 1);
    assert!(!newest[7].exists());
    // The background collection of other builds has the same limit.
    ok(&s.store(&["gc", "--auto"]));
    assert_eq!(s.locks().len(), 1);
    ok(&s.store(&["config", "set", "--max-size", "1M"]));
    ok(&s.store(&["gc", "--auto"]));
    assert!(s.locks().is_empty());
    // One that does not fit alone goes when its build ends.
    let out = s.database("a", 1_000_001);
    assert_eq!(out.status.code(), Some(3));
    assert!(err(&out).contains("above the limit of 1.0 MB"), "{out:?}");
    assert!(s.locks().is_empty());
}

impl Scratch {
    /// A build in a directory of its own with a database of `bytes`, which
    /// says `reused` if an earlier one left it. The program does not compile.
    fn sized(&self, dir: &str, bytes: u64, end: &str) -> Command {
        let dir = self.0.join("work").join(dir);
        fs::create_dir_all(&dir).unwrap();
        let mut cmd = self.fake(
            r#"test "$1" = --db
object="$2/k2-objects/a.o"
if test -e "$object"; then echo reused; else
    mkdir -p "$2/k2-objects"
    printf x | dd of="$object" ibs=1 obs=1 seek="$LAST" 2>/dev/null
fi
eval "$END"
exit 3"#,
        );
        cmd.env("LAST", (bytes - 1).to_string())
            .env("END", end)
            .args(["build", "--release"])
            .current_dir(dir);
        cmd
    }

    /// Again in `dir`, the last one used. Its database was measured a while
    /// ago, so this build applies the limit.
    #[track_caller]
    fn rebuild(&self, dir: &str, bytes: u64) {
        let last = self.locks().pop().unwrap();
        fs::write(last, format!("{bytes:020} {:020}\n", 1)).unwrap();
        let out = self.sized(dir, bytes, "").output().unwrap();
        assert_eq!(out.status.code(), Some(3), "{out:?}");
        assert_eq!(out.stdout, b"reused\n", "{out:?}");
        assert_eq!(err(&out), "");
    }
}

/// Holds its database until its input ends, then runs `end`.
fn server(s: &Scratch, bytes: u64, end: &str) -> std::process::Child {
    use std::io::{BufRead, BufReader};
    let end = format!("echo ready; read -r line || true; {end}");
    let mut child = s
        .sized("server", bytes, &end)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    let out = child.stdout.as_mut().unwrap();
    BufReader::new(out).read_line(&mut line).unwrap();
    assert_eq!(line, "ready\n");
    child
}

/// Both do not fit, but one cannot go. The other one stays, or every build
/// would start over for as long as the first one runs.
#[test]
fn a_database_in_use_does_not_make_each_build_start_over() {
    if !has_clang() {
        return;
    }
    let s = Scratch::new();
    ok(&s.store(&["config", "set", "--max-size", "1G"]));
    let server = server(&s, 700_000_000, "kill -TERM $$");
    let out = s.sized("app", 700_000_000, "").output().unwrap();
    assert_eq!((&out.stdout[..], &err(&out)[..]), (&b""[..], ""));
    for _ in 0..2 {
        s.rebuild("app", 700_000_000);
    }
    assert_eq!(
        s.databases(&["status"]),
        "Blood databases  1.40 GB / 1.00 GB (2 databases)"
    );
    // The collection before another build starts one spares it too.
    let out = s
        .sized("late", 1_000_000, "kill -TERM $$")
        .output()
        .unwrap();
    assert_eq!(out.status.signal(), Some(libc::SIGTERM));
    assert_eq!(s.locks().len(), 3);
    let out = s.sized("app", 700_000_000, "").output().unwrap();
    assert_eq!(out.stdout, b"reused\n");
    // So does the background collection of other builds.
    ok(&s.store(&["gc", "--auto"]));
    assert_eq!(s.locks().len(), 2);
    s.rebuild("app", 700_000_000);

    // Interrupted, so that it leaves the rest to the next build.
    let out = server.wait_with_output().unwrap();
    assert_eq!(out.status.signal(), Some(libc::SIGTERM));
    s.rebuild("app", 700_000_000);
    assert_eq!(
        s.databases(&["status"]),
        "Blood databases  700.0 MB / 1.00 GB (1 database)"
    );
}

#[test]
fn a_database_above_the_limit_only_costs_its_own_directory() {
    if !has_clang() {
        return;
    }
    let s = Scratch::new();
    ok(&s.store(&["config", "set", "--max-size", "1G"]));
    let server = server(&s, 1_200_000_000, "true");
    let out = s.sized("app", 1_000_000, "").output().unwrap();
    assert_eq!((&out.stdout[..], &err(&out)[..]), (&b""[..], ""));
    for _ in 0..2 {
        s.rebuild("app", 1_000_000);
    }
    assert_eq!(
        s.databases(&["status"]),
        "Blood databases  1.20 GB / 1.00 GB (2 databases)"
    );
    // It goes when it is free, and says so.
    let out = server.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(3));
    let note = "its 1.20 GB are above the limit of 1.00 GB for all directories";
    assert!(err(&out).contains(note), "{out:?}");
    let left = "Blood databases  1.0 MB / 1.00 GB (1 database)";
    assert_eq!(s.databases(&["status"]), left);
    // Each time, and the others stay.
    for _ in 0..2 {
        let out = s.sized("large", 1_200_000_000, "").output().unwrap();
        assert_eq!(out.stdout, b"");
        assert!(err(&out).contains(note), "{out:?}");
        assert_eq!(s.databases(&["status"]), left);
        s.rebuild("app", 1_000_000);
    }
}

/// A signal for Forge or Blood alone leaves the compiler jobs running, and
/// they write to the database. Until the last one ends, no collection evicts
/// it and no other build takes it.
#[test]
fn compiler_jobs_keep_the_database_of_an_interrupted_build() {
    use std::io::{BufRead, BufReader};
    use std::time::{Duration, Instant};
    if !has_clang() {
        return;
    }
    for (signal, to_forge) in [
        (libc::SIGTERM, true),
        (libc::SIGHUP, true),
        (libc::SIGKILL, false),
    ] {
        let s = Scratch::new();
        s.sized("a", 1_000_000, "").output().unwrap();
        let lock = s.locks().pop().unwrap();
        // The job of this Blood is `sleep`, which inherits the lock.
        let mut cmd = s.sized("a", 1_000_000, "sleep 60 >&2 & echo $! $$; wait");
        // SAFETY: `signal` is async-signal-safe.
        unsafe {
            cmd.pre_exec(move || {
                libc::signal(signal, libc::SIG_DFL);
                Ok(())
            });
        }
        let mut child = cmd
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        assert_eq!(lines.next().unwrap().unwrap(), "reused");
        let line = lines.next().unwrap().unwrap();
        let (job, blood) = line.split_once(' ').unwrap();
        let (job, blood): (i32, i32) = (job.parse().unwrap(), blood.parse().unwrap());
        let target = if to_forge { child.id() as i32 } else { blood };
        // SAFETY: neither was waited for: Forge waits for its Blood.
        unsafe { libc::kill(target, signal) };
        let status = child.wait().unwrap();
        let collected = s.databases(&["gc", "--all"]);
        let out = s.sized("a", 1_000_000, "").output().unwrap();
        let locks = s.locks();
        // SAFETY: the job runs for a minute, so the id is still its own.
        assert_eq!(unsafe { libc::kill(job, libc::SIGKILL) }, 0);
        assert_eq!(status.signal(), Some(signal));
        assert_eq!(
            collected,
            "removed 0 Blood databases (0 B); 1 left (1.0 MB, 1 in use)"
        );
        assert_eq!(out.stdout, b"", "in the database of the job");
        assert_eq!(locks.len(), 2);
        // The lock ends with the job.
        let file = fs::File::open(&lock).unwrap();
        let end = Instant::now() + Duration::from_secs(20);
        while file.try_lock().is_err() {
            assert!(Instant::now() < end, "still locked");
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(file);
        assert_eq!(
            s.databases(&["gc", "--all"]),
            "removed 2 Blood databases (2.0 MB); 0 left (0 B)"
        );
    }
}

/// `forge blood build && deploy` must not go on after Ctrl-C.
#[test]
fn a_signal_while_the_limit_is_applied_stops_forge() {
    if !has_clang() {
        return;
    }
    let s = Scratch::new();
    s.sized("a", 1_000_000, "").output().unwrap();
    let lock = s.locks().pop().unwrap();
    let gate = fs::File::open(s.0.join("store/blood/gc.lock")).unwrap();
    gate.lock().unwrap();
    for signal in [libc::SIGINT, libc::SIGTERM] {
        fs::write(&lock, "").unwrap();
        let mut cmd = s.sized("a", 1_000_000, "");
        // Forge keeps a signal ignored that its parent ignores, such as a
        // script that runs this in the background.
        // SAFETY: `signal` is async-signal-safe.
        unsafe {
            cmd.pre_exec(move || {
                libc::signal(signal, libc::SIG_DFL);
                Ok(())
            });
        }
        let child = cmd.spawn().unwrap();
        // Blood is done once the size is there. Forge then waits for the gate.
        while fs::metadata(&lock).unwrap().len() == 0 {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        // SAFETY: this child was not waited for.
        unsafe { libc::kill(child.id() as i32, signal) };
        let out = child.wait_with_output().unwrap();
        assert_eq!(out.status.signal(), Some(signal), "{out:?}");
    }
}

#[test]
fn native_runtime_alone_or_a_discarded_application_cannot_satisfy_strict_mode() {
    if !Command::new("clang")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        return;
    }
    let s = Scratch::new();
    s.put("runtime.c", "int main(void) { return 0; }\n");
    let header = s
        .command("clang")
        .args(["-S", "-emit-llvm", "runtime.c", "-o", "-"])
        .output()
        .unwrap();
    ok(&header);
    let header = String::from_utf8(header.stdout)
        .unwrap()
        .lines()
        .filter(|l| l.starts_with("target "))
        .collect::<Vec<_>>()
        .join("\n");
    let app =
        format!("{header}\ndefine hidden i32 @blood$counter_app.main$id() {{\n  ret i32 8\n}}\n");
    s.put("app.ll", &app);
    s.put(
        "bad.ll",
        &app.replace(
            "() {",
            r#"() "probe-stack"="inline-asm" "stack-probe-size"="512" {"#,
        ),
    );
    let out = s
        .fake(r#""$BLOOD_CC" -c -O2 -o bad.o -- bad.ll"#)
        .args(["--forge-mode=forge", "build"])
        .output()
        .unwrap();
    assert!(
        err(&out).contains("cannot compile blood$counter_app.main$id"),
        "{out:?}"
    );
    assert!(!out.status.success());
    assert!(!s.0.join("work/bad.o").exists());

    let out = s
        .fake(
            r#"
"$BLOOD_CC" -c runtime.c -o main.o
"$BLOOD_CC" -c -O2 -o bad.o -- bad.ll
echo 'main.o bad.o' > objects.rsp
"$BLOOD_CC" @objects.rsp -o automatic
"#,
        )
        .args(["--forge-explain", "build"])
        .output()
        .unwrap();
    ok(&out);
    assert!(err(&out).contains("Clang compiled (fallback)"), "{out:?}");
    assert!(err(&out).contains("stack-probe-size"), "{out:?}");
    assert!(err(&out).contains("verified 1 application"), "{out:?}");
    ok(&s.command("./automatic").output().unwrap());

    let compile = r#""$BLOOD_CC" -c -O2 -o application.o -- app.ll"#;
    for (extra, message) in [
        ("", "did not consume"),
        (compile, "did not consume"),
        (
            r#"clang -c app.ll -o native.o
echo native.o >> objects.rsp"#,
            "unverified Blood application",
        ),
    ] {
        let out = s
            .fake(&format!(
                r#"
"$BLOOD_CC" -c runtime.c -o "support file.o"
echo '"support file.o"' > objects.rsp
{extra}
"$BLOOD_CC" @objects.rsp -o bypass
"#
            ))
            .args(["--forge-mode=forge", "build"])
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(err(&out).contains(message), "{out:?}");
        assert!(!s.0.join("work/bypass").exists());
        if extra == compile {
            let bytes = fs::read(s.0.join("work/application.o")).unwrap();
            assert!(forge::read_ir_payload(&bytes).is_some());
        }
    }
}

#[test]
fn hub_discovers_only_standalone_packages() {
    let s = Scratch::new();
    s.put("forge.toml", HUB);
    let plan = || s.command(FORGE).args(["build", "--plan"]).output().unwrap();
    let out = plan();
    ok(&out);
    assert!(String::from_utf8_lossy(&out.stdout).contains("app (blood)"));
    s.put("forge.toml", &HUB.replace("package.blood", "main.blood"));
    assert!(err(&plan()).contains("package.blood"));
    s.put(
        "forge.toml",
        &HUB.replace("[targets.counter]", "exports = []\n[targets.counter]"),
    );
    assert!(err(&plan()).contains("standalone"));
}

fn digest(out: &Output) -> String {
    ok(out);
    let text = err(out);
    assert!(text.contains("at Blood's native link"), "{text}");
    text.split_once("object=")
        .unwrap()
        .1
        .split_whitespace()
        .next()
        .unwrap()
        .into()
}

#[test]
fn real_package_store_provenance_edits_and_exit_status() {
    let Some(blood) = compiler() else { return };
    let s = Scratch::new();
    let run = |args: &[&str]| {
        s.command(FORGE)
            .env("FORGE_BLOOD_BIN", &blood)
            .env("BLOOD_RELEASE_CC", "libllvm")
            .env("BLOOD_DEV_BACKEND", "arm64")
            .args(["blood", "--forge-explain"])
            .args(args)
            .output()
            .unwrap()
    };
    let build = ["--forge-mode=forge", "build", "--release", "-o", "my app"];
    ok(&s.command(&blood).args(&build[1..]).output().unwrap());
    let reference = s
        .command("./my app")
        .args(["10", "--help"])
        .output()
        .unwrap();
    assert_eq!(reference.status.code(), Some(7));
    assert_eq!(reference.stdout, b"total=20\n");
    let first = run(&build);
    let hash = digest(&first);
    assert!(err(&first).contains("Forge compiled"), "{first:?}");
    let blob = s.0.join("store/v2/blobs").join(&hash[..2]).join(&hash);
    let bytes = fs::read(&blob).unwrap();
    assert_eq!(blake3::hash(&bytes).to_hex().as_str(), hash);
    let payload = forge::read_ir_payload(&bytes).unwrap();
    let modules = c_payload::sidecars(payload).unwrap();
    assert_eq!(modules[0].0, SourceLang::Blood);
    let ir = c_payload::read_module(modules[0].1).unwrap();
    assert!(
        ir.defined_funcs()
            .any(|(_, f)| f.name.starts_with("blood$counter_"))
    );
    let actual = s
        .command("./my app")
        .args(["10", "--help"])
        .output()
        .unwrap();
    assert_eq!(
        (actual.status, actual.stdout, actual.stderr),
        (reference.status, reference.stdout, reference.stderr)
    );
    let warm = run(&build);
    assert_eq!(digest(&warm), hash);
    assert!(err(&warm).contains("Forge retained"));
    let dev = run(&["--forge-mode=forge", "run", "--dev", "--", "10"]);
    assert_ne!(digest(&dev), hash);
    assert_eq!(dev.stdout, b"total=20\n");
    let cache = run(&["--forge-mode=cache", "build", "--release", "-o", "other"]);
    assert_ne!(digest(&cache), hash);
    assert!(err(&cache).contains("Clang compiled"));
    let cached = run(&["--forge-mode=cache", "build", "--release", "-o", "other"]);
    assert_eq!(digest(&cached), digest(&cache));
    assert!(err(&cached).contains("Clang retained"));
    let bare = run(&[
        "--forge-mode=forge",
        "--forge-no-embed-ir",
        "build",
        "--release",
        "-o",
        "other",
    ]);
    let other = digest(&bare);
    assert_ne!(other, hash);
    let bare = fs::read(s.0.join("store/v2/blobs").join(&other[..2]).join(&other)).unwrap();
    assert!(forge::read_ir_payload(&bare).is_none());
    s.put("math.blood", &MATH.replace("== 0", "== 1"));
    assert_ne!(digest(&run(&build)), hash);
    let status = run(&[
        "--forge-mode=forge",
        "run",
        "--release",
        "--",
        "10",
        "--help",
        "--forge-mode=off",
    ]);
    assert_eq!(status.status.code(), Some(7), "{status:?}");
    assert_eq!(status.stdout, b"total=25\n");
    assert!(err(&status).contains("verified"));
    s.put("math.blood", "namespace calc\npub fn even_sum(\n");
    let bad = run(&build);
    assert!(!bad.status.success());
    assert!(!err(&bad).contains("verified"));
}

#[test]
fn real_script_cache_and_hub() {
    let Some(blood) = compiler() else { return };
    let s = Scratch::new();
    s.put("s p.blood", "pub fn main() -> u8 { 0u8 }\n");
    let args = ["run", "--release", "s p.blood"];
    ok(&s.command(&blood).args(args).output().unwrap());
    let forge = || {
        let mut cmd = s.command(FORGE);
        cmd.env("FORGE_BLOOD_BIN", &blood);
        cmd
    };
    let script = || {
        forge()
            .args(["blood", "--forge-explain"])
            .args(args)
            .output()
            .unwrap()
    };
    let first = script();
    let second = script();
    assert_eq!(digest(&first), digest(&second));
    assert!(err(&second).contains("Forge store hit"));
    s.put("forge.toml", HUB);
    let out = forge()
        .args([
            "run",
            "--release",
            "-j2",
            "--explain-misses",
            "--",
            "10",
            "x",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(7), "{out:?}");
    assert!(err(&out).contains("verified"));
    assert_eq!(out.stdout, b"total=20\n");
    let target = fs::read_dir(s.0.join("work/target/forge"))
        .unwrap()
        .flatten()
        .find(|e| e.path().is_dir())
        .unwrap()
        .path();
    let bin = target.join("release/counter/bin");
    let link: serde_json::Value =
        serde_json::from_slice(&fs::read(bin.join("link.json")).unwrap()).unwrap();
    assert_eq!(link["arguments"][0], "blood");
    assert_eq!(
        link["blood_image"],
        blake3::hash(&fs::read(bin.join("counter")).unwrap())
            .to_hex()
            .as_str()
    );
    assert!(
        link["blood_package"]
            .as_str()
            .unwrap()
            .ends_with("package.blood")
    );
    ok(&forge().arg("clean").output().unwrap());
}

#[test]
fn real_package_verifies_each_application_shard_again_on_a_hit() {
    use std::collections::BTreeSet;
    use std::fmt::Write as _;

    let Some(blood) = compiler() else { return };
    let s = Scratch::new();
    // Exceed the single-shard release limit of 256 units. Keep
    // every function reachable with a dynamic starting value.
    let mut main = String::from(
        "namespace app\npub fn main() -> u8 needs { std.sys.Env, std.sys.Stdio } fails { std.sys.IoError } {\n    let total: u64 = std.os.args().len()\n",
    );
    for module in 0..16 {
        let mut source = format!("namespace ops{module}\n");
        for step in 0..18 {
            let n = 18 * module + step;
            writeln!(
                source,
                "pub fn step{step}(x: u64) -> u64 {{ if x == {n} {{ x + 1 }} else {{ x }} }}"
            )
            .unwrap();
            writeln!(main, "    total = ops{module}.step{step}(total)").unwrap();
        }
        s.put(&format!("ops{module}.blood"), &source);
    }
    main.push_str("    std.sys.Stdio.write_out(\"total=$total\\n\")?\n    0\n}\n");
    s.put("main.blood", &main);
    let build = |action: &str| {
        let out = s
            .command(FORGE)
            .env("FORGE_BLOOD_BIN", &blood)
            .args([
                "blood",
                "--forge-explain",
                "build",
                "--release",
                "-o",
                "wide",
            ])
            .output()
            .unwrap();
        ok(&out);
        let text = err(&out);
        let hashes: BTreeSet<_> = text
            .lines()
            .filter(|l| l.contains(action))
            .filter_map(|line| line.split_once("object=").map(|(_, hash)| hash.to_owned()))
            .collect();
        assert!(hashes.len() > 1, "{text}");
        assert!(
            text.contains(&format!("verified {} application object", hashes.len())),
            "{text}"
        );
        let app = s.command("./wide").output().unwrap();
        ok(&app);
        assert_eq!(app.stdout, b"total=288\n");
        hashes
    };
    assert_eq!(build("Forge compiled"), build("Forge retained"));
}

#[test]
fn strict_refuses_native_comptime_and_dev_pgo_before_build() {
    let s = Scratch::new();
    for key in [
        "BLOOD_PGO_USE",
        "BLOOD_PGO_GENERATE",
        "BLOOD_COMPTIME_NATIVE",
        "BLOOD_COMPTIME_DIFF",
    ] {
        let out = s
            .fake("exit 66")
            .arg("--forge-mode=forge")
            .env(key, "1")
            .args([
                "build",
                if key.starts_with("BLOOD_PGO_") {
                    "--dev"
                } else {
                    "--release"
                },
            ])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "{out:?}");
        assert!(err(&out).contains(key), "{out:?}");
    }
    for mode in ["--forge-mode=off", "--forge-mode=cache"] {
        let out = s
            .fake(r#"test "$BLOOD_PGO_USE" = /missing && test -z "${__FORGE_BLOOD_UNDER+x}" && exit 66"#)
            .env("BLOOD_PGO_USE", "/missing")
            .args([mode, "build", "--release"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(66));
    }
    let out = s
        .fake("exit 66")
        .arg("--forge-mode=forge")
        .env("BLOOD_PGO_GENERATE", " Off ")
        .env("BLOOD_PGO_USE", "0")
        .arg("build")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(66));
    let out = s
        .fake("exit 66")
        .arg("--forge-mode=forge")
        .env("BLOOD_PGO_GENERATE", "1")
        .args(["build", "--pgo=off"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(66));
}

#[test]
fn real_structured_concurrency() {
    let Some(blood) = compiler() else { return };
    let s = Scratch::new();
    s.put(
        "tasks.blood",
        r#"
fn work(n: u64) -> u64 needs { std.tasks.Tasks } {
    let a = scope {
        let t = fork { n * 2 }
        t.join_ok()
    }
    let b = race { n * 2, n * 2 }
    let c = try { with_timeout(std.time.seconds(10)) { n * 2 } } catch { std.tasks.Timeout => 0u64 }
    a + b + c
}
pub fn main() -> u8 needs { std.sys.Env, std.sys.Stdio } fails { std.sys.IoError } {
    let n = std.os.args().len()
    let r = provide { std.tasks.PoolTasks } { work(n + 5) }
    std.sys.Stdio.write_out("r=$r\n")?
    0
}
"#,
    );
    for mode in ["--dev", "--release"] {
        let args = ["run", mode, "tasks.blood"];
        let stock = s.command(&blood).args(args).output().unwrap();
        ok(&stock);
        assert_eq!(stock.stdout, b"r=30\n");
        let out = s
            .command(FORGE)
            .env("FORGE_BLOOD_BIN", &blood)
            .args(["blood", "--forge-mode=forge", "--forge-explain"])
            .args(args)
            .output()
            .unwrap();
        digest(&out);
        assert!(err(&out).contains("Forge compiled"), "{out:?}");
        assert_eq!(out.stdout, stock.stdout);
    }
}

#[test]
fn real_slot_and_frozen_keep_workspace_launchers_private() {
    let Some(blood) = compiler() else { return };
    if blood::read_only(&blood) == Some("--frozen") {
        return;
    }
    let s = Scratch::new();
    for flag in ["--slot=counter", "--frozen"] {
        let args = ["run", "--release", flag, "--", "10"];
        let stock = s.command(&blood).args(args).output().unwrap();
        ok(&stock);
        let ours = s
            .command(FORGE)
            .env("FORGE_BLOOD_BIN", &blood)
            .args(["blood", "--forge-mode=forge", "--forge-explain"])
            .args(args)
            .output()
            .unwrap();
        digest(&ours);
        assert_eq!(ours.stdout, stock.stdout);
        assert_eq!(ours.status, stock.status);
    }
    let check = s
        .command(&blood)
        .args(["check", "--slot", "counter"])
        .output()
        .unwrap();
    ok(&check);
    for name in ["counter", "missing"] {
        let args = [
            "--slot",
            name,
            "build",
            "--release",
            "--read-only-store",
            "-o",
            "app",
        ];
        let stock = s.command(&blood).args(args).output().unwrap();
        let ours = s
            .command(FORGE)
            .env("FORGE_BLOOD_BIN", &blood)
            .args(["blood", "--forge-mode=forge"])
            .args(args)
            .output()
            .unwrap();
        assert_eq!(stock.status.success(), name == "counter", "{stock:?}");
        assert_eq!(ours, stock);
    }
}

#[test]
fn real_offline_builds_and_runs_use_forge() {
    let Some(blood) = compiler() else { return };
    let s = Scratch::new();
    // Blood 0.0.25 and older do not have the option.
    let stock = s
        .command(&blood)
        .args(["build", "--release", "--offline", "-o", "stock"])
        .output()
        .unwrap();
    if !stock.status.success() {
        assert!(err(&stock).contains("unknown flag '--offline'"), "{stock:?}");
        return;
    }
    for mode in [&["--forge-explain"][..], &["--forge-mode=forge", "--forge-explain"]] {
        for args in [
            &["build", "--release", "--offline", "-o", "app"][..],
            &["run", "--release", "--offline", "--", "10"],
        ] {
            let out = s
                .command(FORGE)
                .env("FORGE_BLOOD_BIN", &blood)
                .arg("blood")
                .args(mode)
                .args(args)
                .output()
                .unwrap();
            digest(&out);
            assert!(!err(&out).contains("Blood runs alone"), "{out:?}");
            if args[0] == "run" {
                assert_eq!(out.stdout, b"total=20\n");
            }
        }
    }
    let run = s.command(s.0.join("work/app")).arg("10").output().unwrap();
    ok(&run);
    assert_eq!(run.stdout, b"total=20\n");
}

#[test]
fn offline_reaches_blood_and_its_refusal_is_final() {
    let s = Scratch::new();
    for mode in [None, Some("--forge-mode=forge")] {
        for args in [
            &["build", "--release", "--offline", "-o", "app"][..],
            &["run", "--offline", "--", "--offline"],
        ] {
            // The dependency check is Blood's. Forge neither drops the switch
            // nor tries again without it.
            let out = s
                .fake(
                    r#"test -n "$__FORGE_BLOOD_UNDER"; printf '%s\n' "$*" >> "$HOME/calls"
echo 'missing dependency' >&2; exit 1"#,
                )
                .args(mode)
                .args(args)
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(1), "{out:?}");
            assert!(err(&out).contains("missing dependency"), "{out:?}");
            let calls = s.0.join("home/calls");
            let seen = fs::read_to_string(&calls).unwrap();
            assert_eq!(seen.lines().count(), 1, "{seen}");
            assert!(seen.trim_end().ends_with(&args.join(" ")), "{seen}");
            fs::remove_file(calls).unwrap();
        }
    }
}

/// Some systems mount the directory for temporary files with `noexec`. This
/// needs one that is at hand and does nothing elsewhere.
#[cfg(target_os = "linux")]
#[test]
fn real_builds_without_a_state_accept_a_noexec_tmpdir() {
    let Some(blood) = compiler() else { return };
    let noexec = |root: &str| {
        let dir = PathBuf::from(format!("{root}/forge-blood-{}", std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&dir).ok()?;
        let dir = Scratch(dir);
        let probe = dir.0.join("probe");
        common::write_executable(&probe, "#!/bin/sh\n");
        let run = Command::new(&probe).status();
        run.is_err_and(|e| e.kind() == std::io::ErrorKind::PermissionDenied)
            .then_some(dir)
    };
    let Some(tmp) = ["/dev/shm", "/run/lock"].into_iter().find_map(noexec) else {
        return;
    };
    let s = Scratch::new();
    ok(&s.command(&blood).arg("check").output().unwrap());
    let args = ["blood", "--forge-mode=forge", "--forge-explain", "build"];
    let out = s
        .command(FORGE)
        .env("FORGE_BLOOD_BIN", &blood)
        .env("TMPDIR", &tmp.0)
        .args(args)
        .args(["--release", "--frozen", "-o", "app"])
        .output()
        .unwrap();
    digest(&out);
    let app = s.0.join("work/app");
    let run = s.command(&app).arg("10").output().unwrap();
    ok(&run);
    assert_eq!(run.stdout, b"total=20\n");
}

#[test]
fn real_generic_specializations_follow_their_sources() {
    let Some(blood) = compiler() else { return };
    let s = Scratch::new();
    let source = r#"namespace app
pub fn twice<T>(x: T, f: T -> T from { f }) -> T { f(f(x)) }
pub fn main() -> u8 needs { std.sys.Stdio } fails { std.sys.IoError } {
    let a = twice(2u64) { x => x * 3 }
    let b = twice(7u32) { x => x + 5 }
    std.sys.Stdio.write_out("$a $b\n")?
    0
}
"#;
    let build = || {
        s.command(FORGE)
            .env("FORGE_BLOOD_BIN", &blood)
            .args([
                "blood",
                "--forge-mode=forge",
                "--forge-explain",
                "build",
                "--release",
                "-o",
                "ours",
            ])
            .output()
            .unwrap()
    };
    let mut versions = Vec::new();
    for (factor, text) in [(3, "18 17\n"), (4, "32 17\n"), (3, "18 17\n")] {
        s.put(
            "main.blood",
            &source.replace("x * 3", &format!("x * {factor}")),
        );
        ok(&s
            .command(&blood)
            .args(["build", "--release", "-o", "stock"])
            .output()
            .unwrap());
        let first = digest(&build());
        assert_eq!(digest(&build()), first);
        versions.push(first);
        let stock = s.command("./stock").output().unwrap();
        ok(&stock);
        assert_eq!(stock.stdout, text.as_bytes());
        assert_eq!(s.command("./ours").output().unwrap(), stock);
    }
    assert_ne!(versions[0], versions[1]);
    assert_eq!(versions[0], versions[2]);
}

#[test]
fn real_read_only_store_uses_accepted_head_and_reverifies_warm_links() {
    let Some(blood) = compiler() else { return };
    let s = Scratch::new();
    let read_only = blood::read_only(&blood).unwrap();
    let args = ["build", "app.main", "--release", read_only, "-o", "frozen"];
    let build = || {
        s.command(FORGE)
            .env("FORGE_BLOOD_BIN", &blood)
            .args(["blood", "--forge-explain"])
            .args(args)
            .output()
            .unwrap()
    };
    let missing = s.command(&blood).args(args).output().unwrap();
    let ours = build();
    assert!(!missing.status.success(), "{missing:?}");
    assert_eq!(ours, missing);
    ok(&s.command(&blood).arg("check").output().unwrap());
    ok(&s.command(&blood).args(args).output().unwrap());
    let first = digest(&build());
    let warm = build();
    assert_eq!(digest(&warm), first);
    assert!(err(&warm).contains("Forge store hit"));
    let run = || {
        s.command(FORGE)
            .env("FORGE_BLOOD_BIN", &blood)
            .args([
                "blood",
                "--forge-explain",
                read_only,
                "run",
                "--release",
                "--",
                "10",
            ])
            .output()
            .unwrap()
    };
    let result = run();
    assert_eq!(digest(&result), first);
    assert_eq!(result.stdout, b"total=20\n");
    s.put("math.blood", &MATH.replace("== 0", "== 1"));
    let stale = build();
    assert!(!run().status.success());
    assert!(
        !stale.status.success() && !err(&stale).contains("verified"),
        "{stale:?}"
    );
    assert!(
        !s.command(&blood)
            .args(args)
            .output()
            .unwrap()
            .status
            .success()
    );
    ok(&s.command(&blood).arg("check").output().unwrap());
    assert_ne!(digest(&build()), first);
}

#[test]
fn run_does_not_record_caller_values() {
    let s = Scratch::new();
    let marker = "private-value-$(touch unexpected)";
    for mode in ["forge", "cache"] {
        let out = s
            .fake(r#"cat "$TMPDIR/config.json"; exit 42"#)
            .env("BLOOD_OBJ_CACHE", marker)
            .env("APP_CONFIG", marker)
            .arg(format!("--forge-mode={mode}"))
            .args(["--forge-explain", "run", "--release"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(42));
        let config = String::from_utf8(out.stdout).unwrap();
        let encoded = serde_json::to_string(marker.as_bytes()).unwrap();
        assert!(config.contains("BLOOD_OBJ_CACHE"));
        for text in [&config, &String::from_utf8(out.stderr).unwrap()] {
            assert!(!text.contains(marker) && !text.contains(&encoded));
        }
        assert!(!s.0.join("work/unexpected").exists());
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn check_run_environment(s: &Scratch, blood: &std::path::Path, key: &str, value: &OsStr) {
    // Exercise both intercepted modes even if one of them fails.
    let results = ["stock", "off", "forge", "cache"].map(|mode| {
        let mut cmd = if mode == "stock" {
            s.command(blood)
        } else {
            let mut cmd = s.command(FORGE);
            cmd.env("FORGE_BLOOD_BIN", blood)
                .arg("blood")
                .arg(format!("--forge-mode={mode}"));
            cmd
        };
        let out = cmd
            .env(key, value)
            .env("BLOOD_PROFILE_CUSTOM", "filtered")
            .args(["run", "--release", "--", "two words", "", "--help"])
            .output()
            .unwrap();
        (mode, out)
    });
    for (_, out) in &results {
        assert_eq!(out.status.code(), Some(7), "{results:?}");
        assert_eq!(out.stdout, b"ok\n", "{results:?}");
        assert_eq!(out.stderr, results[0].1.stderr, "{results:?}");
    }
}

#[test]
#[cfg(target_os = "linux")]
fn real_run_environment_dotted_name() {
    let Some(blood) = compiler() else { return };
    let s = Scratch::new();
    s.put("main.blood", r#"namespace app
pub fn main() -> u8 needs { std.sys.Env, std.sys.Stdio } fails { std.sys.IoError } {
    if (std.sys.Env.var("app.config") ?? "") != "prod" { return 1 }
    if std.sys.Env.var("BLOOD_PROFILE_CUSTOM") is .Some { return 2 }
    let args = std.os.args()
    if args.len() != 3 || args[0] != "two words" || args[1] != "" || args[2] != "--help" { return 3 }
    std.sys.Stdio.write_out("ok\n")?
    7
}
"#);
    check_run_environment(&s, &blood, "app.config", OsStr::new("prod"));
}

#[test]
#[cfg(target_os = "macos")]
fn real_run_environment_dyld_library_path() {
    let Some(blood) = compiler() else { return };
    let s = Scratch::new();
    let lib = s.0.join("work/lib");
    fs::create_dir(&lib).unwrap();
    s.put("probe.c", "int forge_probe(void) { return 42; }\n");
    // A bare install name requires dyld to find the library at run time.
    ok(&s
        .command("clang")
        .args([
            "-dynamiclib",
            "-mmacosx-version-min=11.0",
            "probe.c",
            "-install_name",
            "libforge_probe.dylib",
            "-o",
            "lib/libforge_probe.dylib",
        ])
        .output()
        .unwrap());
    s.put(
        "package.blood",
        r#"Package {
    name: "counter"
    entry: "app.main"
    ffi: Ffi {
        symbols: ["forge_probe"]
        macos: Link { libs: ["forge_probe"], lib_dirs: ["lib"] }
    }
}
"#,
    );
    s.put("main.blood", r#"namespace app
pub extern service Probe { fn value() -> i32 = "forge_probe" }
pub fn main() -> u8 needs { std.sys.Env, std.sys.Stdio } fails { std.sys.IoError } {
    provide { Probe } {
        if Probe.value() != 42i32 { return 1 }
    }
    if std.sys.Env.var("BLOOD_PROFILE_CUSTOM") is .Some { return 2 }
    let args = std.os.args()
    if args.len() != 3 || args[0] != "two words" || args[1] != "" || args[2] != "--help" { return 3 }
    std.sys.Stdio.write_out("ok\n")?
    7
}
"#);
    check_run_environment(&s, &blood, "DYLD_LIBRARY_PATH", lib.as_os_str());
}

#[test]
fn real_run_restores_environment_for_nested_commands() {
    let Some(blood) = compiler() else { return };
    let s = Scratch::new();
    s.put(
        "nested.blood",
        r#"
pub fn main() -> u8 needs { std.sys.Process, std.sys.Stdio } fails { std.sys.IoError } {
    let cmd = std.sys.command("/bin/sh")
    std.sys.arg(mut cmd, "probe.sh")
    let result = std.sys.Process.run_status(cmd)?
    std.sys.Stdio.write_out(result.stdout)?
    0
}
"#,
    );
    s.put(
        "probe.sh",
        r#"set -eu
test "${__FORGE_BLOOD_UNDER-unset}" = unset
if env | grep -q '^__FORGE_BLOOD_'; then exit 1; fi
test "${BLOOD_CC-unset}" = unset
test "$BLOOD_OBJ_CACHE" = "$ORIGINAL_OBJ_CACHE"
test "$TMPDIR" = "$ORIGINAL_TMPDIR"
test "${BLOOD_LTO-unset}" = unset
test "${BLOOD_DIRECT_LD-unset}" = unset
test "${BLOOD_DEV_CC-unset}" = unset
test "${BLOOD_DEV_BACKEND-unset}" = unset
test "${BLOOD_RELEASE_CC-unset}" = unset
"$FORGE_BLOOD_BIN" build --dev -o inner >/dev/null
"$FORGE_EXE" blood build --dev -o inner-forge >/dev/null
./inner
./inner-forge
"#,
    );
    // Keep the script outside the package compiled by the nested commands.
    fs::rename(s.0.join("work/nested.blood"), s.0.join("nested.blood")).unwrap();
    for mode in ["forge", "off", "cache"] {
        let out = s
            .command(FORGE)
            .env("FORGE_BLOOD_BIN", &blood)
            .env("FORGE_EXE", FORGE)
            .env("BLOOD_OBJ_CACHE", s.0.join("objects"))
            .env("ORIGINAL_OBJ_CACHE", s.0.join("objects"))
            .env("ORIGINAL_TMPDIR", s.0.join("tmp"))
            .arg("blood")
            .arg(format!("--forge-mode={mode}"))
            .args(["run", "--dev", "../nested.blood"])
            .output()
            .unwrap();
        ok(&out);
        assert_eq!(out.stdout, b"total=20\ntotal=20\n", "{mode}: {out:?}");
    }
}

#[test]
#[cfg(target_os = "linux")]
fn linux_release_preserves_blood_linker_selection() {
    let Some(blood) = compiler() else { return };
    let s = Scratch::new();
    let cc = s.0.join("log-clang");
    common::write_executable(
        &cc,
        r#"#!/bin/sh
case "$1" in
  @*) printf '%s\n' "$@" > "$LINK_LOG" ;;
esac
exec clang "$@"
"#,
    );
    let link = |forge: bool| {
        let log = s.0.join(if forge { "forge.flags" } else { "stock.flags" });
        let mut cmd = if forge {
            let mut cmd = s.command(FORGE);
            cmd.env("FORGE_BLOOD_BIN", &blood)
                .args(["blood", "--forge-explain"]);
            cmd
        } else {
            s.command(&blood)
        };
        let out = cmd
            .env("LINK_LOG", &log)
            .env("BLOOD_CC", &cc)
            .env("BLOOD_DIRECT_LD", "0")
            .env("BLOOD_LTO", "off")
            .env("BLOOD_RELEASE_CC", "clang")
            .args(["build", "--release", "-o", "app"])
            .output()
            .unwrap();
        ok(&out);
        if forge {
            digest(&out);
        }
        fs::read_to_string(log)
            .unwrap()
            .lines()
            .filter(|f| {
                f.starts_with("-fuse-ld=") || f.starts_with("--ld-path=") || f.contains("--icf=")
            })
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    let stock = link(false);
    eprintln!("Blood link selection: {stock:?}");
    assert_eq!(stock, link(true));
}

/// Build `source` with both compilers in both modes. Forge's cold and warm
/// builds must verify the same object, and the programs must agree on `args`.
fn matches_stock(package: &str, source: &str, args: &[&str]) {
    matches_stock_for(None, package, source, args);
}

/// The same with `BLOOD_CPU` set to `cpu`.
fn matches_stock_for(cpu: Option<&str>, package: &str, source: &str, args: &[&str]) {
    let Some(blood) = compiler() else { return };
    let s = Scratch::new();
    s.put("package.blood", package);
    s.put("main.blood", source);
    let command = |program: &OsStr| {
        let mut c = s.command(program);
        if let Some(cpu) = cpu {
            c.env("BLOOD_CPU", cpu);
        }
        c
    };
    for mode in ["--dev", "--release"] {
        ok(&command(blood.as_ref())
            .args(["build", mode, "-o", "stock"])
            .output()
            .unwrap());
        let build = || {
            command(FORGE.as_ref())
                .env("FORGE_BLOOD_BIN", &blood)
                .args(["blood", "--forge-explain", "build", mode, "-o", "forge"])
                .output()
                .unwrap()
        };
        let cold = build();
        let warm = build();
        assert_eq!(digest(&cold), digest(&warm));
        assert!(err(&cold).contains("Forge compiled") && err(&warm).contains("Forge retained"));
        for arg in args {
            let stock = s.command("./stock").arg(arg).output().unwrap();
            ok(&stock);
            let forge = s.command("./forge").arg(arg).output().unwrap();
            assert_eq!(forge, stock, "{mode} {arg}");
        }
    }
}

#[test]
fn real_volatile_zero_subslice() {
    matches_stock(
        include_str!("blood/package.blood"),
        include_str!("blood-wipe.blood"),
        &["0", "1", "32", "255", "256", "257", "4096"],
    );
}

/// Results in three registers cross objects of both compilers here, and the
/// table lookup is an AVX2 intrinsic where the target has it.
#[test]
fn real_three_register_results_and_vectors() {
    matches_stock(
        r#"Package { name: "app", entry: "app.main", ffi: Ffi {} }"#,
        include_str!("blood-registers.blood"),
        &["0", "3", "200"],
    );
}

/// Blood gives a processor by name, the host's with a list of features, and
/// a feature as an option of Clang.
#[test]
#[cfg(target_arch = "x86_64")]
fn real_processor_settings() {
    for cpu in ["generic", "haswell", "native", "-mno-avx2"] {
        matches_stock_for(
            Some(cpu),
            r#"Package { name: "app", entry: "app.main", ffi: Ffi {} }"#,
            include_str!("blood-registers.blood"),
            &["3", "200"],
        );
    }
}

#[test]
fn real_large_union_uses_aggregate_zero_initializer() {
    matches_stock(
        r#"Package { name: "wide", entry: "wide.main", ffi: Ffi {} }"#,
        include_str!("blood-union.blood"),
        &["0", "7", "255"],
    );
}

#[test]
fn strict_pgo_rejects_bad_requests_before_driver() {
    let s = Scratch::new();
    for args in [
        &["build", "--pgo=bad"][..],
        &["build", "--pgo", "use="],
        &["build", "--pgo", "generate="],
        &["build", "--pgo", "generate", "--pgo", "off"],
        &["build", "--dev", "--pgo", "generate"],
        &["run", "--release", "--pgo", "off"],
    ] {
        let out = s
            .fake("exit 66")
            .arg("--forge-mode=forge")
            .args(args)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "{args:?} {out:?}");
        assert!(err(&out).contains("--pgo"));
    }
    s.put("bad.fprof", "junk");
    for path in ["missing", "bad.fprof"] {
        let out = s
            .fake("exit 66")
            .arg("--forge-mode=forge")
            .env("BLOOD_PGO_USE", path)
            .args(["build", "--release"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        assert!(err(&out).contains("PGO"), "{out:?}");
    }
}

#[test]
fn real_pgo_counters_match_and_change_the_cache_key() {
    let Some(blood) = compiler() else { return };
    let s = Scratch::new();
    let command = || {
        let mut c = s.command(FORGE);
        c.env("FORGE_BLOOD_BIN", &blood)
            .args(["blood", "--forge-mode=forge", "--forge-explain"]);
        c
    };
    let build = |mode: &str| {
        command()
            .args(["build", "--release", "--pgo", mode, "-o", "counter"])
            .output()
            .unwrap()
    };
    let plain = digest(&build("off"));
    let generated = build("generate=training data");
    let instrumented = digest(&generated);
    assert_ne!(instrumented, plain);
    assert!(
        err(&generated).contains("PGO instrumented"),
        "{generated:?}"
    );
    let train = |input: &str| {
        let out = s.command("./counter").arg(input).output().unwrap();
        ok(&out);
        let path = s.0.join("work/training data");
        let p = forge::ir::pgo::PgoProfile::load(&path).unwrap();
        assert!(
            p.iter()
                .any(|e| e.name.contains("blood$counter_") && e.counters.iter().any(|&v| v > 0))
        );
        fs::write(s.0.join("work/merged.fprof"), p.write_bytes()).unwrap();
    };
    train("10");
    let use_profile = || {
        command()
            .env("BLOOD_PGO_USE", "merged.fprof")
            .env("BLOOD_PGO_GENERATE", "1")
            .args(["build", "--release", "-o", "optimized"])
            .output()
            .unwrap()
    };
    let used = use_profile();
    let first = digest(&used);
    assert_ne!(first, instrumented);
    assert!(
        err(&used).contains("PGO matched") && err(&used).contains(" hot,"),
        "{used:?}"
    );
    let warm = command()
        .args([
            "build",
            "--release",
            "--pgo=use=merged.fprof",
            "-o",
            "optimized",
        ])
        .output()
        .unwrap();
    assert_eq!(digest(&warm), first);
    assert!(err(&warm).contains("Forge store hit"));
    train("1000");
    let changed = use_profile();
    digest(&changed);
    assert!(
        err(&changed).contains("Forge compiled") && err(&changed).contains("PGO matched"),
        "{changed:?}"
    );
    let key = |o: &Output| {
        err(o)
            .split_once("profile=")
            .unwrap()
            .1
            .split_whitespace()
            .next()
            .unwrap()
            .to_owned()
    };
    assert_ne!(key(&changed), key(&used));
    let out = s.command("./optimized").arg("10").output().unwrap();
    ok(&out);
    assert_eq!(out.stdout, b"total=20\n");
    // A valid profile from an earlier source revision must not silently
    // become an unprofiled cache entry when functions no longer match.
    s.put(
        "math.blood",
        &MATH.replace("\r\n", "\n").replace("    total\n", "    if n > 10 { 0 } else { total }\n"),
    );
    let stale = use_profile();
    assert!(
        !stale.status.success() && err(&stale).contains("PGO matched"),
        "{stale:?}"
    );
    s.put("math.blood", MATH);
    s.put("training data/corrupt.fprof", "junk");
    assert!(!build("use=training data").status.success());
    s.put("merged.fprof", "broken");
    assert!(!use_profile().status.success());
    let off = command()
        .env("BLOOD_PGO_USE", "missing")
        .args(["build", "--release", "--pgo=off", "-o", "counter"])
        .output()
        .unwrap();
    assert_eq!(digest(&off), plain);
}

#[test]
fn default_preserves_blood_commands_and_outputs_outside_the_executable_path() {
    let s = Scratch::new();
    for args in [
        &["test", "--list"][..],
        &["load", "--stage-only", "dir"],
        &["update", "--offline"],
        &["daemon", "status"],
        &["bench", "-k", "arg"],
        &["profile", "--asm"],
        &["--db", "test", "build", "--release"],
        &["--store-branch", "run", "build"],
        &["build", "--emit", "ir", "-o", "one file"],
        &["build", "--target=wasm32-wasi"],
        &["build", "--asan"],
        &["build", "--self-profile"],
        &["--self-profile-trace", "trace.json", "build"],
        &["build", "--lto", "thin"],
        &["build", "--pgo", "generate=profiles"],
        &["run", "--symbols", "--", "--forge-explain", ""],
    ] {
        let out = s
            .fake(r#"test -z "${__FORGE_BLOOD_UNDER+x}"; printf '%s\n' "$@"; echo marker >&2; exit 42"#)
            .args(args)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(42), "{args:?} {out:?}");
        assert_eq!(out.stdout, format!("{}\n", args.join("\n")).as_bytes());
        assert_eq!(out.stderr, b"marker\n");
    }
}

#[test]
fn default_honors_native_build_overrides() {
    let s = Scratch::new();
    for key in [
        "BLOOD_COMPTIME_NATIVE",
        "BLOOD_COMPTIME_DIFF",
        "BLOOD_PGO_GENERATE",
        "BLOOD_LTO",
        "BLOOD_OBJ_CACHE",
        "BLOOD_DIRECT_LD",
        "BLOOD_DAEMON",
        "BLOOD_DEV_CC",
        "BLOOD_DEV_BACKEND",
        "BLOOD_RELEASE_CC",
    ] {
        let out = s
            .fake(r#"test -z "${__FORGE_BLOOD_UNDER+x}"; exit 42"#)
            .env(key, "1")
            .args(["build", "--release"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(42), "{key} {out:?}");
    }
}

#[test]
fn staticlib_strict_refusals_and_missing_output_checks() {
    let s = Scratch::new();
    for args in [
        &["--forge-mode=forge", "build", "--emit", "staticlib"][..],
        &[
            "--forge-mode=forge",
            "build",
            "--emit",
            "staticlib",
            "--pgo=generate",
            "-o",
            "liba.a",
        ],
        &[
            "--forge-mode=forge",
            "build",
            "--rt-prefix",
            "liba_rt",
            "-o",
            "app",
        ],
        &[
            "--forge-mode=forge",
            "run",
            "--emit",
            "staticlib",
            "-o",
            "liba.a",
        ],
    ] {
        let out = s.fake("exit 0").args(args).output().unwrap();
        assert_eq!(out.status.code(), Some(2), "{args:?} {out:?}");
    }
    // A driver exiting 0 without producing an archive or without verified
    // application objects must fail in strict mode.
    let out = s
        .fake("exit 0")
        .args([
            "--forge-mode=forge",
            "build",
            "--release",
            "--emit",
            "staticlib",
            "-o",
            "missing.a",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    assert!(err(&out).contains("missing"), "{out:?}");

    let out = s
        .fake("printf 'not an archive' > bad.a")
        .args([
            "--forge-mode=forge",
            "build",
            "--release",
            "--emit",
            "staticlib",
            "-o",
            "bad.a",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    assert!(err(&out).contains("not a valid non-thin archive"), "{out:?}");
}

#[test]
fn staticlib_partial_rebuild_keeps_the_unchanged_application_object() {
    let Some(blood) = compiler() else { return };
    if !has_clang() || cfg!(all(target_os = "macos", not(target_arch = "aarch64"))) {
        return;
    }
    for prefixed in [false, true] {
        let s = Scratch::new();
        let package = s.0.join("lib");
        fs::create_dir(&package).unwrap();
        fs::write(
            package.join("package.blood"),
            r#"Package { name: "pair", ffi: Ffi { symbols: ["left", "right"] } }"#,
        )
        .unwrap();
        let source = |name: &str, mask: u32| {
            fs::write(
                package.join(format!("{name}.blood")),
                format!("namespace pair\n@export(\"{name}\")\npub fn {name}(x: u32) -> u32 {{ x ^ {mask}u32 }}\n"),
            )
            .unwrap();
        };
        source("left", 1);
        source("right", 2);
        // Dev puts these exports in separate shards. Release coalesces them.
        let build = || {
            let mut cmd = s.command(FORGE);
            cmd.current_dir(&package)
                .env("FORGE_BLOOD_BIN", &blood)
                .args([
                    "blood",
                    "--forge-mode=forge",
                    "--forge-explain",
                    "build",
                    "pair",
                    "--dev",
                    "--emit",
                    "staticlib",
                    "-o",
                    "pair.a",
                ]);
            if prefixed {
                cmd.args(["--rt-prefix", "pair_rt"]);
            }
            let out = cmd.output().unwrap();
            ok(&out);
            let log = err(&out);
            assert!(log.contains("verified 2 application object(s)"), "{log}");
            log
        };
        let cold = build();
        let bytes = fs::read(package.join("pair.a")).unwrap();
        source("left", 3);
        let edited = build();
        assert_ne!(bytes, fs::read(package.join("pair.a")).unwrap());
        let retained = |log: &str| {
            log.lines()
                .filter(|line| line.contains(" retained ") && line.contains(" object="))
                .count()
        };
        assert_eq!(retained(&edited), 1, "{edited}");
        let warm = build();
        assert_eq!(retained(&warm), 2, "{warm}");
        let digest = |log: &str, name: &str| {
            log.lines()
                .find(|line| line.contains(name) && line.contains(" object="))
                .unwrap_or_else(|| panic!("{log}"))
                .split_once(" object=")
                .unwrap()
                .1
                .to_owned()
        };
        assert_ne!(digest(&cold, ".left$"), digest(&edited, ".left$"));
        assert_eq!(digest(&cold, ".right$"), digest(&edited, ".right$"));
        for symbol in [".left$", ".right$"] {
            assert_eq!(digest(&edited, symbol), digest(&warm, symbol));
        }
    }
}

#[test]
fn staticlib_builds_with_forge_pic_tls_warm_reuse_and_multi_prefix() {
    let Some(blood) = compiler() else { return };
    if !has_clang() {
        return;
    }
    // Blood --emit staticlib on Linux ELF and arm64 macOS.
    if cfg!(all(target_os = "macos", not(target_arch = "aarch64"))) {
        return;
    }

    let s = Scratch::new();
    let liba_dir = s.0.join("liba");
    let libb_dir = s.0.join("libb");
    let out_dir = s.0.join("out");
    fs::create_dir_all(&liba_dir).unwrap();
    fs::create_dir_all(&libb_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    fs::write(
        liba_dir.join("package.blood"),
        r#"Package {
    name: "liba"
    src: "."
    ffi: Ffi { symbols: ["liba_xor"] }
}
"#,
    )
    .unwrap();
    fs::write(
        liba_dir.join("lib.blood"),
        r#"namespace liba;

@export("liba_xor")
pub fn xor_u32(a: u32, b: u32) -> u32 {
    a ^ b
}
"#,
    )
    .unwrap();

    fs::write(
        libb_dir.join("package.blood"),
        r#"Package {
    name: "libb"
    src: "."
    ffi: Ffi { symbols: ["libb_mul"] }
}
"#,
    )
    .unwrap();
    fs::write(
        libb_dir.join("lib.blood"),
        r#"namespace libb;

@export("libb_mul")
pub fn mul(a: i32, b: i32) -> i32 {
    a * b
}
"#,
    )
    .unwrap();

    let liba_a = out_dir.join("liba.a");
    let liba_h = out_dir.join("liba.h");
    let libb_a = out_dir.join("libb.a");
    let libb_h = out_dir.join("libb.h");

    let build_lib = |dir: &std::path::Path,
                     pkg: &str,
                     prefix: &str,
                     header: &std::path::Path,
                     archive: &std::path::Path| {
        let mut cmd = s.command(FORGE);
        cmd.current_dir(dir)
            .env("FORGE_BLOOD_BIN", &blood)
            .args([
                "blood",
                "--forge-mode=forge",
                "--forge-explain",
                "build",
                pkg,
                "--release",
                "--emit",
                "staticlib",
                "--rt-prefix",
                prefix,
                "--emit-header",
            ])
            .arg(header)
            .arg("-o")
            .arg(archive)
            .output()
            .unwrap()
    };

    // 1. Cold build of trap-free liba via Forge backend (100% Forge-compiled).
    let first = build_lib(&liba_dir, "liba", "liba_rt", &liba_h, &liba_a);
    ok(&first);
    let first_err = err(&first);
    assert!(
        first_err.contains("Forge compiled") || first_err.contains("Forge store hit"),
        "{first_err}"
    );
    assert!(
        first_err.contains("verified ") && first_err.contains("for Blood staticlib"),
        "{first_err}"
    );
    let header_a = fs::read_to_string(&liba_h).unwrap();
    assert!(header_a.contains("liba_xor"), "{header_a}");
    assert!(header_a.contains("liba_rt_last_trap_code"), "{header_a}");
    let first_bytes = fs::read(&liba_a).unwrap();

    // 2. Warm rebuild verifies retained archive without recompiling.
    let warm = build_lib(&liba_dir, "liba", "liba_rt", &liba_h, &liba_a);
    ok(&warm);
    let warm_err = err(&warm);
    assert!(
        warm_err.contains("of the retained product")
            && warm_err.contains("Blood's staticlib archive"),
        "{warm_err}"
    );
    assert_eq!(fs::read(&liba_a).unwrap(), first_bytes);

    // 3. External tampering triggers automatic verified rebuild.
    fs::write(&liba_a, b"corrupted").unwrap();
    let repaired = build_lib(&liba_dir, "liba", "liba_rt", &liba_h, &liba_a);
    ok(&repaired);
    assert!(
        object::read::archive::ArchiveFile::parse(&*fs::read(&liba_a).unwrap()).is_ok()
    );

    // 4. Build second Blood staticlib (trapping arithmetic -> _setjmp firewall
    // wrapper) with distinct --rt-prefix.
    let second = build_lib(&libb_dir, "libb", "libb_rt", &libb_h, &libb_a);
    ok(&second);
    let second_err = err(&second);
    assert!(
        second_err.contains("verified ") && second_err.contains("for Blood staticlib"),
        "{second_err}"
    );

    // 5. Link both Blood staticlibs into a single host executable and verify
    // both independent runtime prefixes + trap firewall isolation.
    let main_c = out_dir.join("main.c");
    fs::write(
        &main_c,
        r#"#include <limits.h>
#include <stdio.h>
#include "liba.h"
#include "libb.h"
int main(void) {
    uint32_t a = liba_xor(0x28u, 0x02u);
    int b = libb_mul(6, 7);
    if (liba_rt_last_trap_code() != 0 || libb_rt_last_trap_code() != 0) return 1;
    (void)libb_mul(INT_MAX, 2);
    if (libb_rt_last_trap_code() == 0 || liba_rt_last_trap_code() != 0) return 3;
    printf("xor=%u prod=%d\n", a, b);
    return (a == 42u && b == 42) ? 0 : 2;
}
"#,
    )
    .unwrap();
    let host_bin = out_dir.join("host_bin");
    let mut cc = Command::new("clang");
    #[cfg(target_os = "macos")]
    blood::use_xcode(&mut cc);
    cc.arg("-I")
        .arg(&out_dir)
        .arg(&main_c)
        .arg(&liba_a)
        .arg(&libb_a);
    if cfg!(target_os = "linux") {
        cc.args(["-lm", "-ldl", "-lpthread"]);
    }
    let linked = cc.arg("-o").arg(&host_bin).output().unwrap();
    ok(&linked);
    let ran = Command::new(&host_bin).output().unwrap();
    ok(&ran);
    assert_eq!(ran.stdout, b"xor=42 prod=42\n");

    // 6. Link Forge-compiled Blood staticlib into a shared library (-shared / -dynamiclib)
    // to prove general-dynamic PIC TLS works in shared objects.
    let wrap_c = out_dir.join("wrap.c");
    fs::write(
        &wrap_c,
        r#"#include "liba.h"
uint32_t wrapped_xor(uint32_t x, uint32_t y) {
    uint32_t r = liba_xor(x, y);
    return liba_rt_last_trap_code() == 0 ? r : 0u;
}
"#,
    )
    .unwrap();
    let shared_lib = out_dir.join(if cfg!(target_os = "macos") {
        "libwrap.dylib"
    } else {
        "libwrap.so"
    });
    let mut shared_cc = Command::new("clang");
    #[cfg(target_os = "macos")]
    blood::use_xcode(&mut shared_cc);
    shared_cc
        .arg(if cfg!(target_os = "macos") {
            "-dynamiclib"
        } else {
            "-shared"
        })
        .arg("-fPIC")
        .arg("-I")
        .arg(&out_dir)
        .arg(&wrap_c)
        .arg(&liba_a);
    if cfg!(target_os = "linux") {
        shared_cc.args(["-lm", "-ldl", "-lpthread"]);
    }
    let shared_out = shared_cc.arg("-o").arg(&shared_lib).output().unwrap();
    ok(&shared_out);
}
