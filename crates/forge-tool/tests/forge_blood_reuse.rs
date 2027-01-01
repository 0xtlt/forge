//! What `forge blood` may keep between builds, against Blood v0.0.28, v0.0.26, v0.0.25 or v0.0.19
//! (set FORGE_BLOOD_BIN to require it). The package avoids Blood's strings
//! and vectors, so that the same cases run on every host Forge has a
//! backend for.
#![cfg(unix)]
mod blood;

use std::collections::BTreeSet;
use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");
const MODES: [&str; 2] = ["--dev", "--release"];
const JSON: [&str; 5] = ["--json", "build", "--release", "-o", "app"];

const PACKAGE: &str = r#"Package {
    name: "counter"
    entry: "app.main"
    ffi: Ffi {
        symbols: ["host_input", "host_report"]
        common: Link { c_sources: ["host.c"], include_dirs: ["include"] }
    }
}
"#;
const MAIN: &str = r#"namespace app
pub extern service Host {
    fn input() -> u64 = "host_input"
    fn report(total: u64) -> i32 = "host_report"
}
pub fn main() -> u8 {
    provide { Host } {
        if Host.report(calc.even_sum(Host.input())) == 7i32 { 7 } else { 0 }
    }
}
"#;
const MATH: &str = r#"namespace calc
pub fn even_sum(n: u64) -> u64 {
    let total: u64 = 0
    for i in 0..n {
        if i % 2 == 0 { total += weigh.weight(i) }
    }
    total
}
"#;
const WEIGH: &str = "namespace weigh\npub fn weight(n: u64) -> u64 { n * 1 }\n";
const HOST: &str = r#"#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#include "scale.h"
static int count;
static char **values;
__attribute__((constructor)) static void start(int argc, char **argv) {
    count = argc;
    values = argv;
}
static const char *base(const char *path) { return strrchr(path, '/') ? strrchr(path, '/') + 1 : path; }
static void identity(void) {
    static char exe[4096];
#ifdef __APPLE__
    unsigned size = sizeof exe;
    _NSGetExecutablePath(exe, &size);
#else
    if (readlink("/proc/self/exe", exe, sizeof exe - 1) < 0) puts("no executable");
#endif
    printf("argv0=%s exe=%s descriptors", base(values[0]), base(exe));
    for (int i = 0; i < 256; i++) if (fcntl(i, F_GETFD) != -1) printf(" %d", i);
    puts("");
}
unsigned long long host_input(void) {
    if (getenv("APP_WAIT")) {
        puts("waiting");
        fflush(stdout);
        while (getchar() != EOF) {}
    }
    return count > 1 ? strtoull(values[1], 0, 10) : 10;
}
int host_report(unsigned long long total) {
    printf("total=%llu\n", total * SCALE);
    for (int i = 2; i < count; i++) printf("[%s]\n", values[i]);
    const char *names[] = {"APP_VALUE", "TMPDIR", "XDG_CACHE_HOME", "BLOOD_CC", "BLOOD_DAEMON", "BLOOD_LTO",
                           "BLOOD_OBJ_CACHE", "__FORGE_BLOOD_UNDER"};
    if (getenv("APP_VALUE")) {
        for (int i = 0; i < 8; i++) printf("%s=%s\n", names[i], getenv(names[i]) ? getenv(names[i]) : "(unset)");
        identity();
    }
    fflush(stdout);
    return count > 2 ? 7 : 0;
}
"#;

/// Stands in for overlayfs, which nobody but root can mount everywhere: it does
/// not rename a directory from a lower layer. Those have the sticky bit here.
const OVERLAY: &str = r#"#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <sys/stat.h>
static int refused(const char *from) {
    struct stat st;
    if (lstat(from, &st) || !S_ISDIR(st.st_mode) || !(st.st_mode & S_ISVTX)) return 0;
    fprintf(stderr, "EXDEV %s\n", from);
    errno = EXDEV;
    return 1;
}
#ifdef __APPLE__
#include <stdlib.h>
__attribute__((constructor)) static void only_forge(void) { unsetenv("DYLD_INSERT_LIBRARIES"); }
static int layered(const char *from, const char *to) { return refused(from) ? -1 : rename(from, to); }
__attribute__((used, section("__DATA,__interpose"))) static const void *interpose[] = {layered, rename};
#else
int rename(const char *from, const char *to) {
    int (*next)(const char *, const char *) = (int (*)(const char *, const char *))dlsym(RTLD_NEXT, "rename");
    return refused(from) ? -1 : next(from, to);
}
#endif
"#;

/// `cli` shows the program's name in its help and its errors.
const GREET: &str = r#"/// Greets.
@derive(cli.Command)
pub struct Args {
    @cli.Command(short: "n", default: "1", help: "How many")
    count: u64
}
pub fn main() -> u8 needs { std.sys.Env, std.sys.Process, std.sys.Stdio } {
    cli.run<Args>(|g| { if g.count == 1 { 0 } else { 3 } })
}
"#;

/// Leaves a line in a file each time it starts.
const MARKER: &str = r#"pub fn main() -> u8 needs { std.sys.Fs } fails { std.sys.IoError } {
    let fd = std.sys.Fs.open("STARTED", std.sys.OpenHow.Append)?
    defer std.sys.Fs.close_quiet(move fd)
    std.sys.Fs.write_all(fd, "started\n")?
    7u8
}
"#;

/// Clang, but its jobs do not start while there is a file `APP_HOLD`. Each
/// writes there who waits for it, and itself. A script would keep no state.
const HELD_CLANG: &str = r#"#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
int main(int argc, char **argv) {
    const char *hold = getenv("APP_HOLD");
    int job = 0;
    for (int i = 1; i < argc; i++) job |= !strcmp(argv[i], "-c");
    int file = hold && job ? open(hold, O_WRONLY | O_APPEND) : -1;
    if (file >= 0) {
        dprintf(file, "%d %d\n", getppid(), getpid());
        close(file);
        while (!access(hold, F_OK)) usleep(1000);
    }
    argv[0] = CLANG;
    execv(CLANG, argv);
    return 127;
}
"#;

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// One build, as `--forge-explain` tells it.
struct Built {
    out: Output,
    said: String,
}

impl Built {
    fn count(&self, what: &str) -> usize {
        self.said.lines().filter(|l| l.contains(what)).count()
    }

    /// The application objects of the product, all verified.
    #[track_caller]
    fn objects(&self) -> BTreeSet<String> {
        let found: BTreeSet<_> = self
            .said
            .lines()
            .filter_map(|l| Some(l.split_once("object=")?.1.to_owned()))
            .collect();
        assert!(
            self.out.status.code().is_some_and(|c| c == 0 || c == 7),
            "{}",
            self.said
        );
        assert!(
            self.said
                .contains(&format!("verified {} application object(s)", found.len())),
            "{}",
            self.said
        );
        assert!(
            !found.is_empty() && !self.said.contains("Building again"),
            "{}",
            self.said
        );
        found
    }

    /// Nothing was compiled or linked.
    #[track_caller]
    fn retained(&self) -> BTreeSet<String> {
        let found = self.objects();
        assert!(
            self.said.contains("of the retained product"),
            "{}",
            self.said
        );
        assert_eq!(self.count("Forge retained"), found.len(), "{}", self.said);
        found
    }

    #[track_caller]
    fn linked(&self) -> BTreeSet<String> {
        let found = self.objects();
        assert!(
            !self.said.contains("of the retained product"),
            "{}",
            self.said
        );
        found
    }
}

impl Scratch {
    /// `None` without the supported Blood.
    fn new() -> Option<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        blood::compiler()?;
        // Launchers of `blood run` need a short path without spaces. The
        // default TMPDIR of macOS is too long.
        let mut parent = std::env::temp_dir().canonicalize().unwrap();
        let text = parent.to_str().unwrap();
        if text.len() > 28 || text.contains(char::is_whitespace) {
            parent = "/tmp".into();
        }
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = parent.join(format!("fbr-{}-{id}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        let s = Self(dir.canonicalize().unwrap());
        for sub in ["home", "work/include", "tmp"] {
            fs::create_dir_all(s.0.join(sub)).unwrap();
        }
        s.put("package.blood", PACKAGE);
        s.put("main.blood", MAIN);
        s.put("math.blood", MATH);
        s.put("weigh.blood", WEIGH);
        s.put("host.c", HOST);
        s.put("include/scale.h", "#define SCALE 1\n");
        Some(s)
    }

    fn work(&self, name: &str) -> PathBuf {
        self.0.join("work").join(name)
    }

    /// The same files in another directory.
    fn copy(&self) -> PathBuf {
        let copy = self.0.join("copy");
        let mut cp = Command::new("cp");
        cp.arg("-R").arg(self.0.join("work")).arg(&copy);
        assert!(cp.status().unwrap().success());
        copy
    }

    fn put(&self, name: &str, body: &str) {
        fs::write(self.work(name), body).unwrap();
    }

    fn command(&self, program: impl AsRef<std::ffi::OsStr>) -> Command {
        let mut cmd = Command::new(program);
        for (key, _) in std::env::vars_os() {
            if ["FORGE_", "__FORGE_", "BLOOD_", "B2_"]
                .iter()
                .any(|p| key.to_string_lossy().starts_with(p))
            {
                cmd.env_remove(key);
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
            .env("FORGE_BLOOD_BIN", blood())
            .env("FORGE_THREADS", "2")
            .env("BLOOD_CALLS", "off")
            .env("BLOOD_JOBS", "2");
        cmd
    }

    fn forge(&self, args: &[&str]) -> Command {
        let mut cmd = self.command(FORGE);
        let overlay = self.overlay_library();
        if overlay.exists() {
            cmd.env("LD_PRELOAD", &overlay)
                .env("DYLD_INSERT_LIBRARIES", overlay);
        }
        cmd.args(["blood", "--forge-explain"]).args(args);
        cmd
    }

    fn build(&self, args: &[&str]) -> Built {
        built(&mut self.forge(args))
    }

    /// From here on, the builds of [`Scratch::forge`] are on an overlayfs.
    fn overlay(&self) {
        let source = self.0.join("overlay.c");
        fs::write(&source, OVERLAY).unwrap();
        let mut clang = Command::new("clang");
        clang.args(["-shared", "-fPIC", "-o"]);
        clang.arg(self.overlay_library()).arg(source);
        assert!(clang.status().unwrap().success());
    }

    fn overlay_library(&self) -> PathBuf {
        self.0.join("overlay.so")
    }

    /// A step of a container build is over: its files are in a lower layer.
    fn layer(&self) {
        let mut dirs = vec![self.0.join("store/blood")];
        while let Some(dir) = dirs.pop() {
            dirs.extend(files(&dir).into_iter().filter(|p| p.is_dir()));
            let mode = fs::metadata(&dir).unwrap().mode();
            fs::set_permissions(&dir, fs::Permissions::from_mode(mode | 0o1000)).unwrap();
        }
    }

    /// A build with `--json`, which has one report however often Blood runs.
    #[track_caller]
    fn json(&self, args: &[&str], code: i32, again: usize) -> Built {
        let next = self.build(args);
        let text = String::from_utf8_lossy(&next.out.stdout);
        let report = serde_json::from_str::<serde_json::Value>(&text);
        assert_eq!(next.out.status.code(), Some(code), "{text}{}", next.said);
        assert_eq!(next.count("Building again"), again, "{text}{}", next.said);
        assert!(report.is_ok_and(|r| r.is_object()), "{text}{}", next.said);
        next
    }

    /// Stops all processes of a build when Blood has just added an edit to its
    /// database.
    fn interrupt(&self, signal: i32) {
        let head = self.state().join("db/k2-cache/build/cursor/HEAD");
        let head = || fs::metadata(&head).unwrap().ino();
        for n in 2..20 {
            self.put("weigh.blood", &WEIGH.replace("* 1", &format!("* {n}")));
            let before = head();
            if self.stop(signal, || head() != before) {
                return;
            }
        }
        panic!("builds end too soon");
    }

    /// Sends `signal` to all processes of a build at some `moment`. `false` if
    /// the build was over.
    fn stop(&self, signal: i32, moment: impl Fn() -> bool) -> bool {
        let mut child = self
            .forge(&JSON)
            .process_group(0)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        while !moment() && child.try_wait().unwrap().is_none() {
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        if child.try_wait().unwrap().is_none() {
            // SAFETY: a signal to the group of a child that is still there.
            unsafe { libc::kill(-(child.id() as i32), signal) };
        }
        // The last process of the build has it, and the database.
        let mut said = String::new();
        let mut stderr = child.stderr.take().unwrap();
        stderr.read_to_string(&mut said).unwrap();
        child.wait().unwrap().signal() == Some(signal)
    }

    /// `run` with a program that waits for the end of its input.
    fn serve(&self) -> (Child, ChildStdin, BufReader<ChildStdout>) {
        let mut child = self
            .forge(&["run", "--release"])
            .env("APP_WAIT", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let input = child.stdin.take().unwrap();
        let mut output = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        output.read_line(&mut line).unwrap();
        assert_eq!(line, "waiting\n");
        (child, input, output)
    }

    fn stock(&self, args: &[&str]) {
        let out = self.command(blood()).args(args).output().unwrap();
        assert!(out.status.success(), "{out:?}");
    }

    fn total(&self, exe: &str) -> String {
        let out = self.command(self.work(exe)).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    }

    /// The state directories, one per compiler, directory and concurrent build.
    fn states(&self) -> Vec<PathBuf> {
        fs::read_dir(self.0.join("store/blood"))
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.file_name() != "gc.lock")
            .map(|e| e.path())
            .collect()
    }

    /// `forge store ARGS`, which succeeds.
    #[track_caller]
    fn store(&self, args: &[&str]) -> String {
        let out = self
            .command(FORGE)
            .arg("store")
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    }

    fn state(&self) -> PathBuf {
        let mut all = self.states();
        assert_eq!(all.len(), 1, "{all:?}");
        all.remove(0)
    }
}

fn blood() -> PathBuf {
    let path = std::env::var_os("FORGE_BLOOD_BIN").map_or_else(|| "blood".into(), PathBuf::from);
    path.canonicalize().unwrap_or(path)
}

fn built(cmd: &mut Command) -> Built {
    let out = cmd.output().unwrap();
    let said = String::from_utf8_lossy(&out.stderr).into_owned();
    Built { out, said }
}

/// The size of a state, if it is on record.
fn recorded(state: &Path) -> Option<u64> {
    let line = fs::read_to_string(state.join("lock")).unwrap();
    line.split(' ').next()?.parse().ok()
}

fn hash(path: &Path) -> String {
    blake3::hash(&fs::read(path).unwrap()).to_hex().to_string()
}

fn files(dir: &Path) -> Vec<PathBuf> {
    let mut found: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    found.sort();
    found
}

// Blood 0.0.26 can pin the installed standard store by digest alone.
// Damage the actual pin in either layout, never the installed pack.
fn backing(cursor: &Path) -> PathBuf {
    let seal = cursor.join("backing.seal");
    if seal.is_file() { seal } else { cursor.join("backing") }
}

/// Damages a file in place, keeping its length and its modification time.
fn flip(path: &Path) {
    let mut bytes = fs::read(path).unwrap();
    let modified = fs::metadata(path).unwrap().modified().unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    fs::write(path, bytes).unwrap();
    fs::File::options()
        .write(true)
        .open(path)
        .unwrap()
        .set_modified(modified)
        .unwrap();
}

#[test]
fn an_unchanged_build_keeps_its_verified_product() {
    let Some(s) = Scratch::new() else { return };
    for mode in MODES {
        let args = ["build", mode, "-o", "app"];
        let first = s.build(&args);
        assert_eq!(
            first.linked().len(),
            first.count("Forge compiled"),
            "{}",
            first.said
        );
        assert_eq!(s.total("app"), "total=20\n");
        let (before, inode) = (
            hash(&s.work("app")),
            fs::metadata(s.work("app")).unwrap().ino(),
        );
        for _ in 0..2 {
            assert_eq!(s.build(&args).retained(), first.objects());
            assert_eq!(hash(&s.work("app")), before);
            assert_eq!(fs::metadata(s.work("app")).unwrap().ino(), inode);
        }
        // Neither the staging directory nor a receipt of this command stays
        // where a build with another command would find it.
        assert_eq!(fs::read_dir(s.0.join("tmp")).unwrap().count(), 0);
        assert!(!s.state().join("db/k2-objects/finished").exists());
    }
    // Each mode still has its own.
    s.build(&["build", "--dev", "-o", "app"]).linked();
    for mode in MODES {
        let out = format!("app{mode}");
        s.build(&["build", mode, "-o", &out]).linked();
    }
    for mode in MODES {
        let out = format!("app{mode}");
        s.build(&["build", mode, "-o", &out]).retained();
    }
}

#[test]
fn a_reused_native_object_still_needs_its_external_header() {
    let Some(s) = Scratch::new() else { return };
    let member = s.work("counter");
    fs::create_dir(&member).unwrap();
    for file in [
        "package.blood",
        "main.blood",
        "math.blood",
        "weigh.blood",
        "include",
    ] {
        fs::rename(s.work(file), member.join(file)).unwrap();
    }
    let header = s.0.join("external.h");
    fs::write(&header, "#define SCALE 1\n").unwrap();
    fs::remove_file(s.work("host.c")).unwrap();
    s.put(
        "counter/host.c",
        &HOST.replace("scale.h", header.to_str().unwrap()),
    );
    s.put("package.blood", "Package { name: \"root\" }\n");
    s.put("workspace.blood", "Workspace { members: [\"counter\"] }\n");
    let check = |expected: &str| {
        let out = s.build(&[
            "--forge-mode=forge",
            "build",
            "app.main",
            "--release",
            "-o",
            "app",
        ]);
        out.objects();
        assert!(
            !out.said.contains("unchanged package inputs verified"),
            "{}",
            out.said
        );
        assert_eq!(s.total("app"), expected);
    };
    check("total=20\n");
    // Only the Blood unit changes. Blood may now supply host.o without
    // issuing another C job, so foreign-job alone cannot protect this link.
    s.put("counter/math.blood", &MATH.replace("== 0", "== 1"));
    check("total=25\n");
    check("total=25\n");
    fs::write(header, "#define SCALE 2\n").unwrap();
    check("total=50\n");
}

#[test]
fn edits_reach_the_product_through_every_input() {
    let Some(s) = Scratch::new() else { return };
    for mode in MODES {
        s.put("math.blood", MATH);
        s.put("weigh.blood", WEIGH);
        s.put("include/scale.h", "#define SCALE 1\n");
        let args = ["build", mode, "-o", "app"];
        let first = s.build(&args).linked();
        for (file, body, total) in [
            ("math.blood", MATH.replace("== 0", "== 1"), "total=25\n"),
            // Two calls away from the entry point.
            ("weigh.blood", WEIGH.replace("* 1", "* 3"), "total=75\n"),
            // Behind a native source that did not change.
            ("include/scale.h", "#define SCALE 2\n".into(), "total=150\n"),
            // A module the last build did not have.
            (
                "extra.blood",
                "namespace extra\npub fn one() -> u64 { 1 }\n".into(),
                "total=150\n",
            ),
        ] {
            s.put(file, &body);
            s.build(&args).objects();
            assert_eq!(s.total("app"), total, "{mode} {file}");
            s.stock(&["build", mode, "-o", "stock"]);
            assert_eq!(s.total("stock"), total, "{mode} {file}");
            s.build(&args).retained();
        }
        fs::remove_file(s.work("extra.blood")).unwrap();
        s.put("math.blood", "namespace calc\npub fn even_sum(\n");
        let bad = s.build(&args);
        assert!(
            !bad.out.status.success() && !bad.said.contains("verified"),
            "{}",
            bad.said
        );
        assert_eq!(s.total("app"), "total=150\n");
        s.put("math.blood", MATH);
        s.put("weigh.blood", WEIGH);
        s.put("include/scale.h", "#define SCALE 1\n");
        assert_eq!(s.build(&args).objects(), first);
        assert_eq!(s.total("app"), "total=20\n");
    }
}

#[test]
fn an_edit_compiles_the_units_it_changes() {
    let Some(s) = Scratch::new() else { return };
    // More than the 256 units of a single release shard.
    let mut math =
        String::from("namespace calc\npub fn even_sum(n: u64) -> u64 {\n    let total: u64 = n\n");
    let module = |m: usize, last: usize| {
        (0..18).fold(format!("namespace ops{m}\n"), |text, i| {
            let (n, add) = (18 * m + i, if i == 17 { last } else { 1 });
            text + &format!(
                "pub fn step{i}(x: u64) -> u64 {{ if x == {n} {{ x + {add} }} else {{ x }} }}\n"
            )
        })
    };
    for m in 0..16 {
        s.put(&format!("ops{m}.blood"), &module(m, 1));
        for i in 0..18 {
            math += &format!("    total = ops{m}.step{i}(total)\n");
        }
    }
    s.put("math.blood", &(math + "    total\n}\n"));
    for mode in MODES {
        s.put("ops7.blood", &module(7, 1));
        let args = ["build", mode, "-o", "wide"];
        let first = s.build(&args).linked();
        assert_eq!(s.total("wide"), "total=288\n");
        s.put("ops7.blood", &module(7, 400));
        let edit = s.build(&args);
        let next = edit.linked();
        // 143 + 400 is past every other step.
        assert_eq!(s.total("wide"), "total=543\n");
        assert_ne!(next, first);
        if first.len() > 1 {
            assert!(edit.count("Forge retained") > 0, "{mode}: {}", edit.said);
        }
        assert!(
            edit.count("Forge compiled") < first.len().max(2),
            "{mode}: {}",
            edit.said
        );
        s.build(&args).retained();
    }
}

#[test]
fn damaged_state_never_reaches_a_product() {
    let Some(s) = Scratch::new() else { return };
    for mode in MODES {
        let args = ["build", mode, "-o", "app"];
        let first = s.build(&args).objects();
        let state = s.state();
        let good = hash(&s.work("app"));
        let check = |what: &str| {
            let next = s.build(&args);
            assert!(next.out.status.success(), "{mode} {what}: {}", next.said);
            assert_eq!(hash(&s.work("app")), good, "{mode} {what}: {}", next.said);
            assert_eq!(s.build(&args).retained(), first, "{mode} {what}");
            next
        };
        let objects = || {
            let all = files(&state.join("db/k2-objects")).into_iter();
            all.filter(|p| p.extension().is_some_and(|e| e == "o"))
                .collect::<Vec<_>>()
        };

        flip(&s.work("app"));
        check("output").linked();
        fs::remove_file(s.work("app")).unwrap();
        check("missing output").linked();
        // A product of the same sources that Forge did not compile.
        s.stock(&["build", mode, "-o", "app"]);
        assert_ne!(hash(&s.work("app")), good);
        check("stock output").linked();

        for object in objects() {
            flip(&object);
        }
        fs::remove_file(s.work("app")).unwrap();
        check("objects").linked();
        for object in objects() {
            fs::write(object, b"").unwrap();
        }
        fs::remove_file(s.work("app")).unwrap();
        check("truncated objects").linked();

        // Nothing says who compiled these.
        fs::remove_dir_all(state.join("objects")).unwrap();
        fs::remove_file(s.work("app")).unwrap();
        let told = check("records").said;
        assert!(
            told.contains("unverified Blood application object") && told.contains("Building again"),
            "{told}"
        );

        let build = files(&state.join("builds")).into_iter().find(|dir| {
            fs::read_to_string(dir.join("product")).is_ok_and(|text| text.contains(&good))
        });
        let product = build.unwrap().join("product");
        for text in [
            "",
            "{",
            &fs::read_to_string(&product)
                .unwrap()
                .replace(&good, &"0".repeat(64)),
        ] {
            fs::write(&product, text).unwrap();
            check("product record");
        }
        for receipt in files(&product.with_file_name("finished")) {
            fs::write(receipt, b"junk").unwrap();
        }
        check("Blood's receipt").linked();
        fs::remove_dir_all(state.join("db")).unwrap();
        check("database").linked();
    }
}

/// Blood leaves these files as they are when it cannot read them.
#[test]
fn a_database_blood_cannot_read_is_built_again_once() {
    let Some(s) = Scratch::new() else { return };
    let args = ["build", "--release", "-o", "app"];
    // Not in place: the installed Blood can have a link to the same file.
    let empty = |p: &Path| {
        fs::remove_file(p).unwrap();
        fs::write(p, b"").unwrap();
    };
    let edit = |n: u8| s.put("weigh.blood", &WEIGH.replace("* 1", &format!("* {n}")));
    // Another state, in the same directory.
    let cache = ["--forge-mode=cache", "build", "--release", "-o", "other"];
    let other = s.build(&cache).linked();
    let theirs = s.state();
    let mut n = 1;
    s.build(&args).linked();
    let state = s.states().into_iter().find(|p| *p != theirs).unwrap();
    for (file, damage) in [
        ("HEAD", flip as fn(&Path)),
        ("journal", empty),
        ("objects", |p| fs::remove_file(p).unwrap()),
        ("owner", |p| fs::remove_file(p).unwrap()),
    ] {
        damage(&state.join("db/k2-cache/build/cursor").join(file));
        n += 1;
        edit(n);
        let next = s.build(&args);
        assert!(next.out.status.success(), "{file}: {}", next.said);
        assert_eq!(next.count("Building again"), 1, "{file}: {}", next.said);
        // What Blood said of it stays.
        assert!(next.count("error: ") > 0, "{file}: {}", next.said);
        assert_eq!(s.total("app"), format!("total={}\n", 20 * u64::from(n)));
        s.build(&args).retained();
    }

    // A digest-only seal is checked when opening the store. Older
    // releases only read the backing pack on an edit.
    let pin = backing(&state.join("db/k2-cache/build/cursor"));
    empty(&pin);
    if pin.ends_with("backing") {
        s.build(&args).retained();
    }
    edit(9);
    let next = s.build(&["run", "--release", "--", "10", "once"]);
    assert_eq!(next.count("Building again"), 1, "{}", next.said);
    assert_eq!(next.out.stdout, b"total=180\n[once]\n");
    assert_eq!(next.out.status.code(), Some(7), "{}", next.said);

    assert_eq!(s.states().len(), 2);
    edit(1);
    let same = s.build(&cache);
    assert_eq!(same.objects(), other);
    assert!(
        same.said.contains("of the retained product"),
        "{}",
        same.said
    );
}

/// Only what Blood cannot read starts over, and never a program.
#[test]
fn a_failure_is_not_taken_for_damage() {
    let Some(s) = Scratch::new() else { return };
    let args = ["build", "--release", "-o", "app"];
    // The first package of a state that only had a script.
    s.put("s.blood", "pub fn main() -> u8 { 0u8 }\n");
    s.build(&["run", "--release", "s.blood"]).linked();
    // How often Forge builds again, and how often Blood tells the error.
    let fails = |again: usize, told: usize| {
        s.put("math.blood", "namespace calc\npub fn even_sum(\n");
        let stock = built(s.command(blood()).args(args));
        let bad = s.build(&args);
        assert_eq!(bad.out.status, stock.out.status, "{}", bad.said);
        assert_eq!(bad.count("Building again"), again, "{}", bad.said);
        // Blood 0.0.26 can skip downstream binding on a warm parse
        // error. The source diagnostic and the number of reports must match.
        let diagnostic = |text: &str| {
            text.replace(
                "(1 unbound_name reference hidden; may be downstream)",
                "(downstream binding skipped)",
            )
        };
        let report = diagnostic(&stock.said);
        assert_eq!(diagnostic(&bad.said).matches(&report).count(), told, "{}", bad.said);
        // The next has a database that is as the last build left it.
        let bad = s.build(&["run", "--release"]);
        assert_eq!(bad.out.status, stock.out.status, "{}", bad.said);
        assert!(bad.out.stdout.is_empty(), "{:?}", bad.out);
        assert_eq!(bad.count("Building again"), 0, "{}", bad.said);
        s.put("math.blood", MATH);
    };
    fails(0, 1);
    s.build(&args).linked();
    let cursor = s.state().join("db/k2-cache/build/cursor");
    let head = || fs::metadata(cursor.join("HEAD")).unwrap().ino();
    let before = head();
    fails(0, 1);
    assert_eq!(head(), before);
    s.build(&args).retained();

    // A server ends with a signal. Blood was done before it started.
    s.put("weigh.blood", &WEIGH.replace("* 1", "* 3"));
    let (mut server, _input, _output) = s.serve();
    let pid = server.id().to_string();
    let sent = Command::new("kill").args(["-TERM", &pid]).status().unwrap();
    assert!(sent.success() && !server.wait().unwrap().success());
    fails(0, 1);
    s.put("weigh.blood", WEIGH);
    s.build(&args).objects();
    s.build(&["run", "--release"]).objects();
    let before = head();

    // Blood links a new database to files of the others.
    built(s.forge(&args).current_dir(s.copy())).linked();
    fails(0, 1);
    s.build(&["run", "--release"]).objects();

    // A program that fails has started.
    let pin = backing(&cursor);
    fs::remove_file(&pin).unwrap();
    for _ in 0..2 {
        let run = s.build(&["run", "--release", "--", "10", "once"]);
        run.objects();
        assert_eq!(run.out.status.code(), Some(7), "{}", run.said);
        assert_eq!(run.out.stdout, b"total=20\n[once]\n");
    }
    assert_eq!(head(), before);
    // A missing seal still lets Blood parse the bad source. An invalid
    // seal, like a missing pack, must fail before reaching the parser.
    if pin.ends_with("backing.seal") {
        fs::write(&pin, b"").unwrap();
    }
    fails(1, 1);

    // Written again by someone, but not damaged.
    s.build(&args).objects();
    let head = cursor.join("HEAD");
    fs::write(&head, fs::read(&head).unwrap()).unwrap();
    fails(0, 1);
    // Damage that no metadata shows.
    s.build(&args).objects();
    let settled = cursor.ancestors().nth(3).unwrap().join("settled");
    let text = fs::read_to_string(&settled).unwrap();
    fs::write(&settled, text.replacen(&hash(&head), &"0".repeat(64), 1)).unwrap();
    s.build(&args).retained();
    fails(1, 2);
    s.build(&args).objects();
    assert_eq!(s.total("app"), "total=20\n");
}

/// Neither the report nor the database pays for a doubt.
#[test]
fn an_error_after_an_interrupted_build_has_one_report() {
    let Some(s) = Scratch::new() else { return };
    s.json(&JSON, 0, 0);
    let state = s.state();
    let cursor = state.join("db/k2-cache/build/cursor");
    let head = || fs::metadata(cursor.join("HEAD")).unwrap().ino();
    let bad = || s.put("math.blood", "namespace calc\npub fn even_sum(\n");
    // Forge sees how Blood ends, unless it is killed as well.
    for (signal, again) in [(libc::SIGTERM, 0), (libc::SIGKILL, 1)] {
        s.interrupt(signal);
        s.json(&JSON, 0, 0);
        let before = head();
        for _ in 0..2 {
            bad();
            // Stderr has what Blood said before.
            let first = s.json(&JSON, 1, again);
            assert_eq!(first.count("unclosed_delimiter"), again, "{}", first.said);
            s.json(&[&JSON[..], &["--opt", "9"]].concat(), 2, again);
            s.json(&["--json", "run", "--release"], 2, again);
            s.put("math.blood", MATH);
        }
        assert_eq!(head(), before);
        s.json(&JSON, 0, 0).retained();
    }

    // Only another database helps here, and nobody doubts that one.
    fs::remove_file(backing(&cursor)).unwrap();
    s.put("weigh.blood", &WEIGH.replace("* 1", "* 30"));
    let next = s.json(&JSON, 0, 1);
    let disk = if blood::read_only(&blood()) == Some("--frozen") {
        "error: "
    } else {
        r#""error":"disk""#
    };
    assert_eq!(next.count(disk), 1, "{}", next.said);
    assert_eq!(s.total("app"), "total=600\n");
    s.json(&JSON, 0, 0).retained();
    bad();
    s.json(&JSON, 1, 0);
    assert_eq!(s.states(), [state]);
}

/// Now and then, Blood goes on in new files and drops the old ones.
#[test]
fn a_database_in_new_files_is_not_damaged() {
    let Some(s) = Scratch::new() else { return };
    s.json(&JSON, 0, 0);
    let names = || files(&s.state().join("db/k2-cache/build/cursor"));
    let before = names();
    // Blood adds an edit before it links.
    s.put("host.c", &HOST.replace("host_report", "host_repost"));
    let mut n = 1;
    while names() == before {
        n += 1;
        assert!(n < 30, "{before:?}");
        s.put("weigh.blood", &WEIGH.replace("* 1", &format!("* {n}")));
        s.json(&JSON, 1, 0);
    }
    s.put("host.c", HOST);
    s.json(&JSON, 0, 0).linked();
    assert_eq!(s.total("app"), format!("total={}\n", 20 * n));
}

/// Forge can be killed while it builds without a database it doubts.
#[test]
fn a_database_set_aside_comes_back() {
    let Some(s) = Scratch::new() else { return };
    s.json(&JSON, 0, 0).linked();
    let state = s.state();
    let aside = |name: &str| state.join(name).with_extension("aside");
    for names in [&["db"][..], &["db", "builds"]] {
        for name in names {
            fs::rename(state.join(name), aside(name)).unwrap();
        }
        fs::create_dir(state.join("db")).unwrap();
        s.json(&JSON, 0, 0).retained();
    }
    // That build was over.
    fs::create_dir(aside("db")).unwrap();
    s.json(&JSON, 0, 0).retained();
    assert!(!aside("db").exists() && !aside("builds").exists());
}

/// Killed at that moment, Forge leaves two databases, and had only measured
/// the first one.
#[test]
fn a_database_set_aside_counts_for_the_limit() {
    let Some(s) = Scratch::new() else { return };
    s.json(&JSON, 0, 0).linked();
    let (state, aside) = (s.state(), s.state().join("db.aside"));
    let line = fs::read_to_string(state.join("lock")).unwrap();
    let one: usize = line.split(' ').next().unwrap().parse().unwrap();
    for n in 2.. {
        assert!(n < 20, "builds end too soon");
        // Only another database helps here.
        fs::remove_file(backing(&state.join("db/k2-cache/build/cursor"))).unwrap();
        s.put("weigh.blood", &WEIGH.replace("* 1", &format!("* {n}")));
        if s.stop(libc::SIGKILL, || aside.exists()) {
            break;
        }
    }
    assert!(aside.exists());
    // As much as that build could still add.
    let db = state.join("db");
    fs::create_dir_all(&db).unwrap();
    fs::write(db.join("more"), vec![0; one]).unwrap();
    // With one in another directory, that is one too many. An explicit `gc`
    // measures everything, a build only what has no size on record.
    s.store(&["config", "set", "--max-size", &(one * 5 / 2).to_string()]);
    built(s.forge(&JSON).current_dir(s.copy())).linked();
    assert!(!state.exists());
    s.json(&JSON, 0, 0).linked();
}

/// A build in a database that was measured a moment ago, and yet another one
/// with nothing to do.
#[test]
fn what_a_build_adds_counts_at_once() {
    let Some(s) = Scratch::new() else { return };
    let [dev, release] = MODES.map(|mode| ["build", mode, "-o", "app"]);
    s.build(&dev).linked();
    let state = s.state();
    let one = recorded(&state).unwrap();
    s.build(&release).linked();
    let both = recorded(&state).unwrap();
    assert!(both > one + 100_000, "{one} {both}");
    let lock = fs::read(state.join("lock")).unwrap();
    s.build(&release).retained();
    assert_eq!(fs::read(state.join("lock")).unwrap(), lock);

    // Room for one in another directory next to the first build alone.
    let limit = one + (one + both) / 2;
    s.store(&["config", "set", "--max-size", &limit.to_string()]);
    built(s.forge(&dev).current_dir(s.copy())).linked();
    assert!(!state.exists());
    s.build(&release).linked();
}

/// What it had compiled stays in the database, whose size was on record.
#[test]
fn an_interrupted_build_counts_for_the_limit() {
    for signal in [libc::SIGTERM, libc::SIGKILL] {
        let Some(s) = Scratch::new() else { return };
        s.json(&JSON, 0, 0).linked();
        let state = s.state();
        let one = recorded(&state).unwrap();
        let tmp = s.0.join("tmp");
        let entries = |dir: &Path| fs::read_dir(dir).into_iter().flatten().flatten();
        let compiled = || {
            let mut all = entries(&tmp).flat_map(|dir| entries(&dir.path()));
            all.any(|e| e.file_name().to_string_lossy().starts_with("object-"))
        };
        for n in 2.. {
            assert!(n < 20, "builds end too soon");
            s.put("weigh.blood", &WEIGH.replace("* 1", &format!("* {n}")));
            if s.stop(signal, compiled) {
                break;
            }
        }
        // As much as a larger edit could add.
        fs::write(state.join("db/more"), vec![0; one as usize]).unwrap();
        // With one in another directory, that is one too many.
        s.store(&["config", "set", "--max-size", &(one * 5 / 2).to_string()]);
        built(s.forge(&JSON).current_dir(s.copy())).linked();
        assert!(!state.exists(), "{signal}");
        s.json(&JSON, 0, 0).linked();
    }
}

/// Every directory that Forge renames can be from an earlier step of a
/// container build.
#[test]
fn a_state_from_a_lower_layer_serves_like_any_other() {
    let Some(s) = Scratch::new() else { return };
    s.overlay();
    let refused = |b: &Built, names: &[&str]| {
        let state = s.state();
        let lines = b.said.lines().filter_map(|l| l.strip_prefix("EXDEV "));
        let found: Vec<_> = lines
            .map(|path| Path::new(path).strip_prefix(&state).unwrap())
            .map(|path| path.components().next_back().unwrap().as_os_str())
            .collect();
        assert_eq!(found, names, "{}", b.said);
        assert!(!state.join("db.aside").exists() && !state.join("builds.aside").exists());
    };
    let run = ["run", "--release", "--", "10", "once"];
    s.json(&JSON, 0, 0).linked();
    s.build(&run).linked();

    s.layer();
    let next = s.json(&JSON, 0, 0);
    next.retained();
    refused(&next, &["finished"]);
    let next = s.build(&run);
    next.retained();
    refused(&next, &["finished"]);
    refused(&s.json(&JSON, 0, 0), &[]);

    s.layer();
    s.put("weigh.blood", &WEIGH.replace("* 1", "* 3"));
    let next = s.json(&JSON, 0, 0);
    next.linked();
    refused(&next, &["finished"]);
    assert_eq!(s.total("app"), "total=60\n");
    let next = s.build(&run);
    refused(&next, &["finished"]);
    assert_eq!(next.out.stdout, b"total=60\n[once]\n");
    assert_eq!(next.out.status.code(), Some(7), "{}", next.said);

    // The database waits aside for a build that fails as well, and comes back.
    s.interrupt(libc::SIGKILL);
    s.json(&JSON, 0, 0);
    let cursor = s.state().join("db/k2-cache/build/cursor");
    let contents = || files(&cursor).iter().map(|p| hash(p)).collect::<Vec<_>>();
    let before = contents();
    s.layer();
    s.put("math.blood", "namespace calc\npub fn even_sum(\n");
    let next = s.json(&JSON, 1, 1);
    refused(&next, &["finished", "db", "builds"]);
    assert_eq!(contents(), before);
    s.put("math.blood", MATH);
    s.json(&JSON, 0, 0).retained();

    // Only another database helps here. The program starts once.
    fs::remove_file(backing(&cursor)).unwrap();
    s.put("weigh.blood", &WEIGH.replace("* 1", "* 9"));
    s.layer();
    let next = s.build(&run);
    refused(&next, &["finished", "db", "builds"]);
    assert_eq!(next.count("Building again"), 1, "{}", next.said);
    assert_eq!(next.out.stdout, b"total=180\n[once]\n");
    assert_eq!(next.out.status.code(), Some(7), "{}", next.said);

    // Forge was killed meanwhile, at the end of the step.
    s.json(&JSON, 0, 0).linked();
    let state = s.state();
    for name in ["db", "builds"] {
        fs::rename(state.join(name), state.join(name).with_extension("aside")).unwrap();
    }
    fs::create_dir(state.join("db")).unwrap();
    s.layer();
    let next = s.json(&JSON, 0, 0);
    next.retained();
    refused(&next, &["builds.aside", "db.aside"]);

    // Or while the database had the receipts of a package. A script that comes
    // next leaves them alone, and those of `run` as well.
    let started = s.0.join("started");
    s.put(
        "s.blood",
        &MARKER.replace("STARTED", started.to_str().unwrap()),
    );
    s.build(&run).objects();
    s.json(&JSON, 0, 0);
    let mut builds = files(&state.join("builds"));
    builds.retain(|dir| !dir.ends_with("run"));
    assert_eq!(builds.len(), 1, "{builds:?}");
    let live = state.join("db/k2-objects/finished");
    fs::rename(builds[0].join("finished"), &live).unwrap();
    s.layer();
    for times in 1..3 {
        let next = s.build(&["run", "--release", "s.blood", "--", "x"]);
        assert_eq!(next.out.status.code(), Some(7), "{}", next.said);
        let lines = fs::read_to_string(&started).unwrap();
        assert_eq!(lines, "started\n".repeat(times), "{}", next.said);
        refused(&next, &[]);
    }
    let next = s.build(&run);
    next.retained();
    refused(&next, &["finished"]);
    s.json(&JSON, 0, 0).linked();
    s.json(&JSON, 0, 0).retained();
    assert_eq!(s.total("app"), "total=180\n");
}

#[test]
fn a_product_belongs_to_its_command_and_compilers() {
    let Some(s) = Scratch::new() else { return };
    let args = ["build", "--release", "-o", "app"];
    let forge = s.build(&args).linked();
    let clang = s.build(&["--forge-mode=cache", "build", "--release", "-o", "app"]);
    assert!(
        clang.said.contains("Clang compiled") && !clang.said.contains("Forge "),
        "{}",
        clang.said
    );
    assert!(clang.objects().is_disjoint(&forge));
    // The other mode's product is in the place of this one.
    assert_eq!(s.build(&args).linked(), forge);
    let bare = s.build(&["--forge-no-embed-ir", "build", "--release", "-o", "app"]);
    assert!(bare.linked().is_disjoint(&forge));
    assert_eq!(s.states().len(), 3);
    // The payload does not reach the image, which can be this command's too.
    assert_eq!(s.build(&args).objects(), forge);
    s.build(&args).retained();

    // An option Blood keys, and one that only changes the command line.
    s.build(&["build", "--release", "--opt", "1", "-o", "app"])
        .linked();
    assert_eq!(s.build(&args).linked(), forge);
    s.build(&["build", "--release", "--no-color", "-o", "app"])
        .linked();
    // That was the same product.
    assert_eq!(s.build(&args).retained(), forge);

    // An unused variable and one that goes to the linker.
    let with = |key: &str, value: &str| built(s.forge(&args).env(key, value));
    assert_eq!(with("APP_VALUE", "1").retained(), forge);
    with("LIBRARY_PATH", "/nowhere").linked();

    // Neither a launcher nor Clang's own overrides can be told from the outside.
    let script = s.0.join("clang");
    fs::write(&script, "#!/bin/sh\nexec clang \"$@\"\n").unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
    for (key, value) in [
        ("BLOOD_CC", script.to_str().unwrap()),
        ("CCC_OVERRIDE_OPTIONS", "#"),
    ] {
        for _ in 0..2 {
            let out = with(key, value);
            assert_eq!(out.linked(), forge, "{key}");
            assert_eq!(
                out.count("Forge store hit"),
                forge.len(),
                "{key}: {}",
                out.said
            );
        }
    }

    // Another path to the directory is no other project, a copy is.
    assert_eq!(s.build(&args).linked(), forge);
    let copy = s.0.join("copy");
    symlink(s.0.join("work"), &copy).unwrap();
    assert_eq!(built(s.forge(&args).current_dir(&copy)).retained(), forge);
    fs::remove_file(&copy).unwrap();
    built(s.forge(&args).current_dir(s.copy())).linked();
}

#[test]
fn an_implicit_output_follows_the_package() {
    let Some(s) = Scratch::new() else { return };
    let named = |name: &str| {
        s.put(
            "package.blood",
            &PACKAGE.replace("app.main", &format!("{name}.main")),
        );
        s.put(
            "main.blood",
            &MAIN.replace("namespace app", &format!("namespace {name}")),
        );
    };
    for round in 0..2 {
        for name in ["first", "second"] {
            named(name);
            let out = s.build(&["build", "--release"]);
            assert_eq!(out.objects().len(), out.count("object="), "{round} {name}");
            assert_eq!(s.total(name), "total=20\n");
            s.build(&["build", "--release"]).retained();
        }
        // The product at the other name is not this command's any more.
        fs::remove_file(s.work("first")).unwrap();
        named("first");
        s.build(&["build", "--release"]).linked();
        assert_eq!(s.total("first"), "total=20\n");
    }
}

#[test]
fn competing_builds_all_succeed() {
    let Some(s) = Scratch::new() else { return };
    let children: Vec<_> = (0..6)
        .map(|i| {
            let out = if i < 3 {
                format!("app{i}")
            } else {
                "shared".into()
            };
            let mut cmd = s.forge(&["build", "--release", "-o", &out]);
            cmd.stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            (out, cmd.spawn().unwrap())
        })
        .collect();
    let mut objects = BTreeSet::new();
    for (out, child) in children {
        let out_put = child.wait_with_output().unwrap();
        let said = String::from_utf8_lossy(&out_put.stderr).into_owned();
        objects.insert(Built { out: out_put, said }.objects());
        assert_eq!(s.total(&out), "total=20\n");
    }
    assert_eq!(objects.len(), 1);
    assert_eq!(fs::read_dir(s.0.join("tmp")).unwrap().count(), 0);
    s.put("math.blood", &MATH.replace("== 0", "== 1"));
    for out in ["app0", "shared"] {
        s.build(&["build", "--release", "-o", out]).objects();
        assert_eq!(s.total(out), "total=25\n");
        s.build(&["build", "--release", "-o", out]).retained();
    }
}

/// 0.0.25 stages workspace runs under <key>.<owner>.<pid>.<attempt>.
/// Compare the key, owner and attempt exactly. Only the pid and the number
/// of the descriptor used as argv[0] on Linux vary between processes.
fn stable_run_text(bytes: &[u8]) -> String {
    let mut result = String::new();
    for token in std::str::from_utf8(bytes)
        .unwrap()
        .split_inclusive(char::is_whitespace)
    {
        let word = token.trim_end();
        let name = word
            .strip_prefix("exe=")
            .or_else(|| word.strip_prefix("argv0="))
            .unwrap_or(word);
        if cfg!(target_os = "linux")
            && word.starts_with("argv0=")
            && name.parse::<i32>().is_ok_and(|fd| fd >= 3)
        {
            result.push_str("argv0=<fd>");
        } else if let [key, owner, pid, attempt] = name.split('.').collect::<Vec<_>>().as_slice()
            && key.len() == 64
            && key.bytes().all(|b| b.is_ascii_hexdigit())
            && (*owner == "u" || owner.len() == 32 && owner.bytes().all(|b| b.is_ascii_hexdigit()))
            && pid.parse::<u32>().is_ok_and(|id| id > 0)
            && attempt.parse::<u32>().is_ok()
        {
            result.push_str(&word[..word.len() - name.len()]);
            result.push_str(&format!("{key}.{owner}.<pid>.{attempt}"));
        } else {
            result.push_str(word);
        }
        result.push_str(&token[word.len()..]);
    }
    result
}

#[test]
fn a_retained_program_runs_as_a_new_one() {
    let Some(s) = Scratch::new() else { return };
    for mode in MODES {
        s.put("math.blood", MATH);
        let args = ["run", mode, "--", "10", "a b", "", "--help"];
        let env = |cmd: &mut Command| {
            built(
                cmd.env("APP_VALUE", "x y")
                    .env("BLOOD_DAEMON", "0")
                    .env("BLOOD_LTO", "off"),
            )
        };
        let stock = env(s.command(blood()).args(args));
        assert_eq!(stock.out.status.code(), Some(7), "{}", stock.said);
        assert!(
            stock
                .out
                .stdout
                .starts_with(b"total=20\n[a b]\n[]\n[--help]\nAPP_VALUE=x y\n"),
            "{:?}",
            stock.out
        );
        let same = |found: &Built| {
            assert_eq!(found.out.status, stock.out.status, "{}", found.said);
            assert_eq!(
                stable_run_text(&found.out.stdout),
                stable_run_text(&stock.out.stdout),
                "{}",
                found.said
            );
        };
        let first = env(&mut s.forge(&args));
        same(&first);
        let objects = first.linked();
        for _ in 0..2 {
            let next = env(&mut s.forge(&args));
            same(&next);
            assert_eq!(next.retained(), objects);
        }
        // Without a retained launcher. Clang compiles, as a frozen build has
        // more of the standard library in the application's units.
        let frozen = ["run", mode, "--frozen", "--", "10", "a b", "", "--help"];
        s.stock(&["check"]);
        same(&env(s.command(blood()).args(frozen)));
        same(&env(s.forge(&["--forge-mode=cache"]).args(frozen)));
        // Other arguments are for the program, not for Blood.
        let other = s.build(&["run", mode, "--", "4"]);
        other.retained();
        assert_eq!(other.out.stdout, b"total=2\n");

        let programs = || {
            let all = files(&s.state().join("programs")).into_iter();
            all.filter(|p| p.is_dir())
                .filter_map(|dir| {
                    let mut only = files(&dir);
                    assert!(only.len() < 2, "{only:?}");
                    only.pop()
                })
                .collect::<Vec<_>>()
        };
        for damage in [
            flip as fn(&Path),
            |p| fs::remove_file(p).unwrap(),
            |p| {
                let dir = p.parent().unwrap();
                fs::write(dir.with_extension("json"), "[]").unwrap();
            },
        ] {
            programs().iter().for_each(|p| damage(p));
            let next = env(&mut s.forge(&args));
            same(&next);
            assert!(
                next.said.contains("no verified program") && next.said.contains("Building again"),
                "{}",
                next.said
            );
            assert_eq!(env(&mut s.forge(&args)).retained(), objects);
        }
        s.put("math.blood", &MATH.replace("== 0", "== 1"));
        let edited = s.build(&["run", mode]);
        edited.linked();
        assert_eq!(edited.out.stdout, b"total=25\n");
        s.put("math.blood", "namespace calc\npub fn even_sum(\n");
        let bad = s.build(&["run", mode]);
        assert!(
            !bad.out.status.success() && bad.out.stdout.is_empty(),
            "{:?}",
            bad.out
        );
        assert!(!bad.said.contains("verified"), "{}", bad.said);
    }
}

/// Forge cannot keep the build then, but the program has run.
#[test]
fn a_disk_error_after_the_program_leaves_its_status() {
    let Some(s) = Scratch::new() else { return };
    // A file in the place of `builds` stands in for the error, which root would
    // get as well.
    let host = HOST.replacen('\n', "\n#include <signal.h>\n", 1);
    let end = r#"    const char *builds = getenv("APP_BREAK");
    char away[4096];
    snprintf(away, sizeof away, "%s.away", builds ? builds : "");
    if (builds && (rename(builds, away) || close(creat(builds, 0600)))) abort();
    if (getenv("APP_SIGNAL")) raise(atoi(getenv("APP_SIGNAL")));
    return count > 2"#;
    s.put("host.c", &host.replace("    return count > 2", end));
    let run = |args: &[&str], signal: Option<&str>, broken: Option<&Path>| {
        let mut cmd = s.forge(&["run", "--release", "--"]);
        cmd.args(args);
        if let Some(signal) = signal {
            cmd.env("APP_SIGNAL", signal);
        }
        if let Some(builds) = broken {
            cmd.env("APP_BREAK", builds);
        }
        built(&mut cmd)
    };
    run(&["10"], None, None).linked();
    s.json(&JSON, 0, 0).linked();
    let builds = s.state().join("builds");
    let away = builds.with_extension("away");
    let repair = || {
        fs::remove_file(&builds).unwrap();
        fs::rename(&away, &builds).unwrap();
    };
    let error = "Not a directory";
    for (args, signal, code) in [
        (&["10", "once"][..], None, 7),
        (&["10"], None, 0),
        (&["10"], Some("15"), 128 + 15),
    ] {
        let usual = run(args, signal, None);
        assert_eq!(usual.out.status.code(), Some(code), "{}", usual.said);
        assert_eq!(usual.count("warning"), 0, "{}", usual.said);
        for _ in 0..2 {
            let next = run(args, signal, Some(&builds));
            assert_eq!(next.out.status, usual.out.status, "{}", next.said);
            // It also shows that the program started once.
            assert_eq!(next.out.stdout, usual.out.stdout, "{}", next.said);
            assert_eq!(next.count("forge blood: warning: "), 1, "{}", next.said);
            assert_eq!(next.count(error), 1, "{}", next.said);
            assert_eq!(next.count("Building again"), 0, "{}", next.said);
            repair();
        }
        let next = run(args, signal, None);
        assert_eq!(next.out.status, usual.out.status, "{}", next.said);
        assert_eq!(next.count("warning"), 0, "{}", next.said);
    }

    // Before the program, or without one, it stays an error.
    fs::rename(&builds, &away).unwrap();
    fs::write(&builds, "").unwrap();
    let next = run(&["10"], None, None);
    assert_eq!(next.out.status.code(), Some(1), "{}", next.said);
    assert_eq!(next.out.stdout, b"", "{}", next.said);
    let builds_fail = s.json(&JSON, 1, 0);
    for failed in [next, builds_fail] {
        assert_eq!(failed.count(error), 1, "{}", failed.said);
        assert_eq!(failed.count("warning"), 0, "{}", failed.said);
    }
    repair();
    s.json(&JSON, 0, 0).objects();
    assert_eq!(s.total("app"), "total=20\n");
    run(&["10"], None, None).objects();
}

#[test]
fn a_script_keeps_a_program_per_content() {
    let Some(s) = Scratch::new() else { return };
    let script = |n: u8| format!("pub fn main() -> u8 {{ {n}u8 }}\n");
    s.put("s.blood", &script(7));
    // Blood's own cache has a binary for the same script.
    let _ = s
        .command(blood())
        .args(["run", "--release", "s.blood"])
        .status();
    let run = || s.build(&["run", "--release", "s.blood", "--", "x"]);
    let objects = run().linked();
    assert_eq!(run().retained(), objects);
    s.put("s.blood", &script(0));
    let other = run();
    assert_ne!(other.linked(), objects);
    assert_eq!(other.out.status.code(), Some(0));
    s.put("s.blood", &script(7));
    let again = run();
    assert_eq!(again.retained(), objects);
    assert_eq!(again.out.status.code(), Some(7));
}

/// Blood starts what it retained for a script without a look at it.
#[test]
fn a_damaged_launcher_starts_nothing() {
    let Some(s) = Scratch::new() else { return };
    let run = |n: u8| {
        s.put("s.blood", &format!("pub fn main() -> u8 {{ {n}u8 }}\n"));
        let out = s.build(&["run", "--release", "s.blood", "--", "x"]);
        assert_eq!(out.out.status.code(), Some(i32::from(n)), "{}", out.said);
        out
    };
    let launchers = || {
        let cache = files(&s.state().join("cache")).pop().unwrap();
        let current = cache.join("blood/v1/run");
        let run = if current.exists() {
            current
        } else {
            cache.join("blood/run")
        };
        files(&run)
            .into_iter()
            .map(|dir| dir.join("bin"))
            .filter(|p| p.exists())
            .collect::<Vec<_>>()
    };
    run(7).linked();
    let mine = launchers();
    run(0).linked();
    for damage in [
        flip as fn(&Path),
        |p| fs::write(p, b"").unwrap(),
        |p| {
            let text = fs::read_to_string(p).unwrap();
            fs::write(p, text.replacen('/', "!", 1)).unwrap();
        },
    ] {
        damage(&mine[0]);
        // Whichever script comes next.
        let other = run(0);
        other.retained();
        assert_eq!(other.count("damaged launcher"), 1, "{}", other.said);
        assert_eq!(launchers().len(), 1);
        let next = run(7);
        next.linked();
        assert_eq!(next.count("damaged launcher"), 0, "{}", next.said);
        run(7).retained();
    }
    // A program that had to go takes its launcher along.
    fs::remove_dir_all(s.state().join("programs")).unwrap();
    let next = run(7);
    next.linked();
    assert_eq!(next.count("damaged launcher"), 0, "{}", next.said);
    assert_eq!(launchers(), mine);
}

/// Blood's own key for a script has none of these.
#[test]
fn a_script_keeps_a_program_per_setting_of_its_image() {
    let Some(s) = Scratch::new() else { return };
    s.put("s.blood", "pub fn main() -> u8 { 7u8 }\n");
    let args = ["run", "--release", "s.blood", "--", "x"];
    let run = |key: &str, value: &str| {
        let out = built(s.forge(&args).env(key, value));
        assert_eq!(out.out.status.code(), Some(7), "{}", out.said);
        out
    };
    let usual = run("APP_VALUE", "1").linked();
    let cpu = match std::env::consts::ARCH {
        "x86_64" => "x86-64-v2",
        _ if cfg!(target_os = "macos") => "apple-m4",
        _ => "neoverse-n1",
    };
    let other = run("BLOOD_CPU", cpu).linked();
    assert_ne!(other, usual);
    run("BLOOD_KEEP_SYMS", "1").linked();
    run("LIBRARY_PATH", "/nowhere").linked();
    // Each is still there, and one state has them all.
    assert_eq!(run("BLOOD_CPU", cpu).retained(), other);
    assert_eq!(run("APP_VALUE", "2").retained(), usual);
    let state = s.state();

    // Forge keeps nothing about a variable that is not one of Blood's.
    let secret = "correct horse battery staple";
    let digest = blake3::hash(secret.as_bytes());
    for key in ["BLOOD_API_TOKEN", "APP_VALUE"] {
        assert_eq!(run(key, secret).retained(), usual, "{key}");
    }
    let mut dirs = vec![state];
    while let Some(dir) = dirs.pop() {
        for path in files(&dir) {
            if path.is_dir() {
                dirs.push(path);
                continue;
            }
            let text = fs::read(&path).unwrap();
            for part in [
                secret.as_bytes(),
                digest.as_bytes(),
                digest.to_hex().as_bytes(),
            ] {
                assert!(!text.windows(part.len()).any(|w| w == part), "{path:?}");
            }
        }
    }
}

/// Clang compiles the program here, as strict mode depends on what the
/// backend supports. Launchers and names are the same in both modes.
#[test]
fn help_and_errors_have_the_name_blood_gives_the_program() {
    let Some(s) = Scratch::new() else { return };
    s.put(
        "package.blood",
        r#"Package { name: "greet", entry: "greet.main", ffi: Ffi {} }"#,
    );
    s.put("main.blood", &format!("namespace greet\n{GREET}"));
    s.put("hi.blood", GREET);
    let far = s.0.join("a store with spaces");
    for (mode, program) in [
        ("--dev", None),
        ("--release", None),
        ("--dev", Some("hi.blood")),
        ("--release", Some("hi.blood")),
    ] {
        for (arg, code) in [("--help", 0), ("--nope", 2)] {
            let args = ["run", mode].into_iter().chain(program);
            let args: Vec<_> = args.chain(["--", arg]).collect();
            let run = |mut cmd: Command| {
                let out = cmd.args(&args).output().unwrap();
                let said = [&out.stdout[..], &out.stderr]
                    .map(String::from_utf8_lossy)
                    .concat();
                assert!(
                    out.status.code() == Some(code) && said.contains("Usage: "),
                    "{out:?}"
                );
                out
            };
            let forge = |store: Option<&Path>| {
                let mut cmd = s.command(FORGE);
                cmd.args(["blood", "--forge-mode=cache"]);
                if let Some(store) = store {
                    cmd.env("FORGE_STORE", store);
                }
                run(cmd)
            };
            let stock = run(s.command(blood()));
            for actual in [forge(None), forge(None), forge(Some(&far))] {
                assert_eq!(actual.status, stock.status, "{args:?}");
                assert_eq!(
                    stable_run_text(&actual.stdout),
                    stable_run_text(&stock.stdout),
                    "{args:?}"
                );
                assert_eq!(
                    stable_run_text(&actual.stderr),
                    stable_run_text(&stock.stderr),
                    "{args:?}"
                );
            }
        }
    }
    assert_eq!(s.states().len(), 1);
    assert_eq!(fs::read_dir(far.join("blood")).unwrap().count(), 0);
}

/// Blood and its program go on when Forge alone is killed.
#[test]
fn a_killed_build_keeps_its_state_from_the_next() {
    let Some(s) = Scratch::new() else { return };
    let args = ["build", "--release", "-o", "app"];
    s.build(&args).linked();
    let (mut child, input, mut output) = s.serve();
    let mut line = String::new();
    child.kill().unwrap();
    child.wait().unwrap();
    s.put("math.blood", &MATH.replace("== 0", "== 1"));
    s.build(&args).linked();
    assert_eq!(s.total("app"), "total=25\n");
    assert_eq!(s.states().len(), 2);
    drop(input);
    output.read_to_string(&mut line).unwrap();
    assert_eq!(line, "total=20\n");
    // Both are free again.
    s.build(&args).objects();
    assert_eq!(s.states().len(), 2);
    assert_eq!(s.total("app"), "total=25\n");
}

const BUILD: &[&str] = &["build", "--release", "-o", "app"];
const RUN: &[&str] = &["run", "--release", "--", "10", "once"];

/// A signal can end Blood alone. Its compiler jobs keep their database then,
/// even if Forge cannot store what it has to after the build.
#[test]
fn compiler_jobs_that_go_on_keep_their_state() {
    // Blood can reap its jobs on SIGTERM, including on Linux since
    // 0.0.26. Kill the compiler directly so a job outlives it.
    let signal = if cfg!(any(target_os = "macos", target_os = "linux")) {
        libc::SIGKILL
    } else {
        libc::SIGTERM
    };
    jobs_that_go_on(&[
        (BUILD, signal, false),
        (BUILD, signal, true),
        (RUN, signal, true),
    ]);
}

#[test]
#[cfg(target_os = "linux")]
fn forge_propagates_sigterm_and_releases_the_state_after_the_jobs_exit() {
    jobs_that_go_on(&[
        (BUILD, libc::SIGTERM, false),
        (BUILD, libc::SIGTERM, true),
        (RUN, libc::SIGTERM, true),
    ]);
}

#[test]
fn compiler_jobs_of_a_crashed_blood_keep_their_state() {
    jobs_that_go_on(&[(BUILD, libc::SIGABRT, false)]);
}

/// The cases are a command, the signal, and whether Forge has an error after
/// it. SIGTERM is for Forge, any other for Blood, as if it crashed.
fn jobs_that_go_on(cases: &[(&[&str], i32, bool)]) {
    let Some(s) = Scratch::new() else { return };
    let source = s.0.join("held.c");
    fs::write(&source, HELD_CLANG).unwrap();
    let path = std::env::var_os("PATH").unwrap();
    let mut dirs = std::env::split_paths(&path).map(|dir| dir.join("clang"));
    let real = dirs.find(|path| path.is_file()).unwrap();
    let held = s.0.join("clang-held");
    let mut clang = Command::new(&real);
    clang.arg(format!("-DCLANG=\"{}\"", real.display()));
    clang.arg("-o").arg(&held).arg(source);
    assert!(clang.status().unwrap().success());
    let forge = |args: &[&str]| {
        let mut cmd = s.forge(args);
        cmd.env("BLOOD_CC", &held);
        cmd
    };
    built(&mut forge(BUILD)).linked();
    built(&mut forge(RUN)).linked();
    let state = s.state();
    let lock = fs::File::open(state.join("lock")).unwrap();
    let (builds, away) = (state.join("builds"), s.0.join("away"));
    let hold = s.0.join("hold");
    let said = s.0.join("said");

    for (n, &(args, signal, error)) in (2..).zip(cases) {
        let case = format!("{args:?} {signal} {error}");
        s.put("weigh.blood", &WEIGH.replace("* 1", &format!("* {n}")));
        s.put("include/scale.h", &format!("#define SCALE {n}\n"));
        fs::write(&hold, "").unwrap();
        let mut child = forge(args)
            .env("APP_HOLD", &hold)
            .stdout(fs::File::create(s.0.join("printed")).unwrap())
            .stderr(fs::File::create(&said).unwrap())
            .spawn()
            .unwrap();
        let (blood, job) = loop {
            let text = fs::read_to_string(&hold).unwrap();
            if let Some((ids, _)) = text.split_once('\n') {
                let (blood, job) = ids.split_once(' ').unwrap();
                break (blood.parse::<i32>().unwrap(), job.parse::<i32>().unwrap());
            }
            assert!(child.try_wait().unwrap().is_none(), "{case}: no job");
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        if error {
            // Stands in for a disk error, which root would get as well.
            fs::rename(&builds, &away).unwrap();
            fs::write(&builds, "").unwrap();
        }
        let forge_id = child.id() as i32;
        let crash = signal == libc::SIGABRT;
        let to_forge = signal == libc::SIGTERM;
        assert!(
            lock.try_lock().is_err(),
            "{case}: missing lock during compilation"
        );
        // SAFETY: a signal to a child that is still there, or to its child.
        assert_eq!(
            unsafe { libc::kill(if to_forge { forge_id } else { blood }, signal) },
            0
        );
        let start = std::time::Instant::now();
        let end = loop {
            if let Some(end) = child.try_wait().unwrap() {
                break end;
            }
            if start.elapsed().as_secs() >= 30 {
                fs::remove_file(&hold).unwrap();
                let _ = child.kill();
                let _ = child.wait();
                panic!("{case}: Forge did not terminate");
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        let text = fs::read_to_string(&said).unwrap();
        if error {
            assert_eq!(end.code(), Some(1), "{case}: {text}");
            let why = "forge blood: Not a directory";
            assert!(text.contains(why), "{case}: {text}");
            fs::remove_file(&builds).unwrap();
            fs::rename(&away, &builds).unwrap();
        } else if crash {
            assert_eq!(end.code(), Some(128 + signal), "{case}: {text}");
        } else {
            assert_eq!(end.signal(), Some(signal), "{case}: {text}");
        }
        assert!(!text.contains("Building again"), "{case}: {text}");
        assert_eq!(fs::read(s.0.join("printed")).unwrap(), b"", "{case}");

        // SAFETY: signal 0 only asks if the process is there.
        let there = |id| unsafe { libc::kill(id, 0) } == 0;
        assert!(!there(blood), "{case}: Blood goes on");
        let total = format!("total={}\n", 20 * n * n);
        #[cfg(target_os = "linux")]
        if to_forge {
            // Some releases reap the jobs themselves. Others leave them
            // alive. A zombie has already closed its inherited descriptors.
            let jobs: Vec<_> = fs::read_to_string(&hold)
                .unwrap()
                .lines()
                .map(|line| line.split_once(' ').unwrap().1.parse::<i32>().unwrap())
                .collect();
            let running = || {
                jobs.iter().any(|id| {
                    fs::read_to_string(format!("/proc/{id}/stat")).is_ok_and(|s| {
                        s.rsplit_once(") ")
                            .is_some_and(|(_, rest)| !rest.starts_with('Z'))
                    })
                })
            };
            if running() {
                assert!(lock.try_lock().is_err(), "{case}: free with a live job");
            }
            fs::remove_file(&hold).unwrap();
            let start = std::time::Instant::now();
            while running() || lock.try_lock().is_err() {
                assert!(
                    start.elapsed().as_secs() < 30,
                    "{case}: jobs or lock survived"
                );
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            lock.unlock().unwrap();
            built(&mut forge(BUILD)).objects();
            assert_eq!(s.total("app"), total, "{case}");
            assert_eq!(s.states().len(), 1, "{case}");
            continue;
        }
        assert!(there(job), "{case}: the job has ended");
        assert!(lock.try_lock().is_err(), "{case}: the state is free");
        built(&mut forge(BUILD)).objects();
        assert_eq!(s.total("app"), total, "{case}");
        assert_eq!(s.states().len(), 2, "{case}");
        assert!(lock.try_lock().is_err(), "{case}: the state is free");

        fs::remove_file(&hold).unwrap();
        // The last job has it.
        lock.lock().unwrap();
        lock.unlock().unwrap();
        built(&mut forge(BUILD)).objects();
        assert_eq!(s.total("app"), total, "{case}");
        let next = built(&mut forge(RUN));
        next.objects();
        assert_eq!(next.out.stdout, format!("{total}[once]\n").as_bytes());
        assert_eq!(s.states().len(), 2, "{case}");
    }
}

/// What a killed build would publish is older than the next build.
#[test]
fn a_killed_build_publishes_nothing_later() {
    let Some(s) = Scratch::new() else { return };
    let scratch = || {
        let mut all = files(&s.0.join("tmp")).into_iter();
        all.find(|p| p.join("config.json").exists())
    };
    for round in 0.. {
        s.put(
            "weigh.blood",
            &WEIGH.replace("* 1", &format!("* {}", round + 2)),
        );
        let mut child = s
            .forge(&["build", "--release", "-o", "late"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let compiled = |dir: PathBuf| {
            let mut all = files(&dir).into_iter();
            all.any(|p| {
                p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("object-")
            })
        };
        while !scratch().is_some_and(compiled) {
            assert!(child.try_wait().unwrap().is_none(), "no object");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        child.kill().unwrap();
        child.wait().unwrap();
        // The last process of the build has it.
        let mut end = String::new();
        let mut output = child.stdout.take().unwrap();
        output.read_to_string(&mut end).unwrap();
        let dir = scratch().unwrap();
        let linked = dir.join("linked").exists();
        fs::remove_dir_all(dir).unwrap();
        assert_eq!(s.work("late").exists(), linked);
        if !linked {
            break;
        }
        // Too late: the link was over.
        fs::remove_file(s.work("late")).unwrap();
        assert!(round < 9, "a killed build links");
    }
    s.build(&["build", "--release", "-o", "late"]).linked();
}

#[test]
fn old_states_go_when_another_starts() {
    let Some(s) = Scratch::new() else { return };
    let args = ["build", "--release", "-o", "app"];
    s.build(&args).linked();
    let old = s.state();
    let lock = fs::File::options()
        .write(true)
        .open(old.join("lock"))
        .unwrap();
    lock.set_modified(
        std::time::SystemTime::now() - std::time::Duration::from_secs(15 * 24 * 60 * 60),
    )
    .unwrap();
    // Not one that a build still has.
    lock.lock().unwrap();
    s.build(&["--forge-no-embed-ir", "build", "--release", "-o", "app"])
        .linked();
    assert!(old.exists());
    lock.unlock().unwrap();
    s.build(&["--forge-mode=cache", "build", "--release", "-o", "app"])
        .objects();
    assert!(!old.exists());
    s.build(&args).linked();
}

/// Evictions only cost time: not a file outside the store, nor a result.
#[test]
fn a_limit_evicts_the_least_recently_used_state() {
    let Some(s) = Scratch::new() else { return };
    let args = ["build", "--release", "-o", "app"];
    s.build(&args).linked();
    let old = s.state();
    let size = |state: &Path| -> u64 {
        let line = fs::read_to_string(state.join("lock")).unwrap();
        line.split(' ').next().unwrap().parse().unwrap()
    };
    let one = size(&old);
    assert!(one > 1_000_000, "{one}");
    let app = fs::metadata(s.work("app")).unwrap();

    // Another directory, with room for one and a half.
    let limit = (one + one / 2).to_string();
    s.store(&["config", "set", "--max-size", &limit]);
    let there = s.0.join("there");
    fs::rename(s.0.join("work"), &there).unwrap();
    symlink("there", s.0.join("work")).unwrap();
    s.build(&args).linked();
    let new = s.state();
    assert_ne!(new, old);
    assert_eq!(s.total("app"), "total=20\n");
    assert_ne!(fs::metadata(s.work("app")).unwrap().ino(), app.ino());

    // The size of a state is known for a while: this build measures nothing.
    let lock = fs::read(new.join("lock")).unwrap();
    s.build(&args).retained();
    assert_eq!(fs::read(new.join("lock")).unwrap(), lock);
    fs::write(new.join("lock"), format!("{:020} {:020}\n", 7, 7)).unwrap();
    s.build(&args).retained();
    assert!(size(&new) >= one / 2, "{}", size(&new));

    // Not even room for one.
    s.store(&["config", "set", "--max-size", &(one / 2).to_string()]);
    for (rest, total) in [("== 1", "total=25\n"), ("== 0", "total=20\n")] {
        s.put("math.blood", &MATH.replace("== 0", rest));
        s.put("keep.o", "mine");
        // An edit in a database whose size is not known.
        for state in s.states() {
            fs::write(state.join("lock"), "").unwrap();
        }
        let next = s.build(&args);
        next.linked();
        assert!(next.said.contains("above the limit of"), "{}", next.said);
        assert!(s.states().is_empty());
        assert_eq!(s.total("app"), total);
        assert_eq!(fs::read(s.work("keep.o")).unwrap(), b"mine");
    }
    s.store(&["config", "unset", "--max-size"]);
    s.build(&args).linked();
    s.build(&args).retained();
}

#[test]
fn a_running_program_keeps_its_state() {
    let Some(s) = Scratch::new() else { return };
    s.build(&["build", "--release", "-o", "app"]).linked();
    let mut child = s
        .forge(&["run", "--release"])
        .env("APP_WAIT", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    output.read_line(&mut line).unwrap();
    assert_eq!(line, "waiting\n");
    let status = s.store(&["status"]);
    assert!(status.contains("(1 database)"), "{status}");
    let said = s.store(&["gc", "--all"]);
    assert!(
        said.contains("removed 0 Blood databases (0 B); 1 left ("),
        "{said}"
    );
    assert!(said.contains(", 1 in use)"), "{said}");
    assert!(!files(&s.state().join("programs")).is_empty());
    drop(child.stdin.take());
    line.clear();
    output.read_to_string(&mut line).unwrap();
    assert_eq!(line, "total=20\n");
    assert!(child.wait().unwrap().success());
    s.build(&["run", "--release"]).retained();
    let said = s.store(&["gc", "--all"]);
    assert!(said.contains("removed 1 Blood database ("), "{said}");
    assert!(s.states().is_empty());
    assert_eq!(s.total("app"), "total=20\n");
    let out = s.build(&["run", "--release"]);
    out.linked();
    assert_eq!(out.out.stdout, b"total=20\n");
}

/// The limit has room for one and a half, and the program runs throughout.
#[test]
fn a_running_program_does_not_make_each_build_start_over() {
    let Some(s) = Scratch::new() else { return };
    let args = ["build", "--release", "-o", "app"];
    let there = s.0.join("there");
    fs::create_dir_all(there.join("include")).unwrap();
    for name in [
        "package.blood",
        "main.blood",
        "math.blood",
        "weigh.blood",
        "host.c",
        "include/scale.h",
    ] {
        fs::copy(s.work(name), there.join(name)).unwrap();
    }
    s.build(&args).linked();
    let program = s.state();
    let line = fs::read_to_string(program.join("lock")).unwrap();
    let one: u64 = line.split(' ').next().unwrap().parse().unwrap();
    let limit = one + one / 2;
    s.store(&["config", "set", "--max-size", &limit.to_string()]);
    let mut child = s
        .forge(&["run", "--release"])
        .env("APP_WAIT", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    output.read_line(&mut line).unwrap();
    assert_eq!(line, "waiting\n");

    let build = || {
        let other = s.states().into_iter().find(|state| *state != program);
        // It was measured a while ago, so this build applies the limit.
        if let Some(state) = &other {
            fs::write(state.join("lock"), "").unwrap();
        }
        (built(s.forge(&args).current_dir(&there)), other)
    };
    let total = || {
        let out = s.command(there.join("app")).output().unwrap();
        String::from_utf8(out.stdout).unwrap()
    };
    build().0.linked();
    let database = |state: &Path| fs::metadata(state.join("db")).unwrap().ino();
    let mut last = None;
    for _ in 0..2 {
        let (next, state) = build();
        next.retained();
        let found = database(&state.unwrap());
        assert!(last.is_none_or(|last| last == found));
        last = Some(found);
        assert_eq!(total(), "total=20\n");
    }
    // An edit goes on in the same database.
    fs::write(there.join("math.blood"), MATH.replace("== 0", "== 1")).unwrap();
    let (edited, state) = build();
    edited.linked();
    assert_eq!(database(&state.unwrap()), last.unwrap());
    assert_eq!(total(), "total=25\n");
    assert_eq!(s.states().len(), 2);

    drop(child.stdin.take());
    line.clear();
    output.read_to_string(&mut line).unwrap();
    assert_eq!(line, "total=20\n");
    assert!(child.wait().unwrap().success());
    // Its build linked, so the limit applies at once. It was in use last.
    assert_eq!(s.state(), program);
    s.build(&["run", "--release"]).retained();
    build().0.linked();
    assert_ne!(s.state(), program);
    build().0.retained();
    assert_eq!(total(), "total=25\n");
}

/// Ctrl-C is how many programs end. Their state is measured all the same.
#[test]
fn the_limit_applies_after_an_interrupted_program() {
    let Some(s) = Scratch::new() else { return };
    let serve = || {
        let mut cmd = s.forge(&["run", "--release"]);
        cmd.env("APP_WAIT", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0);
        // The parent of the tests may ignore it.
        // SAFETY: `signal` is async-signal-safe.
        unsafe {
            cmd.pre_exec(|| {
                libc::signal(libc::SIGINT, libc::SIG_DFL);
                Ok(())
            });
        }
        let mut child = cmd.spawn().unwrap();
        let mut line = String::new();
        let output = child.stdout.as_mut().unwrap();
        BufReader::new(output).read_line(&mut line).unwrap();
        assert_eq!(line, "waiting\n");
        // SAFETY: the group of a child that was not waited for.
        unsafe { libc::kill(-(child.id() as i32), libc::SIGINT) };
        let out = child.wait_with_output().unwrap();
        assert_eq!(out.status.signal(), Some(libc::SIGINT), "{out:?}");
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    let said = serve();
    assert!(!said.contains("limit"), "{said}");
    let lock = s.state().join("lock");
    let line = fs::read_to_string(&lock).unwrap();
    let one: u64 = line.split(' ').next().unwrap().parse().unwrap();
    assert!(one > 1_000_000, "{one}");
    s.store(&["config", "set", "--max-size", &(one / 2).to_string()]);
    fs::write(&lock, "").unwrap();
    let said = serve();
    assert!(said.contains("above the limit of"), "{said}");
    assert!(s.states().is_empty());
}

/// With a full disk, an eviction deletes a database in place, after the link.
/// Blood refuses what is left of it if Forge is killed meanwhile.
#[test]
fn a_build_starts_over_after_a_killed_eviction() {
    let Some(s) = Scratch::new() else { return };
    let args = ["build", "--release", "-o", "app"];
    s.build(&args).linked();
    fs::remove_file(s.state().join("forge-blood-cc")).unwrap();
    fs::remove_file(s.state().join("db/k2-cache/build/cursor/owner")).unwrap();
    s.build(&args).linked();
    assert_eq!(s.total("app"), "total=20\n");
    s.build(&args).retained();
    // Nor does it bring back what is left of one that was aside.
    let (state, aside) = (s.state(), s.state().join("db.aside"));
    fs::remove_file(state.join("forge-blood-cc")).unwrap();
    fs::rename(state.join("db"), &aside).unwrap();
    fs::remove_file(aside.join("k2-cache/build/cursor/owner")).unwrap();
    s.build(&args).linked();
    assert!(!aside.exists());
    s.build(&args).retained();
}

/// Two builds at once in a directory have a database each. The next build
/// uses the one that an eviction left.
#[test]
fn a_build_finds_the_state_that_an_eviction_left() {
    let Some(s) = Scratch::new() else { return };
    let args = ["build", "--release", "-o", "app"];
    s.build(&args).linked();
    let first = s.state();
    let held = fs::File::open(first.join("lock")).unwrap();
    held.lock().unwrap();
    s.build(&args).linked();
    drop(held);
    let mut both = s.states();
    both.retain(|state| *state != first);
    let line = fs::read_to_string(both[0].join("lock")).unwrap();
    let one: u64 = line.split(' ').next().unwrap().parse().unwrap();
    s.store(&["gc", "--max-size", &(one + one / 2).to_string()]);
    assert_eq!(s.states(), both);
    s.build(&args).retained();
    assert_eq!(s.states(), both);
}

/// The configuration can have another limit than the default one, which must
/// not stand in for it: what it evicts does not come back.
#[test]
fn a_limit_that_cannot_be_read_evicts_nothing() {
    let Some(s) = Scratch::new() else { return };
    let args = ["build", "--release", "-o", "app"];
    let copy = s.copy();
    built(s.forge(&args).current_dir(&copy)).linked();
    let other = s.state();
    s.build(&args).linked();
    s.store(&["config", "set", "--max-size", "100G"]);
    // Together above the default limit, but without a block on the disk.
    for state in s.states() {
        let file = fs::File::create(state.join("db/large")).unwrap();
        file.set_len(6 << 30).unwrap();
        fs::write(state.join("lock"), "").unwrap();
    }
    let edit = |n: u32| {
        s.put("weigh.blood", &WEIGH.replace("* 1", &format!("* {n}")));
        let next = s.build(&args);
        next.linked();
        next.said
    };
    let gc = || {
        let out = s.command(FORGE).args(["store", "gc"]).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stderr).unwrap()
    };
    let config = s.0.join("forge/config.toml");
    let text = fs::read(&config).unwrap();
    let mode = |mode| fs::set_permissions(&config, fs::Permissions::from_mode(mode)).unwrap();
    for (n, broken) in [
        (2, "[store\n"),
        (4, "[store]\nmax_size = \"lots\"\n"),
        (6, ""),
    ] {
        assert!(!edit(n).contains("limit"));
        fs::write(&config, broken).unwrap();
        if broken.is_empty() {
            mode(0);
            if fs::read(&config).is_ok() {
                break; // Root can read any file.
            }
        }
        for said in [edit(n + 1), gc()] {
            assert_eq!(s.states().len(), 2, "{broken:?} {said}");
            assert_eq!(said.matches("no limit applies").count(), 1, "{said}");
            assert!(said.contains("config.toml"), "{said}");
        }
        mode(0o600);
        fs::write(&config, &text).unwrap();
        assert!(!gc().contains("limit"));
    }
    // No configuration at all is no reason to doubt the default limit.
    fs::remove_file(&config).unwrap();
    assert!(!edit(8).contains("limit"));
    assert!(!other.exists());
    s.state();
}

/// `gc` tells what is gone from what the system did not let it delete, and the
/// next one goes on with that.
#[test]
fn what_an_eviction_cannot_delete_is_not_freed() {
    let Some(s) = Scratch::new() else { return };
    let args = ["build", "--release", "-o", "app"];
    s.build(&args).linked();
    let db = s.state().join("db");
    // Nothing goes out of these. The files take no block on the disk.
    for n in 0..3 {
        let dir = db.join(format!("locked-{n}"));
        fs::create_dir(&dir).unwrap();
        let file = fs::File::create(dir.join("file")).unwrap();
        file.set_len(50_000_000).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o500)).unwrap();
        if fs::write(dir.join("root"), "").is_ok() {
            return; // Root can write anywhere.
        }
    }
    let gc = |args: &[&str]| {
        let mut cmd = s.command(FORGE);
        let out = cmd.args(["store", "gc"]).args(args).output().unwrap();
        let text = String::from_utf8(out.stdout).unwrap();
        let line = text.lines().find(|l| l.contains("Blood database"));
        let line = line.unwrap_or_default().to_owned();
        let said = String::from_utf8(out.stderr).unwrap();
        (out.status.code().unwrap(), line, said)
    };
    let (code, line, said) = gc(&["--all"]);
    let freed = line
        .strip_prefix("removed 1 Blood database (")
        .and_then(|rest| rest.split_once(" MB); "));
    let (freed, left) = freed.unwrap_or_else(|| panic!("{line}"));
    let freed: f64 = freed.parse().unwrap();
    assert!(freed > 1.0 && freed < 100.0, "{line}");
    assert_eq!((code, left), (1, "0 left (150.0 MB)"), "{said}");
    assert!(said.contains("cannot delete") && said.contains("150.0 MB"));
    // All the rest is gone, wherever the first failure was.
    let evicted = s.state();
    assert_ne!(evicted, db.parent().unwrap());
    let names: Vec<_> = files(&evicted)
        .into_iter()
        .map(|p| p.file_name().unwrap().to_str().unwrap().to_owned())
        .collect();
    assert_eq!(names, ["locked-0", "locked-1", "locked-2"]);
    assert!(s.store(&["status"]).contains("150.0 MB / 10.74 GB"));

    // No other state goes for it, and no collection says that it is gone.
    s.build(&args).linked();
    let (code, line, said) = gc(&[]);
    assert!(
        line.starts_with("removed 0 Blood databases (0 B); 1 left ("),
        "{line}"
    );
    assert!(code == 1 && said.contains("150.0 MB"), "{said}");
    assert!(evicted.exists());
    // The next build that applies the limit can delete it now.
    for dir in files(&evicted) {
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).unwrap();
    }
    s.put("weigh.blood", &WEIGH.replace("* 1", "* 2"));
    s.build(&args).linked();
    assert!(!evicted.exists());
    let (code, line, said) = gc(&[]);
    assert!(
        line.starts_with("removed 0 Blood databases (0 B); 1 left ("),
        "{line}"
    );
    assert_eq!((code, said.as_str()), (0, ""));
}

/// A read-only database cannot even move out of its state. It stays, and the
/// others do not make room for it.
#[test]
fn a_database_that_cannot_go_takes_no_other_one_along() {
    let Some(s) = Scratch::new() else { return };
    let args = ["build", "--release", "-o", "app"];
    s.build(&args).linked();
    let stuck = s.state();
    let mode = |mode| fs::set_permissions(stuck.join("db"), fs::Permissions::from_mode(mode));
    mode(0o500).unwrap();
    if fs::write(stuck.join("db/root"), "").is_ok() {
        return; // Root can write anywhere.
    }
    let copy = s.copy();
    let build = || built(s.forge(&args).current_dir(&copy));
    build().linked();
    // The first one is the least recently used, and all three are too much.
    let one = recorded(&stuck).unwrap();
    s.store(&["config", "set", "--max-size", &(one * 3 / 2).to_string()]);
    let weigh = |n: u32| {
        let text = WEIGH.replace("* 1", &format!("* {n}"));
        fs::write(copy.join("weigh.blood"), text).unwrap();
    };
    for n in 2..4 {
        weigh(n);
        build().linked();
        build().retained();
        assert!(!stuck.join("forge-blood-cc").is_symlink());
        // Whoever builds there has to do without a state.
        s.build(&args).linked();
        assert_eq!(s.states().len(), 2);
    }
    // A command does not even spare the last one.
    let gc = s.command(FORGE).args(["store", "gc"]).output().unwrap();
    build().retained();
    let said = String::from_utf8(gc.stderr).unwrap();
    assert!(gc.status.code() == Some(1) && said.contains("cannot delete"));
    mode(0o700).unwrap();
    s.store(&["gc"]);
    assert!(!stuck.exists());
    build().retained();
}

/// Only an error in the limit itself, or in the whole file, hides the limit.
#[test]
fn another_setting_does_not_cost_the_limit() {
    let Some(s) = Scratch::new() else { return };
    let args = ["build", "--release", "-o", "app"];
    s.store(&["config", "set", "--max-size", "1M"]);
    let config = s.0.join("forge/config.toml");
    let text = fs::read_to_string(&config).unwrap();
    fs::write(&config, format!("{text}incr_max_size = \"lots\"\n")).unwrap();
    let said = s.build(&args).said;
    assert!(said.contains("are above the limit of 1.0 MB"), "{said}");
    assert!(!said.contains("no limit applies"), "{said}");
    assert!(s.states().is_empty());
}

#[test]
fn a_shared_store_keeps_no_state() {
    let Some(s) = Scratch::new() else { return };
    let dir = s.0.join("store/blood");
    fs::create_dir_all(&dir).unwrap();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o770)).unwrap();
    for _ in 0..2 {
        s.build(&["build", "--release", "-o", "app"]).linked();
    }
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
    // Nor does a link to a directory elsewhere.
    let far = s.0.join("far");
    fs::rename(&dir, &far).unwrap();
    fs::set_permissions(&far, fs::Permissions::from_mode(0o700)).unwrap();
    symlink(&far, &dir).unwrap();
    for _ in 0..2 {
        s.build(&["build", "--release", "-o", "app"]).linked();
    }
    assert_eq!(fs::read_dir(&far).unwrap().count(), 0);
}
