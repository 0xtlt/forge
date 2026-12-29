//! Exercise the real driver with a private store and a short launcher path.
#![cfg(unix)]
mod blood;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "blood/leases.rs"]
mod leases;

use std::fs;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;

struct Package(PathBuf);

impl Drop for Package {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Package {
    fn new(name: &str) -> Option<Self> {
        blood::compiler()?;
        let dir = Path::new("/tmp").join(format!("fbc-{}-{name}", std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
        let package = Self(dir);
        fs::create_dir(package.0.join("work")).unwrap();
        for (file, source) in [
            ("package.blood", include_str!("blood/package.blood")),
            ("main.blood", include_str!("blood/main.blood")),
            ("math.blood", include_str!("blood/math.blood")),
        ] {
            fs::write(package.0.join("work").join(file), source).unwrap();
        }
        Some(package)
    }

    fn forge(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        for (key, _) in std::env::vars_os() {
            if key != "FORGE_BLOOD_BIN"
                && ["FORGE_", "__FORGE_", "BLOOD_", "B2_"]
                    .iter()
                    .any(|prefix| key.to_string_lossy().starts_with(prefix))
            {
                cmd.env_remove(key);
            }
        }
        #[cfg(target_os = "macos")]
        blood::use_xcode(&mut cmd);
        cmd.current_dir(self.0.join("work"))
            .env("HOME", &self.0)
            .env("FORGE_HOME", self.0.join("home"))
            .env("FORGE_STORE", self.0.join("store"))
            .env("XDG_CACHE_HOME", self.0.join("cache"))
            .env("BLOOD_JOBS", "2")
            .env("FORGE_THREADS", "2")
            .env("BLOOD_CALLS", "off")
            .args(["blood", "--forge-explain"]);
        cmd
    }
}

fn only_dir(dir: &Path) -> PathBuf {
    let mut dirs = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_dir());
    let first = dirs.next().unwrap();
    assert!(dirs.next().is_none());
    first
}

#[test]
fn blood_relinks_a_program_that_lost_execute_permission() {
    let Some(p) = Package::new("run") else { return };
    let run = || {
        let out = p
            .forge()
            .args(["--forge-mode=forge", "run", "--release", "--", "10"])
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{log}");
        assert_eq!(out.stdout, b"total=20\n");
        log.contains("of the retained product")
    };
    assert!(!run());
    assert!(run());
    let state = only_dir(&p.0.join("store/blood"));
    let dir = only_dir(&state.join("programs"));
    let image = fs::read_dir(dir).unwrap().next().unwrap().unwrap().path();
    fs::set_permissions(image, fs::Permissions::from_mode(0o600)).unwrap();
    assert!(!run());
    assert!(run());
}

#[test]
fn blood_opaque_clang_jobs_bypass_both_caches() {
    let Some(p) = Package::new("cc") else { return };
    for _ in 0..2 {
        let out = p
            .forge()
            .env("CC_PRINT_OPTIONS", "1")
            .args(["--forge-mode=cache", "build", "--release", "-o", "app"])
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{log}");
        assert!(log.contains("Clang compiled (uncached)"), "{log}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn blood_skips_a_non_executable_shadow_of_versioned_clang() {
    use std::os::unix::fs::symlink;
    let Some(p) = Package::new("path") else {
        return;
    };
    let first = p.0.join("first");
    let last = p.0.join("last");
    fs::create_dir(&first).unwrap();
    fs::create_dir(&last).unwrap();
    let path = std::env::var_os("PATH").unwrap();
    let Some(clang) = std::env::split_paths(&path)
        .map(|d| d.join("clang"))
        .find(|f| f.is_file())
    else {
        return;
    };
    fs::write(first.join("clang-9876"), b"").unwrap();
    symlink(clang.canonicalize().unwrap(), last.join("clang-9876")).unwrap();
    let dirs = [first, last]
        .into_iter()
        .chain(std::env::split_paths(&path));
    let out = p
        .forge()
        .env("PATH", std::env::join_paths(dirs).unwrap())
        .args(["--forge-mode=forge", "build", "--release", "-o", "app"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

// Each Linux test owns its installation. Importing the standard library into
// another database can add hard links and change ctime during a test.
fn release(name: &str) -> Option<(Package, Command)> {
    release_at(name, None)
}

fn release_at(name: &str, entry: Option<&str>) -> Option<(Package, Command)> {
    let p = Package::new(name)?;
    let mut cmd = p.forge();
    if cfg!(target_os = "linux") {
        let path = std::env::var_os("PATH").unwrap();
        let blood = std::env::var_os("FORGE_BLOOD_BIN")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::split_paths(&path)
                    .map(|d| d.join("blood"))
                    .find(|f| f.is_file())
                    .unwrap()
            });
        let blood = blood.canonicalize().unwrap();
        let bin = p.0.join("bin");
        fs::create_dir(&bin).unwrap();
        fs::copy(&blood, bin.join("blood")).unwrap();
        assert!(
            Command::new("cp")
                .arg("-R")
                .arg(blood.with_file_name("std-store"))
                .arg(&bin)
                .status()
                .unwrap()
                .success()
        );
        let dirs = std::iter::once(bin.clone()).chain(std::env::split_paths(&path));
        cmd.env("PATH", std::env::join_paths(dirs).unwrap())
            .env("FORGE_BLOOD_BIN", bin.join("blood"));
    }
    cmd.args(["--forge-mode=forge", "build"])
        .args(entry)
        .args(["--release", "-o", "app"]);
    Some((p, cmd))
}

#[test]
fn standalone_release_rechecks_source_bytes_and_the_product() {
    let Some((p, mut build)) = release("standalone") else {
        return;
    };
    let work = p.0.join("work");
    let mut check = |expected: &[u8]| {
        let out = build.output().unwrap();
        assert!(out.status.success(), "{out:?}");
        assert_eq!(out.stdout, b"ok: built app.main -> app\n");
        let run = Command::new(work.join("app")).arg("10").output().unwrap();
        assert!(run.status.success());
        assert_eq!(run.stdout, expected);
        String::from_utf8(out.stderr).unwrap()
    };
    check(b"total=20\n");
    check(b"total=20\n");
    let log = check(b"total=20\n");
    if cfg!(target_os = "linux") {
        assert!(log.contains(SHORTCUT), "{log}");
    }
    let math = work.join("math.blood");
    let stamp = math.metadata().unwrap().modified().unwrap();
    let edited = fs::read_to_string(&math).unwrap().replace("== 0", "== 1");
    fs::write(&math, edited).unwrap();
    fs::File::open(&math).unwrap().set_modified(stamp).unwrap();
    let log = check(b"total=25\n");
    assert!(
        !log.contains(SHORTCUT)
            && log.contains("Forge compiled")
            && !log.contains("of the retained product"),
        "{log}"
    );
    check(b"total=25\n");
    fs::write(work.join("app"), b"broken").unwrap();
    check(b"total=25\n");
    fs::write(work.join("broken.blood"), b"not a declaration").unwrap();
    assert!(!build.output().unwrap().status.success());
}

const SHORTCUT: &str = "unchanged package inputs verified";

#[cfg(target_os = "linux")]
mod standalone {
    use super::*;
    use std::os::unix::fs::{FileExt, MetadataExt, symlink};

    #[track_caller]
    fn build(cmd: &mut Command) -> String {
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{out:?}");
        assert_eq!(out.stdout, b"ok: built app.main -> app\n");
        String::from_utf8(out.stderr).unwrap()
    }

    #[track_caller]
    fn warm(cmd: &mut Command) {
        for _ in 0..3 {
            let log = build(cmd);
            if log.contains(SHORTCUT) {
                assert!(log.contains("of the retained product"), "{log}");
                return;
            }
        }
        panic!("no verified shortcut for an unchanged release");
    }

    #[track_caller]
    fn relink(cmd: &mut Command) {
        let app = cmd.get_current_dir().unwrap().join("app");
        // Keep the old inode live so the filesystem cannot recycle it.
        let old = fs::File::open(&app).unwrap();
        let log = build(cmd);
        assert!(!log.contains(SHORTCUT), "{log}");
        assert!(
            log.lines().any(|l| l.ends_with("at Blood's native link")),
            "{log}"
        );
        assert_ne!(old.metadata().unwrap().ino(), app.metadata().unwrap().ino());
    }

    fn workspace(name: &str) -> Option<(Package, Command)> {
        let (p, mut cmd) = release_at(name, Some("app.main"))?;
        let search = p.0.join("lib");
        fs::create_dir(&search).unwrap();
        cmd.env("LIBRARY_PATH", &search);
        cmd.env("BLOOD_DIR", p.0.join("bin"));
        let work = p.0.join("work");
        let app = work.join("apps/counter");
        let lib = work.join("pkg/math/calc");
        fs::create_dir_all(&app).unwrap();
        fs::create_dir_all(&lib).unwrap();
        fs::rename(work.join("main.blood"), app.join("main.blood")).unwrap();
        let math = lib.join("math.blood");
        fs::rename(work.join("math.blood"), &math).unwrap();
        fs::write(work.join("package.blood"), "Package { name: \"root\" }\n").unwrap();
        fs::write(
            work.join("workspace.blood"),
            "Workspace { members: [\"apps/*\", \"pkg/**\"] }\n",
        )
        .unwrap();
        fs::write(
            app.join("package.blood"),
            r#"Package {
    name: "counter"
    entry: "app.main"
    deps: [Dep { name: "calc" }]
}"#,
        )
        .unwrap();
        fs::write(lib.join("package.blood"), "Package { name: \"calc\" }\n").unwrap();
        Some((p, cmd))
    }

    // The workspace shortcut requires a versioned ELF pair in one
    // directory. Check the installed tools independently of Forge's log.
    #[cfg(target_arch = "x86_64")]
    fn workspace_pair() -> Option<()> {
        use std::io::Read;
        let path = std::env::var_os("PATH")?;
        let dirs: Vec<_> = std::env::split_paths(&path).collect();
        if dirs.iter().any(|d| !d.is_absolute()) {
            return None;
        }
        let executable = |p: &Path| {
            p.metadata()
                .is_ok_and(|m| m.is_file() && m.mode() & 0o111 != 0)
        };
        let mut newest = None;
        for dir in &dirs {
            for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
                if let Some(version) = entry
                    .file_name()
                    .to_str()
                    .and_then(|s| s.strip_prefix("clang-"))
                    .and_then(|s| s.parse::<u32>().ok())
                    && newest.as_ref().is_none_or(|(n, _)| version > *n)
                    && executable(&entry.path())
                {
                    newest = Some((version, entry.path()));
                }
            }
        }
        let (version @ 16..=23, clang) = newest? else {
            return None;
        };
        let lld = (16..=23).rev().find_map(|v| {
            dirs.iter()
                .map(|d| d.join(format!("ld.lld-{v}")))
                .find(|p| executable(p))
        })?;
        let name = format!("ld.lld-{version}");
        if lld != clang.with_file_name(&name) {
            return None;
        }
        for path in [&clang, &lld] {
            let mut magic = [0; 4];
            fs::File::open(path).ok()?.read_exact(&mut magic).ok()?;
            if &magic != b"\x7fELF" {
                return None;
            }
        }
        let result = Command::new(clang)
            .arg("--target=x86_64-unknown-linux-gnu")
            .arg(format!("-print-prog-name={name}"))
            .arg("-v")
            .output()
            .ok()?;
        let verbose = String::from_utf8_lossy(&result.stderr);
        (result.status.success()
            && result.stdout == format!("{}\n", lld.display()).as_bytes()
            && ![
                "Configuration file:",
                "configuration file directory:",
                "warning:",
                "error:",
            ]
            .iter()
            .any(|s| verbose.contains(s)))
        .then_some(())
    }

    fn check_workspace_fallback(p: &Package, cmd: &mut Command) {
        for _ in 0..2 {
            let log = build(cmd);
            assert!(!log.contains(SHORTCUT), "{log}");
        }
        let out = Command::new(p.0.join("work/app"))
            .arg("10")
            .output()
            .unwrap();
        assert!(out.status.success());
        assert_eq!(out.stdout, b"total=20\n");
    }

    #[cfg(target_arch = "x86_64")]
    fn shortcut_workspace(name: &str) -> Option<(Package, Command)> {
        workspace_pair()?;
        let (p, mut cmd) = workspace(name)?;
        if !leases::supported(&p.0.join("work/apps/counter/main.blood")) {
            check_workspace_fallback(&p, &mut cmd);
            return None;
        }
        Some((p, cmd))
    }

    #[test]
    fn local_workspace_can_build_without_a_shortcut() {
        let Some((p, mut cmd)) = workspace("ordinary") else {
            return;
        };
        // A compiler override also exercises the fallback on a host with
        // a matching pair. Other architectures always use the frontend.
        #[cfg(target_arch = "x86_64")]
        if workspace_pair().is_some() {
            cmd.env("BLOOD_CC", "clang");
        }
        check_workspace_fallback(&p, &mut cmd);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn workspace_distinguishes_lld_version_and_honors_each_reproduction_request() {
        let Some((p, mut cmd)) = shortcut_workspace("lld-env") else {
            return;
        };
        cmd.env_remove("LLD_VERSION").env_remove("LLD_REPRODUCE");
        warm(&mut cmd);
        let version = "forge-blood-version-test";
        relink(cmd.env("LLD_VERSION", version));
        let image = fs::read(p.0.join("work/app")).unwrap();
        assert!(
            image
                .windows(version.len())
                .any(|window| window == version.as_bytes())
        );
        warm(&mut cmd);
        warm(cmd.env_remove("LLD_VERSION"));
        let archive = p.0.join("reproduce.tar");
        cmd.env("LLD_REPRODUCE", &archive);
        for _ in 0..2 {
            relink(&mut cmd);
            assert!(archive.metadata().unwrap().len() > 512);
            fs::remove_file(&archive).unwrap();
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn local_workspace_rejects_a_repaired_image_after_a_coordinated_source_edit() {
        use std::os::fd::AsRawFd;
        use std::process::Stdio;
        use std::time::{Duration, Instant};

        let Some((p, mut cmd)) = shortcut_workspace("race") else {
            return;
        };
        warm(&mut cmd);
        let work = p.0.join("work");
        let exe = work.join("app");
        let image = fs::read(&exe).unwrap();
        fs::write(&exe, b"damaged").unwrap();

        // Opening the receipt is after the first inventory and before
        // opening the image. A write lease makes this a deterministic
        // barrier without a sleep or a test hook in the compiler.
        let state = only_dir(&p.0.join("store/blood"));
        let build = only_dir(&state.join("builds"));
        let barrier = fs::File::options()
            .read(true)
            .write(true)
            .open(build.join("unchanged"))
            .unwrap();
        let fd = barrier.as_raw_fd();
        const SETSIG: libc::c_int = 10; // F_SETSIG on Linux x86-64.
        // SAFETY: fd stays open until the lease is dropped below.
        unsafe {
            assert_eq!(libc::fcntl(fd, SETSIG, libc::SIGURG), 0);
            assert_eq!(libc::fcntl(fd, libc::F_SETLEASE, libc::F_WRLCK), 0);
        }
        let mut child = cmd
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let start = Instant::now();
        // SAFETY: a query on the same live descriptor.
        while unsafe { libc::fcntl(fd, libc::F_GETLEASE) } == libc::F_WRLCK {
            assert!(
                child.try_wait().unwrap().is_none(),
                "did not check the receipt"
            );
            if start.elapsed() > Duration::from_secs(15) {
                drop(barrier);
                let _ = child.kill();
                let _ = child.wait();
                panic!("receipt barrier was not reached");
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let math = work.join("pkg/math/calc/math.blood");
        let old = fs::read_to_string(&math).unwrap();
        fs::write(&math, old.replace("== 0", "== 1")).unwrap();
        fs::write(&exe, image).unwrap();
        drop(barrier);
        let out = child.wait_with_output().unwrap();
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && !log.contains(SHORTCUT), "{log}");
        let out = Command::new(exe).arg("10").output().unwrap();
        assert!(out.status.success());
        assert_eq!(out.stdout, b"total=25\n");
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn local_workspace_rechecks_dependencies_members_and_the_retained_image() {
        let Some((p, mut cmd)) = shortcut_workspace("local") else {
            return;
        };
        let work = p.0.join("work");
        let lib = work.join("pkg/math/calc");
        let math = lib.join("math.blood");
        let search = p.0.join("lib");
        let exe = work.join("app");
        let check = |expected: &[u8]| {
            let out = Command::new(&exe).arg("10").output().unwrap();
            assert!(out.status.success());
            assert_eq!(out.stdout, expected);
        };
        warm(&mut cmd);
        check(b"total=20\n");
        let before = exe.metadata().unwrap();
        assert!(build(&mut cmd).contains(SHORTCUT));
        let after = exe.metadata().unwrap();
        assert_eq!(
            (before.ino(), before.ctime(), before.ctime_nsec()),
            (after.ino(), after.ctime(), after.ctime_nsec())
        );
        // A new installation or manifest at the same path must invalidate
        // the shortcut, even when its bytes and mtime haven't changed.
        for path in [
            p.0.join("bin/blood"),
            work.join("workspace.blood"),
            work.join("package.blood"),
        ] {
            let copy = path.with_extension("new");
            fs::copy(&path, &copy).unwrap();
            fs::File::open(&copy)
                .unwrap()
                .set_modified(path.metadata().unwrap().modified().unwrap())
                .unwrap();
            fs::rename(copy, path).unwrap();
            relink(&mut cmd);
            warm(&mut cmd);
        }
        let stamp = math.metadata().unwrap().modified().unwrap();
        fs::write(
            &math,
            fs::read_to_string(&math).unwrap().replace("== 0", "== 1"),
        )
        .unwrap();
        fs::File::open(&math).unwrap().set_modified(stamp).unwrap();
        relink(&mut cmd);
        check(b"total=25\n");
        warm(&mut cmd);
        relink(cmd.env("SOURCE_DATE_EPOCH", "12"));
        warm(&mut cmd);
        // A new library can shadow the previous choice on a stable search path.
        fs::write(search.join("libm.a"), b"!<arch>\n").unwrap();
        relink(&mut cmd);
        warm(&mut cmd);
        // A directory override must still name this verified installation.
        assert!(!build(cmd.env("BLOOD_DIR", &work)).contains(SHORTCUT));
        warm(cmd.env("BLOOD_DIR", p.0.join("bin")));
        let another = work.join("apps/other");
        fs::create_dir(&another).unwrap();
        fs::write(
            another.join("package.blood"),
            "Package { name: \"other\" }\n",
        )
        .unwrap();
        fs::write(
            another.join("other.blood"),
            "namespace other\npub fn value() -> u8 { 1 }\n",
        )
        .unwrap();
        relink(&mut cmd);
        warm(&mut cmd);
        let stamp = exe.metadata().unwrap().modified().unwrap();
        let image = fs::File::options().write(true).open(&exe).unwrap();
        image.write_all_at(b"broken", 0).unwrap();
        image.set_modified(stamp).unwrap();
        drop(image);
        relink(&mut cmd);
        check(b"total=25\n");
        warm(&mut cmd);
        // A conservative refusal must still let Blood reuse its own
        // native receipt. An opaque-looking literal exercises that path.
        let prior = fs::read_to_string(&math).unwrap();
        fs::write(
            &math,
            format!("{prior}\npriv fn text() -> str {{ \"@embed\" }}\n"),
        )
        .unwrap();
        for _ in 0..2 {
            assert!(!build(&mut cmd).contains(SHORTCUT));
        }
        let log = build(&mut cmd);
        assert!(
            log.contains("of the retained product") && !log.contains(SHORTCUT),
            "{log}"
        );
        fs::write(&math, prior).unwrap();
        warm(&mut cmd);
        fs::write(lib.join("broken.blood"), "not a declaration").unwrap();
        let failed = cmd.output().unwrap();
        assert!(!failed.status.success());
        assert!(!String::from_utf8_lossy(&failed.stderr).contains(SHORTCUT));
    }

    #[test]
    fn interactive_build_keeps_the_native_receipt() {
        use std::io::IsTerminal;

        let Some((p, mut cmd)) = release("terminal") else {
            return;
        };
        warm(&mut cmd);
        let app = p.0.join("work/app");
        let old = fs::File::open(&app).unwrap();
        // A terminal on either stream leaves the live report to Blood.
        let tty = fs::File::options()
            .read(true)
            .write(true)
            .open("/dev/ptmx")
            .unwrap();
        assert!(tty.is_terminal());
        let out = cmd.stdout(tty).output().unwrap();
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{log}");
        assert!(!log.contains(SHORTCUT), "{log}");
        assert!(log.contains("of the retained product"), "{log}");
        assert_eq!(old.metadata().unwrap().ino(), app.metadata().unwrap().ino());
        cmd.stdout(std::process::Stdio::piped());
        assert!(build(&mut cmd).contains(SHORTCUT));
    }

    #[test]
    fn standalone_product_mode_must_match() {
        let Some((p, mut cmd)) = release("mode") else {
            return;
        };
        warm(&mut cmd);
        let app = p.0.join("work/app");
        let mode = app.metadata().unwrap().mode() & 0o7777;
        assert_ne!(mode & 0o100, 0);
        // Keep owner execute and all the bytes. Change only group read.
        fs::set_permissions(&app, fs::Permissions::from_mode(mode ^ 0o040)).unwrap();
        relink(&mut cmd);
        assert_eq!(app.metadata().unwrap().mode() & 0o7777, mode);
        warm(&mut cmd);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn bounds_trap_reports_the_callers_frame_address() {
        let Some((p, mut cmd)) = release("bounds") else {
            return;
        };
        let work = p.0.join("work");
        fs::write(
            work.join("main.blood"),
            r#"namespace app

@inline(never)
priv fn at_index(bytes: [u8], n: u64) -> u8 {
    bytes[n]
}

pub fn main() -> u8 needs { std.sys.Env } {
    let n = std.num.parse_u64(std.sys.Env.arg(0) ?? "0") ?? 0u64
    let bytes: [u8; 3] = [0u8; 3]
    at_index(bytes[0..3], n)
}
"#,
        )
        .unwrap();
        let log = build(cmd.env("BLOOD_KEEP_SYMS", "1"));
        assert!(log.contains("Forge compiled"), "{log}");
        let out = Command::new(work.join("app"))
            .arg("9")
            .env("BLOOD_BACKTRACE", "1")
            .output()
            .unwrap();
        let trace = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(101), "{trace}");
        assert!(trace.contains("bounds_check"), "{trace}");
        let first = trace
            .lines()
            .find(|line| line.trim_start().starts_with("#0 "));
        assert_eq!(
            first.and_then(|line| line.split_whitespace().nth(1)),
            Some("counter_app.at_index"),
            "{trace}"
        );
    }

    #[test]
    fn linker_replaced_on_the_same_path() {
        let Some((p, mut cmd)) = release("linker") else {
            return;
        };
        let path = std::env::var_os("PATH").unwrap();
        let tools = (16..=23)
            .rev()
            .map(|n| format!("ld.lld-{n}"))
            .chain(["ld.lld".to_string(), "ld".to_string()]);
        let tool = tools
            .flat_map(|name| std::env::split_paths(&path).map(move |d| d.join(&name)))
            .find(|f| {
                f.metadata()
                    .is_ok_and(|m| m.is_file() && m.mode() & 0o111 != 0)
            })
            .unwrap();
        let linker = p.0.join("bin").join(tool.file_name().unwrap());
        fs::copy(&tool, &linker).unwrap();
        fs::set_permissions(&linker, fs::Permissions::from_mode(0o700)).unwrap();
        // Change just the trailing byte, preserving path, size and mtime.
        let replace = |tag: u8| {
            let f = fs::File::options().write(true).open(&linker).unwrap();
            f.write_all_at(&[tag], tool.metadata().unwrap().len())
                .unwrap();
        };
        replace(1);
        let stamp = linker.metadata().unwrap().modified().unwrap();
        warm(&mut cmd);
        replace(2);
        fs::File::open(&linker)
            .unwrap()
            .set_modified(stamp)
            .unwrap();
        relink(&mut cmd);
        warm(&mut cmd);
        // Same bytes under a new canonical path must also invalidate.
        let copy = p.0.join("replacement");
        fs::copy(&linker, &copy).unwrap();
        fs::remove_file(&linker).unwrap();
        symlink(copy, linker).unwrap();
        relink(&mut cmd);
    }

    fn environment(key: &str, value: &str) {
        let Some((_p, mut cmd)) = release(key) else {
            return;
        };
        warm(cmd.env_remove(key));
        relink(cmd.env(key, value));
        warm(&mut cmd);
        relink(cmd.env_remove(key));
    }

    #[test]
    fn ld_library_path() {
        environment("LD_LIBRARY_PATH", "/nonexistent");
    }

    #[test]
    fn ld_run_path() {
        environment("LD_RUN_PATH", "/nonexistent");
    }

    #[test]
    fn source_date_epoch() {
        environment("SOURCE_DATE_EPOCH", "1700000000");
    }

    #[test]
    fn tz() {
        environment("TZ", "UTC");
    }

    fn pointer(name: &str, location: &str) {
        let Some((p, mut cmd)) = release(name) else {
            return;
        };
        let dir = p.0.join(location);
        fs::create_dir_all(&dir).unwrap();
        symlink(p.0.join("bin/std-store"), dir.join("std-store-active")).unwrap();
        warm(&mut cmd);
        let pointer = dir.join("std-store.current");
        fs::write(&pointer, "std-store-active\n").unwrap();
        relink(&mut cmd);
        assert!(!build(&mut cmd).contains(SHORTCUT));
        fs::remove_file(pointer).unwrap();
        warm(&mut cmd);
    }

    #[test]
    fn standard_store_pointer_beside_binary() {
        pointer("bin-pointer", "bin");
    }

    #[test]
    fn standard_store_pointer_in_share() {
        pointer("share-pointer", "share/blood");
    }

    #[test]
    fn standard_project_files_do_not_hide_source_edits() {
        let Some((p, mut cmd)) = release("entries") else {
            return;
        };
        let work = p.0.join("work");
        fs::create_dir(work.join(".git")).unwrap();
        for name in [
            ".git/HEAD",
            ".gitignore",
            ".gitattributes",
            "README.md",
            "AGENTS.md",
        ] {
            fs::write(work.join(name), "project\n").unwrap();
        }
        warm(&mut cmd);
        fs::write(work.join(".git/ignored.blood"), "not a declaration").unwrap();
        fs::write(work.join("README.md"), "edited\n").unwrap();
        assert!(build(&mut cmd).contains(SHORTCUT));
        fs::write(work.join("invalid.blood"), "not a declaration").unwrap();
        let out = cmd.output().unwrap();
        assert!(!out.status.success());
        assert!(!String::from_utf8_lossy(&out.stderr).contains(SHORTCUT));
    }

    #[test]
    fn explicit_entry_tracks_nested_sources_and_package_boundaries() {
        let Some((p, mut cmd)) = release_at("entry", Some("app.main")) else {
            return;
        };
        cmd.env("BLOOD_TOOLCHAIN", "local")
            .env("BLOOD_TOOLCHAIN_AUTO", "0");
        let work = p.0.join("work");
        fs::write(
            work.join("package.blood"),
            "/// Standalone commands.\nPackage {\n    name: \"tools\"\n    caps: [.Fs, .Process, .Clock, .Env, .Stdio]\n}\n",
        ).unwrap();
        fs::write(work.join("unlinked.c"), "/* no native inputs */\n").unwrap();
        let src = work.join("lib");
        fs::create_dir(&src).unwrap();
        let math = src.join("math.blood");
        fs::rename(work.join("math.blood"), &math).unwrap();
        let source = fs::read_to_string(&math).unwrap();
        let source = format!("{source}\n@derive(Copy) priv struct Pair {{ a: u64, b: u64 }}\n");
        fs::write(&math, &source).unwrap();
        let nested = work.join("nested");
        fs::create_dir(&nested).unwrap();
        fs::write(nested.join("package.blood"), "Package { name: \"nested\" }").unwrap();
        fs::write(nested.join("invalid.blood"), "not a declaration").unwrap();
        assert!(!build(&mut cmd).contains(SHORTCUT));
        assert!(build(&mut cmd).contains(SHORTCUT));
        let stamp = math.metadata().unwrap().modified().unwrap();
        fs::write(&math, source.replace("== 0", "== 1")).unwrap();
        fs::File::open(&math).unwrap().set_modified(stamp).unwrap();
        relink(&mut cmd);
        let out = Command::new(work.join("app")).arg("10").output().unwrap();
        assert!(out.status.success());
        assert_eq!(out.stdout, b"total=25\n");
        warm(&mut cmd);
        fs::remove_file(nested.join("package.blood")).unwrap();
        let out = cmd.output().unwrap();
        assert!(!out.status.success());
        assert!(!String::from_utf8_lossy(&out.stderr).contains(SHORTCUT));
    }

    #[test]
    fn standard_pack_links_are_neutral_but_changed_bytes_invalidate() {
        let Some((p, mut cmd)) = release("packs") else {
            return;
        };
        // A harmless extra pack lets us test replacement without corrupting
        // the compiler's own database.
        let pack = p.0.join("bin/std-store/memo.pack");
        fs::write(&pack, b"first").unwrap();
        let stamp = pack.metadata().unwrap().modified().unwrap();
        assert!(!build(&mut cmd).contains(SHORTCUT));
        assert!(build(&mut cmd).contains(SHORTCUT));
        fs::hard_link(&pack, p.0.join("imported")).unwrap();
        assert!(build(&mut cmd).contains(SHORTCUT));
        fs::write(&pack, b"other").unwrap();
        fs::File::open(&pack).unwrap().set_modified(stamp).unwrap();
        relink(&mut cmd);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn direct_link_checks_the_edited_objects_and_respects_a_driver_override() {
        let Some((p, mut cmd)) = release("direct") else {
            return;
        };
        let path = std::env::var_os("PATH").unwrap();
        let tool = |name: &str| {
            std::env::split_paths(&path)
                .map(|dir| dir.join(name))
                .find(|f| {
                    f.metadata()
                        .is_ok_and(|m| m.is_file() && m.mode() & 0o111 != 0)
                })
        };
        let Some((clang, lld)) = (16..=23)
            .rev()
            .find_map(|v| Some((tool(&format!("clang-{v}"))?, tool(&format!("ld.lld-{v}"))?)))
        else {
            return;
        };
        // Choose a matching pair regardless of other versions on PATH.
        let bin = p.0.join("bin");
        symlink(clang.canonicalize().unwrap(), bin.join("clang-23")).unwrap();
        symlink(lld.canonicalize().unwrap(), bin.join("ld.lld-23")).unwrap();
        let first = build(&mut cmd);
        assert!(first.contains("direct LLD"), "{first}");
        warm(&mut cmd);
        let work = p.0.join("work");
        let math = work.join("math.blood");
        let source = fs::read_to_string(&math).unwrap();
        fs::write(&math, source.replace("== 0", "== 1")).unwrap();
        let log = build(&mut cmd);
        assert!(
            log.contains("direct LLD") && log.contains("Forge compiled"),
            "{log}"
        );
        assert!(log.contains("at Blood's native link"), "{log}");
        let app = work.join("app");
        assert_eq!(
            Command::new(&app).arg("10").output().unwrap().stdout,
            b"total=25\n"
        );
        let edited = fs::read(&app).unwrap();
        fs::remove_dir_all(p.0.join("store/blood")).unwrap();
        fs::remove_file(&app).unwrap();
        let log = build(&mut cmd);
        assert!(log.contains("relinked from verified objects"), "{log}");
        assert_eq!(fs::read(&app).unwrap(), edited);

        fs::write(&math, source).unwrap();
        let log = build(cmd.env("BLOOD_CC", bin.join("clang-23")));
        assert!(
            !log.contains("direct LLD")
                && !log.contains("coalesced adjacent ELF loads")
                && log.contains("at Blood's native link"),
            "{log}"
        );
        assert_eq!(
            Command::new(&app).arg("10").output().unwrap().stdout,
            b"total=20\n"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn loop_imports_follow_provider_edits_and_stay_out_of_unit_receipts() {
        use std::fmt::Write as _;

        let Some((p, mut cmd)) = release("loop-imports") else {
            return;
        };
        let work = p.0.join("work");
        // Cross the frontend's single-unit limit. All leaves take an
        // argument from the loop, and an edit changes every possible score.
        let mut math = String::from(
            r#"namespace calc
@derive(Copy) struct Limit { x: u64 }
fn clipped(x: u64) -> u64 fails { Limit } {
    if x > 17 { fail Limit { x } } else { x }
}
pub fn even_sum(n: u64) -> u64 {
    let total: u64 = 0
    for i in 0..n {
        let v = try { clipped(i)? } catch { Limit { .. } => 17 }
        total += v
"#,
        );
        for group in 0..16 {
            for j in 0..17 {
                writeln!(math, "        total += rules{group}.score{j}(i)").unwrap();
            }
        }
        fs::write(work.join("math.blood"), math + "    }\n    total\n}\n").unwrap();
        let write_rules = |bias: usize| {
            for group in 0..16 {
                let mut rules = format!("namespace rules{group}\n");
                for j in 0..17 {
                    let t = group + j;
                    writeln!(rules, "pub fn score{j}(x: u64) -> u64 {{ if x < {t} {{ {bias} }} else {{ {} }} }}", bias + 3).unwrap();
                }
                fs::write(work.join(format!("rules{group}.blood")), rules).unwrap();
            }
        };
        let app = work.join("app");
        let check = |n: usize, bias: usize| {
            let out = Command::new(&app).arg(n.to_string()).output().unwrap();
            let mut total = (0..n).map(|i| i.min(17)).sum::<usize>();
            for g in 0..16 {
                for j in 0..17 {
                    total += bias * n + 3 * n.saturating_sub(g + j);
                }
            }
            assert!(out.status.success() && out.stderr.is_empty());
            assert_eq!(out.stdout, format!("total={total}\n").as_bytes());
        };
        write_rules(1);
        let first = build(&mut cmd);
        assert!(first.contains("scalar leaves for this link"), "{first}");
        check(0, 1);
        check(41, 1);
        warm(&mut cmd);
        write_rules(9);
        let edited = build(&mut cmd);
        assert!(edited.contains("scalar leaves for this link"), "{edited}");
        check(7, 9);
        check(41, 9);
        let linked = edited
            .split_once("linked=")
            .unwrap()
            .1
            .lines()
            .next()
            .unwrap();
        assert_eq!(linked.len(), 64);
        let state = p.0.join("store/blood");
        let saved = fs::read(&app).unwrap();
        fs::remove_dir_all(&state).unwrap();
        fs::remove_file(&app).unwrap();
        let restored = build(&mut cmd);
        assert!(
            restored.contains("relinked from verified objects"),
            "{restored}"
        );
        assert!(saved == fs::read(&app).unwrap());
        assert!(!only_dir(&state).join("objects").join(linked).exists());
        check(41, 9);
        warm(&mut cmd);
        // An evicted copy cannot be replaced with just the caller's receipt.
        let blob = p.0.join("store/v2/blobs").join(&linked[..2]).join(linked);
        fs::remove_file(blob).unwrap();
        fs::remove_file(&app).unwrap();
        fs::remove_dir_all(&state).unwrap();
        let recovered = build(&mut cmd);
        assert!(
            !recovered.contains("relinked from verified objects"),
            "{recovered}"
        );
        assert!(
            recovered.contains("scalar leaves for this link"),
            "{recovered}"
        );
        check(41, 9);
        write_rules(2);
        build(&mut cmd);
        check(41, 2);
        let optimized = fs::read(&app).unwrap();
        let disabled = build(cmd.env("BLOOD_LTO", "off"));
        assert!(optimized != fs::read(&app).unwrap());
        assert!(
            !disabled.contains("scalar leaves for this link"),
            "{disabled}"
        );
        check(41, 2);
        build(cmd.env_remove("BLOOD_LTO"));
        assert!(optimized == fs::read(&app).unwrap());
        let disabled = build(cmd.arg("--lto=off"));
        assert!(optimized != fs::read(&app).unwrap());
        assert!(
            !disabled.contains("scalar leaves for this link"),
            "{disabled}"
        );
        check(41, 2);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn object_only_restore_relinks_the_edited_package() {
        let Some((p, mut cmd)) = release("objects") else {
            return;
        };
        warm(&mut cmd);
        let work = p.0.join("work");
        let math = work.join("math.blood");
        let edit = fs::read_to_string(&math).unwrap().replace("== 0", "== 1");
        fs::write(&math, edit).unwrap();
        assert!(build(&mut cmd).contains("Forge compiled"));
        let app = work.join("app");
        let original = fs::File::open(&app).unwrap();
        let bytes = fs::read(&app).unwrap();
        let mode = original.metadata().unwrap().mode();
        fs::remove_dir_all(p.0.join("store/blood")).unwrap();
        fs::remove_file(&app).unwrap();

        let log = build(&mut cmd);
        assert!(log.contains("relinked from verified objects"), "{log}");
        assert!(
            log.contains("Forge store hit") && !log.contains(SHORTCUT),
            "{log}"
        );
        assert_ne!(
            original.metadata().unwrap().ino(),
            app.metadata().unwrap().ino()
        );
        assert_eq!(mode, app.metadata().unwrap().mode());
        assert!(fs::read(&app).unwrap() == bytes);
        assert_eq!(
            Command::new(&app).arg("10").output().unwrap().stdout,
            b"total=25\n"
        );
        let log = build(&mut cmd);
        assert!(log.contains(SHORTCUT), "{log}");
        assert!(log.contains("at the relink of the retained product"), "{log}");
        assert!(!log.contains("at Blood's native link"), "{log}");
        fs::set_permissions(&app, fs::Permissions::from_mode(mode ^ 0o040)).unwrap();
        let log = build(&mut cmd);
        assert!(
            !log.contains(SHORTCUT) && !log.contains("relinked from verified objects"),
            "{log}"
        );
        assert_eq!(mode, app.metadata().unwrap().mode());
    }

    #[test]
    fn object_only_restore_cannot_replace_a_missing_object_with_a_receipt() {
        let Some((p, mut cmd)) = release("evicted") else {
            return;
        };
        let log = build(&mut cmd);
        let id = log
            .split_once("object=")
            .unwrap()
            .1
            .split_whitespace()
            .next()
            .unwrap();
        let blob = p.0.join("store/v2/blobs").join(&id[..2]).join(id);
        fs::remove_file(blob).unwrap();
        let app = p.0.join("work/app");
        let bytes = fs::read(&app).unwrap();
        fs::remove_dir_all(p.0.join("store/blood")).unwrap();
        fs::remove_file(&app).unwrap();

        let log = build(&mut cmd);
        assert!(log.contains("Forge compiled"), "{log}");
        assert!(!log.contains("relinked from verified objects"), "{log}");
        assert!(fs::read(&app).unwrap() == bytes);
    }

    #[test]
    fn object_only_restore_needs_the_same_link_inputs() {
        let Some((p, mut cmd)) = release("link_env") else {
            return;
        };
        warm(&mut cmd);
        fs::remove_dir_all(p.0.join("store/blood")).unwrap();
        fs::remove_file(p.0.join("work/app")).unwrap();
        let log = build(cmd.env("LD_RUN_PATH", "/new/search/path"));
        assert!(
            !log.contains(SHORTCUT) && !log.contains("relinked from verified objects"),
            "{log}"
        );
        assert!(log.contains("at Blood's native link"), "{log}");
        assert!(only_dir(&p.0.join("store/blood")).join("db").is_dir());
    }

    #[test]
    fn verified_cursor_links_refresh_the_saved_stamp() {
        let Some((p, mut cmd)) = release("cursor") else {
            return;
        };
        warm(&mut cmd);
        let db = only_dir(&p.0.join("store/blood")).join("db");
        let saved = db.join("settled");
        let before = fs::read(&saved).unwrap();
        // A hard link changes ctime without changing the bytes. Blood
        // 0.0.26 can keep a digest seal instead of the backing pack.
        let cursor = db.join("k2-cache/build/cursor");
        let backing = cursor.join("backing");
        let pin = if backing.try_exists().unwrap() {
            backing
        } else {
            cursor.join("backing.seal")
        };
        fs::hard_link(pin, p.0.join("linked")).unwrap();
        assert!(build(&mut cmd).contains(SHORTCUT));
        let refreshed = fs::read(&saved).unwrap();
        assert!(
            refreshed != before,
            "the next hit would rehash the cursor file again"
        );
        assert!(build(&mut cmd).contains(SHORTCUT));
        assert_eq!(fs::read(&saved).unwrap(), refreshed);
    }

    #[test]
    fn ambiguous_entries_still_require_the_frontend() {
        let Some((p, mut cmd)) = release("ambiguous") else {
            return;
        };
        let work = p.0.join("work");
        for name in [".unknown", "unknown.bin"] {
            warm(&mut cmd);
            fs::write(work.join(name), "data").unwrap();
            for _ in 0..2 {
                assert!(!build(&mut cmd).contains(SHORTCUT), "{name}");
            }
            fs::remove_file(work.join(name)).unwrap();
        }
        warm(&mut cmd);
        symlink("math.blood", work.join("README.md")).unwrap();
        let out = cmd.output().unwrap();
        assert!(!out.status.success());
        assert!(!String::from_utf8_lossy(&out.stderr).contains(SHORTCUT));
    }
}
