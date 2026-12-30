//! Direct rebuilds and cross-worktree reuse of Linux ELF unit tests.
#![cfg(target_os = "linux")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Duration;

fn toolchain_rustc() -> PathBuf {
    if let Some(path) = option_env!("RUSTC").map(PathBuf::from).filter(|p| p.is_file()) {
        return path;
    }
    let sibling = Path::new(env!("CARGO")).with_file_name("rustc");
    if sibling.is_file() { sibling } else { PathBuf::from("rustc") }
}

fn find_matching_backend() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("FORGE_BACKEND") {
        let p = PathBuf::from(p).canonicalize().ok()?;
        return p.is_file().then_some(p);
    }
    let home = std::env::var_os("HOME")?;
    let backend_dir = PathBuf::from(home).join(".forge/backend");
    let out = Command::new(toolchain_rustc()).arg("-vV").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let current = String::from_utf8_lossy(&out.stdout);
    fn field<'a>(s: &'a str, name: &str) -> Option<&'a str> {
        s.lines().find_map(|l| l.strip_prefix(name)).map(str::trim)
    }
    let matches_rustc = |candidate: &Path| -> bool {
        if !candidate.is_file() {
            return false;
        }
        let marker = candidate.with_extension("rustc-version");
        let Ok(recorded) = fs::read_to_string(marker) else {
            return false;
        };
        let same = |name| field(&recorded, name).is_some() && field(&recorded, name) == field(&current, name);
        same("commit-hash: ") && same("host: ")
    };

    let mut candidates = vec![backend_dir.join("librustc_codegen_forge.so")];
    if let Ok(rd) = fs::read_dir(&backend_dir) {
        for entry in rd.flatten() {
            if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
                candidates.push(entry.path().join("librustc_codegen_forge.so"));
            }
        }
    }
    candidates.into_iter().find(|p| matches_rustc(p))
}

struct Sandbox {
    root: PathBuf,
    proj: PathBuf,
    backend: PathBuf,
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

impl Sandbox {
    fn new(name: &str) -> Option<Self> {
        let Some(backend) = find_matching_backend() else {
            assert!(std::env::var_os("CI").is_none(), "Linux leaf tests require a matching FORGE_BACKEND in CI");
            eprintln!("skipped: no matching Forge backend installed");
            return None;
        };
        let root = std::env::temp_dir().join(format!("forge-linux-leaf-{}-{name}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let sb = Self { proj: root.join("proj"), root, backend };
        fs::create_dir_all(sb.proj.join("src")).unwrap();
        // Keep the project directory's ctime stable during the initial build.
        fs::create_dir(sb.proj.join("target")).unwrap();
        fs::create_dir(sb.root.join("home")).unwrap();
        fs::create_dir(sb.root.join("cargo_home")).unwrap();
        fs::write(sb.proj.join("Cargo.toml"), "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n")
            .unwrap();
        Some(sb)
    }

    fn command(&self, exe: &str, dir: &Path) -> Command {
        let mut cmd = Command::new(exe);
        for (key, _) in std::env::vars_os() {
            let name = key.to_string_lossy();
            if name != "RUSTUP_HOME" && ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p)) {
                cmd.env_remove(key);
            }
        }
        // Exercise local dev builds. Any CI marker recognized by power::ci_env
        // disables incremental warming and leaves the checkout in DW_AT_comp_dir.
        for key in [
            "CI",
            "GITHUB_ACTIONS",
            "GITLAB_CI",
            "BUILDKITE",
            "CIRCLECI",
            "JENKINS_URL",
            "TF_BUILD",
            "TRAVIS",
            "BITBUCKET_BUILD_NUMBER",
            "NO_COLOR",
            "CLICOLOR",
            "CLICOLOR_FORCE",
            "TERM",
        ] {
            cmd.env_remove(key);
        }
        cmd.current_dir(dir).env("CARGO_HOME", self.root.join("cargo_home")).env("CARGO_NET_OFFLINE", "true");
        cmd
    }

    fn lockfile(&self) {
        let lock = self
            .command(env!("CARGO"), &self.proj)
            .args(["generate-lockfile", "--offline"])
            .env("RUSTC", toolchain_rustc())
            .output()
            .unwrap();
        assert!(lock.status.success(), "{}", String::from_utf8_lossy(&lock.stderr));
    }

    fn add_to_manifest(&self, section: &str) {
        let manifest = self.proj.join("Cargo.toml");
        fs::write(&manifest, fs::read_to_string(&manifest).unwrap() + section).unwrap();
    }

    fn sibling(&self) -> PathBuf {
        fs::write(self.proj.join(".gitignore"), "/target\n").unwrap();
        self.lockfile();
        let git = |args: &[&str]| {
            let out = Command::new("git")
                .args(["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"])
                .args(args)
                .current_dir(&self.proj)
                .output()
                .unwrap();
            assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
        };
        git(&["init", "-q"]);
        git(&["add", "."]);
        git(&["commit", "-q", "-m", "initial"]);
        git(&["worktree", "add", "-q", "--detach", "../sibling"]);
        self.root.join("sibling")
    }

    fn build(&self, dir: &Path) -> Output {
        self.command(env!("CARGO_BIN_EXE_forge"), dir)
            .args(["test", "--offline", "--no-run", "--bin", "demo", "-j2"])
            .env("FORGE_BACKEND", &self.backend)
            .env("FORGE_CARGO", env!("CARGO"))
            .env("FORGE_RUSTC", toolchain_rustc())
            .env("FORGE_HOME", self.root.join("home"))
            .env("FORGE_NATIVE_CACHE", "0")
            .env("FORGE_NO_LLVM_FALLBACK", "1")
            .env("FORGE_TRACE", "front,noop")
            .output()
            .unwrap()
    }

    fn build_ok(&self, dir: &Path) -> (PathBuf, String) {
        let out = self.build(dir);
        let trace = String::from_utf8(out.stderr).unwrap();
        assert!(out.status.success(), "{trace}");
        assert!(out.stdout.is_empty(), "{trace}");
        let rel = trace
            .lines()
            .find(|line| line.contains("Executable unittests"))
            .and_then(|line| line.rsplit_once(" ("))
            .and_then(|(_, path)| path.strip_suffix(')'))
            .unwrap_or_else(|| panic!("missing Executable unittests line:\n{trace}"));
        (dir.join(rel), trace)
    }

    fn first_build(&self) -> Option<(PathBuf, String)> {
        // Linux file identities require inputs to predate the build by at least 20 ms.
        std::thread::sleep(Duration::from_millis(40));
        let (binary, trace) = self.build_ok(&self.proj);
        if !binary.starts_with(self.proj.join("target/debug/build")) {
            assert!(std::env::var_os("CI").is_none(), "expected fine-grained Cargo layout:\n{trace}");
            eprintln!("skipped: classic Cargo layout");
            return None;
        }
        eprintln!("Initial test build:\n{trace}");
        Some((binary, trace))
    }

    fn seed(&self) -> Option<(PathBuf, String)> {
        let (binary, trace) = self.first_build()?;
        assert!(trace.contains("recorded test plan"), "{trace}");
        Some((binary, trace))
    }
}

fn assert_direct(trace: &str, message: &str) {
    assert!(trace.contains(message) && !trace.contains("cargo_wait"), "expected {message} without Cargo:\n{trace}");
}

fn run(binary: &Path, expected_code: i32) -> String {
    let output = Command::new(binary).args(["--exact", "check", "--nocapture"]).output().unwrap();
    assert_eq!(output.status.code(), Some(expected_code), "{output:?}");
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn direct_leaf_rebuild_and_sibling_worktree_reuse() {
    let Some(sb) = Sandbox::new("worktree") else { return };
    let proj = &sb.proj;
    let main_rs = proj.join("src/main.rs");
    let base = "fn main() {}\n#[test]\nfn check() {\n    assert_eq!(7, 7);\n}\n";
    fs::write(&main_rs, base).unwrap();
    let sibling = sb.sibling();

    let Some((binary, seed)) = sb.seed() else { return };
    assert!(!seed.contains("test executable stays checkout-local"), "expected a portable test plan");
    run(&binary, 0);
    let initial = fs::read(&binary).unwrap();

    let (_, warm) = sb.build_ok(proj);
    assert_direct(&warm, "verified test binary");

    let (restored, trace) = sb.build_ok(&sibling);
    assert_direct(&trace, "restored test binary");
    assert!(fs::read(&restored).unwrap() == initial, "sibling restored a different executable");
    run(&restored, 0);

    fs::write(&main_rs, format!("{base}\n#[allow(dead_code)]\nfn double(v: u32) -> u32 {{ v.saturating_mul(2) }}\n"))
        .unwrap();
    let (_, addition) = sb.build_ok(proj);
    assert_direct(&addition, "verified private test additions");
    assert!(fs::read(&binary).unwrap() == initial, "private addition changed the executable");

    fs::write(&main_rs, base.replace("7, 7", "7, 8")).unwrap();
    let (_, edit) = sb.build_ok(proj);
    assert_direct(&edit, "recompiled test leaf");
    run(&binary, 101);
    std::thread::sleep(Duration::from_millis(40));
    let (_, repeat) = sb.build_ok(proj);
    assert_direct(&repeat, "verified previous test edit");

    fs::write(&main_rs, base).unwrap();
    let (_, revert) = sb.build_ok(proj);
    assert_direct(&revert, "restored test binary");
    assert!(fs::read(&binary).unwrap() == initial, "revert did not restore the original executable");
    run(&binary, 0);

    fs::write(&main_rs, format!("{base}\n#[allow(dead_code)]\nfn bad() -> bool {{ 42 }}\n")).unwrap();
    let bad = sb.build(proj);
    let err = String::from_utf8_lossy(&bad.stderr);
    assert!(!bad.status.success() && err.contains("mismatched types") && err.contains("cargo_wait"), "{err}");
}

#[cfg(target_env = "gnu")]
#[test]
fn rust_dylib_is_built_in_each_worktree() {
    let Some(sb) = Sandbox::new("dylib") else { return };
    sb.add_to_manifest("[lib]\ncrate-type = [\"dylib\"]\n");
    fs::create_dir(sb.proj.join(".cargo")).unwrap();
    fs::write(sb.proj.join(".cargo/config.toml"), "[build]\nrustflags = [\"-Cprefer-dynamic\"]\n").unwrap();
    fs::write(sb.proj.join("src/lib.rs"), "pub fn answer() -> u32 { 42 }\n").unwrap();
    fs::write(sb.proj.join("src/main.rs"), "fn main() {}\n#[test] fn check() { assert_eq!(demo::answer(), 42); }\n")
        .unwrap();
    let sibling = sb.sibling();

    let Some((_, seed)) = sb.seed() else { return };
    assert!(seed.contains("test executable stays checkout-local: shared library"), "{seed}");
    let (_, warm) = sb.build_ok(&sb.proj);
    assert_direct(&warm, "verified test binary");
    let (_, trace) = sb.build_ok(&sibling);
    assert!(trace.contains("cargo_wait") && sibling.join("target/debug/libdemo.so").is_file(), "{trace}");
}

#[test]
fn split_debug_info_is_left_to_cargo() {
    for mode in ["packed", "unpacked"] {
        let Some(sb) = Sandbox::new(mode) else { return };
        sb.add_to_manifest(&format!("[profile.test]\nsplit-debuginfo = \"{mode}\"\n"));
        let main = sb.proj.join("src/main.rs");
        fs::write(&main, "fn main() {}\n#[test] fn check() {}\n").unwrap();
        sb.lockfile();
        let Some((binary, trace)) = sb.first_build() else { return };
        if binary.with_extension("dwp").is_file() {
            assert!(!trace.contains("recorded test plan"), "{trace}");
        }
        fs::write(&main, "fn main() {}\n#[test] fn check() { assert_eq!(7, 7); }\n").unwrap();
        let (_, edit) = sb.build_ok(&sb.proj);
        assert!(edit.contains("cargo_wait") && !edit.contains("recompiled test leaf"), "{edit}");
    }
}

#[test]
fn build_script_output_is_confirmed_and_stays_checkout_local() {
    let Some(sb) = Sandbox::new("script") else { return };
    let value_path = sb.root.canonicalize().unwrap().join("script-val.txt");
    fs::write(&value_path, "alpha").unwrap();
    fs::write(
        sb.proj.join("build.rs"),
        format!(
            "fn main() {{ println!(\"cargo::rustc-env=SCRIPT_VAL={{}}\", std::fs::read_to_string({value_path:?}).unwrap()); }}\n"
        ),
    ).unwrap();
    let write_src = |tag: &str| {
        fs::write(
            sb.proj.join("src/main.rs"),
            format!("fn main() {{}}\n#[test] fn check() {{ println!(\"<{{}} {tag}>\", env!(\"SCRIPT_VAL\")); }}\n"),
        )
        .unwrap();
    };
    write_src("one");
    sb.lockfile();
    let Some((binary, seed)) = sb.seed() else { return };
    assert!(seed.contains("test executable stays checkout-local"), "{seed}");
    assert!(run(&binary, 0).contains("<alpha one>"));

    write_src("two");
    let (binary, edit) = sb.build_ok(&sb.proj);
    assert_direct(&edit, "recompiled test leaf");
    assert!(run(&binary, 0).contains("<alpha two>"));

    fs::write(&value_path, "beta").unwrap();
    write_src("three");
    let (binary, changed) = sb.build_ok(&sb.proj);
    assert!(
        changed.contains("test build script output changed")
            && !changed.contains("recompiled test leaf")
            && changed.contains("cargo_wait"),
        "{changed}"
    );
    assert!(run(&binary, 0).contains("<beta three>"));
}
