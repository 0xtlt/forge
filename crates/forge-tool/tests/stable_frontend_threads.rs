//! On a stable toolchain, rustc's parallel frontend (`-Zthreads`) is for the
//! units the Forge backend compiles: they get `RUSTC_BOOTSTRAP=1` for
//! `-Zcodegen-backend` already. Small crates (less than 150 kB of source)
//! keep one thread there too. LLVM's units, checks and
//! `RUSTC_BOOTSTRAP=-1` builds never get the option, and `--llvm` never gets
//! `RUSTC_BOOTSTRAP=1`. A rustc without the parallel frontend builds with one
//! thread.
//!
//! Needs a stable toolchain and the plugin built for it:
//! `FORGE_STABLE_TOOLCHAIN` (say `1.100.1`, as rustup names it) and
//! `FORGE_STABLE_BACKEND`. Without them, the tests pass without running.
#![cfg(unix)]

mod common;

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

/// The stable plugin and the stable toolchain's `rustc`.
fn stable() -> Option<(PathBuf, PathBuf)> {
    let plugin = std::env::var_os("FORGE_STABLE_BACKEND").map(PathBuf::from).filter(|p| p.is_file())?;
    let toolchain = std::env::var("FORGE_STABLE_TOOLCHAIN").ok().filter(|t| !t.is_empty())?;
    let out = Command::new("rustup").args(["which", "--toolchain", &toolchain, "rustc"]).output().ok()?;
    let rustc = PathBuf::from(String::from_utf8(out.stdout).ok()?.trim());
    assert!(rustc.is_file(), "FORGE_STABLE_TOOLCHAIN={toolchain}: no rustc ({})", rustc.display());
    Some((plugin, rustc))
}

/// `app` (an executable with a build script) -> `big` (more than 1 MB of
/// source) and `small`. The `rustc` in front of the toolchain's notes,
/// for each crate, the backend, `RUSTC_BOOTSTRAP`, `-Zthreads` and what it
/// emits; and the front-end's probe of the parallel frontend. With
/// `NO_PARALLEL_FRONTEND` set, it refuses `-Zthreads` as a rustc without
/// the parallel frontend could.
struct Sandbox {
    dir: PathBuf,
    plugin: PathBuf,
    cargo: PathBuf,
}

impl Sandbox {
    fn new(name: &str, (plugin, rustc): (PathBuf, PathBuf)) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-stable-threads-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let package = |name: &str, deps: &str, file: &str, text: &str| {
            let root = dir.join("ws").join(name);
            fs::create_dir_all(root.join("src")).unwrap();
            fs::write(root.join("Cargo.toml"), format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\n{deps}")).unwrap();
            fs::write(root.join("src").join(file), text).unwrap();
        };
        let mut big: String = (0..200).map(|i| format!("pub fn f{i}(x: u64) -> u64 {{ x.wrapping_mul({i}).rotate_left({}) ^ {i} }}\n", i % 63)).collect();
        big.push_str("// ");
        big.extend(std::iter::repeat_n('a', 1_050_000));
        big.push('\n');
        assert!(big.len() > 1_000_000);
        package("big", "", "lib.rs", &big);
        package("small", "", "lib.rs", "pub fn s() -> u64 { 1 }\n");
        package("app", "big = { path = \"../big\" }\nsmall = { path = \"../small\" }\n", "main.rs", "fn main() { println!(\"{}\", big::f7(small::s())); }\n");
        fs::write(dir.join("ws/app/build.rs"), "fn main() { println!(\"cargo:rerun-if-changed=build.rs\"); }\n").unwrap();
        fs::write(dir.join("ws/Cargo.toml"), "[workspace]\nmembers = [\"app\", \"big\", \"small\"]\nresolver = \"2\"\n").unwrap();
        common::write_executable(
            &dir.join("bin/rustc"),
            &format!(
                "#!/bin/sh\n\
                 threads=$(printf '%s\\n' \"$@\" | grep -- '^-Zthreads' | tr '\\n' ' ')\n\
                 if [ -n \"${{NO_PARALLEL_FRONTEND:-}}\" ] && [ -n \"$threads\" ]; then echo 'error: unknown unstable option: `threads`' >&2; exit 1; fi\n\
                 crate=$(printf '%s\\n' \"$@\" | grep -A1 -x -- --crate-name | tail -1)\n\
                 case \" $* \" in *codegen-backend=*) be=forge ;; *) be=llvm ;; esac\n\
                 emit=$(printf '%s\\n' \"$@\" | grep -- '^--emit=' | head -1)\n\
                 case \" $* \" in *' --crate-name=forge_threads_probe '*) echo \"probe bootstrap=${{RUSTC_BOOTSTRAP:-unset}} threads=$threads\" >> {calls:?} ;; esac\n\
                 [ -n \"$crate\" ] && echo \"$crate $be bootstrap=${{RUSTC_BOOTSTRAP:-unset}} threads=${{threads:-none}} $emit\" >> {calls:?}\n\
                 exec {rustc:?} \"$@\"\n",
                calls = dir.join("calls"),
            ),
        );
        let cargo = rustc.with_file_name("cargo");
        Sandbox { dir, plugin, cargo }
    }

    fn forge(&self, args: &[&str], env: &[(&str, &str)]) -> Output {
        let _ = fs::remove_file(self.dir.join("calls"));
        let _ = fs::remove_dir_all(self.dir.join("ws/target"));
        let mut cmd = Command::new(FORGE);
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
                cmd.env_remove(name);
            }
        }
        cmd.env_remove("CI")
            .args(args)
            .arg("--offline")
            .current_dir(self.dir.join("ws"))
            .env("FORGE_BACKEND", &self.plugin)
            .env("FORGE_CARGO", &self.cargo)
            .env("FORGE_RUSTC", self.dir.join("bin/rustc"))
            // Its own home: the store and the answer of the probe start empty.
            .env("FORGE_HOME", self.dir.join("home"))
            .env("FORGE_NATIVE_CACHE", "0")
            // At least two threads wherever the machine has two cores.
            .env("FORGE_POWER", "max")
            .env("CARGO_NET_OFFLINE", "true")
            .envs(env.iter().copied())
            .output()
            .unwrap()
    }

    /// What the rustc of `krate` was given: `<backend> bootstrap=<RUSTC_BOOTSTRAP> threads=<-Zthreads> --emit=...`.
    fn calls(&self, krate: &str) -> Vec<String> {
        let text = fs::read_to_string(self.dir.join("calls")).unwrap_or_default();
        text.lines().filter_map(|l| l.strip_prefix(krate)?.strip_prefix(' ').map(str::to_owned)).collect()
    }

    fn all_calls(&self) -> String {
        fs::read_to_string(self.dir.join("calls")).unwrap_or_default()
    }

    fn built(&self, out: &Output) -> String {
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{stderr}");
        assert!(!stderr.contains("internal compiler error") && !stderr.contains("panicked"), "{stderr}");
        let run = Command::new(self.dir.join("ws/target/debug/app")).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&run.stdout), format!("{}\n", 1u64.wrapping_mul(7).rotate_left(7) ^ 7), "{stderr}");
        stderr
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn threads_of(call: &str) -> &str {
    call.split_whitespace().find_map(|w| w.strip_prefix("threads=")).unwrap()
}

fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

#[test]
fn a_stable_forge_build_gives_threads_to_the_large_crates_forge_compiles() {
    let Some(stable) = stable() else { return };
    let sb = Sandbox::new("forge", stable);
    let out = sb.forge(&["build"], &[]);
    let stderr = sb.built(&out);
    let calls = sb.all_calls();
    // Asked once, with RUSTC_BOOTSTRAP=1, before the build.
    assert_eq!(calls.lines().filter(|l| l.starts_with("probe ")).collect::<Vec<_>>(), ["probe bootstrap=1 threads=-Zthreads=2 "], "{calls}");
    let big = sb.calls("big");
    assert_eq!(big.len(), 1, "{calls}\n{stderr}");
    assert!(big[0].starts_with("forge bootstrap=1 "), "{calls}");
    if cores() > 1 {
        let n: usize = threads_of(&big[0]).strip_prefix("-Zthreads=").and_then(|n| n.parse().ok()).unwrap_or_else(|| panic!("{calls}"));
        assert!((2..=4).contains(&n), "{calls}");
    }
    // Less than 150 kB of source: one thread, on stable as on nightly.
    for krate in ["small", "app"] {
        let units = sb.calls(krate);
        assert!(!units.is_empty(), "{krate}: {calls}");
        for unit in units {
            assert!(unit.starts_with("forge bootstrap=1 "), "{krate}: {calls}");
            assert_eq!(threads_of(&unit), "none", "{krate}: {calls}");
        }
    }
    // A build script, whoever compiles it: one thread.
    for unit in sb.calls("build_script_build") {
        assert_eq!(threads_of(&unit), "none", "{calls}");
    }
    // Only Forge's units have RUSTC_BOOTSTRAP=1, and only they get -Zthreads.
    for line in calls.lines().filter(|l| !l.starts_with("probe ")) {
        if line.contains(" llvm ") {
            assert!(line.contains(" bootstrap=unset ") && line.contains(" threads=none "), "{calls}");
        }
    }
}

#[test]
fn a_stable_llvm_build_never_gets_rustc_bootstrap_or_threads() {
    let Some(stable) = stable() else { return };
    let sb = Sandbox::new("llvm", stable);
    for args in [&["build", "--llvm"][..], &["check"][..]] {
        let out = sb.forge(args, &[]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{args:?}: {stderr}");
        let calls = sb.all_calls();
        assert!(!calls.is_empty(), "{args:?}");
        for line in calls.lines().filter(|l| !l.starts_with("probe ")) {
            // `check`: the host code is Forge's, as `build` compiles it;
            // what only writes metadata is rustc's alone.
            if line.contains(" llvm ") || !line.contains("link") {
                assert!(line.contains(" bootstrap=unset ") && line.contains(" threads=none "), "{args:?}: {calls}");
            }
        }
        if args.contains(&"--llvm") {
            assert!(!calls.contains("forge ") && !calls.contains("probe "), "{calls}");
        }
    }
}

#[test]
fn stable_check_keeps_feature_gates_with_an_impure_macro_in_reach() {
    let Some(stable) = stable() else { return };
    let sb = Sandbox::new("check-guard", stable);
    let ws = sb.dir.join("ws");
    fs::create_dir_all(ws.join("writer/src")).unwrap();
    fs::write(
        ws.join("writer/Cargo.toml"),
        "[package]\nname = \"writer\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n",
    )
    .unwrap();
    fs::write(
        ws.join("writer/src/lib.rs"),
        r#"extern crate proc_macro;
#[proc_macro]
pub fn write(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    std::fs::write("side-effect", b"ran").unwrap();
    input
}
"#,
    )
    .unwrap();
    let manifest = ws.join("small/Cargo.toml");
    let mut cargo = fs::read_to_string(&manifest).unwrap();
    cargo.push_str("writer = { path = \"../writer\" }\n");
    fs::write(manifest, cargo).unwrap();
    let run = |command: &str| sb.forge(&[command, "-p", "small"], &[("FORGE_VERBOSE", "1"), ("CARGO_INCREMENTAL", "0")]);
    let out = run("check");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success() && stderr.lines().any(|l| l.contains("miss small ") && l.ends_with("loads impure proc-macro")), "{stderr}");
    fs::write(ws.join("small/src/lib.rs"), "#![feature(test)]\npub use writer::write;\n").unwrap();
    let out = run("check");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && stderr.contains("E0554"), "{stderr}");
    let calls = sb.calls("small");
    assert!(calls.len() == 1 && calls[0].starts_with("llvm bootstrap=unset "), "{calls:?}");
    if sb.cargo.with_file_name("clippy-driver").is_file() {
        let out = run("clippy");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && stderr.contains("E0554"), "{stderr}");
    }
}

#[test]
fn rustc_bootstrap_minus_one_turns_the_parallel_frontend_off_on_stable() {
    let Some(stable) = stable() else { return };
    let sb = Sandbox::new("bootstrap-off", stable);
    let out = sb.forge(&["build"], &[("RUSTC_BOOTSTRAP", "-1")]);
    sb.built(&out);
    let calls = sb.all_calls();
    assert!(!calls.is_empty());
    for line in calls.lines() {
        assert!(line.contains(" llvm bootstrap=-1 threads=none "), "{calls}");
    }
}

#[test]
fn a_stable_rustc_without_the_parallel_frontend_builds_with_one_thread() {
    let Some(stable) = stable() else { return };
    let sb = Sandbox::new("no-parallel", stable);
    let out = sb.forge(&["build"], &[("NO_PARALLEL_FRONTEND", "1")]);
    let stderr = sb.built(&out);
    let calls = sb.all_calls();
    assert!(!calls.contains("probe "), "the probe was refused and not logged: {calls}");
    assert!(!calls.contains("-Zthreads"), "{calls}\n{stderr}");
    assert!(sb.calls("big").iter().all(|c| c.starts_with("forge bootstrap=1 threads=none ")), "{calls}");
    // The answer is kept: the next build does not ask again.
    let home = sb.dir.join("home/cache");
    let kept: Vec<String> = fs::read_dir(&home).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).filter(|n| n.starts_with("rustc-threads-")).collect();
    assert_eq!(kept.len(), 1, "{kept:?}");
    assert_eq!(fs::read_to_string(home.join(&kept[0])).unwrap(), "0");
}

#[test]
fn forge_threads_sets_every_forge_unit_on_stable() {
    let Some(stable) = stable() else { return };
    let sb = Sandbox::new("asked", stable);
    let out = sb.forge(&["build"], &[("FORGE_THREADS", "3")]);
    sb.built(&out);
    let calls = sb.all_calls();
    for krate in ["big", "small", "app"] {
        for unit in sb.calls(krate) {
            assert_eq!(threads_of(&unit), "-Zthreads=3", "{krate}: {calls}");
        }
    }
    // Still never LLVM's units.
    for line in calls.lines().filter(|l| l.contains(" llvm ")) {
        assert!(line.contains(" threads=none "), "{calls}");
    }
}

#[test]
fn makeflags_jobserver_does_not_poison_the_stable_probe() {
    let Some(stable) = stable() else { return };
    let sb = Sandbox::new("makeflags", stable);
    let out = sb.forge(
        &["build"],
        &[("MAKEFLAGS", " -j4 --jobserver-auth=99,100"), ("MFLAGS", "-j4"), ("CARGO_MAKEFLAGS", "--jobserver-auth=99,100")],
    );
    sb.built(&out);
    let home = sb.dir.join("home/cache");
    let kept: Vec<String> = fs::read_dir(&home)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("rustc-threads-"))
        .collect();
    assert_eq!(kept.len(), 1, "{kept:?}");
    assert_eq!(fs::read_to_string(home.join(&kept[0])).unwrap(), "1");
}
