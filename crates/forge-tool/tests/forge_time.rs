//! `FORGE_TIME=1` under `forge` (#1347): the plugin's timings reach
//! `forge`'s stderr, and never rustc's (`forge_ir::time`). Cargo replays
//! what rustc printed for a unit that is fresh, and the store keeps it with
//! the unit, under a key without `FORGE_TIME`: timings there would come
//! back, stale, in builds that never asked for them. What rustc does print
//! is kept as it is, even a proc-macro's line that looks like the plugin's.
//!
//! Needs the plugin of this tree, named by `FORGE_BACKEND`.
#![cfg(unix)]

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

fn backend() -> Option<PathBuf> {
    std::env::var_os("FORGE_BACKEND").map(PathBuf::from).filter(|p| p.is_file())
}

fn toolchain_rustc() -> PathBuf {
    if let Some(rustc) = option_env!("RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    let sibling = Path::new(env!("CARGO")).parent().unwrap().join("rustc");
    if sibling.is_file() { sibling } else { PathBuf::from("rustc") }
}

/// `app` (an executable) -> `dep` -> `mac` (a proc-macro), in a workspace.
/// `dep` has a warning, so cargo has something to replay, and `mac` prints
/// lines that start like the plugin's, the last one without its end.
struct Sandbox(PathBuf);

const MAC: &str = "use proc_macro::TokenStream;\n\
    #[proc_macro]\n\
    pub fn noisy(_: TokenStream) -> TokenStream {\n\
    \x20   eprintln!(\"[forge] proc-macro line\");\n\
    \x20   eprint!(\"[forge] unended proc-macro line\");\n\
    \x20   \"pub fn noisy() -> u32 { let unused_in_macro = 1; 7 }\".parse().unwrap()\n\
    }\n";

impl Sandbox {
    fn new(name: &str) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-time-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let package = |name: &str, extra: &str, file: &str, text: &str| {
            let root = dir.join("ws").join(name);
            fs::create_dir_all(root.join("src")).unwrap();
            fs::write(root.join("Cargo.toml"), format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n{extra}")).unwrap();
            fs::write(root.join("src").join(file), text).unwrap();
        };
        package("mac", "[lib]\nproc-macro = true\n", "lib.rs", MAC);
        package(
            "dep",
            "[dependencies]\nmac = { path = \"../mac\" }\n",
            "lib.rs",
            "mac::noisy!();\npub fn twice(x: u32) -> u32 { let unused = 1; x * 2 + noisy() }\n",
        );
        package("app", "[dependencies]\ndep = { path = \"../dep\" }\n", "main.rs", "fn main() { println!(\"{}\", dep::twice(10)); }\n");
        fs::write(dir.join("ws/Cargo.toml"), "[workspace]\nmembers = [\"app\", \"dep\", \"mac\"]\nresolver = \"2\"\n\n[profile.dev]\npanic = \"abort\"\n").unwrap();
        Sandbox(dir)
    }

    fn forge(&self, args: &[&str], plugin: &Path, time: bool) -> Output {
        let mut cmd = Command::new(FORGE);
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
                cmd.env_remove(name);
            }
        }
        if time {
            cmd.env("FORGE_TIME", "1");
        }
        cmd.env_remove("CI")
            .args(args)
            .arg("--offline")
            .current_dir(self.0.join("ws"))
            .env("FORGE_BACKEND", plugin)
            .env("FORGE_CARGO", env!("CARGO"))
            .env("FORGE_RUSTC", toolchain_rustc())
            .env("FORGE_HOME", self.0.join("home"))
            .env("FORGE_NATIVE_CACHE", "0")
            .env("CARGO_NET_OFFLINE", "true")
            .output()
            .unwrap()
    }

    /// Builds, and returns stderr.
    fn build(&self, plugin: &Path, time: bool) -> String {
        let out = self.forge(&["build"], plugin, time);
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{stderr}");
        stderr
    }

    /// What cargo keeps of rustc's stderr, to replay it for a fresh unit:
    /// the `output-*` files of its fingerprints (`.fingerprint/<unit>/` or,
    /// with the newer layout, `build/<package>/<hash>/fingerprint/`).
    fn fingerprint_outputs(&self) -> String {
        fn walk(dir: &Path, all: &mut String, files: &mut usize) {
            for entry in fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    walk(&path, all, files);
                    continue;
                }
                let parent = path.parent().and_then(Path::file_name);
                let grandparent = path.parent().and_then(Path::parent).and_then(Path::file_name);
                let output = path.file_name().unwrap().to_string_lossy().starts_with("output-");
                if output && (parent == Some(OsStr::new("fingerprint")) || grandparent == Some(OsStr::new(".fingerprint"))) {
                    *all += &fs::read_to_string(&path).unwrap();
                    *files += 1;
                }
            }
        }
        let (mut all, mut files) = (String::new(), 0);
        walk(&self.0.join("ws/target/debug"), &mut all, &mut files);
        assert!(files > 0, "no fingerprint output in {}", self.0.display());
        all
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The plugin's lines: `[forge] `, but not the proc-macro's.
fn timings(text: &str) -> Vec<&str> {
    text.lines().filter(|l| l.starts_with("[forge] ") && !l.contains("proc-macro line")).collect()
}

fn macro_lines(text: &str) -> Vec<&str> {
    text.lines().filter(|l| l.contains("proc-macro line")).collect()
}

fn count(text: &str, what: &str) -> usize {
    text.lines().filter(|l| l.contains(what)).count()
}

/// `forge: H units from the store (...), C compiled (A added to the store)`.
fn summary(stderr: &str) -> (u32, u32, u32) {
    let line = stderr.lines().rfind(|l| l.starts_with("forge: ") && l.contains(" from the store")).unwrap_or_else(|| panic!("no summary:\n{stderr}"));
    let number_before = |what: &str| -> u32 {
        let head = &line[..line.find(what).unwrap_or_else(|| panic!("{what:?} in {line}"))];
        head.rsplit(|c: char| !c.is_ascii_digit()).find(|w| !w.is_empty()).unwrap().parse().unwrap()
    };
    (number_before(" unit"), number_before(" compiled"), number_before(" added to the store"))
}

#[test]
fn timings_reach_forge_stderr_and_are_never_replayed() {
    let Some(plugin) = backend() else { return };
    let sb = Sandbox::new("replay");
    // Timed: the plugin's lines, on `forge`'s stderr. Nothing of them in
    // what cargo keeps, and the units are stored all the same.
    let timed = sb.build(&plugin, true);
    assert!(timings(&timed).iter().any(|l| l.starts_with("[forge] cgu ")), "{timed}");
    let (_, compiled, added) = summary(&timed);
    assert!(compiled > 0 && added > 0, "{timed}");
    let kept = sb.fingerprint_outputs();
    assert!(kept.contains("unused variable: `unused`"), "{kept}");
    assert!(timings(&kept).is_empty(), "{kept}");

    // Untimed, nothing to do: cargo finds every unit fresh (the variable is
    // not in its configuration), and replays the warning without timings.
    let fresh = sb.build(&plugin, false);
    assert_eq!(count(&fresh, "Compiling "), 0, "{fresh}");
    assert_eq!(count(&fresh, "unused variable: `unused`"), 1, "{fresh}");
    assert!(timings(&fresh).is_empty(), "{fresh}");

    // One crate edited: compiled again, the others replayed, no timings.
    let main = sb.0.join("ws/app/src/main.rs");
    fs::write(&main, "fn main() { println!(\"{}\", dep::twice(11)); }\n").unwrap();
    let edited = sb.build(&plugin, false);
    assert_eq!(count(&edited, "Compiling "), 1, "{edited}");
    assert_eq!(count(&edited, "Compiling app"), 1, "{edited}");
    assert!(timings(&edited).is_empty(), "{edited}");

    // From the store, untimed: what the timed build stored, without timings.
    assert!(sb.forge(&["clean"], &plugin, false).status.success());
    let hits = sb.build(&plugin, false);
    let (from_store, _, added) = summary(&hits);
    assert!(from_store > 0, "{hits}");
    assert_eq!(count(&hits, "unused variable: `unused`"), 1, "{hits}");
    assert!(timings(&hits).is_empty(), "{hits}");

    // From the store, timed: the same keys, so also what the untimed build
    // stored (the edited `app`).
    assert!(sb.forge(&["clean"], &plugin, false).status.success());
    let timed_hits = sb.build(&plugin, true);
    assert_eq!(summary(&timed_hits).0, from_store + added, "{timed_hits}");
    assert!(timings(&sb.fingerprint_outputs()).is_empty());
}

#[test]
fn a_proc_macro_line_like_the_plugin_s_is_kept_as_it_is() {
    let Some(plugin) = backend() else { return };
    let sb = Sandbox::new("macro");
    let timed = sb.build(&plugin, true);
    let printed = macro_lines(&timed);
    assert_eq!(printed.len(), 2, "{timed}");
    assert_eq!(printed[0], "[forge] proc-macro line", "{timed}");
    // Unended: the next message of rustc is on its line.
    assert!(printed[1].starts_with("[forge] unended proc-macro line{\"$message_type\":"), "{timed}");
    // Replayed by cargo, as it was.
    let fresh = sb.build(&plugin, false);
    assert_eq!(count(&fresh, "Compiling "), 0, "{fresh}");
    assert_eq!(macro_lines(&fresh), printed, "{fresh}");
    // Replayed by the store, as it was.
    assert!(sb.forge(&["clean"], &plugin, false).status.success());
    let hits = sb.build(&plugin, false);
    assert!(summary(&hits).0 > 0, "{hits}");
    assert_eq!(macro_lines(&hits), printed, "{hits}");
    assert!(timings(&hits).is_empty(), "{hits}");
}

/// The plugin alone prints its timings to stderr; given the file, it
/// appends them there and prints none; a file that is gone takes them, and
/// stderr never does.
#[test]
fn the_plugin_prints_to_its_file_or_to_stderr() {
    let Some(plugin) = backend() else { return };
    let dir = std::env::temp_dir().join(format!("forge-time-{}-plugin", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("lib.rs"), "pub fn add(a: u32, b: u32) -> u32 { a + b }\n").unwrap();
    let rustc = |log: Option<&Path>| {
        let mut cmd = Command::new(toolchain_rustc());
        cmd.args(["--crate-type=lib", "--edition=2021", "-Cpanic=abort", "lib.rs", "--out-dir", "out"])
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .current_dir(&dir)
            .env("FORGE_TIME", "1")
            .env_remove("__FORGE_TIME_LOG")
            .env_remove("RUSTC_WRAPPER");
        if let Some(log) = log {
            cmd.env("__FORGE_TIME_LOG", log);
        }
        let out = cmd.output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{stderr}");
        stderr
    };
    let alone = rustc(None);
    assert!(timings(&alone).iter().any(|l| l.starts_with("[forge] cgu ")), "{alone}");
    let log = dir.join("time.log");
    fs::write(&log, "").unwrap();
    let with_file = rustc(Some(&log));
    assert!(timings(&with_file).is_empty(), "{with_file}");
    let written = fs::read_to_string(&log).unwrap();
    assert!(timings(&written).iter().any(|l| l.starts_with("[forge] cgu ")), "{written}");
    assert!(written.lines().all(|l| l.starts_with("[forge] ")), "{written}");
    let gone = rustc(Some(&dir.join("gone.log")));
    assert!(timings(&gone).is_empty(), "{gone}");
    assert!(!dir.join("gone.log").exists());
    fs::remove_dir_all(&dir).unwrap();
}
