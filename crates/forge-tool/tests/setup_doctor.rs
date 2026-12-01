//! `forge setup`, `forge doctor` and the toolchain a build gets, with
//! stand-ins for rustup's toolchains.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

const FORGE: &str = env!("CARGO_BIN_EXE_forge");
const PLUGIN: &str = "librustc_codegen_forge.dylib";
const PINNED: &str = "nightly-2026-11-13";

/// `forge` checks the host of its toolchains; the suffix is what rustup
/// gives their directories.
fn host() -> &'static str {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => "aarch64-apple-darwin",
        ("linux", "aarch64") => "aarch64-unknown-linux-gnu",
        _ => "x86_64-unknown-linux-gnu",
    }
}

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Out {
    code: i32,
    stdout: String,
    stderr: String,
}

fn script(path: &Path, text: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, format!("#!/bin/sh\n{text}\n")).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

impl Fixture {
    /// A plugin that links against `nightly-2026-11-13`, that toolchain, and
    /// a newer `nightly`.
    fn new(name: &str) -> Fixture {
        let dir = std::env::temp_dir().join(format!("forge-doctor-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("project/src")).unwrap();
        let f = Fixture(dir.canonicalize().unwrap());
        fs::write(f.0.join("project/Cargo.toml"), "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n").unwrap();
        fs::write(f.0.join("project/src/lib.rs"), "").unwrap();
        // `cc` and `ccache` are found here, nothing else.
        fs::create_dir_all(f.0.join("path")).unwrap();
        fs::write(f.0.join(PLUGIN), b"\0@rpath/librustc_driver-0011223344556677.dylib\0").unwrap();
        f.toolchain(PINNED, "8eb778d04", "0011223344556677");
        f.toolchain("nightly", "6181cc4f0", "8899aabbccddeeff");
        f
    }

    fn toolchain_dir(&self, name: &str) -> PathBuf {
        self.0.join("rustup/toolchains").join(format!("{name}-{}", host()))
    }

    fn toolchain(&self, name: &str, commit: &str, driver: &str) {
        let dir = self.toolchain_dir(name);
        let version = format!("rustc 1.102.0-nightly ({commit})\\ncommit-hash: {commit}\\nhost: {}\\nrelease: 1.102.0-nightly\\n", host());
        // rustc tells how it was called.
        script(&dir.join("bin/rustc"), &format!("if [ \"$1\" = -vV ]; then printf '{version}'; exit 0; fi\necho \"rustc $*\""));
        // cargo compiles one crate.
        script(
            &dir.join("bin/cargo"),
            "echo \"toolchain=$RUSTUP_TOOLCHAIN backend=$__FORGE_BACKEND threads=$__FORGE_THREADS\"\n\
             exec \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name demo --edition=2021 src/lib.rs --crate-type lib --emit=link -C metadata=0 --out-dir \"$PWD/target\"",
        );
        fs::create_dir_all(dir.join("lib")).unwrap();
        fs::write(dir.join("lib").join(format!("librustc_driver-{driver}.dylib")), "").unwrap();
    }

    fn home(&self) -> PathBuf {
        self.0.join("home")
    }

    fn marker(&self) -> PathBuf {
        self.home().join("backend").join(PLUGIN).with_extension("rustc-version")
    }

    fn forge(&self, args: &[&str], env: &[(&str, &str)]) -> Out {
        let mut cmd = Command::new(FORGE);
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy();
            if ["FORGE_", "__FORGE_", "CARGO", "RUSTUP", "RUSTC", "RUSTFLAGS"].iter().any(|p| text.starts_with(p)) {
                cmd.env_remove(&name);
            }
        }
        let out = cmd
            .args(args)
            .current_dir(self.0.join("project"))
            .env("FORGE_HOME", self.home())
            .env("RUSTUP_HOME", self.0.join("rustup"))
            .env("CARGO_HOME", self.0.join("cargo-home"))
            .env("PATH", format!("{}:/usr/bin:/bin", self.0.join("path").display()))
            .env("SHELL", "/bin/zsh")
            .envs(env.iter().copied())
            .output()
            .unwrap();
        let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
        Out { code: out.status.code().unwrap(), stdout: text(&out.stdout), stderr: text(&out.stderr) }
    }

    fn setup(&self) -> Out {
        let out = self.forge(&["setup", "--backend", self.0.join(PLUGIN).to_str().unwrap()], &[]);
        assert_eq!(out.code, 0, "{}", out.stderr);
        out
    }

    /// Both `forge` and `ccache` are on PATH.
    fn complete(&self) -> Vec<(&'static str, String)> {
        script(&self.0.join("path/ccache"), "exit 1");
        vec![("PATH", format!("{}:{}:/usr/bin:/bin", self.home().join("bin").display(), self.0.join("path").display()))]
    }

    fn doctor(&self, env: &[(&str, &str)]) -> Out {
        let path = self.complete();
        let mut all: Vec<(&str, &str)> = path.iter().map(|(k, v)| (*k, v.as_str())).collect();
        all.extend(env);
        self.forge(&["doctor"], &all)
    }
}

/// The line of a check.
fn line<'a>(out: &'a Out, level: &str, what: &str) -> &'a str {
    let start = format!("{level}  {what} ");
    out.stdout.lines().find(|l| l.starts_with(&start)).unwrap_or_else(|| panic!("no `{start}` in:\n{}{}", out.stdout, out.stderr))
}

#[test]
fn setup_records_the_toolchain_of_the_plugin() {
    let f = Fixture::new("marker");
    let out = f.setup();
    // Not the newer `nightly`, which is what rustup has by that name.
    let marker = fs::read_to_string(f.marker()).unwrap();
    let version = format!("rustc 1.102.0-nightly (8eb778d04)\ncommit-hash: 8eb778d04\nhost: {}\nrelease: 1.102.0-nightly\n", host());
    assert_eq!(marker, format!("{version}toolchain: {PINNED}\n"));
    assert!(out.stdout.contains(&format!("toolchain  {PINNED}\n")), "{}", out.stdout);
    assert!(out.stdout.contains(&format!("export PATH=\"{}:$PATH\"   # in ~/.zshrc", f.home().join("bin").display())), "{}", out.stdout);
    assert!(out.stdout.contains("ccache     not on PATH") && (out.stdout.contains("brew install ccache") || !cfg!(target_os = "macos")), "{}", out.stdout);
    // Again, from the marker it wrote, and with another selection.
    f.setup();
    let plugin = f.home().join("backend").join(PLUGIN);
    assert_eq!(f.forge(&["setup", "--backend", plugin.to_str().unwrap()], &[("RUSTUP_TOOLCHAIN", "nightly")]).code, 0);
    assert_eq!(fs::read_to_string(f.marker()).unwrap(), marker);
    let path = f.complete();
    let out = f.forge(&["setup", "--backend", plugin.to_str().unwrap()], &[(path[0].0, &path[0].1)]);
    assert!(!out.stdout.contains("export PATH") && !out.stdout.contains("not on PATH"), "{}", out.stdout);

    // Only `nightly` is that rustc: under its date, which comes with a hint.
    let nightly = f.toolchain_dir("nightly");
    fs::remove_dir_all(&nightly).unwrap();
    fs::rename(f.toolchain_dir(PINNED), &nightly).unwrap();
    fs::create_dir_all(nightly.join("lib/rustlib")).unwrap();
    fs::write(nightly.join("lib/rustlib/multirust-channel-manifest.toml"), "manifest-version = \"2\"\ndate = \"2026-11-13\"\n").unwrap();
    let out = f.setup();
    assert_eq!(fs::read_to_string(f.marker()).unwrap(), marker);
    assert!(out.stdout.contains("rustup toolchain install nightly-2026-11-13"), "{}", out.stdout);

    // No rustc for this plugin.
    fs::remove_dir_all(&nightly).unwrap();
    f.toolchain("nightly", "6181cc4f0", "8899aabbccddeeff");
    let out = f.forge(&["setup", "--backend", f.0.join(PLUGIN).to_str().unwrap()], &[]);
    assert!(out.code == 1 && out.stderr.contains("a rustc that is not installed (rustc_driver-0011223344556677)"), "{}", out.stderr);
    assert_eq!(fs::read_to_string(f.marker()).unwrap(), marker);
}

#[test]
fn a_newer_nightly_does_not_disable_the_plugin() {
    let f = Fixture::new("newer");
    f.setup();
    let plugin = f.home().join("backend").join(PLUGIN);
    let default = f.forge(&["build", "--no-store"], &[]);
    assert!(default.stdout.contains(&format!("toolchain={PINNED}-{} backend={} ", host(), plugin.display())), "{}", default.stdout);
    assert!(!default.stderr.contains("LLVM"), "{}", default.stderr);
    // `check` is in the same target directory: the same rustc.
    assert!(f.forge(&["check", "--no-store"], &[]).stdout.contains(&format!("toolchain={PINNED}-")));
    // A stable selection is not one of the plugin's.
    assert!(f.forge(&["build", "--no-store"], &[("RUSTUP_TOOLCHAIN", "stable")]).stdout.contains(&format!("toolchain={PINNED}-")));
    // The user's choice.
    for (args, env) in [(&["+nightly", "build", "--no-store"][..], &[][..]), (&["build", "--no-store"], &[("RUSTUP_TOOLCHAIN", "nightly")])] {
        let out = f.forge(args, env);
        assert!(out.stdout.contains(&format!("toolchain=nightly-{} backend= ", host())), "{}", out.stdout);
    }
    // A marker from before: the plugin says what it links against.
    let marker = fs::read_to_string(f.marker()).unwrap();
    fs::write(f.marker(), marker.replace(&format!("toolchain: {PINNED}\n"), "")).unwrap();
    assert!(f.forge(&["build", "--no-store"], &[]).stdout.contains(&format!("toolchain={PINNED}-")));
}

#[test]
fn an_accidental_llvm_build_says_so_and_has_one_frontend_thread() {
    let f = Fixture::new("fallback");
    f.setup();
    let warnings = |out: &Out| out.stderr.lines().filter(|l| l.starts_with("forge: warning: ")).map(str::to_owned).collect::<Vec<_>>();
    let broken = |out: &Out, why: &str| {
        let w = warnings(out);
        assert!(w.len() == 1 && w[0].contains(why) && w[0].contains("with LLVM (`forge doctor` ") && w[0].contains("`forge setup`"), "{}", out.stderr);
        assert!(out.stdout.contains(" backend= ") && out.stdout.contains(" -Zthreads=1"), "{}", out.stdout);
    };
    let nightly = [("RUSTUP_TOOLCHAIN", "nightly")];
    broken(&f.forge(&["build", "--no-store"], &nightly), "built for `rustc 1.102.0-nightly (8eb778d04)`, not `rustc 1.102.0-nightly (6181cc4f0)`");
    // Even with --quiet.
    broken(&f.forge(&["-q", "test", "--no-store"], &nightly), "built for");
    broken(&f.forge(&["build", "--no-store"], &[("FORGE_BACKEND", "/nowhere")]), "the Forge plugin is missing");
    // FORGE_THREADS is the user's.
    let out = f.forge(&["build", "--no-store"], &[nightly[0], ("FORGE_THREADS", "3")]);
    assert!(warnings(&out).len() == 1 && out.stdout.contains(" -Zthreads=3"), "{}{}", out.stdout, out.stderr);
    // LLVM on purpose, and a build that has no code to generate.
    for args in [&["build", "--no-store", "--llvm"][..], &["check", "--no-store"]] {
        let out = f.forge(args, &nightly);
        assert!(warnings(&out).is_empty() && !out.stdout.contains("-Zthreads=1"), "{}{}", out.stdout, out.stderr);
    }
    // The toolchain went away.
    fs::remove_dir_all(f.toolchain_dir(PINNED)).unwrap();
    broken(&f.forge(&["build", "--no-store"], &[]), "built for");
}

#[test]
fn doctor_passes_a_complete_installation() {
    let f = Fixture::new("healthy");
    f.setup();
    let out = f.doctor(&[]);
    assert_eq!(out.code, 0, "{}", out.stdout);
    line(&out, "pass", "PATH");
    assert!(line(&out, "pass", "toolchain").contains(&format!("{PINNED} (pinned by `forge setup`): rustc 1.102.0-nightly (8eb778d04)")));
    assert!(line(&out, "pass", "plugin").contains("built for this rustc"));
    line(&out, "pass", "ccache");
    assert!(line(&out, "pass", "store").contains(&format!("{}: 0 units", f.home().join("store").display())));
    assert!(out.stdout.ends_with("Forge works (0 warnings).\n"), "{}", out.stdout);
    // What the project asks for.
    fs::write(f.0.join("project/rust-toolchain.toml"), format!("[toolchain]\nchannel = \"{PINNED}\"\n")).unwrap();
    line(&f.doctor(&[]), "pass", "project");
    fs::write(f.0.join("project/rust-toolchain.toml"), "[toolchain]\nchannel = \"1.90\"\n").unwrap();
    let out = f.doctor(&[]);
    assert!(out.code == 0 && line(&out, "warn", "project").contains(&format!("asks for 1.90; `forge` builds with {PINNED}")));
    assert_eq!(f.forge(&["doctor", "--fix"], &[]).code, 2);
}

#[test]
fn doctor_warns_about_what_still_works() {
    let f = Fixture::new("warnings");
    f.setup();
    let out = f.forge(&["doctor"], &[]);
    assert_eq!(out.code, 0, "{}", out.stdout);
    assert!(line(&out, "warn", "PATH").contains("is not on PATH") && out.stdout.contains("export PATH="));
    line(&out, "warn", "ccache");
    assert!(out.stdout.ends_with("Forge works (2 warnings).\n"), "{}", out.stdout);
    assert!(line(&f.forge(&["doctor"], &[("FORGE_NATIVE_CACHE", "0")]), "pass", "ccache").contains("off"));
    // Another `forge` (Foundry's) comes first.
    let other = f.0.join("path/forge");
    script(&other, "exit 0");
    let out = f.forge(&["doctor"], &[]);
    assert!(out.code == 0 && line(&out, "warn", "PATH").contains(&format!("`forge` is {}, not ", other.display())));
    fs::remove_file(other).unwrap();
    // The marker's toolchain has another name now: found, and not pinned.
    fs::rename(f.toolchain_dir(PINNED), f.toolchain_dir("custom")).unwrap();
    let out = f.doctor(&[]);
    assert!(out.code == 0 && line(&out, "warn", "toolchain").contains(&format!("custom (the one the plugin links against): rustc 1.102.0-nightly (8eb778d04); the pinned {PINNED} is not installed")), "{}", out.stdout);
    // No marker.
    fs::remove_file(f.marker()).unwrap();
    let out = f.doctor(&[]);
    assert!(out.code == 0 && line(&out, "warn", "plugin").contains("has no marker"), "{}", out.stdout);
}

#[test]
fn doctor_fails_a_broken_installation() {
    let f = Fixture::new("broken");
    let out = f.doctor(&[]);
    assert!(out.code == 1 && line(&out, "FAIL", "plugin").contains("not installed") && out.stdout.contains("Forge is broken: 1 failed"), "{}", out.stdout);
    f.setup();
    let out = f.doctor(&[("FORGE_BACKEND", "/nowhere")]);
    assert!(out.code == 1 && line(&out, "FAIL", "plugin").contains("FORGE_BACKEND: /nowhere is not a file"));
    // Another rustc, by choice and by accident.
    let out = f.doctor(&[("RUSTUP_TOOLCHAIN", "nightly")]);
    assert!(out.code == 1 && line(&out, "pass", "toolchain").contains("nightly (RUSTUP_TOOLCHAIN)"), "{}", out.stdout);
    assert!(line(&out, "FAIL", "plugin").contains("not `rustc 1.102.0-nightly (6181cc4f0)`"));
    let pinned = f.toolchain_dir(PINNED);
    fs::rename(&pinned, f.0.join("away")).unwrap();
    let out = f.doctor(&[]);
    assert!(out.code == 1 && line(&out, "FAIL", "plugin").contains("built for"));
    assert!(line(&out, "warn", "toolchain").contains("nightly (floating)") && out.stdout.contains("rustup toolchain install nightly-2026-11-13"), "{}", out.stdout);
    fs::rename(f.0.join("away"), &pinned).unwrap();
    // The plugin was replaced under its marker.
    fs::write(f.home().join("backend").join(PLUGIN), "rustc_driver-8899aabbccddeeff").unwrap();
    let out = f.doctor(&[]);
    assert!(out.code == 1 && line(&out, "FAIL", "plugin").contains("links against another rustc than its marker says"), "{}", out.stdout);
    f.setup();
    // The store cannot be written.
    fs::write(f.0.join("file"), "").unwrap();
    let out = f.doctor(&[("FORGE_STORE", f.0.join("file").to_str().unwrap())]);
    assert!(out.code == 1 && line(&out, "FAIL", "store").contains("cannot write"), "{}", out.stdout);
    // No toolchain at all.
    fs::remove_dir_all(f.0.join("rustup")).unwrap();
    let out = f.doctor(&[("CARGO_HOME", f.0.join("cargo-home").to_str().unwrap())]);
    assert!(out.code == 1 && line(&out, "FAIL", "toolchain").contains("no Rust toolchain found"), "{}", out.stdout);
}
