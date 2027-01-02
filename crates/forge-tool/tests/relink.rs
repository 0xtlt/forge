//! Exercise the real Cargo pipeline, including artifact messages and pipelining.
#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Project(PathBuf, bool);

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Project {
    fn new(incremental: bool) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let p = Self(
            std::env::temp_dir().join(format!(
                "forge-relink-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            )),
            incremental,
        );
        fs::create_dir(&p.0).unwrap();
        p.write(
            "Cargo.toml",
            "[workspace]\nmembers=['leaf','middle','app']\nresolver='2'\n",
        );
        for (name, deps) in [
            ("leaf", ""),
            ("middle", "leaf={path='../leaf'}"),
            ("app", "middle={path='../middle'}"),
        ] {
            fs::create_dir_all(p.0.join(name).join("src")).unwrap();
            p.write(&format!("{name}/Cargo.toml"), &format!("[package]\nname='{name}'\nversion='0.1.0'\nedition='2021'\n[dependencies]\n{deps}\n"));
        }
        p.write(
            "middle/src/lib.rs",
            "pub fn get() -> i32 { leaf::get() }\nfn unused() {}\n",
        );
        p.write(
            "app/src/main.rs",
            "fn main() { println!(\"{}\", middle::get()); }\n",
        );
        p
    }

    fn write(&self, path: &str, text: &str) {
        fs::write(self.0.join(path), text).unwrap();
    }

    fn command(&self, mode: &str) -> Command {
        let mut cmd = self.forge(mode);
        cmd.args(["build", "-p", "app"]);
        cmd
    }

    fn forge(&self, mode: &str) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        if !self.1 {
            cmd.env("CARGO_PROFILE_DEV_DEBUG", "0")
                .env("CARGO_PROFILE_DEV_LTO", "off")
                .env("RUSTFLAGS", "-Z threads=8 -Z share-generics=y");
        }
        cmd.current_dir(&self.0)
            .env_remove("FORGE")
            .env_remove("CARGO_TARGET_DIR")
            .env("CARGO_INCREMENTAL", if self.1 { "1" } else { "0" })
            .env("FORGE_HOME", self.0.join("home"))
            .env("FORGE_VERBOSE", "1")
            .env_remove("FORGE_EXPERIMENTAL_RELINK");
        if !mode.is_empty() {
            cmd.env("FORGE_EXPERIMENTAL_RELINK", mode);
        }
        cmd
    }
}

#[cfg(target_os = "macos")]
#[test]
fn darwin_post_link_strip_and_packed_debug() {
    use object::{Object, ObjectSymbol};
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(true);
    let symbols = || {
        let bytes = fs::read(p.0.join("target/debug/app")).unwrap();
        let file = object::File::parse(bytes.as_slice()).unwrap();
        file.symbols().filter(|s| s.is_definition()).count()
    };
    p.leaf(1);
    p.run(
        p.command("1").env("CARGO_PROFILE_DEV_STRIP", "symbols"),
        "1",
    );
    let stripped = symbols();
    p.leaf(2);
    let log = p.run(
        p.command("1").env("CARGO_PROFILE_DEV_STRIP", "symbols"),
        "2",
    );
    assert!(log.contains("relink: linked app"), "{log}");
    assert_eq!(stripped, symbols(), "a replay must also strip symbols");
    p.run(
        p.command("1")
            .env("CARGO_PROFILE_DEV_SPLIT_DEBUGINFO", "packed"),
        "2",
    );
    p.leaf(3);
    let log = p.run(
        p.command("1")
            .env("CARGO_PROFILE_DEV_SPLIT_DEBUGINFO", "packed"),
        "3",
    );
    assert!(!log.contains("relink: linked app"), "{log}");
    assert!(log.contains("ineligible: packed split debuginfo"), "{log}");
}

#[test]
fn relinked_tests_invalidate_cached_verdicts() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(true);
    fs::create_dir(p.0.join("app/tests")).unwrap();
    p.write(
        "app/tests/check.rs",
        "#[test] fn value() { assert_eq!(middle::get(), 1); }\n",
    );
    let test = || {
        p.forge("1")
            .env("FORGE_EXPERIMENTAL_TEST_CACHE", "1")
            .args(["test", "-p", "app", "--test", "check"])
            .output()
            .unwrap()
    };
    p.leaf(1);
    let first = test();
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert!(test().status.success());
    p.leaf(2);
    let changed = test();
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&changed.stderr),
        String::from_utf8_lossy(&changed.stdout)
    );
    assert!(
        !changed.status.success() && log.contains("left: 2"),
        "{log}"
    );
    assert!(
        log.contains("relink: reused middle") && log.contains("relink: linked check"),
        "{log}"
    );
}

#[test]
fn lto_sidecars_are_never_dropped_on_reuse() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(false);
    let build = |n| {
        p.leaf(n);
        p.run(
            p.command("1")
                .env_remove("FORGE_LTO")
                .env("RUSTFLAGS", "-Cembed-bitcode=yes"),
            &n.to_string(),
        )
    };
    let sidecar = || {
        fs::read_dir(p.unit("middle").join("out"))
            .unwrap()
            .any(|e| {
                e.unwrap()
                    .path()
                    .extension()
                    .is_some_and(|ext| ext == "forge-lto")
            })
    };
    build(1);
    assert!(sidecar());
    let log = build(2);
    assert!(sidecar() && !log.contains("relink: reused middle"), "{log}");
    assert!(log.contains("ineligible: embedded bitcode"), "{log}");
}

#[test]
fn native_bundles_are_not_reused() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(false);
    p.write("libexample.a", "!<arch>\n"); // Empty static archive.
    p.write("middle/build.rs", r#"fn main() { println!("cargo:rustc-link-search=native={}/..", env!("CARGO_MANIFEST_DIR")); }"#);
    p.write("middle/src/lib.rs", "#[link(name=\"example\",kind=\"static\")] extern \"C\" {}\npub fn get() -> i32 { leaf::get() }\n");
    p.leaf(1);
    p.build("1", "1");
    p.leaf(2);
    let log = p.build("1", "2");
    assert!(
        log.contains("relink: retained leaf") && !log.contains("relink: reused middle"),
        "{log}"
    );
}

impl Project {
    fn build(&self, mode: &str, answer: &str) -> String {
        self.run(&mut self.command(mode), answer)
    }

    fn run(&self, cmd: &mut Command, answer: &str) -> String {
        let out = cmd.output().unwrap();
        let log = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{log}");
        let bin = Command::new(self.0.join("target/debug/app"))
            .output()
            .unwrap();
        assert!(bin.status.success());
        assert_eq!(String::from_utf8_lossy(&bin.stdout).trim(), answer, "{log}");
        log
    }

    fn unit(&self, name: &str) -> PathBuf {
        fs::read_dir(self.0.join("target/debug/build").join(name))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path()
    }

    fn metadata(&self, name: &str) -> Vec<u8> {
        let path = fs::read_dir(self.unit(name).join("out"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|path| path.extension().is_some_and(|ext| ext == "rmeta"));
        fs::read(path.unwrap()).unwrap()
    }

    fn leaf(&self, n: i32) {
        self.write(
            "leaf/src/lib.rs",
            &format!("pub fn get() -> i32 {{ {n} }}\n"),
        );
    }

    fn with_macros() -> Self {
        use std::os::unix::fs::PermissionsExt;
        let p = Self::new(false);
        p.leaf(1);
        p.write(
            "Cargo.toml",
            "[workspace]\nmembers=['leaf','middle','app','effect','expanded','above']\nresolver='2'\n",
        );
        for (name, extra, src) in [
            (
                "effect",
                "[lib]\nproc-macro=true",
                r#"extern crate proc_macro;
use proc_macro::TokenStream;
#[proc_macro]
pub fn empty(_: TokenStream) -> TokenStream {
    let path = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    std::fs::create_dir_all(path.join("ran")).unwrap();
    TokenStream::new()
}
"#,
            ),
            (
                "expanded",
                "[dependencies]\nmiddle={path='../middle'}\neffect={path='../effect'}",
                "pub use effect::empty;\nempty!();\npub fn get() -> i32 { middle::get() }\n",
            ),
            (
                "above",
                "[dependencies]\nexpanded={path='../expanded'}",
                "pub fn get() -> i32 { expanded::get() }\n",
            ),
        ] {
            fs::create_dir_all(p.0.join(name).join("src")).unwrap();
            p.write(
                &format!("{name}/Cargo.toml"),
                &format!("[package]\nname='{name}'\nversion='0.1.0'\nedition='2021'\n{extra}\n"),
            );
            p.write(&format!("{name}/src/lib.rs"), src);
        }
        fs::create_dir(p.0.join("calls")).unwrap();
        fs::create_dir(p.0.join("unrelated")).unwrap();
        p.write(
            "rustc",
            r#"#!/bin/sh
dir=$(dirname "$0")
prev=
for arg in "$@"; do
    if test "$prev" = --crate-name; then
        if test -f "$dir/no-report-$arg"; then unset __FORGE_UNIT_REPORT; fi
        case "$arg" in
            leaf|middle|expanded|above|app) touch "$dir/calls/$arg.$$" ;;
        esac
    fi
    prev=$arg
done
exec "$REAL_RUSTC" "$@"
"#,
        );
        fs::set_permissions(p.0.join("rustc"), fs::Permissions::from_mode(0o755)).unwrap();
        p
    }

    fn counted(&self, mode: &str) -> Command {
        let sysroot = Command::new("rustc")
            .args(["--print", "sysroot"])
            .output()
            .unwrap();
        let sysroot = String::from_utf8(sysroot.stdout).unwrap();
        let mut cmd = self.forge(mode);
        cmd.env("FORGE_RUSTC", self.0.join("rustc"))
            .env("REAL_RUSTC", format!("{}/bin/rustc", sysroot.trim()))
            // The counting proxy has no sibling rust-objcopy on Darwin.
            .env("CARGO_PROFILE_DEV_STRIP", "none")
            .env(
                "RUSTFLAGS",
                format!(
                    "-Z threads=8 -Z share-generics=y -Ldependency={}",
                    self.0.join("unrelated").display()
                ),
            )
            .arg("build");
        cmd
    }

    fn calls(&self) -> Vec<String> {
        let mut calls = Vec::new();
        for entry in fs::read_dir(self.0.join("calls")).unwrap() {
            let path = entry.unwrap().path();
            calls.push(path.file_stem().unwrap().to_str().unwrap().to_owned());
            fs::remove_file(path).unwrap();
        }
        calls.sort();
        calls
    }

    fn through_expander(incremental: bool) -> Self {
        let mut p = Self::with_macros();
        p.1 = incremental;
        // The inert derive helper also gets an expansion ID in rustc.
        p.write(
            "middle/src/lib.rs",
            "#[derive(Default)] pub enum Kind { #[default] A }\npub fn get() -> i32 { leaf::get() }\n",
        );
        p.write(
            "app/Cargo.toml",
            "[package]\nname='app'\nversion='0.1.0'\nedition='2021'\n[dependencies]\nabove={path='../above'}\n",
        );
        p.write(
            "app/src/main.rs",
            "fn main() { println!(\"{}\", above::get()); }\n",
        );
        let log = p.run(p.counted("1").args(["-p", "app"]), "1");
        assert_eq!(
            p.calls(),
            ["above", "app", "expanded", "leaf", "middle"],
            "{log}"
        );
        fs::remove_dir(p.0.join("expanded/ran")).unwrap();
        p
    }

    fn check_records(&self, krate: &str, flag: u8) {
        use std::os::unix::fs::MetadataExt;
        let unit = self.unit(krate);
        let hash = unit.file_name().unwrap().to_str().unwrap();
        for kind in ["rmeta", "rlib"] {
            let name = format!("lib{krate}-{hash}.{kind}");
            let m = fs::metadata(unit.join("out").join(&name)).unwrap();
            let stamp = format!(
                "{}:{}:{}:{}:{}:{}:{}",
                m.dev(),
                m.ino(),
                m.len(),
                m.mtime(),
                m.mtime_nsec(),
                m.ctime(),
                m.ctime_nsec()
            );
            let ids = unit.join("out/.forge-ids");
            for suffix in ["impure-macro", "manifest-reader"] {
                let path = ids.join(format!("{name}.{suffix}"));
                assert_eq!(
                    fs::read_to_string(&path).ok().as_deref(),
                    Some(format!("2\t{flag}\t-\t{stamp}\n").as_str()),
                    "{path:?}"
                );
            }
            assert_eq!(ids.join(format!("{name}.impure-why")).exists(), flag == 1);
        }
    }
}

#[test]
fn missing_expansion_report_forces_rustc_without_blocking_dependents() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::with_macros();
    p.write("no-report-middle", "");
    p.run(p.counted("1").args(["-p", "app"]), "1");
    p.calls();
    p.leaf(2);
    let log = p.run(p.counted("1").args(["-p", "app"]), "2");
    assert_eq!(p.calls(), ["leaf", "middle"], "{log}");
    assert!(log.contains("macro expansions unproven"), "{log}");
    assert!(log.contains("relink: linked app"), "{log}");
}

#[test]
fn manifest_reader_must_run_but_can_keep_its_interface() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::with_macros();
    p.write(
        "effect/src/lib.rs",
        r#"extern crate proc_macro;
#[proc_macro]
pub fn read(_: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let path = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    std::fs::read_to_string(path.join("value")).unwrap().parse().unwrap()
}
"#,
    );
    p.write("middle/Cargo.toml", "[package]\nname='middle'\nversion='0.1.0'\nedition='2021'\n[dependencies]\nleaf={path='../leaf'}\neffect={path='../effect'}\n");
    p.write(
        "middle/src/lib.rs",
        "pub fn get() -> i32 { leaf::get() + effect::read!() }\n",
    );
    p.write("middle/value", "1");
    p.run(p.counted("1").args(["-p", "app"]), "2");
    p.calls();
    p.write("middle/value", "3");
    p.leaf(2);
    let log = p.run(p.counted("1").args(["-p", "app"]), "5");
    assert_eq!(p.calls(), ["leaf", "middle"], "{log}");
    assert!(
        log.contains("manifest-reader macro expanded: effect"),
        "{log}"
    );
    assert!(log.contains("relink: retained middle"), "{log}");
    assert!(log.contains("relink: linked app"), "{log}");
}

#[test]
fn only_the_impure_macro_expander_runs_again() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    for incremental in [false, true] {
        let p = Project::through_expander(incremental);
        p.leaf(2);
        let log = p.run(p.counted("1").args(["-p", "app"]), "2");
        assert_eq!(p.calls(), ["expanded", "leaf"], "{log}");
        assert!(p.0.join("expanded/ran").is_dir());
        assert!(log.contains("impure macro expanded: effect"), "{log}");
        assert!(log.contains("relink: reused above"), "{log}");
        assert!(log.contains("relink: linked app"), "{log}");
        p.check_records("expanded", 1);
        p.check_records("above", 1);
    }
}

#[test]
fn verification_covers_the_crates_above_an_impure_macro_expander() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    for profile in ["", "[profile.dev.package.expanded]\nopt-level=3\n"] {
        let p = Project::with_macros();
        let manifest = fs::read_to_string(p.0.join("Cargo.toml")).unwrap();
        p.write("Cargo.toml", &format!("{manifest}{profile}"));
        p.write(
            "app/Cargo.toml",
            "[package]\nname='app'\nversion='0.1.0'\nedition='2021'\n[dependencies]\nabove={path='../above'}\n",
        );
        p.write(
            "app/src/main.rs",
            "fn main() { println!(\"{}\", above::get()); }\n",
        );
        p.run(p.counted("1").args(["-p", "app"]), "1");
        p.leaf(2);
        let log = p.run(p.counted("verify").args(["-p", "app"]), "2");
        assert!(!log.contains("relink: verified expanded"), "{log}");
        assert!(log.contains("relink: verified above"), "{log}");
        assert!(log.contains("relink: verified app"), "{log}");
    }
}

#[test]
fn verification_ignores_moved_reexports_and_covers_stacked_edits() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    for profile in ["", "[profile.dev.package.middle]\nopt-level=3\n"] {
        let p = Project::new(true);
        let manifest = fs::read_to_string(p.0.join("Cargo.toml")).unwrap();
        p.write("Cargo.toml", &format!("{manifest}{profile}"));
        let edit = |leaf: &str, middle: &str| {
            p.write(
                "leaf/src/lib.rs",
                &format!("fn helper() -> i32 {{ {leaf} }}\npub fn get() -> i32 {{ helper() }}\n"),
            );
            // A glob keeps the spans of the names in the edited crate.
            p.write(
                "middle/src/lib.rs",
                &format!("pub use leaf::*;\npub fn own() -> i32 {{ {middle} }}\n"),
            );
        };
        edit("1", "1");
        p.build("verify", "1");
        for (body, answer) in [("1000", "1000"), ("\n\n7\n", "7")] {
            edit(body, "1");
            let log = p.build("verify", answer);
            assert_eq!(
                log.contains("relink: verified middle"),
                profile.is_empty(),
                "{log}"
            );
            assert!(log.contains("relink: verified app"), "{log}");
        }
        edit("8", "1000");
        let log = p.build("verify", "8");
        assert!(!log.contains("relink: verified middle"), "{log}");
        assert_eq!(
            log.contains("relink: verified app"),
            profile.is_empty(),
            "{log}"
        );
    }
}

#[test]
fn new_expansions_change_the_next_builds_reuse_decision() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::through_expander(false);
    p.write(
        "above/src/lib.rs",
        "expanded::empty!();\npub fn get() -> i32 { expanded::get() }\n",
    );
    p.run(p.counted("1").args(["-p", "app"]), "1");
    assert!(p.calls().contains(&"above".to_string()));
    fs::remove_dir(p.0.join("above/ran")).unwrap();
    p.leaf(2);
    let log = p.run(p.counted("1").args(["-p", "app"]), "2");
    assert_eq!(p.calls(), ["above", "expanded", "leaf"], "{log}");
    assert!(p.0.join("above/ran").is_dir());
    assert!(log.contains("relink: linked app"), "{log}");
}

#[test]
fn pipelined_relink_outputs_do_not_inherit_an_unrelated_impure_macro() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::with_macros();
    let seed = p.counted("1").args(["-p", "effect"]).output().unwrap();
    assert!(
        seed.status.success(),
        "{}",
        String::from_utf8_lossy(&seed.stderr)
    );
    let dylib = fs::read_dir(p.unit("effect").join("out"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| {
            p.extension()
                .is_some_and(|e| e == std::env::consts::DLL_EXTENSION)
        })
        .unwrap();
    fs::copy(
        &dylib,
        p.0.join("unrelated").join(dylib.file_name().unwrap()),
    )
    .unwrap();
    let log = p.run(p.counted("1").args(["-p", "app"]), "1");
    assert!(p.unit("app").join(".forge-relink/state").exists(), "{log}");
    assert_eq!(p.calls(), ["app", "leaf", "middle"]);
    p.check_records("leaf", 0);
    p.check_records("middle", 0);
    for n in [2, 3] {
        p.leaf(n);
        let log = p.run(p.counted("1").args(["-p", "app"]), &n.to_string());
        p.check_records("leaf", 0);
        p.check_records("middle", 0);
        assert_eq!(p.calls(), ["leaf"], "{log}");
        assert!(log.contains("relink: reused middle"), "{log}");
        assert!(log.contains("relink: linked app"), "{log}");
    }
    p.leaf(4);
    let log = p.run(p.counted("").args(["-p", "app"]), "4");
    assert!(!log.contains("relink:"), "{log}");
}

#[test]
fn first_edit_keeps_rustcs_incremental_cache() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(true);
    let build = |n| {
        p.leaf(n);
        p.run(
            p.command("1").env("RUSTFLAGS", "-Zincremental-info"),
            &n.to_string(),
        )
    };
    build(1);
    let log = build(2);
    assert!(log.contains("relink: retained leaf"), "{log}");
    assert!(!log.contains("differing commandline arguments"), "{log}");
}

#[test]
fn edits_after_a_local_macro_do_not_move_its_definition() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(true);
    for (tail, answer) in [("x", "1"), ("\n    x + 1", "2")] {
        p.write(
            "leaf/src/lib.rs",
            &format!("pub fn get() -> i32 {{ macro_rules! one {{ () => {{ 1 }} }} let x = one!(); {tail} }}"),
        );
        let log = p.build("1", answer);
        if answer == "2" {
            assert!(log.contains("relink: reused middle"), "{log}");
        }
    }
}

#[test]
fn stripped_test_locations_and_nested_private_helpers_do_not_escape() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(true);
    for (body, test, answer) in [
        ("helper(1)", "", "1"),
        ("\n    helper(2)", "", "2"),
        ("\n    helper(2)", "fn new_test() {}\n", "2"),
    ] {
        p.write(
            "leaf/src/lib.rs",
            &format!(
                "pub fn get() -> i32 {{ fn helper(x: i32) -> i32 {{ x }} {body} }}\n\
                 #[cfg(test)] mod tests {{ {test} }}\n\
                 #[cfg(test)] mod later_tests {{}}\n"
            ),
        );
        let log = p.build("1", answer);
        if answer == "2" {
            assert!(log.contains("relink: reused middle"), "{log}");
        }
    }
}

#[test]
fn shifting_unexported_bodies_and_trivial_consts_reuses_dependents() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    for incremental in [true, false] {
        let p = Project::new(incremental);
        for padding in [0, 16_340] {
            for (body, result) in [("1", "1"), ("\n    let n = 2;\n    n", "2")] {
                p.write("leaf/src/lib.rs", &format!(
                    "pub fn get() -> i32 {{ {body} }}\n{}fn private(x: i32) -> i32 {{ (|a: i32| a + 1)(x) }}\n\
                     fn unreachable<T>(t: T) -> T {{ t }}\npub const N: usize = 5;\n", " ".repeat(padding)
                ));
                let log = p.build("1", result);
                if result == "2" {
                    assert!(log.contains("relink: reused middle"), "{padding}: {log}");
                    assert!(log.contains("relink: linked app"), "{log}");
                } else if padding == 0 {
                    assert!(log.contains("no previous state"), "{log}");
                }
            }
        }
    }
}

#[test]
fn diagnostic_span_width_does_not_matter_across_16k() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(true);
    for (body, answer) in [("1", "1"), ("\n    let answer = 2;\n    answer", "2")] {
        p.write(
            "leaf/src/lib.rs",
            &format!(
                "pub fn get() -> i32 {{ {body} }}\n{}pub fn after(arg: i32) -> i32 {{ arg }}\n",
                " ".repeat(16_340)
            ),
        );
        let log = p.build("1", answer);
        if answer == "2" {
            assert!(log.contains("relink: reused middle"), "{log}");
        }
    }
}

#[test]
fn wider_body_preserves_later_exported_locations() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(true);
    p.write("middle/src/lib.rs", "pub fn get() { leaf::oops(leaf::N); }");
    p.write(
        "app/src/main.rs",
        r#"fn main() {
            std::panic::set_hook(Box::new(|i| {
                let loc = i.location().unwrap();
                println!("{}:{}", loc.line(), loc.column());
            }));
            assert!(std::panic::catch_unwind(middle::get).is_err());
        }"#,
    );
    for (body, line) in [("1", 2), ("10000", 2), ("\n10000", 3)] {
        let generic = "pub fn oops<T>(_: T) { panic!(\"oops\") }";
        p.write(
            "leaf/src/lib.rs",
            &format!(
                "pub fn local() -> i32 {{ {body} }}\n{generic}\n\
                 #[derive(Clone, Debug)] pub struct Record(pub i32);\n\
                 pub const N: u32 = 20 + 22;\n\
                 #[track_caller] pub fn here() -> u32 {{ std::panic::Location::caller().line() }}\n\
                 macro_rules! n {{ () => {{ 42 }} }}\n"
            ),
        );
        let log = p.build(
            "1",
            &format!("{line}:{}", generic.find("panic!").unwrap() + 1),
        );
        if body == "10000" {
            assert!(log.contains("relink: reused middle"), "{log}");
            assert!(log.contains("relink: linked app"), "{log}");
        } else if line == 3 {
            assert!(!log.contains("relink: reused middle"), "{log}");
        }
    }
}

#[test]
fn exported_macro_tokens_can_reveal_file_offsets() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::with_macros();
    p.write(
        "effect/src/lib.rs",
        r#"#![feature(proc_macro_span)]
use proc_macro::TokenStream;
#[proc_macro]
pub fn offset(input: TokenStream) -> TokenStream {
    let span = input.into_iter().next().unwrap().span();
    span.byte_range().start.to_string().parse().unwrap()
}"#,
    );
    p.write("middle/Cargo.toml", "[package]\nname='middle'\nversion='0.1.0'\nedition='2021'\n[dependencies]\nleaf={path='../leaf'}\neffect={path='../effect'}\n");
    p.write("middle/src/lib.rs", "pub fn get() -> usize { leaf::n!() }");
    p.write("leaf/Cargo.toml", "[package]\nname='leaf'\nversion='0.1.0'\nedition='2021'\n[dependencies]\neffect={path='../effect'}\n");
    // Hygiene makes a private macros 2.0 item reachable downstream.
    for (path, macros) in [
        (
            "leaf/src/lib.rs",
            "#[macro_export] macro_rules! n { () => { effect::offset!(probe) } }",
        ),
        (
            "leaf/src/inner.rs",
            "pub(crate) macro hidden() { effect::offset!(probe) }",
        ),
    ] {
        p.write(
            "leaf/src/lib.rs",
            "#![feature(decl_macro)]\nmod inner;\npub macro n() { inner::hidden!() }",
        );
        for n in [1, 10000] {
            let source = format!(
                "pub fn local() -> u32 {{ {n} }}\npub fn id<T>(x: T) -> T {{ x }}\n{macros}\n"
            );
            p.write(path, &source);
            p.build("1", &source.find("probe").unwrap().to_string());
        }
    }
}

#[test]
fn same_line_columns_are_not_parent_relative_or_byte_only() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    // Use a non-incremental oracle: rustc's own incremental span hash
    // aliases a 256-byte shift and equal-byte Unicode replacements.
    let p = Project::new(false);
    p.write(
        "middle/src/lib.rs",
        "pub fn get() { let f: fn() -> u32 = leaf::here; println!(\"{}\", f()); leaf::oops(1u8); }",
    );
    p.write(
        "app/src/main.rs",
        r#"fn main() {
            std::panic::set_hook(Box::new(|i| println!("{}", i.location().unwrap().column())));
            assert!(std::panic::catch_unwind(middle::get).is_err());
        }"#,
    );
    // 256 bytes aliases rustc's packed column. Two ASCII characters and
    // one é occupy the same byte count but not the same character count.
    for pad in ["x".to_owned(), "x".repeat(257), "ab".into(), "é".into()] {
        let prefix = format!("pub fn local() {{ /*{pad}*/ }} ");
        let caller = format!("{prefix}#[track_caller] ");
        let generic = format!("{prefix}pub fn oops<T>(_: T) {{ ");
        p.write(
            "leaf/src/lib.rs",
            &format!(
                "{caller}pub fn here() -> u32 {{ std::panic::Location::caller().column() }}\n\
             {}panic!(\"oops\") }}\n",
                generic.replacen("local", "other", 1),
            ),
        );
        let answer = format!(
            "{}\n{}",
            caller.chars().count() + 1,
            generic.chars().count() + 1
        );
        let log = p.build("1", &answer);
        assert!(!log.contains("relink: reused middle"), "{log}");
    }
}

#[test]
fn changed_position_proof_invalidates_even_byte_identical_incremental_metadata() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(true);
    p.write("middle/src/lib.rs", "pub fn get() -> i32 { 42 }");
    for (pad, value) in [("ab", 1), ("é", 1), ("é", 10000)] {
        let prefix = format!("pub fn local() {{ /*{pad}*/ }} #[track_caller] ");
        p.write(
            "leaf/src/lib.rs",
            &format!(
                "pub fn value() -> u32 {{ {value} }}\n\
                 {prefix}pub fn get() -> u32 {{ std::panic::Location::caller().column() }}\n"
            ),
        );
        // A later body edit must not keep the stale metadata for a
        // newly instantiated caller-location shim.
        let expected = if value == 1 {
            "42".to_owned()
        } else {
            p.write(
                "middle/src/lib.rs",
                "pub fn get() -> u32 { let f: fn() -> u32 = leaf::get; f() }",
            );
            (prefix.chars().count() + 1).to_string()
        };
        let log = p.build("1", &expected);
        assert!(!log.contains("relink: reused middle"), "{log}");
    }
}

#[test]
fn shifted_generic_panics_report_the_new_line() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(true);
    p.write("middle/src/lib.rs", "pub fn get() { leaf::oops(1u8); }");
    p.write("app/src/main.rs", "fn main() { std::panic::set_hook(Box::new(|i| println!(\"{}\", i.location().unwrap().line()))); let _ = std::panic::catch_unwind(middle::get); }");
    for (pad, line) in [("", "2"), ("\n", "3")] {
        p.write(
            "leaf/src/lib.rs",
            &format!("pub fn noop() {{ {pad} }}\npub fn oops<T>(_: T) {{ panic!(\"oops\") }}\n"),
        );
        let log = p.build("1", line);
        if line == "3" {
            assert!(!log.contains("relink: reused middle"), "{log}");
            assert!(log.contains("interface changed:"), "{log}");
        }
    }
}

#[test]
fn definition_locations_used_by_track_caller_shims_are_not_diagnostic_only() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(true);
    p.write(
        "middle/src/lib.rs",
        "pub fn get() -> i32 { let f: fn() -> i32 = leaf::line; f() }\n",
    );
    let line =
        "#[track_caller]\npub fn line() -> i32 { std::panic::Location::caller().line() as i32 }\n";
    p.write(
        "leaf/src/lib.rs",
        &format!("pub fn noop() {{ /* */ }}\n{line}"),
    );
    p.build("1", "3");
    p.write(
        "leaf/src/lib.rs",
        &format!("pub fn noop() {{ /*\n*/ }}\n{line}"),
    );
    let log = p.build("1", "4");
    assert!(!log.contains("relink: reused middle"), "{log}");
}

#[test]
fn interface_and_shared_instances_invalidate_the_whole_chain() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(false);
    p.write(
        "middle/src/lib.rs",
        "pub fn get() -> i32 { std::hint::black_box(leaf::get() as u32) as i32 }\n",
    );
    p.leaf(1);
    p.build("1", "1");
    p.leaf(2);
    let log = p.build("1", "2");
    assert!(log.contains("relink: reused middle"), "{log}");
    for (description, before, after) in [
        (
            "inline",
            "#[inline] pub fn get() -> i32 { 1 }",
            "#[inline] pub fn get() -> i32 { 2 }",
        ),
        (
            "generic",
            "pub fn f<T>() -> i32 { 1 } pub fn get() -> i32 { f::<u8>() }",
            "pub fn f<T>() -> i32 { 2 } pub fn get() -> i32 { f::<u8>() }",
        ),
        (
            "const fn",
            "pub const fn get() -> i32 { 1 }",
            "pub const fn get() -> i32 { 2 }",
        ),
        (
            "same byte offsets, shifted inline lines",
            "pub fn noop() { /* */ } #[inline] pub fn get() -> i32 { line!() as i32 }",
            "pub fn noop() { /*\n*/ } #[inline] pub fn get() -> i32 { line!() as i32 }",
        ),
        (
            "opaque return",
            "pub fn f() -> impl Copy { 1u8 } pub fn get() -> i32 { std::mem::size_of_val(&f()) as i32 }",
            "pub fn f() -> impl Copy { 1u16 } pub fn get() -> i32 { std::mem::size_of_val(&f()) as i32 }",
        ),
        (
            "static",
            "pub static N: i32 = 1; pub fn get() -> i32 { N }",
            "pub static N: i32 = 2; pub fn get() -> i32 { N }",
        ),
        (
            "signature",
            "pub fn get() -> i32 { 1 }",
            "pub fn get() -> u32 { 2 }",
        ),
        (
            "impl",
            "pub trait T {} pub fn get() -> i32 { 1 }",
            "pub trait T {} impl T for u32 {} pub fn get() -> i32 { 2 }",
        ),
        (
            "macro",
            "#[macro_export] macro_rules! n { () => {1} } pub fn get() -> i32 { n!() }",
            "#[macro_export] macro_rules! n { () => {2} } pub fn get() -> i32 { n!() }",
        ),
        (
            "generic removed",
            "pub fn get() -> i32 { std::hint::black_box(1u32) as i32 }",
            "pub fn get() -> i32 { 2 }",
        ),
    ] {
        p.write("leaf/src/lib.rs", before);
        p.build("1", "1");
        p.write("leaf/src/lib.rs", after);
        let log = p.build("1", "2");
        assert!(
            !log.contains("relink: retained leaf")
                && !log.contains("relink: reused middle")
                && !log.contains("relink: linked app"),
            "{description}: {log}"
        );
    }
}

#[test]
fn private_items_are_not_part_of_the_interface() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(true);
    for (description, before, after) in [
        (
            "function added",
            "pub fn get() -> i32 { 1 }",
            "pub fn get() -> i32 { two() }\nfn two() -> i32 { 2 }",
        ),
        (
            "function removed",
            "pub fn get() -> i32 { one() }\nfn one() -> i32 { 1 }",
            "pub fn get() -> i32 { 2 }",
        ),
        (
            "signature",
            "pub fn get() -> i32 { add(1) }\nfn add(a: i32) -> i32 { a }",
            "pub fn get() -> i32 { add(1, &1) }\nfn add(a: i64, b: &i64) -> i32 { (a + b) as i32 }",
        ),
        (
            "method",
            "pub struct P(pub i32); impl P { pub fn get(&self) -> i32 { self.0 } }
            pub fn get() -> i32 { P(1).get() }",
            "pub struct P(pub i32); impl P { pub fn get(&self) -> i32 { self.twice() } fn twice(&self) -> i32 { self.0 * 2 } }
            pub fn get() -> i32 { P(1).get() }",
        ),
        (
            "expansions, closures and instances above a derive",
            "pub fn get() -> i32 { 1 }
            #[derive(Clone, Debug, PartialEq)] pub struct P<T> { pub x: T, y: u8 }",
            "pub fn get() -> i32 { let v = vec![format!(\"{}\", 1u8)]; v.iter().map(|s| s.parse::<i32>().unwrap() + 1).sum() }
            #[derive(Clone, Debug, PartialEq)] pub struct P<T> { pub x: T, y: u8 }",
        ),
        (
            "constant",
            "const N: i32 = 1; pub fn get() -> i32 { N }",
            "const N: i32 = 2; pub fn get() -> i32 { N }",
        ),
        (
            "import, macro and static",
            "pub fn get() -> i32 { 1 }",
            "pub fn get() -> i32 { max(two!(), N) }\nuse std::cmp::max; static N: i32 = 0;
            macro_rules! two { () => { 2 } } use two;",
        ),
        (
            "module, type and trait",
            "pub fn get() -> i32 { 1 }",
            "pub fn get() -> i32 { let p = inner::P(2); p.clone().value().abs() }
            use inner::Value;
            mod inner {
                #[derive(Clone, Debug, Default)] pub struct P(pub i32);
                pub trait Value { fn value(&self) -> i32; }
                impl Value for P { fn value(&self) -> i32 { self.0 } }
                impl Value for u8 { fn value(&self) -> i32 { 0 } }
                impl<T> Value for Vec<T> { fn value(&self) -> i32 { 0 } }
                impl Drop for P { fn drop(&mut self) {} }
            }",
        ),
        (
            "documentation",
            "/// One.\npub fn get() -> i32 { 1 }",
            "/// Two!\npub fn get() -> i32 { 2 }",
        ),
        (
            // Another `Debug` impl makes rustc build the MIR of `Error`'s
            // again. It reads `Kind`'s back from the incremental cache, with
            // a second copy of the literal they share.
            "derive next to exported code which shares a literal",
            "#[derive(Debug)] pub enum Kind { Disk, Net }
            #[derive(Debug)] pub enum Error { Disk(Kind), Net(u8) }
            pub fn get() -> i32 { 1 }",
            "#[derive(Debug)] pub enum Kind { Disk, Net }
            #[derive(Debug)] pub enum Error { Disk(Kind), Net(u8) }
            pub fn get() -> i32 { format!(\"{:?}\", P(2)).len() as i32 - 2 }
            #[derive(Debug)] struct P(i32);",
        ),
        (
            "body of a function generic code calls",
            "pub fn f<T>() -> i32 { h() }\npub fn get() -> i32 { f::<u8>() }\nfn h() -> i32 { 1 }",
            "pub fn f<T>() -> i32 { h() }\npub fn get() -> i32 { f::<u8>() }\nfn h() -> i32 { k() }\nfn k() -> i32 { 2 }",
        ),
    ] {
        p.write("leaf/src/lib.rs", before);
        p.build("1", "1");
        p.write("leaf/src/lib.rs", after);
        let log = p.build("1", "2");
        assert!(
            log.contains("relink: retained leaf")
                && log.contains("relink: reused middle")
                && log.contains("relink: linked app"),
            "{description}: {log}"
        );
    }
}

#[test]
fn private_items_other_crates_can_observe_are_part_of_the_interface() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(true);
    for (description, before, after) in [
        (
            "inline function generic code calls",
            "pub fn f<T>() -> i32 { h() } #[inline] fn h() -> i32 { 1 }",
            "pub fn f<T>() -> i32 { h() } #[inline] fn h() -> i32 { 2 }",
        ),
        (
            "signature of a function generic code calls",
            "pub fn f<T>() -> i32 { h(1) } fn h(n: i32) -> i32 { n }",
            "pub fn f<T>() -> i32 { h(1) } fn h(n: i64) -> i32 { n as i32 }",
        ),
        (
            "constant in generic code",
            "pub fn f<T>() -> i32 { N } const N: i32 = 1;",
            "pub fn f<T>() -> i32 { N } const N: i32 = 2;",
        ),
        (
            "static in generic code",
            "pub fn f<T>() -> i32 { unsafe { N } } static mut N: i32 = 1;",
            "pub fn f<T>() -> i32 { unsafe { N as i32 } } static mut N: i64 = 1;",
        ),
        (
            "type of a private field",
            "pub struct P { a: A } struct A(i32);",
            "pub struct P { a: A } struct A(i64);",
        ),
        (
            "drop of a private field",
            "pub struct P { a: A } struct A(i32);",
            "pub struct P { a: A } struct A(i32); impl Drop for A { fn drop(&mut self) {} }",
        ),
        (
            "hidden type behind an opaque one",
            "pub fn f() -> impl Sized { A(1) } struct A(i32);",
            "pub fn f() -> impl Sized { A(1) } struct A(i64);",
        ),
        (
            "conversion from a private type",
            "pub struct P; struct A;",
            "pub struct P; struct A; impl From<A> for P { fn from(_: A) -> P { P } }",
        ),
        (
            "supertrait",
            "pub trait T: S {} mod m { pub trait S { fn s(&self) {} } } use m::S;",
            "pub trait T: S {} mod m { pub trait S { fn s(&self) {} fn t(&self) {} } } use m::S;",
        ),
        (
            "name hiding a glob import",
            "pub use m::*; mod m { pub fn x() {} }",
            "pub use m::*; mod m { pub fn x() {} } fn x() {}",
        ),
        (
            "function a macro can reach",
            "pub macro f() { h() } fn h() {}",
            "pub macro f() { h() } fn h() {} fn k() {}",
        ),
        (
            "exported symbol",
            "fn h() {}",
            "#[no_mangle] extern \"C\" fn h() {}",
        ),
        ("public function", "fn h() {}", "pub fn h() {}"),
    ] {
        let leaf = |source: &str, n: i32| {
            p.write(
                "leaf/src/lib.rs",
                &format!("#![feature(decl_macro)]\npub fn get() -> i32 {{ {n} }}\n{source}"),
            );
        };
        leaf(before, 1);
        p.build("1", "1");
        leaf(after, 2);
        let log = p.build("1", "2");
        assert!(
            !log.contains("relink: retained leaf") && !log.contains("relink: reused middle"),
            "{description}: {log}"
        );
        leaf(after, 3);
        let log = p.build("1", "3");
        // A macro exports its tokens, which can be asked for their file.
        assert_eq!(
            log.contains("relink: reused middle"),
            !after.contains("macro"),
            "{description}: {log}"
        );
    }
}

#[test]
fn a_kept_library_still_offers_only_the_instances_it_had() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(false);
    p.write(
        "middle/src/lib.rs",
        "pub fn get() -> i32 { std::hint::black_box(leaf::get() as u32) as i32 }\n",
    );
    let build = |mode: &str, n: i32, more: &str| {
        p.write(
            "leaf/src/lib.rs",
            &format!("pub fn get() -> i32 {{ (std::hint::black_box({n}u32) + {more}) as i32 }}\n"),
        );
        p.build(mode, &n.to_string())
    };
    let more = "std::hint::black_box(0i64) as u32";
    build("1", 1, "0");
    let log = build("1", 2, more);
    assert!(log.contains("relink: reused middle"), "{log}");
    // Nothing above has seen the other instance. It can go again.
    let log = build("1", 3, "0");
    assert!(log.contains("relink: reused middle"), "{log}");
    let log = build("verify", 4, more);
    assert!(log.contains("cannot verify dependents"), "{log}");
    let log = build("1", 5, "0");
    assert!(
        log.contains("interface changed: shared generic instances")
            && !log.contains("relink: reused middle"),
        "{log}"
    );
}

/// rustc looks for a module in two places, and refuses to choose. Only the
/// file it found is in its dep-info.
#[test]
fn a_second_file_for_a_module_is_an_input() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let (file, folder) = ("src/a.rs", "src/a/mod.rs");
    for incremental in [true, false] {
        for (name, found, added) in [
            ("middle", file, folder),
            ("middle", folder, file),
            // What is skipped is its link.
            ("app", file, folder),
        ] {
            let p = Project::new(incremental);
            let root = ["lib.rs", "main.rs"][usize::from(name == "app")];
            let root = p.0.join(name).join("src").join(root);
            let source = fs::read_to_string(&root).unwrap();
            fs::write(&root, format!("mod a;\n{source}")).unwrap();
            fs::create_dir(p.0.join(name).join("src/a")).unwrap();
            p.write(&format!("{name}/{found}"), "");
            p.leaf(1);
            p.build("1", "1");
            p.leaf(2);
            let log = p.build("1", "2");
            assert!(
                log.contains("relink: reused middle") && log.contains("relink: linked app"),
                "{log}"
            );
            p.write(&format!("{name}/{added}"), "");
            p.leaf(3);
            let out = p.command("1").output().unwrap();
            let log = String::from_utf8_lossy(&out.stderr);
            assert!(
                !out.status.success() && log.contains("E0761"),
                "{name}, {added}: {log}"
            );
            fs::remove_file(p.0.join(name).join(added)).unwrap();
            p.build("1", "3");
        }
    }
}

/// Everything here was checked against one compiler.
#[test]
fn another_compiler_never_relinks() {
    use std::os::unix::fs::PermissionsExt;
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(true);
    let rustc = PathBuf::from(env!("CARGO")).with_file_name("rustc");
    let other = p.0.join("rustc");
    fs::write(
        &other,
        format!(
            "#!/bin/sh\n[ \"$*\" = -vV ] && {rustc:?} -vV | sed 's/^commit-hash: ......../commit-hash: 00000000/' && exit\nexec {rustc:?} \"$@\"\n"
        ),
    )
    .unwrap();
    fs::set_permissions(&other, fs::Permissions::from_mode(0o755)).unwrap();
    for n in [1, 2] {
        p.leaf(n);
        let log = p.run(p.command("1").env("FORGE_RUSTC", &other), &n.to_string());
        assert!(!log.contains("relink:"), "{log}");
    }
    assert!(!p.unit("app").join(".forge-relink").exists());
}

#[test]
fn recovery_and_tracked_inputs() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(true);
    p.leaf(1);
    p.build("", "1");
    assert!(!p.unit("leaf").join(".forge-relink").exists());
    p.build("1", "1");
    p.leaf(2);
    let mut cmd = p.command("1");
    let out = cmd.arg("--message-format=json").output().unwrap();
    let messages = String::from_utf8(out.stdout).unwrap();
    assert!(
        out.status.success()
            && messages.contains("never used")
            && messages.contains("compiler-artifact"),
        "{messages}"
    );
    for line in messages.lines() {
        serde_json::from_str::<serde_json::Value>(line).unwrap();
    }
    assert!(String::from_utf8_lossy(&out.stderr).contains("relink: reused middle"));
    p.write(
        "middle/src/lib.rs",
        "pub fn get() -> i32 { leaf::get() + 5 }\n",
    );
    p.build("1", "7");
    p.write(
        "leaf/src/lib.rs",
        "pub fn get() -> i32 { does_not_exist() }",
    );
    assert!(!p.command("1").output().unwrap().status.success());
    p.leaf(3);
    p.build("1", "8");
    fs::remove_dir_all(p.unit("middle").join("out")).unwrap();
    p.leaf(4);
    p.build("1", "9");
    fs::write(p.unit("middle").join(".forge-relink/state"), "damaged").unwrap();
    p.leaf(5);
    let log = p.build("1", "10");
    assert!(!log.contains("relink: reused middle"), "{log}");
    assert!(
        p.forge("1")
            .args(["clean", "-p", "middle"])
            .output()
            .unwrap()
            .status
            .success()
    );
    p.build("1", "10");
    p.leaf(6);
    p.write(
        "middle/src/lib.rs",
        "pub fn get() -> u32 { leaf::get() as u32 + 1 }\n",
    );
    let log = p.build("1", "7");
    assert!(
        log.contains("relink: retained leaf") && !log.contains("relink: linked app"),
        "{log}"
    );
    p.leaf(5);
    p.write("middle/src/n", "1");
    p.write("middle/src/lib.rs", r#"pub fn get() -> i32 { leaf::get() + include_str!("n").parse::<i32>().unwrap() + env!("N").parse::<i32>().unwrap() }"#);
    p.run(p.command("1").env("N", "2"), "8");
    p.leaf(6);
    p.write("middle/src/n", "2");
    p.run(p.command("1").env("N", "2"), "10");
    p.leaf(7);
    p.run(p.command("1").env("N", "3"), "12");
    p.leaf(8);
    let log = p.run(p.command("").env("N", "3"), "13");
    assert!(!log.contains("relink:"), "{log}");
}

#[test]
fn proc_macro_and_build_script_use_the_new_code() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(true);
    p.write(
        "Cargo.toml",
        "[workspace]\nmembers=['leaf','middle','app','derive']\nresolver='2'\n",
    );
    fs::create_dir_all(p.0.join("derive/src")).unwrap();
    p.write("derive/Cargo.toml", "[package]\nname='derive'\nversion='0.1.0'\nedition='2021'\n[lib]\nproc-macro=true\n[dependencies]\nleaf={path='../leaf'}\n");
    p.write("derive/src/lib.rs", "use proc_macro::TokenStream;\n#[proc_macro] pub fn value(_: TokenStream) -> TokenStream { leaf::get().to_string().parse().unwrap() }\n");
    p.write("middle/Cargo.toml", "[package]\nname='middle'\nversion='0.1.0'\nedition='2021'\n[dependencies]\nderive={path='../derive'}\nleaf={path='../leaf'}\n");
    p.write(
        "middle/src/lib.rs",
        "pub fn get() -> (i32,i32) { (derive::value!(), leaf::get()) }\n",
    );
    p.write("app/Cargo.toml", "[package]\nname='app'\nversion='0.1.0'\nedition='2021'\n[dependencies]\nmiddle={path='../middle'}\n[build-dependencies]\nleaf={path='../leaf'}\n");
    p.write(
        "app/build.rs",
        r#"fn main() { println!("cargo:rustc-env=VALUE={}", leaf::get()); }"#,
    );
    p.write(
        "app/src/main.rs",
        r#"fn main() { println!("{:?} {}", middle::get(), env!("VALUE")); }"#,
    );
    p.leaf(1);
    p.build("1", "(1, 1) 1");
    p.leaf(2);
    let log = p.build("1", "(2, 2) 2");
    assert!(log.contains("ineligible: proc macro"), "{log}");
    assert!(log.contains("ineligible: build script"), "{log}");
    assert!(
        log.contains("relink: retained leaf")
            && !log.contains("relink: reused middle")
            && !log.contains("relink: linked app"),
        "{log}"
    );
}

impl Project {
    /// `leaf` <- `middle` (never relinked: `profile`) <- `upper` <- `app`.
    fn below_upper(incremental: bool, profile: &str) -> Self {
        let p = Self::new(incremental);
        p.write("Cargo.toml", &format!("cargo-features=['codegen-backend']\n[workspace]\nmembers=['leaf','middle','upper','app']\nresolver='2'\n[profile.dev.package.middle]\n{profile}\n"));
        fs::create_dir_all(p.0.join("upper/src")).unwrap();
        p.write("upper/Cargo.toml", "[package]\nname='upper'\nversion='0.1.0'\nedition='2021'\n[dependencies]\nmiddle={path='../middle'}\n");
        p.write(
            "upper/src/lib.rs",
            "pub fn get() -> i32 { middle::get() }\n",
        );
        p.write("app/Cargo.toml", "[package]\nname='app'\nversion='0.1.0'\nedition='2021'\n[dependencies]\nupper={path='../upper'}\n");
        p.write(
            "app/src/main.rs",
            "fn main() { println!(\"{}\", upper::get()); }\n",
        );
        p
    }
}

#[test]
fn libraries_that_always_compile_do_not_rebuild_their_dependents() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    for (profile, reason) in [
        ("opt-level=3", "nonzero opt-level"),
        ("codegen-backend='llvm'", "non-Forge backend"),
    ] {
        for incremental in [true, false] {
            let p = Project::below_upper(incremental, profile);
            p.leaf(1);
            p.build("1", "1");
            p.leaf(2);
            let log = p.build("1", "2");
            assert!(log.contains(&format!("ineligible: {reason}")), "{log}");
            assert!(
                log.contains("relink: retained leaf")
                    && !log.contains("relink: reused middle")
                    && log.contains("relink: reused upper")
                    && log.contains("relink: linked app"),
                "{log}"
            );
            // Its own edit changes the metadata its dependents read.
            p.write(
                "middle/src/lib.rs",
                "pub fn get() -> i32 { leaf::get() + 10 }\n",
            );
            let log = p.build("1", "12");
            assert!(!log.contains("relink: reused upper"), "{log}");
            p.leaf(3);
            let log = p.build("verify", "13");
            assert!(
                log.contains("relink: verified upper") && log.contains("relink: verified app"),
                "{log}"
            );
        }
    }
}

#[test]
fn comments_do_not_rebuild_dependents() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    for incremental in [false, true] {
        let p = Project::new(incremental);
        let leaf = |comment: &str, n| {
            p.write(
                "leaf/src/lib.rs",
                &format!(
                    "// {comment}\npub fn get() -> i32 {{ {n} }}\n\
                     pub fn same<T>(t: T) -> T {{ t }} // {comment}\n// {comment}\n"
                ),
            )
        };
        p.write(
            "middle/src/lib.rs",
            "pub fn get() -> i32 { leaf::same(leaf::get()) }\n",
        );
        leaf("a", "1");
        p.build("1", "1");
        // Incremental rustc keeps its metadata after each new comment. Once
        // the body changed, that is not the metadata dependents compiled with.
        for (comment, n) in [("b", "1"), ("b", "2"), ("c", "2"), ("dd", "2")] {
            leaf(comment, n);
            let log = p.build("1", n);
            assert!(log.contains("relink: reused middle"), "{comment}: {log}");
        }
        leaf("e", "2");
        // With one job, middle only starts once leaf has finished.
        let log = p.run(p.command("verify").arg("-j1"), "2");
        assert!(log.contains("relink: verified middle"), "{log}");
    }
}

#[test]
fn lines_above_constants_only_matter_when_their_values_do() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    const LOCATION: &str = "core::panic::Location::caller().line()";
    for incremental in [false, true] {
        // The declaration, how a dependent reads it, its value, and whether
        // the value is the line it is on.
        for (item, read, value, line) in [
            ("pub const X: u32 = 1 << 3;", "leaf::X", 8, false),
            (
                "pub const X: u32 = u32::MAX.count_ones();",
                "leaf::X",
                32,
                false,
            ),
            (
                "pub struct S; impl S { pub const X: u32 = 2 * 3; }",
                "leaf::S::X",
                6,
                false,
            ),
            (
                "pub trait T { const X: u32 = 2 * 4; } impl T for () {}",
                "<() as leaf::T>::X",
                8,
                false,
            ),
            (
                "pub const X: [u8; 1 << 2] = [0; 1 << 2];",
                "leaf::X.len() as u32",
                4,
                false,
            ),
            ("pub enum E { A = 1 << 4 }", "leaf::E::A as u32", 16, false),
            (
                "pub const fn twice(x: u32) -> u32 { x * 2 }",
                "const { leaf::twice(7) }",
                14,
                false,
            ),
            (
                &format!("pub const X: u32 = {LOCATION};"),
                "leaf::X",
                2,
                true,
            ),
            (
                &format!("pub struct S; impl S {{ pub const X: u32 = {LOCATION}; }}"),
                "leaf::S::X",
                2,
                true,
            ),
            (
                &format!("pub const fn x() -> u32 {{ {LOCATION} }}"),
                "const { leaf::x() }",
                2,
                true,
            ),
        ] {
            let p = Project::new(incremental);
            let leaf = |lines: usize, item: &str| {
                p.write(
                    "leaf/src/lib.rs",
                    &format!("fn _private() {{}}{}{item}\n", "\n".repeat(lines)),
                )
            };
            p.write(
                "middle/src/lib.rs",
                &format!("pub fn get() -> i32 {{ ({read}) as i32 }}\n"),
            );
            leaf(1, item);
            p.build("1", &value.to_string());
            leaf(4, item);
            if line {
                let log = p.build("1", "5");
                assert!(!log.contains("relink: reused middle"), "{item}: {log}");
                continue;
            }
            let log = p.build("1", &value.to_string());
            assert!(log.contains("relink: reused middle"), "{item}: {log}");
            leaf(2, item);
            let log = p.build("verify", &value.to_string());
            assert!(log.contains("relink: verified middle"), "{item}: {log}");
        }

        let p = Project::new(incremental);
        p.write(
            "middle/src/lib.rs",
            "pub fn get() -> i32 { leaf::X as i32 }\n",
        );
        for (shift, value) in [(3, "8"), (4, "16")] {
            p.write(
                "leaf/src/lib.rs",
                &format!("pub const X: u32 = 1 << {shift};\n"),
            );
            let log = p.build("1", value);
            assert!(!log.contains("relink: reused middle"), "{log}");
        }
    }
}

#[test]
fn stale_incremental_metadata_does_not_stand_for_new_sources() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::below_upper(true, "codegen-backend='llvm'");
    let middle = |comment| {
        p.write(
            "middle/src/lib.rs",
            &format!("pub fn get() -> i32 {{ leaf::get() }}\n// {comment}\n"),
        )
    };
    p.leaf(1);
    middle("a");
    p.build("1", "1");
    let before = p.metadata("middle");
    middle("b");
    let log = p.build("1", "1");
    assert!(
        before == p.metadata("middle"),
        "rustc no longer keeps the metadata: this test checks nothing"
    );
    assert!(!log.contains("relink: reused upper"), "{log}");

    // Without its session rustc writes the right hash. An ordinary build
    // would compile `upper`, so verification must not expect a hit.
    let sessions = p.0.join("target/debug/incremental");
    for path in [sessions, p.unit("middle")] {
        for entry in fs::read_dir(path).into_iter().flatten().flatten() {
            let name = entry.file_name();
            if name.to_string_lossy().starts_with("middle-") || name == "incremental" {
                fs::remove_dir_all(entry.path()).unwrap();
            }
        }
    }
    middle("b");
    let log = p.build("verify", "1");
    assert!(before != p.metadata("middle"), "the session was kept");
    assert!(!log.contains("relink: verified upper"), "{log}");
}

#[test]
fn a_changed_macro_is_seen_through_a_library_with_the_same_metadata() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::below_upper(true, "opt-level=3");
    let manifest = fs::read_to_string(p.0.join("Cargo.toml")).unwrap();
    p.write(
        "Cargo.toml",
        &manifest.replace("'leaf',", "'leaf','derive',"),
    );
    fs::create_dir_all(p.0.join("derive/src")).unwrap();
    p.write("derive/Cargo.toml", "[package]\nname='derive'\nversion='0.1.0'\nedition='2021'\n[lib]\nproc-macro=true\n[dependencies]\nleaf={path='../leaf'}\n");
    p.write("derive/src/lib.rs", "use proc_macro::TokenStream;\n#[proc_macro] pub fn value(_: TokenStream) -> TokenStream { leaf::get().to_string().parse().unwrap() }\n");
    p.write("middle/Cargo.toml", "[package]\nname='middle'\nversion='0.1.0'\nedition='2021'\n[dependencies]\nderive={path='../derive'}\n");
    p.write("middle/src/lib.rs", "pub use derive::value;\n");
    p.write(
        "upper/src/lib.rs",
        "pub fn get() -> i32 { middle::value!() }\n",
    );
    p.leaf(1);
    p.build("1", "1");
    let before = p.metadata("middle");
    p.leaf(2);
    let log = p.build("1", "2");
    assert!(!log.contains("relink: reused upper"), "{log}");
    assert!(
        before == p.metadata("middle"),
        "only the macro's behavior changed"
    );
}

#[test]
fn consumers_outside_the_workspace_do_not_publish_retained_hashes() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(false);
    // Cargo passes an absolute input path for the adjacent dependency.
    let root = p.0.join("ws");
    fs::create_dir(&root).unwrap();
    fs::remove_file(p.0.join("Cargo.toml")).unwrap();
    for dir in ["leaf", "app"] {
        fs::rename(p.0.join(dir), root.join(dir)).unwrap();
    }
    p.write(
        "ws/Cargo.toml",
        "[workspace]\nmembers=['leaf','app']\nresolver='2'\n",
    );
    p.write("ws/app/Cargo.toml", "[package]\nname='app'\nversion='0.1.0'\nedition='2021'\n[dependencies]\nmiddle={path='../../middle'}\n");
    p.write("middle/Cargo.toml", "[package]\nname='middle'\nversion='0.1.0'\nedition='2021'\n[dependencies]\nleaf={path='../ws/leaf'}\n");
    let build = |n| {
        p.write(
            "ws/leaf/src/lib.rs",
            &format!("pub fn get() -> i32 {{ {n} }}\n"),
        );
        p.run(
            p.command("1")
                .current_dir(&root)
                .arg("--target-dir")
                .arg(p.0.join("target")),
            n,
        )
    };
    build("1");
    p.write(
        "middle/src/lib.rs",
        "pub fn get() -> i32 { leaf::get() + 0 }\n",
    );
    let log = build("2");
    assert!(
        log.contains("relink: retained leaf")
            && !log.contains("miss middle")
            && !log.contains("hit middle"),
        "{log}"
    );
}

#[test]
fn verification_names_the_unit_and_mismatched_output() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(true);
    p.leaf(1);
    p.build("verify", "1");
    // Simulate an erroneous hit, not a damaged record (which is a miss).
    let path = p.unit("middle").join(".forge-relink/state");
    let state = fs::read_to_string(&path).unwrap();
    let mut state: serde_json::Value =
        serde_json::from_str(state.split_once('\n').unwrap().1).unwrap();
    state["output"]["Library"]["interface"][0] = "unexpected".into();
    let body = state.to_string();
    fs::write(path, format!("{}\n{body}", blake3::hash(body.as_bytes()))).unwrap();
    p.leaf(2);
    let out = p.command("verify").output().unwrap();
    let log = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && log.contains("middle: verification failed: metadata differ"),
        "{log}"
    );
}

#[test]
fn metadata_is_pipelined_but_codegen_failure_cannot_publish_a_hit() {
    use std::os::unix::fs::PermissionsExt;
    if std::env::var_os("FORGE_BACKEND").is_none() {
        return;
    }
    let p = Project::new(true);
    let proxy = p.0.join("rustc");
    let sysroot = Command::new("rustc")
        .args(["--print", "sysroot"])
        .output()
        .unwrap();
    let sysroot = String::from_utf8(sysroot.stdout).unwrap();
    // Simulate a failing codegen job after rustc has announced metadata.
    // If Cargo waits for its exit, middle cannot start in time.
    p.write(
        "rustc",
        r#"#!/bin/sh
dir=$(dirname "$0")
case " $* " in
  *" --crate-name middle "*)
      "$REAL_RUSTC" "$@" || exit 1
      touch "$dir/middle-finished"
      exit 0 ;;
  *" --crate-name leaf "*) if test -f "$dir/fail"; then
      "$REAL_RUSTC" "$@" || exit 1
      for i in $(seq 1 200); do
          if test -f "$dir/middle-finished"; then touch "$dir/pipelined"; exit 1; fi
          sleep .02
      done
      exit 1
  fi ;;
esac
exec "$REAL_RUSTC" "$@"
"#,
    );
    fs::set_permissions(&proxy, fs::Permissions::from_mode(0o755)).unwrap();
    let build = || {
        p.command("1")
            .env("FORGE_RUSTC", &proxy)
            .env("REAL_RUSTC", format!("{}/bin/rustc", sysroot.trim()))
            .args(["-j", "4"])
            .output()
            .unwrap()
    };
    for n in [1, 2] {
        p.leaf(n);
        p.write(
            "middle/src/lib.rs",
            &format!("pub fn get() -> i32 {{ leaf::get() + {n} }}\n"),
        );
        p.write("fail", "");
        let out = build();
        assert!(
            !out.status.success() && p.0.join("pipelined").exists(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!p.unit("leaf").join(".forge-relink/state").exists());
        for path in ["fail", "pipelined", "middle-finished"] {
            fs::remove_file(p.0.join(path)).unwrap();
        }
        let out = build();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let _ = fs::remove_file(p.0.join("middle-finished"));
    }
}

#[test]
fn edit_loop() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        eprintln!("skipping: needs FORGE_BACKEND");
        return;
    }
    for incremental in [false, true] {
        let p = Project::new(incremental);
        p.write(
            "leaf/src/lib.rs",
            "pub fn get() -> i32 { 1 }\npub fn next() {}\n",
        );
        p.build("verify", "1");
        let metadata = || fs::read(p.unit("leaf").join(".forge-relink/meta")).unwrap();
        let before = metadata();
        p.write(
            "leaf/src/lib.rs",
            "pub fn get() -> i32 { 2 }\npub fn next() {}\n",
        );
        let log = p.build("verify", "2");
        assert!(log.contains("relink: verified middle"), "{log}");
        assert!(
            before != metadata(),
            "verification must compile against fresh metadata"
        );
        p.write(
            "leaf/src/lib.rs",
            "pub fn get() -> i32 {\n  33 }\npub fn next() {}\n",
        );
        let log = p.build("verify", "33");
        assert!(log.contains("relink: verified middle"), "{log}");
        assert!(log.contains("relink: verified app"), "{log}");
        p.write(
            "leaf/src/lib.rs",
            "pub fn get() -> i32 { 1 }\npub fn next() {}\n",
        );
        let log = p.build("1", "1");
        assert!(log.contains("relink: reused middle"), "{log}");
        assert!(log.contains("relink: linked app"), "{log}");
        assert!(
            log.contains("unused") && log.contains("never used"),
            "{log}"
        );
        let log = p.build("1", "1");
        assert!(
            !log.contains("Compiling") && !log.contains("relink:"),
            "{log}"
        );
    }
}
