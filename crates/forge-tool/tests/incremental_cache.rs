//! Incremental cache correctness: `-Aclippy::forge_config_<id>` invalidation
//! and warm-incremental fast lane (`.forge-ids` v4, zero hashing on warm edits).

mod common;

use common::{Sandbox, stderr, stdout};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

#[test]
fn rustc_incremental_session_drops_on_forge_config_lint_change_and_accepts_deny_warnings() {
    let sb = Sandbox::new("incr-lint");
    let src = sb.write("src/lib.rs", "#![forbid(warnings)]\n#![deny(unknown_lints)]\npub fn f(x: u64) -> u64 { x.wrapping_mul(3) }\n");
    let (out_dir, incr_dir) = (sb.join("out"), sb.join("incr"));
    fs::create_dir_all(&out_dir).unwrap();
    fs::create_dir_all(&incr_dir).unwrap();
    let rustc = common::toolchain_rustc();

    // `-Dwarnings` + `-Dunknown-lints` + `-Aclippy::forge_config_<id>` succeeds silently.
    let warn = Command::new(&rustc)
        .args(["--crate-name", "m", "--crate-type=lib", "--edition=2021", "-Dwarnings", "-Dunknown-lints", "-Aclippy::forge_config_0123456789abcdef"])
        .arg(&src).arg("--out-dir").arg(&out_dir).env_remove("RUSTC_BOOTSTRAP").output().unwrap();
    assert!(warn.status.success() && warn.stderr.is_empty(), "{}", stderr(&warn));

    let run_incr = |id: &str| {
        let out = Command::new(&rustc)
            .args(["--crate-name", "m", "--crate-type=lib", "--edition=2021", "-Ccodegen-units=16", "-Zincremental-info"])
            .arg(format!("-Cincremental={}", incr_dir.display()))
            .arg(format!("-Aclippy::forge_config_{id}"))
            .arg(&src).arg("--out-dir").arg(&out_dir).env("RUSTC_BOOTSTRAP", "1").output().unwrap();
        assert!(out.status.success(), "{}", stderr(&out));
        stderr(&out)
    };
    let _ = run_incr("aaaaaaaaaaaaaaaa");
    let b2 = run_incr("bbbbbbbbbbbbbbbb");
    assert!(b2.contains("completely ignoring cache because of differing commandline arguments"), "{b2}");
    let b3 = run_incr("bbbbbbbbbbbbbbbb");
    assert!(!b3.contains("completely ignoring cache") && b3.contains("DepGraph Statistics"), "{b3}");
}

#[cfg(unix)]
#[test]
fn wrapper_config_lint_flag_and_backend_opt_change_relowers_cgus() {
    // 1. Wrapper emits `-Aclippy::forge_config_<id>` only for non-clippy Forge units.
    let sb = Sandbox::new("wrap-lint");
    let out_dir = sb.join("target/debug/deps");
    fs::create_dir_all(&out_dir).unwrap();
    let seen = sb.join("seen.txt");
    let fake_rustc = sb.join("rustc");
    let fake_clippy = sb.join("clippy-driver");
    for p in [&fake_rustc, &fake_clippy] {
        common::fake_script(p, &format!("printf '%s\\n' \"$@\" > '{}'", seen.display()));
    }
    let plugin = sb.write("librustc_codegen_forge.dylib", b"fake");
    let src = sb.write("lib.rs", "pub fn f() -> u32 { 1 }\n");
    let run_w = |comp: &[&Path], ctype: &str, with_be: bool| -> Vec<String> {
        let _ = fs::remove_file(&seen);
        let mut cmd = Command::new(common::FORGE);
        common::clean_env(&mut cmd);
        cmd.env("__FORGE_WRAPPER", "1").env("__FORGE_NO_STORE", "1").env("__FORGE_HOST", "aarch64-apple-darwin")
            .env("__FORGE_RUSTC_ID", "rid").env("__FORGE_BACKEND_ID", "bid").env("__FORGE_STORE", sb.join("store"))
            .env("__FORGE_CONFIG_ID", "0123456789abcdef9999999999999999")
            .env("__FORGE_HOST_CONFIG_ID", "fedcba98765432109999999999999999")
            .env("__FORGE_CHECK_CONFIG_ID", "11112222333344445555666677778888");
        if with_be { cmd.env("__FORGE_BACKEND", &plugin); }
        for c in comp { cmd.arg(c); }
        cmd.args(["--crate-name", "demo", "--edition=2021", "--crate-type", ctype, "--emit=dep-info,metadata,link", "-C", "panic=abort", "-C", "extra-filename=-abc123", "--out-dir"]).arg(&out_dir).arg(&src);
        assert!(cmd.output().unwrap().status.success());
        fs::read_to_string(&seen).unwrap().lines().filter(|l| l.starts_with("-Aclippy::forge_config_")).map(str::to_owned).collect()
    };
    assert_eq!(run_w(&[&fake_rustc], "lib", true), ["-Aclippy::forge_config_0123456789abcdef"]);
    assert!(run_w(&[&fake_rustc], "lib", false).is_empty());
    assert!(run_w(&[&fake_rustc], "proc-macro", true).is_empty());
    assert!(run_w(&[&fake_clippy, &fake_rustc], "lib", true).is_empty());

    // 2. Real backend: changing FORGE_OPT drops incremental CGUs; unchanged FORGE_OPT reuses them.
    let Some(real_plugin) = common::find_matching_backend() else { return };
    let ws = sb.write_files("ws", &[
        ("Cargo.toml", "[package]\nname=\"two_mods\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[profile.dev]\nincremental=true\ncodegen-units=16\npanic=\"abort\"\n"),
        ("src/lib.rs", "pub mod alpha; pub mod beta;\n#[inline(never)] pub fn both(x: u64) -> u64 { alpha::compute(x).wrapping_add(beta::compute(x)) }\n"),
        ("src/alpha.rs", "#[inline(never)] pub fn compute(x: u64) -> u64 { x.wrapping_mul(3).wrapping_add(11) }\n"),
        ("src/beta.rs", "#[inline(never)] pub fn compute(x: u64) -> u64 { x.wrapping_mul(7).wrapping_add(29) }\n"),
    ]);
    let build_opt = |opt: &str| -> BTreeSet<String> {
        let out = sb.forge_cmd(&ws, &["build", "--offline"], &[("CARGO_INCREMENTAL", "1"), ("FORGE_BACKEND", real_plugin.to_str().unwrap()), ("FORGE_NATIVE_CACHE", "0"), ("FORGE_TIME", "1"), ("FORGE_OPT", opt)]).output().unwrap();
        let e = stderr(&out);
        assert!(out.status.success(), "{e}");
        e.lines().filter_map(|l| l.strip_prefix("[forge] cgu ")?.split_once(": ").filter(|(_, p)| p.starts_with("MIR->IR")).map(|(n, _)| n.to_string())).collect()
    };
    let c1 = build_opt("0");
    assert!(c1.len() >= 3);
    assert_eq!(build_opt("3"), c1);
    assert!(build_opt("3").is_empty());
    std::thread::sleep(Duration::from_millis(50));
    fs::write(ws.join("src/alpha.rs"), "#[inline(never)] pub fn compute(x: u64) -> u64 { x.wrapping_mul(5).wrapping_add(17) }\n").unwrap();
    let c4 = build_opt("3");
    assert!(!c4.is_empty() && c4.len() < c1.len());
}

fn parse_hash_stats(err: &str) -> BTreeMap<String, (usize, usize)> {
    let mut out = BTreeMap::new();
    for line in err.lines().filter_map(|l| l.strip_prefix("forge:   hash ")) {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 5 {
            let (mut o, mut e) = (0, 0);
            for tok in &parts[3..] {
                if let Some(v) = tok.strip_prefix("outputs=") { o = v.parse().unwrap(); }
                else if let Some(v) = tok.strip_prefix("externs=") { e = v.parse().unwrap(); }
            }
            out.insert(parts[0].to_string(), (o, e));
        }
    }
    out
}

fn walk_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() { walk_files(&p, out); } else if p.is_file() { out.push(p); }
    }
}

#[test]
fn warm_incremental_fast_lane_v4_mixed_consumers_and_config_id_invalidation() {
    let make_chain = |tag: &str, extra_toml: &str| {
        let sb = Sandbox::new(tag);
        let ws = sb.write_files("ws", &[
            ("Cargo.toml", &format!("[workspace]\nmembers=[\"a\",\"b\",\"c\"]\nresolver=\"2\"\n{extra_toml}")),
            ("a/Cargo.toml", "[package]\nname=\"a\"\nversion=\"0.1.0\"\nedition=\"2021\"\n"),
            ("a/src/lib.rs", "#[inline(never)] pub fn base() -> u64 { 10 }\n"),
            ("b/Cargo.toml", "[package]\nname=\"b\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\na={path=\"../a\"}\n"),
            ("b/src/lib.rs", "#[inline(never)] pub fn compute(x: u64) -> u64 { a::base().wrapping_mul(3).wrapping_add(x) }\n"),
            ("c/Cargo.toml", "[package]\nname=\"c\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\nb={path=\"../b\"}\n"),
            ("c/src/main.rs", "fn main() { println!(\"{}\", b::compute(7)); }\n"),
        ]);
        (sb, ws)
    };
    let bin = |ws: &Path| ws.join("target/debug").join(if cfg!(windows) { "c.exe" } else { "c" });
    let run_bin = |ws: &Path| stdout(&Command::new(bin(ws)).output().unwrap()).trim().to_string();
    let edit_a = |ws: &Path, v: u64| { std::thread::sleep(Duration::from_millis(50)); fs::write(ws.join("a/src/lib.rs"), format!("#[inline(never)] pub fn base() -> u64 {{ {v} }}\n")).unwrap(); };

    // 1. All-incremental chain: 0 output/extern BLAKE3 hashes on warm edit, v4 sidecars, and config-id invalidation.
    let (sb, ws) = make_chain("warm-chain", "");
    assert!(sb.run_forge(&ws, &["build", "--llvm", "--offline", "-p", "c"], &[("FORGE_VERBOSE", "1"), ("FORGE_NATIVE_CACHE", "0")]).status.success());
    assert_eq!(run_bin(&ws), "37");
    edit_a(&ws, 20);
    let e1 = stderr(&sb.run_forge(&ws, &["build", "--llvm", "--offline", "-p", "c"], &[("FORGE_VERBOSE", "1"), ("FORGE_NATIVE_CACHE", "0")]));
    assert_eq!(run_bin(&ws), "67");
    let stats = parse_hash_stats(&e1);
    for k in ["a", "b", "c"] { assert_eq!(stats.get(k), Some(&(0, 0)), "{k}:\n{e1}"); }

    let mut files = Vec::new();
    walk_files(&ws.join("target/debug"), &mut files);
    let rlib_recs: Vec<_> = files.iter().filter(|p| p.parent().and_then(|d| d.file_name()) == Some(std::ffi::OsStr::new(".forge-ids")) && p.to_string_lossy().ends_with(".rlib")).collect();
    assert!(!rlib_recs.is_empty());
    for rec in rlib_recs {
        assert!(fs::read_to_string(rec).unwrap().starts_with("v4\t-\t-\t0"));
        assert!(fs::read_to_string(format!("{}.manifest-reader", rec.display())).unwrap().starts_with("2\t0\t-\t"));
        assert!(fs::read_to_string(format!("{}.impure-macro", rec.display())).unwrap().starts_with("2\t0\t-\t"));
    }

    // Config-id change (`FORGE_OPT=1`) and plain `cargo build` both invalidate `a`, `b`, `c`.
    let opt = stderr(&sb.run_forge(&ws, &["build", "--llvm", "--offline", "-p", "c"], &[("FORGE_OPT", "1"), ("FORGE_NATIVE_CACHE", "0")]));
    assert!(opt.contains("Compiling a") && opt.contains("Compiling b") && opt.contains("Compiling c"), "{opt}");
    let mut ccmd = Command::new(common::toolchain_cargo());
    common::clean_env(&mut ccmd);
    let plain = ccmd.current_dir(&ws).args(["build", "--offline", "-p", "c"]).env("CARGO_HOME", sb.home().join("cargo-home")).env("RUSTC", common::toolchain_rustc()).output().unwrap();
    assert!(plain.status.success() && stderr(&plain).contains("Compiling a") && run_bin(&ws) == "67");

    // 2. Mixed: incremental=true producer (`a`) + incremental=false consumers (`b`, `c`) hash on demand.
    let (sb2, ws2) = make_chain("warm-mixed", "[profile.dev.package.b]\nincremental=false\n[profile.dev.package.c]\nincremental=false\n");
    assert!(sb2.run_forge(&ws2, &["build", "--llvm", "--offline", "-p", "c"], &[("FORGE_VERBOSE", "1"), ("FORGE_NATIVE_CACHE", "0")]).status.success());
    for (v, expect) in [(25, "82"), (40, "127")] {
        edit_a(&ws2, v);
        let out = sb2.run_forge(&ws2, &["build", "--llvm", "--offline", "-p", "c"], &[("FORGE_VERBOSE", "1"), ("FORGE_NATIVE_CACHE", "0")]);
        let st = parse_hash_stats(&stderr(&out));
        assert!(out.status.success() && run_bin(&ws2) == expect && st.get("a") == Some(&(0, 0)) && st.get("b").is_some_and(|&(_, e)| e >= 1));
    }
}
