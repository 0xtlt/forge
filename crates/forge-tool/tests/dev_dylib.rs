//! End-to-end tests for `FORGE_DEV_DYLIB=1`: singleton/TypeId/TLS/unwind parity,
//! cached dylib reuse across workspace edits & tests, local-patch exclusion, and deny-list fallback.
#![cfg(any(target_os = "linux", target_os = "macos"))]

mod common;

use common::{Sandbox, stderr, stdout};
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Duration;

fn rustc_is_nightly() -> bool {
    Command::new(common::toolchain_rustc())
        .arg("-vV")
        .output()
        .ok()
        .is_some_and(|o| String::from_utf8_lossy(&o.stdout).contains("-nightly"))
}

fn linked_libs(bin: &Path) -> String {
    let out = if cfg!(target_os = "macos") {
        Command::new("otool").arg("-L").arg(bin).output().unwrap()
    } else {
        Command::new("ldd").arg(bin).output().unwrap()
    };
    assert!(out.status.success(), "{}", stderr(&out));
    stdout(&out)
}

fn find_files(dir: &Path, pred: &dyn Fn(&Path) -> bool) -> Vec<PathBuf> {
    fn walk(d: &Path, pred: &dyn Fn(&Path) -> bool, out: &mut Vec<PathBuf>) {
        for e in fs::read_dir(d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                if !matches!(p.file_name().and_then(|n| n.to_str()), Some("incremental" | "fingerprint")) {
                    walk(&p, pred, out);
                }
            } else if p.is_file() && pred(&p) {
                out.push(p);
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, pred, &mut out);
    out.sort();
    out
}

fn dev_dylibs(deps: &Path) -> Vec<PathBuf> {
    let suffix = if cfg!(target_os = "macos") { ".dylib" } else { ".so" };
    fs::read_dir(deps)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("libforge_devdeps-") && n.ends_with(suffix)))
        .collect()
}

fn run_forge(sb: &Sandbox, ws: &Path, cargo_home: &Path, backend: Option<&Path>, dev_dylib: Option<&str>, args: &[&str]) -> Output {
    let mut cmd = sb.forge_cmd(ws, args, &[("CARGO_HOME", cargo_home.to_str().unwrap()), ("FORGE_SCHEDULER", "0")]);
    cmd.env("FORGE_STORE", sb.home().join("store"));
    match backend {
        Some(b) => { cmd.env("FORGE_BACKEND", b); }
        None => { cmd.arg("--llvm"); }
    }
    if let Some(v) = dev_dylib {
        cmd.env("FORGE_DEV_DYLIB", v);
    }
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "forge {args:?} failed:\n{}\n{}", stdout(&out), stderr(&out));
    out
}

#[test]
fn dev_dylib_end_to_end_semantics_cache_reuse_default_off_and_linkme_fallback() {
    let backend = common::find_matching_backend();
    if backend.is_none() && !rustc_is_nightly() {
        return;
    }

    let sb = Sandbox::new("dev-dylib");
    let cargo_home = sb.join("cargo-home");
    let reg = cargo_home.join("registry/src/test-registry");
    let dep_a = sb.write_crate(reg.join("dep_a-0.1.0"), "dep_a", "src/lib.rs", r#"
use std::{any::TypeId, cell::Cell, sync::OnceLock};
pub static SINGLETON: OnceLock<u64> = OnceLock::new();
pub struct Marker;
pub fn singleton_ptr() -> usize { let _ = SINGLETON.get_or_init(|| 1337); (&SINGLETON as *const OnceLock<u64>) as usize }
pub fn marker_type_id() -> TypeId { TypeId::of::<Marker>() }
thread_local! { static COUNTER: Cell<u32> = const { Cell::new(10) }; }
pub fn bump_tls() -> u32 { COUNTER.with(|c| { let n = c.get() + 1; c.set(n); n }) }
pub fn invoke_and_panic(msg: &'static str) -> ! { panic!("{msg}"); }
"#, "");
    let dep_b = sb.write_crate(reg.join("dep_b-0.1.0"), "dep_b", "src/lib.rs", r#"
pub fn singleton_ptr_via_b() -> usize { dep_a::singleton_ptr() }
pub fn run_callback_panic() -> ! { dep_a::invoke_and_panic("boom-across-dylib") }
"#, &format!("[dependencies]\ndep_a = {{ path = {dep_a:?} }}\n"));
    let patch_dir = sb.write_crate("local-patch-dep", "local_patch", "src/lib.rs", "pub fn tag() -> &'static str { \"local-patch-v1\" }\n", "");

    let ws_lib_src = |ver: u32| format!(r#"
use std::any::TypeId;
pub fn version() -> u32 {{ {ver} }}
pub fn check_all() -> String {{
    let p_a = dep_a::singleton_ptr();
    let same = p_a == dep_b::singleton_ptr_via_b() && p_a == (&dep_a::SINGLETON as *const std::sync::OnceLock<u64>) as usize;
    let tid = dep_a::marker_type_id() == TypeId::of::<dep_a::Marker>();
    let (t1, t2) = (dep_a::bump_tls(), dep_a::bump_tls());
    let t3 = std::thread::spawn(|| dep_a::bump_tls()).join().unwrap();
    let msg = std::panic::catch_unwind(|| dep_b::run_callback_panic()).err()
        .and_then(|p| p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| (*s).into()))).unwrap_or_default();
    format!("v={{}} singleton={{same}}:{{}} tid={{tid}} tls={{t1}},{{t2}},{{t3}} panic={{msg}} patch={{}}", version(), *dep_a::SINGLETON.get().unwrap(), local_patch::tag())
}}
"#);
    let ws = sb.write_files("ws", &[
        ("Cargo.toml", "[workspace]\nmembers = [\"ws_lib\", \"app\"]\nresolver = \"2\"\n"),
        ("ws_lib/Cargo.toml", &format!("[package]\nname=\"ws_lib\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\ndep_a={{path={dep_a:?}}}\ndep_b={{path={dep_b:?}}}\nlocal_patch={{path={patch_dir:?}}}\n")),
        ("ws_lib/src/lib.rs", &ws_lib_src(1)),
        ("app/Cargo.toml", &format!("[package]\nname=\"app\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\nws_lib={{path=\"../ws_lib\"}}\ndep_a={{path={dep_a:?}}}\n")),
        ("app/src/bin/bin_one.rs", "fn main() { assert_eq!((&dep_a::SINGLETON as *const std::sync::OnceLock<u64>) as usize, dep_a::singleton_ptr()); println!(\"bin_one:{}\", ws_lib::check_all()); }\n"),
        ("app/src/bin/bin_two.rs", "fn main() { println!(\"bin_two:{}\", ws_lib::check_all()); }\n"),
        ("app/tests/t1.rs", "#[test] fn t1() { let s = ws_lib::check_all(); assert!(s.contains(\"singleton=true:1337\") && s.contains(\"tid=true\") && s.contains(\"tls=11,12,11\") && s.contains(\"panic=boom-across-dylib\"), \"{s}\"); }\n"),
        ("app/tests/t2.rs", "#[test] fn t2() { assert_eq!(ws_lib::version(), 2); assert_eq!((&dep_a::SINGLETON as *const std::sync::OnceLock<u64>) as usize, dep_a::singleton_ptr()); assert!(ws_lib::check_all().contains(\"singleton=true:1337\")); }\n"),
    ]);

    let profile = ws.join("target/debug");
    let deps = profile.join("deps");
    let (bin1, bin2) = (profile.join("bin_one"), profile.join("bin_two"));

    // 1. Default OFF: no dev dylib, no `.forge-graph`.
    run_forge(&sb, &ws, &cargo_home, backend.as_deref(), None, &["build", "--bins"]);
    assert!(dev_dylibs(&deps).is_empty() && find_files(&profile, &|p| p.to_string_lossy().ends_with(".forge-graph")).is_empty());
    let static_out = stdout(&Command::new(&bin1).output().unwrap());
    assert!(static_out.contains("v=1 singleton=true:1337 tid=true tls=11,12,11 panic=boom-across-dylib patch=local-patch-v1"), "{static_out}");

    // 2. `FORGE_DEV_DYLIB=1`: builds 1 cached dylib, keeps `local_patch` non-third-party, matches static output.
    run_forge(&sb, &ws, &cargo_home, backend.as_deref(), Some("1"), &["build", "--bins"]);
    let dylibs = dev_dylibs(&deps);
    assert_eq!(dylibs.len(), 1, "{dylibs:?}");
    let dylib = &dylibs[0];
    let dname = dylib.file_name().unwrap().to_string_lossy().into_owned();
    let md_before = fs::metadata(dylib).unwrap();
    let patch_graphs = find_files(&profile, &|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains("liblocal_patch-") && n.ends_with(".forge-graph")));
    assert!(!patch_graphs.is_empty() && patch_graphs.iter().all(|g| fs::read_to_string(g).unwrap().contains("third_party\t0\n")));
    assert!(linked_libs(&bin1).contains(&dname) && linked_libs(&bin2).contains(&dname));
    assert_eq!(stdout(&Command::new(&bin1).output().unwrap()), static_out);

    // 3. Edit `ws_lib` -> rebuild bins & tests -> exact same dylib reused (same mtime + inode).
    std::thread::sleep(Duration::from_millis(50));
    fs::write(ws.join("ws_lib/src/lib.rs"), ws_lib_src(2)).unwrap();
    run_forge(&sb, &ws, &cargo_home, backend.as_deref(), Some("1"), &["build", "--bins"]);
    run_forge(&sb, &ws, &cargo_home, backend.as_deref(), Some("1"), &["test", "--tests"]);
    let md_after = fs::metadata(dylib).unwrap();
    assert_eq!((dev_dylibs(&deps), md_after.modified().unwrap(), md_after.ino()), (vec![dylib.clone()], md_before.modified().unwrap(), md_before.ino()));
    assert!(stdout(&Command::new(&bin1).output().unwrap()).contains("v=2 singleton=true:1337"));
    let tbins = find_files(&profile, &|p| p.extension().is_none() && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("t1-") || n.starts_with("t2-")));
    assert!(tbins.len() >= 2 && tbins.iter().all(|t| linked_libs(t).contains(&dname)));

    // 4. Deny-listed `linkme` falls back to static link with diagnostic note.
    let linkme = sb.write_crate(reg.join("linkme-0.3.0"), "linkme", "src/lib.rs", "pub fn slice_len() -> usize { 42 }\n", "");
    let ws2 = sb.write_crate("ws-linkme", "uses_linkme", "src/main.rs", "fn main() { println!(\"len={}\", linkme::slice_len()); }\n", &format!("[dependencies]\nlinkme = {{ path = {linkme:?} }}\n"));
    let out = run_forge(&sb, &ws2, &cargo_home, backend.as_deref(), Some("1"), &["build"]);
    assert!(stderr(&out).contains("dev-dylib skipped") && stderr(&out).contains("linkme"), "{}", stderr(&out));
    assert!(dev_dylibs(&ws2.join("target/debug/deps")).is_empty());
    let b = ws2.join("target/debug/uses_linkme");
    assert!(!linked_libs(&b).contains("libforge_devdeps-") && stdout(&Command::new(&b).output().unwrap()).trim() == "len=42");
}
