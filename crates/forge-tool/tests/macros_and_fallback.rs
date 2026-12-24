//! Proc-macro purity/impure caching, host-macro/inline LLVM fallback, and zero-config backend reuse.

mod common;

use common::{Sandbox, stderr, stdout};
use std::fs;
use std::io::Write;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

fn run_store_forge(sb: &Sandbox, cwd: &Path, store: &Path, target: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
    let mut cmd = sb.forge_cmd(cwd, args, env);
    cmd.env("CARGO_INCREMENTAL", "0")
        .env("FORGE_STORE", store)
        .env("CARGO_TARGET_DIR", target)
        .env("FORGE_SCHEDULER", "0")
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER");
    cmd.output().unwrap()
}

fn parse_store_hits(err: &str) -> u64 {
    err.lines()
        .find_map(|l| {
            let rest = l.strip_prefix("forge: ")?;
            rest.contains("from the store").then(|| rest.split_whitespace().next()?.parse().ok())?
        })
        .unwrap_or(0)
}

fn proc_macro_links_cached() -> bool {
    !cfg!(all(windows, target_env = "msvc"))
}

fn find_impure_sidecar(dir: &Path, needle: &str) -> Option<PathBuf> {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        for e in fs::read_dir(&cur).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains(needle) && n.ends_with(".impure-macro")) {
                return Some(p);
            }
        }
    }
    None
}

#[test]
fn pure_reader_and_subprocess_proc_macros_hit_shared_store_without_false_positives() {
    let sb = Sandbox::new("pure-macros");
    let store = sb.join("store");
    let files: &[(&str, &str)] = &[
        ("Cargo.toml", "[workspace]\nmembers = [\"pure_mac\", \"reader_mac\", \"spawn_mac\", \"app\"]\nresolver = \"2\"\n"),
        ("pure_mac/Cargo.toml", "[package]\nname=\"pure_mac\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[lib]\nproc-macro=true\n"),
        ("pure_mac/src/lib.rs", "extern crate proc_macro;\n#[proc_macro] pub fn answer(_: proc_macro::TokenStream) -> proc_macro::TokenStream { std::thread::sleep(std::time::Duration::from_millis(60)); \"pub const ANSWER: u32 = 42;\".parse().unwrap() }\n"),
        ("reader_mac/Cargo.toml", "[package]\nname=\"reader_mac\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[lib]\nproc-macro=true\n"),
        ("reader_mac/src/lib.rs", "extern crate proc_macro;\n#[proc_macro] pub fn manifest_len(_: proc_macro::TokenStream) -> proc_macro::TokenStream { let d = std::env::var(\"CARGO_MANIFEST_DIR\").unwrap_or_default(); let n = std::fs::read_to_string(format!(\"{d}/Cargo.toml\")).map(|s| s.len()).unwrap_or(0); format!(\"pub const MLEN: usize = {n};\").parse().unwrap() }\n"),
        ("spawn_mac/Cargo.toml", "[package]\nname=\"spawn_mac\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[lib]\nproc-macro=true\n"),
        ("spawn_mac/src/lib.rs", "extern crate proc_macro;\n#[proc_macro] pub fn cargo_ok(_: proc_macro::TokenStream) -> proc_macro::TokenStream { let c = std::env::var(\"CARGO\").unwrap(); assert!(std::process::Command::new(c).arg(\"--version\").output().unwrap().status.success()); \"pub const COK: bool = true;\".parse().unwrap() }\n"),
        ("app/Cargo.toml", "[package]\nname=\"app\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\npure_mac={path=\"../pure_mac\"}\nspawn_mac={path=\"../spawn_mac\"}\n"),
        ("app/src/lib.rs", "pure_mac::answer!(); spawn_mac::cargo_ok!();\npub fn get() -> u32 { if COK { ANSWER } else { 0 } }\n"),
    ];
    let ws1 = sb.write_files("ws1", files);
    let ws2 = sb.write_files("ws2", files);
    let (t1, t2) = (ws1.join("target"), ws2.join("target"));

    // Concurrent background writer in CARGO_MANIFEST_DIR must NOT flag pure_mac as impure.
    let wal = ws1.join("app/dev.db-wal");
    let stop = Arc::new(AtomicBool::new(false));
    let (s2, w2) = (stop.clone(), wal.clone());
    let bg = thread::spawn(move || { while !s2.load(Ordering::Relaxed) { let _ = fs::write(&w2, b"wal\n"); thread::sleep(Duration::from_millis(2)); } });
    let o1 = run_store_forge(&sb, &ws1, &store, &t1, &["check", "--llvm", "-p", "app"], &[]);
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    assert!(o1.status.success(), "{}", stderr(&o1));
    assert!(fs::read_to_string(find_impure_sidecar(&t1, "spawn_mac").unwrap()).unwrap().starts_with("2\t0\t"));
    assert!(!t1.join(".forge-ids/impure-macros").exists() && !store.join("v2/impure-macros").exists());

    // Clean rebuild in ws1 and fresh checkout ws2 both hit store.
    let expect = if proc_macro_links_cached() { 3 } else { 1 };
    fs::remove_dir_all(&t1).unwrap();
    let o2 = run_store_forge(&sb, &ws1, &store, &t1, &["check", "--llvm", "-p", "app"], &[]);
    assert!(o2.status.success() && parse_store_hits(&stderr(&o2)) >= expect, "{}", stderr(&o2));
    let o3 = run_store_forge(&sb, &ws2, &store, &t2, &["check", "--llvm", "-p", "app"], &[]);
    assert!(o3.status.success() && parse_store_hits(&stderr(&o3)) >= expect, "{}", stderr(&o3));

    // Read-only `reader_mac` hits store on same-checkout clean rebuild.
    sb.write("ws1/app/Cargo.toml", "[package]\nname=\"app\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\npure_mac={path=\"../pure_mac\"}\nreader_mac={path=\"../reader_mac\"}\n");
    sb.write("ws1/app/src/lib.rs", "pure_mac::answer!(); reader_mac::manifest_len!();\npub fn get() -> usize { ANSWER as usize + MLEN }\n");
    assert!(run_store_forge(&sb, &ws1, &store, &t1, &["check", "--llvm", "-p", "app"], &[]).status.success());
    fs::remove_dir_all(&t1).unwrap();
    let o4 = run_store_forge(&sb, &ws1, &store, &t1, &["check", "--llvm", "-p", "app"], &[]);
    assert!(o4.status.success() && parse_store_hits(&stderr(&o4)) >= expect, "{}", stderr(&o4));
}

#[test]
fn impure_network_file_writer_transitive_and_runtime_side_effect_macros_bypass_store() {
    let sb = Sandbox::new("impure-macros");
    let store = sb.join("store");
    let ws = sb.write_files("ws", &[
        ("Cargo.toml", "[workspace]\nmembers=[\"net_mac\",\"writer_mac\",\"wrapper_lib\",\"stripped_mac\",\"pure_mac\",\"unrelated\",\"app_net\",\"app_wrap\",\"app_gen\",\"app_pure\"]\nresolver=\"2\"\n[profile.dev.package.stripped_mac]\nstrip=\"symbols\"\n"),
        ("net_mac/Cargo.toml", "[package]\nname=\"net_mac\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[lib]\nproc-macro=true\n"),
        ("net_mac/src/lib.rs", "extern crate proc_macro;\nuse std::io::Read;\n#[proc_macro] pub fn live(_: proc_macro::TokenStream) -> proc_macro::TokenStream { let mut s = std::net::TcpStream::connect(std::env::var(\"TEST_ADDR\").unwrap()).unwrap(); let mut b = String::new(); s.read_to_string(&mut b).unwrap(); format!(\"pub const LIVE: u32 = {};\", b.trim()).parse().unwrap() }\n"),
        ("writer_mac/Cargo.toml", "[package]\nname=\"writer_mac\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[lib]\nproc-macro=true\n"),
        ("writer_mac/src/lib.rs", "extern crate proc_macro;\n#[proc_macro] pub fn emit(_: proc_macro::TokenStream) -> proc_macro::TokenStream { let d = std::path::PathBuf::from(std::env::var(\"TEST_SE_DIR\").unwrap()); std::fs::create_dir_all(&d).unwrap(); let cf = std::path::PathBuf::from(std::env::var(\"TEST_CF\").unwrap()); let n: u64 = std::fs::read_to_string(&cf).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0) + 1; std::fs::write(&cf, n.to_string()).unwrap(); std::fs::write(d.join(\"q.json\"), n.to_string()).unwrap(); \"pub const PREP: bool = true;\".parse().unwrap() }\n"),
        ("wrapper_lib/Cargo.toml", "[package]\nname=\"wrapper_lib\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\nwriter_mac={path=\"../writer_mac\"}\n"),
        ("wrapper_lib/src/lib.rs", "pub use writer_mac::emit;\n"),
        ("stripped_mac/Cargo.toml", "[package]\nname=\"stripped_mac\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[lib]\nproc-macro=true\n"),
        ("stripped_mac/src/lib.rs", "extern crate proc_macro;\n#[proc_macro] pub fn gen(_: proc_macro::TokenStream) -> proc_macro::TokenStream { let d = std::path::PathBuf::from(std::env::var(\"TEST_GEN_DIR\").unwrap()); let cf = std::path::PathBuf::from(std::env::var(\"TEST_GEN_CF\").unwrap()); let n: u64 = std::fs::read_to_string(&cf).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0) + 1; std::fs::write(&cf, n.to_string()).unwrap(); std::fs::write(d.join(\"out.txt\"), n.to_string()).unwrap(); \"pub const GEN: bool = true;\".parse().unwrap() }\n"),
        ("pure_mac/Cargo.toml", "[package]\nname=\"pure_mac\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[lib]\nproc-macro=true\n"),
        ("pure_mac/src/lib.rs", "extern crate proc_macro;\n#[proc_macro] pub fn pv(_: proc_macro::TokenStream) -> proc_macro::TokenStream { std::thread::sleep(std::time::Duration::from_millis(60)); \"pub const PV: u32 = 42;\".parse().unwrap() }\n"),
        ("unrelated/Cargo.toml", "[package]\nname=\"unrelated\"\nversion=\"0.1.0\"\nedition=\"2021\"\n"),
        ("unrelated/src/lib.rs", "pub fn helper() -> u32 { 7 }\n"),
        ("app_net/Cargo.toml", "[package]\nname=\"app_net\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\nnet_mac={path=\"../net_mac\"}\nunrelated={path=\"../unrelated\"}\n"),
        ("app_net/src/main.rs", "net_mac::live!(); fn main() { println!(\"{}\", LIVE + unrelated::helper()); }\n"),
        ("app_wrap/Cargo.toml", "[package]\nname=\"app_wrap\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\nwrapper_lib={path=\"../wrapper_lib\"}\nunrelated={path=\"../unrelated\"}\n"),
        ("app_wrap/src/lib.rs", "wrapper_lib::emit!(); pub fn ok() -> bool { PREP && unrelated::helper() == 7 }\n"),
        ("app_gen/Cargo.toml", "[package]\nname=\"app_gen\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\nstripped_mac={path=\"../stripped_mac\"}\nunrelated={path=\"../unrelated\"}\n"),
        ("app_gen/src/lib.rs", "stripped_mac::gen!(); pub fn ok() -> bool { GEN && unrelated::helper() == 7 }\n"),
        ("app_pure/Cargo.toml", "[package]\nname=\"app_pure\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\npure_mac={path=\"../pure_mac\"}\n"),
        ("app_pure/src/lib.rs", "pure_mac::pv!(); pub fn v() -> u32 { PV }\n"),
    ]);
    let target = ws.join("target");
    let expect_hits = if proc_macro_links_cached() { 2 } else { 1 };

    // 1. Network-importing proc-macro bypasses store; unrelated hits store.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let rval = Arc::new(AtomicUsize::new(100));
    let rv = rval.clone();
    let srv = thread::spawn(move || { for _ in 0..2 { let (mut s, _) = listener.accept().unwrap(); let _ = write!(s, "{}", rv.load(Ordering::SeqCst)); } });
    let bin = target.join("debug").join(format!("app_net{}", std::env::consts::EXE_SUFFIX));
    assert!(run_store_forge(&sb, &ws, &store, &target, &["build", "--llvm", "-p", "app_net"], &[("TEST_ADDR", &addr)]).status.success());
    assert_eq!(stdout(&Command::new(&bin).output().unwrap()).trim(), "107");
    fs::remove_dir_all(&target).unwrap();
    rval.store(200, Ordering::SeqCst);
    let o2 = run_store_forge(&sb, &ws, &store, &target, &["build", "--llvm", "-p", "app_net"], &[("TEST_ADDR", &addr)]);
    assert!(o2.status.success() && parse_store_hits(&stderr(&o2)) >= expect_hits && stdout(&Command::new(&bin).output().unwrap()).trim() == "207", "{}", stderr(&o2));
    srv.join().unwrap();

    // 2. Transitive re-export (`app_wrap -> wrapper_lib -> writer_mac`) bypasses store & explains why.
    let (se_dir, cf) = (target.join("custom_prep"), sb.join("cf.txt"));
    let env_w = [("TEST_SE_DIR", se_dir.to_str().unwrap()), ("TEST_CF", cf.to_str().unwrap())];
    assert!(run_store_forge(&sb, &ws, &store, &target, &["check", "--llvm", "-p", "app_wrap"], &env_w).status.success());
    assert_eq!(fs::read_to_string(&cf).unwrap().trim(), "1");
    fs::remove_dir_all(&target).unwrap();
    let o3 = run_store_forge(&sb, &ws, &store, &target, &["check", "--llvm", "-p", "app_wrap", "--explain-misses"], &env_w);
    let e3 = stderr(&o3);
    assert!(o3.status.success() && fs::read_to_string(&cf).unwrap().trim() == "2" && e3.contains("via wrapper_lib -> writer_mac") && e3.contains("the dylib guard does not cover this unit"), "{e3}");

    // 3. Stripped macro mutating `target/gen-out` is caught at runtime without poisoning sibling `pure_mac`.
    let (gen_dir, gcf, site_dir) = (target.join("gen-out"), sb.join("gcf.txt"), target.join("site"));
    fs::create_dir_all(&gen_dir).unwrap();
    let env_g = [("TEST_GEN_DIR", gen_dir.to_str().unwrap()), ("TEST_GEN_CF", gcf.to_str().unwrap())];
    assert!(run_store_forge(&sb, &ws, &store, &target, &["check", "--llvm", "-p", "app_gen"], &env_g).status.success());
    fs::remove_dir_all(target.join("debug")).unwrap();
    let og = run_store_forge(&sb, &ws, &store, &target, &["check", "--llvm", "-p", "app_gen"], &env_g);
    assert!(og.status.success() && fs::read_to_string(&gcf).unwrap().trim() == "2" && !target.join(".forge-ids/impure-macros").exists());

    fs::create_dir_all(&site_dir).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let (s2, sf) = (stop.clone(), site_dir.join("bundle.js"));
    let bg = thread::spawn(move || { while !s2.load(Ordering::Relaxed) { let _ = fs::write(&sf, b"// js\n"); thread::sleep(Duration::from_millis(2)); } });
    assert!(run_store_forge(&sb, &ws, &store, &target, &["check", "--llvm", "-p", "app_pure"], &[]).status.success());
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    assert!(fs::read_to_string(find_impure_sidecar(&target, "pure_mac").unwrap()).unwrap().starts_with("2\t0\t"));
}

#[cfg(unix)]
mod unix_fallbacks {
    use super::*;
    use std::os::unix::fs::MetadataExt;

    fn backend() -> Option<PathBuf> {
        std::env::var_os("FORGE_BACKEND").map(PathBuf::from).filter(|p| p.is_file())
    }

    fn write_strip_backend_rustc(sb: &Sandbox, calls: &Path, extra_on_link: &str) -> PathBuf {
        let p = sb.join("bin/rustc");
        common::fake_script(&p, &format!(
            "crate=''; be=llvm; emit_link=0; prev=''\n\
             for a in \"$@\"; do\n\
               case \"$prev\" in --crate-name) crate=\"$a\";; -Z) case \"$a\" in codegen-backend=*) be=forge;; esac;; esac\n\
               case \"$a\" in --crate-name=*) crate=\"${{a#--crate-name=}}\";; -Zcodegen-backend=*) be=forge;; --emit=*link*) emit_link=1;; esac; prev=\"$a\"\n\
             done\n\
             [ \"$be\" = forge ] && [ \"${{__FORGE_LLVM_CODEGEN:-0}}\" = 1 ] && be=llvm\n\
             if [ -n \"$crate\" ] && [ \"$emit_link\" = 1 ]; then\n  echo \"$crate $be\" >> {calls:?}\n{extra_on_link}\nfi\n\
             n=$#; i=0; skip=0\n\
             while [ $i -lt $n ]; do a=\"$1\"; shift; i=$((i+1)); [ $skip = 1 ] && {{ skip=0; continue; }}\n\
               case \"$a\" in -Zcodegen-backend=*) continue;; -Z) case \"${{1:-}}\" in codegen-backend=*) skip=1; continue;; esac;; esac\n\
               set -- \"$@\" \"$a\"\n\
             done\nexec {:?} \"$@\"",
            common::toolchain_rustc()
        ));
        p
    }

    #[test]
    fn host_macro_and_host_lib_fallback_and_strict_no_llvm_fallback() {
        // 1. Unwinding dev build demotes crashing proc-macro AND transitive shared libs (leaf, mid, mac) to LLVM,
        //    and up-to-date follow-up build reports persisted llvm-only choice with 0 rustc calls.
        let sb = Sandbox::new("host-mac-fb");
        let ws = sb.write_files("ws", &[
            ("Cargo.toml", "[workspace]\nmembers=[\"app\",\"mac\",\"mid\",\"leaf\"]\nresolver=\"2\"\n"),
            ("leaf/Cargo.toml", "[package]\nname=\"leaf\"\nversion=\"0.1.0\"\nedition=\"2021\"\n"),
            ("leaf/src/lib.rs", "pub fn answer() -> u32 { 42 }\n"),
            ("mid/Cargo.toml", "[package]\nname=\"mid\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\nleaf={path=\"../leaf\"}\n"),
            ("mid/src/lib.rs", "pub fn value() -> u32 { leaf::answer() }\n"),
            ("mac/Cargo.toml", "[package]\nname=\"mac\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[lib]\nproc-macro=true\n[dependencies]\nmid={path=\"../mid\"}\n"),
            ("mac/src/lib.rs", "extern crate proc_macro;\n#[proc_macro] pub fn gen(_: proc_macro::TokenStream) -> proc_macro::TokenStream { format!(\"pub const N: u32 = {};\", mid::value()).parse().unwrap() }\n"),
            ("app/Cargo.toml", "[package]\nname=\"app\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\nmac={path=\"../mac\"}\nmid={path=\"../mid\"}\n"),
            ("app/src/lib.rs", "mac::gen!(); pub fn check() -> u32 { N + mid::value() }\n"),
        ]);
        let fake_be = sb.write(format!("librustc_codegen_forge.{}", std::env::consts::DLL_EXTENSION), b"fake");
        let (calls, leaf_be) = (sb.join("calls"), sb.join("leaf-be"));
        let shim = write_strip_backend_rustc(&sb, &calls, &format!(
            "  [ \"$crate\" = leaf ] && printf '%s' \"$be\" > {leaf_be:?}\n  if [ \"$crate\" = app ] && [ -f {leaf_be:?} ] && [ \"$(cat {leaf_be:?})\" = forge ]; then kill -11 $$; fi"
        ));
        let run = |args: &[&str], env: &[(&str, &str)]| {
            let mut cmd = sb.forge_cmd(&ws, args, env);
            cmd.env("FORGE_BACKEND", &fake_be).env("FORGE_RUSTC", &shim).env("FORGE_STORE", sb.join("store")).env("FORGE_NATIVE_CACHE", "0");
            cmd.output().unwrap()
        };

        // Strict mode refuses live proc-macro crash without writing llvm-only markers.
        let strict = run(&["build", "-p", "app", "--no-store", "--offline", "--quiet"], &[("FORGE_NO_LLVM_FALLBACK", "1")]);
        assert!(!strict.status.success() && stderr(&strict).contains("--no-llvm-fallback forbids that") && !sb.join("store/v2/llvm-only").exists());

        // Non-strict demotes leaf, mid, mac to LLVM.
        let _ = fs::remove_file(&calls);
        let ok = run(&["build", "-p", "app", "--no-store", "--offline"], &[]);
        let rec = fs::read_to_string(&calls).unwrap();
        assert!(ok.status.success() && stderr(&ok).contains("using LLVM for it and for the host libraries it links"), "{}\n{rec}", stderr(&ok));
        for expect in ["leaf forge\n", "mid forge\n", "mac forge\n", "leaf llvm\n", "mid llvm\n", "mac llvm\n"] {
            assert!(rec.contains(expect), "missing {expect} in:\n{rec}");
        }

        // Up-to-date build reports persisted llvm-only with 0 compiles; strict mode refuses persisted llvm-only!
        let _ = fs::remove_file(&calls);
        let up = run(&["build", "-p", "app", "--no-store", "--offline"], &[]);
        assert!(up.status.success() && !calls.exists() && stderr(&up).contains("in an earlier build: `mac` and the host libraries it links are compiled with LLVM"));
        let strict2 = run(&["build", "-p", "app", "--no-store", "--offline", "--no-llvm-fallback"], &[]);
        assert!(!strict2.status.success() && stderr(&strict2).contains("--no-llvm-fallback forbids that"));

        // 2. Host library backend failure in `panic = "abort"` profile also respects `--no-llvm-fallback`.
        let sb2 = Sandbox::new("host-lib-fb");
        let ws2 = sb2.write_files("ws", &[
            ("Cargo.toml", "[workspace]\nmembers=[\"app\",\"mac\",\"leaf\"]\nresolver=\"2\"\n[profile.dev]\npanic=\"abort\"\n"),
            ("leaf/Cargo.toml", "[package]\nname=\"leaf\"\nversion=\"0.1.0\"\nedition=\"2021\"\n"),
            ("leaf/src/lib.rs", "pub fn answer() -> u32 { 42 }\n"),
            ("mac/Cargo.toml", "[package]\nname=\"mac\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[lib]\nproc-macro=true\n[dependencies]\nleaf={path=\"../leaf\"}\n"),
            ("mac/src/lib.rs", "extern crate proc_macro;\n#[proc_macro] pub fn gen(_: proc_macro::TokenStream) -> proc_macro::TokenStream { format!(\"pub const N: u32 = {};\", leaf::answer()).parse().unwrap() }\n"),
            ("app/Cargo.toml", "[package]\nname=\"app\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\nmac={path=\"../mac\"}\n"),
            ("app/src/lib.rs", "mac::gen!(); pub fn check() -> u32 { N }\n"),
        ]);
        let fake_be2 = sb2.write(format!("librustc_codegen_forge.{}", std::env::consts::DLL_EXTENSION), b"fake");
        let calls2 = sb2.join("calls");
        let shim2 = write_strip_backend_rustc(&sb2, &calls2, "  if [ \"$crate\" = leaf ] && [ \"$be\" = forge ]; then echo '{\"$message_type\":\"diagnostic\",\"message\":\"forge failed to compile leaf.cgu.0: unsupported\"}' >&2; exit 101; fi");
        let run2 = |args: &[&str], env: &[(&str, &str)]| {
            let mut cmd = sb2.forge_cmd(&ws2, args, env);
            cmd.env("FORGE_BACKEND", &fake_be2).env("FORGE_RUSTC", &shim2).env("FORGE_STORE", sb2.join("store")).env("FORGE_NATIVE_CACHE", "0");
            cmd.output().unwrap()
        };
        let fail = run2(&["build", "-p", "app", "--no-store", "--offline"], &[("FORGE_NO_LLVM_FALLBACK", "1")]);
        assert!(!fail.status.success() && stderr(&fail).contains("the Forge backend cannot compile `leaf`") && !fs::read_to_string(&calls2).unwrap_or_default().contains("leaf llvm\n"));
        assert!(run2(&["build", "-p", "app", "--no-store", "--offline"], &[]).status.success());
        let _ = fs::remove_file(&calls2);
        let up2 = run2(&["build", "-p", "app", "--no-store", "--offline"], &[]);
        assert!(up2.status.success() && !calls2.exists() && stderr(&up2).contains("`leaf` is compiled with LLVM"));
    }

    #[test]
    fn inline_llvm_fallback_retries_in_one_cargo_run_preserving_rmeta() {
        let Some(plugin) = backend() else { return };
        let sb = Sandbox::new("inline-fb");
        let ws = sb.write_files("ws", &[
            ("Cargo.toml", "[workspace]\nmembers=[\"app\",\"mid\",\"dep\"]\nresolver=\"2\"\n[profile.dev]\npanic=\"abort\"\n"),
            ("dep/Cargo.toml", "[package]\nname=\"dep\"\nversion=\"0.1.0\"\nedition=\"2021\"\n"),
            ("dep/src/lib.rs", "pub fn twice(x: u32) -> u32 { x * 2 }\npub fn warned() { let unused = 1; }\n"),
            ("mid/Cargo.toml", "[package]\nname=\"mid\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\ndep={path=\"../dep\"}\n"),
            ("mid/src/lib.rs", "pub fn four(x: u32) -> u32 { dep::twice(dep::twice(x)) }\n"),
            ("app/Cargo.toml", "[package]\nname=\"app\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\nmid={path=\"../mid\"}\n"),
            ("app/src/main.rs", "fn main() { println!(\"{}\", mid::four(10)); }\n"),
        ]);
        let calls = sb.join("calls");
        let sync = sb.join("sync");
        fs::create_dir_all(&sync).unwrap();
        let shim = sb.join("bin/rustc");
        common::fake_script(&shim, &format!(
            "crate=$(printf '%s\\n' \"$@\" | grep -A1 -x -- --crate-name | tail -1)\n\
             case \" $* \" in *codegen-backend=*) be=forge;; *) be=llvm;; esac\n\
             [ \"${{__FORGE_LLVM_CODEGEN:-0}}\" = 1 ] && be=forge+llvm\n\
             [ -n \"$crate\" ] && echo \"$crate $be\" >> {calls:?}\n\
             if [ -n \"${{SYNC:-}}\" ] && [ \"$crate $be\" = 'mid forge' ]; then {r:?} \"$@\"; rc=$?; : > \"$SYNC/mid-done\"; exit $rc; fi\n\
             if [ -n \"${{SYNC:-}}\" ] && [ \"$crate $be\" = 'dep forge+llvm' ]; then\n\
               i=0; while [ ! -e \"$SYNC/mid-done\" ] && [ $i -lt 600 ]; do sleep 0.1; i=$((i+1)); done\n\
               out=$(printf '%s\\n' \"$@\" | grep -A1 -x -- --out-dir | tail -1)\n\
               for f in \"$out\"/libdep-*.rmeta; do ln \"$f\" \"$SYNC/dep.rmeta.before\" && printf '%s' \"$f\" > \"$SYNC/dep.rmeta.path\"; done\n\
             fi\nexec {r:?} \"$@\"",
            r = common::toolchain_rustc()
        ));
        let run = |args: &[&str], env: &[(&str, &str)]| {
            let _ = fs::remove_file(&calls);
            let mut cmd = sb.forge_cmd(&ws, args, env);
            cmd.arg("--offline").env("FORGE_BACKEND", &plugin).env("FORGE_RUSTC", &shim).env("FORGE_NATIVE_CACHE", "0");
            cmd.output().unwrap()
        };
        let get_calls = |k: &str| fs::read_to_string(&calls).unwrap_or_default().lines().filter_map(|l| l.strip_prefix(k)?.strip_prefix(' ').map(str::to_owned)).collect::<Vec<_>>();

        // Strict fails without retrying.
        let strict = run(&["build", "--no-llvm-fallback"], &[("FORGE_TEST_PANIC", "dep")]);
        assert!(!strict.status.success() && get_calls("dep") == ["forge"] && stderr(&strict).contains("--no-llvm-fallback forbids that"));

        // Non-strict retries inline in one cargo run, preserves `.rmeta` inode, and next build is a no-op.
        let env = [("FORGE_TEST_PANIC", "dep"), ("FORGE_SCHEDULER", "0"), ("SYNC", sync.to_str().unwrap())];
        let ok = run(&["build"], &env);
        let e = stderr(&ok);
        assert!(ok.status.success() && e.matches("Finished `").count() == 1 && get_calls("dep") == ["forge", "forge+llvm"] && get_calls("mid") == ["forge"], "{e}");
        let rmeta = ws.join(fs::read_to_string(sync.join("dep.rmeta.path")).unwrap());
        assert_eq!(fs::metadata(sync.join("dep.rmeta.before")).unwrap().ino(), fs::metadata(&rmeta).unwrap().ino());
        let noop = run(&["build"], &env);
        assert!(noop.status.success() && !stderr(&noop).contains("Compiling "));
        assert_eq!(stdout(&Command::new(ws.join("target/debug/app")).output().unwrap()).trim(), "40");
    }

    #[test]
    fn zero_config_impure_macro_reuses_local_backend_record_and_guards_unused_dylib() {
        let Some(plugin) = backend() else { return };
        let sb = Sandbox::new("zero-cfg-mac");
        let ws = sb.write_files("ws", &[
            ("Cargo.toml", "[workspace]\nmembers=[\"writer_mac\",\"app\",\"show\",\"quiet\"]\nresolver=\"2\"\n"),
            ("writer_mac/Cargo.toml", "[package]\nname=\"writer_mac\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[lib]\nproc-macro=true\n"),
            ("writer_mac/src/lib.rs", "extern crate proc_macro;\nuse std::io::Write;\n#[proc_macro] pub fn emit(_: proc_macro::TokenStream) -> proc_macro::TokenStream { let mut f = std::fs::OpenOptions::new().create(true).append(true).open(std::env::var(\"CF\").unwrap()).unwrap(); f.write_all(b\"run\\n\").unwrap(); let v: u64 = std::env::var(\"VAL\").unwrap().parse().unwrap(); format!(\"pub const VALUE: u64 = {v};\").parse().unwrap() }\n"),
            ("app/Cargo.toml", "[package]\nname=\"app\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\nwriter_mac={path=\"../writer_mac\"}\n"),
            ("app/src/lib.rs", "writer_mac::emit!();\npub fn mix(xs: &[u64]) -> u64 { xs.iter().fold(VALUE, |a, x| a.rotate_left(5) ^ x.wrapping_mul(0x9e37_79b9_7f4a_7c15)) }\n"),
            ("show/Cargo.toml", "[package]\nname=\"show\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\napp={path=\"../app\"}\n"),
            ("show/src/main.rs", "fn main() { println!(\"{} {}\", app::VALUE, app::mix(&[1, 2, 3])); }\n"),
            ("quiet/Cargo.toml", "[package]\nname=\"quiet\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\nwriter_mac={path=\"../writer_mac\"}\n"),
            ("quiet/src/lib.rs", "#[inline(never)] pub fn quiet() -> u64 { 42 }\n"),
        ]);
        let (store, cf) = (sb.join("store"), sb.join("counter.txt"));
        let runs = || fs::read_to_string(&cf).map_or(0, |s| s.lines().count());
        let build = |t: &str, v: u64| {
            let mut cmd = sb.forge_cmd(&ws, &["build", "--release", "--offline"], &[
                ("FORGE_BACKEND", plugin.to_str().unwrap()), ("FORGE_STORE", store.to_str().unwrap()),
                ("CARGO_TARGET_DIR", sb.join(t).to_str().unwrap()), ("FORGE_SCHEDULER", "0"),
                ("FORGE_NATIVE_CACHE", "0"), ("FORGE_VERBOSE", "1"), ("CARGO_INCREMENTAL", "0"),
                ("CF", cf.to_str().unwrap()), ("VAL", &v.to_string()),
            ]);
            let out = cmd.output().unwrap();
            assert!(out.status.success(), "{}", stderr(&out));
            stderr(&out)
        };
        let cold = build("t1", 7);
        assert!(runs() == 1 && cold.contains("forge:   miss quiet ") && cold.contains(" stored"));
        let warm = build("t2", 7);
        assert!(runs() == 2 && warm.contains("forge:   backend-reuse app ") && warm.contains("forge:   hit quiet "), "{warm}");
        let changed = build("t3", 9);
        assert!(runs() == 3 && !changed.contains("forge:   backend-reuse app "));
        // Corrupting local record rebuilds cleanly without panicking.
        for e in fs::read_dir(store.join("v2/lto/libraries")).into_iter().flatten().flatten() {
            if e.path().extension().is_some_and(|x| x == "local") {
                let mut b = fs::read(e.path()).unwrap();
                let mid = b.len() / 2;
                b[mid] ^= 0xff;
                fs::write(e.path(), b).unwrap();
            }
        }
        let healed = build("t4", 9);
        assert!(!healed.contains("forge:   backend-reuse app ") && !healed.contains("panicked"));
        assert!(build("t5", 9).contains("forge:   backend-reuse app "));
    }
}
