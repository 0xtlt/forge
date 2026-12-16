//! Integration tests for:
//! 1. Pure proc-macro caching (zero false positives across clean rebuilds and checkouts).
//! 2. Dynamic impure proc-macro detection and automatic shared-store bypass
//!    (network/socket capabilities and filesystem side-effect writes).
//! 3. Transitive re-export propagation (`app -> wrapper_lib -> impure_macro`).
//! 4. Generic third-party `cargo-*` subcommand forwarding (`forge <subcmd> ...`).

use std::fs;
use std::io::Write;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "forge-dyn-impure-{tag}-{}-{nonce}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_forge(
    cwd: &Path,
    home: &Path,
    store: &Path,
    target: &Path,
    args: &[&str],
    extra_env: &[(&str, &str)],
) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
    cmd.current_dir(cwd)
        .args(args)
        .env("CARGO_NET_OFFLINE", "true")
        .env("CARGO_INCREMENTAL", "0")
        .env("FORGE_HOME", home)
        .env("FORGE_STORE", store)
        .env("CARGO_TARGET_DIR", target)
        .env("FORGE_SCHEDULER", "0")
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER");
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output().unwrap()
}

fn parse_store_hits(stderr: &str) -> u64 {
    // Format: `forge: N unit(s) from the store (...), M compiled (...)`
    for line in stderr.lines() {
        if let Some(rest) = line.strip_prefix("forge: ")
            && let Some(num) = rest.split_whitespace().next()
            && rest.contains("from the store")
            && let Ok(n) = num.parse::<u64>()
        {
            return n;
        }
    }
    0
}

/// On Windows MSVC CI (`LIB` env var set), Forge intentionally skips storing
/// linked artifacts (including proc-macro DLLs) because `LIB` search paths are
/// not tracked. Non-link units (`rlib`, `check` metadata) still hit the store.
fn proc_macro_links_cached() -> bool {
    !(cfg!(windows) && std::env::var_os("LIB").is_some())
}

fn write_pure_workspace(root: &Path) {
    fs::create_dir_all(root.join("pure_mac/src")).unwrap();
    fs::create_dir_all(root.join("reader_mac/src")).unwrap();
    fs::create_dir_all(root.join("app/src")).unwrap();

    fs::write(
        root.join("Cargo.toml"),
        "[workspace]\nmembers = [\"pure_mac\", \"reader_mac\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();

    fs::write(
        root.join("pure_mac/Cargo.toml"),
        "[package]\nname = \"pure_mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[lib]\nproc-macro = true\n",
    )
    .unwrap();
    fs::write(
        root.join("pure_mac/src/lib.rs"),
        r#"extern crate proc_macro;
use proc_macro::TokenStream;

#[proc_macro]
pub fn answer(_input: TokenStream) -> TokenStream {
    "pub const ANSWER: u32 = 42;".parse().unwrap()
}
"#,
    )
    .unwrap();

    fs::write(
        root.join("reader_mac/Cargo.toml"),
        "[package]\nname = \"reader_mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[lib]\nproc-macro = true\n",
    )
    .unwrap();
    fs::write(
        root.join("reader_mac/src/lib.rs"),
        r#"extern crate proc_macro;
use proc_macro::TokenStream;

#[proc_macro]
pub fn manifest_len(_input: TokenStream) -> TokenStream {
    let dir = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
    let len = std::fs::read_to_string(format!("{dir}/Cargo.toml"))
        .map(|s| s.len())
        .unwrap_or(0);
    format!("pub const MANIFEST_LEN: usize = {len};").parse().unwrap()
}
"#,
    )
    .unwrap();

    fs::write(
        root.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\npure_mac = { path = \"../pure_mac\" }\n",
    )
    .unwrap();
    fs::write(
        root.join("app/src/lib.rs"),
        "pure_mac::answer!();\npub fn get() -> u32 { ANSWER }\n",
    )
    .unwrap();
}

#[test]
fn pure_proc_macro_hits_shared_store_across_clean_and_second_checkout() {
    let tmp = TempDir::new("pure");
    let home = tmp.path().join("home");
    let store = tmp.path().join("store");
    let ws1 = tmp.path().join("ws1");
    let ws2 = tmp.path().join("ws2");
    write_pure_workspace(&ws1);
    write_pure_workspace(&ws2);

    // First build populates the shared store.
    let target1 = ws1.join("target");
    let out1 = run_forge(&ws1, &home, &store, &target1, &["check", "--llvm", "-p", "app"], &[]);
    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    assert!(out1.status.success(), "first build failed: {stderr1}");

    // Clean rebuild in the same checkout must hit the store for app (and pure_mac when proc-macro links are cached).
    let expected_pure_hits = if proc_macro_links_cached() { 2 } else { 1 };
    fs::remove_dir_all(&target1).unwrap();
    let out2 = run_forge(&ws1, &home, &store, &target1, &["check", "--llvm", "-p", "app"], &[]);
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "second build failed: {stderr2}");
    assert!(
        parse_store_hits(&stderr2) >= expected_pure_hits,
        "expected >= {expected_pure_hits} store hit(s) after clean, got: {stderr2}"
    );

    // Second checkout must ALSO hit the store for app (and pure_mac when proc-macro links are cached).
    let target2 = ws2.join("target");
    let out3 = run_forge(&ws2, &home, &store, &target2, &["check", "--llvm", "-p", "app"], &[]);
    let stderr3 = String::from_utf8_lossy(&out3.stderr);
    assert!(out3.status.success(), "second checkout failed: {stderr3}");
    assert!(
        parse_store_hits(&stderr3) >= expected_pure_hits,
        "expected >= {expected_pure_hits} store hit(s) in second checkout, got: {stderr3}"
    );

    // A read-only proc-macro reading CARGO_MANIFEST_DIR + std::fs::read_to_string
    // is NOT marked impure and still hits the store on a same-checkout clean rebuild.
    fs::write(
        ws1.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\npure_mac = { path = \"../pure_mac\" }\nreader_mac = { path = \"../reader_mac\" }\n",
    )
    .unwrap();
    fs::write(
        ws1.join("app/src/lib.rs"),
        "pure_mac::answer!();\nreader_mac::manifest_len!();\npub fn get() -> usize { ANSWER as usize + MANIFEST_LEN }\n",
    )
    .unwrap();
    let out4 = run_forge(&ws1, &home, &store, &target1, &["check", "--llvm", "-p", "app"], &[]);
    assert!(out4.status.success(), "reader build 1 failed: {}", String::from_utf8_lossy(&out4.stderr));
    fs::remove_dir_all(&target1).unwrap();
    let out5 = run_forge(&ws1, &home, &store, &target1, &["check", "--llvm", "-p", "app"], &[]);
    let stderr5 = String::from_utf8_lossy(&out5.stderr);
    assert!(out5.status.success(), "reader build 2 failed: {stderr5}");
    let expected_reader_hits = if proc_macro_links_cached() { 3 } else { 1 };
    assert!(
        parse_store_hits(&stderr5) >= expected_reader_hits,
        "expected >= {expected_reader_hits} store hit(s) on same-checkout clean rebuild, got: {stderr5}"
    );
}

#[test]
fn subprocess_spawning_proc_macro_remains_cacheable() {
    let tmp = TempDir::new("spawn-pure");
    let home = tmp.path().join("home");
    let store = tmp.path().join("store");
    let ws1 = tmp.path().join("ws1");
    let ws2 = tmp.path().join("ws2");

    for ws in [&ws1, &ws2] {
        fs::create_dir_all(ws.join("spawn_mac/src")).unwrap();
        fs::create_dir_all(ws.join("app/src")).unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            "[workspace]\nmembers = [\"spawn_mac\", \"app\"]\nresolver = \"2\"\n",
        )
        .unwrap();
        fs::write(
            ws.join("spawn_mac/Cargo.toml"),
            "[package]\nname = \"spawn_mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[lib]\nproc-macro = true\n",
        )
        .unwrap();
        // Mirrors proc-macros that spawn `$CARGO` (such as `locate-project`) via
        // `std::process::Command::new(...)`: subprocess imports must stay Clean.
        fs::write(
            ws.join("spawn_mac/src/lib.rs"),
            r#"extern crate proc_macro;
use proc_macro::TokenStream;
use std::process::Command;

#[proc_macro]
pub fn cargo_ok(_input: TokenStream) -> TokenStream {
    let cargo = std::env::var("CARGO").expect("CARGO set");
    let out = Command::new(cargo).arg("--version").output().expect("spawn cargo --version");
    assert!(out.status.success());
    "pub const CARGO_OK: bool = true;".parse().unwrap()
}
"#,
        )
        .unwrap();
        fs::write(
            ws.join("app/Cargo.toml"),
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nspawn_mac = { path = \"../spawn_mac\" }\n",
        )
        .unwrap();
        fs::write(
            ws.join("app/src/lib.rs"),
            "spawn_mac::cargo_ok!();\npub fn ok() -> bool { CARGO_OK }\n",
        )
        .unwrap();
    }

    let expected_hits = if proc_macro_links_cached() { 2 } else { 1 };
    let target1 = ws1.join("target");
    let out1 = run_forge(&ws1, &home, &store, &target1, &["check", "--llvm", "-p", "app"], &[]);
    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    assert!(out1.status.success(), "spawn build 1 failed: {stderr1}");

    // Verify the compiled proc-macro sidecar was explicitly recorded as clean (`2\t0\t`).
    fn find_impure_sidecar(dir: &Path, needle: &str) -> Option<PathBuf> {
        let mut stack = vec![dir.to_path_buf()];
        while let Some(cur) = stack.pop() {
            let Ok(rd) = fs::read_dir(&cur) else { continue };
            for entry in rd.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if let Some(name) = path.file_name().and_then(|n| n.to_str())
                    && name.contains(needle)
                    && name.ends_with(".impure-macro")
                {
                    return Some(path);
                }
            }
        }
        None
    }
    let sidecar = find_impure_sidecar(&target1, "spawn_mac")
        .expect("spawn_mac .impure-macro sidecar must exist");
    let sidecar_text = fs::read_to_string(&sidecar).unwrap();
    assert!(
        sidecar_text.starts_with("2\t0\t"),
        "expected subprocess-spawning proc-macro to be marked clean, got: {sidecar_text:?}"
    );

    // Clean rebuild in the same checkout must hit the store.
    fs::remove_dir_all(&target1).unwrap();
    let out2 = run_forge(&ws1, &home, &store, &target1, &["check", "--llvm", "-p", "app"], &[]);
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "spawn build 2 failed: {stderr2}");
    assert!(
        parse_store_hits(&stderr2) >= expected_hits,
        "expected >= {expected_hits} store hit(s) for subprocess-spawning proc-macro after clean, got: {stderr2}"
    );

    // Second checkout must ALSO hit the store.
    let target2 = ws2.join("target");
    let out3 = run_forge(&ws2, &home, &store, &target2, &["check", "--llvm", "-p", "app"], &[]);
    let stderr3 = String::from_utf8_lossy(&out3.stderr);
    assert!(out3.status.success(), "spawn checkout 2 failed: {stderr3}");
    assert!(
        parse_store_hits(&stderr3) >= expected_hits,
        "expected >= {expected_hits} store hit(s) in second checkout, got: {stderr3}"
    );
}

#[test]
fn impure_network_proc_macro_dynamically_bypasses_shared_store() {
    let tmp = TempDir::new("net-impure");
    let home = tmp.path().join("home");
    let store = tmp.path().join("store");
    let ws = tmp.path().join("ws");
    let target = ws.join("target");

    fs::create_dir_all(ws.join("net_mac/src")).unwrap();
    fs::create_dir_all(ws.join("unrelated/src")).unwrap();
    fs::create_dir_all(ws.join("app/src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"net_mac\", \"unrelated\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("net_mac/Cargo.toml"),
        "[package]\nname = \"net_mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[lib]\nproc-macro = true\n",
    )
    .unwrap();
    fs::write(
        ws.join("net_mac/src/lib.rs"),
        r#"extern crate proc_macro;
use proc_macro::TokenStream;
use std::io::Read;
use std::net::TcpStream;

#[proc_macro]
pub fn live_value(_input: TokenStream) -> TokenStream {
    let addr = std::env::var("TEST_MACRO_ADDR").expect("TEST_MACRO_ADDR set");
    let mut stream = TcpStream::connect(&addr).expect("connect to test server");
    let mut buf = String::new();
    stream.read_to_string(&mut buf).expect("read value");
    let v: u32 = buf.trim().parse().expect("u32");
    format!("pub const LIVE: u32 = {v};").parse().unwrap()
}
"#,
    )
    .unwrap();
    fs::write(
        ws.join("unrelated/Cargo.toml"),
        "[package]\nname = \"unrelated\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(ws.join("unrelated/src/lib.rs"), "pub fn helper() -> u32 { 7 }\n").unwrap();
    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nnet_mac = { path = \"../net_mac\" }\nunrelated = { path = \"../unrelated\" }\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/src/main.rs"),
        "net_mac::live_value!();\nfn main() { println!(\"{}\", LIVE + unrelated::helper()); }\n",
    )
    .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let response_val = Arc::new(AtomicUsize::new(100));
    let hit_count = Arc::new(AtomicUsize::new(0));
    let rv = response_val.clone();
    let hc = hit_count.clone();
    let server = thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().unwrap();
            hc.fetch_add(1, Ordering::SeqCst);
            let val = rv.load(Ordering::SeqCst);
            let _ = write!(stream, "{val}");
        }
    });

    let bin = target.join("debug").join(format!("app{}", std::env::consts::EXE_SUFFIX));

    // Build 1: server returns 100 -> binary prints 107.
    let out1 = run_forge(
        &ws,
        &home,
        &store,
        &target,
        &["build", "--llvm", "-p", "app"],
        &[("TEST_MACRO_ADDR", &addr)],
    );
    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    assert!(out1.status.success(), "build 1 failed: {stderr1}");
    let run1 = Command::new(&bin).output().unwrap();
    assert!(run1.status.success());
    assert_eq!(String::from_utf8_lossy(&run1.stdout).trim(), "107");
    assert_eq!(hit_count.load(Ordering::SeqCst), 1);

    // Clean target, change live server response to 200, rebuild.
    // net_mac and unrelated MUST hit the shared store, while app MUST bypass it and print 207!
    fs::remove_dir_all(&target).unwrap();
    response_val.store(200, Ordering::SeqCst);
    let out2 = run_forge(
        &ws,
        &home,
        &store,
        &target,
        &["build", "--llvm", "-p", "app"],
        &[("TEST_MACRO_ADDR", &addr)],
    );
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "build 2 failed: {stderr2}");
    let run2 = Command::new(&bin).output().unwrap();
    assert!(run2.status.success());
    assert_eq!(
        String::from_utf8_lossy(&run2.stdout).trim(),
        "207",
        "impure network proc-macro served stale cached artifact: {stderr2}"
    );
    assert_eq!(hit_count.load(Ordering::SeqCst), 2);
    let expected_hits = if proc_macro_links_cached() { 2 } else { 1 };
    assert!(
        parse_store_hits(&stderr2) >= expected_hits,
        "expected >= {expected_hits} store hit(s) for unrelated (+ net_mac when cached): {stderr2}"
    );
    server.join().unwrap();
}

#[test]
fn impure_file_writer_and_transitive_reexport_bypass_shared_store() {
    let tmp = TempDir::new("transitive-writer");
    let home = tmp.path().join("home");
    let store = tmp.path().join("store");
    let ws = tmp.path().join("ws");
    let target = ws.join("target");
    let side_effect_dir = target.join("custom_prep_out");

    fs::create_dir_all(ws.join("writer_mac/src")).unwrap();
    fs::create_dir_all(ws.join("wrapper_lib/src")).unwrap();
    fs::create_dir_all(ws.join("unrelated/src")).unwrap();
    fs::create_dir_all(ws.join("app/src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"writer_mac\", \"wrapper_lib\", \"unrelated\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("writer_mac/Cargo.toml"),
        "[package]\nname = \"writer_mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[lib]\nproc-macro = true\n",
    )
    .unwrap();
    fs::write(
        ws.join("writer_mac/src/lib.rs"),
        r#"extern crate proc_macro;
use proc_macro::TokenStream;
use std::path::PathBuf;

#[proc_macro]
pub fn emit_artifact(_input: TokenStream) -> TokenStream {
    let out_dir = PathBuf::from(std::env::var("TEST_SIDE_EFFECT_DIR").expect("TEST_SIDE_EFFECT_DIR"));
    std::fs::create_dir_all(&out_dir).expect("create side effect dir");
    let counter_file = PathBuf::from(std::env::var("TEST_COUNTER_FILE").expect("TEST_COUNTER_FILE"));
    let prev: u64 = std::fs::read_to_string(&counter_file)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0);
    let next = prev + 1;
    std::fs::write(&counter_file, next.to_string()).expect("write counter");
    std::fs::write(out_dir.join("query.json"), format!("{{\"run\":{next}}}")).expect("write artifact");
    "pub const PREPARED: bool = true;".parse().unwrap()
}
"#,
    )
    .unwrap();
    // Re-exporting wrapper library: `app` depends ONLY on `wrapper_lib`, never on `writer_mac`.
    fs::write(
        ws.join("wrapper_lib/Cargo.toml"),
        "[package]\nname = \"wrapper_lib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nwriter_mac = { path = \"../writer_mac\" }\n",
    )
    .unwrap();
    fs::write(
        ws.join("wrapper_lib/src/lib.rs"),
        "pub use writer_mac::emit_artifact;\n",
    )
    .unwrap();
    fs::write(
        ws.join("unrelated/Cargo.toml"),
        "[package]\nname = \"unrelated\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(ws.join("unrelated/src/lib.rs"), "pub fn ok() -> bool { true }\n").unwrap();
    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nwrapper_lib = { path = \"../wrapper_lib\" }\nunrelated = { path = \"../unrelated\" }\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/src/lib.rs"),
        "wrapper_lib::emit_artifact!();\npub fn check() -> bool { PREPARED && unrelated::ok() }\n",
    )
    .unwrap();

    let counter_file = tmp.path().join("counter.txt");
    let se_str = side_effect_dir.to_string_lossy().into_owned();
    let cf_str = counter_file.to_string_lossy().into_owned();

    // Build 1: side effect writes query.json and counter becomes 1.
    let out1 = run_forge(
        &ws,
        &home,
        &store,
        &target,
        &["check", "--llvm", "-p", "app"],
        &[("TEST_SIDE_EFFECT_DIR", &se_str), ("TEST_COUNTER_FILE", &cf_str)],
    );
    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    assert!(out1.status.success(), "check 1 failed: {stderr1}");
    assert_eq!(fs::read_to_string(&counter_file).unwrap().trim(), "1");
    assert_eq!(
        fs::read_to_string(side_effect_dir.join("query.json")).unwrap().trim(),
        "{\"run\":1}"
    );

    // Clean target, Build 2:
    // - `writer_mac` and `unrelated` hit the shared store.
    // - `app` transitively detects `writer_mac` through `wrapper_lib`'s sidecar,
    //   bypasses the shared store, and re-runs the side effect (counter becomes 2)!
    fs::remove_dir_all(&target).unwrap();
    let out2 = run_forge(
        &ws,
        &home,
        &store,
        &target,
        &["check", "--llvm", "-p", "app"],
        &[("TEST_SIDE_EFFECT_DIR", &se_str), ("TEST_COUNTER_FILE", &cf_str)],
    );
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "check 2 failed: {stderr2}");
    assert_eq!(
        fs::read_to_string(&counter_file).unwrap().trim(),
        "2",
        "transitive impure macro did not re-execute on clean rebuild: {stderr2}"
    );
    assert_eq!(
        fs::read_to_string(side_effect_dir.join("query.json")).unwrap().trim(),
        "{\"run\":2}"
    );
    let expected_hits = if proc_macro_links_cached() { 2 } else { 1 };
    assert!(
        parse_store_hits(&stderr2) >= expected_hits,
        "expected >= {expected_hits} store hit(s) for unrelated (+ writer_mac when cached): {stderr2}"
    );
}

#[test]
fn generic_third_party_cargo_subcommand_forwarding_works_with_impure_macros() {
    let tmp = TempDir::new("third-party-subcmd");
    let home = tmp.path().join("home");
    let store = tmp.path().join("store");
    let ws = tmp.path().join("ws");
    let target = ws.join("target");
    let bin_dir = tmp.path().join("mock-bin");
    fs::create_dir_all(&bin_dir).unwrap();

    // Build a cross-platform mock `cargo-customprep` binary on PATH.
    let plugin_src = tmp.path().join("cargo_customprep.rs");
    fs::write(
        &plugin_src,
        r#"use std::env;
use std::fs;
use std::process::{Command, ExitCode};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    assert_eq!(args, vec!["customprep", "--mode", "fresh"], "unexpected plugin args: {args:?}");

    let cargo = env::var("CARGO").expect("CARGO must be set by forge");
    let ver = Command::new(&cargo).arg("--version").output().expect("cargo --version");
    assert!(ver.status.success(), "nested $CARGO --version failed");
    let ver_str = String::from_utf8_lossy(&ver.stdout);
    assert!(
        ver_str.starts_with("cargo "),
        "nested $CARGO --version must pass through to cargo, got: {ver_str}"
    );

    if let Ok(log) = env::var("TEST_PLUGIN_LOG") {
        let _ = fs::write(log, format!("cargo={cargo}\nversion={}", ver_str.trim()));
    }

    let status = Command::new(&cargo)
        .args(["check", "--llvm", "-p", "app"])
        .status()
        .expect("nested $CARGO check");
    ExitCode::from(status.code().unwrap_or(1) as u8)
}
"#,
    )
    .unwrap();

    let plugin_bin = bin_dir.join(format!("cargo-customprep{}", std::env::consts::EXE_SUFFIX));
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let compile = Command::new(rustc)
        .args(["--edition", "2021"])
        .arg(&plugin_src)
        .arg("-o")
        .arg(&plugin_bin)
        .output()
        .unwrap();
    assert!(
        compile.status.success(),
        "failed to compile mock plugin: {}",
        String::from_utf8_lossy(&compile.stderr)
    );

    // Workspace with a stripped manifest-reading file-writing proc-macro + unrelated library + app.
    // Even when symbols are stripped (and on Windows MSVC where `std::fs::write` shares imports with
    // `libstd`), forwarding under `__FORGE_FROM_PLUGIN=1` bypasses the shared store for units loading
    // a manifest-reading proc-macro while unrelated crates continue hitting the store.
    fs::create_dir_all(ws.join("prep_mac/src")).unwrap();
    fs::create_dir_all(ws.join("unrelated/src")).unwrap();
    fs::create_dir_all(ws.join("app/src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"prep_mac\", \"unrelated\", \"app\"]\nresolver = \"2\"\n\n[profile.dev.package.prep_mac]\nstrip = \"symbols\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("prep_mac/Cargo.toml"),
        "[package]\nname = \"prep_mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[lib]\nproc-macro = true\n",
    )
    .unwrap();
    fs::write(
        ws.join("prep_mac/src/lib.rs"),
        r#"extern crate proc_macro;
use proc_macro::TokenStream;
use std::path::PathBuf;

#[proc_macro]
pub fn record_prep(_input: TokenStream) -> TokenStream {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    assert!(!manifest_dir.is_empty());
    let counter_file = PathBuf::from(std::env::var("TEST_PREP_COUNTER").expect("TEST_PREP_COUNTER"));
    let prev: u64 = std::fs::read_to_string(&counter_file)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0);
    std::fs::write(&counter_file, (prev + 1).to_string()).expect("write counter");
    "pub const READY: bool = true;".parse().unwrap()
}
"#,
    )
    .unwrap();
    fs::write(
        ws.join("unrelated/Cargo.toml"),
        "[package]\nname = \"unrelated\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(ws.join("unrelated/src/lib.rs"), "pub fn val() -> u32 { 1 }\n").unwrap();
    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nprep_mac = { path = \"../prep_mac\" }\nunrelated = { path = \"../unrelated\" }\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/src/lib.rs"),
        "prep_mac::record_prep!();\npub fn f() -> u32 { if READY { unrelated::val() } else { 0 } }\n",
    )
    .unwrap();

    let counter_file = tmp.path().join("prep-counter.txt");
    let plugin_log = tmp.path().join("plugin.log");
    let orig_path = std::env::var_os("PATH").unwrap_or_default();
    let mut path_entries = vec![bin_dir.clone()];
    path_entries.extend(std::env::split_paths(&orig_path));
    let merged_path = std::env::join_paths(path_entries).unwrap();
    let merged_path_str = merged_path.to_string_lossy().into_owned();
    let cf_str = counter_file.to_string_lossy().into_owned();
    let log_str = plugin_log.to_string_lossy().into_owned();

    // Run 1 via `forge customprep --mode fresh`.
    let out1 = run_forge(
        &ws,
        &home,
        &store,
        &target,
        &["customprep", "--mode", "fresh"],
        &[
            ("PATH", &merged_path_str),
            ("TEST_PREP_COUNTER", &cf_str),
            ("TEST_PLUGIN_LOG", &log_str),
        ],
    );
    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    assert!(out1.status.success(), "customprep 1 failed: {stderr1}");
    assert_eq!(fs::read_to_string(&counter_file).unwrap().trim(), "1");
    assert!(plugin_log.is_file(), "mock plugin did not write log");

    // Clean target and run 2: unrelated + prep_mac hit the store, app re-runs prep_mac (counter == 2).
    fs::remove_dir_all(&target).unwrap();
    let out2 = run_forge(
        &ws,
        &home,
        &store,
        &target,
        &["customprep", "--mode", "fresh"],
        &[("PATH", &merged_path_str), ("TEST_PREP_COUNTER", &cf_str)],
    );
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "customprep 2 failed: {stderr2}");
    assert_eq!(
        fs::read_to_string(&counter_file).unwrap().trim(),
        "2",
        "impure macro did not execute fresh during second forwarded subcommand: {stderr2}"
    );
    let expected_hits = if proc_macro_links_cached() { 2 } else { 1 };
    assert!(
        parse_store_hits(&stderr2) >= expected_hits,
        "expected >= {expected_hits} Forge wrapper store hit(s) inside forwarded subcommand: {stderr2}"
    );

    // Nonexistent subcommand falls through cleanly to cargo's standard error.
    let missing = run_forge(
        &ws,
        &home,
        &store,
        &target,
        &["definitely-nonexistent-subcmd-xyz"],
        &[("PATH", &merged_path_str)],
    );
    assert!(!missing.status.success());
    let missing_err = String::from_utf8_lossy(&missing.stderr);
    assert!(
        missing_err.contains("no such command"),
        "expected cargo's standard unknown subcommand error, got: {missing_err}"
    );
}

#[test]
fn runtime_side_effect_detection_persists_target_locally_without_global_store_poisoning() {
    let tmp = TempDir::new("runtime-side-effect");
    let home = tmp.path().join("home");
    let store = tmp.path().join("store");
    let ws = tmp.path().join("ws");
    let target = ws.join("target");
    let gen_out = target.join("gen-out");
    let counter_file = tmp.path().join("counter.txt");

    fs::create_dir_all(ws.join("stripped_mac/src")).unwrap();
    fs::create_dir_all(ws.join("unrelated/src")).unwrap();
    fs::create_dir_all(ws.join("app/src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"stripped_mac\", \"unrelated\", \"app\"]\nresolver = \"2\"\n\n[profile.dev.package.stripped_mac]\nstrip = \"symbols\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("stripped_mac/Cargo.toml"),
        "[package]\nname = \"stripped_mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[lib]\nproc-macro = true\n",
    )
    .unwrap();
    // Only calls `std::fs::write` into an already-existing non-Cargo `target/gen-out`
    // directory (no `mkdir`, `rename`, `unlink`, or socket imports) while local symbols
    // are stripped, exercising runtime side-effect detection and target-local persistence.
    fs::write(
        ws.join("stripped_mac/src/lib.rs"),
        r#"extern crate proc_macro;
use proc_macro::TokenStream;
use std::path::PathBuf;

#[proc_macro]
pub fn emit_gen(_input: TokenStream) -> TokenStream {
    let out_dir = PathBuf::from(std::env::var("TEST_GEN_OUT_DIR").expect("TEST_GEN_OUT_DIR"));
    let counter_file = PathBuf::from(std::env::var("TEST_GEN_COUNTER").expect("TEST_GEN_COUNTER"));
    let prev: u64 = std::fs::read_to_string(&counter_file)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0);
    let next = prev + 1;
    std::fs::write(&counter_file, next.to_string()).expect("write counter");
    std::fs::write(out_dir.join("out.txt"), next.to_string()).expect("write gen-out artifact");
    "pub const GENERATED: bool = true;".parse().unwrap()
}
"#,
    )
    .unwrap();
    fs::write(
        ws.join("unrelated/Cargo.toml"),
        "[package]\nname = \"unrelated\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(ws.join("unrelated/src/lib.rs"), "pub fn ok() -> bool { true }\n").unwrap();
    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nstripped_mac = { path = \"../stripped_mac\" }\nunrelated = { path = \"../unrelated\" }\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/src/lib.rs"),
        "stripped_mac::emit_gen!();\npub fn ok() -> bool { GENERATED && unrelated::ok() }\n",
    )
    .unwrap();

    fs::create_dir_all(&gen_out).unwrap();
    let gen_str = gen_out.to_string_lossy().into_owned();
    let cf_str = counter_file.to_string_lossy().into_owned();
    let env = [("TEST_GEN_OUT_DIR", gen_str.as_str()), ("TEST_GEN_COUNTER", cf_str.as_str())];

    // Build 1: runtime snapshot detects the untracked file written in `target/gen-out/`,
    // refuses to store `app`, and records `stripped_mac`'s digest target-locally under
    // `<target>/.forge-ids/impure-macros/` (NEVER globally in `<store>/v2/impure-macros/`).
    let out1 = run_forge(&ws, &home, &store, &target, &["check", "--llvm", "-p", "app"], &env);
    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    assert!(out1.status.success(), "build 1 failed: {stderr1}");
    assert_eq!(fs::read_to_string(&counter_file).unwrap().trim(), "1");
    assert_eq!(fs::read_to_string(gen_out.join("out.txt")).unwrap().trim(), "1");
    assert!(
        target.join(".forge-ids/impure-macros").is_dir(),
        "expected target-local impure macro marker dir: {stderr1}"
    );
    assert!(
        !store.join("v2/impure-macros").exists(),
        "global store must never be poisoned with v2/impure-macros: {stderr1}"
    );

    // Build 2 (in-place clean of `app` only, preserving `<target>/.forge-ids/impure-macros/`):
    // `stripped_mac`'s digest is recognized target-locally and `app` bypasses the store.
    let clean_app = run_forge(&ws, &home, &store, &target, &["clean", "-p", "app"], &[]);
    assert!(
        clean_app.status.success(),
        "clean -p app failed: {}",
        String::from_utf8_lossy(&clean_app.stderr)
    );
    let out2 = run_forge(&ws, &home, &store, &target, &["check", "--llvm", "-p", "app"], &env);
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "build 2 failed: {stderr2}");
    assert_eq!(
        fs::read_to_string(&counter_file).unwrap().trim(),
        "2",
        "target-local impure macro marker did not force fresh run on rebuild: {stderr2}"
    );
    assert!(!store.join("v2/impure-macros").exists());

    // Build 3 (full target clean): `unrelated` (+ `stripped_mac` when cached) hits the store,
    // while `app` was never stored and runs fresh again without global store poisoning.
    fs::remove_dir_all(&target).unwrap();
    fs::create_dir_all(&gen_out).unwrap();
    let out3 = run_forge(&ws, &home, &store, &target, &["check", "--llvm", "-p", "app"], &env);
    let stderr3 = String::from_utf8_lossy(&out3.stderr);
    assert!(out3.status.success(), "build 3 failed: {stderr3}");
    assert_eq!(
        fs::read_to_string(&counter_file).unwrap().trim(),
        "3",
        "stripped runtime-detected impure macro did not re-execute on clean rebuild: {stderr3}"
    );
    let expected_hits = if proc_macro_links_cached() { 2 } else { 1 };
    assert!(
        parse_store_hits(&stderr3) >= expected_hits,
        "expected >= {expected_hits} store hit(s) for unrelated (+ stripped_mac when cached): {stderr3}"
    );
    assert!(target.join(".forge-ids/impure-macros").is_dir());
    assert!(!store.join("v2/impure-macros").exists());
}

#[test]
fn background_writer_in_manifest_dir_does_not_flag_pure_macro_as_impure() {
    let tmp = TempDir::new("bg-wal");
    let home = tmp.path().join("home");
    let store = tmp.path().join("store");
    let ws1 = tmp.path().join("ws1");
    let ws2 = tmp.path().join("ws2");

    for ws in [&ws1, &ws2] {
        fs::create_dir_all(ws.join("pure_mac/src")).unwrap();
        fs::create_dir_all(ws.join("app/src")).unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            "[workspace]\nmembers = [\"pure_mac\", \"app\"]\nresolver = \"2\"\n",
        )
        .unwrap();
        fs::write(
            ws.join("pure_mac/Cargo.toml"),
            "[package]\nname = \"pure_mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[lib]\nproc-macro = true\n",
        )
        .unwrap();
        // Brief sleep guarantees the background thread writes `app/dev.db-wal`
        // while `rustc` is actively expanding `pure_mac`.
        fs::write(
            ws.join("pure_mac/src/lib.rs"),
            r#"extern crate proc_macro;
use proc_macro::TokenStream;

#[proc_macro]
pub fn val(_input: TokenStream) -> TokenStream {
    std::thread::sleep(std::time::Duration::from_millis(80));
    "pub const VAL: u32 = 99;".parse().unwrap()
}
"#,
        )
        .unwrap();
        fs::write(
            ws.join("app/Cargo.toml"),
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\npure_mac = { path = \"../pure_mac\" }\n",
        )
        .unwrap();
        fs::write(
            ws.join("app/src/lib.rs"),
            "pure_mac::val!();\npub fn get() -> u32 { VAL }\n",
        )
        .unwrap();
    }

    let wal_path = ws1.join("app/dev.db-wal");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = stop.clone();
    let wal_bg = wal_path.clone();
    let writer = thread::spawn(move || {
        let mut seq: u64 = 0;
        while !stop_bg.load(Ordering::Relaxed) {
            seq += 1;
            let _ = fs::write(&wal_bg, format!("wal-frame-{seq}\n"));
            thread::sleep(Duration::from_millis(2));
        }
    });

    let target1 = ws1.join("target");
    let out1 = run_forge(&ws1, &home, &store, &target1, &["check", "--llvm", "-p", "app"], &[]);
    stop.store(true, Ordering::Relaxed);
    writer.join().unwrap();

    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    assert!(out1.status.success(), "bg-wal build 1 failed: {stderr1}");
    assert!(wal_path.is_file(), "background writer should have touched app/dev.db-wal");
    assert!(
        !target1.join(".forge-ids/impure-macros").exists(),
        "background writer in CARGO_MANIFEST_DIR must not flag pure_mac as impure: {stderr1}"
    );
    assert!(
        !store.join("v2/impure-macros").exists(),
        "global store must never contain v2/impure-macros: {stderr1}"
    );

    // Clean rebuild in the same checkout AND second checkout must both hit the store!
    let expected_hits = if proc_macro_links_cached() { 2 } else { 1 };
    fs::remove_dir_all(&target1).unwrap();
    let out2 = run_forge(&ws1, &home, &store, &target1, &["check", "--llvm", "-p", "app"], &[]);
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "bg-wal build 2 failed: {stderr2}");
    assert!(
        parse_store_hits(&stderr2) >= expected_hits,
        "expected >= {expected_hits} store hit(s) after clean rebuild: {stderr2}"
    );

    let target2 = ws2.join("target");
    let out3 = run_forge(&ws2, &home, &store, &target2, &["check", "--llvm", "-p", "app"], &[]);
    let stderr3 = String::from_utf8_lossy(&out3.stderr);
    assert!(out3.status.success(), "bg-wal checkout 2 failed: {stderr3}");
    assert!(
        parse_store_hits(&stderr3) >= expected_hits,
        "expected >= {expected_hits} store hit(s) in second checkout: {stderr3}"
    );
}
