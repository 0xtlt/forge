//! End-to-end integration tests for `--allocator=forge` / `FORGE_ALLOCATOR=forge`.
//!
//! Covers:
//! 1. `system -> forge -> system` toggling in the same `target/` with Store v2 +
//!    fast no-op seal + neutral `rlib` key preservation.
//! 2. Refusal of direct and transitive `#[global_allocator]` under `--allocator=forge`.
//! 3. End-to-end runtime coverage (`Vec`, `VecDeque`, `HashMap`, `String`, `Box`,
//!    large alignments, ZSTs, `alloc_zeroed`, `realloc`, multi-threaded
//!    producer-consumer, `panic=unwind` and `panic=abort`).
//! 4. Static size-class lowering (`__forge_v1_alloc_class` / `__forge_v1_free_class`)
//!    and `FORGE_NO_ALLOC_FAST_PATH=1` / `FORGE_NO_ALLOC_REDIRECT=1` kill switches.
//! 5. Standalone `rustc -Zcodegen-backend=...` compilation with `FORGE_ALLOCATOR=forge`.

#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");
static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

fn test_dir(label: &str) -> PathBuf {
    let n = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "forge-alloc-e2e-{label}-{}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn find_plugin() -> PathBuf {
    if let Some(p) = std::env::var_os("FORGE_BACKEND") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return p;
        }
    }
    let plugin_name = if cfg!(target_os = "macos") {
        "librustc_codegen_forge.dylib"
    } else {
        "librustc_codegen_forge.so"
    };
    let exe_dir = Path::new(FORGE).parent().unwrap();
    // In `cargo test`, the test binary lives in `target/<profile>/deps/`,
    // while `FORGE` (`CARGO_BIN_EXE_forge`) lives in `target/<profile>/`.
    for dir in [exe_dir, exe_dir.parent().unwrap_or(exe_dir)] {
        let cand = dir.join(plugin_name);
        if cand.is_file() {
            return cand;
        }
    }
    panic!("cannot find `{plugin_name}` next to {FORGE}");
}

fn toolchain_rustc() -> PathBuf {
    if let Some(rustc) = option_env!("RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    let sibling = Path::new(env!("CARGO")).parent().unwrap().join("rustc");
    if sibling.is_file() {
        sibling
    } else {
        PathBuf::from("rustc")
    }
}

fn rustc_sysroot() -> PathBuf {
    let out = Command::new(toolchain_rustc())
        .args(["--print", "sysroot"])
        .output()
        .unwrap();
    assert!(out.status.success());
    PathBuf::from(String::from_utf8_lossy(&out.stdout).trim())
}

fn host_triple() -> String {
    let out = Command::new(toolchain_rustc()).arg("-vV").output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .find_map(|l| l.strip_prefix("host: "))
        .expect("rustc -vV host")
        .trim()
        .to_owned()
}

fn nm_symbols(binary: &Path) -> String {
    let sysroot = rustc_sysroot();
    let host = host_triple();
    let llvm_nm = sysroot
        .join("lib/rustlib")
        .join(host)
        .join("bin/llvm-nm");
    let tool = if llvm_nm.is_file() {
        llvm_nm
    } else {
        PathBuf::from("nm")
    };
    let out = Command::new(tool).arg(binary).output().unwrap();
    assert!(
        out.status.success(),
        "nm failed on {}: {}",
        binary.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn forge_cmd(
    project: &Path,
    forge_home: &Path,
    store_dir: &Path,
    plugin: &Path,
    args: &[&str],
    extra_env: &[(&str, &str)],
) -> Output {
    let mut cmd = Command::new(FORGE);
    cmd.current_dir(project)
        .args(args)
        .env("FORGE_HOME", forge_home)
        .env("FORGE_STORE", store_dir)
        .env("FORGE_BACKEND", plugin)
        .env("FORGE_ALLOW_UNTRUSTED_BACKEND", "1")
        .env_remove("FORGE_ALLOCATOR")
        .env_remove("FORGE_ALLOC_ARCHIVE")
        .env_remove("FORGE_NO_ALLOC_REDIRECT")
        .env_remove("FORGE_NO_ALLOC_FAST_PATH")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS");
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output().unwrap()
}

fn assert_ok(out: &Output, ctx: &str) {
    assert!(
        out.status.success(),
        "{ctx} failed (status {:?}):\n--- stdout ---\n{}\n--- stderr ---\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn system_forge_system_toggling_preserves_neutral_rlib_and_switches_binary() {
    let dir = test_dir("toggle");
    let forge_home = dir.join("forge_home");
    let store_dir = dir.join("store");
    let trace_sys = dir.join("trace_sys");
    let trace_forge = dir.join("trace_forge");
    fs::create_dir_all(&forge_home).unwrap();
    fs::create_dir_all(&store_dir).unwrap();
    fs::create_dir_all(&trace_sys).unwrap();
    fs::create_dir_all(&trace_forge).unwrap();

    let ws = dir.join("ws");
    fs::create_dir_all(ws.join("neutral_lib/src")).unwrap();
    fs::create_dir_all(ws.join("app/src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"neutral_lib\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("neutral_lib/Cargo.toml"),
        "[package]\nname = \"neutral_lib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("neutral_lib/src/lib.rs"),
        r#"
#[inline(never)]
pub fn make_sum(n: usize) -> usize {
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        v.push(i * 3 + 1);
    }
    v.into_iter().sum()
}
"#,
    )
    .unwrap();

    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nneutral_lib = { path = \"../neutral_lib\" }\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/src/main.rs"),
        r#"
fn main() {
    let b = Box::new([42u64; 4]);
    let s = neutral_lib::make_sum(100);
    println!("sum={} b={}", s, b[0]);
}
"#,
    )
    .unwrap();

    let plugin = find_plugin();
    let bin_path = ws.join("target/release/app");

    // 1. Build with --allocator=system (with FORGE_FAST_NOOP=1 active).
    let out1 = forge_cmd(
        &ws,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=system"],
        &[
            ("FORGE_FAST_NOOP", "1"),
            ("FORGE_KEY_TRACE", trace_sys.to_str().unwrap()),
        ],
    );
    assert_ok(&out1, "build 1 (system)");
    let syms1 = nm_symbols(&bin_path);
    assert!(
        !syms1.contains("__forge_v1_alloc"),
        "system build must not link __forge_v1_alloc"
    );
    let run1 = Command::new(&bin_path).output().unwrap();
    assert_ok(&run1, "run 1 (system)");
    assert_eq!(String::from_utf8_lossy(&run1.stdout).trim(), "sum=14950 b=42");

    let rlib_trace_sys: Vec<String> = fs::read_dir(&trace_sys)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("neutral_lib"))
        .collect();
    assert_eq!(rlib_trace_sys.len(), 1, "expected 1 neutral_lib trace: {rlib_trace_sys:?}");

    // Confirm no-op seal warms on repeated system build.
    let out1b = forge_cmd(
        &ws,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=system"],
        &[("FORGE_FAST_NOOP", "1")],
    );
    assert_ok(&out1b, "build 1b (system repeat)");

    // 2. Toggle to --allocator=forge in the SAME target/.
    let out2 = forge_cmd(
        &ws,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[
            ("FORGE_FAST_NOOP", "1"),
            ("FORGE_KEY_TRACE", trace_forge.to_str().unwrap()),
        ],
    );
    assert_ok(&out2, "build 2 (forge)");
    let syms2 = nm_symbols(&bin_path);
    assert!(
        syms2.contains("__forge_v1_alloc"),
        "forge build must link __forge_v1_alloc"
    );
    assert!(
        syms2.contains("__forge_v1_free_sized"),
        "forge build must link __forge_v1_free_sized"
    );
    let run2 = Command::new(&bin_path).output().unwrap();
    assert_ok(&run2, "run 2 (forge)");
    assert_eq!(String::from_utf8_lossy(&run2.stdout).trim(), "sum=14950 b=42");

    // Neutral rlib must NOT have been recompiled by Cargo when toggling to --allocator=forge!
    let rlib_trace_forge: Vec<String> = fs::read_dir(&trace_forge)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("neutral_lib"))
        .collect();
    assert!(
        rlib_trace_forge.is_empty(),
        "neutral_lib should stay fresh across allocator toggle, got: {rlib_trace_forge:?}"
    );

    // Also verify neutral_lib's K1 key is identical when built cleanly under FORGE_ALLOCATOR=forge.
    let trace_clean_forge = dir.join("trace_clean_forge");
    fs::create_dir_all(&trace_clean_forge).unwrap();
    let alt_target = dir.join("alt_target");
    let out2_clean = forge_cmd(
        &ws,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[
            ("CARGO_TARGET_DIR", alt_target.to_str().unwrap()),
            ("FORGE_KEY_TRACE", trace_clean_forge.to_str().unwrap()),
        ],
    );
    assert_ok(&out2_clean, "build 2 clean (forge)");
    let rlib_trace_clean: Vec<String> = fs::read_dir(&trace_clean_forge)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("neutral_lib"))
        .collect();
    assert_eq!(
        rlib_trace_sys, rlib_trace_clean,
        "neutral_lib K1 key must be 100% identical between system and forge builds"
    );

    // 3. Toggle back to --allocator=system in the SAME target/.
    let out3 = forge_cmd(
        &ws,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=system"],
        &[("FORGE_FAST_NOOP", "1")],
    );
    assert_ok(&out3, "build 3 (system again)");
    let syms3 = nm_symbols(&bin_path);
    assert!(
        !syms3.contains("__forge_v1_alloc"),
        "toggling back to system must remove __forge_v1_alloc from binary"
    );
    let run3 = Command::new(&bin_path).output().unwrap();
    assert_ok(&run3, "run 3 (system again)");
    assert_eq!(String::from_utf8_lossy(&run3.stdout).trim(), "sum=14950 b=42");

    // 4. Toggle via FORGE_ALLOCATOR=forge env var in the SAME target/.
    let out4 = forge_cmd(
        &ws,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release"],
        &[("FORGE_ALLOCATOR", "forge"), ("FORGE_FAST_NOOP", "1")],
    );
    assert_ok(&out4, "build 4 (FORGE_ALLOCATOR=forge)");
    let syms4 = nm_symbols(&bin_path);
    assert!(
        syms4.contains("__forge_v1_alloc"),
        "FORGE_ALLOCATOR=forge must link __forge_v1_alloc"
    );

    // 5. Invalid, contradictory, and --llvm combinations must fail cleanly.
    let bad_val = forge_cmd(
        &ws,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--allocator=bogus"],
        &[],
    );
    assert!(!bad_val.status.success());
    let contra = forge_cmd(
        &ws,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--allocator=forge", "--allocator", "system"],
        &[],
    );
    assert!(!contra.status.success());
    let with_llvm = forge_cmd(
        &ws,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--llvm", "--allocator=forge"],
        &[],
    );
    assert!(!with_llvm.status.success());

    let _ = fs::remove_dir_all(&dir);
}

// Build the allocator crates themselves with Forge. The prebuilt archive used
// by --allocator=forge would bypass ELF emission for the .tbss.forge slot.
#[cfg(target_os = "linux")]
#[test]
fn forge_global_allocator_links_and_runs_with_initial_exec_tls() {
    let dir = test_dir("global-tls");
    let abi = Path::new(env!("CARGO_MANIFEST_DIR")).join("../forge-allocator-abi");
    fs::create_dir(dir.join("src")).unwrap();
    fs::write(
        dir.join("Cargo.toml"),
        format!(
            r#"[workspace]

[package]
name = "global_tls"
version = "0.1.0"
edition = "2024"

[dependencies]
forge-allocator-abi = {{ path = {abi:?} }}
"#
        ),
    )
    .unwrap();
    fs::write(
        dir.join("src/main.rs"),
        r#"
use forge_allocator_abi::ForgeAlloc;

#[global_allocator]
static GLOBAL: ForgeAlloc = ForgeAlloc::new();

fn main() {
    let data: Vec<u64> = (0..1000).collect();
    let sum = std::thread::spawn(move || data.iter().sum::<u64>()).join().unwrap();
    assert_eq!(sum, 499500);
}
"#,
    )
    .unwrap();
    let out = Command::new(env!("CARGO"))
        .current_dir(&dir)
        .args(["run", "--release", "--offline"])
        .env("CARGO_TARGET_DIR", dir.join("target"))
        .env("CARGO_ENCODED_RUSTFLAGS", format!("-Zcodegen-backend={}", find_plugin().display()))
        .env_remove("FORGE_ALLOCATOR")
        .output()
        .unwrap();
    fs::remove_dir_all(dir).unwrap();
    assert_ok(&out, "ForgeAlloc TLS link and run");
}

#[test]
fn custom_global_allocator_direct_and_transitive_are_refused() {
    let dir = test_dir("custom-global-alloc");
    let forge_home = dir.join("forge_home");
    let store_dir = dir.join("store");
    fs::create_dir_all(&forge_home).unwrap();
    fs::create_dir_all(&store_dir).unwrap();
    let plugin = find_plugin();

    // Case A: Direct #[global_allocator].
    let direct = dir.join("direct");
    fs::create_dir_all(direct.join("src")).unwrap();
    fs::write(
        direct.join("Cargo.toml"),
        "[package]\nname = \"direct_alloc\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        direct.join("src/main.rs"),
        r#"
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counting;
static CALLS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: Counting = Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn main() {
    let v: Vec<u64> = (0..32).collect();
    assert_eq!(v.len(), 32);
    assert!(CALLS.load(Relaxed) > 0);
}
"#,
    )
    .unwrap();

    let out_direct_forge = forge_cmd(
        &direct,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[],
    );
    assert!(
        !out_direct_forge.status.success(),
        "direct #[global_allocator] must be refused under --allocator=forge"
    );
    let stderr_direct = String::from_utf8_lossy(&out_direct_forge.stderr);
    assert!(
        stderr_direct.contains("global_allocator"),
        "expected diagnostic mentioning global_allocator, got:\n{stderr_direct}"
    );

    let out_direct_sys = forge_cmd(
        &direct,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=system"],
        &[],
    );
    assert_ok(&out_direct_sys, "direct custom global_allocator under system");
    let direct_bin = direct.join("target/release/direct_alloc");
    assert!(!nm_symbols(&direct_bin).contains("__forge_v1_"));
    assert_ok(&Command::new(&direct_bin).output().unwrap(), "run direct");

    // Case B: Transitive #[global_allocator] via cfg_attr in a dependency crate.
    let trans = dir.join("transitive");
    fs::create_dir_all(trans.join("dep_alloc/src")).unwrap();
    fs::create_dir_all(trans.join("consumer/src")).unwrap();
    fs::write(
        trans.join("Cargo.toml"),
        "[workspace]\nmembers = [\"dep_alloc\", \"consumer\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        trans.join("dep_alloc/Cargo.toml"),
        "[package]\nname = \"dep_alloc\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[features]\ncustom = []\n",
    )
    .unwrap();
    fs::write(
        trans.join("dep_alloc/src/lib.rs"),
        r#"
use std::alloc::{GlobalAlloc, Layout, System};
pub struct DepAlloc;
#[cfg_attr(feature = "custom", global_allocator)]
pub static DEP_ALLOC: DepAlloc = DepAlloc;
unsafe impl GlobalAlloc for DepAlloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 { unsafe { System.alloc(l) } }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) { unsafe { System.dealloc(p, l) } }
}
pub fn touch() -> usize {
    let v = vec![1usize, 2, 3, 4];
    v.into_iter().sum()
}
"#,
    )
    .unwrap();
    fs::write(
        trans.join("consumer/Cargo.toml"),
        "[package]\nname = \"consumer\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[features]\ncustom = [\"dep_alloc/custom\"]\n\n[dependencies]\ndep_alloc = { path = \"../dep_alloc\" }\n",
    )
    .unwrap();
    fs::write(
        trans.join("consumer/src/main.rs"),
        "fn main() { assert_eq!(dep_alloc::touch(), 10); }\n",
    )
    .unwrap();

    let out_trans_refused = forge_cmd(
        &trans,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "-p", "consumer", "--features", "custom", "--allocator=forge"],
        &[],
    );
    assert!(
        !out_trans_refused.status.success(),
        "transitive #[global_allocator] must be refused under --allocator=forge"
    );
    let stderr_trans = String::from_utf8_lossy(&out_trans_refused.stderr);
    assert!(
        stderr_trans.contains("global_allocator"),
        "expected diagnostic mentioning global_allocator, got:\n{stderr_trans}"
    );

    // Without the `custom` feature, consumer has default allocator and succeeds with --allocator=forge.
    let out_trans_ok = forge_cmd(
        &trans,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "-p", "consumer", "--allocator=forge"],
        &[],
    );
    assert_ok(&out_trans_ok, "transitive without custom feature");
    let consumer_bin = trans.join("target/release/consumer");
    assert!(nm_symbols(&consumer_bin).contains("__forge_v1_alloc"));
    assert_ok(&Command::new(&consumer_bin).output().unwrap(), "run consumer");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn end_to_end_runtime_stress_unwind_and_abort() {
    let dir = test_dir("runtime-stress");
    let forge_home = dir.join("forge_home");
    let store_dir = dir.join("store");
    fs::create_dir_all(&forge_home).unwrap();
    fs::create_dir_all(&store_dir).unwrap();
    let plugin = find_plugin();

    let proj = dir.join("stress_app");
    fs::create_dir_all(proj.join("src")).unwrap();
    fs::write(
        proj.join("Cargo.toml"),
        "[package]\nname = \"stress_app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        proj.join("src/main.rs"),
        r#"
use std::alloc::{alloc, alloc_zeroed, dealloc, realloc, Layout};
use std::collections::{HashMap, VecDeque};
use std::hint::black_box;
use std::sync::mpsc;
use std::thread;

#[repr(align(64))]
struct AlignedZst;

fn main() {
    // 1. Standard collections: Vec, VecDeque, HashMap, String, Box.
    let mut vec = Vec::new();
    let mut deque = VecDeque::new();
    let mut map = HashMap::new();
    let mut text = String::new();
    for i in 0..2000usize {
        vec.push(Box::new(i * 7));
        deque.push_back(i);
        if i % 3 == 0 {
            deque.pop_front();
        }
        map.insert(format!("key-{i}"), vec![i as u8; (i % 97) + 1]);
        text.push_str("ab");
    }
    assert_eq!(*vec[1999], 1999 * 7);
    assert_eq!(map["key-1234"].len(), (1234 % 97) + 1);
    assert_eq!(text.len(), 4000);
    assert!(!deque.is_empty());

    // 2. ZSTs including over-aligned ZSTs.
    let mut zsts: Vec<()> = Vec::with_capacity(128);
    zsts.push(());
    let b_zst = Box::new(AlignedZst);
    assert_eq!((&*b_zst as *const AlignedZst as usize) % 64, 0);
    drop(b_zst);
    drop(zsts);

    // 3. Large alignments, alloc_zeroed, and realloc across class/large boundaries.
    unsafe {
        for &(size, align) in &[(64, 4096), (128, 8192), (65536, 4096), (792, 8), (32, 8)] {
            let layout = Layout::from_size_align(black_box(size), black_box(align)).unwrap();
            let p = alloc(layout);
            assert!(!p.is_null());
            assert_eq!((p as usize) % align, 0);
            std::ptr::write_bytes(p, 0xA5, size);
            dealloc(p, layout);

            let zp = alloc_zeroed(layout);
            assert!(!zp.is_null());
            assert_eq!((zp as usize) % align, 0);
            let slice = std::slice::from_raw_parts(zp, size);
            assert!(slice.iter().all(|&b| b == 0), "alloc_zeroed returned non-zero byte");
            dealloc(zp, layout);
        }

        // Realloc grow small -> medium -> large -> shrink small, preserving prefix.
        let mut cur = Layout::from_size_align(24, 8).unwrap();
        let mut p = alloc(cur);
        assert!(!p.is_null());
        for i in 0..24 {
            *p.add(i) = (i as u8).wrapping_mul(3).wrapping_add(1);
        }
        for &next_size in &[64usize, 792, 4096, 65536, 128, 24] {
            let np = realloc(p, cur, black_box(next_size));
            assert!(!np.is_null());
            let check = cur.size().min(next_size).min(24);
            for i in 0..check {
                assert_eq!(*np.add(i), (i as u8).wrapping_mul(3).wrapping_add(1));
            }
            p = np;
            cur = Layout::from_size_align(next_size, 8).unwrap();
        }
        dealloc(p, cur);
    }

    // 4. Multi-threaded producer-consumer (remote frees across threads).
    let (tx, rx) = mpsc::channel::<Vec<u64>>();
    let producers: Vec<_> = (0..4)
        .map(|tid| {
            let tx = tx.clone();
            thread::spawn(move || {
                for i in 0..500u64 {
                    let len = ((i as usize * 13 + tid) % 256) + 1;
                    tx.send(vec![i ^ (tid as u64); len]).unwrap();
                }
            })
        })
        .collect();
    drop(tx);
    let mut total = 0u64;
    for batch in rx {
        total = total.wrapping_add(batch[0]).wrapping_add(batch.len() as u64);
        drop(batch);
    }
    for h in producers {
        h.join().unwrap();
    }
    assert!(total > 0);

    // 5. Panic unwinding check when built with panic=unwind.
    #[cfg(panic = "unwind")]
    {
        let res = std::panic::catch_unwind(|| {
            let mut v = Vec::with_capacity(64);
            for i in 0..64 {
                v.push(Box::new(i));
            }
            if black_box(true) {
                panic!("expected unwind");
            }
            v.len()
        });
        assert!(res.is_err());
    }

    println!("stress-ok");
}
"#,
    )
    .unwrap();

    // Test 1: panic=unwind (default release).
    let out_unwind = forge_cmd(
        &proj,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[],
    );
    assert_ok(&out_unwind, "stress_app panic=unwind build");
    let bin = proj.join("target/release/stress_app");
    assert!(nm_symbols(&bin).contains("__forge_v1_alloc"));
    let run_unwind = Command::new(&bin).output().unwrap();
    assert_ok(&run_unwind, "stress_app panic=unwind run");
    assert_eq!(String::from_utf8_lossy(&run_unwind.stdout).trim(), "stress-ok");

    // Test 2: panic=abort.
    let abort_target = dir.join("target_abort");
    let out_abort = forge_cmd(
        &proj,
        &forge_home,
        &store_dir,
        &plugin,
        &[
            "build",
            "--release",
            "--allocator=forge",
            "--config",
            "profile.release.panic='abort'",
        ],
        &[("CARGO_TARGET_DIR", abort_target.to_str().unwrap())],
    );
    assert_ok(&out_abort, "stress_app panic=abort build");
    let bin_abort = abort_target.join("release/stress_app");
    assert!(nm_symbols(&bin_abort).contains("__forge_v1_alloc"));
    let run_abort = Command::new(&bin_abort).output().unwrap();
    assert_ok(&run_abort, "stress_app panic=abort run");
    assert_eq!(String::from_utf8_lossy(&run_abort.stdout).trim(), "stress-ok");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn static_size_class_lowering_and_kill_switches_e2e() {
    let dir = test_dir("static-class");
    let forge_home = dir.join("forge_home");
    let store_dir = dir.join("store");
    fs::create_dir_all(&forge_home).unwrap();
    fs::create_dir_all(&store_dir).unwrap();
    let plugin = find_plugin();

    let proj = dir.join("class_app");
    fs::create_dir_all(proj.join("src")).unwrap();
    fs::write(
        proj.join("Cargo.toml"),
        "[package]\nname = \"class_app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        proj.join("src/main.rs"),
        r#"
use std::alloc::{alloc, alloc_zeroed, dealloc, realloc, Layout};
use std::hint::black_box;

#[inline(never)]
fn const_small() -> *mut u8 {
    unsafe { alloc(Layout::from_size_align_unchecked(32, 8)) }
}

#[inline(never)]
fn const_small_zeroed() -> *mut u8 {
    unsafe { alloc_zeroed(Layout::from_size_align_unchecked(64, 8)) }
}

#[inline(never)]
fn const_same_class_realloc(p: *mut u8) -> *mut u8 {
    unsafe { realloc(p, Layout::from_size_align_unchecked(32, 8), 28) }
}

#[inline(never)]
fn const_grow_realloc(p: *mut u8) -> *mut u8 {
    unsafe { realloc(p, Layout::from_size_align_unchecked(28, 8), 96) }
}

#[inline(never)]
fn free_const_small(p: *mut u8) {
    unsafe { dealloc(p, Layout::from_size_align_unchecked(96, 8)) }
}

#[inline(never)]
fn free_const_zeroed(p: *mut u8) {
    unsafe { dealloc(p, Layout::from_size_align_unchecked(64, 8)) }
}

#[inline(never)]
fn dyn_or_large(n: usize) -> *mut u8 {
    unsafe { alloc(Layout::from_size_align_unchecked(n, 8)) }
}

#[inline(never)]
fn free_dyn_or_large(p: *mut u8, n: usize) {
    unsafe { dealloc(p, Layout::from_size_align_unchecked(n, 8)) }
}

fn main() {
    let p = black_box(const_small());
    unsafe {
        for i in 0..28u8 {
            p.add(i as usize).write_volatile(i.wrapping_add(1));
        }
    }
    let p_same = black_box(const_same_class_realloc(p));
    assert_eq!(p_same, p);
    let p_grown = black_box(const_grow_realloc(p_same));
    unsafe {
        for i in 0..28u8 {
            assert_eq!(p_grown.add(i as usize).read_volatile(), i.wrapping_add(1));
        }
    }
    free_const_small(black_box(p_grown));

    let z = black_box(const_small_zeroed());
    unsafe {
        for i in 0..64usize {
            assert_eq!(z.add(i).read_volatile(), 0);
        }
        z.write_bytes(0xAB, 64);
    }
    free_const_zeroed(black_box(z));
    let z2 = black_box(const_small_zeroed());
    unsafe {
        for i in 0..64usize {
            assert_eq!(z2.add(i).read_volatile(), 0);
        }
    }
    free_const_zeroed(black_box(z2));

    // Constant shrink (128 -> 96) stays on generic __forge_v1_realloc (in-place, zero copy),
    // then growth (96 -> 112) uses specialized __forge_v1_realloc_class.
    let s = black_box(unsafe { alloc(Layout::from_size_align_unchecked(128, 8)) });
    unsafe {
        for i in 0..96u8 {
            s.add(i as usize).write_volatile(i ^ 0x5A);
        }
    }
    let s_shrunk = black_box(unsafe { realloc(s, Layout::from_size_align_unchecked(128, 8), 96) });
    assert_eq!(s_shrunk, s, "128 -> 96 constant shrink must stay in place");
    let s_grown = black_box(unsafe { realloc(s_shrunk, Layout::from_size_align_unchecked(96, 8), 112) });
    unsafe {
        for i in 0..96u8 {
            assert_eq!(s_grown.add(i as usize).read_volatile(), i ^ 0x5A);
        }
        dealloc(s_grown, Layout::from_size_align_unchecked(112, 8));
    }

    // vec![0u8; 64] exercises alloc_zeroed in real std code.
    let v = black_box(vec![0u8; 64]);
    assert!(v.iter().all(|&b| b == 0));

    let n = black_box(65536usize);
    let q = black_box(dyn_or_large(n));
    unsafe { q.write_volatile(9); }
    free_dyn_or_large(black_box(q), n);
    println!("class-ok");
}
"#,
    )
    .unwrap();

    let bin = proj.join("target/release/class_app");

    // 1. Default --release --allocator=forge: static size-class lowering active (with IR verification).
    let out_full = forge_cmd(
        &proj,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[("FORGE_VERIFY_EACH_PASS", "1")],
    );
    assert_ok(&out_full, "class_app full");
    let syms_full = nm_symbols(&bin);
    assert!(
        syms_full.contains("__forge_v1_alloc_class"),
        "expected __forge_v1_alloc_class for constant small alloc"
    );
    assert!(
        syms_full.contains("__forge_v1_alloc_zeroed_class"),
        "expected __forge_v1_alloc_zeroed_class for constant small alloc_zeroed"
    );
    assert!(
        syms_full.contains("__forge_v1_free_class"),
        "expected __forge_v1_free_class for constant small dealloc"
    );
    assert!(
        syms_full.contains("__forge_v1_realloc_class"),
        "expected __forge_v1_realloc_class for constant small cross-class growth"
    );
    assert!(
        syms_full.contains("__forge_v1_realloc\n")
            || syms_full.contains("___forge_v1_realloc\n")
            || syms_full.contains("__forge_v1_realloc "),
        "expected generic __forge_v1_realloc for constant shrink (128 -> 96)"
    );
    assert!(
        syms_full.contains("__forge_v1_alloc\n") || syms_full.contains("___forge_v1_alloc\n") || syms_full.contains("__forge_v1_alloc"),
        "expected generic __forge_v1_alloc for dynamic/large alloc"
    );
    let run_full = Command::new(&bin).output().unwrap();
    assert_ok(&run_full, "run class_app full");
    assert_eq!(String::from_utf8_lossy(&run_full.stdout).trim(), "class-ok");

    // 2. FORGE_NO_ALLOC_FAST_PATH=1 disables *_class lowering and same-class realloc elision.
    let out_no_fast = forge_cmd(
        &proj,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[("FORGE_NO_ALLOC_FAST_PATH", "1")],
    );
    assert_ok(&out_no_fast, "class_app FORGE_NO_ALLOC_FAST_PATH=1");
    let syms_no_fast = nm_symbols(&bin);
    assert!(
        !syms_no_fast.contains("__forge_v1_alloc_class"),
        "FORGE_NO_ALLOC_FAST_PATH=1 must disable __forge_v1_alloc_class"
    );
    assert!(
        !syms_no_fast.contains("__forge_v1_alloc_zeroed_class"),
        "FORGE_NO_ALLOC_FAST_PATH=1 must disable __forge_v1_alloc_zeroed_class"
    );
    assert!(
        !syms_no_fast.contains("__forge_v1_free_class"),
        "FORGE_NO_ALLOC_FAST_PATH=1 must disable __forge_v1_free_class"
    );
    assert!(
        !syms_no_fast.contains("__forge_v1_realloc_class"),
        "FORGE_NO_ALLOC_FAST_PATH=1 must disable __forge_v1_realloc_class"
    );
    assert!(syms_no_fast.contains("__forge_v1_alloc"));
    assert!(syms_no_fast.contains("__forge_v1_realloc"));
    assert_ok(&Command::new(&bin).output().unwrap(), "run class_app no_fast");

    // 3. FORGE_NO_ALLOC_REDIRECT=1 keeps calls routed through __rust_alloc shim.
    let out_no_redir = forge_cmd(
        &proj,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[("FORGE_NO_ALLOC_REDIRECT", "1")],
    );
    assert_ok(&out_no_redir, "class_app FORGE_NO_ALLOC_REDIRECT=1");
    let syms_no_redir = nm_symbols(&bin);
    assert!(!syms_no_redir.contains("__forge_v1_alloc_class"));
    assert!(!syms_no_redir.contains("__forge_v1_alloc_zeroed_class"));
    assert!(!syms_no_redir.contains("__forge_v1_free_class"));
    assert!(!syms_no_redir.contains("__forge_v1_realloc_class"));
    assert!(syms_no_redir.contains("__forge_v1_alloc"));
    assert_ok(&Command::new(&bin).output().unwrap(), "run class_app no_redir");

    // 4. Standalone `rustc -Zcodegen-backend=...` using the prepared archive in FORGE_HOME.
    let (archive_dir, lib_name, _) = find_cached_allocator_archive(&forge_home, "fast");
    let standalone_rs = dir.join("standalone.rs");
    let standalone_bin = dir.join("standalone_bin");
    fs::write(
        &standalone_rs,
        "fn main() { let v: Vec<u64> = (1..=100).collect(); println!(\"{}\", v.iter().sum::<u64>()); }\n",
    )
    .unwrap();
    let out_rustc = Command::new(toolchain_rustc())
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .arg("-O")
        .arg(format!("-Lnative={}", archive_dir.display()))
        .arg(format!("-lstatic={lib_name}"))
        .arg(&standalone_rs)
        .arg("-o")
        .arg(&standalone_bin)
        .env("FORGE_ALLOCATOR", "forge")
        .env_remove("__FORGE_ALLOC_MODE")
        .output()
        .unwrap();
    assert_ok(&out_rustc, "standalone rustc -Zcodegen-backend with FORGE_ALLOCATOR=forge");
    let syms_standalone = nm_symbols(&standalone_bin);
    assert!(syms_standalone.contains("__forge_v1_alloc"));
    let run_standalone = Command::new(&standalone_bin).output().unwrap();
    assert_ok(&run_standalone, "run standalone binary");
    assert_eq!(String::from_utf8_lossy(&run_standalone.stdout).trim(), "5050");

    let _ = fs::remove_dir_all(&dir);
}

fn find_cached_allocator_archive(forge_home: &Path, profile: &str) -> (PathBuf, String, PathBuf) {
    let alloc_cache_root = forge_home
        .join("cache/allocator/v1")
        .join(profile)
        .join(host_triple());
    for entry in fs::read_dir(&alloc_cache_root).unwrap().flatten() {
        if entry.path().is_dir() {
            for f in fs::read_dir(entry.path()).unwrap().flatten() {
                let name = f.file_name().to_string_lossy().into_owned();
                if let Some(lib) = name.strip_prefix("lib").and_then(|s| s.strip_suffix(".a")) {
                    return (entry.path(), lib.to_owned(), f.path());
                }
            }
        }
    }
    panic!("prepared allocator archive not found under {}", alloc_cache_root.display());
}

fn build_mismatched_stub_archive(dir: &Path, lib_name: &str) -> PathBuf {
    let stub_rs = dir.join(format!("{lib_name}.rs"));
    let out_a = dir.join(format!("lib{lib_name}.a"));
    fs::write(
        &stub_rs,
        r#"
#![no_std]
#![allow(unused)]

#[unsafe(no_mangle)]
pub unsafe extern "C" fn __forge_v1_alloc(_n: usize, _a: usize) -> *mut u8 { core::ptr::null_mut() }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __forge_v1_zalloc(_n: usize, _a: usize) -> *mut u8 { core::ptr::null_mut() }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __forge_v1_free_sized(_p: *mut u8, _n: usize, _a: usize) {}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __forge_v1_realloc(_p: *mut u8, _old: usize, _a: usize, _new: usize) -> *mut u8 { core::ptr::null_mut() }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __forge_v1_alloc_class(_k: usize) -> *mut u8 { core::ptr::null_mut() }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __forge_v1_alloc_zeroed_class(_k: usize, _bytes: usize) -> *mut u8 { core::ptr::null_mut() }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __forge_v1_free_class(_p: *mut u8, _k: usize) {}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __forge_v1_realloc_class(_p: *mut u8, _old_k: usize, _new_k: usize, _copy_bytes: usize) -> *mut u8 { core::ptr::null_mut() }
#[unsafe(no_mangle)]
pub extern "C" fn fa_v1_layout_id() -> u64 { 0x1111_1111_1111_1111 }
#[unsafe(export_name = "__forge_v1_layout_1111111111111111")]
pub static WRONG_LAYOUT_SENTINEL: u8 = 0;
"#,
    )
    .unwrap();
    // (An rlib is an archive as well, and has no panic handler, of which a
    // linker would find a second one before it misses the sentinel.)
    let out = Command::new(toolchain_rustc())
        .arg("--crate-type=rlib")
        .arg("--edition=2024")
        .arg("-O")
        .arg(&stub_rs)
        .arg("-o")
        .arg(&out_a)
        .output()
        .unwrap();
    assert_ok(&out, "compile mismatched stub archive");
    out_a
}

#[test]
fn mismatched_layout_archive_is_rejected_at_verification_and_link_time() {
    let dir = test_dir("b1-layout-sentinel");
    let forge_home = dir.join("forge_home");
    let store_dir = dir.join("store");
    fs::create_dir_all(&forge_home).unwrap();
    fs::create_dir_all(&store_dir).unwrap();
    let plugin = find_plugin();

    let bad_dir = dir.join("bad_archive");
    fs::create_dir_all(&bad_dir).unwrap();
    let bad_archive = build_mismatched_stub_archive(&bad_dir, "bad_forge_alloc");

    // 1. Verification rejection via FORGE_ALLOC_ARCHIVE in forge-tool.
    let proj = dir.join("app");
    fs::create_dir_all(proj.join("src")).unwrap();
    fs::write(
        proj.join("Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        proj.join("src/main.rs"),
        "fn main() { let v = vec![1u64, 2, 3]; println!(\"{}\", v.len()); }\n",
    )
    .unwrap();

    let out_verify = forge_cmd(
        &proj,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[("FORGE_ALLOC_ARCHIVE", bad_archive.to_str().unwrap())],
    );
    assert!(
        !out_verify.status.success(),
        "forge-tool must reject mismatched FORGE_ALLOC_ARCHIVE"
    );
    let stderr_verify = String::from_utf8_lossy(&out_verify.stderr);
    assert!(
        stderr_verify.contains("layout_id mismatch"),
        "expected layout_id mismatch diagnostic, got:\n{stderr_verify}"
    );

    // 2. Link-time rejection in standalone rustc -Zcodegen-backend mode.
    let standalone_rs = dir.join("standalone_bad.rs");
    let standalone_bin = dir.join("standalone_bad_bin");
    fs::write(
        &standalone_rs,
        "fn main() { let v: Vec<u64> = (0..16).collect(); println!(\"{}\", v.len()); }\n",
    )
    .unwrap();
    let out_link = Command::new(toolchain_rustc())
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .arg("-O")
        .arg(format!("-Lnative={}", bad_dir.display()))
        .arg("-lstatic=bad_forge_alloc")
        .arg(&standalone_rs)
        .arg("-o")
        .arg(&standalone_bin)
        .env("FORGE_ALLOCATOR", "forge")
        .env_remove("__FORGE_ALLOC_MODE")
        .output()
        .unwrap();
    assert!(
        !out_link.status.success(),
        "linker must reject archive missing exact __forge_v1_layout_<hex> sentinel"
    );
    let stderr_link = String::from_utf8_lossy(&out_link.stderr);
    assert!(
        stderr_link.contains("__forge_v1_layout_668f1178dd671b4e"),
        "expected undefined __forge_v1_layout_668f1178dd671b4e linker error, got:\n{stderr_link}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn standalone_incremental_refuses_forge_and_auto_resolves_to_system() {
    let dir = test_dir("b2-standalone-incr-auto");
    let forge_home = dir.join("forge_home");
    let store_dir = dir.join("store");
    let incr_dir = dir.join("incr");
    fs::create_dir_all(&forge_home).unwrap();
    fs::create_dir_all(&store_dir).unwrap();
    fs::create_dir_all(&incr_dir).unwrap();
    let plugin = find_plugin();

    let src = dir.join("prog.rs");
    fs::write(
        &src,
        "fn main() { let v: Vec<u64> = (1..=10).collect(); println!(\"{}\", v.iter().sum::<u64>()); }\n",
    )
    .unwrap();

    // 1. Standalone FORGE_ALLOCATOR=forge with -Cincremental must be refused cleanly.
    let bin_refused = dir.join("prog_refused");
    let out_refused = Command::new(toolchain_rustc())
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .arg(format!("-Cincremental={}", incr_dir.display()))
        .arg(&src)
        .arg("-o")
        .arg(&bin_refused)
        .env("FORGE_ALLOCATOR", "forge")
        .env_remove("__FORGE_ALLOC_MODE")
        .output()
        .unwrap();
    assert!(
        !out_refused.status.success(),
        "standalone FORGE_ALLOCATOR=forge with -Cincremental must fail cleanly"
    );
    let stderr_refused = String::from_utf8_lossy(&out_refused.stderr);
    assert!(
        stderr_refused.contains("incremental"),
        "expected incremental diagnostic, got:\n{stderr_refused}"
    );

    // 2. Standalone FORGE_ALLOCATOR=auto (with and without -Cincremental) resolves to system.
    for (label, use_incr) in [("auto_incr", true), ("auto_non_incr", false)] {
        let bin = dir.join(label);
        let mut cmd = Command::new(toolchain_rustc());
        cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
        if use_incr {
            cmd.arg(format!("-Cincremental={}", incr_dir.display()));
        } else {
            cmd.arg("-O");
        }
        let out = cmd
            .arg(&src)
            .arg("-o")
            .arg(&bin)
            .env("FORGE_ALLOCATOR", "auto")
            .env_remove("__FORGE_ALLOC_MODE")
            .output()
            .unwrap();
        assert_ok(&out, label);
        assert!(
            !nm_symbols(&bin).contains("__forge_v1_alloc"),
            "{label} must resolve auto to system"
        );
        let run = Command::new(&bin).output().unwrap();
        assert_ok(&run, label);
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "55");
    }

    // 3. forge-tool --allocator=auto also resolves to system consistently.
    let proj = dir.join("auto_proj");
    fs::create_dir_all(proj.join("src")).unwrap();
    fs::write(
        proj.join("Cargo.toml"),
        "[package]\nname = \"auto_proj\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        proj.join("src/main.rs"),
        "fn main() { let v = vec![1u64, 2, 3]; println!(\"{}\", v.len()); }\n",
    )
    .unwrap();
    let out_tool_auto = forge_cmd(
        &proj,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=auto"],
        &[],
    );
    assert_ok(&out_tool_auto, "forge build --allocator=auto");
    let tool_bin = proj.join("target/release/auto_proj");
    assert!(!nm_symbols(&tool_bin).contains("__forge_v1_alloc"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn user_cargo_config_and_rustflags_do_not_poison_cached_archive() {
    let dir = test_dir("b3-cache-isolation");
    let forge_home_clean = dir.join("forge_home_clean");
    let forge_home_poison = dir.join("forge_home_poison");
    let store_clean = dir.join("store_clean");
    let store_poison = dir.join("store_poison");
    for d in [&forge_home_clean, &forge_home_poison, &store_clean, &store_poison] {
        fs::create_dir_all(d).unwrap();
    }
    let plugin = find_plugin();

    let make_proj = |name: &str| {
        let proj = dir.join(name);
        fs::create_dir_all(proj.join("src")).unwrap();
        fs::write(
            proj.join("Cargo.toml"),
            "[package]\nname = \"iso_app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(
            proj.join("src/main.rs"),
            "fn main() { let v = vec![10u64, 20, 30]; println!(\"{}\", v.iter().sum::<u64>()); }\n",
        )
        .unwrap();
        proj
    };

    let proj_clean = make_proj("proj_clean");
    let proj_poison = make_proj("proj_poison");
    fs::create_dir_all(proj_poison.join(".cargo")).unwrap();
    fs::write(
        proj_poison.join(".cargo/config.toml"),
        "[build]\nrustflags = [\"-C\", \"debuginfo=2\", \"-C\", \"opt-level=1\"]\n",
    )
    .unwrap();

    let out_clean = forge_cmd(
        &proj_clean,
        &forge_home_clean,
        &store_clean,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[],
    );
    assert_ok(&out_clean, "clean project build");

    let out_poison = forge_cmd(
        &proj_poison,
        &forge_home_poison,
        &store_poison,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[
            ("RUSTFLAGS", "-C debuginfo=2"),
            ("CARGO_BUILD_RUSTFLAGS", "-C opt-level=0"),
        ],
    );
    assert_ok(&out_poison, "poisoned config/env project build");

    let (_, lib_clean, path_clean) = find_cached_allocator_archive(&forge_home_clean, "fast");
    let (_, lib_poison, path_poison) = find_cached_allocator_archive(&forge_home_poison, "fast");
    assert_eq!(
        lib_clean, lib_poison,
        "user .cargo/config.toml and RUSTFLAGS must not alter cached allocator archive hash"
    );
    assert_eq!(
        fs::read(&path_clean).unwrap(),
        fs::read(&path_poison).unwrap(),
        "cached allocator archives must be byte-for-byte identical"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dev_dylib_with_allocator_forge_skips_dylib_and_uses_static_std() {
    let dir = test_dir("b4-dev-dylib-alloc");
    let forge_home = dir.join("forge_home");
    let store_dir = dir.join("store");
    let cargo_home = dir.join("cargo_home");
    let third_dep = cargo_home.join("registry/src/test-reg/third_dep-0.1.0");
    let ws = dir.join("ws");
    fs::create_dir_all(&forge_home).unwrap();
    fs::create_dir_all(&store_dir).unwrap();
    fs::create_dir_all(third_dep.join("src")).unwrap();
    fs::create_dir_all(ws.join("src")).unwrap();

    fs::write(
        third_dep.join("Cargo.toml"),
        "[package]\nname = \"third_dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        third_dep.join("src/lib.rs"),
        "pub fn compute(n: usize) -> usize { let v: Vec<usize> = (1..=n).collect(); v.into_iter().sum() }\n",
    )
    .unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        format!(
            "[package]\nname = \"dev_app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nthird_dep = {{ path = {:?} }}\n",
            third_dep
        ),
    )
    .unwrap();
    fs::write(
        ws.join("src/main.rs"),
        "fn main() { println!(\"res={}\", third_dep::compute(20)); }\n",
    )
    .unwrap();

    let plugin = find_plugin();
    let linked_libs = |bin: &Path| -> String {
        let out = if cfg!(target_os = "macos") {
            Command::new("otool").arg("-L").arg(bin).output().unwrap()
        } else {
            Command::new("ldd").arg(bin).output().unwrap()
        };
        assert_ok(&out, "inspect dynamic libraries");
        String::from_utf8_lossy(&out.stdout).into_owned()
    };

    // Confirm FORGE_DEV_DYLIB=1 actually activates on this workspace under --allocator=system.
    let target_sys = dir.join("target_sys");
    let out_sys = forge_cmd(
        &ws,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--allocator=system"],
        &[
            ("FORGE_DEV_DYLIB", "1"),
            ("CARGO_HOME", cargo_home.to_str().unwrap()),
            ("CARGO_TARGET_DIR", target_sys.to_str().unwrap()),
        ],
    );
    assert_ok(&out_sys, "dev build with FORGE_DEV_DYLIB=1 and --allocator=system");
    let sys_bin = target_sys.join("debug/dev_app");
    assert!(
        linked_libs(&sys_bin).contains("libforge_devdeps-"),
        "expected FORGE_DEV_DYLIB=1 to link libforge_devdeps under --allocator=system"
    );

    // With --allocator=forge, FORGE_DEV_DYLIB=1 must be skipped so the binary links static std + forge-alloc.
    let out = forge_cmd(
        &ws,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--allocator=forge"],
        &[
            ("FORGE_DEV_DYLIB", "1"),
            ("CARGO_HOME", cargo_home.to_str().unwrap()),
        ],
    );
    assert_ok(&out, "dev build with FORGE_DEV_DYLIB=1 and --allocator=forge");

    let bin = ws.join("target/debug/dev_app");
    let syms = nm_symbols(&bin);
    assert!(
        syms.contains("__forge_v1_alloc"),
        "expected __forge_v1_alloc in dev binary built with --allocator=forge"
    );
    let libs = linked_libs(&bin);
    assert!(
        !libs.contains("libforge_devdeps-"),
        "dev_dylib must be skipped when --allocator=forge is active:\n{libs}"
    );
    assert!(
        !libs.contains("libstd-"),
        "binary with --allocator=forge must link static std, not dynamic libstd:\n{libs}"
    );

    let run = Command::new(&bin).output().unwrap();
    assert_ok(&run, "run dev_app with FORGE_DEV_DYLIB=1 and --allocator=forge");
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "res=210");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fast_noop_seal_invalidates_when_override_archive_replaced_in_place() {
    let dir = test_dir("fast-noop-override-replace");
    let forge_home = dir.join("forge_home");
    let store_dir = dir.join("store");
    fs::create_dir_all(&forge_home).unwrap();
    fs::create_dir_all(&store_dir).unwrap();
    let plugin = find_plugin();

    let proj = dir.join("seal_app");
    fs::create_dir_all(proj.join("src")).unwrap();
    fs::write(
        proj.join("Cargo.toml"),
        "[package]\nname = \"seal_app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        proj.join("src/main.rs"),
        "fn main() { let v = vec![1u64, 2, 3]; println!(\"{}\", v.len()); }\n",
    )
    .unwrap();

    // 1. Produce a valid allocator archive first, then copy it to an explicit override path.
    let seed = forge_cmd(
        &proj,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[],
    );
    assert_ok(&seed, "seed build to produce valid archive");
    let (_, _, valid_archive_src) = find_cached_allocator_archive(&forge_home, "fast");
    let override_path = dir.join("override_alloc.a");
    fs::copy(&valid_archive_src, &override_path).unwrap();

    // 2. Build with FORGE_ALLOC_ARCHIVE + FORGE_FAST_NOOP=1, wait past mtime settle
    //    window, then drive the 2-phase seal (pending -> active -> hit).
    let b1 = forge_cmd(
        &proj,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[
            ("FORGE_ALLOC_ARCHIVE", override_path.to_str().unwrap()),
            ("FORGE_FAST_NOOP", "1"),
            ("FORGE_TRACE", "front,noop"),
        ],
    );
    assert_ok(&b1, "override build 1");

    std::thread::sleep(std::time::Duration::from_secs(3));

    let b2 = forge_cmd(
        &proj,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[
            ("FORGE_ALLOC_ARCHIVE", override_path.to_str().unwrap()),
            ("FORGE_FAST_NOOP", "1"),
            ("FORGE_TRACE", "front,noop"),
        ],
    );
    assert_ok(&b2, "override build 2 (pending seal)");

    let b3 = forge_cmd(
        &proj,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[
            ("FORGE_ALLOC_ARCHIVE", override_path.to_str().unwrap()),
            ("FORGE_FAST_NOOP", "1"),
            ("FORGE_TRACE", "front,noop"),
        ],
    );
    assert_ok(&b3, "override build 3 (promote active seal)");

    let b4 = forge_cmd(
        &proj,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[
            ("FORGE_ALLOC_ARCHIVE", override_path.to_str().unwrap()),
            ("FORGE_FAST_NOOP", "1"),
            ("FORGE_TRACE", "front,noop"),
        ],
    );
    assert_ok(&b4, "override build 4 (active seal hit)");
    let trace4 = String::from_utf8_lossy(&b4.stderr);
    assert!(
        trace4.contains("noop_seal_hit"),
        "expected noop_seal_hit before replacement;\n--- b2 ---\n{}\n--- b3 ---\n{}\n--- b4 ---\n{}",
        String::from_utf8_lossy(&b2.stderr),
        String::from_utf8_lossy(&b3.stderr),
        trace4
    );

    // 3. Overwrite FORGE_ALLOC_ARCHIVE in place at the exact same path with a mismatched archive.
    let bad_dir = dir.join("bad_override");
    fs::create_dir_all(&bad_dir).unwrap();
    let bad_a = build_mismatched_stub_archive(&bad_dir, "bad_override");
    fs::copy(&bad_a, &override_path).unwrap();

    // 4. Rebuild with the exact same FORGE_ALLOC_ARCHIVE path and FORGE_FAST_NOOP=1:
    //    must invalidate the seal and fail verification (never a false no-op hit).
    let b5 = forge_cmd(
        &proj,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[
            ("FORGE_ALLOC_ARCHIVE", override_path.to_str().unwrap()),
            ("FORGE_FAST_NOOP", "1"),
            ("FORGE_TRACE", "front,noop"),
        ],
    );
    let stderr5 = String::from_utf8_lossy(&b5.stderr);
    assert!(
        !stderr5.contains("noop_seal_hit"),
        "replacing FORGE_ALLOC_ARCHIVE in place must not hit fast no-op seal:\n{stderr5}"
    );
    assert!(
        !b5.status.success(),
        "replacing FORGE_ALLOC_ARCHIVE in place must re-verify and reject mismatched archive"
    );
    assert!(
        stderr5.contains("layout_id mismatch"),
        "expected layout_id mismatch after replacing FORGE_ALLOC_ARCHIVE, got:\n{stderr5}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn forge_hardened_profile_e2e_sentinel_cache_isolation_and_runtime_checks() {
    let dir = test_dir("hardened-e2e");
    let forge_home = dir.join("forge_home");
    let store_dir = dir.join("store");
    let trace_fast = dir.join("trace_fast");
    let trace_hardened = dir.join("trace_hardened");
    fs::create_dir_all(&forge_home).unwrap();
    fs::create_dir_all(&store_dir).unwrap();
    fs::create_dir_all(&trace_fast).unwrap();
    fs::create_dir_all(&trace_hardened).unwrap();
    let plugin = find_plugin();

    let ws = dir.join("ws");
    fs::create_dir_all(ws.join("neutral_lib/src")).unwrap();
    fs::create_dir_all(ws.join("app/src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"neutral_lib\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("neutral_lib/Cargo.toml"),
        "[package]\nname = \"neutral_lib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("neutral_lib/src/lib.rs"),
        r#"
#[inline(never)]
pub fn work(n: usize) -> usize {
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        v.push(i * 5 + 3);
    }
    v.into_iter().sum()
}
"#,
    )
    .unwrap();
    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nneutral_lib = { path = \"../neutral_lib\" }\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/src/main.rs"),
        r#"
use std::alloc::{alloc, alloc_zeroed, dealloc, realloc, Layout};
use std::hint::black_box;

#[inline(never)]
fn const_ops() -> usize {
    unsafe {
        let p = alloc(Layout::from_size_align_unchecked(32, 8));
        assert!(!p.is_null());
        p.write_bytes(0x5A, 32);
        let p_same = realloc(p, Layout::from_size_align_unchecked(32, 8), 28);
        assert!(!p_same.is_null());
        let p_grow = realloc(p_same, Layout::from_size_align_unchecked(28, 8), 96);
        assert!(!p_grow.is_null());
        let b = p_grow.read();
        dealloc(p_grow, Layout::from_size_align_unchecked(96, 8));

        let z = alloc_zeroed(Layout::from_size_align_unchecked(64, 8));
        assert!(!z.is_null());
        assert!(std::slice::from_raw_parts(z, 64).iter().all(|&x| x == 0));
        dealloc(z, Layout::from_size_align_unchecked(64, 8));
        b as usize
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_default();
    if mode == "double-free" {
        unsafe {
            let layout = Layout::from_size_align(64, 8).unwrap();
            let p = alloc(layout);
            let q = alloc(layout);
            dealloc(black_box(p), layout);
            dealloc(black_box(q), layout);
            // Delayed double-free must abort under --allocator=forge-hardened.
            dealloc(black_box(p), layout);
        }
        return;
    }
    if mode == "tail-overflow" {
        unsafe {
            let layout = Layout::from_size_align(64, 8).unwrap();
            let p = alloc(layout);
            // In hardened mode, 64-byte request lands in stride=72 with canary at offset 64..72.
            let old = p.add(64).read();
            p.add(64).write_volatile(old ^ 0xFF);
            // Same-class realloc must NOT be elided and must detect the corrupted canary.
            let _ = realloc(black_box(p), layout, 60);
        }
        return;
    }
    let s = neutral_lib::work(64);
    let c = black_box(const_ops());
    println!("ok s={s} c={c}");
}
"#,
    )
    .unwrap();

    let bin_path = ws.join("target/release/app");
    let fast_sentinel = format!("__forge_v1_layout_{:016x}", forge_allocator_core::LAYOUT_ID_FAST);
    let hardened_sentinel = format!(
        "__forge_v1_layout_{:016x}",
        forge_allocator_core::LAYOUT_ID_HARDENED
    );

    // 1. Build with --allocator=forge under FORGE_VERIFY_EACH_PASS=1.
    let out_fast = forge_cmd(
        &ws,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[
            ("FORGE_VERIFY_EACH_PASS", "1"),
            ("FORGE_FAST_NOOP", "1"),
            ("FORGE_KEY_TRACE", trace_fast.to_str().unwrap()),
        ],
    );
    assert_ok(&out_fast, "build fast");
    let syms_fast = nm_symbols(&bin_path);
    assert!(syms_fast.contains(&fast_sentinel), "fast build must link fast sentinel");
    assert!(
        !syms_fast.contains(&hardened_sentinel),
        "fast build must not link hardened sentinel"
    );
    assert!(syms_fast.contains("__forge_v1_alloc_class"));
    let (fast_dir, fast_lib, fast_archive) = find_cached_allocator_archive(&forge_home, "fast");
    assert!(fast_lib.starts_with("forge_alloc_") && !fast_lib.starts_with("forge_alloc_hardened_"));
    let run_fast = Command::new(&bin_path).output().unwrap();
    assert_ok(&run_fast, "run fast");
    assert_eq!(String::from_utf8_lossy(&run_fast.stdout).trim(), "ok s=10272 c=90");

    // 2. Toggle to --allocator=forge-hardened in the SAME target/ under FORGE_VERIFY_EACH_PASS=1.
    let out_hardened = forge_cmd(
        &ws,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge-hardened"],
        &[
            ("FORGE_VERIFY_EACH_PASS", "1"),
            ("FORGE_FAST_NOOP", "1"),
            ("FORGE_KEY_TRACE", trace_hardened.to_str().unwrap()),
        ],
    );
    assert_ok(&out_hardened, "build hardened");
    let syms_hardened = nm_symbols(&bin_path);
    assert!(
        syms_hardened.contains(&hardened_sentinel),
        "hardened build must link hardened sentinel `{hardened_sentinel}`"
    );
    assert!(
        !syms_hardened.contains(&fast_sentinel),
        "hardened build must not link fast sentinel"
    );
    assert!(syms_hardened.contains("__forge_v1_alloc"));
    assert!(syms_hardened.contains("__forge_v1_zalloc"));
    assert!(syms_hardened.contains("__forge_v1_free_sized"));
    assert!(syms_hardened.contains("__forge_v1_realloc"));
    assert!(
        !syms_hardened.contains("__forge_v1_alloc_class"),
        "hardened build must disable __forge_v1_alloc_class bypass"
    );
    assert!(
        !syms_hardened.contains("__forge_v1_alloc_zeroed_class"),
        "hardened build must disable __forge_v1_alloc_zeroed_class bypass"
    );
    assert!(
        !syms_hardened.contains("__forge_v1_free_class"),
        "hardened build must disable __forge_v1_free_class bypass"
    );
    assert!(
        !syms_hardened.contains("__forge_v1_realloc_class"),
        "hardened build must disable __forge_v1_realloc_class bypass"
    );

    let (hardened_dir, hardened_lib, hardened_archive) =
        find_cached_allocator_archive(&forge_home, "hardened");
    assert!(hardened_lib.starts_with("forge_alloc_hardened_"));
    assert_ne!(fast_dir, hardened_dir, "fast and hardened cache dirs must differ");
    assert_ne!(fast_archive, hardened_archive);

    // Neutral rlib must NOT be recompiled when toggling forge -> forge-hardened.
    let rlib_trace_hardened: Vec<String> = fs::read_dir(&trace_hardened)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("neutral_lib"))
        .collect();
    assert!(
        rlib_trace_hardened.is_empty(),
        "neutral_lib should stay fresh across forge -> forge-hardened toggle, got: {rlib_trace_hardened:?}"
    );

    // Normal run passes cleanly.
    let run_hardened = Command::new(&bin_path).output().unwrap();
    assert_ok(&run_hardened, "run hardened normal");
    assert_eq!(String::from_utf8_lossy(&run_hardened.stdout).trim(), "ok s=10272 c=90");

    // Hardened runtime checks abort on delayed double-free and tail canary overflow on realloc.
    let run_df = Command::new(&bin_path).arg("double-free").output().unwrap();
    assert!(
        !run_df.status.success(),
        "hardened binary must abort on delayed double-free"
    );
    let run_ovf = Command::new(&bin_path).arg("tail-overflow").output().unwrap();
    assert!(
        !run_ovf.status.success(),
        "hardened binary must abort on tail canary overwrite during same-class realloc"
    );

    // 3. Cross-profile archive override must be rejected with layout_id mismatch.
    let mix_out = forge_cmd(
        &ws,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge-hardened"],
        &[("FORGE_ALLOC_ARCHIVE", fast_archive.to_str().unwrap())],
    );
    assert!(
        !mix_out.status.success(),
        "passing fast archive to --allocator=forge-hardened must fail"
    );
    let mix_stderr = String::from_utf8_lossy(&mix_out.stderr);
    assert!(
        mix_stderr.contains("layout_id mismatch"),
        "expected layout_id mismatch on cross-profile override, got:\n{mix_stderr}"
    );

    // 4. FORGE_ALLOCATOR=forge-hardened env var works identically, and toggling back to
    //    --allocator=forge restores the fast binary without cross-contamination.
    let out_env = forge_cmd(
        &ws,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release"],
        &[
            ("FORGE_ALLOCATOR", "forge-hardened"),
            ("FORGE_FAST_NOOP", "1"),
        ],
    );
    assert_ok(&out_env, "build via FORGE_ALLOCATOR=forge-hardened");
    assert!(nm_symbols(&bin_path).contains(&hardened_sentinel));

    let out_back_fast = forge_cmd(
        &ws,
        &forge_home,
        &store_dir,
        &plugin,
        &["build", "--release", "--allocator=forge"],
        &[("FORGE_FAST_NOOP", "1")],
    );
    assert_ok(&out_back_fast, "toggle back to forge");
    let syms_back_fast = nm_symbols(&bin_path);
    assert!(syms_back_fast.contains(&fast_sentinel));
    assert!(!syms_back_fast.contains(&hardened_sentinel));

    let _ = fs::remove_dir_all(&dir);
}
