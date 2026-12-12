//! Tests that compile Rust sources with the built backend plugin. They are
//! skipped until the plugin exists (`FORGE_BACKEND`, a sibling of the test
//! binary, or `target-plugin/release`).

use std::path::{Path, PathBuf};
use std::process::Command;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).unwrap().to_path_buf()
}

fn plugin() -> Option<PathBuf> {
    let lib_name = format!("librustc_codegen_forge.{}", if cfg!(target_os = "macos") { "dylib" } else { "so" });
    let found = std::env::var_os("FORGE_BACKEND")
        .map(PathBuf::from)
        .or_else(|| {
            let exe = std::env::current_exe().ok()?;
            exe.ancestors().take(6).map(|d| d.join(&lib_name)).find(|p| p.is_file())
        })
        .or_else(|| Some(workspace_root().join("target-plugin/release").join(&lib_name)))
        .filter(|p| p.is_file());
    if found.is_none() {
        eprintln!("skipped: {lib_name} not built yet");
    }
    found
}

fn rustc() -> Command {
    Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("forge-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `x86_64-apple-darwin` programs build and run on this Apple silicon Mac.
fn rosetta_target() -> bool {
    let has_std = rustc()
        .args(["--print", "target-libdir", "--target", "x86_64-apple-darwin"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| std::fs::read_dir(String::from_utf8_lossy(&o.stdout).trim()).ok())
        .is_some_and(|d| d.filter_map(Result::ok).any(|e| e.file_name().to_string_lossy().starts_with("libstd-")));
    has_std && Command::new("arch").args(["-x86_64", "/usr/bin/true"]).status().is_ok_and(|s| s.success())
}

/// C-variadic definitions and calls (`tests/interop/c_variadic.rs`) behave
/// like LLVM's, against C, with a System V x86-64 `va_list` (natively, or
/// under Rosetta 2) and with the pointer list of Apple arm64.
#[test]
fn c_variadic_definitions_match_llvm_and_c() {
    let Some(plugin) = plugin() else { return };
    let host = rustc().arg("-vV").output().unwrap();
    let host = String::from_utf8_lossy(&host.stdout).lines().find_map(|l| l.strip_prefix("host: ").map(str::to_owned)).unwrap();
    let mut targets = Vec::new();
    if cfg!(any(target_arch = "x86_64", all(target_os = "macos", target_arch = "aarch64"))) {
        targets.push(host);
    }
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) && rosetta_target() {
        targets.push("x86_64-apple-darwin".into());
    }
    if targets.is_empty() {
        eprintln!("skipped: no target with C-variadic definitions on this host");
        return;
    }
    let script = workspace_root().join("tests/run_c_variadic.sh");
    for target in targets {
        let dir = scratch("c-variadic");
        let out = Command::new("sh")
            .arg(&script)
            .env("PLUGIN", &plugin)
            .env("TARGET", &target)
            .env("OPTS", "0 2")
            .env("OUT", &dir)
            .output()
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            out.status.success(),
            "{target}:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// `--emit=llvm-ir` succeeds and leaves the unit's Forge IR in the `.ll`
/// file rustc expects (rustc failed to copy a file that was never written),
/// here for one symbol declared with two types
/// (`tests/ui/statics/issue-91050-{1,2}.rs`).
#[test]
fn emit_llvm_ir_writes_forge_ir() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("emit-ir");
    let src = dir.join("clashing_statics.rs");
    std::fs::write(
        &src,
        r#"
pub mod before {
    #[unsafe(no_mangle)]
    pub static GLOBAL1: [u8; 1] = [1];
    unsafe extern "C" {
        pub static GLOBAL3: [u8; 1];
    }
    pub unsafe fn first() -> u8 {
        unsafe { GLOBAL3[0] }
    }
}
pub mod inner {
    unsafe extern "C" {
        pub static GLOBAL1: u8;
        pub static GLOBAL2: u8;
        pub static GLOBAL3: u8;
    }
    pub fn call() -> u8 {
        unsafe { GLOBAL1 + GLOBAL2 + GLOBAL3 }
    }
}
pub mod after {
    #[unsafe(no_mangle)]
    pub static GLOBAL2: [u8; 1] = [2];
}
"#,
    )
    .unwrap();
    let compile = |emit: &str| {
        let out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2021", "--crate-type=rlib", "--crate-name=clashing", "-Cno-prepopulate-passes"])
            .arg(format!("--emit={emit}"))
            .arg("--out-dir")
            .arg(&dir)
            .arg(&src)
            .output()
            .unwrap();
        assert!(out.status.success(), "--emit={emit}: {}", String::from_utf8_lossy(&out.stderr));
        assert!(out.stderr.is_empty(), "--emit={emit}: {}", String::from_utf8_lossy(&out.stderr));
    };
    let ll = dir.join("clashing.ll");
    for emit in ["llvm-ir", "llvm-ir,obj", "llvm-ir,link"] {
        let _ = std::fs::remove_file(&ll);
        compile(emit);
        let text = std::fs::read_to_string(&ll).unwrap_or_else(|e| panic!("--emit={emit}: {}: {e}", ll.display()));
        assert!(text.starts_with("; Forge IR of codegen unit clashing."), "--emit={emit}: {text}");
        for symbol in ["@GLOBAL1", "@GLOBAL2", "@GLOBAL3"] {
            assert!(text.contains(symbol), "--emit={emit}: no {symbol} in {text}");
        }
    }
    assert!(dir.join("clashing.o").is_file());
    assert!(dir.join("libclashing.rlib").is_file());
    let _ = std::fs::remove_dir_all(&dir);
}

/// GNU `as` before 2.41 also wants an architecture version for some
/// extensions (`dotprod`, `i8mm`, `sha3`, ...): `.arch_extension` is not enough.
fn gnu_as_before_2_41() -> bool {
    let Ok(out) = Command::new("as").arg("--version").output() else { return false };
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(line) = text.lines().next().filter(|l| l.starts_with("GNU assembler")) else { return false };
    // "GNU assembler (GNU Binutils for Ubuntu) 2.42", "GNU assembler version 2.30-123.el8"
    let number = |part: &str| part.chars().take_while(char::is_ascii_digit).collect::<String>().parse::<u32>().ok();
    let mut parts = line.split_whitespace().last().unwrap_or("").split('.').map(number);
    matches!((parts.next().flatten(), parts.next().flatten()), (Some(2), Some(minor)) if minor < 41)
}

/// `asm!` blocks in functions whose target features the assembler's default
/// lacks (`tests/rust/aarch64_feature_asm.rs`, with rten-gemm's `ummla`)
/// assemble and print what LLVM's build prints; naked functions get their
/// features too, and `-Ctarget-feature` reaches `global_asm!` and every
/// function (#1198).
#[test]
fn aarch64_asm_is_assembled_with_its_target_features() {
    if !cfg!(target_arch = "aarch64") {
        eprintln!("skipped: not an aarch64 host");
        return;
    }
    let Some(plugin) = plugin() else { return };
    if cfg!(target_os = "linux") && gnu_as_before_2_41() {
        eprintln!("skipped: GNU as before 2.41");
        return;
    }
    let dir = scratch("aarch64-feature-asm");
    let compile = |forge: bool, args: &[&str]| {
        let mut cmd = rustc();
        if forge {
            cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
        }
        let out = cmd.arg("--edition=2021").args(args).output().unwrap();
        assert!(out.status.success(), "forge: {forge}, {args:?}:\n{}", String::from_utf8_lossy(&out.stderr));
    };
    let src = workspace_root().join("tests/rust/aarch64_feature_asm.rs");
    for opt in ["0", "2"] {
        let run = |forge: bool| {
            let exe = dir.join(format!("{}-{opt}", if forge { "forge" } else { "llvm" }));
            compile(forge, &[&format!("-Copt-level={opt}"), src.to_str().unwrap(), "-o", exe.to_str().unwrap()]);
            let out = Command::new(&exe).output().unwrap();
            assert!(out.status.success(), "{}: {}", exe.display(), String::from_utf8_lossy(&out.stderr));
            String::from_utf8(out.stdout).unwrap()
        };
        let (llvm, forge) = (run(false), run(true));
        assert!(!llvm.is_empty());
        assert_eq!(forge, llvm, "-Copt-level={opt}");
    }
    // Before 1.100, rustc's LLVM build lacks a naked function's features.
    let naked = r#"
#![feature(naked_functions_target_feature)]

#[target_feature(enable = "i8mm")]
#[unsafe(naked)]
pub unsafe extern "C" fn usmmla(acc: *mut u32, a: *const u8, b: *const u8) {
    core::arch::naked_asm!("ldr q0, [x0]", "ldr q1, [x1]", "ldr q2, [x2]", "usmmla v0.4s, v1.16b, v2.16b", "str q0, [x0]", "ret")
}
"#;
    let cli = r#"
core::arch::global_asm!(".text", "cli_features_ummla:", "ummla v0.4s, v1.16b, v2.16b", "ret");

pub fn plain(acc: core::arch::aarch64::uint32x4_t, a: core::arch::aarch64::uint8x16_t) -> core::arch::aarch64::uint32x4_t {
    let mut r = acc;
    unsafe { core::arch::asm!("ummla {r:v}.4s, {a:v}.16b, {a:v}.16b", r = inout(vreg) r, a = in(vreg) a, options(pure, nomem, nostack)) };
    r
}
"#;
    for (name, text, flag) in [("naked_features", naked, None), ("cli_features", cli, Some("-Ctarget-feature=+i8mm"))] {
        let (lib, obj) = (dir.join(format!("{name}.rs")), dir.join(format!("{name}.o")));
        std::fs::write(&lib, text).unwrap();
        let mut args = vec!["--crate-type=lib", "--emit=obj", lib.to_str().unwrap(), "-o", obj.to_str().unwrap()];
        args.extend(flag);
        compile(true, &args);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `cfg(target_feature)` for the x86-64 levels, with and without
/// `-Ctarget-feature`, is LLVM's, but for the AVX-512 features of
/// `x86-64-v4` that Forge does not report.
#[test]
fn x86_64_level_target_features_match_llvm() {
    let Some(plugin) = plugin() else { return };
    let features = |backend: Option<&Path>, cpu: &str, flags: &str| {
        let mut cmd = rustc();
        if let Some(plugin) = backend {
            cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
        }
        cmd.args(["--print=cfg", "--target=x86_64-unknown-linux-gnu"]).arg(format!("-Ctarget-cpu={cpu}"));
        if !flags.is_empty() {
            cmd.arg(format!("-Ctarget-feature={flags}"));
        }
        let out = cmd.env("RUSTC_BOOTSTRAP", "1").output().unwrap();
        assert!(out.status.success(), "{cpu} {flags}: {}", String::from_utf8_lossy(&out.stderr));
        let mut features: Vec<String> = String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|l| l.strip_prefix("target_feature=\"")?.strip_suffix('"').map(str::to_owned))
            .collect();
        features.sort();
        features
    };
    for (cpu, flags) in [
        ("x86-64", ""),
        ("x86-64-v2", ""),
        ("x86-64-v3", ""),
        ("x86-64-v4", ""),
        ("x86-64", "+cmpxchg16b,+movbe,+f16c,+xsave"),
        ("x86-64-v3", "-f16c,-movbe,-cmpxchg16b,-xsave"),
        ("x86-64-v3", "-avx"),
    ] {
        let mut llvm = features(None, cpu, flags);
        llvm.retain(|f| !f.starts_with("avx512"));
        assert_eq!(features(Some(&plugin), cpu, flags), llvm, "-Ctarget-cpu={cpu} -Ctarget-feature={flags}");
    }
}

/// `core::arch::x86_64::cmpxchg16b` is `lock cmpxchg16b`, not a call to
/// libatomic (which Rust programs do not link): in the intrinsic's own
/// function, and inlined where `-Ctarget-cpu=x86-64-v3` enables the feature
/// for the whole crate.
#[test]
fn x86_64_cmpxchg16b_links_and_is_atomic() {
    let Some(plugin) = plugin() else { return };
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    let supported = std::is_x86_feature_detected!("cmpxchg16b");
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    let supported = false;
    if !supported {
        eprintln!("skipped: not an x86-64 Linux host with CMPXCHG16B");
        return;
    }
    let dir = scratch("cmpxchg16b");
    let src = dir.join("cmpxchg16b.rs");
    std::fs::write(
        &src,
        r#"
use core::arch::x86_64::cmpxchg16b;
use core::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, SeqCst};

#[repr(align(16))]
struct Pair(core::cell::UnsafeCell<u128>);
unsafe impl Sync for Pair {}

static COUNTER: Pair = Pair(core::cell::UnsafeCell::new(0));

fn main() {
    let slot = Pair(core::cell::UnsafeCell::new(7));
    let hit = unsafe { cmpxchg16b(slot.0.get(), 7, u128::MAX - 1, SeqCst, SeqCst) };
    let miss = unsafe { cmpxchg16b(slot.0.get(), 7, 3, AcqRel, Acquire) };
    let threads: Vec<_> = (0..4)
        .map(|_| {
            std::thread::spawn(|| {
                for _ in 0..20_000 {
                    let mut old = 0;
                    loop {
                        let seen = unsafe { cmpxchg16b(COUNTER.0.get(), old, old + (1 << 64) + 1, SeqCst, Relaxed) };
                        if seen == old {
                            break;
                        }
                        old = seen;
                    }
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    let counter = unsafe { cmpxchg16b(COUNTER.0.get(), 0, 0, SeqCst, SeqCst) };
    println!("{hit:x} {miss:x} {:x} {counter:x} {}", unsafe { *slot.0.get() }, cfg!(target_feature = "cmpxchg16b"));
}
"#,
    )
    .unwrap();
    for (cpu, cfg) in [("x86-64", false), ("x86-64-v3", true)] {
        let bin = dir.join(format!("cmpxchg16b-{cpu}"));
        let out = rustc()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-O"])
            .arg(format!("-Ctarget-cpu={cpu}"))
            .arg("-o")
            .arg(&bin)
            .arg(&src)
            .output()
            .unwrap();
        assert!(out.status.success(), "{cpu}: {}", String::from_utf8_lossy(&out.stderr));
        let run = Command::new(&bin).output().unwrap();
        assert!(run.status.success(), "{cpu}: {}", String::from_utf8_lossy(&run.stderr));
        let max = u128::MAX - 1;
        let counter = (80_000u128 << 64) + 80_000;
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), format!("7 {max:x} {max:x} {counter:x} {cfg}"), "{cpu}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `mem::swap` and `typed_swap_nonoverlapping` swap what LLVM's build
/// swaps at every level, for values in registers and in memory: ZSTs,
/// integers and floats of every width, arrays below and above the 64-byte
/// inline copy, packed values at odd addresses, `MaybeUninit`, vectors,
/// over-aligned and owning values, and a value swapped with itself. At
/// -O0 no call to the intrinsic's fallback body is left.
#[test]
fn typed_swap_matches_llvm() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("typed-swap");
    let src = dir.join("typed_swap.rs");
    std::fs::write(
        &src,
        r#"
#![feature(core_intrinsics, portable_simd)]
#![allow(internal_features)]
use std::fmt::Debug;
use std::hint::black_box;
use std::intrinsics::typed_swap_nonoverlapping;
use std::mem::{MaybeUninit, swap};
use std::num::NonZeroU32;
use std::simd::u32x4;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Zst;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Pair {
    a: u8,
    b: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Packed {
    a: u8,
    b: u32,
    c: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct PackedU64(u64);

#[repr(align(32))]
#[derive(Debug, Clone, Copy, PartialEq)]
struct Aligned([u64; 3]);

#[derive(Debug, Clone, Copy, PartialEq)]
enum Shape {
    Dot,
    Line(u16),
    Box(u64, u8),
}

/// Swaps `a` and `b` with `mem::swap` and the intrinsic, then swaps the
/// result with itself.
#[inline(never)]
fn check<T: Copy + Debug + PartialEq>(name: &str, a: T, b: T, self_swap: bool) {
    let (mut x, mut y) = black_box((a, b));
    swap(&mut x, &mut y);
    assert!(x == b && y == a, "{name}");
    println!("{name}: {x:?} {y:?}");
    unsafe { typed_swap_nonoverlapping(&raw mut x, &raw mut y) };
    assert!(x == a && y == b, "{name}");
    if self_swap {
        let p = black_box(&raw mut x);
        unsafe { typed_swap_nonoverlapping(p, p) };
        assert!(x == a, "{name}");
    }
    println!("{name}: {x:?} {y:?}");
}

/// The ub_checks of the fallback body reject `x == y` for values in memory
/// in an optimized build with debug assertions, LLVM's and Forge's alike.
const MEM_SELF_SWAP: bool = !cfg!(debug_checks);

fn main() {
    check("zst", Zst, Zst, true);
    check("unit", (), (), true);
    check("bool", true, false, true);
    check("u8", 1u8, 0xfe, true);
    check("u16", 0x1234u16, 0xfedc, true);
    check("u32", 0x1234_5678u32, 0x9abc_def0, true);
    check("u64", 0x0123_4567_89ab_cdefu64, !0x0123_4567_89ab_cdef, true);
    check("u128", 0x0123_4567_89ab_cdef_0011_2233_4455_6677u128, u128::MAX - 7, true);
    check("i128", i128::MIN + 3, -42i128, true);
    check("f32", 1.5f32, -0.0, true);
    check("f64", std::f64::consts::PI, f64::NEG_INFINITY, true);
    check("char", 'é', '\u{10ffff}', true);
    check("nonzero", NonZeroU32::new(7), None, true);
    check("str", "left", "right side", true);
    check("pair", Pair { a: 1, b: 0xdead_beef }, Pair { a: 0xff, b: 2 }, true);
    check("tuple", (1u64, 2u64), (u64::MAX, 0), true);
    check("simd", u32x4::from_array([1, 2, 3, 4]), u32x4::splat(9), true);
    check("enum", Shape::Line(7), Shape::Box(u64::MAX, 3), MEM_SELF_SWAP);
    check("enum-dot", Shape::Dot, Shape::Box(5, 6), MEM_SELF_SWAP);
    check("u8x3", [1u8, 2, 3], [7, 8, 9], MEM_SELF_SWAP);
    check("u8x24", std::array::from_fn::<u8, 24, _>(|i| i as u8), [0xa5; 24], MEM_SELF_SWAP);
    check("u64x16", std::array::from_fn::<u64, 16, _>(|i| i as u64 * 0x0101_0101), [!0; 16], MEM_SELF_SWAP);
    check("u8x200", [3u8; 200], [250u8; 200], MEM_SELF_SWAP);
    check("aligned", Aligned([1, 2, 3]), Aligned([4, 5, 6]), MEM_SELF_SWAP);

    // Owning values.
    let (mut s, mut t) = black_box((String::from("first"), String::from("second string")));
    swap(&mut s, &mut t);
    let (mut v, mut w) = black_box((vec![1u64, 2, 3], Box::new([9u16; 5])));
    let mut v2 = vec![7u64];
    swap(&mut v, &mut v2);
    let mut w2 = Box::new([1u16; 5]);
    swap(&mut w, &mut w2);
    println!("owned: {s} {t} {v:?} {v2:?} {w:?} {w2:?}");

    // Packed values at odd addresses (alignment 1).
    let mut buf = [0u8; 48];
    let base = buf.as_mut_ptr();
    unsafe {
        let (p, q) = (base.add(1).cast::<Packed>(), base.add(9).cast::<Packed>());
        p.write(Packed { a: 0x11, b: 0x2233_4455, c: 0x6677 });
        q.write(Packed { a: 0x88, b: 0x99aa_bbcc, c: 0xddee });
        swap(&mut *black_box(p), &mut *black_box(q));
        let (r, u) = (base.add(19).cast::<PackedU64>(), base.add(29).cast::<PackedU64>());
        r.write(PackedU64(0x0102_0304_0506_0708));
        u.write(PackedU64(0xf0e0_d0c0_b0a0_9080));
        swap(&mut *black_box(r), &mut *black_box(u));
        if MEM_SELF_SWAP {
            typed_swap_nonoverlapping(black_box(r), black_box(r));
        }
        let x = p.read();
        let (a, b, c) = (x.a, x.b, x.c);
        println!("packed: {a:x} {b:x} {c:x} {:x}", { r.read().0 });
    }
    println!("bytes: {buf:?}");

    // MaybeUninit: only the initialized bytes move with meaning.
    let mut a = MaybeUninit::new(0x1122_3344_5566_7788u64);
    let mut b = MaybeUninit::<u64>::uninit();
    swap(black_box(&mut a), black_box(&mut b));
    println!("maybeuninit u64: {:x}", unsafe { b.assume_init() });
    let mut c = MaybeUninit::<[u8; 24]>::uninit();
    unsafe { c.as_mut_ptr().cast::<u8>().write_bytes(0x5a, 10) };
    let mut d = MaybeUninit::new([0x33u8; 24]);
    swap(black_box(&mut c), black_box(&mut d));
    let head = unsafe { std::slice::from_raw_parts(d.as_ptr().cast::<u8>(), 10) };
    println!("maybeuninit [u8; 24]: {head:?} {:?}", unsafe { c.assume_init() });
    let mut e = MaybeUninit::new(Pair { a: 3, b: 4 });
    let mut f = MaybeUninit::new(Pair { a: 5, b: 6 });
    swap(black_box(&mut e), black_box(&mut f));
    println!("maybeuninit pair: {:?} {:?}", unsafe { e.assume_init() }, unsafe { f.assume_init() });
}
"#,
    )
    .unwrap();
    let configs: [(&str, &[&str]); 5] = [
        ("O0", &["-Copt-level=0"]),
        ("O1", &["-Copt-level=1"]),
        ("O2", &["-Copt-level=2"]),
        ("O3", &["-Copt-level=3"]),
        ("O2-debug", &["-Copt-level=2", "-Cdebug-assertions=on", "--cfg=debug_checks"]),
    ];
    for (name, flags) in configs {
        let run = |forge: bool| {
            let exe = dir.join(format!("{}-{name}{}", if forge { "forge" } else { "llvm" }, std::env::consts::EXE_SUFFIX));
            let mut cmd = rustc();
            if forge {
                cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
            }
            let out = cmd.arg("--edition=2024").args(flags).arg(&src).arg("-o").arg(&exe).output().unwrap();
            assert!(out.status.success(), "forge: {forge}, {name}:\n{}", String::from_utf8_lossy(&out.stderr));
            let out = Command::new(&exe).output().unwrap();
            assert!(out.status.success(), "{}: {}", exe.display(), String::from_utf8_lossy(&out.stderr));
            String::from_utf8(out.stdout).unwrap()
        };
        let (llvm, forge) = (run(false), run(true));
        assert!(llvm.contains("maybeuninit pair"), "{name}: {llvm}");
        assert_eq!(forge, llvm, "{name}");
    }
    // The fallback body's ub_checks run where LLVM's build runs them: for a
    // value in memory swapped with itself, at -O2 with debug assertions,
    // and not at -O0, where the swap is lowered in place.
    let overlap = dir.join("overlap.rs");
    std::fs::write(
        &overlap,
        r#"
#![feature(core_intrinsics)]
#![allow(internal_features)]
fn main() {
    let mut a = std::hint::black_box([1u8, 2, 3]);
    let p = std::hint::black_box(&raw mut a);
    unsafe { std::intrinsics::typed_swap_nonoverlapping(p, p) };
    println!("{a:?}");
}
"#,
    )
    .unwrap();
    for (opt, checked) in [("0", false), ("2", true)] {
        for forge in [false, true] {
            let exe = dir.join(format!("overlap-{}-{opt}{}", if forge { "forge" } else { "llvm" }, std::env::consts::EXE_SUFFIX));
            let mut cmd = rustc();
            if forge {
                cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
            }
            let out = cmd
                .args(["--edition=2024", &format!("-Copt-level={opt}"), "-Cdebug-assertions=on"])
                .arg(&overlap)
                .arg("-o")
                .arg(&exe)
                .output()
                .unwrap();
            assert!(out.status.success(), "forge: {forge}, -O{opt}:\n{}", String::from_utf8_lossy(&out.stderr));
            let out = Command::new(&exe).output().unwrap();
            let stderr = String::from_utf8_lossy(&out.stderr);
            if checked {
                assert!(!out.status.success(), "forge: {forge}, -O{opt}: the overlap went unchecked");
                assert!(stderr.contains("ptr::swap_nonoverlapping requires"), "forge: {forge}, -O{opt}: {stderr}");
            } else {
                assert!(out.status.success(), "forge: {forge}, -O{opt}: {stderr}");
                assert_eq!(String::from_utf8_lossy(&out.stdout), "[1, 2, 3]\n", "forge: {forge}, -O{opt}");
            }
        }
    }
    // -O0 lowers every swap in place: no call to the fallback body.
    let out = rustc()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=0", "-Ccodegen-units=1", "--emit=llvm-ir", "--crate-name=typed_swap"])
        .arg("--out-dir")
        .arg(&dir)
        .arg(&src)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let ir = std::fs::read_to_string(dir.join("typed_swap.ll")).unwrap();
    assert!(ir.contains("4core3mem4swap"), "no `mem::swap` in the IR");
    // rustc still hands over the fallback bodies, which the linker drops
    // unreferenced: only their definitions may name them.
    let calls: Vec<_> =
        ir.lines().filter(|l| l.contains("typed_swap_nonoverlapping") && !l.starts_with("func @")).collect();
    assert!(calls.is_empty(), "calls to the fallback body at -O0: {calls:#?}");
    let _ = std::fs::remove_dir_all(&dir);
}
