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
