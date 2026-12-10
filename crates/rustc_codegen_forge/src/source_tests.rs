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
        assert!(
            out.status.success(),
            "{target}:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let _ = std::fs::remove_dir_all(&dir);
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
